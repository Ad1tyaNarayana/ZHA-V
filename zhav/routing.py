"""Hierarchical tree routing (gather-based reference + sparse-kernel path).

Semantics follow Zyphra ZHA (arXiv:2610.42112, Sec. III-C) exactly when used with the
defaults ``window=0``, ``max_nodes_per_level=None`` and ``gqa_pooled_selection=False``:

* token 0 (attention sink) and the visible keys of the current leaf chunk (the chunk that
  contains the query token) are always attended exactly;
* complete top-level nodes are all candidates; at each lower level, candidates are the
  children of the selected parents plus the parentless complete nodes;
* each query head independently keeps the smallest prefix of candidates (sorted by the
  estimated log-mass ``max_r q.k_r/sqrt(d) + b_r``) holding at least a fraction ``p`` of the
  estimated mass among its candidates.

ZHA-V additionally emits every pruned candidate as a coarse ``(score, value-summary)``
entry, so the union of exact tokens and pruned subtrees partitions the visible context.

Setting an integer ``max_nodes_per_level`` gives fixed-shape, sync-free routing (for CUDA
graphs / kernels). ``None`` (faithful default) compacts each level to the largest kept count,
which requires one host sync per level.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor

from zhav.tree import TreeLevel


@dataclass
class RoutingOutput:
    """Outputs of hierarchical tree traversal (fixed-shape, padded with -1 / -inf / 0)."""

    leaf_block_ids: Tensor
    local_token_ids: Tensor
    sink_ids: Tensor
    residual_scores: Optional[Tensor]
    residual_values: Optional[Tensor]
    leaf_key_count: Tensor
    residual_node_count: Tensor
    available_key_count: Tensor
    level_candidates: list[Tensor] = field(default_factory=list)
    level_selected: list[Tensor] = field(default_factory=list)


def local_start(ends: Tensor, chunk: int, window: int = 0) -> Tensor:
    """First token index of the exactly-attended local region for each query.

    With ``window=0`` this is the start of the leaf chunk containing the query token
    (token ``end-1``), i.e. Zyphra's ``C_cur``. ``window>0`` extends the region backwards
    (an ablation, not part of ZHA).
    """
    return torch.where(
        ends > 1,
        1 + ((ends - 2 - window).clamp_min(0) // chunk) * chunk,
        torch.ones_like(ends),
    )


def score_candidates_pytorch(
    query: Tensor,
    k_mean: Tensor,
    bias: Tensor,
    candidates: Tensor,
    groups: int,
    scale: float,
    max_elems: int = 16 * 1024 * 1024,
) -> tuple[Tensor, Tensor]:
    """Score candidate nodes: ``max_r q.k_r*scale + b_r`` and its argmax ``r``.

    Args:
        query: ``[H, Q, D]``. k_mean: ``[KV, N, R, D]``. bias: ``[KV, N, R]``.
        candidates: ``[H, Q, C]`` node ids with ``-1`` padding.

    Returns:
        ``(best_score, best_ref)`` each ``[H, Q, C]``; invalid entries score ``-inf``.
    """
    h, q_len, c_len = candidates.shape
    if c_len == 0 or k_mean.shape[1] == 0:
        return (
            torch.full((h, q_len, c_len), float("-inf"), device=query.device, dtype=torch.float32),
            torch.zeros((h, q_len, c_len), device=query.device, dtype=torch.long),
        )
    r_count, d = k_mean.shape[2], query.shape[-1]
    kv_idx = (torch.arange(h, device=query.device) // groups)[:, None, None]
    q_f = query.float()
    if h * q_len * c_len * r_count * d <= max_elems:
        valid = (candidates >= 0) & (candidates < k_mean.shape[1])
        safe = candidates.clamp(min=0, max=k_mean.shape[1] - 1)
        node_k = k_mean[kv_idx, safe].float()  # [H, Q, C, R, D]
        node_b = bias[kv_idx, safe].float()  # [H, Q, C, R]
        ref_scores = torch.einsum("hqd,hqcrd->hqcr", q_f, node_k) * scale + node_b
        best, best_ref = ref_scores.max(dim=-1)
        best = torch.where(valid, best, torch.full_like(best, float("-inf")))
        return best, best_ref

    best = torch.empty((h, q_len, c_len), device=query.device, dtype=torch.float32)
    best_ref = torch.empty((h, q_len, c_len), device=query.device, dtype=torch.long)
    q_step = max(1, min(q_len, max_elems // max(1, h * r_count * d * 16)))
    c_step = max(1, min(c_len, max_elems // max(1, h * q_step * r_count * d)))
    for qb in range(0, q_len, q_step):
        qe = min(q_len, qb + q_step)
        q_sl = q_f[:, qb:qe]
        for cb in range(0, c_len, c_step):
            ce = min(c_len, cb + c_step)
            cand_sl = candidates[:, qb:qe, cb:ce]
            valid = (cand_sl >= 0) & (cand_sl < k_mean.shape[1])
            safe = cand_sl.clamp(min=0, max=k_mean.shape[1] - 1)
            node_k = k_mean[kv_idx, safe].float()
            node_b = bias[kv_idx, safe].float()
            ref_scores = torch.einsum("hqd,hqcrd->hqcr", q_sl, node_k) * scale + node_b
            b_sl, r_sl = ref_scores.max(dim=-1)
            best[:, qb:qe, cb:ce] = torch.where(valid, b_sl, torch.full_like(b_sl, float("-inf")))
            best_ref[:, qb:qe, cb:ce] = r_sl
    return best, best_ref


def _dynamic_width(keep: Tensor) -> int:
    """Largest number of kept entries in any row (one host sync; faithful uncapped mode)."""
    if keep.numel() == 0:
        return 0
    return int(keep.sum(dim=-1).max().item())


def select_blocks_and_residuals(
    query: Tensor,
    levels: list[TreeLevel],
    ends: Tensor,
    chunk: int = 4,
    p: float = 0.9,
    groups: int = 4,
    scale: float = 1.0,
    window: int = 0,
    max_nodes_per_level: Optional[int] = None,
    max_residuals_per_level: Optional[int] = None,
    gqa_pooled_selection: bool = False,
    emit_residuals: bool = True,
    residual_max_level: Optional[int] = None,
    head_p: Optional[Tensor] = None,
    use_triton_scorer: bool = False,
) -> RoutingOutput:
    """Top-down tree traversal with optional ZHA-V pruned-node residual emission.

    Args:
        query: ``[H, Q, D]``.
        levels: Tree levels from leaves (index 0) to the top.
        ends: Exclusive causal end per query ``[Q]``.
        p: Global top-p in ``(0, 1]`` (ignored if ``head_p`` is given).
        window: Extra exact local tokens (``0`` = Zyphra).
        max_nodes_per_level: ``None`` = faithful uncapped selection (dynamic width);
            an int = fixed-shape sync-free cap (selection is truncated if exceeded).
        max_residuals_per_level: ``None`` = emit every pruned node (full coverage).
        gqa_pooled_selection: Non-faithful ablation: heads of a KV group share one selection
            (scores max-pooled across the group). Zyphra keeps per-head selection.
        emit_residuals: Emit pruned nodes as coarse entries if ``v_mean`` is present.
        head_p: Optional per-head thresholds ``[H]``.
    """
    if head_p is None and not (0.0 < p <= 1.0):
        raise ValueError(f"p must be in (0, 1], got {p}")

    h, q_len, _ = query.shape
    kv = h // groups
    device = query.device
    local = local_start(ends, chunk, window)

    if head_p is not None:
        thresh = head_p.to(device=device, dtype=torch.float32).view(h, 1, 1)
        keep_all = False
    else:
        thresh = torch.full((h, 1, 1), float(p), device=device, dtype=torch.float32)
        keep_all = p >= 1.0

    score_fn = score_candidates_pytorch
    if use_triton_scorer and query.is_cuda:
        from zhav.triton_kernels import HAS_TRITON, node_scores_argmax_triton

        if HAS_TRITON:
            score_fn = node_scores_argmax_triton

    kv_idx = (torch.arange(h, device=device) // groups)[:, None, None]
    selected: Optional[Tensor] = None
    res_scores_list: list[Tensor] = []
    res_values_list: list[Tensor] = []
    level_cands: list[Tensor] = [torch.zeros((), device=device, dtype=torch.long) for _ in levels]
    level_sel: list[Tensor] = [torch.zeros((), device=device, dtype=torch.long) for _ in levels]

    for level_idx in reversed(range(len(levels))):
        lvl = levels[level_idx]
        n_nodes = lvl.k_mean.shape[1]
        width = chunk ** (level_idx + 1)
        eligible = (local - 1) // width  # complete nodes entirely before the local region

        if selected is None:
            candidates = torch.arange(n_nodes, device=device, dtype=torch.long)[None, None, :].expand(h, q_len, -1)
        else:
            off = torch.arange(chunk, device=device, dtype=torch.long)
            kids = (selected[:, :, :, None] * chunk + off).reshape(h, q_len, -1)
            kids_ok = (selected[:, :, :, None] >= 0).expand(-1, -1, -1, chunk).reshape(h, q_len, -1)
            kids = torch.where(kids_ok, kids, torch.full_like(kids, -1))
            orphan_start = ((local - 1) // (width * chunk)) * chunk
            orphan = orphan_start[:, None] + torch.arange(chunk - 1, device=device, dtype=torch.long)[None, :]
            orphan = torch.where(orphan < eligible[:, None], orphan, torch.full_like(orphan, -1))
            candidates = torch.cat((kids, orphan[None].expand(h, -1, -1)), dim=-1)

        valid_cand = (candidates >= 0) & (candidates < eligible[None, :, None]) & (candidates < n_nodes)
        candidates = torch.where(valid_cand, candidates, torch.full_like(candidates, -1))
        c_len = candidates.shape[-1]
        level_cands[level_idx] = valid_cand.sum()
        if c_len == 0:
            selected = torch.empty((h, q_len, 0), device=device, dtype=torch.long)
            continue

        scores, best_ref = score_fn(query, lvl.k_mean, lvl.bias, candidates, groups, scale)

        if gqa_pooled_selection:
            g_scores = scores.view(kv, groups, q_len, c_len).max(dim=1).values
            g_cand = candidates.view(kv, groups, q_len, c_len)[:, 0]
            g_sorted, g_order = g_scores.sort(dim=-1, descending=True)
            g_valid = g_cand.gather(-1, g_order) >= 0
            g_probs = torch.where(g_valid, g_sorted, torch.full_like(g_sorted, -1e30)).softmax(dim=-1) * g_valid
            g_before = g_probs.cumsum(dim=-1) - g_probs
            g_thresh = thresh.view(kv, groups, 1, 1).max(dim=1).values
            g_keep = g_valid if keep_all else (g_valid & (g_before < g_thresh))
            order = g_order.repeat_interleave(groups, dim=0)
            keep = g_keep.repeat_interleave(groups, dim=0)
            sorted_cand = candidates.gather(-1, order)
            sorted_scores = scores.gather(-1, order)
            sorted_ref = best_ref.gather(-1, order)
            valid_sorted = sorted_cand >= 0
        else:
            sorted_scores, order = scores.sort(dim=-1, descending=True)
            sorted_cand = candidates.gather(-1, order)
            sorted_ref = best_ref.gather(-1, order)
            valid_sorted = sorted_cand >= 0
            probs = torch.where(valid_sorted, sorted_scores, torch.full_like(sorted_scores, -1e30)).softmax(dim=-1)
            probs = probs * valid_sorted
            before = probs.cumsum(dim=-1) - probs
            keep = valid_sorted if keep_all else (valid_sorted & (before < thresh))

        if max_nodes_per_level is None:
            cap = _dynamic_width(keep)
        else:
            cap = min(max_nodes_per_level, c_len)
        rank = torch.arange(c_len, device=device)
        expand_full = keep & (rank < cap)
        selected = torch.where(expand_full[:, :, :cap], sorted_cand[:, :, :cap], torch.full_like(sorted_cand[:, :, :cap], -1))
        level_sel[level_idx] = expand_full.sum()

        if emit_residuals and lvl.v_mean is not None and (residual_max_level is None or level_idx <= residual_max_level):
            pruned = valid_sorted & (~expand_full)
            p_scores = torch.where(pruned, sorted_scores, torch.full_like(sorted_scores, float("-inf")))
            if max_residuals_per_level is None:
                res_cap = _dynamic_width(pruned)
            else:
                res_cap = min(max_residuals_per_level, c_len)
            if res_cap > 0:
                res_s, res_idx = torch.topk(p_scores, k=res_cap, dim=-1)
                res_ok = torch.isfinite(res_s)
                res_node = sorted_cand.gather(-1, res_idx).clamp(min=0, max=n_nodes - 1)
                res_ref = sorted_ref.gather(-1, res_idx).clamp(min=0, max=lvl.v_mean.shape[2] - 1)
                res_v = lvl.v_mean[kv_idx, res_node, res_ref].float()
                res_scores_list.append(torch.where(res_ok, res_s, torch.full_like(res_s, float("-inf"))))
                res_values_list.append(torch.where(res_ok[..., None], res_v, torch.zeros_like(res_v)))

    leaf_block_ids = selected if selected is not None else torch.empty((h, q_len, 0), device=device, dtype=torch.long)

    # Current chunk (+ optional window) and sink.
    local_offsets = torch.arange(window + chunk, device=device, dtype=torch.long)
    local_tokens = local[:, None] + local_offsets[None, :]
    local_tokens = torch.where(local_tokens < ends[:, None], local_tokens, torch.full_like(local_tokens, -1))
    local_token_ids = local_tokens[None].expand(h, -1, -1)
    sink_ids = torch.zeros((h, q_len, 1), device=device, dtype=torch.long)

    if res_scores_list:
        residual_scores = torch.cat(res_scores_list, dim=-1)
        residual_values = torch.cat(res_values_list, dim=-2)
        residual_node_count = torch.isfinite(residual_scores).sum()
    else:
        residual_scores = None
        residual_values = None
        residual_node_count = torch.zeros((), device=device, dtype=torch.long)

    leaf_key_count = (leaf_block_ids >= 0).sum() * chunk + (local_token_ids >= 0).sum() + h * q_len
    available_key_count = h * ends.sum()

    return RoutingOutput(
        leaf_block_ids=leaf_block_ids,
        local_token_ids=local_token_ids,
        sink_ids=sink_ids,
        residual_scores=residual_scores,
        residual_values=residual_values,
        leaf_key_count=leaf_key_count,
        residual_node_count=residual_node_count,
        available_key_count=available_key_count,
        level_candidates=level_cands,
        level_selected=level_sel,
    )


def gqa_union_blocks(leaf_block_ids: Tensor, groups: int) -> tuple[Tensor, Tensor]:
    """Faithful GQA load sharing: per-KV-group union of per-head leaf blocks + membership.

    Zyphra (Sec. III-C, fn. 7): heads sharing a KV head jointly load the union of their final
    selected leaf chunks, while each head keeps its own selection mask. Fixed-shape and
    sync-free: duplicates are replaced by ``-1``.

    Args:
        leaf_block_ids: ``[H, Q, B]`` with ``-1`` padding.

    Returns:
        ``union_ids [KV, Q, G*B]`` (``-1`` holes) and ``member [KV, Q, G, G*B]`` (bool).
    """
    h, q_len, b = leaf_block_ids.shape
    kv = h // groups
    per_group = leaf_block_ids.view(kv, groups, q_len, b).permute(0, 2, 1, 3).reshape(kv, q_len, groups * b)
    big = torch.iinfo(per_group.dtype).max
    keyed = torch.where(per_group >= 0, per_group, torch.full_like(per_group, big))
    srt, _ = keyed.sort(dim=-1)
    dup = torch.zeros_like(srt, dtype=torch.bool)
    if srt.shape[-1] > 1:
        dup[..., 1:] = srt[..., 1:] == srt[..., :-1]
    union_ids = torch.where((srt != big) & (~dup), srt, torch.full_like(srt, -1))

    heads = leaf_block_ids.view(kv, groups, q_len, b).permute(0, 2, 1, 3)  # [KV, Q, G, B]
    member = (union_ids[:, :, None, :, None] == heads[:, :, :, None, :]).any(dim=-1)
    member = member & (union_ids[:, :, None, :] >= 0)
    return union_ids, member
