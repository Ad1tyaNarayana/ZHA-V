"""Exact "masked" execution engine for ZHA / ZHA-V and same-backbone baselines.

For accuracy evaluation we need ZHA semantics in *both* prefill and decode (as in Zyphra's
protocol) at 64K-256K context. The gather-based path in :mod:`zhav.routing` materializes
per-query candidate tensors and is impractical for long prefill in PyTorch. This engine
computes **identical outputs** with dense, tensor-core-friendly ops:

* each tree level is scored for a tile of queries with one grouped matmul over *all* nodes
  of that level, then masked to the per-query candidate set (children of selected parents
  plus parentless nodes), and top-p is applied over candidates exactly as in routing;
* exact attention is a masked dense softmax restricted to sink + selected leaves + the
  current chunk; ZHA-V pruned-node residuals are folded into the same online softmax.

Compute is O(T) per query (like dense attention), so this engine is for *accuracy*; speed is
measured separately with sparse kernels and the roofline model (as Zyphra does).
Equivalence with the gather-based reference is covered by unit tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor

from zhav.routing import local_start
from zhav.tree import TreeLevel

_MAX_CHUNK_BYTES = 256 * 1024 * 1024


@dataclass
class MaskedStats:
    """GPU-resident counters (no host sync until read)."""

    exact_keys: Tensor
    available: Tensor
    residual_nodes: Tensor
    level_candidates: list[Tensor] = field(default_factory=list)
    level_selected: list[Tensor] = field(default_factory=list)
    per_head_exact_keys: Optional[Tensor] = None
    per_head_residual_nodes: Optional[Tensor] = None


class _Online:
    """Online-softmax accumulator over heterogeneous score/value sources."""

    def __init__(self, h: int, q: int, d: int, device):
        self.m = torch.full((h, q), float("-inf"), device=device, dtype=torch.float32)
        self.l = torch.zeros((h, q), device=device, dtype=torch.float32)
        self.acc = torch.zeros((h, q, d), device=device, dtype=torch.float32)

    def rescale_to(self, block_max: Tensor) -> Tensor:
        """Update running max; return the new (finite-safe) max used for exponentiation."""
        new_m = torch.maximum(self.m, block_max)
        safe_new = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
        alpha = torch.where(torch.isfinite(self.m), torch.exp(self.m - safe_new), torch.zeros_like(self.m))
        self.acc = self.acc * alpha[..., None]
        self.l = self.l * alpha
        self.m = new_m
        return safe_new

    def result(self) -> Tensor:
        return self.acc / self.l.clamp_min(1e-30)[..., None]


def _to_groups(x: Tensor, kv: int) -> Tensor:
    """``[H, Q, ...]`` -> ``[KV, G*Q, ...]`` (head h = kv*G + g)."""
    h, q = x.shape[:2]
    g = h // kv
    return x.reshape(kv, g * q, *x.shape[2:])


def _from_groups(x: Tensor, h: int) -> Tensor:
    """``[KV, G*Q, ...]`` -> ``[H, Q, ...]``."""
    kv, gq = x.shape[:2]
    return x.reshape(h, (kv * gq) // h, *x.shape[2:])


def _mm(a: Tensor, b: Tensor) -> Tensor:
    """Matmul returning fp32. Uses bf16 tensor cores when ``b`` is bf16 on CUDA."""
    if a.is_cuda and b.dtype == torch.bfloat16:
        return torch.matmul(a.to(torch.bfloat16), b).float()
    return torch.matmul(a.float(), b.float())


def _level_scores(q_s: Tensor, lvl: TreeLevel, scale: float, n_vis: int, need_ref: bool):
    """Scores ``max_r q.k_r*scale + b_r`` for nodes ``[0, n_vis)``: returns ``[KV, GQ, n_vis]``.

    ``q_s`` is in the routing-score dtype (bf16 on GPU, matching Zyphra's BF16 routing-score
    storage; fp32 on CPU). Bias addition and max are done in fp32.
    """
    kv, gq, d = q_s.shape
    r = lvl.k_mean.shape[2]
    out = torch.empty((kv, gq, n_vis), device=q_s.device, dtype=torch.float32)
    ref = torch.empty((kv, gq, n_vis), device=q_s.device, dtype=torch.int16) if need_ref else None
    per_node = max(1, kv * gq * r * 4)
    step = max(1, _MAX_CHUNK_BYTES // per_node)
    for s in range(0, n_vis, step):
        e = min(n_vis, s + step)
        km = lvl.k_mean[:, s:e].to(q_s.dtype).reshape(kv, (e - s) * r, d)
        sc = torch.matmul(q_s, km.transpose(-1, -2)).float() * scale
        sc = sc.view(kv, gq, e - s, r) + lvl.bias[:, s:e].float()[:, None]
        best, arg = sc.max(dim=-1)
        out[:, :, s:e] = best
        if ref is not None:
            ref[:, :, s:e] = arg.to(torch.int16)
    return out, ref


def _top_p_select(scores: Tensor, cand: Tensor, thresh: Tensor, keep_all: bool) -> Tensor:
    """Exact top-p over candidates (smallest prefix with estimated mass >= p)."""
    s = torch.where(cand, scores, torch.full_like(scores, float("-inf")))
    if keep_all:
        return cand.clone()
    k = int(cand.sum(dim=-1).max().item()) if cand.numel() else 0
    if k == 0:
        return torch.zeros_like(cand)
    vals, idx = torch.topk(s, k=k, dim=-1)
    finite = torch.isfinite(vals)
    row_max = torch.where(finite[..., :1], vals[..., :1], torch.zeros_like(vals[..., :1]))
    e = torch.where(finite, torch.exp(vals - row_max), torch.zeros_like(vals))
    probs = e / e.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    before = probs.cumsum(dim=-1) - probs
    keep_sorted = finite & (before < thresh)
    sel = torch.zeros_like(cand)
    sel.scatter_(-1, idx, keep_sorted)
    return sel


def _fold_exact(acc: _Online, q_g: Tensor, keys: Tensor, values: Tensor, allowed: Tensor, scale: float, h: int):
    """Fold exact masked attention over keys ``[0, T_vis)``; ``allowed`` is ``[H, Q, T_vis]``."""
    kv = keys.shape[0]
    t_vis = allowed.shape[-1]
    logits = _mm(q_g, keys[:, :t_vis].transpose(-1, -2)) * scale  # [KV, GQ, T]
    logits = _from_groups(logits, h).masked_fill(~allowed, float("-inf"))
    m = acc.rescale_to(logits.max(dim=-1).values)
    p = torch.exp(logits - m[..., None])
    acc.l = acc.l + p.sum(dim=-1)
    pv = _mm(_to_groups(p, kv), values[:, :t_vis])
    acc.acc = acc.acc + _from_groups(pv, h)


def _fold_residuals(
    acc: _Online,
    scores: Tensor,
    pruned: Tensor,
    ref: Tensor,
    lvl: TreeLevel,
    log_gate: float | Tensor,
    h: int,
):
    """Fold pruned-node value summaries ``v_mean[node, r*]`` with weights ``exp(score)``."""
    kv = lvl.v_mean.shape[0]
    r_count = lvl.v_mean.shape[2]
    n_vis = scores.shape[-1]
    s = torch.where(pruned, scores + log_gate, torch.full_like(scores, float("-inf")))
    m = acc.rescale_to(s.max(dim=-1).values)
    w = torch.where(pruned, torch.exp(s - m[..., None]), torch.zeros_like(s))
    acc.l = acc.l + w.sum(dim=-1)
    w_g = _to_groups(w, kv)
    d = lvl.v_mean.shape[-1]
    upd = torch.zeros((kv, w_g.shape[1], d), device=w.device, dtype=torch.float32)
    if r_count == 1:
        upd = upd + _mm(w_g, lvl.v_mean[:, :n_vis, 0])
    elif n_vis > 0:
        ref_g = _to_groups(ref, kv).long()
        gq = w_g.shape[1]
        v_dtype = torch.bfloat16 if (w_g.is_cuda and lvl.v_mean.dtype == torch.bfloat16) else torch.float32
        per_node = max(1, kv * gq * r_count * 4)
        step = max(1, _MAX_CHUNK_BYTES // per_node)
        for s0 in range(0, n_vis, step):
            e0 = min(n_vis, s0 + step)
            w_slot = torch.zeros((kv, gq, e0 - s0, r_count), device=w.device, dtype=v_dtype)
            w_slot.scatter_(-1, ref_g[:, :, s0:e0, None], w_g[:, :, s0:e0, None].to(v_dtype))
            w_flat = w_slot.reshape(kv, gq, (e0 - s0) * r_count)
            v_flat = lvl.v_mean[:, s0:e0].to(v_dtype).reshape(kv, (e0 - s0) * r_count, d)
            upd = upd + torch.matmul(w_flat, v_flat).float()
    acc.acc = acc.acc + _from_groups(upd, h)


def masked_zha_attention(
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    levels: list[TreeLevel],
    ends: Tensor,
    chunk: int,
    scale: float,
    p: float = 0.95,
    head_p: Optional[Tensor] = None,
    window: int = 0,
    emit_residuals: bool = False,
    residual_gate: float | Tensor = 1.0,
    residual_max_level: Optional[int] = None,
    adaptive_gate_beta: float = 0.0,
    score_dtype: Optional[torch.dtype] = None,
) -> tuple[Tensor, MaskedStats]:
    """Exact ZHA / ZHA-V attention for a tile of queries (prefill or decode).

    Args:
        query: ``[H, Q, D]`` (any float dtype). keys/values: ``[KV, T, D]`` (pass fp32 to
            avoid per-call upcasts).
        levels: Tree levels (leaf first) covering ``keys``.
        ends: Exclusive causal ends ``[Q]``.
        emit_residuals: ZHA-V if True (requires ``v_mean``), vanilla ZHA if False.
        score_dtype: Routing-score matmul dtype (default bf16 on CUDA, fp32 on CPU).

    Returns:
        Output ``[H, Q, D]`` (float32) and :class:`MaskedStats`.
    """
    h, q_len, d = query.shape
    kv = keys.shape[0]
    device = query.device
    t_vis = int(ends.max().item())
    local = local_start(ends, chunk, window)
    q_g = _to_groups(query.float(), kv)
    if score_dtype is None:
        score_dtype = torch.bfloat16 if query.is_cuda else torch.float32
    q_s = q_g.to(score_dtype)
    acc = _Online(h, q_len, d, device)

    if head_p is not None:
        thresh = head_p.to(device=device, dtype=torch.float32).view(h, 1, 1)
        keep_all = False
    else:
        thresh = torch.full((h, 1, 1), float(p), device=device, dtype=torch.float32)
        keep_all = p >= 1.0

    zero = torch.zeros((), device=device, dtype=torch.long)
    level_cands = [zero.clone() for _ in levels]
    level_sel = [zero.clone() for _ in levels]
    per_head_res = torch.zeros((h,), device=device, dtype=torch.long)
    if isinstance(residual_gate, Tensor):
        g = residual_gate.to(device=device, dtype=torch.float32)
        do_res = emit_residuals and bool((g > 0.0).any())
        g_log = torch.where(g > 0.0, g.clamp_min(1e-30).log(), torch.full_like(g, float("-inf")))
        log_gate: float | Tensor = g_log.view(h, 1, 1) if g.ndim == 1 else g_log
    else:
        log_gate = math.log(residual_gate) if residual_gate > 0 else float("-inf")
        do_res = emit_residuals and residual_gate > 0
    acc_res = _Online(h, q_len, d, device) if (do_res and adaptive_gate_beta > 0.0) else acc

    sel_parent: Optional[Tensor] = None
    sel_leaf: Optional[Tensor] = None
    for li in reversed(range(len(levels))):
        lvl = levels[li]
        width = chunk ** (li + 1)
        eligible = (local - 1) // width  # [Q]
        n_vis = min(lvl.k_mean.shape[1], int(eligible.max().item()))
        if n_vis <= 0:
            sel_parent = torch.zeros((h, q_len, 0), device=device, dtype=torch.bool)
            if li == 0:
                sel_leaf = sel_parent
            continue
        node = torch.arange(n_vis, device=device)
        elig = node[None, :] < eligible[:, None]  # [Q, N]
        if sel_parent is None:
            cand = elig[None].expand(h, -1, -1)
        else:
            parent_elig = (local - 1) // (width * chunk)
            parentless = (node[None, :] >= chunk * parent_elig[:, None]) & elig
            kids = sel_parent.repeat_interleave(chunk, dim=-1)
            if kids.shape[-1] < n_vis:
                pad = torch.zeros((h, q_len, n_vis - kids.shape[-1]), device=device, dtype=torch.bool)
                kids = torch.cat((kids, pad), dim=-1)
            else:
                kids = kids[..., :n_vis]
            cand = (kids | parentless[None]) & elig[None]

        need_ref = do_res and lvl.v_mean is not None and (residual_max_level is None or li <= residual_max_level)
        sc_g, ref_g = _level_scores(q_s, lvl, scale, n_vis, need_ref)
        scores = _from_groups(sc_g, h)
        sel = _top_p_select(scores, cand, thresh, keep_all)
        level_cands[li] = cand.sum()
        level_sel[li] = sel.sum()

        if need_ref:
            pruned = cand & ~sel
            per_head_res = per_head_res + pruned.sum(dim=(-1, -2))
            _fold_residuals(acc_res, scores, pruned, _from_groups(ref_g, h), lvl, log_gate, h)

        sel_parent = sel
        if li == 0:
            sel_leaf = sel

    # Exact tokens: sink + selected leaves + current chunk (+ window).
    pos = torch.arange(t_vis, device=device)
    allowed = (pos[None, :] >= local[:, None]) & (pos[None, :] < ends[:, None])
    allowed = allowed[None].expand(h, -1, -1).clone()
    allowed[..., 0] = True
    if sel_leaf is not None and sel_leaf.shape[-1] > 0:
        leaf_tok = sel_leaf.repeat_interleave(chunk, dim=-1)
        stop = min(t_vis, 1 + leaf_tok.shape[-1])
        allowed[..., 1:stop] |= leaf_tok[..., : stop - 1]
    _fold_exact(acc, q_g, keys, values, allowed, scale, h)

    if acc_res is not acc:
        p_max_ex = (1.0 / acc.l.clamp_min(1.0)).clamp(0.0, 1.0)
        ada_log = torch.where(
            p_max_ex < 1.0 - 1e-30,
            float(adaptive_gate_beta) * (1.0 - p_max_ex).clamp_min(1e-30).log(),
            torch.full_like(p_max_ex, float("-inf")),
        )
        res_m = acc_res.m + ada_log
        new_m = torch.maximum(acc.m, res_m)
        safe_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
        a_ex = torch.where(torch.isfinite(acc.m), torch.exp(acc.m - safe_m), torch.zeros_like(acc.m))
        a_res = torch.where(torch.isfinite(res_m), torch.exp(res_m - safe_m), torch.zeros_like(res_m))
        num = a_ex[..., None] * acc.acc + a_res[..., None] * acc_res.acc
        den = (a_ex * acc.l + a_res * acc_res.l).clamp_min(1e-30)[..., None]
        out_val = num / den
    else:
        out_val = acc.result()

    per_head_exact = allowed.sum(dim=(-1, -2))
    stats = MaskedStats(
        exact_keys=per_head_exact.sum(),
        available=h * ends.sum(),
        residual_nodes=per_head_res.sum(),
        level_candidates=level_cands,
        level_selected=level_sel,
        per_head_exact_keys=per_head_exact,
        per_head_residual_nodes=per_head_res,
    )
    return out_val, stats


def masked_flat_attention(
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    block_means: Tensor,
    ends: Tensor,
    block_size: int,
    top_blocks: int,
    scale: float,
    window: int = 0,
) -> tuple[Tensor, MaskedStats]:
    """Training-free Quest/QSA-style flat top-K block baseline (exact masked form).

    Blocks of ``block_size`` tokens start at token 1 (token 0 is the sink, always kept);
    a block is eligible if complete and entirely before the local region. Each query head
    attends exactly to its top-``top_blocks`` blocks by ``q . mean(K_block)``, plus sink and
    the current chunk (+ optional window).
    """
    h, q_len, d = query.shape
    kv = keys.shape[0]
    device = query.device
    t_vis = int(ends.max().item())
    local = local_start(ends, block_size, window)
    q_g = _to_groups(query.float(), kv)
    acc = _Online(h, q_len, d, device)

    pos = torch.arange(t_vis, device=device)
    allowed = (pos[None, :] >= local[:, None]) & (pos[None, :] < ends[:, None])
    allowed = allowed[None].expand(h, -1, -1).clone()
    allowed[..., 0] = True

    eligible = (local - 1) // block_size
    n_vis = min(block_means.shape[1], int(eligible.max().item()))
    if n_vis > 0:
        sc = _from_groups(_mm(q_g, block_means[:, :n_vis].transpose(-1, -2)) * scale, h)
        elig = torch.arange(n_vis, device=device)[None, :] < eligible[:, None]
        sc = sc.masked_fill(~elig[None], float("-inf"))
        k = min(top_blocks, n_vis)
        vals, idx = torch.topk(sc, k=k, dim=-1)
        sel = torch.zeros((h, q_len, n_vis), device=device, dtype=torch.bool)
        sel.scatter_(-1, idx, torch.isfinite(vals))
        tok = sel.repeat_interleave(block_size, dim=-1)
        stop = min(t_vis, 1 + tok.shape[-1])
        allowed[..., 1:stop] |= tok[..., : stop - 1]

    _fold_exact(acc, q_g, keys, values, allowed, scale, h)
    zero = torch.zeros((), device=device, dtype=torch.long)
    return acc.result(), MaskedStats(allowed.sum(), h * ends.sum(), zero)


def masked_sink_local_attention(
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    ends: Tensor,
    sink_tokens: int,
    window: int,
    scale: float,
) -> tuple[Tensor, MaskedStats]:
    """StreamingLLM-style baseline: first ``sink_tokens`` plus the last ``window`` tokens."""
    h, q_len, d = query.shape
    kv = keys.shape[0]
    device = query.device
    t_vis = int(ends.max().item())
    pos = torch.arange(t_vis, device=device)
    keep = (pos[None, :] < ends[:, None]) & ((pos[None, :] < sink_tokens) | (pos[None, :] >= ends[:, None] - window))
    allowed = keep[None].expand(h, -1, -1)
    acc = _Online(h, q_len, d, device)
    _fold_exact(acc, _to_groups(query.float(), kv), keys, values, allowed, scale, h)
    zero = torch.zeros((), device=device, dtype=torch.long)
    return acc.result(), MaskedStats(allowed.sum(), h * ends.sum(), zero)
