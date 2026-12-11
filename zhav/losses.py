"""Distillation losses (multilevel KL + ZHA-V output-space MSE) and per-head top-p calibration."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from zhav.attention import zha_v_attention_pytorch
from zhav.masked_engine import masked_zha_attention
from zhav.routing import select_blocks_and_residuals
from zhav.tree import TreeLevel, build_tree


def _compute_dense_outputs(
    keys: Tensor,
    values: Tensor,
    queries: Tensor,
    positions: Tensor,
    scale: float,
) -> Tensor:
    """Compute exact causal dense attention outputs ``[H, S, D]`` for sampled positions."""
    h, _, _ = queries.shape
    kv, t_len, _ = keys.shape
    groups = h // kv
    k_exp = keys.repeat_interleave(groups, dim=0).float()
    v_exp = values.repeat_interleave(groups, dim=0).float()

    logits = torch.einsum("hsd,htd->hst", queries.float(), k_exp) * scale
    idx = torch.arange(t_len, device=queries.device)[None, :]
    causal_mask = idx <= positions[:, None]
    logits = logits.masked_fill(~causal_mask[None, :, :], float("-inf"))
    probs = logits.softmax(dim=-1)
    return torch.einsum("hst,htd->hsd", probs, v_exp)


def multilevel_kl_loss(
    keys: Tensor,
    queries: Tensor,
    positions: Tensor,
    refs: Tensor,
    scale: float,
    chunk: int = 4,
    rotary_dim: int = 64,
    theta: float = 1e7,
    max_levels: int = 6,
) -> tuple[Tensor, dict[str, float]]:
    """Multilevel KL(dense chunked attention || router chunk distribution) loss.

    Exact generalization of the v1 ``r16_multilevel_loss`` supporting configurable
    ``chunk`` and ``max_levels`` geometries.
    """
    heads, samples, _ = queries.shape
    kv = keys.shape[0]
    groups = heads // kv
    assert heads == kv * groups and samples == positions.shape[0]

    ends = positions + 1
    q_f = queries.float()
    d = q_f.shape[-1]
    q_g = q_f.reshape(kv, groups * samples, d)
    logits = torch.matmul(q_g, keys.float().transpose(-1, -2)) * scale
    logits = logits.reshape(heads, samples, -1)

    levels = build_tree(
        keys,
        None,
        refs,
        chunk=chunk,
        scale=scale,
        rotary_dim=rotary_dim,
        theta=theta,
        max_levels=max_levels,
    )

    losses: list[Tensor] = []
    details: dict[str, float] = {}
    indices = torch.arange(keys.shape[1], device=queries.device)

    for level_idx, lvl in enumerate(levels):
        width = chunk ** (level_idx + 1)
        n = lvl.k_mean.shape[1]
        if n <= 0:
            continue

        pooled = logits[:, :, 1 : 1 + n * width].reshape(heads, samples, n, width).logsumexp(dim=-1)
        done = (ends - 1) // width
        valid = torch.arange(n, device=queries.device)[None, :] < done[:, None]
        good = valid.sum(dim=-1) >= 1
        if not bool(good.any()):
            continue

        far_target = pooled.masked_fill(~valid[None], float("-inf"))
        r_count = lvl.k_mean.shape[2]
        per_node = max(1, kv * groups * samples * r_count * 4)
        n_step = max(1, (128 * 1024 * 1024) // per_node)
        if n <= n_step:
            km = lvl.k_mean.float().reshape(kv, n * r_count, d).transpose(-1, -2)
            sc = torch.matmul(q_g, km).reshape(heads, samples, n, r_count) * scale
            far_model = (sc + lvl.bias.float().repeat_interleave(groups, dim=0)[:, None]).amax(dim=-1)
        else:
            chunks = []
            for s0 in range(0, n, n_step):
                e0 = min(n, s0 + n_step)
                km = lvl.k_mean[:, s0:e0].float().reshape(kv, (e0 - s0) * r_count, d).transpose(-1, -2)
                sc = torch.matmul(q_g, km).reshape(heads, samples, e0 - s0, r_count) * scale
                b_sl = lvl.bias[:, s0:e0].float().repeat_interleave(groups, dim=0)[:, None]
                chunks.append((sc + b_sl).amax(dim=-1))
            far_model = torch.cat(chunks, dim=-1)
        far_model = far_model.masked_fill(~valid[None], float("-inf"))

        tail_start = 1 + done * width
        tail_valid = (indices[None, :] >= tail_start[:, None]) & (indices[None, :] < ends[:, None])
        tail = logits.masked_fill(~tail_valid[None], float("-inf")).logsumexp(dim=-1, keepdim=True)
        sink = logits[:, :, :1]

        target_logits = torch.cat((sink, far_target, tail), dim=-1)[:, good]
        model_logits = torch.cat((sink, far_model, tail), dim=-1)[:, good]
        target_logp = target_logits.log_softmax(dim=-1).detach()
        model_logp = model_logits.log_softmax(dim=-1)
        target_p = target_logp.exp()

        diff = torch.where(target_p > 0, target_logp - model_logp, torch.zeros_like(model_logp))
        kl = (target_p * diff).sum(dim=-1).mean()
        losses.append(kl)
        details[str(width)] = float(kl.detach())

    if not losses:
        raise ValueError("No complete tree nodes at any level for the given positions")

    return torch.stack(losses).sum(), details


def zhav_output_distill_loss(
    keys: Tensor,
    values: Tensor,
    queries: Tensor,
    positions: Tensor,
    refs: Tensor,
    scale: float,
    dense_outputs: Optional[Tensor] = None,
    chunk: int = 4,
    rotary_dim: int = 64,
    theta: float = 1e7,
    max_levels: int = 6,
    p: float = 0.9,
    window: int = 0,
    lambda_out: float = 1.0,
    residual_gate: float | Tensor = 1.0,
    max_nodes_per_level: Optional[int] = None,
    max_residuals_per_level: Optional[int] = None,
) -> tuple[Tensor, dict[str, float]]:
    """Combined multilevel KL + differentiable ZHA-V output-space MSE distillation loss."""
    kl_loss, details = multilevel_kl_loss(
        keys,
        queries,
        positions,
        refs,
        scale=scale,
        chunk=chunk,
        rotary_dim=rotary_dim,
        theta=theta,
        max_levels=max_levels,
    )

    if lambda_out <= 0.0:
        details["kl"] = float(kl_loss.detach())
        details["out_mse"] = 0.0
        return kl_loss, details

    if dense_outputs is None:
        with torch.no_grad():
            dense_outputs = _compute_dense_outputs(keys, values, queries, positions, scale)

    h = queries.shape[0]
    kv = keys.shape[0]
    groups = h // kv
    levels = build_tree(
        keys,
        values,
        refs,
        chunk=chunk,
        scale=scale,
        rotary_dim=rotary_dim,
        theta=theta,
        max_levels=max_levels,
    )
    routing = select_blocks_and_residuals(
        queries,
        levels,
        ends=positions + 1,
        chunk=chunk,
        p=p,
        groups=groups,
        scale=scale,
        window=window,
        max_nodes_per_level=max_nodes_per_level,
        max_residuals_per_level=max_residuals_per_level,
        gqa_pooled_selection=False,
        emit_residuals=True,
    )
    o_zhav = zha_v_attention_pytorch(
        queries,
        keys,
        values,
        routing,
        chunk=chunk,
        scale=scale,
        residual_gate=residual_gate,
    )
    out_mse = F.mse_loss(o_zhav.float(), dense_outputs.float())
    total = kl_loss + lambda_out * out_mse
    details["kl"] = float(kl_loss.detach())
    details["out_mse"] = float(out_mse.detach())
    return total, details


@torch.no_grad()
def calibrate_per_head_p(
    keys: Tensor,
    values: Tensor,
    queries: Tensor,
    positions: Tensor,
    refs: Tensor,
    scale: float,
    target_key_share: float = 0.05,
    p_grid: tuple[float, ...] = (0.70, 0.80, 0.85, 0.90, 0.95, 0.98),
    chunk: int = 4,
    rotary_dim: int = 64,
    theta: float = 1e7,
    max_levels: int = 6,
    window: int = 0,
    emit_residuals: bool = True,
    max_nodes_per_level: Optional[int] = None,
    max_residuals_per_level: Optional[int] = None,
    residual_gate: float = 1.0,
    dense_outputs: Optional[Tensor] = None,
    levels: Optional[list[TreeLevel]] = None,
    q_batch: int = 16,
) -> tuple[Tensor, dict[str, object]]:
    """Optimize per-head top-p thresholds via greedy Pareto allocation under a key-share budget.

    Sharp retrieval heads are kept at aggressive thresholds (e.g. ``0.75``) while diffuse
    aggregation heads receive higher budgets (e.g. ``0.95–0.98``), strictly improving the
    accuracy-vs-key-share frontier without modifying router parameters.
    """
    p_sorted = tuple(sorted(set(float(x) for x in p_grid)))
    h, s_len, d = queries.shape
    kv = keys.shape[0]
    groups = h // kv
    ends = positions + 1
    avail_per_head = float(ends.sum().item())

    if dense_outputs is None:
        dense_outputs = _compute_dense_outputs(keys, values, queries, positions, scale)

    if levels is None:
        levels = build_tree(
            keys,
            values if emit_residuals else None,
            refs,
            chunk=chunk,
            scale=scale,
            rotary_dim=rotary_dim,
            theta=theta,
            max_levels=max_levels,
        )

    # Evaluate (mse[h, p_idx], share[h, p_idx]) for every p in p_sorted.
    head_mse = torch.zeros((h, len(p_sorted)), dtype=torch.float64)
    head_share = torch.zeros((h, len(p_sorted)), dtype=torch.float64)
    step = max(1, int(q_batch))
    use_masked = max_nodes_per_level is None and max_residuals_per_level is None
    if use_masked and keys.numel() * 4 <= 256 * 1024 * 1024:
        k_in, v_in = keys.float(), values.float()
    else:
        k_in, v_in = keys, values

    for idx, p_val in enumerate(p_sorted):
        sq_sum = torch.zeros((h,), device=queries.device, dtype=torch.float64)
        k_sum = torch.zeros((h,), device=queries.device, dtype=torch.float64)
        for qb in range(0, s_len, step):
            qe = min(s_len, qb + step)
            q_sl = queries[:, qb:qe]
            ends_sl = ends[qb:qe]
            dense_sl = dense_outputs[:, qb:qe]
            if use_masked:
                out, st = masked_zha_attention(
                    q_sl,
                    k_in,
                    v_in,
                    levels,
                    ends_sl,
                    chunk=chunk,
                    scale=scale,
                    p=p_val,
                    window=window,
                    emit_residuals=emit_residuals,
                    residual_gate=residual_gate if emit_residuals else 0.0,
                )
                assert st.per_head_exact_keys is not None
                k_sum += st.per_head_exact_keys.double()
            else:
                routing = select_blocks_and_residuals(
                    q_sl,
                    levels,
                    ends=ends_sl,
                    chunk=chunk,
                    p=p_val,
                    groups=groups,
                    scale=scale,
                    window=window,
                    max_nodes_per_level=max_nodes_per_level,
                    max_residuals_per_level=max_residuals_per_level,
                    gqa_pooled_selection=False,
                    emit_residuals=emit_residuals,
                )
                out = zha_v_attention_pytorch(
                    q_sl,
                    keys,
                    values,
                    routing,
                    chunk=chunk,
                    scale=scale,
                    residual_gate=residual_gate if emit_residuals else 0.0,
                )
                k_sum += (
                    (routing.leaf_block_ids >= 0).sum(dim=(-1, -2)) * chunk
                    + (routing.local_token_ids >= 0).sum(dim=(-1, -2))
                    + (qe - qb)
                ).double()
            sq_sum += (out.float() - dense_sl.float()).pow(2).sum(dim=(-1, -2)).double()
        head_mse[:, idx] = (sq_sum / float(s_len * d)).cpu()
        head_share[:, idx] = (k_sum / avail_per_head).cpu()

    # Greedy marginal-utility knapsack: start at lowest p index per head.
    chosen_idx = [0] * h
    cur_total_share = float(head_share[:, 0].mean().item())

    while True:
        best_gain_per_cost = 0.0
        best_move: Optional[tuple[int, int, float]] = None
        for head_i in range(h):
            cur_i = chosen_idx[head_i]
            for nxt_i in range(cur_i + 1, len(p_sorted)):
                d_share = (float(head_share[head_i, nxt_i] - head_share[head_i, cur_i])) / h
                if cur_total_share + d_share > target_key_share + 1e-12:
                    continue
                d_mse = float(head_mse[head_i, cur_i] - head_mse[head_i, nxt_i])
                if d_mse <= 0.0:
                    continue
                ratio = d_mse / max(d_share, 1e-9)
                if ratio > best_gain_per_cost:
                    best_gain_per_cost = ratio
                    best_move = (head_i, nxt_i, d_share)

        if best_move is None:
            break
        hi, ni, ds = best_move
        chosen_idx[hi] = ni
        cur_total_share += ds

    head_p = torch.tensor([p_sorted[i] for i in chosen_idx], device=queries.device, dtype=torch.float32)
    cal_mse = sum(float(head_mse[i, chosen_idx[i]]) for i in range(h)) / h

    # Find best uniform p within budget for comparison.
    uniform_shares = [float(head_share[:, j].mean().item()) for j in range(len(p_sorted))]
    uniform_mses = [float(head_mse[:, j].mean().item()) for j in range(len(p_sorted))]
    closest_u = min(range(len(p_sorted)), key=lambda j: abs(uniform_shares[j] - cur_total_share))

    summary: dict[str, object] = {
        "p_grid": list(p_sorted),
        "target_key_share": float(target_key_share),
        "achieved_key_share": float(cur_total_share),
        "calibrated_mean_mse": float(cal_mse),
        "closest_uniform_p": float(p_sorted[closest_u]),
        "closest_uniform_share": float(uniform_shares[closest_u]),
        "closest_uniform_mse": float(uniform_mses[closest_u]),
        "chosen_head_p": [float(x) for x in head_p.tolist()],
    }
    return head_p, summary
