"""Exact PyTorch reference attention for ZHA and ZHA-V (with pruned value residuals)."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from zhav.routing import RoutingOutput


def zha_v_attention_pytorch(
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    routing: RoutingOutput,
    chunk: int,
    scale: float,
    residual_gate: float | Tensor = 1.0,
    adaptive_gate_beta: float = 0.0,
) -> Tensor:
    """Compute exact ZHA / ZHA-V sparse attention over selected tokens and pruned residuals.

    Args:
        query: Query tensor ``[H, Q, D]``.
        keys: Full key cache ``[KV, K_len, D]``.
        values: Full value cache ``[KV, K_len, D]``.
        routing: Output from :func:`zhav.routing.select_blocks_and_residuals`.
        chunk: Leaf block size.
        scale: Attention logit scaling factor.
        residual_gate: Multiplicative weight on residual probabilities before joint softmax
            normalization (implemented as ``+ log(residual_gate)`` in logit space). Set to
            ``0.0`` to disable residuals and reproduce vanilla ZHA.

    Returns:
        Attention output tensor of shape ``[H, Q, D]`` matching ``query.dtype``.
    """
    h, q_len, d = query.shape
    kv, k_len, _ = keys.shape
    groups = h // kv
    device = query.device

    blk = routing.leaf_block_ids
    if blk.shape[-1] > 0:
        offsets = torch.arange(chunk, device=device, dtype=torch.long)
        leaf_tokens = (1 + blk[:, :, :, None] * chunk + offsets[None, None, None, :]).reshape(h, q_len, -1)
        leaf_valid = (blk[:, :, :, None] >= 0).expand(-1, -1, -1, chunk).reshape(h, q_len, -1)
        leaf_tokens = torch.where(leaf_valid, leaf_tokens, torch.full_like(leaf_tokens, -1))
    else:
        leaf_tokens = torch.empty((h, q_len, 0), device=device, dtype=torch.long)

    exact_ids = torch.cat((routing.sink_ids, leaf_tokens, routing.local_token_ids), dim=-1)
    exact_valid = (exact_ids >= 0) & (exact_ids < k_len)
    safe_ids = exact_ids.clamp(min=0, max=k_len - 1)

    kv_idx = (torch.arange(h, device=device) // groups)[:, None, None]
    k_sel = keys[kv_idx, safe_ids].float()  # [H, Q, S, D]
    v_sel = values[kv_idx, safe_ids].float()

    exact_logits = torch.einsum("hqd,hqsd->hqs", query.float(), k_sel) * scale
    exact_logits = exact_logits.masked_fill(~exact_valid, float("-inf"))

    use_res = routing.residual_scores is not None and routing.residual_values is not None
    if isinstance(residual_gate, (int, float)):
        use_res = use_res and (residual_gate > 0.0)
        gate_log: float | Tensor = math.log(residual_gate) if residual_gate > 0.0 else float("-inf")
    else:
        g = residual_gate.to(device=device, dtype=torch.float32)
        use_res = use_res and bool((g > 0.0).any())
        g_log = torch.where(g > 0.0, g.clamp_min(1e-30).log(), torch.full_like(g, float("-inf")))
        gate_log = g_log.view(h, 1, 1) if g.ndim == 1 else g_log

    if use_res:
        res_scores = routing.residual_scores.float() + gate_log
        if adaptive_gate_beta > 0.0:
            m_ex = exact_logits.max(dim=-1, keepdim=True).values
            safe_m = torch.where(torch.isfinite(m_ex), m_ex, torch.zeros_like(m_ex))
            l_ex = torch.where(
                torch.isfinite(exact_logits), torch.exp(exact_logits - safe_m), torch.zeros_like(exact_logits)
            ).sum(dim=-1, keepdim=True)
            p_max_ex = (1.0 / l_ex.clamp_min(1.0)).clamp(0.0, 1.0)
            ada_log = torch.where(
                p_max_ex < 1.0 - 1e-30,
                float(adaptive_gate_beta) * (1.0 - p_max_ex).clamp_min(1e-30).log(),
                torch.full_like(p_max_ex, float("-inf")),
            )
            res_scores = res_scores + ada_log
        res_valid = torch.isfinite(res_scores)
        res_scores = torch.where(res_valid, res_scores, torch.full_like(res_scores, float("-inf")))
        res_vals = routing.residual_values.float()
        res_vals = torch.where(res_valid[..., None], res_vals, torch.zeros_like(res_vals))

        all_logits = torch.cat((exact_logits, res_scores), dim=-1)
        all_vals = torch.cat((v_sel, res_vals), dim=-2)
    else:
        all_logits = exact_logits
        all_vals = v_sel

    probs = all_logits.softmax(dim=-1)
    out = torch.einsum("hqs,hqsd->hqd", probs, all_vals)
    return out.to(query.dtype)
