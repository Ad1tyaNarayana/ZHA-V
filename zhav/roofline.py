"""Analytical (modeled, not measured) worker-aware H100 roofline speed model following Zyphra (arXiv:2610.42112v2, App. D).

Models single-layer decode latency (batch size B=1) for:
- Dense attention (split-KV partial + merge)
- Flat 1-level micro-block sparse attention (Qwen4 QSA / Quest proxy)
- ZHA (hierarchical tree routing + exact sparse attention + amortized tree maintenance)
- ZHA-V (adds residual value-tree maintenance and pruned-node LSE merge stage Phi_res)

Also supports fitting per-level empirical power-law scaling c_l * T^alpha_l from logged
``*.traces.jsonl`` decode traces to extrapolate from 16K up to 10M tokens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass(frozen=True)
class RooflineHardware:
    """Hardware spec and effective kernel parameters (default: NVIDIA H100 SXM5)."""

    name: str = "H100_SXM5"
    n_sm: int = 132
    # Effective compute (FLOP/s) and HBM3 bandwidth (bytes/s)
    p_tensor_bf16: float = 750e12     # effective BF16 Tensor Core rate (~76% of 989 TF)
    p_scalar_fp32: float = 50e12      # effective FP32 vector rate (~75% of 67 TF)
    bw_hbm: float = 2.8e12            # effective HBM3 bandwidth (~84% of 3.35 TB/s)
    # Launch overhead (seconds) & per-block wave latency (seconds)
    launch_us: float = 3.5
    tau_routing_us: float = 1.8
    tau_scan_us: float = 1.4
    tau_attn_us: float = 3.2
    tau_res_us: float = 1.5
    # Residency / occupancy (blocks per SM) and tile sizes
    c_routing: int = 2
    c_scan: int = 2
    c_attn: int = 1
    kappa_routing: int = 128          # R * K_l items per routing block
    kappa_scan: int = 512             # frontier items per scan block
    kappa_split: int = 4096           # dense split-KV chunk size


def _stage_time(
    flops: float,
    bytes_tx: float,
    n_tiles: int,
    tau_us: float,
    occ: int,
    p_eff: float,
    hw: RooflineHardware,
) -> float:
    waves = math.ceil(max(1, n_tiles) / (hw.n_sm * occ))
    t_waves = waves * (tau_us * 1e-6)
    t_comp = flops / p_eff
    t_mem = bytes_tx / hw.bw_hbm
    return max(t_waves, t_comp, t_mem)


def model_dense_decode(
    t_len: int,
    hw: RooflineHardware = RooflineHardware(),
    h_q: int = 16,
    h_kv: int = 2,
    d: int = 256,
    s_qkv: int = 2,
    s_accum: int = 4,
) -> float:
    """Modeled dense split-KV decode latency (ms) for one attention layer at B=1."""
    splits = max(1, math.ceil(t_len / hw.kappa_split))
    # Partial stage: 1 grouped query tile per KV head * splits
    n_tiles_p = h_kv * splits
    flops_p = 2.0 * h_q * (2 * d) * t_len
    bytes_p = s_qkv * (2 * d) * h_kv * t_len + h_q * (s_qkv * d + s_accum * splits * (d + 2))
    phi_p = _stage_time(flops_p, bytes_p, n_tiles_p, hw.tau_attn_us, hw.c_attn, hw.p_tensor_bf16, hw)

    # Merge stage
    n_tiles_m = h_q
    flops_m = h_q * (2 * splits * d + 3 * splits - 1)
    bytes_m = h_q * (s_accum * splits * (d + 2) + s_qkv * d)
    phi_m = _stage_time(flops_m, bytes_m, n_tiles_m, hw.tau_scan_us, hw.c_scan, hw.p_scalar_fp32, hw)

    total_s = 2.0 * (hw.launch_us * 1e-6) + phi_p + phi_m
    return total_s * 1000.0


def model_flat_qsa_decode(
    t_len: int,
    hw: RooflineHardware = RooflineHardware(),
    h_q: int = 16,
    h_kv: int = 2,
    d: int = 256,
    block_size: int = 4,
    top_blocks: int = 512,
    s_qkv: int = 2,
) -> float:
    """Modeled 1-level flat micro-block indexer + sparse decode (Qwen4 QSA / Quest proxy, ms)."""
    n_blk = max(1, t_len // block_size)
    # 1. Flat indexer scan over all n_blk pooled block keys
    n_tiles_idx = h_kv * math.ceil(n_blk / hw.kappa_routing)
    flops_idx = 2.0 * h_q * d * n_blk
    bytes_idx = h_kv * n_blk * d * s_qkv + h_q * n_blk * 4
    phi_idx = _stage_time(flops_idx, bytes_idx, n_tiles_idx, hw.tau_routing_us, hw.c_routing, hw.p_tensor_bf16, hw)

    # 2. Top-K scan + 3. Exact sparse attention over selected tokens
    phi_scan = _stage_time(h_q * n_blk * 4.0, h_q * n_blk * 4.0, h_q, hw.tau_scan_us, hw.c_scan, hw.p_scalar_fp32, hw)
    k_sel = min(t_len, top_blocks * block_size + 128)
    flops_a = 2.0 * h_q * (2 * d) * k_sel
    bytes_a = s_qkv * (2 * d) * h_kv * k_sel + h_q * (2 * s_qkv * d)
    phi_a = _stage_time(flops_a, bytes_a, h_kv, hw.tau_attn_us, hw.c_attn, hw.p_tensor_bf16, hw)

    total_s = 3.0 * (hw.launch_us * 1e-6) + phi_idx + phi_scan + phi_a
    return total_s * 1000.0


def model_zhav_decode(
    t_len: int,
    level_candidates: list[float],
    exact_tokens: float,
    residual_nodes: float = 0.0,
    hw: RooflineHardware = RooflineHardware(),
    h_q: int = 16,
    h_kv: int = 2,
    d: int = 256,
    r: int = 16,
    chunk: int = 4,
    s_qkv: int = 2,
    has_values_in_tree: bool = True,
) -> float:
    """Modeled ZHA (``residual_nodes=0``) or ZHA-V decode latency (ms) for one layer at B=1."""
    # Amortized tree maintenance: 1 completed node every C^(l+1) tokens
    t_tree = 0.0
    v_mult = 2.0 if has_values_in_tree else 1.0
    for li in range(len(level_candidates)):
        freq = 1.0 / (chunk ** (li + 1))
        bytes_node = h_kv * r * d * s_qkv * (chunk + 1) * v_mult
        t_lvl_upd = max(hw.launch_us * 1e-6, bytes_node / hw.bw_hbm)
        t_tree += freq * t_lvl_upd

    total_s = t_tree
    # Serial top-down levels: routing + scan per level
    for cand_per_head in level_candidates:
        k_l = max(1.0, cand_per_head)
        n_tiles_r = h_kv * math.ceil((r * k_l) / hw.kappa_routing)
        flops_r = 2.0 * h_q * r * k_l * d
        bytes_r = h_kv * r * k_l * d * s_qkv + h_q * k_l * 4.0
        phi_r = _stage_time(flops_r, bytes_r, n_tiles_r, hw.tau_routing_us, hw.c_routing, hw.p_tensor_bf16, hw)

        n_tiles_s = h_q * math.ceil(k_l / hw.kappa_scan)
        phi_s = _stage_time(h_q * k_l * 6.0, h_q * k_l * 8.0, n_tiles_s, hw.tau_scan_us, hw.c_scan, hw.p_scalar_fp32, hw)
        total_s += 2.0 * (hw.launch_us * 1e-6) + phi_r + phi_s

    # Final exact attention over retained leaf tokens + sink + current chunk
    k0 = max(1.0, exact_tokens)
    flops_a = 2.0 * h_q * (2 * d) * k0
    bytes_a = s_qkv * (2 * d) * h_kv * k0 + h_q * (2 * s_qkv * d)
    phi_a = _stage_time(flops_a, bytes_a, h_kv, hw.tau_attn_us, hw.c_attn, hw.p_tensor_bf16, hw)
    total_s += (hw.launch_us * 1e-6) + phi_a

    # ZHA-V pruned residual LSE merge stage
    if residual_nodes > 0.0:
        m_res = residual_nodes
        flops_res = 2.0 * h_q * m_res * d
        bytes_res = h_q * m_res * (d * s_qkv + 4.0)
        phi_res = _stage_time(flops_res, bytes_res, h_q, hw.tau_res_us, hw.c_scan, hw.p_scalar_fp32, hw)
        total_s += (hw.launch_us * 1e-6) + phi_res

    return total_s * 1000.0


def fit_power_law_scaling(
    traces: Iterable[list[int]],
    n_levels: int,
    h_q: int = 16,
) -> dict[str, list[tuple[float, float]] | tuple[float, float]]:
    """Fit ``c * T^alpha`` in log-log space from ``AuditHookBase.decode_trace()`` rows.

    Each trace row has ``[k_len, exact_keys, residual_nodes, cand_L0, sel_L0, ...]`` summed over heads.
    Returns per-head ``(c, alpha)`` fits for ``exact_tokens``, ``residual_nodes``, and ``level_candidates``.
    """
    xs: list[float] = []
    exact_ys: list[float] = []
    res_ys: list[float] = []
    cand_ys: list[list[float]] = [[] for _ in range(n_levels)]

    for row in traces:
        if len(row) < 3 or row[0] < 256:
            continue
        xs.append(math.log(float(row[0])))
        exact_ys.append(math.log(max(1.0, float(row[1]) / h_q)))
        res_ys.append(math.log(max(1.0, float(row[2]) / h_q)))
        for li in range(n_levels):
            c_idx = 3 + 2 * li
            val = float(row[c_idx]) / h_q if c_idx < len(row) else 1.0
            cand_ys[li].append(math.log(max(1.0, val)))

    def _fit_xy(log_y: list[float]) -> tuple[float, float]:
        if len(xs) < 4:
            return (1.0, 0.35)
        mx = sum(xs) / len(xs)
        my = sum(log_y) / len(log_y)
        den = sum((x - mx) ** 2 for x in xs)
        if den <= 1e-12:
            return (math.exp(my), 0.0)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, log_y)) / den
        slope = max(0.0, min(1.0, slope))
        intercept = my - slope * mx
        return (math.exp(intercept), slope)

    return {
        "exact_tokens": _fit_xy(exact_ys),
        "residual_nodes": _fit_xy(res_ys),
        "level_candidates": [_fit_xy(cy) for cy in cand_ys],
    }
