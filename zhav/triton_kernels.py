"""Sync-free Triton kernels for ZHA-V node scoring and GQA block-sparse decode.

Includes:
1. ``node_scores_argmax_triton``: Fused score + argmax across R reference queries.
2. ``block_sparse_zhav_attention_triton``: Per-head FlashDecoding over contiguous C-token
   leaf blocks, sink/local tokens, and pruned coarse value residuals.
3. ``gqa_block_sparse_zhav_attention_triton``: GQA-grouped Tensor-Core decode kernel that
   loads each contiguous C-token KV block once per KV group (cutting HBM traffic by up to
   ``GROUP``x, e.g. 8x on Qwen3.5-35B-A3B), followed by exact per-head LSE residual merge.

Safely falls back to PyTorch reference implementations on CPU/MPS or when Triton is absent.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _node_scores_argmax_kernel(
        Q,
        K_MEAN,
        BIAS,
        CAND,
        OUT_SCORE,
        OUT_REF,
        N,
        C_LEN,
        D: tl.constexpr,
        R: tl.constexpr,
        GROUP: tl.constexpr,
        qs0,
        qs1,
        qs2,
        ms0,
        ms1,
        ms2,
        ms3,
        bs0,
        bs1,
        bs2,
        cs0,
        cs1,
        cs2,
        SCALE: tl.constexpr,
        BN: tl.constexpr,
        BD: tl.constexpr,
    ):
        h = tl.program_id(0)
        q = tl.program_id(1)
        blk = tl.program_id(2)
        kv = h // GROUP
        q_count = tl.num_programs(1)

        d = tl.arange(0, BD)
        slot = blk * BN + tl.arange(0, BN)
        ids = tl.load(CAND + h * cs0 + q * cs1 + slot * cs2, mask=slot < C_LEN, other=-1)
        valid = (slot < C_LEN) & (ids >= 0) & (ids < N)
        safe = tl.maximum(ids, 0)

        qv = tl.load(Q + h * qs0 + q * qs1 + d * qs2, mask=d < D, other=0.0).to(tl.float32)

        best = tl.full((BN,), -float("inf"), tl.float32)
        best_r = tl.zeros((BN,), tl.int32)
        for r in tl.static_range(R):
            k_vec = tl.load(
                K_MEAN + kv * ms0 + safe[:, None] * ms1 + r * ms2 + d[None, :] * ms3,
                mask=valid[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            b_val = tl.load(
                BIAS + kv * bs0 + safe * bs1 + r * bs2,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            sc = tl.sum(k_vec * qv[None, :], axis=1) * SCALE + b_val
            better = valid & (sc > best)
            best = tl.where(better, sc, best)
            best_r = tl.where(better, r, best_r)

        out_off = (h * q_count + q) * C_LEN + slot
        tl.store(OUT_SCORE + out_off, tl.where(valid, best, -float("inf")), mask=slot < C_LEN)
        tl.store(OUT_REF + out_off, best_r.to(tl.int64), mask=slot < C_LEN)

    @triton.jit
    def _block_sparse_zhav_decode_kernel(
        Q,
        K,
        V,
        LEAF_BLK,
        EXTRA_IDS,
        RES_S,
        RES_V,
        OUT,
        N,
        B_LEAF,
        S_EXTRA,
        M_RES,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        GROUP: tl.constexpr,
        HAS_RES: tl.constexpr,
        LOG_GATE: tl.constexpr,
        ADAPTIVE_BETA: tl.constexpr,
        SCALE: tl.constexpr,
        qs0,
        qs1,
        qs2,
        ks0,
        ks1,
        ks2,
        vs0,
        vs1,
        vs2,
        lbs0,
        lbs1,
        lbs2,
        exs0,
        exs1,
        exs2,
        rss0,
        rss1,
        rss2,
        rvs0,
        rvs1,
        rvs2,
        rvs3,
        B_BLK: tl.constexpr,
        BK_LEAF: tl.constexpr,
        BK_EXTRA: tl.constexpr,
        BR: tl.constexpr,
        BD: tl.constexpr,
    ):
        h = tl.program_id(0)
        q = tl.program_id(1)
        q_count = tl.num_programs(1)
        kv = h // GROUP

        d = tl.arange(0, BD)
        qv = tl.load(Q + h * qs0 + q * qs1 + d * qs2, mask=d < D, other=0.0).to(tl.float32)

        m = tl.full((), -float("inf"), tl.float32)
        l = tl.full((), 0.0, tl.float32)
        acc = tl.full((BD,), 0.0, tl.float32)

        # 1. Contiguous CHUNK-token leaf blocks (B_BLK blocks per loop step, zero tl.reshape).
        flat = tl.arange(0, BK_LEAF)
        b_off_in_step = flat // CHUNK
        c_idx = flat % CHUNK
        for b_start in range(0, B_LEAF, B_BLK):
            b_idx = b_start + b_off_in_step
            blk_ids = tl.load(
                LEAF_BLK + h * lbs0 + q * lbs1 + b_idx * lbs2,
                mask=b_idx < B_LEAF,
                other=-1,
            )
            tok_ids = 1 + tl.maximum(blk_ids, 0) * CHUNK + c_idx
            valid_tok = (b_idx < B_LEAF) & (blk_ids >= 0) & (tok_ids < N)
            safe_tok = tl.where(valid_tok, tok_ids, 0)

            kvs = tl.load(
                K + kv * ks0 + safe_tok[:, None] * ks1 + d[None, :] * ks2,
                mask=valid_tok[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            score = tl.sum(kvs * qv[None, :], axis=1) * SCALE
            score = tl.where(valid_tok, score, -float("inf"))

            blk_m = tl.max(score, axis=0)
            new_m = tl.maximum(m, blk_m)
            safe_m = tl.where(new_m > -1e20, new_m, 0.0)
            safe_score = tl.where(valid_tok, score, safe_m - 1e6)
            alpha = tl.where(m > -1e20, tl.exp(m - safe_m), 0.0)
            p = tl.where(valid_tok, tl.exp(safe_score - safe_m), 0.0)
            vals = tl.load(
                V + kv * vs0 + safe_tok[:, None] * vs1 + d[None, :] * vs2,
                mask=valid_tok[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * vals, axis=0)
            l = l * alpha + tl.sum(p, axis=0)
            m = new_m

        # 2. Sink + local window tokens.
        e_offs = tl.arange(0, BK_EXTRA)
        for e_start in range(0, S_EXTRA, BK_EXTRA):
            slot = e_start + e_offs
            ids = tl.load(
                EXTRA_IDS + h * exs0 + q * exs1 + slot * exs2,
                mask=slot < S_EXTRA,
                other=-1,
            )
            valid_tok = (slot < S_EXTRA) & (ids >= 0) & (ids < N)
            safe_tok = tl.maximum(ids, 0)

            kvs = tl.load(
                K + kv * ks0 + safe_tok[:, None] * ks1 + d[None, :] * ks2,
                mask=valid_tok[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            score = tl.sum(kvs * qv[None, :], axis=1) * SCALE
            score = tl.where(valid_tok, score, -float("inf"))

            blk_m = tl.max(score, axis=0)
            new_m = tl.maximum(m, blk_m)
            safe_m = tl.where(new_m > -1e20, new_m, 0.0)
            safe_score = tl.where(valid_tok, score, safe_m - 1e6)
            alpha = tl.where(m > -1e20, tl.exp(m - safe_m), 0.0)
            p = tl.where(valid_tok, tl.exp(safe_score - safe_m), 0.0)
            vals = tl.load(
                V + kv * vs0 + safe_tok[:, None] * vs1 + d[None, :] * vs2,
                mask=valid_tok[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * vals, axis=0)
            l = l * alpha + tl.sum(p, axis=0)
            m = new_m

        # 3. Coarse pruned value residuals fused into the same online-softmax state.
        if HAS_RES:
            if ADAPTIVE_BETA > 0.0:
                p_max_ex = tl.minimum(tl.maximum(1.0 / tl.maximum(l, 1.0), 0.0), 1.0)
                ada_log = tl.where(
                    p_max_ex < 1.0 - 1e-30,
                    ADAPTIVE_BETA * tl.log(tl.maximum(1.0 - p_max_ex, 1e-30)),
                    -float("inf"),
                )
            else:
                ada_log = 0.0
            r_offs = tl.arange(0, BR)
            for r_start in range(0, M_RES, BR):
                r_slot = r_start + r_offs
                r_sc = tl.load(
                    RES_S + h * rss0 + q * rss1 + r_slot * rss2,
                    mask=r_slot < M_RES,
                    other=-float("inf"),
                ).to(tl.float32)
                r_valid = (r_slot < M_RES) & (r_sc > -1e20) & (ada_log > -1e20)
                r_sc = tl.where(r_valid, r_sc + LOG_GATE + ada_log, -float("inf"))

                blk_m = tl.max(r_sc, axis=0)
                new_m = tl.maximum(m, blk_m)
                safe_m = tl.where(new_m > -1e20, new_m, 0.0)
                safe_r_sc = tl.where(r_valid, r_sc, safe_m - 1e6)
                alpha = tl.where(m > -1e20, tl.exp(m - safe_m), 0.0)
                p = tl.where(r_valid, tl.exp(safe_r_sc - safe_m), 0.0)
                r_vals = tl.load(
                    RES_V + h * rvs0 + q * rvs1 + r_slot[:, None] * rvs2 + d[None, :] * rvs3,
                    mask=r_valid[:, None] & (d[None, :] < D),
                    other=0.0,
                ).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * r_vals, axis=0)
                l = l * alpha + tl.sum(p, axis=0)
                m = new_m

        out_val = acc / tl.maximum(l, 1e-30)
        tl.store(OUT + (h * q_count + q) * D + d, out_val, mask=d < D)

    @triton.jit
    def _gqa_kv_exact_attention_kernel(
        Q,
        K,
        V,
        UNION_BLK,
        MEMBER,
        EXTRA_IDS,
        OUT,
        LSE,
        L_EXACT,
        N,
        B_LEAF,
        S_EXTRA,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        GROUP: tl.constexpr,
        GROUP_PAD: tl.constexpr,
        SCALE: tl.constexpr,
        qs0,
        qs1,
        qs2,
        ks0,
        ks1,
        ks2,
        vs0,
        vs1,
        vs2,
        us0,
        us1,
        us2,
        ms0,
        ms1,
        ms2,
        ms3,
        exs0,
        exs1,
        exs2,
        B_BLK: tl.constexpr,
        BK_LEAF: tl.constexpr,
        BK_EXTRA: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Faithful GQA decode: load the union of the group's leaf blocks ONCE, apply per-head masks.

        Per-head selection is preserved (Zyphra fn. 7): ``MEMBER[kv, q, g, u]`` says whether
        union block ``u`` belongs to head ``g``'s own selection.
        """
        kv = tl.program_id(0)
        q = tl.program_id(1)
        q_count = tl.num_programs(1)

        g_offs = tl.arange(0, GROUP_PAD)
        g_valid = g_offs < GROUP
        d = tl.arange(0, BD)
        h_ids = kv * GROUP + g_offs

        qv = tl.load(
            Q + h_ids[:, None] * qs0 + q * qs1 + d[None, :] * qs2,
            mask=g_valid[:, None] & (d[None, :] < D),
            other=0.0,
        ).to(tl.float32)

        m = tl.full((GROUP_PAD,), -float("inf"), tl.float32)
        l = tl.full((GROUP_PAD,), 0.0, tl.float32)
        acc = tl.full((GROUP_PAD, BD), 0.0, tl.float32)

        h0 = kv * GROUP
        flat = tl.arange(0, BK_LEAF)
        b_off_in_step = flat // CHUNK
        c_idx = flat % CHUNK

        for b_start in range(0, B_LEAF, B_BLK):
            b_idx = b_start + b_off_in_step
            blk_ids = tl.load(
                UNION_BLK + kv * us0 + q * us1 + b_idx * us2,
                mask=b_idx < B_LEAF,
                other=-1,
            )
            tok_ids = 1 + tl.maximum(blk_ids, 0) * CHUNK + c_idx
            valid_tok = (b_idx < B_LEAF) & (blk_ids >= 0) & (tok_ids < N)
            safe_tok = tl.where(valid_tok, tok_ids, 0)
            mem = tl.load(
                MEMBER + kv * ms0 + q * ms1 + g_offs[:, None] * ms2 + b_idx[None, :] * ms3,
                mask=g_valid[:, None] & (b_idx[None, :] < B_LEAF),
                other=0,
            )
            use = (mem != 0) & valid_tok[None, :]

            kvs = tl.load(
                K + kv * ks0 + safe_tok[:, None] * ks1 + d[None, :] * ks2,
                mask=valid_tok[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            scores = tl.dot(qv, tl.trans(kvs)) * SCALE
            scores = tl.where(use, scores, -float("inf"))

            blk_m = tl.max(scores, axis=1)
            new_m = tl.maximum(m, blk_m)
            safe_m = tl.where(new_m > -1e20, new_m, 0.0)
            safe_scores = tl.where(use, scores, safe_m[:, None] - 1e6)
            alpha = tl.where(m > -1e20, tl.exp(m - safe_m), 0.0)
            p = tl.where(use, tl.exp(safe_scores - safe_m[:, None]), 0.0)
            vals = tl.load(
                V + kv * vs0 + safe_tok[:, None] * vs1 + d[None, :] * vs2,
                mask=valid_tok[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha[:, None] + tl.dot(p, vals)
            l = l * alpha + tl.sum(p, axis=1)
            m = new_m

        e_offs = tl.arange(0, BK_EXTRA)
        for e_start in range(0, S_EXTRA, BK_EXTRA):
            slot = e_start + e_offs
            ids = tl.load(
                EXTRA_IDS + h0 * exs0 + q * exs1 + slot * exs2,
                mask=slot < S_EXTRA,
                other=-1,
            )
            valid_tok = (slot < S_EXTRA) & (ids >= 0) & (ids < N)
            safe_tok = tl.maximum(ids, 0)

            kvs = tl.load(
                K + kv * ks0 + safe_tok[:, None] * ks1 + d[None, :] * ks2,
                mask=valid_tok[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            scores = tl.dot(qv, tl.trans(kvs)) * SCALE
            scores = tl.where(valid_tok[None, :], scores, -float("inf"))

            blk_m = tl.max(scores, axis=1)
            new_m = tl.maximum(m, blk_m)
            safe_m = tl.where(new_m > -1e20, new_m, 0.0)
            safe_scores = tl.where(valid_tok[None, :], scores, safe_m[:, None] - 1e6)
            alpha = tl.where(m > -1e20, tl.exp(m - safe_m), 0.0)
            p = tl.where(valid_tok[None, :], tl.exp(safe_scores - safe_m[:, None]), 0.0)
            vals = tl.load(
                V + kv * vs0 + safe_tok[:, None] * vs1 + d[None, :] * vs2,
                mask=valid_tok[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha[:, None] + tl.dot(p, vals)
            l = l * alpha + tl.sum(p, axis=1)
            m = new_m

        out_vals = acc / tl.maximum(l[:, None], 1e-30)
        lse_vals = tl.where(l > 0.0, m + tl.log(tl.maximum(l, 1e-30)), -float("inf"))
        tl.store(
            OUT + (h_ids[:, None] * q_count + q) * D + d[None, :],
            out_vals,
            mask=g_valid[:, None] & (d[None, :] < D),
        )
        tl.store(
            LSE + h_ids * q_count + q,
            lse_vals,
            mask=g_valid,
        )
        tl.store(
            L_EXACT + h_ids * q_count + q,
            l,
            mask=g_valid,
        )

    @triton.jit
    def _merge_residuals_kernel(
        OUT,
        LSE,
        RES_S,
        RES_V,
        M_RES,
        D: tl.constexpr,
        LOG_GATE: tl.constexpr,
        rss0,
        rss1,
        rss2,
        rvs0,
        rvs1,
        rvs2,
        rvs3,
        BR: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Exact per-head online-softmax merge of pruned coarse value summaries."""
        h = tl.program_id(0)
        q = tl.program_id(1)
        q_count = tl.num_programs(1)
        d = tl.arange(0, BD)

        m = tl.load(LSE + h * q_count + q).to(tl.float32)
        l = tl.where(m > -1e20, 1.0, 0.0)
        acc = tl.load(OUT + (h * q_count + q) * D + d, mask=d < D, other=0.0).to(tl.float32)

        r_offs = tl.arange(0, BR)
        for r_start in range(0, M_RES, BR):
            r_slot = r_start + r_offs
            r_sc = tl.load(
                RES_S + h * rss0 + q * rss1 + r_slot * rss2,
                mask=r_slot < M_RES,
                other=-float("inf"),
            ).to(tl.float32)
            r_valid = (r_slot < M_RES) & (r_sc > -1e20)
            r_sc = tl.where(r_valid, r_sc + LOG_GATE, -float("inf"))

            blk_m = tl.max(r_sc, axis=0)
            new_m = tl.maximum(m, blk_m)
            safe_m = tl.where(new_m > -1e20, new_m, 0.0)
            safe_r_sc = tl.where(r_valid, r_sc, safe_m - 1e6)
            alpha = tl.where(m > -1e20, tl.exp(m - safe_m), 0.0)
            p = tl.where(r_valid, tl.exp(safe_r_sc - safe_m), 0.0)
            r_vals = tl.load(
                RES_V + h * rvs0 + q * rvs1 + r_slot[:, None] * rvs2 + d[None, :] * rvs3,
                mask=r_valid[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * r_vals, axis=0)
            l = l * alpha + tl.sum(p, axis=0)
            m = new_m

        out_val = acc / tl.maximum(l, 1e-30)
        tl.store(OUT + (h * q_count + q) * D + d, out_val, mask=d < D)


def node_scores_argmax_triton(
    query: Tensor,
    k_mean: Tensor,
    bias: Tensor,
    candidates: Tensor,
    groups: int,
    scale: float,
    block_n: int = 8,
) -> tuple[Tensor, Tensor]:
    """Triton fused node scoring + argmax across reference queries (falls back to PyTorch)."""
    if not (HAS_TRITON and query.is_cuda):
        from zhav.routing import score_candidates_pytorch

        return score_candidates_pytorch(query, k_mean, bias, candidates, groups, scale)

    h, q_len, d = query.shape
    _, n_nodes, r_count, _ = k_mean.shape
    c_len = candidates.shape[-1]
    out_score = torch.empty((h, q_len, c_len), device=query.device, dtype=torch.float32)
    out_ref = torch.empty((h, q_len, c_len), device=query.device, dtype=torch.long)
    if c_len == 0 or n_nodes == 0:
        out_score.fill_(float("-inf"))
        out_ref.zero_()
        return out_score, out_ref

    bd = max(16, triton.next_power_of_2(d))
    grid = (h, q_len, triton.cdiv(c_len, block_n))
    _node_scores_argmax_kernel[grid](
        query,
        k_mean,
        bias,
        candidates,
        out_score,
        out_ref,
        n_nodes,
        c_len,
        d,
        r_count,
        groups,
        *query.stride(),
        *k_mean.stride(),
        *bias.stride(),
        *candidates.stride(),
        scale,
        block_n,
        bd,
        num_warps=4,
    )
    return out_score, out_ref


def _apply_residual_gate(res_scores: Tensor, residual_gate: float | Tensor) -> tuple[bool, Tensor, float]:
    """Resolve scalar or per-head residual gate without modifying Triton kernel signatures."""
    if isinstance(residual_gate, Tensor):
        g = residual_gate.to(device=res_scores.device, dtype=torch.float32)
        if not bool((g > 0.0).any()):
            return False, res_scores, 0.0
        g_log = torch.where(g > 0.0, g.clamp_min(1e-30).log(), torch.full_like(g, float("-inf")))
        if g.ndim == 1:
            g_log = g_log.view(-1, 1, 1)
        return True, (res_scores.float() + g_log).contiguous(), 0.0
    if residual_gate <= 0.0:
        return False, res_scores, 0.0
    return True, res_scores.contiguous(), math.log(residual_gate)


def block_sparse_zhav_attention_triton(
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    routing,
    chunk: int,
    scale: float,
    residual_gate: float | Tensor = 1.0,
    adaptive_gate_beta: float = 0.0,
) -> Tensor:
    """Per-head block-sparse ZHA-V Triton decode kernel (falls back to PyTorch on CPU/MPS)."""
    if not (HAS_TRITON and query.is_cuda):
        from zhav.attention import zha_v_attention_pytorch

        return zha_v_attention_pytorch(query, keys, values, routing, chunk, scale, residual_gate, adaptive_gate_beta)

    h, q_len, d = query.shape
    kv, n_len, _ = keys.shape
    groups = h // kv
    extra_ids = torch.cat((routing.sink_ids, routing.local_token_ids), dim=-1).contiguous()
    leaf_blk = routing.leaf_block_ids.contiguous()

    has_res = (
        routing.residual_scores is not None
        and routing.residual_values is not None
        and routing.residual_scores.shape[-1] > 0
    )
    if has_res:
        has_res, res_s, log_gate = _apply_residual_gate(routing.residual_scores, residual_gate)
    if has_res:
        res_v = routing.residual_values.contiguous()
        m_res = res_s.shape[-1]
    else:
        res_s = torch.empty((h, q_len, 1), device=query.device, dtype=torch.float32)
        res_v = torch.empty((h, q_len, 1, d), device=query.device, dtype=torch.float32)
        m_res = 0
        log_gate = 0.0

    out = torch.empty((h, q_len, d), device=query.device, dtype=torch.float32)
    bd = max(16, triton.next_power_of_2(d))
    b_blk = 4 if chunk <= 8 else 2
    bk_leaf = b_blk * chunk

    _block_sparse_zhav_decode_kernel[(h, q_len)](
        query,
        keys,
        values,
        leaf_blk,
        extra_ids,
        res_s,
        res_v,
        out,
        n_len,
        leaf_blk.shape[-1],
        extra_ids.shape[-1],
        m_res,
        d,
        chunk,
        groups,
        has_res,
        log_gate,
        float(adaptive_gate_beta),
        scale,
        *query.stride(),
        *keys.stride(),
        *values.stride(),
        *leaf_blk.stride(),
        *extra_ids.stride(),
        *res_s.stride(),
        *res_v.stride(),
        b_blk,
        bk_leaf,
        16,
        16,
        bd,
        num_warps=4,
    )
    return out.to(query.dtype)


def gqa_block_sparse_zhav_attention_triton(
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    routing,
    chunk: int,
    scale: float,
    residual_gate: float | Tensor = 1.0,
    adaptive_gate_beta: float = 0.0,
) -> Tensor:
    """Faithful GQA block-sparse ZHA-V decode (falls back to PyTorch on CPU/MPS).

    Heads keep their own selections; each KV group loads the union of its heads' leaf blocks
    once (built by :func:`zhav.routing.gqa_union_blocks`) and applies per-head masks.
    """
    if not (HAS_TRITON and query.is_cuda):
        from zhav.attention import zha_v_attention_pytorch

        return zha_v_attention_pytorch(query, keys, values, routing, chunk, scale, residual_gate, adaptive_gate_beta)

    from zhav.routing import gqa_union_blocks

    h, q_len, d = query.shape
    kv, n_len, _ = keys.shape
    groups = h // kv
    # tl.dot requires M >= 16 and K >= 16.
    group_pad = max(16, triton.next_power_of_2(groups))
    b_blk = max(2, triton.cdiv(16, chunk))
    bk_leaf = b_blk * chunk
    bk_extra = 16
    bd = max(16, triton.next_power_of_2(d))

    extra_ids = torch.cat((routing.sink_ids, routing.local_token_ids), dim=-1).contiguous()
    union_ids, member = gqa_union_blocks(routing.leaf_block_ids, groups)
    union_ids = union_ids.contiguous()
    member = member.to(torch.uint8).contiguous()

    out = torch.empty((h, q_len, d), device=query.device, dtype=torch.float32)
    lse = torch.empty((h, q_len), device=query.device, dtype=torch.float32)
    l_exact = torch.empty((h, q_len), device=query.device, dtype=torch.float32)

    _gqa_kv_exact_attention_kernel[(kv, q_len)](
        query,
        keys,
        values,
        union_ids,
        member,
        extra_ids,
        out,
        lse,
        l_exact,
        n_len,
        union_ids.shape[-1],
        extra_ids.shape[-1],
        d,
        chunk,
        groups,
        group_pad,
        scale,
        *query.stride(),
        *keys.stride(),
        *values.stride(),
        *union_ids.stride(),
        *member.stride(),
        *extra_ids.stride(),
        b_blk,
        bk_leaf,
        bk_extra,
        bd,
        num_warps=4,
    )

    has_res = (
        routing.residual_scores is not None
        and routing.residual_values is not None
        and routing.residual_scores.shape[-1] > 0
    )
    if has_res:
        has_res, res_s, log_gate = _apply_residual_gate(routing.residual_scores, residual_gate)
    if has_res:
        if adaptive_gate_beta > 0.0:
            p_max_ex = (1.0 / l_exact.clamp_min(1.0)).clamp(0.0, 1.0)
            ada_log = torch.where(
                p_max_ex < 1.0 - 1e-30,
                float(adaptive_gate_beta) * (1.0 - p_max_ex).clamp_min(1e-30).log(),
                torch.full_like(p_max_ex, float("-inf")),
            )
            res_s = (res_s + ada_log[..., None]).contiguous()
        res_v = routing.residual_values.contiguous()
        _merge_residuals_kernel[(h, q_len)](
            out,
            lse,
            res_s,
            res_v,
            res_s.shape[-1],
            d,
            log_gate,
            *res_s.stride(),
            *res_v.stride(),
            16,
            bd,
            num_warps=4,
        )

    return out.to(query.dtype)


def verify_triton_parity(
    device: str = "cuda",
    h: int = 16,
    kv: int = 2,
    t_len: int = 2048,
    d: int = 256,
    chunk: int = 4,
    p: float = 0.9,
    atol: float = 2e-3,
) -> dict[str, float]:
    """Verify GPU Triton kernels against PyTorch reference across C=4/8 and GQA groups."""
    if not (HAS_TRITON and torch.cuda.is_available()):
        raise RuntimeError("CUDA + Triton required for verify_triton_parity")

    from zhav.attention import zha_v_attention_pytorch
    from zhav.routing import score_candidates_pytorch, select_blocks_and_residuals
    from zhav.tree import build_tree

    torch.manual_seed(0)
    groups = h // kv
    scale = 1.0 / math.sqrt(d)
    keys = torch.randn(kv, t_len, d, device=device, dtype=torch.bfloat16)
    values = torch.randn(kv, t_len, d, device=device, dtype=torch.bfloat16)
    refs = torch.randn(kv, 8, d, device=device, dtype=torch.float32) * 0.2
    query = torch.randn(h, 1, d, device=device, dtype=torch.bfloat16)

    levels = build_tree(keys, values, refs, chunk=chunk, scale=scale, max_levels=6)
    ends = torch.tensor([t_len], device=device, dtype=torch.long)

    # 1. Per-head Triton kernel vs PyTorch (faithful per-head selection, full residual coverage)
    routing_ph = select_blocks_and_residuals(query, levels, ends, chunk=chunk, p=p, groups=groups, scale=scale)
    ref_ph = zha_v_attention_pytorch(query, keys, values, routing_ph, chunk=chunk, scale=scale).float()
    tri_ph = block_sparse_zhav_attention_triton(query, keys, values, routing_ph, chunk=chunk, scale=scale).float()
    err_ph = float((ref_ph - tri_ph).abs().max().item())

    # 2. Faithful GQA union-load kernel (per-head masks) vs PyTorch
    tri_gqa = gqa_block_sparse_zhav_attention_triton(query, keys, values, routing_ph, chunk=chunk, scale=scale).float()
    err_gqa = float((ref_ph - tri_gqa).abs().max().item())

    # 3. Node scorer parity
    cands = torch.arange(levels[0].k_mean.shape[1], device=device)[None, None, :].expand(h, 1, -1)
    s_pt, r_pt = score_candidates_pytorch(query, levels[0].k_mean, levels[0].bias, cands, groups, scale)
    s_tr, r_tr = node_scores_argmax_triton(query, levels[0].k_mean, levels[0].bias, cands, groups, scale)
    err_score = float((s_pt - s_tr).abs().max().item())

    # 4. Aggressive pruning (p=0.5) & disabled-residual (residual_gate=0.0) edge cases
    rt_agg = select_blocks_and_residuals(query, levels, ends, chunk=chunk, p=0.5, groups=groups, scale=scale)
    ref_agg = zha_v_attention_pytorch(query, keys, values, rt_agg, chunk=chunk, scale=scale, residual_gate=1.0).float()
    tri_agg = gqa_block_sparse_zhav_attention_triton(query, keys, values, rt_agg, chunk=chunk, scale=scale, residual_gate=1.0).float()
    err_agg = float((ref_agg - tri_agg).abs().max().item())

    ref_nores = zha_v_attention_pytorch(query, keys, values, rt_agg, chunk=chunk, scale=scale, residual_gate=0.0).float()
    tri_nores = gqa_block_sparse_zhav_attention_triton(query, keys, values, rt_agg, chunk=chunk, scale=scale, residual_gate=0.0).float()
    err_nores = float((ref_nores - tri_nores).abs().max().item())

    # 5. Sharpness-adaptive residual gating (adaptive_gate_beta=2.0) parity
    ref_ada = zha_v_attention_pytorch(query, keys, values, rt_agg, chunk=chunk, scale=scale, adaptive_gate_beta=2.0).float()
    tri_ada_ph = block_sparse_zhav_attention_triton(query, keys, values, rt_agg, chunk=chunk, scale=scale, adaptive_gate_beta=2.0).float()
    tri_ada_gqa = gqa_block_sparse_zhav_attention_triton(query, keys, values, rt_agg, chunk=chunk, scale=scale, adaptive_gate_beta=2.0).float()
    err_ada = max(float((ref_ada - tri_ada_ph).abs().max().item()), float((ref_ada - tri_ada_gqa).abs().max().item()))

    assert err_ph < atol, f"Per-head Triton parity error {err_ph} >= {atol}"
    assert err_gqa < atol, f"GQA Triton parity error {err_gqa} >= {atol}"
    assert err_score < atol, f"Node scorer Triton parity error {err_score} >= {atol}"
    assert err_agg < atol, f"Aggressive p=0.5 Triton parity error {err_agg} >= {atol}"
    assert err_nores < atol, f"Zero-residual Triton parity error {err_nores} >= {atol}"
    assert err_ada < atol, f"Adaptive-gate Triton parity error {err_ada} >= {atol}"
    return {
        "err_per_head": err_ph,
        "err_gqa": err_gqa,
        "err_node_score": err_score,
        "err_p05": err_agg,
        "err_nores": err_nores,
        "err_ada": err_ada,
    }
