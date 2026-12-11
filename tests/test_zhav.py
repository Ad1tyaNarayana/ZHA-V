"""Unit and property tests for the zhav package (CPU)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch

from zhav import (
    FlatBlockIndexerHook,
    SinkLocalHook,
    TreeCache,
    ZhaVModelHook,
    build_tree,
    calibrate_per_head_p,
    detect_full_attention_layers,
    gqa_union_blocks,
    masked_zha_attention,
    multilevel_kl_loss,
    select_blocks_and_residuals,
    update_tree,
    zha_v_attention_pytorch,
    zhav_output_distill_loss,
)
from zhav.eval_graders import grade_aime, grade_longbench_v2, grade_mrcr, grade_nolima, grade_ruler
from zhav.triton_kernels import (
    HAS_TRITON,
    block_sparse_zhav_attention_triton,
    gqa_block_sparse_zhav_attention_triton,
    node_scores_argmax_triton,
)


def _dense(query, keys, values, ends, scale):
    h = query.shape[0]
    groups = h // keys.shape[0]
    k = keys.repeat_interleave(groups, 0).float()
    v = values.repeat_interleave(groups, 0).float()
    logits = torch.einsum("hqd,htd->hqt", query.float(), k) * scale
    pos = torch.arange(keys.shape[1])[None, :]
    logits = logits.masked_fill(pos >= ends[:, None], float("-inf"))
    return torch.einsum("hqt,htd->hqd", logits.softmax(-1), v)


class _Mod:
    def __init__(self, lid: int, groups: int):
        self.layer_idx = lid
        self.num_key_value_groups = groups
        self.training = False


# ---------------------------------------------------------------------------------------
# Tree construction
# ---------------------------------------------------------------------------------------
def test_incremental_tree_parity():
    torch.manual_seed(42)
    kv, t_full, r, d = 2, 300, 8, 64
    scale = 1.0 / math.sqrt(d)
    keys, values = torch.randn(kv, t_full, d), torch.randn(kv, t_full, d)
    refs = torch.randn(kv, r, d) * 0.2
    full = build_tree(keys, values, refs, chunk=4, scale=scale, rotary_dim=32, max_levels=6)
    levels = build_tree(keys[:, :3], values[:, :3], refs, chunk=4, scale=scale, rotary_dim=32, max_levels=6)
    assert levels == []
    for cur in [5, 17, 65, 66, 130, 257, t_full]:
        levels = update_tree(levels, keys[:, :cur], values[:, :cur], refs, chunk=4, scale=scale, rotary_dim=32, max_levels=6)
    assert len(levels) == len(full)
    for a, b in zip(levels, full):
        assert torch.allclose(a.k_mean, b.k_mean, atol=1e-5)
        assert torch.allclose(a.v_mean, b.v_mean, atol=1e-5)
        assert torch.allclose(a.bias, b.bias, atol=1e-5)


def test_tree_cache_matches_build_tree_and_mean_ref_shapes():
    torch.manual_seed(43)
    kv, t_full, r, d = 2, 777, 8, 32
    keys, values = torch.randn(kv, t_full, d), torch.randn(kv, t_full, d)
    refs = torch.randn(kv, r, d) * 0.2
    full = build_tree(keys, values, refs, chunk=4, scale=0.2, rotary_dim=16, max_levels=5)
    cache = TreeCache(refs, chunk=4, scale=0.2, rotary_dim=16, max_levels=5, tree_dtype=torch.float32, build_chunk_nodes=7)
    for cur in [3, 9, 70, 300, 301, t_full]:
        lv = cache.extend(keys[:, :cur], values[:, :cur])
    assert len(lv) == len(full)
    for a, b in zip(lv, full):
        assert torch.allclose(a.k_mean, b.k_mean, atol=1e-5)
        assert torch.allclose(a.v_mean, b.v_mean, atol=1e-5)
        assert torch.allclose(a.bias, b.bias, atol=1e-5)

    mean_cache = TreeCache(refs, chunk=4, scale=0.2, rotary_dim=16, max_levels=5, v_summary="mean_ref")
    lv2 = mean_cache.extend(keys, values)
    assert all(level.v_mean.shape[2] == 1 for level in lv2)
    assert lv2[0].k_mean.dtype == torch.bfloat16
    assert torch.allclose(lv2[0].v_mean[:, :, 0].float(), full[0].v_mean.mean(dim=2), atol=2e-2)


# ---------------------------------------------------------------------------------------
# Routing semantics (gather-based reference)
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("chunk", [4, 8])
@pytest.mark.parametrize("emit_residuals", [False, True])
def test_p1_exact_dense_parity(chunk: int, emit_residuals: bool):
    torch.manual_seed(7)
    kv, h, t_len, d = 2, 8, 513, 64
    scale = 1.0 / math.sqrt(d)
    keys, values = torch.randn(kv, t_len, d), torch.randn(kv, t_len, d)
    levels = build_tree(keys, values, torch.randn(kv, 8, d) * 0.2, chunk=chunk, scale=scale, rotary_dim=32, max_levels=6)
    q = torch.randn(h, 6, d)
    ends = torch.tensor([1, 5, 33, 129, 257, t_len])
    routing = select_blocks_and_residuals(q, levels, ends, chunk=chunk, p=1.0, groups=h // kv, scale=scale, emit_residuals=emit_residuals)
    out = zha_v_attention_pytorch(q, keys, values, routing, chunk=chunk, scale=scale)
    assert (out - _dense(q, keys, values, ends, scale)).abs().max().item() < 1e-5


def test_causal_bounds_and_no_overlap():
    torch.manual_seed(99)
    kv, h, t_len, d = 2, 8, 777, 64
    chunk = 4
    scale = 1.0 / math.sqrt(d)
    keys, values = torch.randn(kv, t_len, d), torch.randn(kv, t_len, d)
    levels = build_tree(keys, values, torch.randn(kv, 8, d) * 0.2, chunk=chunk, scale=scale, rotary_dim=32, max_levels=6)
    ends = torch.tensor([2, 5, 10, 65, 130, 500, t_len])
    for window in (0, 64):
        routing = select_blocks_and_residuals(
            torch.randn(h, len(ends), d), levels, ends, chunk=chunk, p=0.85, groups=h // kv, scale=scale, window=window
        )
        for qi, end in enumerate(ends.tolist()):
            local = 1 if end <= 1 else 1 + (max(0, end - 2 - window) // chunk) * chunk
            for hi in range(h):
                blks = routing.leaf_block_ids[hi, qi]
                b = blks[blks >= 0].tolist()
                assert len(b) == len(set(b))
                toks = [1 + x * chunk + c for x in b for c in range(chunk)]
                assert all(1 <= t < local for t in toks)
                loc = routing.local_token_ids[hi, qi]
                assert loc[loc >= 0].tolist() == list(range(local, end))


def test_zyphra_current_chunk_semantics():
    """window=0 keeps only sink + the leaf chunk containing the query token (Zyphra C_cur)."""
    torch.manual_seed(3)
    kv, h, d = 1, 2, 16
    keys, values = torch.randn(kv, 64, d), torch.randn(kv, 64, d)
    levels = build_tree(keys, values, torch.randn(kv, 2, d) * 0.2, chunk=4, scale=0.25, rotary_dim=8, max_levels=3)
    # query token index 9 (end=10) lives in leaf chunk [9, 13) -> local = 9 -> current chunk tokens {9}
    r = select_blocks_and_residuals(torch.randn(h, 1, d), levels, torch.tensor([10]), chunk=4, p=0.5, groups=2, scale=0.25)
    loc = r.local_token_ids[0, 0]
    assert loc[loc >= 0].tolist() == [9]
    # query token index 8 (end=9) completes chunk [5, 9) -> exactly attended as the current chunk
    r = select_blocks_and_residuals(torch.randn(h, 1, d), levels, torch.tensor([9]), chunk=4, p=0.5, groups=2, scale=0.25)
    loc = r.local_token_ids[0, 0]
    assert loc[loc >= 0].tolist() == [5, 6, 7, 8]


def test_zhav_beats_vanilla_zha_on_diffuse_aggregation():
    torch.manual_seed(123)
    kv, h, t_len, d = 2, 8, 1024, 64
    scale = 1.0 / math.sqrt(d)
    keys, values = torch.randn(kv, t_len, d) * 0.25, torch.randn(kv, t_len, d)
    levels = build_tree(keys, values, torch.randn(kv, 16, d) * 0.2, chunk=4, scale=scale, rotary_dim=32, max_levels=6)
    q = torch.randn(h, 16, d) * 0.3
    ends = torch.linspace(256, t_len, 16, dtype=torch.long)
    dense = _dense(q, keys, values, ends, scale)
    routing = select_blocks_and_residuals(q, levels, ends, chunk=4, p=0.5, groups=h // kv, scale=scale, emit_residuals=True)
    mse_zha = (zha_v_attention_pytorch(q, keys, values, routing, 4, scale, residual_gate=0.0) - dense).pow(2).mean()
    mse_zhav = (zha_v_attention_pytorch(q, keys, values, routing, 4, scale, residual_gate=1.0) - dense).pow(2).mean()
    assert mse_zhav < 0.7 * mse_zha


def test_residuals_partition_the_context():
    """ZHA-V with uncapped residuals: exact tokens + pruned subtrees cover every visible token once."""
    torch.manual_seed(5)
    kv, h, t_len, d = 1, 2, 400, 16
    keys, values = torch.randn(kv, t_len, d), torch.randn(kv, t_len, d)
    levels = build_tree(keys, values, torch.randn(kv, 4, d) * 0.2, chunk=4, scale=0.25, rotary_dim=8, max_levels=4)
    ends = torch.tensor([400])
    q = torch.randn(h, 1, d)
    r = select_blocks_and_residuals(q, levels, ends, chunk=4, p=0.6, groups=2, scale=0.25, emit_residuals=True)
    # Count coverage via the masked engine stats: exact + sum over pruned nodes of their widths == end.
    out, st = masked_zha_attention(q, keys, values, levels, ends, chunk=4, scale=0.25, p=0.6, emit_residuals=True)
    widths = 0
    for li in range(len(levels)):
        widths += (st.level_candidates[li] - st.level_selected[li]) * (4 ** (li + 1))
    assert int(st.exact_keys) + int(widths) == h * 400
    assert int(r.residual_node_count) == int(st.residual_nodes)


def test_routing_capped_mode_is_sync_free(monkeypatch):
    """Only `_dynamic_width` may sync; with integer caps it is never called."""
    src = Path(__file__).resolve().parents[1] / "zhav" / "routing.py"
    for fn in ast.walk(ast.parse(src.read_text(encoding="utf-8"))):
        if not isinstance(fn, ast.FunctionDef) or fn.name == "_dynamic_width":
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in {"item", "tolist", "cpu", "numpy"}:
                    raise AssertionError(f"sync .{node.func.attr}() in {fn.name}")
                if isinstance(node.func, ast.Name) and node.func.id == "int":
                    raise AssertionError(f"int() in {fn.name}")

    import zhav.routing as routing_mod

    def _boom(_):
        raise AssertionError("_dynamic_width called in capped mode")

    monkeypatch.setattr(routing_mod, "_dynamic_width", _boom)
    torch.manual_seed(1)
    keys, values = torch.randn(2, 300, 32), torch.randn(2, 300, 32)
    levels = build_tree(keys, values, torch.randn(2, 4, 32) * 0.2, chunk=4, scale=0.2, rotary_dim=16, max_levels=4)
    routing_mod.select_blocks_and_residuals(
        torch.randn(8, 2, 32), levels, torch.tensor([150, 300]), chunk=4, p=0.9, groups=4, scale=0.2,
        max_nodes_per_level=16, max_residuals_per_level=16, emit_residuals=True,
    )


def test_gqa_pooled_selection_shares_blocks():
    torch.manual_seed(11)
    kv, h, d = 2, 16, 64
    keys, values = torch.randn(kv, 512, d), torch.randn(kv, 512, d)
    levels = build_tree(keys, values, torch.randn(kv, 8, d) * 0.2, chunk=4, scale=0.125, rotary_dim=32, max_levels=6)
    r = select_blocks_and_residuals(
        torch.randn(h, 3, d), levels, torch.tensor([200, 350, 512]), chunk=4, p=0.85, groups=8, scale=0.125,
        gqa_pooled_selection=True,
    )
    for g in range(kv):
        blk = r.leaf_block_ids[g * 8 : (g + 1) * 8]
        assert all(torch.equal(blk[0], blk[j]) for j in range(1, 8))


def test_gqa_union_blocks_preserves_per_head_selection():
    torch.manual_seed(12)
    kv, h, d = 2, 8, 32
    groups = h // kv
    keys, values = torch.randn(kv, 600, d), torch.randn(kv, 600, d)
    levels = build_tree(keys, values, torch.randn(kv, 4, d) * 0.2, chunk=4, scale=0.2, rotary_dim=16, max_levels=4)
    r = select_blocks_and_residuals(torch.randn(h, 3, d), levels, torch.tensor([200, 400, 600]), chunk=4, p=0.9, groups=groups, scale=0.2)
    union_ids, member = gqa_union_blocks(r.leaf_block_ids, groups)
    for g in range(kv):
        for qi in range(3):
            u = union_ids[g, qi]
            u_set = set(u[u >= 0].tolist())
            assert len(u_set) == int((u >= 0).sum())
            all_heads = set()
            for j in range(groups):
                hb = r.leaf_block_ids[g * groups + j, qi]
                hs = set(hb[hb >= 0].tolist())
                all_heads |= hs
                assert set(u[member[g, qi, j]].tolist()) == hs
            assert u_set == all_heads


# ---------------------------------------------------------------------------------------
# Masked engine == gather reference
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("emit", [False, True])
@pytest.mark.parametrize("p", [0.5, 0.9, 1.0])
def test_masked_engine_matches_gather_reference(emit: bool, p: float):
    torch.manual_seed(31)
    kv, h, t_len, d = 2, 8, 900, 32
    scale = 1.0 / math.sqrt(d)
    keys, values = torch.randn(kv, t_len, d), torch.randn(kv, t_len, d)
    levels = build_tree(keys, values, torch.randn(kv, 4, d) * 0.3, chunk=4, scale=scale, rotary_dim=16, max_levels=4)
    ends = torch.tensor([1, 2, 6, 17, 64, 65, 300, 511, 899, 900])
    q = torch.randn(h, len(ends), d)
    ref_r = select_blocks_and_residuals(q, levels, ends, chunk=4, p=p, groups=h // kv, scale=scale, emit_residuals=emit)
    ref_o = zha_v_attention_pytorch(q, keys, values, ref_r, 4, scale, residual_gate=1.0 if emit else 0.0)
    out, st = masked_zha_attention(q, keys, values, levels, ends, chunk=4, scale=scale, p=p, emit_residuals=emit)
    assert (out - ref_o).abs().max().item() < 1e-5
    assert int(st.exact_keys) == int(ref_r.leaf_key_count)
    assert st.per_head_exact_keys is not None and int(st.per_head_exact_keys.sum()) == int(st.exact_keys)
    if emit:
        assert int(st.residual_nodes) == int(ref_r.residual_node_count)
        assert st.per_head_residual_nodes is not None and int(st.per_head_residual_nodes.sum()) == int(st.residual_nodes)
    for li in range(len(levels)):
        assert int(st.level_selected[li]) == int(ref_r.level_selected[li])
        assert int(st.level_candidates[li]) == int(ref_r.level_candidates[li])
    if p == 1.0:
        assert (out - _dense(q, keys, values, ends, scale)).abs().max().item() < 1e-5


def test_score_candidates_tiled_matches_untiled():
    from zhav.routing import score_candidates_pytorch

    torch.manual_seed(39)
    h, q_len, kv, n_nodes, r_cnt, d = 16, 17, 2, 128, 16, 64
    q = torch.randn(h, q_len, d)
    k_mean = torch.randn(kv, n_nodes, r_cnt, d)
    bias = torch.randn(kv, n_nodes, r_cnt)
    cands = torch.randint(-1, n_nodes, (h, q_len, 97))
    s_big, r_big = score_candidates_pytorch(q, k_mean, bias, cands, groups=h // kv, scale=0.125)
    s_tile, r_tile = score_candidates_pytorch(q, k_mean, bias, cands, groups=h // kv, scale=0.125, max_elems=1024)
    assert torch.equal(torch.isfinite(s_big), torch.isfinite(s_tile))
    assert (torch.nan_to_num(s_big, 0.0) - torch.nan_to_num(s_tile, 0.0)).abs().max().item() < 1e-6
    assert torch.equal(r_big, r_tile)


def test_masked_engine_head_p_matches_gather_reference():
    torch.manual_seed(32)
    kv, h, t_len, d = 2, 8, 700, 32
    keys, values = torch.randn(kv, t_len, d), torch.randn(kv, t_len, d)
    levels = build_tree(keys, values, torch.randn(kv, 4, d) * 0.3, chunk=4, scale=0.2, rotary_dim=16, max_levels=4)
    ends = torch.tensor([100, 400, 700])
    q = torch.randn(h, 3, d)
    hp = torch.tensor([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.3])
    ref_r = select_blocks_and_residuals(q, levels, ends, chunk=4, groups=4, scale=0.2, head_p=hp, emit_residuals=True)
    ref_o = zha_v_attention_pytorch(q, keys, values, ref_r, 4, 0.2)
    out, _ = masked_zha_attention(q, keys, values, levels, ends, chunk=4, scale=0.2, head_p=hp, emit_residuals=True)
    assert (out - ref_o).abs().max().item() < 1e-5


def test_residual_max_level_and_per_head_gate_parity():
    torch.manual_seed(34)
    kv, h, t_len, d = 2, 8, 700, 32
    keys, values = torch.randn(kv, t_len, d), torch.randn(kv, t_len, d)
    levels = build_tree(keys, values, torch.randn(kv, 4, d) * 0.3, chunk=4, scale=0.2, rotary_dim=16, max_levels=4)
    ends = torch.tensor([150, 400, 700])
    q = torch.randn(h, 3, d)
    gate_h = torch.tensor([0.0, 1.0, 0.5, 0.0, 1.0, 0.25, 0.0, 1.0])
    ref_r = select_blocks_and_residuals(
        q, levels, ends, chunk=4, p=0.8, groups=h // kv, scale=0.2, emit_residuals=True, residual_max_level=0
    )
    ref_o = zha_v_attention_pytorch(q, keys, values, ref_r, 4, 0.2, residual_gate=gate_h)
    out, st = masked_zha_attention(
        q, keys, values, levels, ends, chunk=4, scale=0.2, p=0.8, emit_residuals=True,
        residual_gate=gate_h, residual_max_level=0,
    )
    assert (out - ref_o).abs().max().item() < 1e-5
    assert int(st.residual_nodes) == int(ref_r.residual_node_count)
    # Level 1..3 residuals suppressed -> only level 0 pruned nodes emitted
    assert int(st.residual_nodes) == int(st.level_candidates[0] - st.level_selected[0])


def test_sharpness_adaptive_gate_parity_and_behavior():
    torch.manual_seed(35)
    kv, h, t_len, d = 2, 8, 512, 32
    scale = 1.0
    keys = torch.randn(kv, t_len, d) * 0.25
    values = torch.randn(kv, t_len, d) * 0.25
    refs = torch.randn(kv, 4, d) * 0.2
    levels = build_tree(keys, values, refs, chunk=4, scale=scale, rotary_dim=16, max_levels=4)
    ends = torch.tensor([200, 512])
    q = torch.randn(h, 2, d)

    # 1. Exact parity across adaptive_gate_beta=2.0 and 4.0 (masked vs gather reference)
    for beta in (2.0, 4.0):
        ref_r = select_blocks_and_residuals(q, levels, ends, chunk=4, p=0.8, groups=h // kv, scale=scale, emit_residuals=True)
        ref_o = zha_v_attention_pytorch(q, keys, values, ref_r, 4, scale, adaptive_gate_beta=beta)
        out_m, _ = masked_zha_attention(q, keys, values, levels, ends, chunk=4, scale=scale, p=0.8, emit_residuals=True, adaptive_gate_beta=beta)
        assert (out_m - ref_o).abs().max().item() < 1e-5

    # 2. Sharp needle query (p_max_exact ~ 1) vs diffuse aggregation query (p_max_exact << 1)
    k_s = torch.randn(1, 256, d) * 0.1
    v_s = torch.randn(1, 256, d) * 0.1
    k_s[0, 255] = torch.tensor([8.0] + [0.0] * (d - 1))  # local exact needle -> p_max -> ~1
    v_s[0, 255] = torch.tensor([1.0] + [0.0] * (d - 1))
    v_s[0, 1:100] = -10.0  # huge background values in pruned subtrees
    q_sharp = torch.zeros(1, 1, d)
    q_sharp[0, 0, 0] = 8.0
    q_diff = torch.zeros(1, 1, d)
    lv_s = build_tree(k_s, v_s, torch.randn(1, 4, d) * 0.1, chunk=4, scale=scale, rotary_dim=16, max_levels=4)
    o_zha, _ = masked_zha_attention(q_sharp, k_s, v_s, lv_s, torch.tensor([256]), 4, scale, p=0.85, emit_residuals=False)
    o_ungated, _ = masked_zha_attention(q_sharp, k_s, v_s, lv_s, torch.tensor([256]), 4, scale, p=0.85, emit_residuals=True, adaptive_gate_beta=0.0)
    o_ada, _ = masked_zha_attention(q_sharp, k_s, v_s, lv_s, torch.tensor([256]), 4, scale, p=0.85, emit_residuals=True, adaptive_gate_beta=2.0)
    assert (o_ada - o_zha).abs().max().item() < 1e-3
    assert (o_ada - o_zha).abs().max().item() <= (o_ungated - o_zha).abs().max().item()

    # Diffuse query preserves ZHA-V residual recovery (~full dense average)
    d_ung, _ = masked_zha_attention(q_diff, k_s, v_s, lv_s, torch.tensor([256]), 4, scale, p=0.6, emit_residuals=True, adaptive_gate_beta=0.0)
    d_ada, _ = masked_zha_attention(q_diff, k_s, v_s, lv_s, torch.tensor([256]), 4, scale, p=0.6, emit_residuals=True, adaptive_gate_beta=2.0)
    assert (d_ada - d_ung).abs().max().item() < 0.05


def test_masked_engine_mean_ref_values_run():
    torch.manual_seed(33)
    keys, values = torch.randn(2, 500, 32), torch.randn(2, 500, 32)
    cache = TreeCache(torch.randn(2, 4, 32) * 0.3, chunk=4, scale=0.2, rotary_dim=16, max_levels=4, v_summary="mean_ref", tree_dtype=torch.float32)
    levels = cache.extend(keys, values)
    out, st = masked_zha_attention(torch.randn(8, 2, 32), keys, values, levels, torch.tensor([250, 500]), chunk=4, scale=0.2, p=0.7, emit_residuals=True)
    assert torch.isfinite(out).all() and int(st.residual_nodes) > 0


# ---------------------------------------------------------------------------------------
# Losses / calibration
# ---------------------------------------------------------------------------------------
def test_losses_and_gradient_flow():
    torch.manual_seed(5)
    kv, h, t_len, d = 2, 8, 256, 64
    scale = 1.0 / math.sqrt(d)
    keys, values = torch.randn(kv, t_len, d), torch.randn(kv, t_len, d)
    q = torch.randn(h, 12, d)
    pos = torch.linspace(40, t_len - 1, 12, dtype=torch.long)
    refs = (torch.randn(kv, 8, d) * 0.2).requires_grad_(True)
    log_gate = torch.tensor(0.0, requires_grad=True)
    kl, det = multilevel_kl_loss(keys, q, pos, refs, scale, chunk=4, rotary_dim=32, max_levels=4)
    assert torch.isfinite(kl) and len(det) >= 2
    total, det = zhav_output_distill_loss(
        keys, values, q, pos, refs, scale, chunk=4, rotary_dim=32, max_levels=4, p=0.85,
        lambda_out=2.0, residual_gate=log_gate.exp(),
    )
    total.backward()
    assert refs.grad is not None and torch.isfinite(refs.grad).all() and refs.grad.abs().sum() > 0
    assert log_gate.grad is not None and torch.isfinite(log_gate.grad)


def test_per_head_p_calibration_respects_budget():
    torch.manual_seed(2026)
    kv, h, t_len, d = 2, 8, 1024, 64
    scale = 1.0 / math.sqrt(d)
    keys, values = torch.randn(kv, t_len, d), torch.randn(kv, t_len, d)
    q = torch.randn(h, 16, d)
    q[:4] *= 2.5
    q[4:] *= 0.25
    pos = torch.linspace(512, t_len - 1, 16, dtype=torch.long)
    head_p, summary = calibrate_per_head_p(
        keys, values, q, pos, torch.randn(kv, 8, d) * 0.2, scale, target_key_share=0.25,
        p_grid=(0.40, 0.60, 0.75, 0.85, 0.90, 0.95), chunk=4, rotary_dim=32, max_levels=5, emit_residuals=True,
    )
    assert head_p.shape == (h,)
    assert summary["achieved_key_share"] <= 0.25 + 1e-6
    assert summary["calibrated_mean_mse"] <= summary["closest_uniform_mse"] + 1e-7


# ---------------------------------------------------------------------------------------
# Kernels (CPU fallback)
# ---------------------------------------------------------------------------------------
def test_triton_safe_cpu_fallback():
    assert isinstance(HAS_TRITON, bool)
    torch.manual_seed(3)
    kv, h, t_len, d = 2, 8, 128, 64
    scale = 1.0 / math.sqrt(d)
    keys, values = torch.randn(kv, t_len, d), torch.randn(kv, t_len, d)
    levels = build_tree(keys, values, torch.randn(kv, 4, d) * 0.2, chunk=4, scale=scale, rotary_dim=32, max_levels=3)
    q = torch.randn(h, 1, d)
    r = select_blocks_and_residuals(q, levels, torch.tensor([t_len]), chunk=4, p=0.9, groups=4, scale=scale)
    ref = zha_v_attention_pytorch(q, keys, values, r, chunk=4, scale=scale)
    assert torch.allclose(ref, block_sparse_zhav_attention_triton(q, keys, values, r, chunk=4, scale=scale), atol=1e-6)
    assert torch.allclose(ref, gqa_block_sparse_zhav_attention_triton(q, keys, values, r, chunk=4, scale=scale), atol=1e-6)
    cands = torch.arange(levels[0].k_mean.shape[1])[None, None, :].expand(h, 1, -1)
    s, rr = node_scores_argmax_triton(q, levels[0].k_mean, levels[0].bias, cands, 4, scale)
    assert s.shape == rr.shape == (h, 1, cands.shape[-1])


# ---------------------------------------------------------------------------------------
# HF hooks
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("emit", [False, True])
def test_model_hook_incremental_decode_matches_one_shot(emit: bool):
    """Prefill + decode through the hook equals one-shot masked attention on the full sequence."""
    torch.manual_seed(19)
    kv, h, d, prompt, steps = 2, 8, 32, 150, 6
    scale = 1.0 / math.sqrt(d)
    refs = {0: torch.randn(kv, 4, d) * 0.3}
    hook = ZhaVModelHook(refs=refs, p=0.8, chunk=4, rotary_dim=16, max_levels=4, tile=32, emit_residuals=emit, tree_dtype=torch.float32)
    mod = _Mod(0, h // kv)
    total = prompt + steps
    k_all, v_all, q_all = torch.randn(1, kv, total, d), torch.randn(1, kv, total, d), torch.randn(1, h, total, d)

    outs = [hook.forward(mod, q_all[:, :, :prompt], k_all[:, :, :prompt], v_all[:, :, :prompt], None, scale)[0]]
    for t in range(prompt, total):
        outs.append(hook.forward(mod, q_all[:, :, t : t + 1], k_all[:, :, : t + 1], v_all[:, :, : t + 1], None, scale)[0])
    hook_out = torch.cat(outs, dim=1)[0].transpose(0, 1)  # [H, T, D]

    levels = build_tree(k_all[0], v_all[0], refs[0], chunk=4, scale=scale, rotary_dim=16, max_levels=4)
    one, _ = masked_zha_attention(q_all[0], k_all[0], v_all[0], levels, torch.arange(1, total + 1), chunk=4, scale=scale, p=0.8, emit_residuals=emit)
    assert (hook_out - one).abs().max().item() < 1e-4

    hook.assert_zero_fallbacks()
    s = hook.summary()
    assert s["routed_calls"] == 1 + steps
    assert s["decode_head_queries"] == h * steps and s["prefill_head_queries"] == h * prompt
    assert 0 < s["decode_key_share"] < 1 and 0 < s["prefill_key_share"] <= 1
    assert s["decode_total_vec_share"] is not None and s["prefill_total_vec_share"] is not None
    assert len(hook.decode_trace()) == steps
    if emit:
        assert s["decode_residual_nodes"] > 0
        assert s["decode_total_vec_share"] > s["decode_key_share"]


def test_model_hook_new_sequence_resets_tree():
    torch.manual_seed(20)
    kv, h, d = 2, 8, 32
    refs = {0: torch.randn(kv, 4, d) * 0.3}
    hook = ZhaVModelHook(refs=refs, p=0.9, chunk=4, rotary_dim=16, max_levels=3, tree_dtype=torch.float32)
    mod = _Mod(0, h // kv)
    hook.forward(mod, torch.randn(1, h, 100, d), torch.randn(1, kv, 100, d), torch.randn(1, kv, 100, d), None, 0.2)
    hook.forward(mod, torch.randn(1, h, 40, d), torch.randn(1, kv, 40, d), torch.randn(1, kv, 40, d), None, 0.2)
    assert hook.states[0].length == 40


def test_sink_local_hook_budget():
    torch.manual_seed(21)
    kv, h, k_len, d = 2, 8, 64, 32
    hook = SinkLocalHook(sink_tokens=2, window=8, tile=4)
    out, _ = hook.forward(_Mod(3, h // kv), torch.randn(1, h, 16, d), torch.randn(1, kv, k_len, d), torch.randn(1, kv, k_len, d), None, 0.2)
    assert out.shape == (1, 16, h, d) and torch.isfinite(out).all()
    hook.assert_zero_fallbacks()
    s = hook.summary()
    assert s["prefill_exact_keys"] <= h * 16 * 10
    assert s["prefill_available_keys"] > s["prefill_exact_keys"]


def test_flat_block_indexer_recovers_dense_and_decodes():
    torch.manual_seed(22)
    kv, h, k_len, d = 2, 8, 65, 32
    scale = 1.0 / math.sqrt(d)
    k, v, q = torch.randn(1, kv, k_len, d), torch.randn(1, kv, k_len, d), torch.randn(1, h, 8, d)
    ends = torch.arange(k_len - 8 + 1, k_len + 1)
    dense = _dense(q[0], k[0], v[0], ends, scale).transpose(0, 1).unsqueeze(0)
    hook = FlatBlockIndexerHook(block_size=4, top_blocks=64, window=8, tile=4)
    mod = _Mod(3, h // kv)
    out, _ = hook.forward(mod, q, k, v, None, scale)
    hook.assert_zero_fallbacks()
    assert torch.allclose(out, dense, atol=1e-5)
    k2, v2 = torch.cat((k, torch.randn(1, kv, 1, d)), 2), torch.cat((v, torch.randn(1, kv, 1, d)), 2)
    out2, _ = hook.forward(mod, torch.randn(1, h, 1, d), k2, v2, None, scale)
    assert out2.shape == (1, 1, h, d)
    assert hook.summary()["decode_head_queries"] == h


def test_detect_full_attention_layers_flat_and_multimodal():
    hybrid = ["linear_attention"] * 3 + ["full_attention"]
    hybrid = hybrid * 10

    class FlatCfg:
        layer_types = hybrid

    class FlatModel:
        config = FlatCfg()

    class TextCfg:
        layer_types = hybrid

    class MMCfg:
        text_config = TextCfg()

    class MMModel:
        config = MMCfg()

    expected = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    assert detect_full_attention_layers(FlatModel()) == expected
    assert detect_full_attention_layers(MMModel()) == expected


def test_quantization_config_helper():
    from zhav.model_hook import _build_quantization_config

    assert _build_quantization_config("auto") is None
    assert _build_quantization_config("none") is None
    with pytest.raises(ValueError):
        _build_quantization_config("invalid_mode")


def test_rope_params_helper():
    from zhav.model_hook import rope_params

    class NestedTextCfg:
        head_dim = 256
        rope_parameters = {"partial_rotary_factor": 0.25, "rope_theta": 1e7}

    class NestedModel:
        class Cfg:
            text_config = NestedTextCfg()

        config = Cfg()

    assert rope_params(NestedModel()) == (64, 1e7)

    class TopTextCfg:
        head_dim = 256
        partial_rotary_factor = 0.25
        rope_theta = 5e6

    class TopModel:
        class Cfg:
            text_config = TopTextCfg()

        config = Cfg()

    assert rope_params(TopModel()) == (64, 5e6)

    class EmbModel:
        class Cfg:
            head_dim = 256

        class Inner:
            class LM:
                class Emb:
                    inv_freq = torch.zeros(32)

                rotary_emb = Emb()

            language_model = LM()

        config = Cfg()
        model = Inner()

    assert rope_params(EmbModel()) == (64, 1e7)


# ---------------------------------------------------------------------------------------
# Graders
# ---------------------------------------------------------------------------------------
def test_eval_graders():
    assert grade_mrcr("abc123hello world", "abc123hello world", "abc123") == 1.0
    assert grade_mrcr("wrongprefixhello world", "abc123hello world", "abc123") == 0.0
    assert 0.0 < grade_mrcr("abc123hello there", "abc123hello world", "abc123") < 1.0
    assert grade_aime(r"After simplifying, we get \boxed{042}.", 42) == (1.0, True)
    assert grade_aime(r"First \boxed{10}, wait actually \boxed{1,000} -> 999", 999) == (0.0, False)
    assert grade_aime("Therefore the final answer is 314.", "314") == (1.0, True)
    assert grade_longbench_v2("B", "B", cot=False) == (1.0, True)
    assert grade_longbench_v2(r"Let's analyze A vs C. Therefore \boxed{C}.", "C", cot=True) == (1.0, True)
    assert grade_longbench_v2("The correct answer is (D).", "A", cot=True) == (0.0, False)
    assert grade_nolima("The category is unknown.", ["cat"]) == (0.0, False)
    assert grade_nolima("It was a black Cat sitting quietly.", ["cat"]) == (1.0, True)
    assert grade_ruler("answer: Paris or Berlin", ["Madrid", "Paris"], "qa_1") == (1.0, True)
    assert grade_ruler("alpha and beta", ["alpha", "beta", "gamma"], "cwe") == (2.0 / 3.0, False)


def test_prompting_utilities():
    from zhav.prompting import PresencePenalty, build_prompt, strip_thinking, truncate_middle

    class FakeTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            tag = "THINK" if enable_thinking else "NOTHINK"
            return f"[{tag}]" + "|".join(f"{m['role']}:{m['content']}" for m in msgs) + "|assistant:"

    tok = FakeTok()
    assert build_prompt(tok, "hello", fmt="raw", thinking=False, assistant_prefix=" Ans:") == "hello Ans:"
    chat_no = build_prompt(tok, "hello", fmt="chat", thinking=False, assistant_prefix=" Ans:")
    chat_yes = build_prompt(tok, "hello", fmt="chat", thinking=True)
    assert chat_no == "[NOTHINK]user:hello|assistant:Ans:"
    assert chat_yes == "[THINK]user:hello|assistant:"

    assert strip_thinking("<think>reasoning</think>\nFinal: 42") == "Final: 42"
    assert strip_thinking("<think>unclosed reasoning") == ""
    assert strip_thinking("Direct answer") == "Direct answer"

    assert truncate_middle(list(range(10)), 6) == [0, 1, 2, 7, 8, 9]
    assert truncate_middle([1, 2, 3], 6) == [1, 2, 3]

    pp = PresencePenalty(1.5, prompt_len=2)
    scores = torch.zeros((1, 5))
    out_scores = pp(torch.tensor([[0, 1, 3, 4]]), scores)
    assert torch.allclose(out_scores, torch.tensor([[0.0, 0.0, 0.0, -1.5, -1.5]]))


def test_roofline_model_crossovers_and_fit():
    from zhav.roofline import (
        RooflineHardware,
        fit_power_law_scaling,
        model_dense_decode,
        model_flat_qsa_decode,
        model_zhav_decode,
    )

    hw = RooflineHardware()
    # At 1M context, ZHA and ZHA-V should beat both Dense and Flat-QSA
    t_1m = 1048576
    t_dense = model_dense_decode(t_1m, hw)
    t_flat = model_flat_qsa_decode(t_1m, hw, block_size=4, top_blocks=512)
    t_zha = model_zhav_decode(t_1m, [180.0, 120.0, 80.0, 45.0, 20.0, 10.0], exact_tokens=1600.0, residual_nodes=0.0, hw=hw, has_values_in_tree=False)
    t_zhav = model_zhav_decode(t_1m, [180.0, 120.0, 80.0, 45.0, 20.0, 10.0], exact_tokens=1600.0, residual_nodes=250.0, hw=hw, has_values_in_tree=True)

    assert t_zha < t_zhav < t_flat < t_dense

    # Power-law fitting recovers synthetic growth rates cleanly
    traces = [[k_len, int(16 * (k_len ** 0.5)), int(16 * (k_len ** 0.35)), int(16 * (k_len ** 0.5)), 0] for k_len in (4096, 16384, 65536, 262144)]
    fits = fit_power_law_scaling(traces, n_levels=1, h_q=16)
    assert abs(fits["exact_tokens"][1] - 0.5) < 0.05
    assert abs(fits["residual_nodes"][1] - 0.35) < 0.05


def test_nolima_needle_set_parser():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "eval_suite", Path(__file__).resolve().parents[1] / "scripts" / "04_eval_suite.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Exact amodaresi/NoLiMa needle_set.json structure (tests omit question_type!)
    sample = [
        {
            "id": "0401",
            "task_template": "Read:\n{haystack}\nQ: {question}",
            "needle": "Actually, {CHAR} lives next to {1}.",
            "questions": {"onehop": "Which character has been to {2}?", "twohop": "Which character has been to {3}?"},
            "character_set": ["Yuki", "Stuart"],
            "tests": {
                "T17_C02": {"input_args": ["the Kiasma museum", "Helsinki", "Uusimaa"]},
            },
        }
    ]
    parsed = mod.parse_nolima_needles(sample)
    assert len(parsed) == 2
    assert {p["question_type"] for p in parsed} == {"onehop", "twohop"}
    assert parsed[0]["input_args"] == ["the Kiasma museum", "Helsinki", "Uusimaa"]


def test_chunked_kv_prefill_generate():
    from types import SimpleNamespace
    from zhav.prompting import GREEDY_NO_THINK, GenConfig, generate

    class MockTok:
        pad_token_id = 0
        eos_token_id = 2

        def decode(self, ids, skip_special_tokens=True):
            return ",".join(str(int(x)) for x in ids.tolist())

    class MockModel:
        def __init__(self):
            self.fwd_calls = []
            self.gen_kwargs = None

        def __call__(self, input_ids, past_key_values=None, use_cache=True, logits_to_keep=None):
            self.fwd_calls.append((tuple(input_ids.shape), past_key_values, use_cache, logits_to_keep))
            prev = 0 if past_key_values is None else past_key_values["seen"]
            return SimpleNamespace(past_key_values={"seen": prev + input_ids.shape[1]})

        def generate(self, **kwargs):
            self.gen_kwargs = kwargs
            extra = torch.tensor([[99, 2]], dtype=kwargs["input_ids"].dtype)
            return torch.cat((kwargs["input_ids"], extra), dim=1)

    tok = MockTok()
    cfg = GenConfig(**dict(GREEDY_NO_THINK, max_new_tokens=4))
    ids = torch.arange(1, 12, dtype=torch.long).unsqueeze(0)  # len=11 -> n_pre=10

    m_chunked = MockModel()
    text_c, n_c = generate(m_chunked, tok, ids, cfg, prefill_chunk=4)
    assert [c[0] for c in m_chunked.fwd_calls] == [(1, 4), (1, 4), (1, 2)]
    assert m_chunked.gen_kwargs["past_key_values"] == {"seen": 10}
    assert (text_c, n_c) == ("99,2", 2)

    m_single = MockModel()
    text_s, n_s = generate(m_single, tok, ids, cfg, prefill_chunk=0)
    assert m_single.fwd_calls == []
    assert "past_key_values" not in m_single.gen_kwargs
    assert (text_s, n_s) == ("99,2", 2)
