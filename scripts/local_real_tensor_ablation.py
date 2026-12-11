"""Local real-tensor ablation using Qwen3.5-4B Layer-3 saved Q/K and trained R16 router.

Evaluates Dense vs. untrained ZHA vs. trained ZHA vs. trained ZHA-V (with pruned value
residuals) vs. ZHA-V + per-head calibrated p_h on the exact real Q/K tensors from
Ad1tyaNarayana/Qwen-3.5-Skim (routing_replay/teacher/doc0_layer3.pt).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from zhav import (
    build_tree,
    calibrate_per_head_p,
    select_blocks_and_residuals,
    zha_v_attention_pytorch,
)
from zhav.losses import _compute_dense_outputs


def _make_values(keys: torch.Tensor, regime: str, seed: int = 1234) -> torch.Tensor:
    gen = torch.Generator(device=keys.device).manual_seed(seed)
    kv, t_len, d = keys.shape
    if regime == "unit_iid":
        return torch.randn((kv, t_len, d), generator=gen, device=keys.device, dtype=torch.float32) / math.sqrt(d)
    if regime == "cluster_correlated":
        # Create realistic correlated value manifolds tied to smoothed local key projections + noise.
        proj = torch.randn((d, d), generator=gen, device=keys.device, dtype=torch.float32) / math.sqrt(d)
        base = torch.matmul(keys.float(), proj)
        noise = torch.randn((kv, t_len, d), generator=gen, device=keys.device, dtype=torch.float32) * 0.25
        v = base + noise
        return v / (v.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * math.sqrt(1.0)
    raise ValueError(f"Unknown value regime: {regime}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    teacher_path = root / "assets" / "qwen35_4b_replay" / "doc0_layer3.pt"
    ckpt_path = root / "assets" / "qwen35_4b_replay" / "router.pt"
    out_path = root / "results" / "local_qwen35_layer3_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    layer = 3
    keys = teacher["key"].float()  # [4, 16384, 256]
    queries = teacher["queries"].float()  # [16, 64, 256]
    positions = torch.tensor(teacher["positions"], dtype=torch.long)
    ends = positions + 1
    scale = float(teacher["scale"])
    h, s_len, d = queries.shape
    kv = keys.shape[0]
    groups = h // kv

    # Split long-context queries (positions >= 2048) evenly into calibration vs evaluation sets.
    long_idx = torch.nonzero(positions >= 2048, as_tuple=False).squeeze(-1)
    cal_idx = long_idx[0::2]
    eval_idx = long_idx[1::2]
    eval_pos = positions[eval_idx]
    eval_ends = eval_pos + 1
    eval_q = queries[:, eval_idx]
    cal_q = queries[:, cal_idx]
    cal_pos = positions[cal_idx]

    refs_init = ckpt["initial"][layer].float()
    refs_trained = ckpt["refs"][layer].float()

    p_values = [0.75, 0.85, 0.90, 0.95]
    all_results: dict[str, object] = {
        "source_teacher": str(teacher_path.name),
        "layer": layer,
        "kv_heads": kv,
        "query_heads": h,
        "seq_len": int(keys.shape[1]),
        "eval_queries": int(eval_q.shape[1]),
        "cal_queries": int(cal_q.shape[1]),
        "regimes": {},
    }

    for regime in ("unit_iid", "cluster_correlated"):
        values = _make_values(keys, regime)
        dense_eval = _compute_dense_outputs(keys, values, eval_q, eval_pos, scale)
        dense_cal = _compute_dense_outputs(keys, values, cal_q, cal_pos, scale) if cal_q.shape[1] > 0 else None

        levels_init = build_tree(keys, None, refs_init, chunk=4, scale=scale, rotary_dim=64, theta=1e7, max_levels=6)
        levels_tr_zha = build_tree(keys, None, refs_trained, chunk=4, scale=scale, rotary_dim=64, theta=1e7, max_levels=6)
        levels_tr_zhav = build_tree(keys, values, refs_trained, chunk=4, scale=scale, rotary_dim=64, theta=1e7, max_levels=6)

        print(f"\n=== Real Qwen3.5-4B Layer-3 Ablation (value regime: {regime}, window=0) ===")
        print(f"{'p':>5} | {'Mode':<22} | {'KeyShare':>8} | {'ResNodes':>8} | {'TotVec%':>8} | {'Out MSE':>10} | {'CosSim':>8}")
        print("-" * 87)

        rows = []
        for p_val in p_values:
            # 1. Untrained ZHA
            r_init = select_blocks_and_residuals(
                eval_q, levels_init, eval_ends, chunk=4, p=p_val, groups=groups, scale=scale,
                window=0, max_nodes_per_level=None, emit_residuals=False,
            )
            o_init = zha_v_attention_pytorch(eval_q, keys, values, r_init, chunk=4, scale=scale, residual_gate=0.0)

            # 2. Trained ZHA (vanilla, no value residuals)
            r_zha = select_blocks_and_residuals(
                eval_q, levels_tr_zha, eval_ends, chunk=4, p=p_val, groups=groups, scale=scale,
                window=0, max_nodes_per_level=None, emit_residuals=False,
            )
            o_zha = zha_v_attention_pytorch(eval_q, keys, values, r_zha, chunk=4, scale=scale, residual_gate=0.0)

            # 3. Trained ZHA-V (with pruned value residuals)
            r_zhav = select_blocks_and_residuals(
                eval_q, levels_tr_zhav, eval_ends, chunk=4, p=p_val, groups=groups, scale=scale,
                window=0, max_nodes_per_level=None, max_residuals_per_level=None, emit_residuals=True,
            )
            o_zhav = zha_v_attention_pytorch(eval_q, keys, values, r_zhav, chunk=4, scale=scale, residual_gate=1.0)

            # 4. Trained ZHA-V + calibrated per-head p_h matched to ZHA's key share
            zha_share = float(r_zha.leaf_key_count.item()) / float(r_zha.available_key_count.item())
            if cal_q.shape[1] > 0:
                head_p, _ = calibrate_per_head_p(
                    keys, values, cal_q, cal_pos, refs_trained, scale,
                    target_key_share=max(zha_share, 0.015),
                    p_grid=(0.65, 0.75, 0.85, 0.90, 0.95, 0.98),
                    chunk=4, rotary_dim=64, theta=1e7, max_levels=6, window=0,
                    emit_residuals=True, max_nodes_per_level=None, dense_outputs=dense_cal,
                )
            else:
                head_p = torch.full((h,), p_val)
            r_hp = select_blocks_and_residuals(
                eval_q, levels_tr_zhav, eval_ends, chunk=4, p=p_val, groups=groups, scale=scale,
                window=0, max_nodes_per_level=None, max_residuals_per_level=None, emit_residuals=True, head_p=head_p,
            )
            o_hp = zha_v_attention_pytorch(eval_q, keys, values, r_hp, chunk=4, scale=scale, residual_gate=1.0)

            for name, r_obj, out_t in [
                ("ZHA (untrained)", r_init, o_init),
                ("ZHA (trained R16)", r_zha, o_zha),
                ("ZHA-V (trained R16)", r_zhav, o_zhav),
                ("ZHA-V + per-head p_h", r_hp, o_hp),
            ]:
                avail = float(r_obj.available_key_count.item())
                ks = float(r_obj.leaf_key_count.item()) / avail
                res_tot = float(r_obj.residual_node_count.item())
                tot_vec_share = (float(r_obj.leaf_key_count.item()) + res_tot) / avail
                res_mean = res_tot / (h * eval_q.shape[1])
                mse = float(F.mse_loss(out_t.float(), dense_eval.float()).item())
                cos = float(F.cosine_similarity(out_t.float(), dense_eval.float(), dim=-1).mean().item())
                print(f"{p_val:5.2f} | {name:<22} | {ks*100:7.2f}% | {res_mean:8.1f} | {tot_vec_share*100:7.2f}% | {mse:10.6f} | {cos:8.5f}")
                rows.append({
                    "p": p_val,
                    "mode": name,
                    "key_share": ks,
                    "mean_residual_nodes": res_mean,
                    "total_vec_share": tot_vec_share,
                    "output_mse": mse,
                    "cosine_similarity": cos,
                })
            print("-" * 87)

        all_results["regimes"][regime] = rows

    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
