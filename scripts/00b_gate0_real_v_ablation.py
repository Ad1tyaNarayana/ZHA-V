"""Gate 0 Go/No-Go Check: Real-Value Ablation on Qwen3.5-4B-Base.

Captures real (K, V, sampled_Q, sampled_O_dense) across all 8 full-attention layers of
Qwen/Qwen3.5-4B-Base on PG-19 16K documents (~5 mins on an L4), loads the trained R16 router
(assets/qwen35_4b_replay/router.pt), and checks whether ZHA-V beats vanilla ZHA at matched
TOTAL vector reads (leaf keys + residual nodes) across p in {0.75, 0.85, 0.90, 0.95}.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from zhav import build_tree, calibrate_per_head_p, masked_zha_attention
from zhav.model_hook import _get_attention_registry, detect_full_attention_layers, load_qwen_model_and_tokenizer, rope_params, text_config


def _eval_masked(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    levels,
    ends: torch.Tensor,
    scale: float,
    *,
    p: float = 0.9,
    head_p: torch.Tensor | None = None,
    emit_residuals: bool = False,
    q_batch: int = 16,
) -> tuple[torch.Tensor, float, float]:
    """Run tiled masked_zha_attention and return (out, key_share, total_vec_share)."""
    parts = []
    exact = 0.0
    res = 0.0
    avail = 0.0
    q_len = query.shape[1]
    for qb in range(0, q_len, q_batch):
        qe = min(q_len, qb + q_batch)
        o, st = masked_zha_attention(
            query[:, qb:qe],
            keys,
            values,
            levels,
            ends[qb:qe],
            chunk=4,
            scale=scale,
            p=p,
            head_p=head_p,
            window=0,
            emit_residuals=emit_residuals,
            residual_gate=1.0 if emit_residuals else 0.0,
        )
        parts.append(o)
        exact += float(st.exact_keys.item())
        res += float(st.residual_nodes.item())
        avail += float(st.available.item())
    out = torch.cat(parts, dim=1)
    return out, exact / avail, (exact + res) / avail


def _load_pg19_docs(tokenizer, num_docs: int, seq_len: int) -> list[list[int]]:
    from datasets import load_dataset

    ds = load_dataset("emozilla/pg19", split="validation", streaming=True)
    docs = []
    for row in ds:
        txt = row.get("text", "")
        if len(txt) < seq_len * 3:
            continue
        ids = tokenizer(txt, add_special_tokens=False).input_ids
        if len(ids) >= seq_len:
            docs.append(ids[:seq_len])
            if len(docs) >= num_docs:
                break
    return docs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B-Base")
    ap.add_argument("--router_ckpt", default="assets/qwen35_4b_replay/router.pt")
    ap.add_argument("--num_docs", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=16384)
    ap.add_argument("--sample_queries", type=int, default=64)
    ap.add_argument("--out_json", default="runs/gate0/real_v_ablation.json")
    args = ap.parse_args()

    model, tok = load_qwen_model_and_tokenizer(args.model, torch_dtype="auto")
    tcfg = text_config(model)
    layers = set(detect_full_attention_layers(model))
    model_type = getattr(tcfg, "model_type", None)
    rotary_dim, theta = rope_params(model)

    ckpt = torch.load(args.router_ckpt, map_location="cpu", weights_only=True)
    refs_all = ckpt["refs"]

    docs = _load_pg19_docs(tok, args.num_docs, args.seq_len)
    if not docs:
        raise RuntimeError("No PG-19 docs collected")

    iface = _get_attention_registry(model_type)
    dense_fn = iface._local_mapping.get("sdpa") or iface["sdpa"]
    device = next(model.parameters()).device

    p_values = [0.75, 0.85, 0.90, 0.95]
    agg: dict[tuple[float, str], dict[str, float]] = {}

    for doc_i, ids in enumerate(docs):
        rng = random.Random(4721 + doc_i)
        pos_list = sorted(rng.sample(range(2048, args.seq_len), args.sample_queries))
        pos_t = torch.tensor(pos_list, device=device, dtype=torch.long)
        captured: dict[int, dict] = {}

        def cap_hook(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
            lid = int(module.layer_idx)
            out_t = dense_fn(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
            if lid in layers:
                captured[lid] = {
                    "key": key[0].detach(),
                    "value": value[0].detach(),
                    "queries": query[0, :, pos_t, :].detach(),
                    "dense": out_t[0][0, pos_t, :, :].transpose(0, 1).detach(),
                    "scale": float(scaling),
                }
            return out_t

        iface._local_mapping["sdpa"] = cap_hook
        try:
            with torch.inference_mode():
                model(input_ids=torch.tensor([ids], device=device), use_cache=False, logits_to_keep=1)
        finally:
            iface._local_mapping["sdpa"] = dense_fn
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for lid, d in captured.items():
            k, v, q, o_dense, sc = d["key"], d["value"], d["queries"], d["dense"], d["scale"]
            refs_l = refs_all[lid].to(device=device)

            # Even queries calibrate p_h, odd queries evaluate
            cal_q, eval_q = q[:, 0::2], q[:, 1::2]
            cal_pos, eval_pos = pos_t[0::2], pos_t[1::2]
            eval_ends = eval_pos + 1
            dense_cal, dense_eval = o_dense[:, 0::2], o_dense[:, 1::2]

            levels = build_tree(k, v, refs_l, chunk=4, scale=sc, rotary_dim=rotary_dim, theta=theta, max_levels=6)

            for p_val in p_values:
                o_zha, zha_ks, zha_tv = _eval_masked(
                    eval_q, k, v, levels, eval_ends, sc, p=p_val, emit_residuals=False
                )
                o_zhav, zhav_ks, zhav_tv = _eval_masked(
                    eval_q, k, v, levels, eval_ends, sc, p=p_val, emit_residuals=True
                )
                hp, _ = calibrate_per_head_p(
                    k, v, cal_q, cal_pos, refs_l, sc, target_key_share=max(zha_ks, 0.01),
                    chunk=4, rotary_dim=rotary_dim, theta=theta, max_levels=6, window=0,
                    emit_residuals=True, dense_outputs=dense_cal, levels=levels, q_batch=16,
                )
                o_hp, hp_ks, hp_tv = _eval_masked(
                    eval_q, k, v, levels, eval_ends, sc, p=p_val, head_p=hp, emit_residuals=True
                )

                for mode_name, ks, tot_vec, out_t in [
                    ("ZHA", zha_ks, zha_tv, o_zha),
                    ("ZHA-V", zhav_ks, zhav_tv, o_zhav),
                    ("ZHA-V+head_p", hp_ks, hp_tv, o_hp),
                ]:
                    mse = float(F.mse_loss(out_t.float(), dense_eval.float()).item())
                    cos = float(F.cosine_similarity(out_t.float(), dense_eval.float(), dim=-1).mean().item())
                    bucket = agg.setdefault((p_val, mode_name), {"ks": 0.0, "tot_vec": 0.0, "mse": 0.0, "cos": 0.0, "n": 0})
                    bucket["ks"] += ks
                    bucket["tot_vec"] += tot_vec
                    bucket["mse"] += mse
                    bucket["cos"] += cos
                    bucket["n"] += 1

    rows = []
    print(f"\n=== Gate 0 Real-V Ablation ({args.model}, {len(docs)} docs x {len(layers)} layers) ===")
    print(f"{'p':>5} | {'Mode':<14} | {'KeyShare':>8} | {'TotVec%':>8} | {'Out MSE':>10} | {'CosSim':>8}")
    print("-" * 68)
    for (p_val, mode_name), b in sorted(agg.items()):
        n = b["n"]
        row = {
            "p": p_val,
            "mode": mode_name,
            "key_share": b["ks"] / n,
            "total_vec_share": b["tot_vec"] / n,
            "out_mse": b["mse"] / n,
            "cos_sim": b["cos"] / n,
        }
        rows.append(row)
        print(f"{p_val:5.2f} | {mode_name:<14} | {row['key_share']*100:7.2f}% | {row['total_vec_share']*100:7.2f}% | {row['out_mse']:10.6f} | {row['cos_sim']:8.5f}")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"model": args.model, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved Gate 0 report to {out_path}")


if __name__ == "__main__":
    main()
