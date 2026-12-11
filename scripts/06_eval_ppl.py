"""Evaluate position-bucketed 128K Perplexity (NLL) across sparse attention configurations.

Tests whether sparse routing + ZHA-V value residuals preserve long-range language-modeling
fluency across position buckets [0-4K, 4K-16K, 16K-32K, 32K-64K, 64K-128K] on PG-19 / Code.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from zhav.baselines import FlatBlockIndexerHook, SinkLocalHook
from zhav.model_hook import ZhaVModelHook, load_qwen_model_and_tokenizer, rope_params


BUCKETS = [
    ("0-4K", 0, 4096),
    ("4K-16K", 4096, 16384),
    ("16K-32K", 16384, 32768),
    ("32K-64K", 32768, 65536),
    ("64K-128K", 65536, 131072),
]


def _load_long_eval_tokens(tokenizer, num_docs: int, seq_len: int) -> list[list[int]]:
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
    parser = argparse.ArgumentParser(description="Evaluate 128K position-bucketed perplexity.")
    parser.add_argument(
        "--configs",
        type=str,
        default="dense,sink_local,flat_qsa,zha,zhav,zhav_ada,zhav_headp",
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.6-35B-A3B-FP8")
    parser.add_argument("--quantization", type=str, default="auto", choices=["auto", "none", "8bit", "4bit"])
    parser.add_argument("--zha_ckpt", type=str, default=None)
    parser.add_argument("--zhav_ckpt", type=str, default=None)
    parser.add_argument("--head_p_ckpt", type=str, default=None)
    parser.add_argument("--p", type=float, default=0.90)
    parser.add_argument("--adaptive_gate_beta", type=float, default=2.0)
    parser.add_argument("--v_summary", type=str, default="per_ref", choices=["per_ref", "mean_ref"])
    parser.add_argument("--tile", type=int, default=64)
    parser.add_argument("--seq_len", type=int, default=131072)
    parser.add_argument("--num_docs", type=int, default=4)
    parser.add_argument("--chunk_eval", type=int, default=1024, help="Chunk size for teacher-forced KV prefill.")
    parser.add_argument("--out_json", type=str, default="results/ppl/ppl_curve.json")
    args = parser.parse_args()

    model, tokenizer = load_qwen_model_and_tokenizer(args.model, quantization=args.quantization)
    model_type = getattr(getattr(model.config, "text_config", model.config), "model_type", None)
    rdim, rtheta = rope_params(model)
    device = next(model.parameters()).device

    docs = _load_long_eval_tokens(tokenizer, args.num_docs, args.seq_len)
    if not docs:
        raise RuntimeError("Failed to collect validation documents for PPL")

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    results: dict[str, dict] = {}

    for cfg in configs:
        hook = None
        if cfg == "sink_local":
            hook = SinkLocalHook(sink_tokens=4, window=1024, model_type=model_type)
        elif cfg == "flat_qsa":
            hook = FlatBlockIndexerHook(block_size=4, top_blocks=512, window=0, model_type=model_type)
        elif cfg in ("zha", "zhav", "zhav_ada", "zhav_headp", "zhav_meanref"):
            ckpt_path = args.zha_ckpt if cfg == "zha" else args.zhav_ckpt
            if not ckpt_path:
                print(f"[skip] {cfg}: missing checkpoint")
                continue
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            hp = None
            if cfg == "zhav_headp":
                if not args.head_p_ckpt:
                    print("[skip] zhav_headp: missing --head_p_ckpt")
                    continue
                hp = torch.load(args.head_p_ckpt, map_location="cpu", weights_only=True)["head_p"]
            emit_res = cfg != "zha"
            beta = args.adaptive_gate_beta if cfg in ("zhav_ada", "zhav_headp") else 0.0
            v_sum = "mean_ref" if cfg == "zhav_meanref" else args.v_summary
            hook = ZhaVModelHook(
                refs=ckpt["refs"],
                p=args.p,
                chunk=int(ckpt.get("chunk", 4)),
                rotary_dim=int(ckpt.get("rotary_dim", rdim)),
                theta=float(ckpt.get("theta", rtheta)),
                max_levels=int(ckpt.get("levels", 6)),
                window=0,
                tile=args.tile,
                emit_residuals=emit_res,
                residual_gate=ckpt.get("residual_gates", 1.0) if emit_res else 0.0,
                adaptive_gate_beta=beta,
                head_p=hp,
                v_summary=v_sum,
                engine="masked",
                use_triton=torch.cuda.is_available(),
                model_type=model_type,
                expected_tokens=args.seq_len,
            )

        bucket_nll = {b[0]: 0.0 for b in BUCKETS}
        bucket_cnt = {b[0]: 0 for b in BUCKETS}
        chunk4k_nll: dict[tuple[int, int], float] = {}
        chunk4k_cnt: dict[tuple[int, int], int] = {}
        doc_key_shares: list[float] = []
        doc_total_vec_shares: list[float] = []

        ctx = hook.installed() if hook is not None else torch.no_grad()
        with ctx:
            for doc_idx, ids in enumerate(docs):
                if hook is not None:
                    hook.reset_counters()
                past_kv = None
                prev_last_logit = None
                for start in range(0, len(ids), args.chunk_eval):
                    stop = min(len(ids), start + args.chunk_eval)
                    chunk_ids = torch.tensor([ids[start:stop]], device=device)
                    with torch.inference_mode():
                        out = model(
                            input_ids=chunk_ids,
                            past_key_values=past_kv,
                            use_cache=True,
                        )
                    logits = out.logits[0]  # [C, V] (native dtype, avoid full fp32 copy)
                    past_kv = out.past_key_values

                    # Align predictions for tokens in [start, stop)
                    if prev_last_logit is not None:
                        pred_logits = torch.cat((prev_last_logit.unsqueeze(0), logits[:-1]), dim=0)
                        targets = chunk_ids[0]
                        pos_offset = start
                    else:
                        pred_logits = logits[:-1]
                        targets = chunk_ids[0, 1:]
                        pos_offset = start + 1

                    prev_last_logit = logits[-1].detach()
                    for sub_s in range(0, targets.shape[0], 512):
                        sub_e = min(targets.shape[0], sub_s + 512)
                        nlls = F.cross_entropy(pred_logits[sub_s:sub_e].float(), targets[sub_s:sub_e], reduction="none")
                        g_pos = torch.arange(pos_offset + sub_s, pos_offset + sub_e, device=device)
                        for b_name, lo, hi in BUCKETS:
                            m = (g_pos >= lo) & (g_pos < hi)
                            cnt = int(m.sum().item())
                            if cnt > 0:
                                bucket_nll[b_name] += float(nlls[m].sum().item())
                                bucket_cnt[b_name] += cnt
                        # Track 4K chunk NLLs for paired bootstrap CIs
                        c_ids = (g_pos // 4096).tolist()
                        nll_list = nlls.tolist()
                        for cid, nv in zip(c_ids, nll_list):
                            key = (doc_idx, int(cid))
                            chunk4k_nll[key] = chunk4k_nll.get(key, 0.0) + nv
                            chunk4k_cnt[key] = chunk4k_cnt.get(key, 0) + 1

                if hook is not None:
                    hook.assert_zero_fallbacks()
                    if hasattr(hook, "summary"):
                        st = hook.summary()
                        if st.get("key_share") is not None:
                            doc_key_shares.append(float(st["key_share"]))
                        if st.get("prefill_total_vec_share") is not None:
                            doc_total_vec_shares.append(float(st["prefill_total_vec_share"]))

        summary = {}
        tot_nll, tot_cnt = 0.0, 0
        for b_name, _, _ in BUCKETS:
            c = bucket_cnt[b_name]
            if c > 0:
                mean_nll = bucket_nll[b_name] / c
                summary[b_name] = {"nll": mean_nll, "ppl": math.exp(min(mean_nll, 20.0)), "tokens": c}
                tot_nll += bucket_nll[b_name]
                tot_cnt += c
        summary["overall"] = {
            "nll": tot_nll / max(1, tot_cnt),
            "ppl": math.exp(min(tot_nll / max(1, tot_cnt), 20.0)),
            "tokens": tot_cnt,
        }
        if doc_key_shares:
            summary["key_share"] = sum(doc_key_shares) / len(doc_key_shares)
        if doc_total_vec_shares:
            summary["total_vec_share"] = sum(doc_total_vec_shares) / len(doc_total_vec_shares)
        summary["chunk4k_nlls"] = [
            {"doc": d_i, "chunk": c_i, "nll": chunk4k_nll[(d_i, c_i)] / chunk4k_cnt[(d_i, c_i)], "tokens": chunk4k_cnt[(d_i, c_i)]}
            for (d_i, c_i) in sorted(chunk4k_nll.keys())
        ]
        results[cfg] = summary
        print(f"[ppl:{cfg}] overall_ppl={summary['overall']['ppl']:.3f}")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved perplexity curve to {out_path}")


if __name__ == "__main__":
    main()
