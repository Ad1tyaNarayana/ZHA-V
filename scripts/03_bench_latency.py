"""Block 3: CUDA-event latency (measured on RTX PRO 6000 Blackwell G4, A100-80GB, L4) & E2E throughput benchmark.

Supports two modes:
- ``--mode microbench``: Isolated attention-layer decode TPOT (ms/token) across 16K -> 1M
  testing Zyphra Figure 8 roofline crossovers (Dense SDPA, QSA flat 4-tok, ZHA-PyTorch,
  ZHA-V Triton C4 L6 R16, GQA-grouped C4 L6 R16, and fast C8 L3 R4).
- ``--mode e2e``: Full-model Prefill TTFT (s) and Decode Throughput (tok/s) on hybrid
  Qwen3.6-35B-A3B (or Qwen4-35B-A3B) across 16K -> 256K.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from zhav.attention import zha_v_attention_pytorch
from zhav.baselines import FlatBlockIndexerHook
from zhav.model_hook import ZhaVModelHook, detect_full_attention_layers, load_qwen_model_and_tokenizer, rope_params
from zhav.routing import select_blocks_and_residuals
from zhav.tree import build_tree
from zhav.triton_kernels import (
    HAS_TRITON,
    block_sparse_zhav_attention_triton,
    gqa_block_sparse_zhav_attention_triton,
)


def _measure_ms(fn: Callable[[], torch.Tensor], warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    for _ in range(warmup):
        _ = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
        for start, end in events:
            start.record()
            _ = fn()
            end.record()
        torch.cuda.synchronize()
        times = sorted(s.elapsed_time(e) for s, e in events)
    else:
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
    median = times[len(times) // 2]
    p90 = times[min(len(times) - 1, int(0.9 * len(times)))]
    return float(median), float(p90)


def _measure_ms_cudagraph(fn: Callable[[], torch.Tensor], warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    """Capture ``fn`` inside a CUDA Graph to remove Python dispatch overhead."""
    if not torch.cuda.is_available():
        return _measure_ms(fn, warmup=warmup, iters=iters)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            _ = fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _out = fn()
    return _measure_ms(lambda: g.replay(), warmup=warmup, iters=iters)


def _qsa_flat_proxy(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    block_means: torch.Tensor,
    scale: float,
    block_size: int = 4,
    top_blocks: int = 512,
    window: int = 128,
) -> torch.Tensor:
    """Flat 1-level 4-token micro-block sparse indexer matching Qwen4 QSA mechanics."""
    h, q_len, d = query.shape
    kv, t_len, _ = keys.shape
    groups = h // kv
    n_blk = block_means.shape[1]
    bm_exp = block_means.repeat_interleave(groups, dim=0)
    scores = torch.einsum("hqd,hnd->hqn", query.float(), bm_exp.float()) * scale
    k_top = min(top_blocks, n_blk)
    _, top_idx = torch.topk(scores, k=k_top, dim=-1)
    offsets = torch.arange(block_size, device=query.device)
    sel_toks = (top_idx[:, :, :, None] * block_size + offsets).reshape(h, q_len, -1)
    local = torch.arange(max(0, t_len - window), t_len, device=query.device)[None, None, :].expand(h, q_len, -1)
    ids = torch.cat((sel_toks, local), dim=-1).clamp(max=t_len - 1)
    kv_idx = (torch.arange(h, device=query.device) // groups)[:, None, None]
    k_sel = keys[kv_idx, ids]
    v_sel = values[kv_idx, ids]
    return F.scaled_dot_product_attention(
        query.reshape(h * q_len, 1, d),
        k_sel.reshape(h * q_len, -1, d),
        v_sel.reshape(h * q_len, -1, d),
        scale=scale,
    ).reshape(h, q_len, d)


def run_microbench(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    groups = args.h // args.kv
    scale = 1.0 / math.sqrt(args.d)

    rows = []
    for t_len in lengths:
        print(f"\n--- Attention microbench decode TPOT at T={t_len} ({device}) ---")
        try:
            torch.manual_seed(0)
            keys = torch.randn((args.kv, t_len, args.d), device=device, dtype=dtype)
            values = torch.randn((args.kv, t_len, args.d), device=device, dtype=dtype)
            query = torch.randn((args.h, 1, args.d), device=device, dtype=dtype)
            ends = torch.tensor([t_len], device=device, dtype=torch.long)

            q_b = query.unsqueeze(0)
            try:
                med_dense, p90_dense = _measure_ms(
                    lambda: F.scaled_dot_product_attention(q_b, keys.unsqueeze(0), values.unsqueeze(0), scale=scale, enable_gqa=True)
                )
            except TypeError:
                k_exp = keys.repeat_interleave(groups, dim=0).unsqueeze(0)
                v_exp = values.repeat_interleave(groups, dim=0).unsqueeze(0)
                med_dense, p90_dense = _measure_ms(lambda: F.scaled_dot_product_attention(q_b, k_exp, v_exp, scale=scale))
                del k_exp, v_exp
            rows.append({"seq_len": t_len, "method": "dense_sdpa", "median_ms": med_dense, "p90_ms": p90_dense})

            n_blk4 = t_len // 4
            bm4 = keys[:, : n_blk4 * 4].reshape(args.kv, n_blk4, 4, args.d).mean(dim=2)
            med_qsa, p90_qsa = _measure_ms(lambda: _qsa_flat_proxy(query, keys, values, bm4, scale))
            rows.append({"seq_len": t_len, "method": "qsa_flat_4tok", "median_ms": med_qsa, "p90_ms": p90_qsa})
            del bm4

            configs = [
                ("zhav_pytorch_c4l6r16", 4, 6, 16, False, False),
                ("zhav_triton_c4l6r16", 4, 6, 16, False, True),
                ("zhav_triton_gqa_c4l6r16", 4, 6, 16, True, True),
                ("zhav_triton_gqa_c8l3r4", 8, 3, 4, True, True),
            ]
            for label, chunk, max_lvl, r_cnt, gqa_u, use_tri in configs:
                if use_tri and not (HAS_TRITON and device == "cuda"):
                    continue
                refs = torch.randn((args.kv, r_cnt, args.d), device=device, dtype=torch.float32) * 0.2
                levels = build_tree(keys, values, refs, chunk=chunk, scale=scale, max_levels=max_lvl)

                def _step():
                    rt = select_blocks_and_residuals(
                        query, levels, ends=ends, chunk=chunk, p=args.p, groups=groups, scale=scale,
                        window=0, max_nodes_per_level=64, max_residuals_per_level=64,
                        gqa_pooled_selection=False, emit_residuals=True, use_triton_scorer=use_tri,
                    )
                    if use_tri:
                        if gqa_u:
                            return gqa_block_sparse_zhav_attention_triton(query, keys, values, rt, chunk, scale)
                        return block_sparse_zhav_attention_triton(query, keys, values, rt, chunk, scale)
                    return zha_v_attention_pytorch(query, keys, values, rt, chunk, scale)

                med, p90 = _measure_ms(_step)
                rows.append({"seq_len": t_len, "method": label, "median_ms": med, "p90_ms": p90})
                print(f"  {label:<26} median={med:.3f} ms  p90={p90:.3f} ms")
                if use_tri:
                    rt_fixed = select_blocks_and_residuals(
                        query, levels, ends=ends, chunk=chunk, p=args.p, groups=groups, scale=scale,
                        window=0, max_nodes_per_level=64, max_residuals_per_level=64,
                        gqa_pooled_selection=False, emit_residuals=True, use_triton_scorer=True,
                    )

                    def _kernel_step():
                        if gqa_u:
                            return gqa_block_sparse_zhav_attention_triton(query, keys, values, rt_fixed, chunk, scale)
                        return block_sparse_zhav_attention_triton(query, keys, values, rt_fixed, chunk, scale)

                    med_k, p90_k = _measure_ms(_kernel_step)
                    rows.append({"seq_len": t_len, "method": f"{label}_kernel_only", "median_ms": med_k, "p90_ms": p90_k})
                    print(f"  {label + '_kernel_only':<26} median={med_k:.3f} ms  p90={p90_k:.3f} ms")
                    try:
                        med_g, p90_g = _measure_ms_cudagraph(_step)
                        rows.append({"seq_len": t_len, "method": f"{label}_cudagraph", "median_ms": med_g, "p90_ms": p90_g})
                        print(f"  {label + '_cudagraph':<26} median={med_g:.3f} ms  p90={p90_g:.3f} ms")
                    except Exception as exc:
                        print(f"  [{label}_cudagraph skipped: {exc}]")
                del levels
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            del keys, values, query
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"  [OOM at T={t_len}] stopping microbench sweep: {exc}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                break
            raise

    (out_dir / "latency_sweep.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (out_dir / "latency_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seq_len", "method", "median_ms", "p90_ms"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved microbench sweep to {out_dir}")


def run_e2e(args) -> None:
    """Measure full-model TTFT (s) and Decode Throughput (tok/s) on 35B-A3B hybrid backbones."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]

    model, tokenizer = load_qwen_model_and_tokenizer(args.model, quantization=args.quantization)
    model_type = getattr(getattr(model.config, "text_config", model.config), "model_type", None)
    device = next(model.parameters()).device
    full_layers = detect_full_attention_layers(model)
    rdim, rtheta = rope_params(model)

    # Load trained router or construct random probe refs for pure speed benchmarking
    if args.router_ckpt:
        ckpt = torch.load(args.router_ckpt, map_location="cpu", weights_only=True)
        refs = ckpt["refs"]
        chunk = int(ckpt.get("chunk", 4))
        levels = int(ckpt.get("levels", 6))
        rotary_dim = int(ckpt.get("rotary_dim", rdim))
        theta = float(ckpt.get("theta", rtheta))
    else:
        cfg = getattr(model.config, "text_config", model.config)
        kv_heads = int(getattr(cfg, "num_key_value_heads", args.kv))
        head_dim = int(getattr(cfg, "head_dim", args.d))
        refs = {lid: torch.randn(kv_heads, 16, head_dim) * 0.2 for lid in full_layers}
        chunk, levels, rotary_dim, theta = 4, 6, rdim, rtheta

    e2e_configs = [c.strip() for c in args.e2e_configs.split(",") if c.strip()]
    rows = []

    for cfg_name in e2e_configs:
        hook = None
        if cfg_name == "flat_qsa":
            hook = FlatBlockIndexerHook(block_size=4, top_blocks=512, window=0, tile=64, model_type=model_type)
        elif cfg_name in ("zhav_triton_gqa", "zhav_triton_meanref"):
            v_sum = "mean_ref" if cfg_name == "zhav_triton_meanref" else "per_ref"
            hook = ZhaVModelHook(
                refs=refs, p=args.p, chunk=chunk, rotary_dim=rotary_dim, theta=theta, max_levels=levels, window=0,
                tile=64, emit_residuals=True, v_summary=v_sum, engine="sparse", use_triton=True,
                use_gqa_kernel=(cfg_name == "zhav_triton_gqa"), model_type=model_type,
            )

        ctx = hook.installed() if hook is not None else torch.no_grad()
        with ctx:
            # 1-shot warmup so Triton/CUDA kernels are compiled before T=16384 timing
            if hook is not None:
                hook.reset_counters()
            warm_ids = torch.randint(100, 10000, (1, 128), device=device)
            with torch.inference_mode():
                w_out = model(input_ids=warm_ids, use_cache=True)
                w_kv = w_out.past_key_values
                w_tok = w_out.logits[:, -1:, :].argmax(dim=-1)
                for _ in range(4):
                    w_dec = model(input_ids=w_tok, past_key_values=w_kv, use_cache=True)
                    w_kv = w_dec.past_key_values
                    w_tok = w_dec.logits[:, -1:, :].argmax(dim=-1)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            del warm_ids, w_out, w_kv, w_dec
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for t_len in lengths:
                try:
                    if hook is not None:
                        hook.reset_counters()
                    prompt_ids = torch.randint(100, 10000, (1, t_len), device=device)

                    # Measure Prefill TTFT
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        out = model(input_ids=prompt_ids, use_cache=True)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                    ttft_s = time.perf_counter() - t0
                    past_kv = out.past_key_values
                    next_tok = out.logits[:, -1:, :].argmax(dim=-1)

                    # Measure Decode Throughput over args.gen_tokens steps
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    with torch.inference_mode():
                        for _ in range(args.gen_tokens):
                            dec_out = model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
                            past_kv = dec_out.past_key_values
                            next_tok = dec_out.logits[:, -1:, :].argmax(dim=-1)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                    dec_s = time.perf_counter() - t1
                    tok_per_sec = args.gen_tokens / max(dec_s, 1e-9)
                    tpot_ms = (dec_s / args.gen_tokens) * 1000.0

                    row = {
                        "model": args.model,
                        "config": cfg_name,
                        "seq_len": t_len,
                        "gen_tokens": args.gen_tokens,
                        "ttft_s": ttft_s,
                        "decode_tok_per_s": tok_per_sec,
                        "decode_tpot_ms": tpot_ms,
                    }
                    rows.append(row)
                    print(f"[e2e:{cfg_name} T={t_len}] TTFT={ttft_s:.2f}s | {tok_per_sec:.1f} tok/s ({tpot_ms:.2f} ms/tok)")
                    del prompt_ids, past_kv, out
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        print(f"  [OOM e2e {cfg_name} T={t_len}]")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        break
                    raise

    (out_dir / "e2e_throughput.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved E2E throughput to {out_dir / 'e2e_throughput.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark attention microbench (16K-1M) or E2E 35B-A3B throughput.")
    parser.add_argument("--mode", type=str, default="microbench", choices=["microbench", "e2e"])
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.6-35B-A3B-FP8")
    parser.add_argument("--quantization", type=str, default="auto", choices=["auto", "none", "8bit", "4bit"])
    parser.add_argument("--router_ckpt", type=str, default=None)
    parser.add_argument("--e2e_configs", type=str, default="dense,flat_qsa,zhav_triton_gqa")
    parser.add_argument("--gen_tokens", type=int, default=64)
    parser.add_argument("--lengths", type=str, default="16384,65536,131072,262144,524288,1048576")
    parser.add_argument("--h", type=int, default=16)
    parser.add_argument("--kv", type=int, default=2)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--p", type=float, default=0.90)
    parser.add_argument("--out_dir", type=str, default="results/latency")
    args = parser.parse_args()

    if args.mode == "microbench":
        run_microbench(args)
    else:
        run_e2e(args)


if __name__ == "__main__":
    main()
