"""Online router distillation (Zyphra recipe, no teacher cache on disk).

Zyphra (arXiv:2610.42112, App. B-A): frozen backbone; only reference queries are trained
(R16, shared across levels and across query heads of a KV group); per-level KL between dense
attention pooled into tree nodes and the router's predicted node distribution, summed over
levels; AdamW(0.9, 0.95, eps=1e-15, wd=0), peak LR 3.2e-2, WSD (20 warmup steps, linear decay
over the last 20% to 1%), grad-clip 1.0, 32K context, 16 rows per step.

Here every full-attention layer call during a frozen forward pass computes its local KL on
sampled query positions and back-propagates into that layer's reference queries immediately,
so nothing is cached to disk and the token budget is only limited by forward throughput.

Deviation (documented): Zyphra trains ~1B tokens of a document-masked mid-training mixture;
we default to a smaller budget of naturally long documents (PG-19) plus EOS-separated packed
web text, because HF hybrid (Gated DeltaNet) layers do not support document masking here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from zhav.losses import multilevel_kl_loss
from zhav.model_hook import _get_attention_registry, detect_full_attention_layers, load_qwen_model_and_tokenizer, rope_params, text_config


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_text(text: str, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def wsd(step: int, total: int, warmup: int = 20) -> float:
    if step < warmup:
        return (step + 1) / warmup
    decay_start = int(0.8 * total)
    if step < decay_start:
        return 1.0
    return max(0.01, 1.0 - 0.99 * (step - decay_start) / max(1, total - decay_start))


def row_stream(tokenizer, seq_len: int, seed: int, pg19_weight: float):
    """Yield token rows of exactly ``seq_len``: PG-19 books (natural) or packed FineWeb-Edu."""
    from datasets import load_dataset

    rng = random.Random(seed)
    pg = iter(load_dataset("emozilla/pg19", split="train", streaming=True).shuffle(seed=seed, buffer_size=200))
    web = iter(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True).shuffle(seed=seed, buffer_size=2000))
    eos = tokenizer.eos_token_id
    while True:
        if rng.random() < pg19_weight:
            for row in pg:
                ids = tokenizer(row["text"], add_special_tokens=False).input_ids
                if len(ids) >= seq_len:
                    start = rng.randrange(0, len(ids) - seq_len + 1)
                    yield "pg19", ids[start : start + seq_len]
                    break
        else:
            buf: list[int] = []
            for row in web:
                buf.extend(tokenizer(row["text"], add_special_tokens=False).input_ids + [eos])
                if len(buf) >= seq_len:
                    yield "fineweb_edu_packed", buf[:seq_len]
                    break


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--quantization", default="auto", choices=["auto", "none", "8bit", "4bit"])
    ap.add_argument("--out_dir", default="runs/router_c4l6r16")
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--levels", type=int, default=6)
    ap.add_argument("--refs", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--rows_per_step", type=int, default=16)
    ap.add_argument("--tokens", type=float, default=1.0e8, help="training token budget (Zyphra: ~1e9)")
    ap.add_argument("--queries_per_row", type=int, default=256)
    ap.add_argument("--peak_lr", type=float, default=0.032)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--pg19_weight", type=float, default=0.6)
    ap.add_argument("--val_rows", type=int, default=8)
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=94121)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_qwen_model_and_tokenizer(args.model, quantization=args.quantization)
    for prm in model.parameters():
        prm.requires_grad_(False)
    tcfg = text_config(model)
    head_dim = int(getattr(tcfg, "head_dim"))
    kv_heads = int(getattr(tcfg, "num_key_value_heads"))
    rotary_dim, theta = rope_params(model)
    layers = detect_full_attention_layers(model)
    model_type = getattr(tcfg, "model_type", None)
    device = next(model.parameters()).device
    print(f"layers={layers} kv={kv_heads} d={head_dim} rotary_dim={rotary_dim} theta={theta}")

    gen = torch.Generator().manual_seed(args.seed)
    init = {lid: torch.randn(kv_heads, args.refs, head_dim, generator=gen) * 0.2 for lid in layers}
    refs = {lid: init[lid].clone().to(device).requires_grad_(True) for lid in layers}
    opts = {
        lid: torch.optim.AdamW([refs[lid]], lr=args.peak_lr, betas=(0.9, 0.95), eps=1e-15, weight_decay=0.0)
        for lid in layers
    }
    total_steps = max(1, int(args.tokens // (args.rows_per_step * args.seq_len)))
    state_path = out / "train_state.pt"
    log: list[dict] = []
    step = 0
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        for lid in layers:
            refs[lid].data.copy_(st["refs"][lid].to(device))
            opts[lid].load_state_dict(st["opts"][lid])
        step, log = st["step"], st["log"]
        print(f"resumed at step {step}/{total_steps}")

    iface = _get_attention_registry(model_type)
    dense_fn = iface._local_mapping.get("sdpa") or iface["sdpa"]
    ctx = {"train": True, "pos": None, "scale_den": 1.0, "levels": {}}

    def hook(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        lid = int(module.layer_idx)
        if lid in refs:
            with torch.enable_grad():
                loss, det = multilevel_kl_loss(
                    key[0].detach(), query[0, :, ctx["pos"]].detach(), ctx["pos"], refs[lid], scaling,
                    chunk=args.chunk, rotary_dim=rotary_dim, theta=theta, max_levels=args.levels,
                )
                if ctx["train"]:
                    (loss / ctx["scale_den"]).backward()
            agg = ctx["levels"].setdefault(lid, {})
            for k, v in det.items():
                agg[k] = agg.get(k, 0.0) + v
        return dense_fn(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)

    def run_row(ids: list[int], train: bool) -> None:
        rng = random.Random(hash(tuple(ids[:16])) & 0xFFFFFFFF)
        pos = sorted(rng.sample(range(256, len(ids)), args.queries_per_row))
        ctx.update(train=train, pos=torch.tensor(pos, device=device), scale_den=float(args.rows_per_step))
        iface._local_mapping["sdpa"] = hook
        try:
            with torch.no_grad():
                x = torch.tensor([ids], device=device)
                model(input_ids=x, use_cache=False, logits_to_keep=1)
        finally:
            iface._local_mapping["sdpa"] = dense_fn

    stream = row_stream(tok, args.seq_len, args.seed, args.pg19_weight)
    val_rows = [next(stream)[1] for _ in range(args.val_rows)]

    def validate() -> dict:
        ctx["levels"] = {}
        for r in val_rows:
            run_row(r, train=False)
        per_level: dict[str, float] = {}
        for lid, d in ctx["levels"].items():
            for k, v in d.items():
                per_level[k] = per_level.get(k, 0.0) + v / (len(val_rows) * len(layers))
        return {"per_level_kl": per_level, "sum_kl": sum(per_level.values())}

    if step == 0:
        v0 = validate()
        log.append({"step": 0, "val": v0})
        print("val@0", json.dumps(v0))

    t0 = time.perf_counter()
    while step < total_steps:
        lr = args.peak_lr * wsd(step, total_steps, args.warmup)
        for o in opts.values():
            for g in o.param_groups:
                g["lr"] = lr
        ctx["levels"] = {}
        sources = []
        for _ in range(args.rows_per_step):
            src, ids = next(stream)
            sources.append(src)
            run_row(ids, train=True)
        for lid in layers:
            torch.nn.utils.clip_grad_norm_([refs[lid]], 1.0)
            opts[lid].step()
            opts[lid].zero_grad(set_to_none=True)
        step += 1
        train_kl: dict[str, float] = {}
        for d in ctx["levels"].values():
            for k, v in d.items():
                train_kl[k] = train_kl.get(k, 0.0) + v / (args.rows_per_step * len(layers))
        tok_s = step * args.rows_per_step * args.seq_len / (time.perf_counter() - t0)
        log.append({"step": step, "lr": lr, "train_sum_kl": sum(train_kl.values()), "sources": sources, "tokens_per_s": tok_s})
        print(f"step {step}/{total_steps} lr={lr:.4g} kl={sum(train_kl.values()):.4f} tok/s={tok_s:.0f}", flush=True)
        if step % args.save_every == 0 or step == total_steps:
            _atomic_save(
                {"refs": {l: refs[l].detach().cpu() for l in layers}, "opts": {l: opts[l].state_dict() for l in layers}, "step": step, "log": log},
                state_path,
            )
            _atomic_save(
                {
                    "refs": {l: refs[l].detach().cpu() for l in layers},
                    "initial": init,
                    "chunk": args.chunk,
                    "levels": args.levels,
                    "R": args.refs,
                    "rotary_dim": rotary_dim,
                    "theta": theta,
                    "model": args.model,
                    "train_tokens": step * args.rows_per_step * args.seq_len,
                },
                out / "router.pt",
            )
            _atomic_text(json.dumps({"args": vars(args), "total_steps": total_steps, "log": log}, indent=1), out / "training_log.json")

    v1 = validate()
    log.append({"step": step, "val": v1})
    print("val@end", json.dumps(v1))
    _atomic_save(
        {
            "refs": {l: refs[l].detach().cpu() for l in layers},
            "initial": init,
            "chunk": args.chunk,
            "levels": args.levels,
            "R": args.refs,
            "rotary_dim": rotary_dim,
            "theta": theta,
            "model": args.model,
            "train_tokens": step * args.rows_per_step * args.seq_len,
        },
        out / "router.pt",
    )
    _atomic_text(json.dumps({"args": vars(args), "total_steps": total_steps, "log": log}, indent=1), out / "training_log.json")
    print(f"saved {out / 'router.pt'}")


if __name__ == "__main__":
    main()
