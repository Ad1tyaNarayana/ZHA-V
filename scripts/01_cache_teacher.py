"""Block 2a: Offline teacher extraction for fast 35B-A3B router distillation.

Loads a frozen Qwen3.5 (4B or 35B-A3B) model in ``inference_mode()``, runs long-context
documents through prefill, and saves ``(K, V, sampled_Q, sampled_O_dense, positions, scale)``
for every full-attention layer. Subsequent router training takes ~20 minutes without
reloading the 35B backbone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from zhav.model_hook import (
    _get_attention_registry,
    detect_full_attention_layers,
    load_qwen_model_and_tokenizer,
)


def _load_mixed_texts(num_docs: int, min_chars: int = 8000, synthetic: bool = False) -> list[dict[str, str]]:
    if synthetic:
        vocab = [
            "theorem", "lemma", "gradient", "manifold", "attention", "cache", "matrix",
            "kernel", "memory", "router", "entropy", "sequence", "token", "variable",
            "function", "module", "residual", "spectral", "convergence", "bound",
        ]
        docs = []
        for idx in range(num_docs):
            rng = random.Random(1000 + idx)
            words = [rng.choice(vocab) for _ in range(min_chars // 5)]
            docs.append({"doc_id": f"synth_{idx:04d}", "source": "synthetic", "text": " ".join(words)})
        return docs

    from datasets import load_dataset

    sources = [
        ("emozilla/pg19", None, "train", "text", "pg19"),
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", "fineweb_edu"),
    ]
    collected: list[dict[str, str]] = []
    per_source = max(1, (num_docs + len(sources) - 1) // len(sources))

    for ds_name, ds_cfg, split, col, tag in sources:
        try:
            ds = load_dataset(ds_name, ds_cfg, split=split, streaming=True)
            taken = 0
            for row in ds:
                txt = row.get(col, "")
                if len(txt) >= min_chars:
                    collected.append({"doc_id": f"{tag}_{taken:04d}", "source": tag, "text": txt})
                    taken += 1
                    if taken >= per_source:
                        break
        except Exception as exc:
            print(f"[warn] Failed streaming {ds_name}: {exc}")

    if len(collected) < num_docs:
        print(f"[warn] Only collected {len(collected)}/{num_docs} HF docs; padding with synthetic.")
        collected.extend(_load_mixed_texts(num_docs - len(collected), min_chars=min_chars, synthetic=True))
    return collected[:num_docs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache offline Q/K/V/O teacher shards for ZHA-V training.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B-Base")
    parser.add_argument("--out_dir", type=str, default="teacher_cache")
    parser.add_argument("--num_docs", type=int, default=64)
    parser.add_argument("--seq_len", type=int, default=32768)
    parser.add_argument("--sample_queries", type=int, default=64)
    parser.add_argument("--seed", type=int, default=94121)
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic docs for smoke tests.")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--quantization", type=str, default="auto", choices=["auto", "none", "8bit", "4bit"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"

    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    model, tokenizer = load_qwen_model_and_tokenizer(args.model, torch_dtype="auto", quantization=args.quantization)

    full_layers = set(detect_full_attention_layers(model))
    print(f"Detected full-attention layers: {sorted(full_layers)}")

    docs = _load_mixed_texts(args.num_docs, min_chars=args.seq_len * 3, synthetic=args.synthetic)
    model_type = getattr(getattr(model.config, "text_config", model.config), "model_type", None)
    iface = _get_attention_registry(model_type)
    dense_fn = iface._local_mapping.get("sdpa") or iface["sdpa"]

    manifest_rows = []
    for doc_idx, doc in enumerate(docs):
        shard_path = out_dir / f"shard_{doc_idx:04d}.pt"
        if shard_path.exists():
            print(f"[skip] {shard_path.name} already exists")
            continue

        ids = tokenizer(doc["text"], add_special_tokens=False).input_ids
        if len(ids) < args.seq_len:
            repeats = (args.seq_len + len(ids) - 1) // max(1, len(ids))
            ids = (ids * repeats)[: args.seq_len]
        else:
            ids = ids[: args.seq_len]

        rng = random.Random(args.seed + doc_idx)
        pos_list = sorted(rng.sample(range(min(256, args.seq_len - 1), args.seq_len), args.sample_queries))
        pos_tensor = torch.tensor(pos_list, dtype=torch.long)

        captured: dict[int, dict[str, torch.Tensor | float]] = {}

        def capture_hook(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            lid = int(module.layer_idx)
            out_tuple = dense_fn(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
            if lid in full_layers:
                # Sample Q and dense attention output at sampled positions without storing [H, T, T].
                q_s = query[0, :, pos_tensor.to(query.device), :].detach().cpu().to(torch_dtype)
                # out_tuple[0] has shape [B, Q, H, D]
                o_s = out_tuple[0][0, pos_tensor.to(query.device), :, :].transpose(0, 1).detach().cpu().to(torch_dtype)
                captured[lid] = {
                    "key": key[0].detach().cpu().to(torch_dtype),
                    "value": value[0].detach().cpu().to(torch_dtype),
                    "queries": q_s,
                    "dense_outputs": o_s,
                    "scale": float(scaling),
                }
            return out_tuple

        iface._local_mapping["sdpa"] = capture_hook
        try:
            with torch.inference_mode():
                x = torch.tensor([ids], device=next(model.parameters()).device)
                _ = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        finally:
            if dense_fn is not None:
                iface._local_mapping["sdpa"] = dense_fn

        payload = {
            "doc_id": doc["doc_id"],
            "source": doc["source"],
            "seq_len": args.seq_len,
            "positions": pos_list,
            "layers": captured,
        }
        tmp_path = str(shard_path) + ".partial"
        torch.save(payload, tmp_path)
        Path(tmp_path).replace(shard_path)

        sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()
        manifest_rows.append({
            "shard": shard_path.name,
            "doc_id": doc["doc_id"],
            "source": doc["source"],
            "seq_len": args.seq_len,
            "sha256": sha,
        })
        print(f"[saved] {shard_path.name} ({len(captured)} layers)")

    manifest = {
        "model": args.model,
        "seq_len": args.seq_len,
        "sample_queries": args.sample_queries,
        "full_layers": sorted(full_layers),
        "shards": manifest_rows,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
