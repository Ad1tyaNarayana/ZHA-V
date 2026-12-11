"""Block 4: Zyphra-protocol evaluation harness (resumable, shardable, audited).

Suites
------
* ``ruler13``       Official NVIDIA RULER-13 JSONLs (scripts/00_prepare_ruler13.sh). Zyphra protocol:
                    chat template, thinking disabled, greedy, official per-task caps, answer prefix
                    prefilled as the assistant turn.
* ``longbench_v2``  THUDM/LongBench-v2. ``--lb_subset zyphra205`` keeps questions whose context is
                    >=128K tokens (Zyphra: 205 questions); prompts capped at 225,280 tokens keeping the
                    first/last halves. ``--lb_thinking on`` = Zyphra decoding (T=1, top-p .95, top-k 20,
                    presence 1.5, 32K reasoning + 4K answer); ``off`` = greedy direct answer (cheaper,
                    reported separately as a protocol variant).
* ``aime``          MathArena AIME 2026 (optionally 2025), thinking, Zyphra sampling, avg@k.
* ``nolima`` / ``mrcr``  Additional long-context retrieval stress tests (thinking off, greedy).
* ``ruler16k_frozen``    The 96 frozen v1 prompts (Qwen3.5-4B-Base continuity check; raw format).

Configs: dense | sink_local | flat_topk | zha | zhav | zhav_headp (all on the same loaded weights).
Every sparse prompt asserts zero dense fallbacks and logs prefill/decode key shares and per-level
routing counts (used by the roofline model).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tarfile
import time
import urllib.request
from pathlib import Path

import torch

from zhav.baselines import FlatBlockIndexerHook, SinkLocalHook
from zhav.eval_graders import grade_aime, grade_longbench_v2, grade_mrcr, grade_nolima, grade_ruler
from zhav.model_hook import ZhaVModelHook, load_qwen_model_and_tokenizer, rope_params, text_config
from zhav.prompting import (
    GREEDY_NO_THINK,
    LONGBENCH_V2_TEMPLATE,
    ZYPHRA_THINKING,
    GenConfig,
    build_prompt,
    generate,
    render_messages,
    ruler_cap,
    strip_thinking,
    truncate_middle,
)

FROZEN_BASE_URL = "https://raw.githubusercontent.com/Ad1tyaNarayana/Qwen-3.5-Skim/main/evidence/cases"
FROZEN_TASKS = ["vt", "cwe", "niah_distractor", "niah_multikey"]
RULER13_TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery",
    "vt", "cwe", "fwe", "qa_1", "qa_2",
]
LB_CAP = 225_280


# ----------------------------------------------------------------------------- loaders
def load_ruler16k_frozen(cases_dir: Path) -> list[dict]:
    items = []
    for task in FROZEN_TASKS:
        path = cases_dir / f"final_{task}" / "validation.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            urllib.request.urlretrieve(f"{FROZEN_BASE_URL}/final_{task}/validation.jsonl", path)
        for i, line in enumerate(l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()):
            row = json.loads(line)
            items.append(dict(
                prompt_id=f"ruler16k_{task}_{i:02d}", suite="ruler", task=task, length=16384,
                user=row["input"], prefix=row.get("answer_prefix", ""), outputs=row["outputs"],
                gen=dict(GREEDY_NO_THINK, max_new_tokens=128 if task in ("cwe", "vt") else 64),
            ))
    return items


def load_ruler13(data_dir: Path, lengths: list[int], per_task: int) -> list[dict]:
    items = []
    for seq_len in lengths:
        for task in RULER13_TASKS:
            cands = [data_dir / str(seq_len) / task / "validation.jsonl", data_dir / str(seq_len) / f"{task}.jsonl"]
            path = next((p for p in cands if p.exists()), None)
            if path is None:
                raise FileNotFoundError(f"Missing RULER-13 {task}@{seq_len} in {data_dir}; run scripts/00_prepare_ruler13.sh")
            rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            for i, row in enumerate(rows[:per_task]):
                items.append(dict(
                    prompt_id=f"ruler13_{seq_len}_{task}_{i:03d}", suite="ruler", task=task, length=seq_len,
                    user=row["input"], prefix=row.get("answer_prefix", ""), outputs=row["outputs"],
                    gen=dict(GREEDY_NO_THINK, max_new_tokens=ruler_cap(task)),
                ))
    return items


def load_longbench_v2(tokenizer, subset: str, limit: int, thinking: bool, cache_dir: Path) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("THUDM/LongBench-v2", split="train")
    cache_dir.mkdir(parents=True, exist_ok=True)
    len_cache = cache_dir / "longbench_v2_context_tokens.json"
    ctx_tokens = json.loads(len_cache.read_text()) if len_cache.exists() else {}
    items = []
    for row in ds:
        rid = row["_id"]
        if rid not in ctx_tokens:
            ctx_tokens[rid] = len(tokenizer(row["context"], add_special_tokens=False).input_ids)
        if subset == "zyphra205" and ctx_tokens[rid] < 131_072:
            continue
        user = LONGBENCH_V2_TEMPLATE.format(
            context=row["context"], question=row["question"],
            A=row["choice_A"], B=row["choice_B"], C=row["choice_C"], D=row["choice_D"],
        )
        if thinking:
            gen = dict(ZYPHRA_THINKING, max_new_tokens=4096, reasoning_budget=32768)
        else:
            gen = dict(GREEDY_NO_THINK, max_new_tokens=128)
        items.append(dict(
            prompt_id=f"lbv2_{rid}", suite="longbench_v2", task=f"{row['domain']}|{row['difficulty']}",
            length=ctx_tokens[rid], user=user, prefix="", outputs=[row["answer"]], gen=gen, cap=LB_CAP,
        ))
    len_cache.write_text(json.dumps(ctx_tokens))
    print(f"[longbench_v2] subset={subset}: {len(items)} questions (Zyphra reports 205 for >=128K)")
    return items[:limit] if limit else items


def load_aime(years: list[str], samples: int, max_tokens: int) -> list[dict]:
    from datasets import load_dataset

    items = []
    for year in years:
        ds = load_dataset(f"MathArena/aime_{year}", split="train")
        for row in ds:
            idx = row.get("problem_idx", len(items))
            user = (
                "Solve the following math problem. Put your final answer (an integer from 0 to 999) within \\boxed{}.\n\n"
                + row["problem"]
            )
            for s in range(samples):
                items.append(dict(
                    prompt_id=f"aime{year}_{idx}_s{s}", suite="aime", task=f"aime{year}_{idx}", length=0,
                    user=user, prefix="", outputs=[str(row["answer"])], seed=1000 * s + int(idx),
                    gen=dict(ZYPHRA_THINKING, max_new_tokens=max_tokens),
                ))
    return items


def parse_nolima_needles(needles: list[dict], question_types: tuple[str, ...] = ("onehop", "twohop")) -> list[dict]:
    """Parse real amodaresi/NoLiMa needle_set.json entries into expanded (needle, question, args) specs."""
    tests: list[dict] = []
    default_chars = ["Yuki", "Stuart", "Katie", "Veronica", "Gary", "Megan", "Calvin", "Mandy"]
    default_tpl = (
        "You will answer a question based on the following book snippet:\n\n{haystack}\n\n"
        "Use the information provided in the book snippet to answer the question. Your answer should "
        "be short and based on either explicitly stated facts or strong, logical inferences.\n\n"
        "Question: {question}\n\nReturn only the final answer with no additional explanation or reasoning."
    )
    for entry in needles:
        if not isinstance(entry, dict):
            continue
        needle_tpl = entry.get("needle", "")
        task_tpl = entry.get("task_template") or default_tpl
        chars = entry.get("character_set") or default_chars
        questions = entry.get("questions") or {}
        if not isinstance(questions, dict):
            continue
        for t_id, t in (entry.get("tests") or {}).items():
            if not isinstance(t, dict):
                continue
            args = t.get("input_args", [])
            q_type_explicit = t.get("question_type")
            q_keys = [q_type_explicit] if q_type_explicit in questions else [k for k in question_types if k in questions]
            if not q_keys and questions:
                q_keys = [next(iter(questions.keys()))]
            for qk in q_keys:
                tests.append({
                    "id": str(entry.get("id", "")),
                    "test_id": str(t_id),
                    "question_type": str(qk),
                    "needle_tpl": needle_tpl,
                    "question_tpl": questions[qk],
                    "task_tpl": task_tpl,
                    "input_args": list(args),
                    "character_set": list(chars),
                })
    return tests


def load_nolima(tokenizer, lengths: list[int], per_length: int, hard: bool, cache_dir: Path, seed: int) -> list[dict]:
    from huggingface_hub import hf_hub_download, list_repo_files

    cache_dir.mkdir(parents=True, exist_ok=True)
    files = list_repo_files("amodaresi/NoLiMa", repo_type="dataset")
    needle_name = "needlesets/needle_set_hard.json" if hard else "needlesets/needle_set.json"
    needles = json.loads(Path(hf_hub_download("amodaresi/NoLiMa", needle_name, repo_type="dataset", local_dir=cache_dir)).read_text())
    hay_files = sorted(f for f in files if f.startswith("haystack/rand_shuffle/") and f.endswith(".txt"))
    texts = []
    if hay_files:
        for f in hay_files[:5]:
            texts.append(Path(hf_hub_download("amodaresi/NoLiMa", f, repo_type="dataset", local_dir=cache_dir)).read_text(errors="ignore"))
    else:
        tar = Path(hf_hub_download("amodaresi/NoLiMa", "books.tar.gz", repo_type="dataset", local_dir=cache_dir))
        out = cache_dir / "books"
        if not out.exists():
            with tarfile.open(tar) as tf:
                tf.extractall(out)
        texts = [p.read_text(errors="ignore") for p in sorted(out.rglob("*.txt"))[:5]]
    hay = tokenizer("\n\n".join(texts), add_special_tokens=False).input_ids

    tests = parse_nolima_needles(needles)
    if not tests:
        raise RuntimeError("Unrecognized NoLiMa needle-set schema; inspect needle_set.json")

    rng = random.Random(seed)
    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    items = []
    for seq_len in lengths:
        for i in range(per_length):
            spec = tests[i % len(tests)]
            chars = spec["character_set"]
            char = chars[rng.randrange(len(chars))]
            needle = spec["needle_tpl"].replace("{CHAR}", char)
            question = spec["question_tpl"]
            for j, a in enumerate(spec["input_args"]):
                needle = needle.replace(f"{{{j + 1}}}", str(a))
                question = question.replace(f"{{{j + 1}}}", str(a))
            n_ids = tokenizer("\n" + needle + "\n", add_special_tokens=False).input_ids
            budget = max(256, seq_len - len(n_ids) - 256)
            base = (hay * (budget // max(1, len(hay)) + 1))[:budget]
            pos = int(depths[i % len(depths)] * len(base))
            context = tokenizer.decode(base[:pos] + n_ids + base[pos:])
            user = spec["task_tpl"].replace("{haystack}", context).replace("{question}", question).strip()
            items.append(dict(
                prompt_id=f"nolima_{seq_len}_{i:03d}", suite="nolima", task=f"nolima_{seq_len // 1024}k", length=seq_len,
                user=user, prefix="", outputs=[char], gen=dict(GREEDY_NO_THINK, max_new_tokens=192),
            ))
    return items


def load_mrcr(per_needle: int, max_tokens_est: int) -> list[dict]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    items = []
    for n in (2, 4, 8):
        df = pd.read_parquet(hf_hub_download("openai/mrcr", f"{n}needle/{n}needle_0.parquet", repo_type="dataset"))
        taken = 0
        for i, row in df.iterrows():
            msgs = json.loads(row["prompt"]) if isinstance(row["prompt"], str) else list(row["prompt"])
            n_chars = sum(len(str(m.get("content", ""))) for m in msgs)
            if n_chars / 4 > max_tokens_est:
                continue
            items.append(dict(
                prompt_id=f"mrcr_{n}n_{i:04d}", suite="mrcr", task=f"mrcr_{n}needle", length=n_chars // 4,
                messages=msgs, prefix="", outputs=[str(row["answer"])], mrcr_prefix=str(row["random_string_to_prepend"]),
                gen=dict(GREEDY_NO_THINK, max_new_tokens=1024),
            ))
            taken += 1
            if taken >= per_needle:
                break
    return items


# ----------------------------------------------------------------------------- hooks
def make_hook(args, model_type: str, expected_tokens: int, default_rotary_dim: int = 64, default_theta: float = 1e7):
    if args.config == "dense":
        return None
    if args.config == "sink_local":
        return SinkLocalHook(sink_tokens=4, window=args.sink_window, tile=args.tile, model_type=model_type)
    if args.config == "flat_topk":
        return FlatBlockIndexerHook(block_size=args.flat_block, top_blocks=args.flat_top_blocks, window=0, tile=args.tile, model_type=model_type)
    ckpt = torch.load(args.router_ckpt, map_location="cpu", weights_only=True)
    head_p = None
    if args.config == "zhav_headp":
        head_p = torch.load(args.head_p_ckpt, map_location="cpu", weights_only=True)["head_p"]
    emit = args.config in ("zhav", "zhav_headp")
    return ZhaVModelHook(
        refs=ckpt["refs"],
        p=args.p,
        chunk=int(ckpt.get("chunk", 4)),
        rotary_dim=int(ckpt.get("rotary_dim", default_rotary_dim)),
        theta=float(ckpt.get("theta", default_theta)),
        max_levels=int(ckpt.get("levels", 6)),
        window=args.window,
        tile=args.tile,
        emit_residuals=emit,
        residual_gate=args.residual_gate,
        residual_max_level=args.residual_max_level,
        adaptive_gate_beta=args.adaptive_gate_beta,
        head_p=head_p,
        v_summary=args.v_summary,
        engine=args.engine,
        model_type=model_type,
        expected_tokens=expected_tokens,
    )


def grade(item: dict, completion: str) -> tuple[float, bool]:
    suite = item["suite"]
    if suite == "mrcr":
        s = grade_mrcr(completion.lstrip(), item["outputs"][0], item["mrcr_prefix"])
        return s, s >= 0.99
    answer = strip_thinking(completion)
    if suite == "ruler":
        return grade_ruler(answer, item["outputs"], item["task"])
    if suite == "nolima":
        return grade_nolima(answer, item["outputs"])
    if suite == "longbench_v2":
        return grade_longbench_v2(answer, item["outputs"][0])
    return grade_aime(answer, item["outputs"][0])


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=["dense", "sink_local", "flat_topk", "zha", "zhav", "zhav_headp"])
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--quantization", default="auto", choices=["auto", "none", "8bit", "4bit"])
    ap.add_argument("--suite", required=True, choices=["ruler13", "longbench_v2", "aime", "nolima", "mrcr", "ruler16k_frozen"])
    ap.add_argument("--prompt_format", default="auto", choices=["auto", "raw", "chat"])
    ap.add_argument("--router_ckpt")
    ap.add_argument("--head_p_ckpt")
    ap.add_argument("--p", type=float, default=0.95, help="Zyphra main setting p=0.95 (sweeps: 0.9, 0.8)")
    ap.add_argument("--window", type=int, default=0, help="0 = Zyphra (sink + current chunk)")
    ap.add_argument("--v_summary", default="per_ref", choices=["per_ref", "mean_ref"])
    ap.add_argument("--residual_gate", type=float, default=1.0)
    ap.add_argument("--residual_max_level", type=int, default=None)
    ap.add_argument("--adaptive_gate_beta", type=float, default=0.0)
    ap.add_argument("--engine", default="masked", choices=["masked", "sparse"])
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--prefill_chunk", type=int, default=0, help="Chunked KV prefill size for dense/native long-context models (0 = single-shot).")
    ap.add_argument("--tasks", default="", help="comma-separated task filter (optional)")
    ap.add_argument("--flat_block", type=int, default=4)
    ap.add_argument("--flat_top_blocks", type=int, default=512)
    ap.add_argument("--sink_window", type=int, default=2048)
    ap.add_argument("--lengths", default="65536,131072")
    ap.add_argument("--per_task", type=int, default=25)
    ap.add_argument("--ruler_data_dir", default="runs/ruler13_data")
    ap.add_argument("--cases_dir", default="assets/ruler16k_cases")
    ap.add_argument("--lb_subset", default="zyphra205", choices=["zyphra205", "all"])
    ap.add_argument("--lb_thinking", default="off", choices=["on", "off"])
    ap.add_argument("--lb_limit", type=int, default=0)
    ap.add_argument("--aime_years", default="2026")
    ap.add_argument("--aime_samples", type=int, default=16)
    ap.add_argument("--aime_max_tokens", type=int, default=81920)
    ap.add_argument("--nolima_hard", action="store_true")
    ap.add_argument("--mrcr_max_tokens", type=int, default=131072)
    ap.add_argument("--shard", default="0/1", help="i/n: evaluate every n-th prompt starting at i")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on total prompts after sharding/filtering")
    ap.add_argument("--trace_first", type=int, default=8, help="save decode routing traces for the first N prompts")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--seed", type=int, default=4721)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, tokenizer = load_qwen_model_and_tokenizer(args.model, quantization=args.quantization)
    model_type = getattr(text_config(model), "model_type", None) or getattr(model.config, "model_type", None)
    fmt = args.prompt_format
    if fmt == "auto":
        fmt = "raw" if ("Base" in args.model or args.suite == "ruler16k_frozen") else "chat"

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    cache = Path("runs/cache_datasets")
    if args.suite == "ruler16k_frozen":
        items = load_ruler16k_frozen(Path(args.cases_dir))
    elif args.suite == "ruler13":
        items = load_ruler13(Path(args.ruler_data_dir), lengths, args.per_task)
    elif args.suite == "longbench_v2":
        items = load_longbench_v2(tokenizer, args.lb_subset, args.lb_limit, args.lb_thinking == "on", cache)
    elif args.suite == "aime":
        items = load_aime(args.aime_years.split(","), args.aime_samples, args.aime_max_tokens)
    elif args.suite == "nolima":
        items = load_nolima(tokenizer, lengths, args.per_task, args.nolima_hard, cache / "nolima", args.seed)
    else:
        items = load_mrcr(args.per_task, args.mrcr_max_tokens)

    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    items = items[shard_i::shard_n]
    if args.tasks.strip():
        keep_tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
        items = [it for it in items if it.get("task") in keep_tasks]
    if args.limit > 0:
        items = items[: args.limit]

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path = out_path.with_suffix(".traces.jsonl")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["prompt_id"] for l in out_path.read_text().splitlines() if l.strip()}

    device = next(model.parameters()).device
    rdim, rtheta = rope_params(model)
    max_expected = max([it.get("length", 0) for it in items] + [1]) + 40000
    hook = make_hook(args, model_type, max_expected, default_rotary_dim=rdim, default_theta=rtheta)
    ctx = hook.installed() if hook is not None else torch.no_grad()
    n_traced = 0
    with ctx, out_path.open("a", encoding="utf-8") as f_out:
        for item in items:
            if item["prompt_id"] in done:
                continue
            g = item["gen"]
            if "messages" in item:
                text = render_messages(tokenizer, item["messages"], thinking=g.get("thinking", False))
            else:
                text = build_prompt(tokenizer, item["user"], fmt=fmt, thinking=g.get("thinking", False), assistant_prefix=item.get("prefix", ""))
            ids = tokenizer(text, add_special_tokens=False).input_ids
            if item.get("cap"):
                ids = truncate_middle(ids, item["cap"])
            input_ids = torch.tensor([ids], device=device)
            if "seed" in item:
                torch.manual_seed(item["seed"])
            if hook is not None:
                hook.reset_counters()
            t0 = time.perf_counter()
            completion, n_gen = generate(model, tokenizer, input_ids, GenConfig(**g), prefill_chunk=args.prefill_chunk)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            score, exact = grade(item, completion)

            rec = dict(
                prompt_id=item["prompt_id"], config=args.config, model=args.model, suite=item["suite"], task=item["task"],
                length_target=item.get("length", 0), prompt_tokens=len(ids), generated_tokens=n_gen,
                score=score, all_recovered=exact, elapsed_seconds=elapsed, prediction=completion[-4000:],
                expected=item["outputs"], prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                p=args.p if args.config.startswith("zha") else None, protocol=dict(fmt=fmt, **g),
            )
            if hook is not None:
                hook.assert_zero_fallbacks()
                summ = hook.summary()
                rec.update(summ)
                if n_traced < args.trace_first and hasattr(hook, "decode_trace"):
                    with trace_path.open("a") as f_tr:
                        f_tr.write(json.dumps(dict(prompt_id=item["prompt_id"], trace=hook.decode_trace())) + "\n")
                    n_traced += 1
            else:
                rec.update(dict(routed_calls=0, dense_fallbacks=0, key_share=1.0, decode_key_share=1.0, prefill_key_share=1.0))
            f_out.write(json.dumps(rec) + "\n")
            f_out.flush()
            ks = rec.get("decode_key_share")
            print(f"[{args.config}/{args.suite}] {item['prompt_id']} score={score:.3f} "
                  f"decode_keys={'n/a' if ks is None else f'{100 * ks:.2f}%'} t={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
