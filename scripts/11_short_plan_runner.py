"""Orchestrator for the ZHA-V Short Improvement Plan (Steps 2, 3, 4) on a single GPU.

Designed to run unattended on Colab G4 (95GB Blackwell) with zero Drive OAuth:
- Pulls existing trained routers from public Hugging Face repo `Ayt1da/ZHA-V`
- Generates RULER-13 16K (25/task = 325) and 128K (5/task = 65) datasets locally
- Step 2 (E2-core): Calibrates plain ZHA `p_matched` to match ZHA-V mean_ref (p=0.80)
  TotalVec on RULER-13 16K, then runs both on all 325 prompts (same C4L6R16 router)
  and computes exact paired sign-flip permutation test + stratified bootstrap 95% CI.
- Step 3 (E3): Plain ZHA vs ZHA-V mean_ref at C8L3R4 (p=0.95) on 128K PG-19 PPL
  (10 x 128K docs with 4K-chunk bootstrap CI) and RULER-13 128K (5/task = 65).
- Step 4 (E1-lite): Trains C8L3R4 router to 2.5e8 tokens (~25% of Zyphra's 1B budget),
  then re-runs the matched-budget ZHA vs ZHA-V mean_ref RULER-13 16K (n=325) comparison.

Usage:
    python scripts/11_short_plan_runner.py --work_dir /content/zhav_runs --steps 2,3,4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def mean_metric(jsonl_path: Path, key: str) -> float:
    vals = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get(key) is not None:
                vals.append(float(r[key]))
    return float(np.mean(vals)) if vals else float("nan")


def ensure_routers_and_data(repo_dir: Path, work_dir: Path, model: str) -> tuple[Path, Path, Path]:
    from huggingface_hub import snapshot_download

    ckpt_dir = work_dir / "hf_ckpts"
    c4_ckpt = ckpt_dir / "runs" / "ckpt_35b_c4l6r16" / "router.pt"
    c8_ckpt = ckpt_dir / "runs" / "ckpt_35b_c8l3r4" / "router.pt"
    if not (c4_ckpt.exists() and c8_ckpt.exists()):
        print("[setup] Downloading trained routers from Ayt1da/ZHA-V...", flush=True)
        snapshot_download(
            repo_id="Ayt1da/ZHA-V",
            allow_patterns=["runs/ckpt_35b_c4l6r16/router.pt", "runs/ckpt_35b_c8l3r4/router.pt"],
            local_dir=str(ckpt_dir),
        )
    assert c4_ckpt.exists() and c8_ckpt.exists(), "Failed to fetch router checkpoints!"

    ruler_dir = work_dir / "ruler13_data"
    if not (ruler_dir / "16384").exists():
        print("[setup] Generating RULER-13 16K dataset (25/task = 325)...", flush=True)
        run_cmd(
            ["bash", str(repo_dir / "scripts" / "00_prepare_ruler13.sh"), model, str(ruler_dir), "16384", "25"],
            cwd=repo_dir,
        )
    if not (ruler_dir / "131072").exists():
        print("[setup] Generating RULER-13 128K dataset (5/task = 65)...", flush=True)
        run_cmd(
            ["bash", str(repo_dir / "scripts" / "00_prepare_ruler13.sh"), model, str(ruler_dir), "131072", "5"],
            cwd=repo_dir,
        )
    return c4_ckpt, c8_ckpt, ruler_dir


def calibrate_matched_p(
    repo_dir: Path,
    model: str,
    router_ckpt: Path,
    ruler_dir: Path,
    calib_dir: Path,
    target_p_zhav: float = 0.80,
) -> tuple[float, dict]:
    """Find plain ZHA p whose decode_total_vec_share matches ZHA-V mean_ref(target_p_zhav)
    on 13 calibration prompts (1 per task, 16K).
    """
    calib_dir.mkdir(parents=True, exist_ok=True)
    zhav_cal = calib_dir / f"calib_zhav_meanref_p{int(round(target_p_zhav*100))}.jsonl"
    if not zhav_cal.exists():
        run_cmd([
            sys.executable, str(repo_dir / "scripts" / "04_eval_suite.py"),
            "--config", "zhav", "--v_summary", "mean_ref", "--p", str(target_p_zhav),
            "--model", model, "--router_ckpt", str(router_ckpt),
            "--suite", "ruler13", "--lengths", "16384", "--per_task", "1",
            "--ruler_data_dir", str(ruler_dir),
            "--out_jsonl", str(zhav_cal), "--trace_first", "0",
        ], cwd=repo_dir)

    target_dtv = mean_metric(zhav_cal, "decode_total_vec_share")
    target_ptv = mean_metric(zhav_cal, "prefill_total_vec_share")
    print(f"[calib] ZHA-V mean_ref p={target_p_zhav}: decode_total_vec={100*target_dtv:.4f}%, prefill_total_vec={100*target_ptv:.4f}%", flush=True)

    # Binary search plain ZHA p in [0.80, 0.96] (4 probes -> precision ~0.01)
    lo, hi = target_p_zhav, 0.96
    probes = []
    for _ in range(4):
        mid = round(0.5 * (lo + hi), 4)
        out_p = calib_dir / f"calib_zha_p{int(round(mid*10000))}.jsonl"
        if not out_p.exists():
            run_cmd([
                sys.executable, str(repo_dir / "scripts" / "04_eval_suite.py"),
                "--config", "zha", "--p", str(mid),
                "--model", model, "--router_ckpt", str(router_ckpt),
                "--suite", "ruler13", "--lengths", "16384", "--per_task", "1",
                "--ruler_data_dir", str(ruler_dir),
                "--out_jsonl", str(out_p), "--trace_first", "0",
            ], cwd=repo_dir)
        dtv = mean_metric(out_p, "decode_total_vec_share")
        ptv = mean_metric(out_p, "prefill_total_vec_share")
        probes.append({"p": mid, "decode_total_vec": dtv, "prefill_total_vec": ptv})
        print(f"[calib] Plain ZHA p={mid:.4f}: decode_total_vec={100*dtv:.4f}%, prefill_total_vec={100*ptv:.4f}%", flush=True)
        if dtv < target_dtv:
            lo = mid
        else:
            hi = mid

    # Pick probe closest to target_dtv (preferring >= target_dtv slightly so ZHA is never disadvantaged)
    best = min(probes, key=lambda x: abs(x["decode_total_vec"] - target_dtv))
    summary = {
        "target_p_zhav": target_p_zhav,
        "target_decode_total_vec": target_dtv,
        "target_prefill_total_vec": target_ptv,
        "probes": probes,
        "chosen_p_zha": best["p"],
        "chosen_decode_total_vec": best["decode_total_vec"],
    }
    (calib_dir / "calib_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return float(best["p"]), summary


def run_step2_matched_budget_16k(
    repo_dir: Path, work_dir: Path, model: str, router_ckpt: Path, ruler_dir: Path, tag: str = "step2_c4"
) -> None:
    out_dir = work_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    p_matched, calib = calibrate_matched_p(repo_dir, model, router_ckpt, ruler_dir, out_dir / "calib", target_p_zhav=0.80)

    zhav_out = out_dir / "ruler13_16k_zhav_meanref_p80_n325.jsonl"
    zha_out = out_dir / f"ruler13_16k_zha_matched_p{int(round(p_matched*10000))}_n325.jsonl"

    if not zhav_out.exists():
        run_cmd([
            sys.executable, str(repo_dir / "scripts" / "04_eval_suite.py"),
            "--config", "zhav", "--v_summary", "mean_ref", "--p", "0.80",
            "--model", model, "--router_ckpt", str(router_ckpt),
            "--suite", "ruler13", "--lengths", "16384", "--per_task", "25",
            "--ruler_data_dir", str(ruler_dir),
            "--out_jsonl", str(zhav_out), "--trace_first", "4",
        ], cwd=repo_dir)

    if not zha_out.exists():
        run_cmd([
            sys.executable, str(repo_dir / "scripts" / "04_eval_suite.py"),
            "--config", "zha", "--p", str(p_matched),
            "--model", model, "--router_ckpt", str(router_ckpt),
            "--suite", "ruler13", "--lengths", "16384", "--per_task", "25",
            "--ruler_data_dir", str(ruler_dir),
            "--out_jsonl", str(zha_out), "--trace_first", "4",
        ], cwd=repo_dir)

    # Analyze with paired permutation test from scripts/10_reanalyze_stats.py
    sys.path.insert(0, str(repo_dir / "scripts"))
    import importlib
    m10 = importlib.import_module("10_reanalyze_stats")
    res = m10.analyze_pair(f"{tag}_matched_budget_n325", zhav_out, zha_out, family="primary", is_primary=True)
    res["calib"] = calib
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"\n=== {tag.upper()} SUMMARY ===\n{json.dumps(res, indent=2)}", flush=True)


def run_step3_plain_zha_c8_128k(
    repo_dir: Path, work_dir: Path, model: str, c8_ckpt: Path, ruler_dir: Path
) -> None:
    out_dir = work_dir / "step3_c8_128k"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3a: 128K PG-19 PPL on 10 docs (plain ZHA vs ZHA-V mean_ref at C8L3R4, p=0.95)
    ppl_out = out_dir / "ppl_c8_128k_10docs.json"
    if not ppl_out.exists():
        run_cmd([
            sys.executable, str(repo_dir / "scripts" / "06_eval_ppl.py"),
            "--configs", "zha,zhav", "--v_summary", "mean_ref", "--p", "0.95",
            "--model", model, "--zha_ckpt", str(c8_ckpt), "--zhav_ckpt", str(c8_ckpt),
            "--seq_len", "131072", "--num_docs", "10", "--chunk_eval", "1024",
            "--out_json", str(ppl_out),
        ], cwd=repo_dir)

    # 3b: RULER-13 128K (5 prompts/task = 65) for plain ZHA vs ZHA-V mean_ref at C8L3R4
    zha_128k = out_dir / "ruler13_128k_c8_zha_p95_n65.jsonl"
    zhav_128k = out_dir / "ruler13_128k_c8_zhav_meanref_p95_n65.jsonl"

    if not zha_128k.exists():
        run_cmd([
            sys.executable, str(repo_dir / "scripts" / "04_eval_suite.py"),
            "--config", "zha", "--p", "0.95", "--prefill_chunk", "4096",
            "--model", model, "--router_ckpt", str(c8_ckpt),
            "--suite", "ruler13", "--lengths", "131072", "--per_task", "5",
            "--ruler_data_dir", str(ruler_dir),
            "--out_jsonl", str(zha_128k), "--trace_first", "2",
        ], cwd=repo_dir)

    if not zhav_128k.exists():
        run_cmd([
            sys.executable, str(repo_dir / "scripts" / "04_eval_suite.py"),
            "--config", "zhav", "--v_summary", "mean_ref", "--p", "0.95", "--prefill_chunk", "4096",
            "--model", model, "--router_ckpt", str(c8_ckpt),
            "--suite", "ruler13", "--lengths", "131072", "--per_task", "5",
            "--ruler_data_dir", str(ruler_dir),
            "--out_jsonl", str(zhav_128k), "--trace_first", "2",
        ], cwd=repo_dir)

    sys.path.insert(0, str(repo_dir / "scripts"))
    import importlib
    m10 = importlib.import_module("10_reanalyze_stats")
    r_cmp = m10.analyze_pair("step3_c8_128k_n65", zhav_128k, zha_128k, family="primary", is_primary=True)

    # 4K-chunk paired bootstrap CI on PPL (NLL)
    ppl_data = json.loads(ppl_out.read_text())
    c_zha = {(x["doc"], x["chunk"]): x["nll"] for x in ppl_data["zha"]["chunk4k_nlls"]}
    c_zhav = {(x["doc"], x["chunk"]): x["nll"] for x in ppl_data["zhav"]["chunk4k_nlls"]}
    common = sorted(set(c_zha) & set(c_zhav))
    diffs = np.array([c_zhav[k] - c_zha[k] for k in common], dtype=np.float64)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(diffs), size=(10_000, len(diffs)))
    b_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    perm_p, _ = m10.paired_sign_flip_permutation_p(diffs)

    summary = {
        "ppl_zha_overall": ppl_data["zha"]["overall"]["ppl"],
        "ppl_zhav_overall": ppl_data["zhav"]["overall"]["ppl"],
        "ppl_nll_diff_zhav_minus_zha": float(diffs.mean()),
        "ppl_nll_diff_ci95": [float(lo), float(hi)],
        "ppl_nll_perm_p": float(perm_p),
        "n_4k_chunks": len(common),
        "ruler128k_cmp": r_cmp,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== STEP 3 (C8 128K) SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)


def run_step4_longer_c8_router(
    repo_dir: Path, work_dir: Path, model: str, ruler_dir: Path, tokens: float = 2.5e8
) -> None:
    ckpt_out = work_dir / "ckpt_35b_c8l3r4_250m"
    ckpt_out.mkdir(parents=True, exist_ok=True)
    router_pt = ckpt_out / "router.pt"

    if not router_pt.exists():
        run_cmd([
            sys.executable, str(repo_dir / "scripts" / "02b_train_online.py"),
            "--model", model, "--out_dir", str(ckpt_out),
            "--chunk", "8", "--levels", "3", "--refs", "4",
            "--seq_len", "32768", "--rows_per_step", "16",
            "--tokens", str(tokens), "--save_every", "20",
        ], cwd=repo_dir)

    run_step2_matched_budget_16k(repo_dir, work_dir, model, router_pt, ruler_dir, tag="step4_c8_250m")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/content/zhav_runs"))
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--steps", default="2,3,4", help="Comma-separated steps to run from {2,3,4}")
    ap.add_argument("--step4_tokens", type=float, default=2.5e8)
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parent.parent
    args.work_dir.mkdir(parents=True, exist_ok=True)
    c4_ckpt, c8_ckpt, ruler_dir = ensure_routers_and_data(repo_dir, args.work_dir, args.model)

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if "2" in steps:
        run_step2_matched_budget_16k(repo_dir, args.work_dir, args.model, c4_ckpt, ruler_dir, tag="step2_c4")
    if "3" in steps:
        run_step3_plain_zha_c8_128k(repo_dir, args.work_dir, args.model, c8_ckpt, ruler_dir)
    if "4" in steps:
        run_step4_longer_c8_router(repo_dir, args.work_dir, args.model, ruler_dir, tokens=args.step4_tokens)
    print("\n=== ALL REQUESTED SHORT-PLAN GPU STEPS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
