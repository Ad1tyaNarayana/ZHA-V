"""Re-analyse ZHA-V per-prompt evaluation logs with paired permutation tests,
stratified paired bootstrap 95% CIs, and Holm-Bonferroni correction (E8).

Usage:
    python scripts/10_reanalyze_stats.py \
        --eval_dir /path/to/runs/eval_35b \
        --out results/colab_35b/reanalyzed_stats_e8.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_file(path: Path) -> dict:
    rows = load_jsonl(path)
    scores = [float(r["score"]) for r in rows]
    dk = [float(r["decode_key_share"]) for r in rows if r.get("decode_key_share") is not None]
    dtv = [float(r["decode_total_vec_share"]) for r in rows if r.get("decode_total_vec_share") is not None]
    pk = [float(r["prefill_key_share"]) for r in rows if r.get("prefill_key_share") is not None]
    ptv = [float(r["prefill_total_vec_share"]) for r in rows if r.get("prefill_total_vec_share") is not None]
    return {
        "file": path.name,
        "n": len(rows),
        "mean_score": round(float(np.mean(scores)), 6) if scores else None,
        "decode_key_share_pct": round(100.0 * float(np.mean(dk)), 4) if dk else None,
        "decode_total_vec_pct": round(100.0 * float(np.mean(dtv)), 4) if dtv else None,
        "prefill_key_share_pct": round(100.0 * float(np.mean(pk)), 4) if pk else None,
        "prefill_total_vec_pct": round(100.0 * float(np.mean(ptv)), 4) if ptv else None,
    }


def pair_rows(rows_a: list[dict], rows_b: list[dict]) -> list[tuple[str, float, float]]:
    """Pair two runs by prompt_id (verifying prompt_sha256 match)."""
    map_b = {r["prompt_id"]: r for r in rows_b}
    pairs = []
    for ra in rows_a:
        pid = ra["prompt_id"]
        if pid not in map_b:
            continue
        rb = map_b[pid]
        if ra.get("prompt_sha256") and rb.get("prompt_sha256"):
            assert ra["prompt_sha256"] == rb["prompt_sha256"], (
                f"SHA mismatch for {pid}: {ra['prompt_sha256']} vs {rb['prompt_sha256']}"
            )
        task = str(ra.get("task", "all"))
        pairs.append((task, float(ra["score"]), float(rb["score"])))
    return pairs


def paired_sign_flip_permutation_p(diffs: np.ndarray, n_perm: int = 100_000, seed: int = 42) -> tuple[float, str]:
    """Two-sided paired sign-flip permutation test on per-prompt differences.
    Uses exact enumeration when the number of non-zero differences k <= 18,
    otherwise Monte Carlo with n_perm draws (+1 continuity correction).
    """
    nz = diffs[np.abs(diffs) > 1e-12]
    k = len(nz)
    if k == 0:
        return 1.0, "exact (0 nonzero)"
    obs = abs(float(np.sum(nz)))
    if k <= 18:
        ge = 0
        total = 1 << k
        for signs in itertools.product((-1.0, 1.0), repeat=k):
            val = abs(float(np.dot(nz, signs)))
            if val >= obs - 1e-12:
                ge += 1
        return ge / total, f"exact (2^{k}={total})"
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, k))
    perm_stats = np.abs(signs @ nz)
    p = (1 + int(np.sum(perm_stats >= obs - 1e-12))) / (1 + n_perm)
    return float(p), f"mc ({n_perm})"


def stratified_paired_bootstrap(
    pairs: list[tuple[str, float, float]],
    n_boot: int = 10_000,
    seed: int = 42,
) -> tuple[list[float], float]:
    """Stratified paired bootstrap (by task) returning (95% CI, two-sided bootstrap p-value)."""
    by_task: dict[str, np.ndarray] = defaultdict(list)
    for task, a, b in pairs:
        by_task[task].append(a - b)
    task_arrays = [np.array(v, dtype=np.float64) for v in by_task.values()]
    n_total = len(pairs)

    rng = np.random.default_rng(seed)
    boot_means = np.zeros(n_boot, dtype=np.float64)
    for arr in task_arrays:
        m = len(arr)
        idx = rng.integers(0, m, size=(n_boot, m))
        boot_means += arr[idx].sum(axis=1)
    boot_means /= n_total

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Centered two-sided bootstrap p-value
    obs = float(np.mean([a - b for _, a, b in pairs]))
    centered = boot_means - np.mean(boot_means)
    boot_p = (1 + int(np.sum(np.abs(centered) >= abs(obs) - 1e-12))) / (1 + n_boot)
    return [round(float(lo), 6), round(float(hi), 6)], round(float(boot_p), 6)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return [round(v, 6) for v in adjusted]


def analyze_pair(
    name: str,
    path_a: Path,
    path_b: Path,
    family: str,
    is_primary: bool = False,
) -> dict:
    rows_a = load_jsonl(path_a)
    rows_b = load_jsonl(path_b)
    pairs = pair_rows(rows_a, rows_b)
    a_vals = np.array([a for _, a, _ in pairs], dtype=np.float64)
    b_vals = np.array([b for _, _, b in pairs], dtype=np.float64)
    diffs = a_vals - b_vals

    perm_p, perm_method = paired_sign_flip_permutation_p(diffs)
    ci95, boot_p = stratified_paired_bootstrap(pairs)

    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(len(diffs) - wins - losses)

    sum_a = summarize_file(path_a)
    sum_b = summarize_file(path_b)

    return {
        "name": name,
        "family": family,
        "is_primary": is_primary,
        "n_paired": len(pairs),
        "file_a": path_a.name,
        "file_b": path_b.name,
        "mean_a": round(float(np.mean(a_vals)), 6),
        "mean_b": round(float(np.mean(b_vals)), 6),
        "diff_a_minus_b": round(float(np.mean(diffs)), 6),
        "diff_pts": round(100.0 * float(np.mean(diffs)), 2),
        "stratified_boot_ci95_pts": [round(100.0 * ci95[0], 2), round(100.0 * ci95[1], 2)],
        "perm_p": round(float(perm_p), 6),
        "perm_method": perm_method,
        "boot_p": boot_p,
        "win_tie_loss": {"wins_a": wins, "ties": ties, "losses_a": losses},
        "decode_key_share_a_pct": sum_a["decode_key_share_pct"],
        "decode_total_vec_a_pct": sum_a["decode_total_vec_pct"],
        "decode_key_share_b_pct": sum_b["decode_key_share_pct"],
        "decode_total_vec_b_pct": sum_b["decode_total_vec_pct"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ed = args.eval_dir
    specs = [
        # Primary comparisons (one per benchmark)
        ("ruler13_16k_p80_meanref_vs_zha", "ruler13_16k_zhav_meanref_p80.jsonl", "ruler13_16k_zha_p80.jsonl", "primary", True),
        ("ruler13_64k_p80_meanref_vs_zha", "ruler13_64k_zhav_meanref_p80.jsonl", "ruler13_64k_zha_p80.jsonl", "primary", True),
        ("mrcr_32k_meanref_vs_zha", "mrcr_32k_zhav_meanref_p95.jsonl", "mrcr_32k_zha_p95.jsonl", "primary", True),
        ("nolima_32k_perref_vs_meanref", "nolima_32k_zhav_p95.jsonl", "nolima_32k_zhav_meanref_p95.jsonl", "primary", True),
        ("lbv2_c8_meanref_vs_flatqsa_n14", "lbv2_c8l3r4_zhav_meanref_p95.jsonl", "lbv2_flat_qsa.jsonl", "primary", True),
        # Secondary comparisons (Holm-Bonferroni corrected)
        ("ruler13_16k_p80_meanref_vs_perref", "ruler13_16k_zhav_meanref_p80.jsonl", "ruler13_16k_zhav_p80.jsonl", "secondary", False),
        ("ruler13_16k_p80_perref_vs_zha", "ruler13_16k_zhav_p80.jsonl", "ruler13_16k_zha_p80.jsonl", "secondary", False),
        ("ruler13_16k_c8_p80_meanref_vs_zha", "ruler13_16k_c8l3r4_zhav_meanref_p80.jsonl", "ruler13_16k_c8l3r4_zha_p80.jsonl", "secondary", False),
        ("ruler13_16k_p95_meanref_vs_zha", "ruler13_16k_zhav_meanref_p95.jsonl", "ruler13_16k_zha_p95.jsonl", "secondary", False),
        ("ruler13_16k_p95_perref_vs_zha", "ruler13_16k_zhav_p95.jsonl", "ruler13_16k_zha_p95.jsonl", "secondary", False),
        ("mrcr_32k_meanref_vs_dense", "mrcr_32k_zhav_meanref_p95.jsonl", "mrcr_32k_dense.jsonl", "secondary", False),
        ("mrcr_32k_c8_meanref_vs_zha", "mrcr_32k_c8l3r4_zhav_meanref_p95.jsonl", "mrcr_32k_zha_p95.jsonl", "secondary", False),
        ("lbv2_c8_meanref_vs_dense_n14", "lbv2_c8l3r4_zhav_meanref_p95.jsonl", "lbv2_dense.jsonl", "secondary", False),
    ]

    comparisons = []
    for name, fa, fb, fam, is_prim in specs:
        pa, pb = ed / fa, ed / fb
        if pa.exists() and pb.exists():
            comparisons.append(analyze_pair(name, pa, pb, fam, is_prim))

    # Apply Holm-Bonferroni separately to primary (across benchmarks) and secondary families
    for fam in ("primary", "secondary"):
        idxs = [i for i, c in enumerate(comparisons) if c["family"] == fam]
        raw_ps = [comparisons[i]["perm_p"] for i in idxs]
        adj_ps = holm_bonferroni(raw_ps)
        for i, ap_val in zip(idxs, adj_ps):
            comparisons[i]["perm_p_holm"] = ap_val

    # Summarize all per-prompt JSONLs for TotalVec accounting
    file_summaries = {}
    for p in sorted(ed.glob("*.jsonl")):
        if p.name.endswith(".traces.jsonl"):
            continue
        file_summaries[p.name] = summarize_file(p)

    out_obj = {
        "note": "E8 re-analysis: two-sided paired sign-flip permutation test + stratified paired bootstrap 95% CI (10,000 draws) + Holm-Bonferroni correction.",
        "comparisons": comparisons,
        "file_summaries": file_summaries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")

    print(f"{'Comparison':<36} {'n':>3} {'Diff':>7} {'95% CI':>18} {'Perm p':>9} {'Holm p':>9} {'W/T/L':>9}")
    print("-" * 98)
    for c in comparisons:
        wtl = c["win_tie_loss"]
        ci = c["stratified_boot_ci95_pts"]
        print(
            f"{c['name']:<36} {c['n_paired']:>3} {c['diff_pts']:>+7.2f} "
            f"[{ci[0]:>+6.2f}, {ci[1]:>+6.2f}] {c['perm_p']:>9.5f} {c['perm_p_holm']:>9.5f} "
            f"{wtl['wins_a']}/{wtl['ties']}/{wtl['losses_a']:>2}"
        )


if __name__ == "__main__":
    main()
