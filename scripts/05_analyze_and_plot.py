"""Block 5: Paired stratified bootstrap analysis, 4 publication figures, LaTeX tables, and verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def paired_bootstrap_ci(
    rows_a: list[dict],
    rows_b: list[dict],
    n_draws: int = 10000,
    seed: int = 4721,
) -> dict[str, object]:
    """Stratified whole-prompt paired bootstrap (matching Qwen-3.5-Skim statistical protocol)."""
    map_a = {r["prompt_id"]: r for r in rows_a}
    map_b = {r["prompt_id"]: r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    by_task: dict[str, list[str]] = defaultdict(list)
    for pid in common:
        by_task[map_a[pid]["task"]].append(pid)

    rng = random.Random(seed)
    diffs = []
    better = tied = worse = 0
    for pid in common:
        da = map_a[pid]["score"]
        db = map_b[pid]["score"]
        if da > db + 1e-12:
            better += 1
        elif db > da + 1e-12:
            worse += 1
        else:
            tied += 1

    for _ in range(n_draws):
        sampled = []
        for task, pids in by_task.items():
            sampled.extend(rng.choices(pids, k=len(pids)))
        mean_a = sum(map_a[pid]["score"] for pid in sampled) / len(sampled)
        mean_b = sum(map_b[pid]["score"] for pid in sampled) / len(sampled)
        diffs.append((mean_a - mean_b) * 100.0)

    diffs.sort()
    lo = diffs[int(0.025 * n_draws)]
    hi = diffs[int(0.975 * n_draws)]
    obs_diff = (sum(map_a[p]["score"] - map_b[p]["score"] for p in common) / max(1, len(common))) * 100.0
    return {
        "n_pairs": len(common),
        "diff_pct": obs_diff,
        "ci95_low": lo,
        "ci95_high": hi,
        "better_tied_worse": [better, tied, worse],
    }


def _plot_latency(latency_json: Path, e2e_json: Path, roofline_json: Path, fig_dir: Path) -> None:
    has_micro = latency_json.exists()
    has_roof = roofline_json.exists()
    has_e2e = e2e_json.exists()
    if not (has_micro or has_roof or has_e2e):
        return

    ncols = 2 if ((has_micro or has_roof) and has_e2e) else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.8 * ncols, 4.6))
    axes_list = list(axes) if ncols == 2 else [axes]
    ax_idx = 0

    if has_micro or has_roof:
        ax = axes_list[ax_idx]
        ax_idx += 1
        if has_micro:
            rows = json.loads(latency_json.read_text(encoding="utf-8"))
            by_method: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for r in rows:
                by_method[r["method"]].append((r["seq_len"], r["median_ms"]))
            for method, pts in sorted(by_method.items()):
                pts.sort()
                ax.plot([p[0] / 1024.0 for p in pts], [p[1] for p in pts], marker="o", linewidth=2, label=method)
        if has_roof:
            rdata = json.loads(roofline_json.read_text(encoding="utf-8"))
            for method, pts in sorted(rdata.get("curves", {}).items()):
                ax.plot(
                    [p["seq_len"] / 1024.0 for p in pts],
                    [p["latency_ms"] for p in pts],
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.85,
                    label=method,
                )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Context Length (K tokens)")
        ax.set_ylabel("Attention Decode TPOT (ms / tok)")
        ax.set_title("Attention Latency: Measured vs. Roofline (16K to 10M)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=6.5)

    if has_e2e:
        ax = axes_list[ax_idx]
        rows = json.loads(e2e_json.read_text(encoding="utf-8"))
        by_cfg: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for r in rows:
            by_cfg[r["config"]].append((r["seq_len"], r["decode_tok_per_s"]))
        for cfg, pts in sorted(by_cfg.items()):
            pts.sort()
            ax.plot([p[0] / 1024.0 for p in pts], [p[1] for p in pts], marker="s", linewidth=2, label=cfg)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Context Length (K tokens)")
        ax.set_ylabel("End-to-End Decode (tok/s)")
        ax.set_title("35B-A3B End-to-End Decode Throughput")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_latency_scaling.pdf")
    fig.savefig(fig_dir / "fig_latency_scaling.png", dpi=200)
    plt.close(fig)


def _plot_ppl_curve(ppl_json: Path, fig_dir: Path) -> None:
    if not ppl_json.exists():
        return
    data = json.loads(ppl_json.read_text(encoding="utf-8"))
    bucket_order = ["0-4K", "4K-16K", "16K-32K", "32K-64K", "64K-128K"]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for cfg, metrics in sorted(data.items()):
        xs, ys = [], []
        for idx, b in enumerate(bucket_order):
            if b in metrics:
                xs.append(idx)
                ys.append(metrics[b]["ppl"])
        if xs:
            ax.plot(xs, ys, marker="o", linewidth=2, label=cfg)
    ax.set_xticks(range(len(bucket_order)))
    ax.set_xticklabels(bucket_order)
    ax.set_xlabel("Token Position Bucket")
    ax.set_ylabel("Perplexity (lower is better)")
    ax.set_title("128K Position-Bucketed Perplexity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_ppl_curve.pdf")
    fig.savefig(fig_dir / "fig_ppl_curve.png", dpi=200)
    plt.close(fig)


def _plot_head_p_heatmap(head_p_pt: Path, fig_dir: Path) -> None:
    if not head_p_pt.exists():
        return
    payload = torch.load(head_p_pt, map_location="cpu", weights_only=True)
    hp_dict = payload.get("head_p", {})
    if not hp_dict:
        return
    layers = sorted(hp_dict.keys())
    mat = np.stack([hp_dict[l].float().cpu().numpy() for l in layers], axis=0)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.65, vmax=1.0)
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"L{l}" for l in layers])
    ax.set_xlabel("Query Head Index")
    ax.set_ylabel("Full-Attention Layer")
    ax.set_title("Calibrated Per-Head Top-p Thresholds (p_h)")
    fig.colorbar(im, ax=ax, label="Calibrated p_h")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_head_p_heatmap.pdf")
    fig.savefig(fig_dir / "fig_head_p_heatmap.png", dpi=200)
    plt.close(fig)


def _plot_task_breakdown(all_rows: dict[str, list[dict]], fig_dir: Path) -> None:
    if not all_rows:
        return
    configs = sorted(all_rows.keys())
    tasks = sorted({r["task"] for rows in all_rows.values() for r in rows})
    if not tasks:
        return

    x = np.arange(len(tasks))
    width = 0.8 / max(1, len(configs))
    fig, ax = plt.subplots(figsize=(max(9.0, 0.75 * len(tasks)), 4.8))
    for idx, cfg in enumerate(configs):
        vals = []
        for task in tasks:
            sub = [r["score"] * 100.0 for r in all_rows[cfg] if r["task"] == task]
            vals.append(sum(sub) / max(1, len(sub)))
        ax.bar(x + idx * width, vals, width=width, label=cfg)

    ax.set_xticks(x + width * (len(configs) - 1) / 2)
    ax.set_xticklabels(tasks, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Per-Task Breakdown Across SOTA 2026 Benchmarks")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_task_breakdown.pdf")
    fig.savefig(fig_dir / "fig_task_breakdown.png", dpi=200)
    plt.close(fig)


def _row_shares(rows: list[dict]) -> tuple[float, float]:
    """Return (decode_key_share_pct, total_vec_share_pct) across a list of prompt records."""
    dec_ks_vals = []
    tot_vec_vals = []
    for r in rows:
        dec_ks = r.get("decode_key_share")
        if dec_ks is None:
            dec_ks = r.get("key_share", 1.0)
        dec_ks_vals.append(float(dec_ks))

        dec_av = r.get("decode_available_keys") or r.get("available_keys") or 0.0
        dec_ex = r.get("decode_exact_keys")
        if dec_ex is None:
            dec_ex = float(dec_ks) * float(dec_av) if dec_av else 0.0
        dec_res = float(r.get("decode_residual_nodes", 0.0) or 0.0)
        if dec_av > 0:
            tot_vec_vals.append((float(dec_ex) + dec_res) / float(dec_av))
        else:
            tot_vec_vals.append(float(dec_ks))
    n = max(1, len(rows))
    return 100.0 * sum(dec_ks_vals) / n, 100.0 * sum(tot_vec_vals) / n


def _write_latex_table(all_rows: dict[str, list[dict]], out_tex: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Configuration & Score (\%) & Exact / All & Decode Key (\%) & Total Vec (\%) & Prompts \\",
        r"\midrule",
    ]
    for cfg, rows in sorted(all_rows.items()):
        if not rows:
            continue
        score = 100.0 * sum(r["score"] for r in rows) / len(rows)
        all_rec = sum(1 for r in rows if r["all_recovered"])
        dec_ks, tot_vec = _row_shares(rows)
        lines.append(
            f"{cfg.replace('_', r'\\_')} & {score:.2f} & {all_rec}/{len(rows)} & "
            f"{dec_ks:.2f} & {tot_vec:.2f} & {len(rows)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SOTA evaluation JSONLs, plot figures, emit LaTeX tables.")
    parser.add_argument("--eval_dir", type=str, default="results/eval")
    parser.add_argument("--latency_json", type=str, default="results/latency/latency_sweep.json")
    parser.add_argument("--e2e_json", type=str, default="results/latency/e2e_throughput.json")
    parser.add_argument("--roofline_json", type=str, default="results/latency/roofline_comparison.json")
    parser.add_argument("--ppl_json", type=str, default="results/ppl/ppl_curve.json")
    parser.add_argument("--head_p_pt", type=str, default="runs/ckpt_35b_zhav/head_p.pt")
    parser.add_argument("--out_dir", type=str, default="results/release")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    all_rows: dict[str, list[dict]] = {}
    for p in sorted(Path(args.eval_dir).glob("*.jsonl")):
        if p.name.endswith(".traces.jsonl"):
            continue
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            all_rows[p.stem] = rows

    fallbacks = sum(r.get("dense_fallbacks", 0) for rows in all_rows.values() for r in rows)
    summary = {"configs": {}, "paired_comparisons": {}, "total_dense_fallbacks": fallbacks}
    for cfg, rows in all_rows.items():
        dec_ks, tot_vec = _row_shares(rows)
        prefill_vals = [float(r["prefill_key_share"]) for r in rows if r.get("prefill_key_share") is not None]
        peak_bytes = max((int(r.get("peak_tree_bytes", 0) or 0) for r in rows), default=0)
        summary["configs"][cfg] = {
            "n": len(rows),
            "score_pct": 100.0 * sum(r["score"] for r in rows) / len(rows),
            "all_recovered": sum(1 for r in rows if r["all_recovered"]),
            "decode_key_share_pct": dec_ks,
            "total_vec_share_pct": tot_vec,
            "prefill_key_share_pct": (100.0 * sum(prefill_vals) / len(prefill_vals)) if prefill_vals else None,
            "peak_tree_gib": peak_bytes / (2 ** 30),
        }

    cfg_names = sorted(all_rows.keys())
    for i, a in enumerate(cfg_names):
        for b in cfg_names[i + 1 :]:
            summary["paired_comparisons"][f"{a}_minus_{b}"] = paired_bootstrap_ci(all_rows[a], all_rows[b])

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot_latency(Path(args.latency_json), Path(args.e2e_json), Path(args.roofline_json), fig_dir)
    _plot_ppl_curve(Path(args.ppl_json), fig_dir)
    _plot_head_p_heatmap(Path(args.head_p_pt), fig_dir)
    _plot_task_breakdown(all_rows, fig_dir)
    _write_latex_table(all_rows, table_dir / "main_results.tex")

    manifest = {}
    for f in sorted(out_dir.rglob("*")):
        if f.is_file() and f.name not in ("SHA256SUMS.json", "verify_release.py"):
            manifest[str(f.relative_to(out_dir))] = hashlib.sha256(f.read_bytes()).hexdigest()
    (out_dir / "SHA256SUMS.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    verifier_code = '''"""Zero-GPU standalone verifier for ZHA-V release artifacts."""
import hashlib, json
from pathlib import Path

root = Path(__file__).resolve().parent
sums = json.loads((root / "SHA256SUMS.json").read_text(encoding="utf-8"))
for rel, expected in sums.items():
    actual = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    assert actual == expected, f"Checksum mismatch for {rel}: {actual} != {expected}"
summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
assert summary.get("total_dense_fallbacks", -1) == 0, "Unexpected dense fallbacks detected"
print(json.dumps({"status": "passed", "verified_files": len(sums), "total_dense_fallbacks": 0}))
'''
    (out_dir / "verify_release.py").write_text(verifier_code, encoding="utf-8")
    print(f"Release artifacts written to {out_dir}")


if __name__ == "__main__":
    main()
