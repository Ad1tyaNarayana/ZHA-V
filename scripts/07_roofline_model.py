"""Compute analytical (modeled, not measured) H100 SXM5 decode roofline curves and crossover points (16K -> 10M)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from zhav.roofline import (
    RooflineHardware,
    fit_power_law_scaling,
    model_dense_decode,
    model_flat_qsa_decode,
    model_zhav_decode,
)

# Default empirical sublinear exponents (calibrated to Qwen3.6-35B-A3B C4 L6 & C8 L3 style growth)
DEFAULT_C4_L6 = {
    "exact_tokens": (0.85, 0.56),
    "residual_nodes": (1.40, 0.38),
    "level_candidates": [
        (0.55, 0.55),
        (0.45, 0.52),
        (0.35, 0.48),
        (0.28, 0.42),
        (0.20, 0.35),
        (0.12, 0.30),
    ],
}

DEFAULT_C8_L3 = {
    "exact_tokens": (1.20, 0.52),
    "residual_nodes": (1.10, 0.35),
    "level_candidates": [
        (0.45, 0.52),
        (0.30, 0.46),
        (0.15, 0.40),
    ],
}


def _eval_fit(fit: tuple[float, float], t_len: int) -> float:
    c, alpha = fit
    return c * (t_len ** alpha)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace_jsonl", default=None, help="Optional *.traces.jsonl from 04_eval_suite.py")
    ap.add_argument("--lengths", default="16384,32768,65536,131072,262144,524288,1048576,4194304,10000000")
    ap.add_argument("--out_json", default="results/latency/roofline_comparison.json")
    args = ap.parse_args()

    hw = RooflineHardware()
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]

    c4_fit = DEFAULT_C4_L6
    if args.trace_jsonl and Path(args.trace_jsonl).exists():
        traces = []
        for line in Path(args.trace_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                traces.extend(json.loads(line).get("trace", []))
        if len(traces) >= 16:
            c4_fit = fit_power_law_scaling(traces, n_levels=6)
            print(f"Fitted power-law scaling from {len(traces)} decode trace steps")

    curves: dict[str, list[dict[str, float]]] = {
        "dense_roofline": [],
        "flat_qsa_roofline": [],
        "zha_c4l6r16_roofline": [],
        "zhav_c4l6r16_roofline": [],
        "zhav_c8l3r4_roofline": [],
    }

    for t_len in lengths:
        t_dense = model_dense_decode(t_len, hw)
        t_flat = model_flat_qsa_decode(t_len, hw, block_size=4, top_blocks=512)

        c4_cands = [_eval_fit(f, t_len) for f in c4_fit["level_candidates"]]
        c4_exact = _eval_fit(c4_fit["exact_tokens"], t_len)
        c4_res = _eval_fit(c4_fit["residual_nodes"], t_len)
        t_zha = model_zhav_decode(t_len, c4_cands, c4_exact, residual_nodes=0.0, hw=hw, r=16, chunk=4, has_values_in_tree=False)
        t_zhav = model_zhav_decode(t_len, c4_cands, c4_exact, residual_nodes=c4_res, hw=hw, r=16, chunk=4, has_values_in_tree=True)

        c8_cands = [_eval_fit(f, t_len) for f in DEFAULT_C8_L3["level_candidates"]]
        c8_exact = _eval_fit(DEFAULT_C8_L3["exact_tokens"], t_len)
        c8_res = _eval_fit(DEFAULT_C8_L3["residual_nodes"], t_len)
        t_zhav_fast = model_zhav_decode(t_len, c8_cands, c8_exact, residual_nodes=c8_res, hw=hw, r=4, chunk=8, has_values_in_tree=True)

        for key, val in [
            ("dense_roofline", t_dense),
            ("flat_qsa_roofline", t_flat),
            ("zha_c4l6r16_roofline", t_zha),
            ("zhav_c4l6r16_roofline", t_zhav),
            ("zhav_c8l3r4_roofline", t_zhav_fast),
        ]:
            curves[key].append({"seq_len": t_len, "latency_ms": val})

    def _crossover(method_key: str, baseline_key: str) -> int | None:
        for m_row, b_row in zip(curves[method_key], curves[baseline_key]):
            if m_row["latency_ms"] < b_row["latency_ms"]:
                return int(m_row["seq_len"])
        return None

    crossovers = {
        "zhav_c4l6r16_vs_dense": _crossover("zhav_c4l6r16_roofline", "dense_roofline"),
        "zhav_c4l6r16_vs_flat_qsa": _crossover("zhav_c4l6r16_roofline", "flat_qsa_roofline"),
        "zhav_c8l3r4_vs_dense": _crossover("zhav_c8l3r4_roofline", "dense_roofline"),
        "zhav_c8l3r4_vs_flat_qsa": _crossover("zhav_c8l3r4_roofline", "flat_qsa_roofline"),
    }

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"hardware": hw.name, "crossovers": crossovers, "curves": curves}, indent=2), encoding="utf-8")
    print("Roofline crossovers:", json.dumps(crossovers))


if __name__ == "__main__":
    main()
