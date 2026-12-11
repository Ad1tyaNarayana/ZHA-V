# ZHA-V

Value residuals for [Zyphra Hierarchical Attention (ZHA)](https://arxiv.org/abs/2610.42112).

ZHA routes each decode query down a learned tree of key summaries and attends exactly to the leaves it selects. Everything it prunes is dropped. ZHA-V keeps a value summary for every tree node and folds each pruned subtree back into the softmax, using ZHA's log-partition lower bound as that subtree's weight. A `mean_ref` variant averages the per-reference value summaries into one vector per node, which makes the value tree 16× smaller.

The code covers training, evaluation and kernels on `Qwen/Qwen3.6-35B-A3B-FP8`, with `Qwen/Qwen4-35B-A3B-FP8` as a cross-generation reference. It builds on [Qwen-3.5-Skim](https://github.com/Ad1tyaNarayana/Qwen-3.5-Skim).

- Trained routers and raw per-prompt logs: [huggingface.co/Ayt1da/ZHA-V](https://huggingface.co/Ayt1da/ZHA-V)

![ZHA-V Overview](assets/figures/01_zhav_overview.png)

## Results at a glance

All numbers are from `results/`. Sample sizes are small in places, so check the summary JSONs below for CIs and caveats.

![Equal p vs Matched TotalVec Verdict](assets/figures/02_matched_budget_verdict.png)

| | Result |
|---|---|
| Attention output MSE, 35B (n=30 held-out shards) | 2.64–3.57× lower than ZHA at equal `p`; 1.4–1.6× lower at a matched total-vector budget |
| RULER-13 16K, equal `p=0.80` (n=78) | `mean_ref` 90.38% vs. ZHA 82.33% (+8.06 pts, 95% CI [+3.25, +13.59], perm p=0.00098, Holm p=0.0049) |
| **RULER-13 16K, matched `TotalVec` (n=325, C4)** | **ZHA (`p=0.86`, 1.03% TotalVec) 93.23% vs. ZHA-V (`p=0.80`, 1.18% TotalVec) 87.00% (−6.23 pts, perm p=9e-5)** |
| **RULER-13 16K, matched `TotalVec` (n=325, C8 250M)** | **ZHA (`p=0.85`, 2.78% TotalVec) 91.85% vs. ZHA-V (`p=0.80`, 2.73% TotalVec) 88.89% (−2.95 pts, perm p=0.013)** |
| **Plain ZHA C8 128K control (`p=0.95`)** | **10-doc PPL: ZHA 8.237 vs. ZHA-V 8.243; RULER 128K (n=65): ZHA 96.92% vs. ZHA-V 98.46% (p=1.0)** |
| RULER-13 64K, `p=0.80` (n=26) | 87.31% vs. 82.31% (+5.00 pts, CI [−0.58, +10.58], perm p=0.25) |
| OpenAI MRCR ≤32K (n=18) | `mean_ref` 89.49% vs. ZHA 84.36% (perm p=0.25); Dense scores 89.51% |
| Decode kernel, L4, native-GQA Dense baseline | C8 1.34 ms vs. Dense 4.04 ms at 512K (3.02×), under a fixed 64-node/level cap |

See [`results/colab_35b/short_plan_summary.json`](results/colab_35b/short_plan_summary.json) and [`results/colab_35b/reanalyzed_stats_e8.json`](results/colab_35b/reanalyzed_stats_e8.json) for all paired permutation tests, stratified bootstrap 95% CIs, and `TotalVec` accounting.

![Layer-Level MSE vs Long-Context Benchmarks](assets/figures/03_mse_vs_benchmarks.png)

![128K Perplexity Control and L4 Decode Kernel Scaling](assets/figures/04_128k_ppl_and_latency.png)

Not everything favors ZHA-V:
- **At matched `TotalVec`, raising plain ZHA's `p` beats ZHA-V value residuals on RULER-13 16K** (−6.23 pts at C4; −2.95 pts with the 250M-token C8 router). Value residuals win on layer-level output MSE (`1.4–1.6×`) and 16× memory reduction (`mean_ref`), not on downstream retrieval accuracy per vector read.
- **C8 128K parity comes from geometry:** Plain ZHA C8 matches ZHA-V C8 on 128K PG-19 PPL (8.237 vs. 8.243) and 128K RULER-13 (96.92% vs. 98.46%).
- `mean_ref` is worse than `per_ref` on NoLiMa (28% vs. 36%, `p=0.50`). Flat-QSA scores 40% there.
- The MRCR and equal-`p=0.80` gains don't carry over to the shallower C8 L3 R4 tree.
- End to end, every sparse configuration is still slower than dense in the eager HuggingFace harness.
- The H100 numbers come from an analytical roofline model. They are not measurements.

## Hardware

- Router training and all 35B evaluations ran on an NVIDIA RTX PRO 6000 Blackwell (Colab G4, 95 GB).
- The preliminary 4B experiments and the latency sweeps ran on an A100-80GB and an L4.
- We did not run anything on an H100.

## Repository layout

```text
zhav/
  tree.py, tree_cache.py   key/value summary tree and BF16 per-layer tree buffers (per_ref / mean_ref)
  routing.py               top-down routing and GQA block-union selection
  masked_engine.py         exact masked prefill+decode engine used for all accuracy evals
  attention.py             PyTorch reference for ZHA / ZHA-V attention
  triton_kernels.py        Triton decode kernels (GQA union, residual LSE merge, CUDA Graph support)
  model_hook.py            HuggingFace attention hook and audit counters
  baselines.py             Sink+Local and flat block top-k (Quest/QSA-style) baselines
  losses.py                multilevel KL distillation and per-head p calibration
  prompting.py             prompt templates and chunked prefill
  eval_graders.py          graders for RULER-13, NoLiMa, MRCR, LongBench v2
  roofline.py              analytical H100 decode roofline model (after ZHA App. D)
scripts/
  00_prepare_ruler13.sh        generate RULER-13 data (NVIDIA RULER)
  00b_gate0_real_v_ablation.py 4B real-value ablation
  01_cache_teacher.py, 02_train_router.py, 02b_train_online.py   router training
  03_bench_latency.py          kernel microbenchmarks and end-to-end throughput
  04_eval_suite.py             accuracy evals
  05_analyze_and_plot.py       paired bootstrap CIs and summary tables
  06_eval_ppl.py               128K position-bucketed perplexity
  07_roofline_model.py         roofline curves and crossover points
  09_upload_artifacts_hf.py    publish routers and raw logs to Hugging Face
  10_reanalyze_stats.py        paired permutation tests and Holm correction
  11_short_plan_runner.py      matched-TotalVec and C8 control runner
  12_build_social_visuals.py   regenerate dark-mode README / X summary cards
results/        archived summary JSON/CSV behind every number above
notebooks/      Colab notebook used for the runs
assets/         dark-mode README/social figures (`assets/figures/`) and small 4B tensors for local tests
tests/          unit tests, Triton parity tests, pipeline test
```

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest tests/
.venv/bin/python scripts/12_build_social_visuals.py  # rebuild dark-mode README / X cards
```

The Triton kernels need a Linux machine with a CUDA GPU. Without one, only the PyTorch reference paths and unit tests run.

## Citation

```bibtex
@misc{narayana2026zhav,
  title  = {ZHA-V: Do Value Residuals Help Hierarchical Sparse Attention?},
  author = {Bhat, Aditya Narayana},
  year   = {2026},
  howpublished = {\url{https://github.com/Ad1tyaNarayana/ZHA-V}}
}
```

## License

MIT. See [LICENSE](LICENSE).
