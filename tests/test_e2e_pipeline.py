"""End-to-end integration test executing the sprint scripts via subprocess on CPU."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import torch

from zhav.losses import _compute_dense_outputs


def test_full_pipeline_scripts_end_to_end(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # 1. Write 3 realistic mini teacher shards matching 01_cache_teacher.py schema.
    torch.manual_seed(101)
    kv, h, seq_len, d = 2, 8, 256, 64
    scale = 1.0 / math.sqrt(d)
    positions = [64, 96, 128, 160, 192, 224, 240, 255]
    pos_t = torch.tensor(positions, dtype=torch.long)

    for shard_idx in range(3):
        layers = {}
        for lid in (3, 7):
            k = torch.randn(kv, seq_len, d, dtype=torch.bfloat16)
            v = torch.randn(kv, seq_len, d, dtype=torch.bfloat16)
            q = torch.randn(h, len(positions), d, dtype=torch.bfloat16)
            o_dense = _compute_dense_outputs(k, v, q, pos_t, scale).to(torch.bfloat16)
            layers[lid] = {
                "key": k,
                "value": v,
                "queries": q,
                "dense_outputs": o_dense,
                "scale": scale,
            }
        torch.save(
            {
                "doc_id": f"synth_{shard_idx}",
                "source": "synthetic",
                "seq_len": seq_len,
                "positions": positions,
                "layers": layers,
            },
            cache_dir / f"shard_{shard_idx:04d}.pt",
        )

    # 2. Run 02_train_router.py for both ZHA and ZHA-V.
    ckpt_zha = tmp_path / "ckpt_zha"
    ckpt_zhav = tmp_path / "ckpt_zhav"
    for mode, out_dir, extra in [
        ("zha", ckpt_zha, []),
        ("zhav", ckpt_zhav, ["--lambda_out", "1.0", "--target_key_share", "0.45"]),
    ]:
        subprocess.run(
            [
                sys.executable,
                str(repo_root / "scripts" / "02_train_router.py"),
                "--cache_dir", str(cache_dir),
                "--out_dir", str(out_dir),
                "--mode", mode,
                "--chunk", "4",
                "--levels", "3",
                "--refs", "4",
                "--rotary_dim", "32",
                "--epochs", "1",
                "--val_shards", "1",
                *extra,
            ],
            check=True,
        )
        assert (out_dir / "router.pt").exists()
        assert (out_dir / "head_p.pt").exists()
        assert (out_dir / "training_metrics.json").exists()

    hp_data = torch.load(ckpt_zhav / "head_p.pt", map_location="cpu", weights_only=True)
    assert set(hp_data["head_p"].keys()) == {3, 7}
    assert hp_data["head_p"][3].shape == (h,)

    # 3. Run 03_bench_latency.py in microbench mode.
    lat_dir = tmp_path / "latency"
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "03_bench_latency.py"),
            "--mode", "microbench",
            "--lengths", "256,512",
            "--h", "8",
            "--kv", "2",
            "--d", "64",
            "--out_dir", str(lat_dir),
        ],
        check=True,
    )
    assert (lat_dir / "latency_sweep.json").exists()
    assert (lat_dir / "latency_sweep.csv").exists()
    lat_rows = json.loads((lat_dir / "latency_sweep.json").read_text(encoding="utf-8"))
    methods_seen = {r["method"] for r in lat_rows}
    assert {"dense_sdpa", "qsa_flat_4tok", "zhav_pytorch_c4l6r16"}.issubset(methods_seen)
    assert all(r["median_ms"] > 0 and math.isfinite(r["median_ms"]) for r in lat_rows)

    # 4. Run 05_analyze_and_plot.py with eval JSONLs + e2e + ppl + head_p, then run verify_release.py.
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    tasks = ["niah_multikey_1", "cwe", "vt"]
    for cfg, base_score, ks in [("dense", 0.96, 1.0), ("zha", 0.88, 0.05), ("zhav", 0.95, 0.05)]:
        lines = []
        for idx in range(6):
            t_name = tasks[idx % len(tasks)]
            sc = base_score if t_name != "cwe" or cfg != "zha" else 0.78
            lines.append(json.dumps({
                "prompt_id": f"p_{idx:02d}",
                "task": t_name,
                "score": sc,
                "all_recovered": sc >= 0.9,
                "key_share": ks,
                "dense_fallbacks": 0,
            }))
        (eval_dir / f"{cfg}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    e2e_json = lat_dir / "e2e_throughput.json"
    e2e_json.write_text(json.dumps([
        {"config": "dense", "seq_len": 16384, "decode_tok_per_s": 42.0},
        {"config": "dense", "seq_len": 65536, "decode_tok_per_s": 18.0},
        {"config": "zhav_triton_gqa", "seq_len": 16384, "decode_tok_per_s": 45.0},
        {"config": "zhav_triton_gqa", "seq_len": 65536, "decode_tok_per_s": 41.0},
    ]), encoding="utf-8")

    ppl_json = tmp_path / "ppl_curve.json"
    ppl_json.write_text(json.dumps({
        "dense": {"0-4K": {"ppl": 8.1}, "4K-16K": {"ppl": 7.4}, "64K-128K": {"ppl": 7.1}},
        "zhav": {"0-4K": {"ppl": 8.1}, "4K-16K": {"ppl": 7.5}, "64K-128K": {"ppl": 7.2}},
    }), encoding="utf-8")

    roof_json = lat_dir / "roofline_comparison.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "07_roofline_model.py"),
            "--out_json", str(roof_json),
        ],
        check=True,
    )
    assert roof_json.exists()

    rel_dir = tmp_path / "release"
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "05_analyze_and_plot.py"),
            "--eval_dir", str(eval_dir),
            "--latency_json", str(lat_dir / "latency_sweep.json"),
            "--e2e_json", str(e2e_json),
            "--roofline_json", str(roof_json),
            "--ppl_json", str(ppl_json),
            "--head_p_pt", str(ckpt_zhav / "head_p.pt"),
            "--out_dir", str(rel_dir),
        ],
        check=True,
    )

    for fig_name in ("fig_latency_scaling", "fig_task_breakdown", "fig_ppl_curve", "fig_head_p_heatmap"):
        assert (rel_dir / "figures" / f"{fig_name}.pdf").stat().st_size > 0
        assert (rel_dir / "figures" / f"{fig_name}.png").stat().st_size > 0

    assert (rel_dir / "tables" / "main_results.tex").exists()
    assert (rel_dir / "summary.json").exists()
    assert (rel_dir / "SHA256SUMS.json").exists()
    assert (rel_dir / "verify_release.py").exists()

    ver = subprocess.run(
        [sys.executable, str(rel_dir / "verify_release.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    ver_json = json.loads(ver.stdout)
    assert ver_json["status"] == "passed"
    assert ver_json["total_dense_fallbacks"] == 0
