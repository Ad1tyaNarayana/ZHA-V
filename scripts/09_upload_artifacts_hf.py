"""Upload trained routers and raw eval/training logs from runs/ to a Hugging Face repo.

Run this where runs/ lives (e.g. Colab with Drive mounted). By default it does a dry run
that only lists what would be uploaded; pass --upload to push.

    python scripts/09_upload_artifacts_hf.py --runs_dir runs --repo_id <hf_user>/ZHA-V
    python scripts/09_upload_artifacts_hf.py --runs_dir runs --repo_id <hf_user>/ZHA-V --upload

Files are copied to a staging dir first. Absolute Colab/Drive paths inside JSON/JSONL files
are rewritten to relative ``runs/...`` paths, and the upload aborts if anything that looks
like an access token or an email address is found. The repo is created private; make it
public from the HF settings page once you've checked it.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

INCLUDE = [
    "ckpt_*/router.pt",
    "ckpt_*/head_p.pt",
    "ckpt_*/training_log.json",
    "ckpt_*/val_real_v_ablation.json",
    "eval_*/*.jsonl",
    "eval_*/*.json",
    "ppl*/*.json",
    "latency*/*.json",
    "latency*/*.csv",
    "gate0*/*.jsonl",
    "gate0*/*.json",
    "short_plan/ckpt_*/router.pt",
    "short_plan/ckpt_*/training_log.json",
    "short_plan/step*/*.jsonl",
    "short_plan/step*/*.json",
    "short_plan/step*/calib/*.jsonl",
    "short_plan/step*/calib/*.json",
]
# Large or regenerable: teacher activation caches, generated benchmark data, optimizer state.
EXCLUDE = ["val_cache*/*", "ruler13_data/*", "short_plan/ruler13_data/*", "*/train_state.pt", "*/*/train_state.pt", "*/tables/*"]

DRIVE_PATH_RE = re.compile(r"/content/drive/MyDrive/[^\"'\s]*?/runs(?=[/\"'])")
SECRET_RES = [
    re.compile(r"hf_[A-Za-z0-9]{30,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{30,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"[A-Za-z0-9._%+-]+@(gmail|googlemail|outlook|hotmail|yahoo|icloud)\.com"),
]
MAX_FILE_MB = 200


def select_files(runs_dir: Path) -> list[Path]:
    out = []
    for p in sorted(runs_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(runs_dir).as_posix()
        if any(fnmatch.fnmatch(rel, pat) for pat in EXCLUDE):
            continue
        if any(fnmatch.fnmatch(rel, pat) for pat in INCLUDE):
            out.append(p)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stage(runs_dir: Path, files: list[Path], dest: Path) -> list[str]:
    problems = []
    for src in files:
        rel = src.relative_to(runs_dir)
        dst = dest / "runs" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix in (".json", ".jsonl", ".csv"):
            text = src.read_text(encoding="utf-8")
            text = DRIVE_PATH_RE.sub("runs", text)
            for rx in SECRET_RES:
                if rx.search(text):
                    problems.append(f"{rel}: matches {rx.pattern}")
            dst.write_text(text, encoding="utf-8")
        else:
            shutil.copy2(src, dst)
    return problems


def write_card(dest: Path, repo_id: str, manifest: list[dict]) -> None:
    total_mb = sum(m["bytes"] for m in manifest) / 2**20
    card = f"""---
license: mit
tags:
- sparse-attention
- long-context
- hierarchical-attention
base_model: Qwen/Qwen3.6-35B-A3B-FP8
---

# ZHA-V artifacts

Trained routers and raw logs for [ZHA-V](https://github.com/Ad1tyaNarayana/ZHA-V).

- `runs/ckpt_35b_c4l6r16/`, `runs/ckpt_35b_c8l3r4/`: learned reference queries (`router.pt`),
  per-head top-p calibration (`head_p.pt`, C4 only), and training logs with per-level validation KL.
- `runs/eval_*/`: per-prompt eval records (prediction, expected answer, score, key shares,
  prompt SHA-256). These are the inputs to the paired CIs in `results/`.
- `runs/ppl*/`, `runs/latency*/`, `runs/gate0*/`: perplexity curves, latency sweeps, 4B Gate 0 runs.
- `runs/short_plan/`: 250M-token C8 router (`ckpt_35b_c8l3r4_250m/`), matched-budget RULER-13 16K (`n=325`) logs, and C8 128K plain-ZHA vs. ZHA-V control logs.

The routers are small (tens of K parameters) and only work with the `zhav` code in the GitHub
repo on top of the frozen base model. `MANIFEST.json` lists every file with its SHA-256
({len(manifest)} files, {total_mb:.1f} MB).
"""
    (dest / "README.md").write_text(card, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--repo_id", required=True, help="e.g. <hf_user>/ZHA-V")
    ap.add_argument("--upload", action="store_true", help="actually push (default: dry run)")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir).resolve()
    if not runs_dir.is_dir():
        raise SystemExit(f"runs dir not found: {runs_dir}")
    files = select_files(runs_dir)
    if not files:
        raise SystemExit("no matching files; check --runs_dir")

    big = [f for f in files if f.stat().st_size > MAX_FILE_MB * 2**20]
    for f in files:
        print(f"{f.stat().st_size / 2**20:9.2f} MB  {f.relative_to(runs_dir)}")
    total = sum(f.stat().st_size for f in files) / 2**20
    print(f"\n{len(files)} files, {total:.1f} MB")
    if big:
        raise SystemExit(f"files over {MAX_FILE_MB} MB, check before uploading: {big}")

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        problems = stage(runs_dir, files, dest)
        if problems:
            print("\nPossible secrets or personal info found, aborting:")
            print("\n".join(problems))
            raise SystemExit(1)
        manifest = [
            {"path": p.relative_to(dest).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted((dest / "runs").rglob("*")) if p.is_file()
        ]
        (dest / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        write_card(dest, args.repo_id, manifest)

        if not args.upload:
            print("\nDry run OK (paths rewritten, no secrets found). Re-run with --upload to push.")
            return

        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            try:
                from google.colab import userdata  # type: ignore

                token = userdata.get("HF_TOKEN")
            except Exception:
                token = None
        api = HfApi(token=token)
        api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(dest), repo_id=args.repo_id, repo_type="model",
                          commit_message="Upload ZHA-V routers and raw logs")
        print(f"\nUploaded (private): https://huggingface.co/{args.repo_id}")
        print("Check it, then make it public under Settings on the HF page.")


if __name__ == "__main__":
    main()
