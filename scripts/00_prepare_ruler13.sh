#!/usr/bin/env bash
set -euo pipefail

# Official NVIDIA RULER-13 data generator pinned to commit db43f92ff634bbce1c33d1fb15858aec4bba509a
# Usage: bash scripts/00_prepare_ruler13.sh [MODEL_ID] [OUT_DIR] [LENGTHS_SPACE_SEPARATED] [NUM_SAMPLES]
MODEL_ID="${1:-Qwen/Qwen3.6-35B-A3B}"
OUT_DIR="${2:-runs/ruler13_data}"
LENGTHS="${3:-16384 65536 131072 262144}"
NUM_SAMPLES="${4:-24}"
RULER_DIR="${RULER_DIR:-/tmp/NVIDIA_RULER}"
COMMIT_SHA="db43f92ff634bbce1c33d1fb15858aec4bba509a"

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

if [ ! -d "${RULER_DIR}/.git" ]; then
  git clone https://github.com/NVIDIA/RULER.git "${RULER_DIR}"
fi

pushd "${RULER_DIR}" >/dev/null
git fetch --all --quiet || true
git checkout "${COMMIT_SHA}"

if [ -f "scripts/data/synthetic/json/download_paulgraham_essay.py" ] || [ -d "scripts/data/synthetic/json" ]; then
  pushd scripts/data/synthetic/json >/dev/null
  if [ ! -s PaulGrahamEssays.json ]; then
    python3 download_paulgraham_essay.py || true
  fi
  if [ ! -s squad.json ] || [ ! -s hotpotqa.json ]; then
    bash download_qa_dataset.sh || true
  fi
  if [ ! -s english_words.json ] || head -c 7 english_words.json | grep -q "version"; then
    curl -sL "https://media.githubusercontent.com/media/NVIDIA/RULER/${COMMIT_SHA}/scripts/data/synthetic/json/english_words.json" -o english_words.json
  fi
  popd >/dev/null
fi

TASKS=(
  niah_single_1 niah_single_2 niah_single_3
  niah_multikey_1 niah_multikey_2 niah_multikey_3
  niah_multivalue niah_multiquery
  vt cwe fwe qa_1 qa_2
)

for SEQ_LEN in ${LENGTHS}; do
  for TASK in "${TASKS[@]}"; do
    TASK_OUT="${OUT_DIR}/${SEQ_LEN}/${TASK}"
    mkdir -p "${TASK_OUT}"
    if [ -f "${TASK_OUT}/validation.jsonl" ]; then
      echo "[skip] ${SEQ_LEN}/${TASK}"
      continue
    fi
    echo "[gen] RULER-13 ${TASK} @ ${SEQ_LEN} (n=${NUM_SAMPLES})"
    python3 scripts/data/prepare.py \
      --save_dir "${OUT_DIR}/${SEQ_LEN}" \
      --benchmark synthetic \
      --task "${TASK}" \
      --tokenizer_path "${MODEL_ID}" \
      --tokenizer_type hf \
      --max_seq_length "${SEQ_LEN}" \
      --num_samples "${NUM_SAMPLES}" \
      --model_template_type base
  done
done
popd >/dev/null

echo "RULER-13 data ready in ${OUT_DIR}"
