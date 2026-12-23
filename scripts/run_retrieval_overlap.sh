#!/usr/bin/env bash
# Measure selected-token retention across decoding lags 1..4 (Table 2).
set -euo pipefail

cd "$(dirname "$0")/.."

OUTPUT_ROOT="${1:-results/analysis/retrieval_overlap}"
MODEL_PATH="${STRIDEKV_MODEL_PATH:-weights/Llama-3-8B-Instruct-Gradient-1048k}"
DATA_ROOT="${STRIDEKV_DATA_ROOT:-data/ruler/data}"
PYTHON_BIN="${STRIDEKV_PYTHON:-python}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

"$PYTHON_BIN" -u -m benchmarks.retrieval_overlap \
  --output-root "$OUTPUT_ROOT" \
  --model gradient_llama3 \
  --model-path "$MODEL_PATH" \
  --data-root "$DATA_ROOT" \
  --task qa_2 \
  --response-style explanatory \
  --source-length 15104 \
  --prompt-length 15360 \
  --population-size 32 \
  --batch-size 4 \
  --budget 2048 \
  --rank 160 \
  --chunk-size 8 \
  --warmup-steps 8 \
  --sample-steps 50 \
  --lags 1 2 3 4 \
  --seed 42 \
  --validate-groups first
