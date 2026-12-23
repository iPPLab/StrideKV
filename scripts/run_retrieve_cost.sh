#!/usr/bin/env bash
# Plan and execute retrieval-cost profiling (Figure 2(a): 60K decode-time share
# across batch sizes B=8,16,32; Figure 2(b): 10K-60K context-length scaling at B=8)
# on a CUDA host with NVIDIA Nsight Systems.
set -euo pipefail

cd "$(dirname "$0")/.."

OUTPUT_ROOT="${1:-results/analysis/retrieve_cost}"
MODEL_PATH="${STRIDEKV_MODEL_PATH:-weights/Llama-3-8B-Instruct-Gradient-1048k}"
DATA_ROOT="${STRIDEKV_DATA_ROOT:-data/ruler/data}"
PYTHON_BIN="${STRIDEKV_PYTHON:-python}"
LENGTH="${STRIDEKV_PROFILE_LENGTH:-61440}"
BATCHES="${STRIDEKV_PROFILE_BATCHES:-8,16,32}"
EXTRA_LENGTHS="${STRIDEKV_PROFILE_EXTRA_LENGTHS:-10240,15360,30720}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

if [[ -e "$OUTPUT_ROOT/plan.json" ]]; then
  printf 'Refusing to overwrite an existing campaign root: %s\n' "$OUTPUT_ROOT" >&2
  exit 1
fi

"$PYTHON_BIN" -m benchmarks.paper_retrieve_cost plan \
  --output-root "$OUTPUT_ROOT" \
  --batches "$BATCHES" \
  --length "$LENGTH" \
  --extra-lengths "$EXTRA_LENGTHS" \
  --length-batch 8 \
  --budget 2048 \
  --warmup-steps 8 \
  --profile-steps 50 \
  --data-root "$DATA_ROOT" \
  --model-path "$MODEL_PATH"

exec "$PYTHON_BIN" -m benchmarks.paper_retrieve_cost run \
  --plan "$OUTPUT_ROOT/plan.json"
