#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

WEIGHTS_ROOT="${STRIDEKV_WEIGHTS_ROOT:-weights}"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
RAW_ROOT="${STRIDEKV_ACCURACY_RAW_ROOT:-/dev/shm/stridekv-accuracy-raw}"
PERSIST_ROOT="${STRIDEKV_ACCURACY_PERSIST_ROOT:-results/accuracy_128k/freekv_cpu}"
DATASETS="ruler/niah_single_1,ruler/niah_single_2,ruler/niah_multikey_1,ruler/niah_multikey_2,ruler/niah_multiquery,ruler/niah_multivalue,ruler/qa_1,ruler/qa_2,ruler/vt,ruler/fwe"

mkdir -p "$RAW_ROOT" "$PERSIST_ROOT"

run_model() {
  local model="$1"
  local model_path="$2"

  CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" torchrun \
    --standalone \
    --nproc-per-node="$NPROC_PER_NODE" \
    -m benchmarks.accuracy \
    --model "$model" \
    --model-path "$model_path" \
    --method FreeKV_CPU \
    --budget 2048 \
    --corr 0.8 \
    --sink 128 \
    --recent 128 \
    --page-size 32 \
    --page-rep quest \
    --gqa-policy avgS \
    --score-impl cuda \
    --spec-ret-steps 2 \
    --corr-group avg \
    --skip-layers 1 \
    --recall-impl zero_copy \
    --cpu-layout HND \
    --thread-pool-size 1 \
    --n-recall-streams 4 \
    --gpu-pool-gib 6 \
    --cpu-pool-gib 20 \
    --workspace-mib 64 \
    --datalen 131072 \
    --datasets "$DATASETS" \
    --num-samples 96 \
    --data-root data/ruler/data \
    --output-root "$RAW_ROOT" \
    --seed 42 \
    --resume

  python scripts/compact_accuracy_results.py \
    --input-dir "$RAW_ROOT/$model/FreeKV_CPU_corr0.8/131072" \
    --output-dir "$PERSIST_ROOT/$model" \
    --expected-samples 96
}

case "${1:-all}" in
  gradient_llama3)
    run_model gradient_llama3 "$WEIGHTS_ROOT/Llama-3-8B-Instruct-Gradient-1048k"
    ;;
  llama31)
    run_model llama31 "$WEIGHTS_ROOT/Meta-Llama-3.1-8B-Instruct"
    ;;
  glm4)
    run_model glm4 "$WEIGHTS_ROOT/glm-4-9b-chat-1m"
    ;;
  all)
    run_model gradient_llama3 "$WEIGHTS_ROOT/Llama-3-8B-Instruct-Gradient-1048k"
    run_model llama31 "$WEIGHTS_ROOT/Meta-Llama-3.1-8B-Instruct"
    run_model glm4 "$WEIGHTS_ROOT/glm-4-9b-chat-1m"
    ;;
  *)
    echo "usage: $0 [all|gradient_llama3|llama31|glm4]" >&2
    exit 2
    ;;
esac
