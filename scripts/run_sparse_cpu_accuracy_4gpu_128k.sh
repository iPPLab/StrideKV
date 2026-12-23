#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

STRIDE_S="${STRIDEKV_STRIDE_S:-2}"
WEIGHTS_ROOT="${STRIDEKV_WEIGHTS_ROOT:-weights}"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
RAW_ROOT="${STRIDEKV_SPARSE_CPU_ACCURACY_RAW_ROOT:-/dev/shm/stridekv-sparse-cpu-accuracy-raw}"
PERSIST_ROOT="${STRIDEKV_SPARSE_CPU_ACCURACY_PERSIST_ROOT:-results/accuracy_128k/sparse_cpu_s${STRIDE_S}}"
DATASETS="ruler/niah_single_1,ruler/niah_single_2,ruler/niah_multikey_1,ruler/niah_multikey_2,ruler/niah_multiquery,ruler/niah_multivalue,ruler/qa_1,ruler/qa_2,ruler/vt,ruler/fwe"

mkdir -p "$RAW_ROOT" "$PERSIST_ROOT"
cp configs/accuracy_128k.json "$PERSIST_ROOT/accuracy_128k.json"

run_one() {
  local method="$1"
  local model="$2"
  local model_path="$3"
  local run_name persist_method
  local -a method_args

  case "$method" in
    StrideKV)
      run_name="StrideKV_s${STRIDE_S}"
      persist_method="stridekv_s${STRIDE_S}"
      # torchrun treats the short --s spelling as an abbreviation for several
      # launcher options before handing arguments to the training module.
      method_args=(--method StrideKV --stride-s "$STRIDE_S")
      ;;
    ShadowKV_CPU)
      run_name="ShadowKV_CPU"
      persist_method="shadowkv_cpu"
      method_args=(--method ShadowKV_CPU)
      ;;
    FullAttention)
      run_name="FullAttention"
      persist_method="full_attention"
      method_args=(--method FullAttention)
      ;;
    ShadowKV_CPU_Lserve)
      run_name="ShadowKV_CPU_Lserve_interval4"
      persist_method="lserve"
      method_args=(--method ShadowKV_CPU_Lserve)
      ;;
    ShadowKV_CPU_TokenSelect)
      run_name="ShadowKV_CPU_TokenSelect_corr0.9"
      persist_method="tokenselect"
      method_args=(--method ShadowKV_CPU_TokenSelect)
      ;;
    ShadowKV_CPU_RefreshKV)
      run_name="ShadowKV_CPU_RefreshKV_check5_corr0.85"
      persist_method="refreshkv"
      method_args=(--method ShadowKV_CPU_RefreshKV)
      ;;
    *)
      echo "unsupported method: $method" >&2
      return 2
      ;;
  esac

  CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" torchrun \
    --standalone \
    --nproc-per-node="$NPROC_PER_NODE" \
    -m benchmarks.accuracy \
    --model "$model" \
    --model-path "$model_path" \
    "${method_args[@]}" \
    --sparse-budget 2048 \
    --rank 160 \
    --chunk-size 8 \
    --datalen 131072 \
    --datasets "$DATASETS" \
    --num-samples 96 \
    --data-root data/ruler/data \
    --output-root "$RAW_ROOT" \
    --seed 42 \
    --resume

  python scripts/compact_accuracy_results.py \
    --input-dir "$RAW_ROOT/$model/$run_name/131072" \
    --output-dir "$PERSIST_ROOT/$persist_method/$model" \
    --expected-samples 96
}

run_method() {
  local method="$1"
  case "$MODEL_SCOPE" in
    gradient_llama3)
      run_one "$method" gradient_llama3 "$WEIGHTS_ROOT/Llama-3-8B-Instruct-Gradient-1048k"
      ;;
    llama31)
      run_one "$method" llama31 "$WEIGHTS_ROOT/Meta-Llama-3.1-8B-Instruct"
      ;;
    glm4)
      run_one "$method" glm4 "$WEIGHTS_ROOT/glm-4-9b-chat-1m"
      ;;
    qwen2_7b)
      run_one "$method" qwen2_7b "$WEIGHTS_ROOT/Qwen2-7B-Instruct"
      ;;
    native128k)
      run_one "$method" gradient_llama3 "$WEIGHTS_ROOT/Llama-3-8B-Instruct-Gradient-1048k"
      run_one "$method" llama31 "$WEIGHTS_ROOT/Meta-Llama-3.1-8B-Instruct"
      run_one "$method" glm4 "$WEIGHTS_ROOT/glm-4-9b-chat-1m"
      ;;
    all)
      run_one "$method" gradient_llama3 "$WEIGHTS_ROOT/Llama-3-8B-Instruct-Gradient-1048k"
      run_one "$method" llama31 "$WEIGHTS_ROOT/Meta-Llama-3.1-8B-Instruct"
      run_one "$method" glm4 "$WEIGHTS_ROOT/glm-4-9b-chat-1m"
      run_one "$method" qwen2_7b "$WEIGHTS_ROOT/Qwen2-7B-Instruct"
      ;;
    *)
      echo "unsupported model: $MODEL_SCOPE" >&2
      return 2
      ;;
  esac
}

MODEL_SCOPE="${2:-all}"

case "${1:-all}" in
  stridekv)
    run_method StrideKV
    ;;
  shadowkv_cpu)
    run_method ShadowKV_CPU
    ;;
  all)
    run_method StrideKV
    run_method ShadowKV_CPU
    ;;
  full)
    run_method FullAttention
    ;;
  lserve)
    run_method ShadowKV_CPU_Lserve
    ;;
  tokenselect)
    run_method ShadowKV_CPU_TokenSelect
    ;;
  refreshkv)
    run_method ShadowKV_CPU_RefreshKV
    ;;
  temporal)
    run_method ShadowKV_CPU_Lserve
    run_method ShadowKV_CPU_TokenSelect
    run_method ShadowKV_CPU_RefreshKV
    ;;
  *)
    echo "usage: $0 [all|stridekv|shadowkv_cpu|full|lserve|tokenselect|refreshkv|temporal] [all|native128k|gradient_llama3|llama31|glm4|qwen2_7b]" >&2
    exit 2
    ;;
esac
