# StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache

**Bin Xiao, Yuanhao Guo, Li Yuan, Yonghong Tian, Weihao Yu\***  
Peking University  
(\* Corresponding author)

[Paper: arXiv:2612.35527](https://arxiv.org/abs/2612.35527)

Official open-source implementation for **StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache**.

## Overview

Query-aware KV cache retrieval with CPU offloading enables long-context LLM serving by keeping the full KV cache in CPU memory and maintaining a small GPU-resident working set of relevant entries per decoding step. However, repeatedly selecting and loading historical KV entries dominates decoding time—accounting for up to **77.1%** of the decoding critical path at 60K context. Request-dependent adaptive reuse schemes suffer from two compounding bottlenecks in synchronous batches of distinct requests:

1. **Batch-level correction amplification**: misaligned per-request corrections force the entire synchronous batch to stall, raising the batch-level correction rate from **13.98%** ($B=1$) to **83.50%** ($B=32$) at 15K in ShadowKV-Adaptive, and from **15.87%** to **88.97%** at 60K in the complete FreeKV system.
2. **Speculative recall overlap collapse**: direct CUDA profiling of the complete FreeKV system at 60K shows speculative recall overlap with model computation collapsing from **71.50%** ($B=1$) to **3.60%** ($B=32$), leaving **96.40%** of recall exposed on the critical path while correction-time KV reselection rises to **107.71 ms/step**.

**StrideKV** introduces a simple, batch-synchronized periodic retrieval schedule on top of [ShadowKV](https://github.com/bytedance/ShadowKV):

$$\mathcal{W}_t = \begin{cases} \text{Retrieve}(q_t), & t \bmod s = 0, \\ \mathcal{W}_{t-1}, & \text{otherwise}, \end{cases}$$

where $t \ge 0$ is the zero-based decoding step, $q_t$ is the current query, $\mathcal{W}_t$ is the GPU-resident retrieved historical KV working set, and $s \ge 1$ is the retrieval stride (default $s = 2$). On retrieval steps, entries are selected using the current query and loaded from CPU to GPU. On intervening reuse steps, all requests in the batch skip both historical selection and CPU-to-GPU transfer simultaneously while appending newly generated KV entries to the GPU-resident recent set $\mathcal{R}_t$ and executing exact attention and FFN computation.

---

### Key Results (NVIDIA A100 80GB, BF16)

#### 128K RULER Accuracy Across Four Models (Tables 4 & 7)

Average accuracy (%) across 10 RULER tasks (`S1, S2, MK1, MK2, MQ, MV, QA-1, QA-2, VT, FWE`; 96 samples/task, $B=1$, greedy decoding, retrieval budget 2,048 tokens, actual CPU offloading for FreeKV, ShadowKV, and StrideKV):

| Model | Full Attention* | FreeKV (CPU) | ShadowKV ($s=1$) | **StrideKV ($s=2$)** | **StrideKV ($s=3$)** |
|---|---:|---:|---:|---:|---:|
| Llama-3-8B-1M | 86.68 | 78.37 | 85.76 | **86.05** (+0.29) | 85.20 (-0.56) |
| GLM-4-9B-1M | 86.82 | 79.23 | 86.18 | **85.38** (-0.80) | 84.73 (-1.45) |
| Llama-3.1-8B | 85.53 | 73.51 | 81.94 | **80.50** (-1.44) | 79.73 (-2.21) |
| Qwen2-7B-Instruct (4× YaRN) | 67.47 | — | 63.02 | **62.59** (-0.43) | — |

\*Full-attention reference scores for the first three models are from the ShadowKV paper (Sun et al., 2025); Qwen2-7B-Instruct (4× YaRN extending 32K to 128K) is evaluated under the same 128K greedy protocol. Mean delta across all four models at $s=2$ is **−0.60** percentage points relative to ShadowKV ($s=1$).

#### LongBench v2 Accuracy on Llama-3-8B-1M (Table 5)

Evaluated on all **297** of 503 examples whose complete prompts fit without truncation (`raw_prompt_tokens <= 120,000`, `chat_prompt_tokens + 128 <= 131,072`, greedy decoding, $B=1$, max 128 output tokens, budget 2,048):

| Method | Accuracy (%) | Correct / Total |
|---|---:|---:|
| Full attention | 27.95 | 83 / 297 |
| FreeKV (CPU) | 27.95 | 83 / 297 |
| ShadowKV ($s=1$) | 27.61 | 82 / 297 |
| **StrideKV ($s=2$)** | **27.27** | **81 / 297** |

#### Controlled Comparison with Prior Reuse Schedules & Complete FreeKV (Tables 6 & 12)

Llama-3-8B-1M on a single 80GB A100 (`LServe`, `TokenSelect`, `RefreshKV`, `ShadowKV`, and `StrideKV` share the same corrected ShadowKV backend; `FreeKV` is the complete native CPU-offloaded system; 128K RULER uses budget `2,048`, 60K throughput at $B=48$ uses budget `1,024`):

| Method | 128K RULER Avg. (%) | 60K Throughput at $B=48$ (tok/s) |
|---|---:|---:|
| LServe (same-backend port, $s=4$) | 84.19 | 67.88 |
| TokenSelect (same-backend port, $\gamma=0.9$) | 84.97 | 23.98 |
| RefreshKV (same-backend port, $s=5, \gamma=0.85$) | 83.91 | 139.50 |
| FreeKV (complete CPU system, $\gamma=0.8$) | 78.37 | 102.98 |
| ShadowKV ($s=1$) | 85.76 | 378.33 |
| **StrideKV ($s=2$)** | **86.05** | **627.88** (**4.5–26.2×** vs. prior reuse) |

#### Batched Decoding Throughput on Single A100 (Figures 4, 5 & 8)

Decoding throughput (tokens/s) using the largest feasible batch size on a single A100 GPU with distinct QA-2 prompts (`rank=160`, `chunk_size=8`; budgets `1,024 / 2,048 / 4,096` for `60K / 122K / 244K`):

| Model | Context | Batch (Full / Offload) | ShadowKV vs. Full | **StrideKV ($s=2$)** (tok/s) | **$s=2$ vs. Full** | **$s=2$ vs. ShadowKV** | **$s=3$ vs. ShadowKV** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama-3-8B-1M | 60K (61,440) | 8 / 48 | 2.35× | **627.88** | **3.90×** | **1.66×** (+66.0%) | **2.03×** |
| Llama-3-8B-1M | 122K (124,928) | 4 / 24 | 2.63× | **326.74** | **4.05×** | **1.54×** (+54.0%) | **1.79×** |
| Llama-3-8B-1M | 244K (249,856) | 2 / 12 | 2.55× | **162.12** | **4.02×** | **1.58×** (+58.0%) | **2.09×** |
| GLM-4-9B-1M | 60K (61,440) | 12 / 50 | 2.26× | **848.21** | **3.52×** | **1.56×** (+56.0%) | **1.94×** |
| GLM-4-9B-1M | 122K (124,928) | 6 / 25 | 2.21× | **361.04** | **2.97×** | **1.34×** (+34.4%) | **1.65×** |
| GLM-4-9B-1M | 244K (249,856) | 3 / 12 | 1.96× | **178.16** | **2.93×** | **1.50×** (+50.0%) | **2.07×** |

#### Complete FreeKV 60K CUDA Profiling (Table 1)

Direct CUDA profiling of native `FreeKV_CPU` on Llama-3-8B-1M (60K context, 2,048 budget, distinct requests, single 80GB A100, median of three 50-step runs after 8 warmup steps):

| Batch size $B$ | Decoding latency (ms/step) | KV reselection during correction (ms/step) | Speculative recall overlapping compute (%) |
|---:|---:|---:|---:|
| 1 | 22.11 | 1.62 | 71.50 |
| 8 | 66.51 | 7.47 | 40.29 |
| 16 | 181.24 | 43.78 | 13.35 |
| 32 | 419.28 | 107.71 | 3.60 |

---

## Supported Methods and Models

### Execution Modes

| Mode | Paper Name | Long-KV Backing | Retrieval Schedule |
|---|---|---|---|
| `StrideKV` | StrideKV ($s \ge 1$) | Pinned CPU | Batch-synchronized periodic every `s` steps (`--s` / `--stride-s`) |
| `ShadowKV_CPU` | ShadowKV | Pinned CPU | Every decoding step ($s = 1$) |
| `ShadowKV_GPU` | ShadowKV (GPU ref) | GPU | Every decoding step |
| `ShadowKV_CPU_Lserve` | LServe (same-backend port) | Pinned CPU | Absolute-history periodic schedule (`s=4` default) |
| `ShadowKV_CPU_TokenSelect` | TokenSelect (same-backend port) | Pinned CPU | Request-local flattened query-cosine gate (`corr=0.9` default) |
| `ShadowKV_CPU_RefreshKV` | RefreshKV (same-backend port) | Pinned CPU | Periodic check (`s=5`) + mean-head query-cosine gate (`corr=0.85`) |
| `ShadowKV_CPU_adaptive` | ShadowKV-Adaptive | Pinned CPU | Speculative + query-cosine correction ($\gamma$, `--corr`) |
| `ShadowKV_CPU_fixed` | Fixed-stride matched control | Pinned CPU | Synchronized periodic reuse on the controlled analysis harness |
| `FreeKV_CPU` | FreeKV (complete CPU) | Mapped pinned CPU | Speculative lagged query + managed CUDA correction ($\gamma$, `--corr`) |
| `FreeKV_GPU` | FreeKV (GPU ref) | Full KV on GPU | Speculative lagged query + correction ($\gamma$, `--corr`) |
| `FullAttention` | Full attention | GPU | Dense full-context attention |

See [`docs/METHODS.md`](docs/METHODS.md) and [`docs/HYPERPARAMETERS_128K.md`](docs/HYPERPARAMETERS_128K.md) for exact parameter ownership and backend semantics.

### Models

| Registry Key | Hugging Face Model ID | Context / RoPE | RULER Dataset Directory |
|---|---|---|---|
| `gradient_llama3` | `gradientai/Llama-3-8B-Instruct-Gradient-1048k` | Native 1M | `llama-3` |
| `glm4` | `THUDM/glm-4-9b-chat-1m` | Native 1M | `glm` |
| `llama31` | `meta-llama/Meta-Llama-3.1-8B-Instruct` | Native 128K | `llama-3.1` |
| `qwen2_7b` | `Qwen/Qwen2-7B-Instruct` | 32K → 128K (4× YaRN) | `qwen2-7b` |

Local model checkpoint directories can be passed via `--model-path` (or placed under `weights/`).

---

## Installation

The tested stack uses **Python 3.10**, **PyTorch 2.3.1**, **CUDA 12.1+**, and an **NVIDIA A100 80GB** (SM80). Native CUDA extensions depend on pinned `CUTLASS`, `FlashInfer`, `RAFT`, and `pybind11` submodules.

```bash
git clone --recursive https://github.com/iPPLab/StrideKV.git
cd StrideKV
# If cloned without --recursive:
# git submodule update --init

conda create -n stridekv python=3.10 -y
conda activate stridekv

pip install -r requirements.txt
pip install --no-deps flashinfer==0.2.0.post1+cu121torch2.3 \
  --extra-index-url https://flashinfer.ai/whl/cu121/torch2.3/

# Optional: vLLM bundles vllm_flash_attn as the fallback attention kernel.
# Standalone FlashAttention can also be installed if desired:
# pip install flash-attn==2.8.3 --no-build-isolation

# Apply pinned FlashInfer/RAFT build patches once before compiling extensions:
bash scripts/prepare_freekv_dependencies.sh

# Build ShadowKV and FreeKV C++/CUDA extensions (adjust TORCH_CUDA_ARCH_LIST for your GPU):
TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=8 pip install -e . --no-build-isolation
```

> **Note:** `flashinfer` is installed with `--no-deps` because its wheel metadata pins `torch==2.3.0`, whereas `vllm==0.5.3.post1` requires patch-compatible `torch==2.3.1`. Plotting scripts additionally require `matplotlib` (`pip install matplotlib`).

---

## Dataset Preparation

### 1. RULER Datasets

Download the source corpora required by essay NIAH and QA tasks (Paul Graham Essays, SQuAD 2.0, HotpotQA):

```bash
bash scripts/download_ruler_sources.sh
```

Generate model-specific RULER datasets (each model uses its own tokenizer and chat template):

```bash
# Llama-3-8B-1M (128K accuracy + 256K sliced for 60K/122K/244K throughput)
bash scripts/generate_gradient_llama3.sh \
  --tokenizer-path weights/Llama-3-8B-Instruct-Gradient-1048k \
  --lengths 131072,262144 --num-samples 96 --seed 42

# GLM-4-9B-1M
bash scripts/generate_glm4.sh \
  --tokenizer-path weights/glm-4-9b-chat-1m \
  --lengths 131072,262144 --num-samples 96 --seed 42

# Llama-3.1-8B
bash scripts/generate_llama31.sh \
  --tokenizer-path weights/Meta-Llama-3.1-8B-Instruct \
  --lengths 131072 --num-samples 96 --seed 42

# Qwen2-7B-Instruct (4x YaRN)
bash scripts/generate_qwen2.sh \
  --tokenizer-path weights/Qwen2-7B-Instruct \
  --lengths 131072 --num-samples 96 --seed 42
```

For the Section 3 controlled analysis experiments (context lengths 10K, 15K, 30K, 60K), generate the corresponding `qa_2` source files:

```bash
bash scripts/generate_gradient_llama3.sh \
  --tokenizer-path weights/Llama-3-8B-Instruct-Gradient-1048k \
  --lengths 9984,15104,30464,61184 --tasks qa_2 --num-samples 32 --seed 42
```

### 2. LongBench v2 Non-Truncated Cohort (Table 5)

Download `data.json` from `zai-org/LongBench-v2` on Hugging Face, then run the CPU-only preparation script to extract all **297** non-truncated eligible examples (`raw_prompt_tokens <= 120,000`, `chat_prompt_tokens + 128 <= 131,072`):

```bash
python scripts/prepare_longbench_v2.py \
  --data path/to/LongBench-v2/data.json \
  --tokenizer gradient=weights/Llama-3-8B-Instruct-Gradient-1048k \
  --output-dir data/longbench_v2/gradient_full297
```

See [`docs/DATASETS.md`](docs/DATASETS.md) for the complete directory layout and manifest schema.

---

## Reproducing Paper Experiments

Every table and figure in the paper maps to a reproducible command below.

### 1. RULER 128K Accuracy Across Four Models & Stride Ablation (Tables 4 & 7)

Run all 10 RULER tasks at 128K (`96` samples/task, greedy decoding, `seed=42`, budget `2,048`):

```bash
# StrideKV (s=2) and ShadowKV (s=1) across all four models (4 GPUs)
STRIDEKV_STRIDE_S=2 bash scripts/run_sparse_cpu_accuracy_4gpu_128k.sh all all

# Qwen2-7B-Instruct (4x YaRN) FullAttention reference
bash scripts/run_sparse_cpu_accuracy_4gpu_128k.sh full qwen2_7b

# Stride ablation (Table 7): StrideKV (s=3) on the three native 128K+ models
STRIDEKV_STRIDE_S=3 bash scripts/run_sparse_cpu_accuracy_4gpu_128k.sh stridekv native128k

# FreeKV (CPU offload) baseline
bash scripts/run_freekv_cpu_accuracy_4gpu_128k.sh all
```

Or launch any single model/method directly via `torchrun`:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
  -m benchmarks.accuracy \
  --model qwen2_7b \
  --model-path weights/Qwen2-7B-Instruct \
  --method StrideKV --stride-s 2 \
  --sparse-budget 2048 --rank 160 --chunk-size 8 \
  --datalen 131072 --num-samples 96 --seed 42 --resume
```

### 2. LongBench v2 Accuracy (Table 5)

Evaluate all 297 eligible examples on Llama-3-8B-1M (`FullAttention`, `FreeKV_CPU`, `ShadowKV_CPU`, `StrideKV` with `--s 2`):

```bash
for MODE in FullAttention FreeKV_CPU ShadowKV_CPU StrideKV; do
  EXTRA=""
  [ "$MODE" = "StrideKV" ] && EXTRA="--s 2"
  [ "$MODE" = "FreeKV_CPU" ] && EXTRA="--corr 0.8"
  CUDA_VISIBLE_DEVICES=0 python -m benchmarks.longbench_v2 \
    --data data/longbench_v2/gradient_full297/cohort.jsonl \
    --cohort-manifest data/longbench_v2/gradient_full297/manifest.json \
    --model gradient_llama3 \
    --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
    --method "$MODE" $EXTRA --budget 2048 \
    --output-dir "results/longbench_v2/${MODE}" --resume
done
```

### 3. Main Decoding Throughput & Stride Ablation (Figures 4, 5 & 8)

Evaluate single-A100 decoding throughput on distinct `ruler/qa_2` prompts sliced from the 256K artifact (`configs/throughput.yaml` stores the max-feasible A100 batch sizes and budgets per context length):

```bash
# Example: Llama-3-8B-1M at 60K (61440), 122K (124928), 244K (249856)
for PLEN in 61440 124928 249856; do
  # ShadowKV (s=1)
  CUDA_VISIBLE_DEVICES=0 python -m benchmarks.throughput \
    --model gradient_llama3 \
    --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
    --method ShadowKV_CPU --prompt-length "$PLEN" --dataset ruler/qa_2 --seed 42

  # StrideKV (s=2 and s=3)
  for S in 2 3; do
    CUDA_VISIBLE_DEVICES=0 python -m benchmarks.throughput \
      --model gradient_llama3 \
      --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
      --method StrideKV --s "$S" --prompt-length "$PLEN" --dataset ruler/qa_2 --seed 42
  done
done
```

Repeat with `--model glm4 --model-path weights/glm-4-9b-chat-1m` for GLM-4-9B-1M (batch sizes `50 / 25 / 12`). See [`docs/BENCHMARK_CONFIG_TABLES.md`](docs/BENCHMARK_CONFIG_TABLES.md) for the matched `benchmarks.throughput_suite` runner.

### 4. Controlled Comparison with Prior Reuse Schedules & Complete FreeKV (Tables 6 & 12)

128K RULER accuracy on Llama-3-8B-1M (budget `2,048`):

```bash
bash scripts/run_sparse_cpu_accuracy_4gpu_128k.sh temporal gradient_llama3
```

60K decoding throughput at $B = 48$ on Llama-3-8B-1M (budget `1,024`, distinct `ruler/qa_2` prompts):

```bash
for MODE in ShadowKV_CPU_Lserve ShadowKV_CPU_TokenSelect ShadowKV_CPU_RefreshKV; do
  CUDA_VISIBLE_DEVICES=0 python -m benchmarks.throughput \
    --model gradient_llama3 \
    --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
    --method "$MODE" --prompt-length 61440 --batch-size 48 \
    --dataset ruler/qa_2 --seed 42
done

# Complete FreeKV CPU system at 60K, B=48 (use --cpu-pool-allocator exact to avoid
# PyTorch's power-of-two pinned-memory rounding on large host pools)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.throughput \
  --model gradient_llama3 \
  --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
  --method FreeKV_CPU --corr 0.8 --budget 1024 \
  --prompt-length 61440 --batch-size 48 \
  --cpu-pool-gib 360 --gpu-pool-gib 32 \
  --cpu-pool-allocator exact --dataset ruler/qa_2 --seed 42
```

### 5. Complete FreeKV 60K CUDA Profiling & Overlap Analysis (Section 3.3, Table 1)

Run three steady-state modes (`bare` timing, `counters` per-head correction capture, and `trace` under `nsys profile`) at $B \in \{1, 8, 16, 32\}$ (`61,440` tokens, budget `2,048`, 8 warmup + 50 measured steps):

```bash
for B in 1 8 16 32; do
  OUT="results/analysis/freekv_60k/b${B}"
  ALLOC="torch"
  [ "$B" -ge 16 ] && ALLOC="exact"

  # 1. Uninstrumented timing pass (repeat 3x for median latency)
  CUDA_VISIBLE_DEVICES=0 python -m benchmarks.freekv_overlap_profile \
    --model gradient_llama3 --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
    --method FreeKV_CPU --batch-size "$B" --prompt-length 61440 --budget 2048 \
    --mode bare --cpu-pool-allocator "$ALLOC" --output "${OUT}/bare.json"

  # 2. Per-head / request / layer-step correction counters (replaying bare tokens)
  CUDA_VISIBLE_DEVICES=0 python -m benchmarks.freekv_overlap_profile \
    --model gradient_llama3 --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
    --method FreeKV_CPU --batch-size "$B" --prompt-length 61440 --budget 2048 \
    --mode counters --cpu-pool-allocator "$ALLOC" \
    --replay-result "${OUT}/bare.json" --output "${OUT}/counters.json"

  # 3. NVTX-scoped Nsight Systems capture & SQLite export
  CUDA_VISIBLE_DEVICES=0 nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi \
    --export=sqlite -o "${OUT}/trace" \
    python -m benchmarks.freekv_overlap_profile \
      --model gradient_llama3 --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
      --method FreeKV_CPU --batch-size "$B" --prompt-length 61440 --budget 2048 \
      --mode trace --cpu-pool-allocator "$ALLOC" \
      --replay-result "${OUT}/bare.json" --output "${OUT}/trace_worker.json"

  # 4. Decompose speculative recall overlap, correction reselection, and exposed waits
  python -m benchmarks.freekv_overlap_analyze \
    --trace "${OUT}/trace.sqlite" --timing "${OUT}/bare.json" \
    --counters "${OUT}/counters.json" --trace-worker "${OUT}/trace_worker.json" \
    --steps 50 --output "${OUT}/analysis.json"
done
```

### 6. Retrieval Cost Profiling & Context-Length Scaling (Section 3.1, Figure 2)

Requires NVIDIA Nsight Systems (`nsys` in `PATH` or configured via `STRIDEKV_NSYS` / `STRIDEKV_NSYS_IMPORTER`):

```bash
bash scripts/run_retrieve_cost.sh results/analysis/retrieve_cost
```

By default this profiles `ShadowKV_CPU` across $B \in \{8, 16, 32\}$ at **60K (`61,440` tokens)** for **Figure 2(a)** (`68.3%, 76.1%, 77.1%`) and across $L \in \{10240, 15360, 30720, 61440\}$ at $B = 8$ for **Figure 2(b)**.

### 7. Adaptive Correction Frequency & Batch-Composition Sweep (Figures 1 & 6, Tables 8 & 10)

Step A — Generate the immutable 32-request reference prefix (`master.prefix.pt`):

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.observations_point \
  --output results/analysis/batch_composition/master.json \
  --batch-size 32 --task qa_2 --response-style explanatory \
  --prompt-length 15360 --source-length 15104 \
  --budget 2048 --rank 160 --chunk-size 8 \
  --policies baseline --warmup-steps 8 --window-steps 50 --windows 1 \
  --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
  --data-root data/ruler/data --seed 42
```

Step B — Measure batch-level correction frequencies across $B \in \{1, 2, 4, 8, 16, 32\}$ (**Figure 1(a)** and **Table 8**):

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.batch_composition_sweep \
  --output-dir results/analysis/batch_composition_masks \
  --reference results/analysis/batch_composition/master.prefix.pt \
  --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
  --data-root data/ruler/data \
  --batch-sizes 1 2 4 8 16 32 \
  --policies adaptive,fixed --compositions replicated distinct \
  --interleave-compositions --rounds 1 --fixed-stride 2 \
  --prompt-length 15360 --source-length 15104 \
  --budget 2048 --rank 160 --chunk-size 8 --corr 0.8 \
  --warmup-steps 8 --window-steps 50 --seed 42
```

Step C — Run the controlled independent-process throughput sweep (**Figure 1(b)**, **Figure 6**, and **Table 10**), then summarize and plot:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_isolated_composition.py \
  --output-root results/analysis/batch_composition_isolated \
  --reference results/analysis/batch_composition/master.prefix.pt \
  --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
  --data-root data/ruler/data

python scripts/summarize_isolated_composition.py \
  --campaign-dirs results/analysis/batch_composition_isolated/B* \
  --output-dir results/analysis/batch_composition_isolated/summary

python scripts/plot_isolated_composition.py \
  --summary results/analysis/batch_composition_isolated/summary/summary.json \
  --output-dir results/analysis/batch_composition_isolated/figures
```

### 8. Selected-Token Retention Across Decoding Lags (Table 2)

```bash
bash scripts/run_retrieval_overlap.sh results/analysis/retrieval_overlap

python scripts/audit_retrieval_overlap.py \
  --root results/analysis/retrieval_overlap

python scripts/render_retrieval_overlap.py \
  --manifest results/analysis/retrieval_overlap/manifest.json \
  --output-dir results/analysis/retrieval_overlap/figures
```

### 9. Common-Prefix & Free-Running Greedy Prediction Fidelity (Tables 3 & 9, Appendix A.4)

Common-prefix KL / TV / Top-1 agreement (**Table 3**):

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.paper_distribution \
  --output-root results/analysis/prediction_fidelity \
  --tasks qa_2 \
  --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
  --data-root data/ruler/data \
  --batch-size 4 --population-size 32 \
  --prompt-length 15360 --source-length 15104 \
  --budget 2048 --rank 160 --chunk-size 8 \
  --steps 58 --policies fixed:2 fixed:3 --seed 42

python scripts/summarize_paper_distribution.py \
  --manifest results/analysis/prediction_fidelity/manifest.json \
  --output-dir results/analysis/prediction_fidelity/summary
```

Paired free-running greedy generation & onset of divergence across decode-step windows (**Table 9**):

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.free_running_fidelity \
  --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
  --data-root data/ruler/data \
  --output-dir results/analysis/qa2_free_running/run

python scripts/summarize_free_running_fidelity.py \
  --run-dir results/analysis/qa2_free_running/run \
  --output-dir results/analysis/qa2_free_running/summary
```

See [`docs/ANALYSIS_PROTOCOLS.md`](docs/ANALYSIS_PROTOCOLS.md) for full protocol specifications matching Appendix A.

---

## Repository Structure

```text
StrideKV/
├── models/                  # LLM runtimes (Llama, GLM, Qwen2 4x YaRN), ShadowKV/StrideKV
│                            # caches, temporal reuse controllers (LServe/TokenSelect/RefreshKV),
│                            # and ShadowKV-Adaptive runtime
├── kernels/                 # ShadowKV CUDA/CUTLASS kernels + ShadowKV-Adaptive
│                            # device masks, reorder, and CUDA-graph kernels
├── freekv/                  # FreeKV GPU reference, CPU-offload runtime, and exact pinned pool
├── freekv_cpp/              # FreeKV C++/CUDA/FlashInfer/RAFT native extension
├── data/                    # Dataset loaders, RULER evaluators, and synthetic generators
├── benchmarks/              # RULER & LongBench v2 accuracy, throughput, FreeKV CUDA profiling,
│                            # overlap, common-prefix & free-running fidelity, composition sweeps
├── configs/                 # Canonical 128K accuracy and throughput configuration tables
├── scripts/                 # Data preparation, experiment runners, summarizers, plotters
├── patches/                 # Minimal pinned patches for FlashInfer and RAFT submodules
├── tests/                   # CPU-executable unit tests (no model weights required)
├── docs/                    # Method semantics, datasets, hyperparameters, protocols
├── third_party/             # Pinned Git submodules (CUTLASS, FlashInfer, RAFT, pybind11)
├── setup.py                 # Combined setuptools + CMake/Ninja CUDA extension build
├── requirements.txt         # Pinned Python runtime dependencies
├── LICENSE                  # Apache-2.0 license
└── THIRD_PARTY_NOTICES.md   # Upstream license notices and attributions
```

---

## Testing

Unit tests verify method/model registries, Qwen2 YaRN/adapter contracts, stride & temporal reuse scheduling (`LServe`, `TokenSelect`, `RefreshKV`), generation bounds, FreeKV configuration invariants, LongBench v2 preparation/scoring, FreeKV Nsight trace overlap analysis, QA2 free-running fidelity reporting, and batch-composition schedules without requiring model weights or GPUs:

```bash
python -m unittest discover -s tests -v
```

---

## Citation

If you find StrideKV useful in your research, please consider citing:

```bibtex
@article{xiao2026stridekv,
  title   = {{StrideKV}: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache},
  author  = {Xiao, Bin and Guo, Yuanhao and Yuan, Li and Tian, Yonghong and Yu, Weihao},
  journal = {arXiv preprint arXiv:2612.35527},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.35527}
}
```

## Acknowledgments

This research was supported in part with Cloud TPUs from Google's TPU Research Cloud (TRC).

StrideKV builds directly on [ShadowKV](https://github.com/bytedance/ShadowKV) and incorporates the [FreeKV](https://github.com/sjtu-zhao-lab/FreeKV) CPU/GPU baseline, [RULER](https://github.com/NVIDIA/RULER), and [LongBench v2](https://github.com/THUDM/LongBench). Please see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for complete third-party attributions and licenses.

## License

This repository is released under the [Apache-2.0 License](LICENSE). FreeKV-derived components remain under their original MIT license (`licenses/FreeKV-MIT.txt`).
