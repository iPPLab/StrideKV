# 128K experiment parameters

This is the canonical configuration for `datalen=131072` RULER accuracy and
`prompt_length=124928` decode throughput across Full Attention, FreeKV,
ShadowKV, controlled temporal reuse schedules (`LServe`, `TokenSelect`,
`RefreshKV`), and StrideKV.

## Shared evaluation

| Parameter | Accuracy | Throughput |
|---|---:|---:|
| Input dataset | model-specific `niah_multikey_2` | same model-specific RULER namespace |
| Dataset generation length | 131072 | 262144 file, sliced to 124928 |
| Samples | 96 | equal to batch size |
| Generation loop | task value 128 | 100 timed decode steps |
| Returned tokens | at most 129 including the post-prefill token | 101 including the untimed post-prefill token |
| Sampling | greedy: temperature 0; filters inactive | temperature 0.6, top-k 50, top-p disabled |
| Seed | 42 | 42 |
| Dtype | bfloat16 | bfloat16 |
| Accuracy batch size | 1 per process | n/a |
| Optional MInference | off | off |

The accuracy model allocation is `131072 + 2048 = 133120` tokens. EOS can stop
accuracy generation early. Throughput is measured only around the 100 loop
steps after prefill, the first sampled token, and the common CUDA warmup; the
final cache-feed step is also outside the timer.

## Model structure

| Parameter | Gradient Llama-3 | Llama-3.1 | GLM-4 | Qwen2-7B-Instruct |
|---|---:|---:|---:|---:|
| Hidden size | 4096 | 4096 | 4096 | 3584 |
| Layers | 32 | 32 | 40 | 28 |
| Query heads | 32 | 32 | 32 | 28 |
| KV heads | 8 | 8 | 4 | 4 |
| GQA group size | 4 | 4 | 8 | 7 |
| Head dimension | 128 | 128 | 128 | 128 |
| Declared context | 1048576 | 131072 | 1048576 | 32768 (131072 w/ 4× YaRN) |
| RoPE | theta 3580165449, no scaling | theta 500000, Llama-3 factor 8 | original RoPE, ratio 10000 | theta 1000000, static YaRN factor 4 |

All values come from the model's local `config.json`; the run metadata records
the exact model directory used.

## FreeKV_GPU

The CPU and GPU implementations use one matched dynamic retrieval budget.

| Parameter | Value | Meaning |
|---|---:|---|
| Native `budget` | 2048 tokens | Dynamically retrieved tokens only |
| `sink` | 128 tokens | Always-attended prefix |
| `recent` | 128 tokens | Always-attended tail before generated tokens |
| Total sparse attention | 2304 tokens | `sink + budget + recent` |
| `page_size` | 32 tokens | Retrieval granularity |
| Retrieved pages | 64 | `2048 / 32` per KV head |
| `page_rep` | `quest` | Per-page min/max summaries |
| `gqa_policy` | `avgSM` | Softmax per query head, then average by KV group |
| `spec_ret_steps` | 2 | Two-slot ring; after warm-up, use the previous decode query |
| `corr` | 0.8 | Replace stale query for KV heads below threshold |
| `corr_group` | `avg` | Average query-head cosine values per KV head |
| `skip_layers` | 1 | Layer 0 retains full attention |
| Head sparsity | 1.0 | All eligible attention heads use FreeKV |
| Extra last-layer budget | 0 | No cross-layer-query retrieval budget |
| KV backing | full GPU K/V | Matches upstream accuracy/reference path |
| Sparse attention kernel | FlashAttention, causal | Attends the assembled 2304-token K/V |
| Batch size | 1 | Single-sample baseline; GPU path remains batch-1 |

`rank`, `chunk_size`, `outlier_chunk`, and `s` do not apply to FreeKV.

## FreeKV_CPU

These keep FreeKV's native pinned-CPU page pool, paged attention, and CUDA recall
kernel while matching the GPU reference retrieval policy and budget meaning.

| Parameter | Value | Meaning |
|---|---:|---|
| Native `budget` | 2048 tokens | Dynamically retrieved tokens only |
| `sink` | 128 tokens | 4 fixed sink pages |
| `recent` | 128 tokens | 4 fixed recent pages |
| Retrieved capacity | 2048 tokens | 64 dynamic pages |
| `page_size` | 32 tokens | Page storage/recall granularity |
| Total resident page budget | 72 pages | `4 sink + 64 retrieved + 4 recent` |
| Effective dynamic top-k | 64 pages | `2048 / 32` |
| `page_rep` | `quest` | Same per-page min/max summaries as GPU |
| `gqa_policy` | `avgS` | Upstream fused score, averaged across query heads |
| `score_impl` | `cuda` | Fixed deterministic upstream CUDA scorer |
| `spec_ret_steps` | 2 | Same two-slot lagged-query ring as GPU |
| `corr_group` | `avg` | Average query-head cosine values per KV head |
| `recall_impl` | `zero_copy` | GPU reads mapped pinned KV pages directly |
| `cpu_layout` | `HND` | Head-major pinned CPU backing |
| `spec_ret` | true | Lagged-query selection for the next decode token |
| Recall scheduling | deterministic async | Selection/recall overlap current attention via CUDA events |
| `corr` | 0.8 | Correct KV heads below query cosine threshold |
| `skip_layers` | 1 | Layer 0 retains full attention, matching GPU |
| `thread_pool_size` | 1 | Deterministic staged-backend submitter; unused by zero-copy |
| `n_recall_streams` | 4 | CUDA recall streams; must be positive and even |
| GPU pool limit | 6 GiB | Physical page-pool capacity, not logical budget |
| CPU pool limit | 20 GiB | Pinned backing capacity, not logical budget |
| FlashInfer workspace | 64 MiB | Upstream workspace after deterministic planner fix |
| Native `group_size` | 1 | Recall work is partitioned per KV head |
| Paged attention | FlashInfer, causal, HND query/KV API | Attends all 72 resident pages |
| Batch size | 1 | Fair common accuracy/throughput comparison default; CPU supports distinct multi-batch |

ShadowKV `rank` and StrideKV `s` do not apply to this backend.

## ShadowKV and StrideKV

| Parameter | `ShadowKV_GPU` | `ShadowKV_CPU` | `StrideKV` |
|---|---:|---:|---:|
| `sparse_budget` | 2048 tokens | 2048 tokens | 2048 tokens |
| `chunk_size` | 8 tokens | 8 tokens | 8 tokens |
| Selected chunks | 256 | 256 | 256 |
| SVD `rank` | 160 | 160 | 160 |
| `local_chunk` | 4 chunks / 32 tokens | 4 / 32 | 4 / 32 |
| `outlier_chunk` | 48 chunks / 384 tokens | 48 / 384 | 48 / 384 |
| Landmark representation | chunk mean | chunk mean | chunk mean |
| GQA landmark reduction | max over query heads | max | max |
| Outlier criterion | lowest within-chunk landmark cosine | same | same |
| Selection refresh | every token | every token | every `s` tokens |
| `s` | n/a | n/a | 1 by default; report the experiment value |
| Large value-cache backing | GPU | pinned CPU | pinned CPU |
| Generated-token reservation | 4096-token buffer | 128-token buffer | 128-token buffer |
| Accuracy batch size | 1 | 1 | 1 |
| 124928 throughput batch, Gradient Llama-3 | 1 | 24 | 24 |
| 124928 throughput batch, Llama-3.1 | 1 | 24 | 24 |
| 124928 throughput batch, GLM-4 | 1 | 25 | 25 |

For these modes `sparse_budget=2048` is also a retrieved region, but selection
uses 8-token landmarks rather than FreeKV's 32-token pages. The actual
attention buffer additionally contains the 384 outlier tokens, at least 32
local-prefill tokens, and generated tokens, so total attended tokens still are
not directly comparable from the raw budget alone.

## Exact commands

```bash
# Original FreeKV GPU, 128K MK2 accuracy on two GPUs
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  -m benchmarks.accuracy --model gradient_llama3 --model-path /path/to/model \
  --method FreeKV_GPU --budget 2048 --corr 0.8 --datalen 131072 \
  --datasets ruler/niah_multikey_2 --resume

# GPU-aligned FreeKV CPU, 124928-token decode throughput
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.throughput \
  --model gradient_llama3 --model-path /path/to/model \
  --method FreeKV_CPU --budget 2048 --corr 0.8 --prompt-length 124928 \
  --dataset ruler/niah_multikey_2 --batch-size 1

# StrideKV example; ShadowKV has no s parameter
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.throughput \
  --model gradient_llama3 --model-path /path/to/model \
  --method StrideKV --s 4 --prompt-length 124928 \
  --dataset ruler/niah_multikey_2
```
