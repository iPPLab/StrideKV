# FreeKV CPU Correctness and 128K Validation

> This document records the `FreeKV_CPU` correctness verification and 128K RULER
> accuracy results across the three native 128K+ models (Table 4). See
> [FreeKV CPU architecture](FREEKV_CPU_OPTIMIZATION.md) for the default
> deterministic asynchronous `avgS`/`zero_copy` pipeline.

## Alignment and Determinism

`FreeKV_CPU` preserves FreeKV's native retrieval design while fixing
nondeterministic BF16 page-score tie ordering and bidirectional page mapping:

- page-level Quest query/key scoring and deterministic Top-K retrieval;
- lagged query-ring speculative retrieval with cosine correction threshold `corr=0.8`;
- pinned CPU KV storage with on-demand CPU-to-GPU page recall;
- FlashInfer paged attention over sink, retrieved, and recent tokens.

Repeated 128K validation runs with `benchmarks.freekv_consistency --validate-recall`
confirm bitwise equality across trials for predictions, selected KV page arrays
and page sets, correction decisions, prefill hidden states, and decode hidden
states.

## 128K RULER Accuracy Configuration (Table 4)

| Setting | Value |
| --- | ---: |
| Context length | 131,072 |
| Dynamic retrieval budget | 2,048 tokens |
| Sink tokens | 128 |
| Recent tokens | 128 |
| Total attended capacity | 2,304 tokens |
| Page size | 32 |
| Page representation | Quest |
| Speculative retrieval steps | 2 |
| `corr` | 0.8 |
| Correction grouping | `avg` |
| Skipped initial layers | 1 |
| CPU KV layout | `HND` |
| Sampling | greedy (`temperature=0`, `seed=42`) |
| Samples per task | 96 |

`budget=2048` denotes the dynamically selected middle-region KV tokens in both
`FreeKV_CPU` and `FreeKV_GPU`; sink (128) and recent (128) tokens are additional,
giving an attended capacity of 2,304 tokens.

## 128K RULER Results (10 Tasks, 96 Samples/Task)

| Dataset | Llama-3-8B-1M | Llama-3.1-8B | GLM-4-9B-1M |
| --- | ---: | ---: | ---: |
| `niah_single_1` | 100.00 | 100.00 | 100.00 |
| `niah_single_2` | 97.92 | 98.96 | 94.79 |
| `niah_multikey_1` | 93.75 | 94.79 | 86.46 |
| `niah_multikey_2` | 62.50 | 38.54 | 58.33 |
| `niah_multiquery` | 87.50 | 91.15 | 96.61 |
| `niah_multivalue` | 75.26 | 58.85 | 72.14 |
| `qa_1` | 69.79 | 75.00 | 58.33 |
| `qa_2` | 44.79 | 44.79 | 53.13 |
| `vt` | 80.00 | 66.67 | 96.46 |
| `fwe` | 72.22 | 66.32 | 76.04 |
| **Mean** | **78.37** | **73.51** | **79.23** |

To reproduce these results, run:

```bash
bash scripts/run_freekv_cpu_accuracy_4gpu_128k.sh all
```
