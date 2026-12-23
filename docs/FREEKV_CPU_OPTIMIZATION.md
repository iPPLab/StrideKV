# FreeKV CPU Deterministic Asynchronous Architecture

This document summarizes the engineering fixes and default configuration for
`FreeKV_CPU`, adapted from upstream FreeKV commit
`2c8a7d25c9f3c7c15ce15b2f84cd03f477bd7469` for reproducible accuracy and
high-throughput batched decoding.

## Default Configuration

- Fused CUDA Quest scorer with `avgS` GQA aggregation (`score_impl=cuda`, `gqa_policy=avgS`).
- Deterministic BF16 Top-K selection with logical page index as tie-breaker.
- Event-ordered speculative selection and recall (`spec_ret=true`, `spec_ret_steps=2`, `corr=0.8`, `corr_group=avg`).
- Mapped pinned-memory `zero_copy` recall (`recall_impl=zero_copy`, `cpu_layout=HND`, `n_recall_streams=4`, 8 CUDA blocks per KV-head group).
- Optional `--cpu-pool-allocator exact` (`freekv/pinned_pool.py`) to avoid PyTorch's power-of-two pinned-memory rounding on large batched host pools (e.g., 60K at $B \ge 16$ or $B = 48$).

## Source-Difference Matrix vs. Upstream FreeKV

| Area | Upstream Snapshot | StrideKV `FreeKV_CPU` Implementation |
|---|---|---|
| Model integration | Standalone patched model | Shared model/cache adapter with explicit `FreeKVConfig` |
| Page scoring | Fused Quest `avgS` CUDA kernel (`cp.async` wait count mismatch) | Fixed `wait_group<num_stages_smem - 1>` with 3-stage pipeline; Python reference scorer retained for A/B checks (`FREEKV_PYTHON_SELECT=1`) |
| Top-K ties | RAFT/custom ordering can vary on equal BF16 scores | Deterministic native BF16 ordering breaking ties by logical page index |
| Query-ring startup | `torch.empty` slots read before warm-up | Uses current query until ring is warm, then preserves upstream write/advance order |
| Dependency graph | Host-worker async with implicit ordering | Explicit per-layer `query_ready`, `selection_ready`, `safe_to_overwrite`, and recall completion CUDA events |
| Prefill/decode backup | Backup streams not fully fenced from first decode / page-map growth | Explicit prefill-backup completion before decode; compute-stream waits and page-boundary fences |
| Recall transport | Staged pinned CPU → GPU staging buffer → paged GPU cache | Default `zero_copy` kernel reads mapped pinned pages directly into NHD paged cache (`cuda_cpy` retained as fallback) |
| Correction recall | Split state machine with shared mutable buffers | Managed CUDA correction gate (`corr_impl=managed_cuda`) + full current-query zero-copy recall before attention |
| Batch state | Single-batch assumptions | Per-request paged mappings, digest summaries, recall pages, and query-ring rows across distinct batched prompts |

## Key Fixes Applied

1. **Quest scorer `cp.async` synchronization**: Upstream committed one `cp.async` group per stage while waiting as if two groups were committed; fixed to wait `num_stages_smem - 1` with a 3-stage pipeline so 128K page scores are deterministic and match the Python reference.
2. **Explicit CUDA event dependencies**: Added per-layer query-ready, selection-ready, and attention-complete (`safe_to_overwrite`) events, fenced prefill/decode backups, and joined pending recalls before page-map growth.
3. **Deterministic Top-K & zero-copy correction polarity**: Eliminated nondeterministic BF16 score ties, corrected zero-copy correction-mask unified-memory pointer handling and boolean polarity (`true` = requires current-query recall), and launched 8 blocks per KV-head group for high SM occupancy.
4. **Reproducible CMake/CUDA builds**: `setup.py` discovers `libnvToolsExt` cleanly, uses a persistent build tree (`STRIDEKV_CMAKE_BUILD_DIR`), defaults to `Release` (`-O3`), and pins CUDA toolkit/compiler to `CUDA_HOME`.

## NUMA Locality Note

Mapped pinned-memory reads (`zero_copy`) are sensitive to host NUMA locality on
multi-socket servers. When benchmarking throughput, inspect your host's GPU–CPU
topology (`nvidia-smi topo -m` and `lscpu`) and bind the process to the local
NUMA node with `taskset -c <local-cpus>` (or pass `--cpu-affinity` to
`benchmarks.throughput_suite`). The staged `cuda_cpy` backend remains available
via `--recall-impl cuda_cpy` on hosts where mapped host reads perform poorly.

## Functional Reproducibility Check

Use `benchmarks.freekv_consistency --validate-recall` to verify bitwise equality
across repeated trials for predictions, selected-page arrays/sets, correction
masks, prefill hidden states, and decode hidden states.
