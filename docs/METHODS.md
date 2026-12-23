# Method semantics

The repository exposes method modes across five families: Full Attention, FreeKV,
ShadowKV (including the ShadowKV-Adaptive analysis baseline), controlled temporal
reuse ports (`LServe`, `TokenSelect`, `RefreshKV`), and StrideKV. They share the
model projection/RoPE code, tokenizer-specific RULER/LongBench data, generation
loop, task metrics, and timing boundary. Cache storage, retrieval, recall, and
sparse attention remain method-native.

## FreeKV

`FreeKV_GPU` is a model-independent extraction of FreeKV's upstream
`accuracy/kvc/patch/dynamic_attention.py`. It keeps complete post-RoPE K/V on
GPU, builds Quest/ArkVale page summaries, selects pages per KV head, uses a lagged
query for speculative retrieval, and replaces it when cosine similarity falls
below `corr`. Attention uses FlashAttention over sink, retrieved, and recent
tokens. No ShadowKV tensor or kernel is involved.

Upstream allocates the entries of its lagged-query ring with `torch.empty`, so
the first compressed decode step can score from undefined memory. This port
uses the current query until the ring is warm. Once warm, it preserves
upstream's write-then-advance pointer order: with `spec_ret_steps=2`, selection
uses the previous decode query. The change removes startup randomness without
changing steady-state FreeKV.

The pinned FlashInfer revision also left its prefill planner's `max_kv_len`
accumulator uninitialized. The tracked dependency patch initializes it to zero;
without that one-line fix, 128K `FreeKV_CPU` can request a random workspace size
and fail before prefill.

`FreeKV_CPU` uses the upstream `InferState`, pinned CPU page pool, FlashInfer
paged attention, eviction logic, CUDA streams, and `freekv_cpp` extension. Its
default scorer is the fixed upstream fused Quest `avgS` kernel. Page selection
uses deterministic BF16 ordering, including logical-page index as the tie
breaker, and query correction uses the two-slot lagged-query ring with
`corr=0.8`. The shared model code supplies post-RoPE query/key/value tensors.

For large host pools (e.g., 60K context at $B \ge 16$ or $B = 48$), PyTorch's
caching host allocator rounds pinned allocations up to powers of two. Passing
`--cpu-pool-allocator exact` enables `freekv/pinned_pool.py`, which allocates
exact-sized mapped pinned pools directly via `cudaHostAlloc` so large batches fit
without wasted host RAM.

The CPU path is asynchronous and deterministic. Selection for the next token
runs on a per-layer selection stream while the current token attends. Explicit
query-ready, selection-ready, safe-to-overwrite, and recall-complete CUDA events
define the dependency graph. A single host submitter is retained for the staged
`cuda_cpy` A/B backend; the default `zero_copy` backend needs no host worker or
device-wide synchronization. Its GPU kernel reads mapped pinned KV pages
directly, converts HND backing to the NHD paged-cache layout, and uses multiple
blocks per KV-head group so batch-one decode occupies the GPU. Correction steps
use the same mapped recall kernel before attention. `--no-spec-ret` still
selects with the current query.

The event graph also fences prefill backup, decode backup, and page-boundary map
updates. This prevents the races present in the fixed upstream snapshot:
selection before query production, cache overwrite before attention completes,
completion-event reuse before its newest record, shared staging-buffer reuse,
and swallowed worker failures. See the
[optimization report](FREEKV_CPU_OPTIMIZATION.md) for the source-difference and
candidate matrix.

The CPU cache is batch-aware: every sample owns separate paged KV mappings,
digest summaries, recall pages, and query-ring rows. Throughput batch assembly
selects distinct RULER records and rejects duplicate or unequal-length prompts,
so `--batch-size > 1` measures real heterogeneous samples rather than copies of
one prompt. Batch elements still need the same prompt length because the shared
decoder advances them in lockstep.

## ShadowKV

`ShadowKV_GPU` stores ShadowKV's full value cache and low-rank state on GPU.
`ShadowKV_CPU` stores the large value cache and prefill state in pinned CPU
memory and uses ShadowKV's gather/copy kernels. Both recompute the selected
chunks for every generated token and accept no retrieval interval.

## StrideKV

`StrideKV` uses the same cache representation and CUDA kernels as
`ShadowKV_CPU`, but recomputes selected chunks only at decode steps divisible by
`s` ($t \bmod s = 0$, zero-based across all layers). The first decode token
always initializes a selection. Thus `s=1` recovers per-step retrieval, `s=2`
alternates retrieval and GPU-resident reuse, and `s=3` follows each retrieval
with two reuse steps.

## Controlled Temporal Reuse Baselines (Section 5.3)

To isolate the effect of the retrieval schedule from KV representations and
attention kernels (Tables 6 and 12), three prior temporal-reuse schedules are
adapted onto the same corrected `ShadowKV_CPU` backend (`models/temporal_policies.py`,
`models/temporal_batch.py`, `models/temporal_factorization.py`):

- `ShadowKV_CPU_Lserve` (default `s=4`): applies LServe's periodic page-selection
  rule (`(prefill_tokens + decode_step) % s == 0`, with step 0 always initializing)
  using ShadowKV's selector, kernels, and retrieval budget.
- `ShadowKV_CPU_TokenSelect` (default `corr=0.9`): request-local query-similarity
  gate comparing the current query against the last selection query via flattened
  multi-head cosine similarity (`< corr` triggers refresh).
- `ShadowKV_CPU_RefreshKV` (default `s=5`, `corr=0.85`): checks request-local
  head-averaged query cosine similarity every `s` decode steps (`<= corr` triggers
  refresh).

When running with `--batch-size > 1`, request-local gates use `TemporalBatchCache`
so each request maintains its own selection state and refreshes independently
while sharing batched QKV/FFN/attention projections. Prefill low-rank key
factorization uses `factorize_hybrid` (GPU Gram + FP64 CPU eigendecomposition)
to guarantee request-order invariance.

## ShadowKV-Adaptive and Controlled Matched Modes

For the Section 3 and Appendix A batch-composition analyses, the repository also
provides two matched modes built on the same `ShadowKV_CPU` cache representation
(`models/shadow_observations.py` and `kernels/adaptive_*`):

- `ShadowKV_CPU_adaptive` (referred to as **ShadowKV-Adaptive** in the paper):
  implements FreeKV-inspired speculative retrieval and query-dependent cosine
  correction ($\gamma = 0.8$ by default) directly on ShadowKV's backend using
  GPU-resident correction masks, asynchronous speculative streams, and CUDA
  graphs. This isolates the effect of the retrieval schedule from differences in
  KV representation or attention kernels.
- `ShadowKV_CPU_fixed`: synchronized fixed-stride mode used in the controlled
  matched batch-composition sweep alongside unchanged `ShadowKV_CPU` and
  `ShadowKV_CPU_adaptive`.

## Qwen2-7B-Instruct (4× YaRN) Adapter

`models/qwen.py` implements the Qwen2 adapter (`qwen2_7b`, with `qwen25_7b` also
registered) preserving QKV projection biases, BF16 RMSNorm casting semantics,
head-repeated PyTorch SDPA for 28:4 GQA, and static **4× YaRN** RoPE scaling
(`original_max_position_embeddings=32768`, `factor=4.0`, supporting up to
`131,072` tokens) computed in FP32 on CPU to match Hugging Face Transformers.

## Full Attention

`FullAttention` retains the complete GPU KV cache on every layer with no sparse
eviction or offloading.

## Parameter ownership

| Parameter | Valid modes | Meaning |
|---|---|---|
| `s` | `StrideKV`, `ShadowKV_CPU_fixed`, `ShadowKV_CPU_Lserve`, `ShadowKV_CPU_RefreshKV` | Fixed retrieval or check interval, integer `>=1` |
| `corr` | `FreeKV_GPU`, `FreeKV_CPU`, `ShadowKV_CPU_adaptive`, `ShadowKV_CPU_TokenSelect`, `ShadowKV_CPU_RefreshKV` | Query cosine threshold in `[0,1]` |
| `budget` | both FreeKV modes | Dynamically retrieved middle-region tokens |
| `sink`, `recent`, `page_size` | both FreeKV modes | FreeKV fixed regions and retrieval page width |
| `page_rep`, `gqa_policy`, `spec_ret_steps`, `corr_group` | both FreeKV modes | Shared retrieval and correction controls |
| `recall_impl`, `cpu_layout`, pool/stream/thread controls | `FreeKV_CPU` | Native offload and recall controls |
| `sparse_budget`, `rank`, `chunk_size` | ShadowKV, temporal reuse ports, ShadowKV-Adaptive, StrideKV | Retrieved tokens, SVD rank, and landmark chunk width |

The CLI rejects backend-specific flags on another method. Use `--budget` for a
FreeKV-native value and `--sparse-budget` for ShadowKV/StrideKV. For shared
experiment scripts, FreeKV still accepts `--sparse-budget` as an alias; the CLI
rejects providing both, validates FreeKV against `page_size`, and records the
resolved native value in run metadata.
