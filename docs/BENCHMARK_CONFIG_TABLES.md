# Accuracy and throughput configuration tables

The machine-readable sources of truth are:

- `configs/accuracy_128k.json` for canonical 128K accuracy parameters.
- `configs/throughput_matrix.json` for the matched three-length throughput
  matrix.

The unified throughput entry point takes one model, one length, and one
StrideKV interval. Every invocation automatically runs all four logical methods
in fresh processes and in this order: Full Attention, ShadowKV_CPU,
FreeKV_CPU, and StrideKV.

```bash
python -m benchmarks.throughput_suite \
  --model gradient_llama3 \
  --length 128k \
  --s 2 \
  --resume
```

Supported models are `gradient_llama3`, `llama31`, and `glm4`. Supported length
names and their exact timed-throughput prompt slices are `60k=61440`,
`128k=124928`, and `256k=249856`. All three slice distinct samples from the
model-specific 262144 RULER MK2 artifact and time 100 decode steps.

## Throughput sparse-working-set table

`budget` in this table means dynamically selected tokens. ShadowKV and
StrideKV additionally retain outlier and aligned local-prefill tokens. FreeKV
instead has explicit sink and recent regions. The table matches the number of
K/V tokens participating in sparse attention, not the full long-cache backing
allocation.

| Profile | Dynamic budget | Shadow/Stride outlier | Aligned local | Shadow/Stride initial KV | FreeKV sink | FreeKV recent | FreeKV initial KV | Difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 60K | 1024 | 24×8 = 192 | 64 | 1280 | 128 | 128 | 1280 | 0 |
| 128K | 2048 | 48×8 = 384 | 64 | 2496 | 128 | 128 | 2304 | 192 |
| 256K | 4096 | 96×8 = 768 | 64 | 4928 | 416 | 416 | 4928 | 0 |

The 128K row deliberately preserves the accuracy parameters exactly, even
though it leaves a 192-token difference. ShadowKV/StrideKV append generated
tokens after these initial regions, so their working set grows by 100 tokens
during the timed loop. FreeKV's recent window stays within its fixed resident
page budget.

Full Attention is an explicit exception: it attends 61,440, 124,928, or
249,856 prompt tokens and grows with generation. Matching it to a sparse
working set would make it cease to be Full Attention. The suite implements the
reference with `FreeKV_GPU`, `sink=recent=0`, one page covering the full prompt,
and `skip_layers` equal to the model layer count; no layer is compressed.

## Shared ShadowKV and StrideKV throughput parameters

| Parameter | Value |
|---|---:|
| `rank` | 160 |
| `chunk_size` | 8 tokens |
| `local_chunk` | 4 chunks |
| ShadowKV refresh | every decode token |
| StrideKV refresh | every `S` decode tokens |
| Long V-cache backing | pinned CPU |
| Generation | 100 timed steps, temperature 0.6, top-k 50, top-p disabled |
| Seed | 42 |

## FreeKV_CPU throughput parameters

| Parameter | Value |
|---|---|
| `corr` | 0.8 |
| `page_size` | 32 tokens |
| `page_rep` | `quest` |
| `gqa_policy` | `avgS` |
| `score_impl` | deterministic CUDA scorer |
| `spec_ret_steps` | 2 |
| `corr_group` | `avg` |
| `skip_layers` | 1; layer 0 is full attention |
| `recall_impl` | `zero_copy` |
| `cpu_layout` | `HND` |
| `thread_pool_size` | 1 |
| `n_recall_streams` | 4 |
| FlashInfer workspace | 64 MiB |

## Throughput batch and pool table

CPU methods use the same batch size within a model/length profile. Full
Attention remains batch 1 because its complete GPU KV grows with context.

| Model | 60K CPU B | 128K CPU B | 256K CPU B | FreeKV CPU pool | FreeKV GPU pool |
|---|---:|---:|---:|---:|---:|
| Gradient Llama-3 | 48 | 24 | 12 | 360 GiB | 32 GiB |
| Llama-3.1 | 48 | 24 | 12 | 360 GiB | 32 GiB |
| GLM-4 | 50 | 25 | 12 | 240 GiB | 32 GiB |

Pool sizes are physical capacity limits, not attention budgets. FreeKV's
grouped pinned-pool allocator keeps every individual host allocation below 255
GiB. When running `benchmarks.throughput` directly on large batches (e.g., 60K
at $B=48$), pass `--cpu-pool-allocator exact` to avoid PyTorch's power-of-two
pinned-memory rounding. Optional CPU pinning can be supplied via
`--cpu-affinity <cpulist>` (defaults to unset in `configs/throughput_matrix.json`
for portability across host topologies).

## Canonical 128K accuracy table

Accuracy uses model-specific 131072 RULER data, 96 samples per task, batch 1
per process, greedy generation, bfloat16, and seed 42.

| Parameter | FreeKV_CPU | ShadowKV_GPU reference | ShadowKV_CPU | StrideKV |
|---|---:|---:|---:|---:|
| Dynamic/retrieved budget | 2048 | 2048 | 2048 | 2048 |
| Sink | 128 | n/a | n/a | n/a |
| Recent | 128 | n/a | n/a | n/a |
| Page/chunk size | 32 | 8 | 8 | 8 |
| Rank | n/a | 160 | 160 | 160 |
| Local chunks | n/a | 4 | 4 | 4 |
| Outlier chunks | n/a | 48 | 48 | 48 |
| Correction threshold | 0.8 | n/a | n/a | n/a |
| Selection refresh | lagged query + correction | every token | every token | every `S` tokens |
| First layer | full attention | same ShadowKV policy | same | same |

The repository's official ShadowKV accuracy/reference sweep uses
`ShadowKV_GPU`; CPU and StrideKV rows expose the corresponding algorithmic
parameters for matched experiments. Full Attention has no sparse parameters
and retains the complete context on every layer.

The full four-model CPU accuracy sweep for `StrideKV` with `S=2`, followed by
`ShadowKV_CPU`, is launched with:

```bash
bash scripts/run_sparse_cpu_accuracy_4gpu_128k.sh all all
```

It evaluates all ten tasks and 96 samples per task on four GPUs (use `native128k`
instead of `all` as the second argument to restrict to the three native 128K+
models, e.g., for the $s=3$ stride ablation). Raw prediction JSONL files remain
under `/dev/shm` by default (override via `STRIDEKV_SPARSE_CPU_ACCURACY_RAW_ROOT`);
only compact per-index correctness, summaries, run configurations, and the
canonical accuracy configuration are persisted under
`results/accuracy_128k/sparse_cpu_s2`.

## Outputs and resume

Each suite run writes `run_config.json`, per-method raw benchmark JSON files,
per-method logs, `summary.json`, and `summary.csv` beneath:

```text
results/throughput_matrix/<model>/<length>/s<S>/
```

Use `--resume` to keep any completed method after interruption. Use `--dry-run`
to print all four resolved commands without loading a model.
