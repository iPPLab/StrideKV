# Reproducibility and release checklist

## Tracked

- Python and CUDA/C++ source for all method backends
- benchmark, evaluator, and model-specific generation entry points
- model/method registries, experiment configs, and unit tests
- dependency patches, license notices, and documentation
- pinned CUTLASS, FreeKV-CUTLASS, FlashInfer, pybind11, and RAFT submodules

## Recreated or downloaded

- model weights and tokenizers
- generated RULER JSONL files and manifests
- RULER source corpora
- compiled CUDA extensions, CMake downloads, and build directories
- accuracy/throughput outputs and logs

These paths are covered by `.gitignore`. Before publishing, run:

```bash
git submodule status
git status --short
git ls-files | grep -E '\.(so|o|a|bin|pt|pth|safetensors)$' && exit 1 || true
git ls-files data/ruler/data
bash scripts/prepare_freekv_dependencies.sh
python -m unittest discover -s tests -v
```

The Python FlashInfer wheel must be installed with the README's `--no-deps`
command so its strict PyTorch 2.3.0 package metadata does not replace the
PyTorch 2.3.1 version required by vLLM. The native FreeKV extension uses the
pinned FlashInfer source submodule rather than the Python wheel's headers.

## Experiment records

Accuracy runs write `run_config.json`, per-rank backend correction statistics,
per-sample predictions/scores, and `summary.csv`. Throughput writes a JSON file
containing the resolved FreeKV configuration or ShadowKV/StrideKV parameters.
Long accuracy runs should use `--resume`; existing per-rank records are checked
against their original sample indices, and incompatible run configurations are
rejected before results are appended.

For paper tables also record the repository commit, submodule commits, GPU and
driver, CUDA/PyTorch/package versions, model revision, dataset generation
manifest, command line, seed, batch size, prompt length, generation length, and
whether optional MInference prefill was enabled. Report prefill and decode
timings separately; the repository's throughput number is decode-only.
Both throughput timing boundaries synchronize CUDA, so backend changes that
remove host synchronization cannot leave untimed GPU work queued after the
measured decode loop.

FreeKV CPU uses the fused deterministic BF16 selector by default. Set
`FREEKV_PYTHON_SELECT=1` to run the stable PyTorch reference selector for an
A/B correctness check. Both paths must produce identical selected-page,
recall, forward/reverse map, correction, and hidden-state hashes for the same
model, input, configuration, and seed.

FreeKV GPU and CPU use the same dynamic-retrieval `budget` definition in this
repository. Still report sink, recent, retrieved, and total attended/working-set
tokens rather than only the raw value. The default CPU path is the deterministic
asynchronous `zero_copy` backend. For every release, run at least two 128K
trials with `benchmarks.freekv_consistency --validate-recall` and require exact
prediction, selected-page, page-set, correction, prefill-hidden, and
decode-hidden hashes. Throughput timing can vary with system load; functional
reproducibility is defined by those outputs, not identical wall-clock time.
