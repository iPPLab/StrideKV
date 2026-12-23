"""Sample actual device correction masks on the warmed adaptive graph path.

Run only on the remote CUDA host. One process uses one physical batch and one
50-step sample. A preceding unsampled replay checks prediction consistency;
it does not contribute another probability sample. Diagnostic mask clones can
perturb scheduling, so this runner deliberately produces no throughput claim.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import torch

from benchmarks.common import seed_everything
from benchmarks.adaptive_stability import (cache_metadata, complete_pending,
    environment, graph_metadata, read_optional, sha)
from benchmarks.observations_point import PrefillSnapshot, validate_timing_reference
from benchmarks.observations_run import (load_prompts, source_fingerprint,
    tensor_hash, valid_prediction_mask)
from models.methods import resolve_method
from models.shadow_observations import bind_cache_view, shared_prefill_view


RUNTIME = {
    "STRIDEKV_ADAPTIVE_IMPL": "device",
    "STRIDEKV_OBSERVATION_CORR_IMPL": "fused",
    "STRIDEKV_OBSERVATION_IDENTITY_COPY": "1",
    "STRIDEKV_ADAPTIVE_REORDER_IMPL": "fused",
    "STRIDEKV_ADAPTIVE_REFRESH_GRAPH": "1",
    "STRIDEKV_ADAPTIVE_SELECTION_GRAPH": "1",
    "STRIDEKV_ADAPTIVE_RUNTIME_POOL": "1",
}


class _CorrectionProxy:
    def __init__(self, target, recorder):
        self.target, self.recorder = target, recorder

    def __getattr__(self, name):
        return getattr(self.target, name)

    def __call__(self, layer, query, previous, corr, force=False):
        result = self.target(layer, query, previous, corr, force=force)
        mask, query_mask = result
        # Both clones are enqueued after their producer on its current stream.
        # No device scalar is read, no observer installed, and no wait added.
        self.recorder.record(layer, mask.clone(), query_mask.clone(),
                             first=previous is None, forced=force)
        return result


class CorrectionRecorder:
    """A mask-only device proxy; finish only after the ordinary final drain."""

    def __init__(self, cache, args, valid):
        self.cache, self.args, self.valid = cache, args, valid
        self.step, self.records, self.streams = -1, [], {}
        self.retained_cuda_bytes = 0
        self.report = None

    def __enter__(self):
        cache = self.cache
        if cache.adaptive_impl != "device" or cache._device_check is None:
            raise ValueError("Recorder requires the adaptive device implementation")
        if cache.observer is not None or getattr(cache, "_work_audit_owner", None) is not None:
            raise ValueError("Recorder cannot coexist with an observer or work audit")
        validate_runtime(cache)
        self.original = cache._device_check
        self.proxy = _CorrectionProxy(self.original, self)
        cache._device_check = self.proxy
        return self

    def record(self, layer, kv_mask, query_mask, first, forced):
        if not self.args.warmup_steps <= self.step < self.args.warmup_steps + self.args.window_steps:
            raise ValueError("Recorder step must identify a sampled decode step")
        stream = torch.cuda.current_stream(self.cache.device)
        self.streams[stream.cuda_stream] = stream
        self.retained_cuda_bytes += (kv_mask.numel() * kv_mask.element_size()
                                     + query_mask.numel() * query_mask.element_size())
        self.records.append({"step": self.step, "layer": layer,
            "kv_mask": kv_mask, "query_mask": query_mask,
            "first": first, "forced": forced})

    def finish(self):
        if self.report is not None:
            return self.report
        if any(not stream.query() for stream in self.streams.values()):
            raise RuntimeError("Caller must drain pending work and synchronize before readback")
        cache, args = self.cache, self.args
        expected = {(step, layer) for step in range(args.warmup_steps,
            args.warmup_steps + args.window_steps) for layer in range(cache.num_layers)}
        sites = [(row["step"], row["layer"]) for row in self.records]
        if len(set(sites)) != len(sites) or set(sites) != expected:
            raise AssertionError("Missing, duplicate, or unexpected correction sites")
        rows = []
        query_heads = cache.num_key_value_heads * cache.num_key_value_groups
        for record in sorted(self.records, key=lambda row: (row["step"], row["layer"])):
            kv = record["kv_mask"].cpu()
            query = record["query_mask"].cpu()
            if kv.dtype != torch.bool or query.dtype != torch.bool:
                raise AssertionError("Captured correction masks must be bool")
            if tuple(kv.shape) != (args.batch_size, cache.num_key_value_heads):
                raise AssertionError("Captured KV correction mask shape differs")
            if tuple(query.shape) != (args.batch_size, cache.num_key_value_heads,
                                      cache.num_key_value_groups):
                raise AssertionError("Captured query correction mask shape differs")
            sample_step = record["step"] - args.warmup_steps
            active = self.valid[:, sample_step]
            request = kv.any(-1)
            rows.append({"step": record["step"], "sample_step": sample_step,
                "layer": record["layer"], "first": record["first"], "forced": record["forced"],
                "request_mask": request.tolist(), "kv_head_mask": kv.tolist(),
                "query_head_mask": query.tolist(),
                "active_request_mask": active.tolist(), "active_request_count": int(active.sum()),
                "any_request_correction": bool(request.any()),
                "correction_requests": int(request.sum()), "correction_kv_heads": int(kv.sum()),
                "correction_query_heads": int(query.sum()),
                "kv_mask_sha256": tensor_hash(kv), "query_mask_sha256": tensor_hash(query)})
        if any(row["first"] or row["forced"] for row in rows):
            raise AssertionError("Initial/forced refresh unexpectedly entered the warmed sample")
        canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        self.report = {"format_version": 1, "site_count": len(rows), "rows": rows,
            "records_sha256": hashlib.sha256(canonical).hexdigest(),
            "num_layers": cache.num_layers, "num_key_value_heads": cache.num_key_value_heads,
            "num_query_heads": query_heads, "query_mask_original_shape": [args.batch_size,
                cache.num_key_value_heads, cache.num_key_value_groups],
            "retained_cuda_bytes": self.retained_cuda_bytes, "observer_installed": False,
            "helper_added_stream_waits_or_synchronizations": False,
            "all_expected_sites_recorded_once": True, "first_or_forced_site_count": 0}
        self.records.clear()
        return self.report

    def __exit__(self, exc_type, exc_value, traceback):
        self.cache._device_check = self.original
        return False


def validate_runtime(cache):
    expected = {"adaptive_impl": "device", "correction_impl": "device",
        "reorder_impl": "fused", "runtime_pool_enabled": True,
        "identity_fastpath": True, "refresh_graph_enabled": True,
        "selection_graph_enabled": True, "force_refresh": False}
    for name, value in expected.items():
        if getattr(cache, name, None) != value:
            raise AssertionError(f"Current adaptive runtime mismatch: {name}")
    if cache.observer is not None:
        raise AssertionError("An observer would disable the intended graph path")
    for name, metadata in graph_metadata(cache).items():
        if not metadata["built"] or metadata["build_info"].get("status") != "ready":
            raise AssertionError(f"Warmup did not construct ready {name} graphs")


def graph_replay_validation(before, after, sites):
    result = {}
    for name, expected in (("selection", sites), ("refresh", sites * 2)):
        delta = after[name]["replay_count"] - before[name]["replay_count"]
        result[name] = {"expected_replay_delta": expected, "actual_replay_delta": delta,
                        "all_sites_replayed": delta == expected,
                        "graph_count_unchanged": before[name]["graph_count"] == after[name]["graph_count"]}
        if not result[name]["all_sites_replayed"] or not result[name]["graph_count_unchanged"]:
            raise AssertionError(f"Sample did not preserve expected native {name} graph replays")
    return result


def replay(model, cache, frozen, args, recorder=None):
    predictions = []
    for step in range(args.warmup_steps, args.warmup_steps + args.window_steps):
        if recorder is not None:
            recorder.step = step
        token = frozen[:, step:step + 1]
        predictions.append(model.inference(token, model.get_ctx(token))[:, -1].argmax(-1))
    # These are the ordinary end-of-replay joins, not per-site sampler waits.
    complete_pending(cache)
    torch.cuda.synchronize(model.device)
    return torch.stack(predictions, dim=1).cpu()


def prepare(model, cache, frozen, snapshot, args):
    snapshot.restore(cache)
    for step in range(args.warmup_steps):
        token = frozen[:, step:step + 1]
        model.inference(token, model.get_ctx(token))[:, -1].argmax(-1)
    complete_pending(cache)
    torch.cuda.synchronize(model.device)
    validate_runtime(cache)


def summarize(records, batch):
    """Descriptive site frequencies; correlated sites are not independent trials."""
    rows = records["rows"]
    result = {}
    for label, subset in (("physical_batch", rows), ("all_requests_active",
                          [row for row in rows if row["active_request_count"] == batch])):
        n = len(subset)
        any_count = sum(row["any_request_correction"] for row in subset)
        requests = sum(row["correction_requests"] for row in subset)
        heads = sum(row["correction_kv_heads"] for row in subset)
        result[label] = {"step_layer_sites": n, "sites_with_any_request_correction": any_count,
            "any_request_correction_probability": any_count / n if n else None,
            "request_sites": n * batch, "corrected_request_sites": requests,
            "request_correction_probability": requests / (n * batch) if n else None,
            "kv_head_sites": n * batch * records["num_key_value_heads"],
            "corrected_kv_head_sites": heads,
            "kv_head_correction_probability": heads / (n * batch * records["num_key_value_heads"]) if n else None}
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-length", type=int, default=15360)
    parser.add_argument("--source-length", type=int, default=15104)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--rank", type=int, default=160)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--corr", type=float, default=.8)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--window-steps", type=int, default=50)
    parser.add_argument("--task", default="qa_2")
    parser.add_argument("--response-style", choices=("original", "explanatory"), default="explanatory")
    parser.add_argument("--data-root", default="data/ruler/data")
    parser.add_argument("--model-path", default="weights/Llama-3-8B-Instruct-Gradient-1048k")
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.batch_size not in (1, 2, 4, 8, 16, 32):
        parser.error("This sweep uses B=1,2,4,8,16,32")
    if args.warmup_steps < 2 or args.window_steps < 1:
        parser.error("At least two warmup steps and one sample step are required")
    if args.chunk_size != 8 or args.budget not in (1024, 2048) or not 0 <= args.corr <= 1:
        parser.error("Use supported budgets 1024/2048, chunk8, and corr in [0,1]")
    return args


def run(args):
    seed_everything(args.seed)
    torch.cuda.set_device(0)
    root = Path(__file__).resolve().parents[1]
    fingerprint = source_fingerprint()
    fingerprint.update({str(path.relative_to(root)): sha(path) for path in (root / "kernels").rglob("*")
                        if path.is_file() and path.suffix in (".h", ".hpp", ".cuh")})
    result = {"status": "running", "stage": "initialization", "format_version": 1,
        "args": vars(args), "method": "ShadowKV_CPU_adaptive", "pid": os.getpid(),
        "started_at": time.time(), "source_sha256": fingerprint,
        "valid_for_speed_conclusions": False,
        "hardware": {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version,
            "conda_prefix": sys.prefix, "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "cgroup_cpu_max": read_optional("/sys/fs/cgroup/cpu.max"),
            "cgroup_memory_max": read_optional("/sys/fs/cgroup/memory.max")},
        "environment": {key: value for key, value in os.environ.items() if key.startswith("STRIDEKV_") or key in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
             "CUDA_DEVICE_MAX_CONNECTIONS", "PYTORCH_CUDA_ALLOC_CONF")},
        "sampling_protocol": {"physical_batch_size": args.batch_size, "sampled_replays": 1,
            "unsampled_validation_replays": 1, "warmup_steps_per_replay": args.warmup_steps,
            "sampled_distinct_decode_steps": args.window_steps, "repeated_probability_windows": False,
            "teacher": "Same frozen baseline-generated prefix as the prior throughput sweep",
            "initial_and_force_refresh_excluded": True},
        "notes": ["Correction is the actual device KV-head predicate, mean query-group cosine < corr; it is not any(query_head_mask).",
            "Each site is one decode step and one model layer. Any-request probability is any correction over the physical B requests and all KV heads at that site.",
            "Query-head masks retain the native [B,KVH,QH/KVH] shape. The KV mask uses group-mean cosine, not the OR of query-head masks.",
            "A true correction mask is a policy condition, not a kernel-launch or waiting probability. This implementation still replays masked correction and speculative refresh graphs at every warmed step/layer, including when a mask is entirely false.",
            "The two replays validate all sampled argmax predictions only; they are not two probability samples, a logits-equivalence proof, or task accuracy evaluation.",
            "The sampler clones only bool masks on their producer stream, installs no observer, and adds no stream waits or per-step synchronizations.",
            "Mask clones perturb allocation/scheduling. No timings from this run support speed conclusions.",
            "EOS validity follows valid_prediction_mask on the frozen prefix. Physical-batch frequencies retain all executed requests; all-active frequencies exclude sites with any ended request.",
            "Time steps, layers, heads, and nested physical batches need not be statistically independent; these are descriptive empirical frequencies."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    save()
    snapshot = model = cache = None
    try:
        from models import choose_model_class
        steps = args.warmup_steps + args.window_steps
        model = choose_model_class("gradient_llama3")(
            model_name=args.model_path, model_key="gradient_llama3", device="cuda:0", batch_size=args.batch_size,
            max_length=args.prompt_length + steps + 8, method="ShadowKV_CPU", sparse_budget=args.budget,
            rank=args.rank, chunk_size=args.chunk_size)
        prompts, inputs = load_prompts(model.tokenizer, args.data_root, args.task, args.source_length,
            args.prompt_length, args.batch_size, args.sample_offset, response_style=args.response_style)
        result["inputs"], result["stage"] = inputs, "prefill"
        save()
        initial_prediction = model.batch_prefill(prompts.to(model.device))[:, -1].argmax(-1, keepdim=True)
        base = model.kv_cache
        base.H2D()
        if steps > base.k_cache_buffer.shape[-2] - base.sparse_end:
            raise ValueError("Decode steps exceed available generated-token cache slots")
        snapshot = PrefillSnapshot(base, args.output.with_suffix(".snapshot"))
        result["snapshot"] = {"storage": snapshot.storage, "bytes": snapshot.bytes}
        reference = torch.load(args.reference, map_location="cpu")
        validate_timing_reference(reference, inputs, args, steps)
        frozen = reference["tokens"].to(model.device)
        result["reference"] = {"path": str(args.reference), "sha256": sha(args.reference)}
        result["frozen_prefix_sha256"] = tensor_hash(frozen)
        result["local_initial_token_matches_reference"] = torch.equal(initial_prediction, frozen[:, :1])
        valid = valid_prediction_mask(frozen, {model.tokenizer.eos_token_id,
            model.tokenizer.convert_tokens_to_ids("<|eot_id|>")}).cpu()
        sampled_valid = valid[:, args.warmup_steps:]
        result["sampled_valid_prediction_mask"] = sampled_valid.tolist()
        result["sampled_active_fraction"] = sampled_valid.float().mean().item()
        result["valid_steps_before_eos"] = valid.sum(-1).tolist()
        method = resolve_method("ShadowKV_CPU_adaptive", corr=args.corr)
        with environment(RUNTIME):
            cache = shared_prefill_view(base, method)
        bind_cache_view(model, cache)
        result["runtime"] = cache_metadata(cache, RUNTIME)
        result["stage"] = "unsampled_reference_replay"
        save()
        prepare(model, cache, frozen, snapshot, args)
        reference_before = graph_metadata(cache)
        reference_predictions = replay(model, cache, frozen, args)
        reference_after = graph_metadata(cache)
        result["reference_graphs"] = {"before": reference_before, "after": reference_after,
            "validation": graph_replay_validation(reference_before, reference_after,
                                                   args.window_steps * cache.num_layers)}
        result["stage"] = "sampled_replay"
        save()
        prepare(model, cache, frozen, snapshot, args)
        sampled_before = graph_metadata(cache)
        with CorrectionRecorder(cache, args, sampled_valid) as recorder:
            sampled_predictions = replay(model, cache, frozen, args, recorder)
            result["correction_records"] = recorder.finish()
        sampled_after = graph_metadata(cache)
        result["sampled_graphs"] = {"before": sampled_before, "after": sampled_after,
            "validation": graph_replay_validation(sampled_before, sampled_after,
                                                   args.window_steps * cache.num_layers)}
        same = reference_predictions == sampled_predictions
        unequal = (~same).nonzero()
        first = None
        if len(unequal):
            first_step = int(unequal[:, 1].min())
            request = int(unequal[unequal[:, 1] == first_step, 0].min())
            first = {"request": request, "sample_step": first_step,
                "step": first_step + args.warmup_steps,
                "unsampled_token": int(reference_predictions[request, first_step]),
                "sampled_token": int(sampled_predictions[request, first_step])}
        result["validation"] = {"argmax_equal": bool(same.all()), "first_divergence": first,
            "compared_prediction_count": int(same.numel()), "prediction_shape": list(same.shape),
            "unsampled_prediction_sha256": tensor_hash(reference_predictions),
            "sampled_prediction_sha256": tensor_hash(sampled_predictions),
            "observer_remained_none": cache.observer is None,
            "original_device_check_restored": cache._device_check is recorder.original,
            "full_logits_compared": False, "is_accuracy_evaluation": False}
        if not result["validation"]["argmax_equal"]:
            raise AssertionError("Sampling changed the replay's argmax predictions")
        result["summary"] = summarize(result["correction_records"], args.batch_size)
        result.update(status="completed", stage="completed", finished_at=time.time())
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(), finished_at=time.time())
        raise
    finally:
        try:
            if model is not None:
                if cache is not None:
                    complete_pending(cache)
                torch.cuda.synchronize()
                if cache is not None:
                    for name in ("_selection_graphs", "_refresh_graphs"):
                        graph = getattr(cache, name, None)
                        if graph is not None:
                            graph.close()
            if snapshot is not None:
                snapshot.close()
        except BaseException as error:
            result["cleanup_error"] = repr(error)
            if result["status"] == "completed":
                result.update(status="failed", stage="cleanup")
                raise
        finally:
            save()
    print(json.dumps({"status": result["status"], "batch_size": args.batch_size,
                      "summary": result.get("summary"), "output": str(args.output)}, indent=2), flush=True)


if __name__ == "__main__":
    run(parse_args())
