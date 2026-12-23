"""Interleaved, same-prefill adaptive stability timing with bounded diagnostics.

Run only on the remote CUDA host. No existing method or timing runner is
modified. CPU resource and cgroup snapshots bracket each timing interval;
their small read overhead is outside the reported decode wall time.
"""

import argparse
from contextlib import contextmanager, nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import sys
import time
import traceback

import torch

from benchmarks.common import seed_everything
from benchmarks.observations_point import PrefillSnapshot, validate_timing_reference
from benchmarks.observations_run import load_prompts, source_fingerprint, tensor_hash, valid_prediction_mask
from models.methods import resolve_method
from models.shadow_observations import bind_cache_view, shared_prefill_view


RESOURCE_FIELDS = ("ru_utime", "ru_stime", "ru_nvcsw", "ru_nivcsw", "ru_minflt", "ru_majflt",
                   "ru_inblock", "ru_oublock")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complete_pending(cache):
    if hasattr(cache, "synchronize_pending"):
        cache.synchronize_pending()


def usage():
    value = resource.getrusage(resource.RUSAGE_SELF)
    return {name: getattr(value, name) for name in (*RESOURCE_FIELDS, "ru_maxrss")}


def cpu_stat():
    path = Path("/sys/fs/cgroup/cpu.stat")
    try:
        return {"available": True, "values": {key: int(value) for key, value in
                (line.split() for line in path.read_text().splitlines())}}
    except (OSError, ValueError) as error:
        return {"available": False, "error": str(error), "values": {}}


def read_optional(path):
    try:
        return Path(path).read_text().strip()
    except OSError as error:
        return {"unavailable": str(error)}


class GCRecorder:
    """Observe collections without disabling GC or replacing other callbacks."""
    def __init__(self, nvtx=False):
        self.events, self.pending = [], {}
        self.nvtx = nvtx
        self.callback = self._callback
        self.original_count = len(gc.callbacks)

    def _callback(self, phase, info):
        now, generation = time.perf_counter(), info.get("generation", -1)
        if phase == "start":
            if self.nvtx:
                torch.cuda.nvtx.range_push(f"gc:{generation}")
            self.pending[generation] = now
        elif phase == "stop":
            started = self.pending.pop(generation, None)
            if started is not None:
                self.events.append({"generation": generation, "start_perf_counter": started,
                    "end_perf_counter": now, "seconds": now - started,
                    "collected": info.get("collected"), "uncollectable": info.get("uncollectable")})
                if self.nvtx:
                    torch.cuda.nvtx.range_pop()

    def install(self):
        gc.callbacks.append(self.callback)

    def close(self):
        for index in range(len(gc.callbacks) - 1, -1, -1):
            if gc.callbacks[index] is self.callback:
                del gc.callbacks[index]

    def interval(self, start, end):
        events = [{**event, "overlap_seconds": min(end, event["end_perf_counter"]) -
                   max(start, event["start_perf_counter"])} for event in self.events
                  if event["end_perf_counter"] > start and event["start_perf_counter"] < end]
        return {"collections_overlapping_window": len(events),
                "overlap_seconds": sum(event["overlap_seconds"] for event in events), "events": events}


@contextmanager
def environment(values):
    previous = {key: os.environ.get(key) for key in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def variant_definitions(args):
    definitions = {"baseline": {},
        "adaptive:current": {"STRIDEKV_ADAPTIVE_IMPL": "device", "STRIDEKV_ADAPTIVE_RUNTIME_POOL": "0"},
        "adaptive:pooled": {"STRIDEKV_ADAPTIVE_IMPL": "device", "STRIDEKV_ADAPTIVE_RUNTIME_POOL": "1"},
        "adaptive:legacy": {"STRIDEKV_ADAPTIVE_IMPL": "legacy", "STRIDEKV_ADAPTIVE_RUNTIME_POOL": "0"}}
    for specification in args.variant_env:
        label, assignments = specification.split("=", 1)
        values = json.loads(assignments)
        if not label.startswith("adaptive:") or not isinstance(values, dict) or not values or any(
                not isinstance(key, str) or not key.startswith("STRIDEKV_") or not isinstance(value, str)
                for key, value in values.items()):
            raise ValueError("--variant-env requires adaptive:NAME={\"STRIDEKV_KEY\":\"value\"}")
        definitions[label] = {**definitions.get(label, {"STRIDEKV_ADAPTIVE_IMPL": "device"}), **values}
    labels = args.variants.split(",")
    if len(labels) < 2 or len(labels) != len(set(labels)) or any(label not in definitions for label in labels):
        raise ValueError("Choose at least two distinct known variants; define additional variants with --variant-env")
    return labels, definitions


def graph_metadata(cache):
    result = {}
    for name in ("refresh", "selection"):
        graph = getattr(cache, f"_{name}_graphs", None)
        result[name] = {"enabled": getattr(cache, f"{name}_graph_enabled", False),
            "built": graph is not None, "graph_count": len(graph.graphs) if graph is not None else 0,
            "replay_count": graph.replay_count if graph is not None else 0,
            "build_info": dict(graph.build_info) if graph is not None else None}
    return result


def cache_metadata(cache, requested):
    binaries = {}
    for label, module in (("refresh", getattr(cache, "native", None)),
                          ("device_control", getattr(getattr(cache, "_device_check", None), "native", None)),
                          ("fused_control", getattr(getattr(cache, "_fused_check", None), "native", None))):
        if module is not None:
            binaries[label] = {"path": module.__file__, "sha256": sha(module.__file__)}
    return {"requested_environment": requested, "adaptive_impl": getattr(cache, "adaptive_impl", None),
            "runtime_pool_enabled": getattr(cache, "runtime_pool_enabled", None),
            "correction_impl": getattr(cache, "correction_impl", None),
            "reorder_impl": getattr(cache, "reorder_impl", None),
            "identity_fastpath": getattr(cache, "identity_fastpath", False), "binaries": binaries}


def measure(model, cache, frozen, args, recorder, audit=None):
    main = torch.cuda.current_stream(model.device)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Initialize event handles before timing so their one-time allocation is
    # not charged to just the first measured window.
    begin.record(main)
    end.record(main)
    end.synchronize()
    cpu_before, resource_before = cpu_stat(), usage()
    predictions = []
    monotonic_start = time.monotonic()
    wall_start = time.perf_counter()
    begin.record(main)
    for step in range(args.warmup_steps, args.warmup_steps + args.window_steps):
        if audit is not None:
            audit.step = step
        token = frozen[:, step:step + 1]
        predictions.append(model.inference(token, model.get_ctx(token))[:, -1].argmax(-1))
    complete_pending(cache)
    end.record(main)
    torch.cuda.synchronize(model.device)
    wall_end = time.perf_counter()
    monotonic_end = time.monotonic()
    resource_after, cpu_after = usage(), cpu_stat()
    wall = wall_end - wall_start
    gpu = begin.elapsed_time(end) / 1000
    prediction = torch.stack(predictions, dim=1)
    delta = {key: resource_after[key] - resource_before[key] for key in RESOURCE_FIELDS}
    cgroup_delta = ({key: cpu_after["values"][key] - value for key, value in cpu_before["values"].items()
                     if key in cpu_after["values"]}
                    if cpu_before["available"] and cpu_after["available"] else None)
    return {"seconds": wall, "tokens_per_second": args.batch_size * args.window_steps / wall,
            "valid_for_speed_conclusions": not args.audit_work and not args.cuda_profiler_api,
            "cuda_joined_span_seconds": gpu, "wall_minus_cuda_span_seconds": wall - gpu,
            "monotonic_start": monotonic_start, "monotonic_end": monotonic_end,
            "perf_counter_start": wall_start, "perf_counter_end": wall_end,
            "resource_before": resource_before, "resource_after": resource_after,
            "resource_delta": delta, "cpu_user_system_seconds": delta["ru_utime"] + delta["ru_stime"],
            "cgroup_cpu_before": cpu_before, "cgroup_cpu_after": cpu_after, "cgroup_cpu_delta": cgroup_delta,
            "gc": recorder.interval(wall_start, wall_end), "gc_enabled": gc.isenabled(),
            "prediction_sha256": tensor_hash(prediction),
            "gpu_peak_allocated_including_snapshot": torch.cuda.max_memory_allocated()}, prediction


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--mode", choices=("timing",), default="timing")
    parser.add_argument("--cuda-profiler-api", action="store_true",
                        help="Capture from the first timed window through the last with CUDA profiler API and NVTX")
    parser.add_argument("--audit-work", action="store_true",
                        help="Perturbing diagnostic of actual masks/refresh work; exclude these windows from throughput conclusions")
    parser.add_argument("--variants", default="baseline,adaptive:current")
    parser.add_argument("--variant-env", action="append", default=[],
                        help='Additional/override variant, e.g. adaptive:test={"STRIDEKV_FLAG":"1"}')
    parser.add_argument("--reference", type=Path,
                        default=Path("results/adaptive_stability/reference.prefix.pt"))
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
    if min(args.rounds, args.batch_size, args.window_steps) < 1 or args.warmup_steps < 1:
        parser.error("rounds, B, window and warmup steps must be positive")
    if args.chunk_size != 8 or args.budget not in (1024, 2048) or not 0 <= args.corr <= 1:
        parser.error("Use supported budgets 1024/2048, chunk8 and corr in [0,1]")
    return args


def run(args):
    labels, definitions = variant_definitions(args)
    seed_everything(args.seed)
    torch.cuda.set_device(0)
    root = Path(__file__).resolve().parents[1]
    fingerprint = source_fingerprint()
    fingerprint[str(Path(__file__).resolve().relative_to(root))] = sha(__file__)
    audit_path = root / "benchmarks/adaptive_work_audit.py"
    if audit_path.exists():
        fingerprint[str(audit_path.relative_to(root))] = sha(audit_path)
    fingerprint.update({str(path.relative_to(root)): sha(path) for path in (root / "kernels").rglob("*")
                        if path.is_file() and path.suffix in (".h", ".hpp", ".cuh")})
    result = {"status": "running", "stage": "initialization", "args": vars(args),
        "valid_for_speed_conclusions": not args.audit_work and not args.cuda_profiler_api,
        "pid": os.getpid(), "started_at": time.time(), "source_sha256": fingerprint,
        "hardware": {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
                     "torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version,
                     "conda_prefix": sys.prefix, "cpu_affinity": sorted(os.sched_getaffinity(0)),
                     "cgroup_cpu_max": read_optional("/sys/fs/cgroup/cpu.max"),
                     "cgroup_memory_max": read_optional("/sys/fs/cgroup/memory.max"),
                     "cgroup_cpuset": read_optional("/sys/fs/cgroup/cpuset.cpus.effective")},
        "environment": {key: value for key, value in os.environ.items() if key.startswith("STRIDEKV_") or key in
                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
                         "CUDA_DEVICE_MAX_CONNECTIONS", "PYTORCH_CUDA_ALLOC_CONF")},
        "gc_initial": {"enabled": gc.isenabled(), "thresholds": list(gc.get_threshold()),
                       "callbacks": len(gc.callbacks)}, "variants": {}, "windows": [], "rounds": [],
        "notes": ["Each window restores identical prefill and replays the same prefix, not a growing 600-token generation.",
                  "Two variants use AB then BA; >=3 variants use cyclic positional rotations.",
                  "CUDA event span joins pending work on main before the endpoint; it includes stream waits and host submission gaps, not just GPU kernel busy time.",
                  "Wall-minus-CUDA span is not an attribution of all CPU overhead. CPU/rusage snapshots slightly bracket the timed interval.",
                  "cgroup cpu.stat includes other processes in the same cgroup; rusage is process-wide, including its threads.",
                  "GC observed time may overlap GPU execution; do not subtract it as counterfactual saved time.",
                  "GC stays enabled as configured. Graph setup, snapshot restore, and eight-token warmup are outside timed decode.",
                  "--audit-work retains diagnostic GPU clones on the real graph path and invalidates these timings for speed conclusions; profiling is likewise a separate diagnostic run.",
                  "The rounds share one process; they are repeated windows, not independent-process trials."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    save()
    snapshot, recorder, views, model = None, GCRecorder(args.cuda_profiler_api), {}, None
    profiler_started = False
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
        initial_logits = model.batch_prefill(prompts.to(model.device))[:, -1]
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
        result["local_initial_token_matches_reference"] = torch.equal(initial_logits.argmax(-1, keepdim=True), frozen[:, :1])
        valid = valid_prediction_mask(frozen, {model.tokenizer.eos_token_id,
                                               model.tokenizer.convert_tokens_to_ids("<|eot_id|>")})
        result["timed_active_fraction"] = valid[:, args.warmup_steps:].float().mean().item()
        result["valid_steps_before_eos"] = valid.sum(-1).cpu().tolist()
        # Fresh local baseline under the external teacher is the exact-reset
        # reference, avoiding cross-process prefill floating-point assumptions.
        predictions = []
        for step in range(steps):
            token = frozen[:, step:step + 1]
            predictions.append(model.inference(token, model.get_ctx(token))[:, -1].argmax(-1))
        complete_pending(base)
        torch.cuda.synchronize()
        baseline_predictions = torch.stack(predictions[args.warmup_steps:], dim=1)
        result["local_baseline_prediction_sha256"] = tensor_hash(baseline_predictions)
        result["stage"] = "construct_views"
        save()
        for label in labels:
            method = resolve_method("ShadowKV_CPU" if label == "baseline" else "ShadowKV_CPU_adaptive",
                                    **({} if label == "baseline" else {"corr": args.corr}))
            with environment(definitions[label]):
                cache = shared_prefill_view(base, method)
            views[label] = cache
            result["variants"][label] = cache_metadata(cache, definitions[label])
            if label == "adaptive:pooled" and getattr(cache, "runtime_pool_enabled", None) is not True:
                raise ValueError("Pooled variant was requested but cache.runtime_pool_enabled is not True")
            if label == "adaptive:current" and getattr(cache, "runtime_pool_enabled", False):
                raise ValueError("Current variant unexpectedly enabled the runtime pool")
        recorder.install()
        expected_hashes, expected_work_hashes = {}, {}
        for round_index in range(args.rounds):
            if len(labels) == 2:
                order = labels if round_index % 2 == 0 else list(reversed(labels))
            else:
                shift = round_index % len(labels)
                order = labels[shift:] + labels[:shift]
            record = {"round": round_index, "order": list(order), "windows": []}
            result["rounds"].append(record)
            for position, label in enumerate(order):
                result["stage"] = f"round:{round_index}:{label}"
                save()
                cache = views[label]
                bind_cache_view(model, cache)
                prepare_start = time.perf_counter()
                snapshot.restore(cache)
                for step in range(args.warmup_steps):
                    token = frozen[:, step:step + 1]
                    model.inference(token, model.get_ctx(token))[:, -1].argmax(-1)
                complete_pending(cache)
                torch.cuda.synchronize()
                preparation = time.perf_counter() - prepare_start
                before_graphs = graph_metadata(cache)
                torch.cuda.reset_peak_memory_stats()
                if args.cuda_profiler_api and not profiler_started:
                    torch.cuda.cudart().cudaProfilerStart()
                    profiler_started = True
                if args.cuda_profiler_api:
                    torch.cuda.nvtx.range_push(f"decode:round={round_index}:variant={label}")
                try:
                    audit_context = nullcontext(None)
                    if args.audit_work and getattr(cache, "adaptive_impl", None) == "device":
                        from benchmarks.adaptive_work_audit import WorkAudit
                        audit_context = WorkAudit(cache)
                    with audit_context as audit:
                        measured, actual = measure(model, cache, frozen, args, recorder, audit=audit)
                        if args.audit_work:
                            measured["work_audit"] = (audit.finish() if audit is not None else
                                {"status": "unsupported", "supported": False, "work_sha256": None,
                                 "reason": "WorkAudit captures adaptive device decisions; this variant has no device correction masks"})
                finally:
                    if args.cuda_profiler_api:
                        torch.cuda.nvtx.range_pop()
                measured.update(round=round_index, order_position=position, variant=label,
                                untimed_restore_and_warmup_seconds=preparation,
                                graphs_before=before_graphs, graphs_after=graph_metadata(cache))
                expected = expected_hashes.setdefault(label, measured["prediction_sha256"])
                measured["baseline_matches_fresh_local_replay"] = (
                    torch.equal(actual, baseline_predictions) if label == "baseline" else None)
                measured["predictions_repeat_after_exact_reset"] = measured["prediction_sha256"] == expected
                work_hash = measured.get("work_audit", {}).get("work_sha256")
                if work_hash is not None:
                    expected_work = expected_work_hashes.setdefault(label, work_hash)
                    measured["work_repeats_after_exact_reset"] = work_hash == expected_work
                result["windows"].append(measured)
                record["windows"].append(len(result["windows"]) - 1)
                save()
                if measured["baseline_matches_fresh_local_replay"] is False:
                    raise AssertionError("Restored baseline predictions differ from local fresh replay")
                if not measured["predictions_repeat_after_exact_reset"]:
                    raise AssertionError(f"{label} predictions differ after exact reset in round {round_index}")
                if measured.get("work_repeats_after_exact_reset") is False:
                    raise AssertionError(f"{label} actual refresh work differs after exact reset in round {round_index}")
            anchor = result["windows"][record["windows"][order.index(labels[0])]]
            record["speedup_over_first_variant"] = {
                result["windows"][index]["variant"]: result["windows"][index]["tokens_per_second"] / anchor["tokens_per_second"]
                for index in record["windows"]}
            if args.audit_work and {"adaptive:current", "adaptive:pooled"}.issubset(labels):
                current, pooled = (next(result["windows"][index]["work_audit"]["work_sha256"]
                    for index in record["windows"] if result["windows"][index]["variant"] == label)
                    for label in ("adaptive:current", "adaptive:pooled"))
                record["current_pooled_work_exact"] = current is not None and current == pooled
                if not record["current_pooled_work_exact"]:
                    raise AssertionError(f"Current versus pooled actual refresh work differs in round {round_index}")
        if profiler_started:
            torch.cuda.cudart().cudaProfilerStop()
            profiler_started = False
        result["summary"] = {}
        for label in labels:
            windows = [row for row in result["windows"] if row["variant"] == label]
            values = [row["tokens_per_second"] for row in windows]
            result["summary"][label] = {"windows": len(windows), "total_decode_seconds": sum(row["seconds"] for row in windows),
                "aggregate_tokens_per_second": args.batch_size * args.window_steps * len(windows) / sum(row["seconds"] for row in windows),
                "tokens_per_second_median": statistics.median(values), "tokens_per_second_min": min(values),
                "tokens_per_second_max": max(values), "prediction_sha256": expected_hashes[label],
                "work_sha256": expected_work_hashes.get(label),
                "graphs": graph_metadata(views[label])}
        result.update(status="completed", stage="completed", finished_at=time.time(),
                      all_variant_windows_repeatable=True)
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(), finished_at=time.time())
        raise
    finally:
        recorder.close()
        if profiler_started:
            try:
                torch.cuda.cudart().cudaProfilerStop()
            except BaseException as error:
                result["profiler_cleanup_error"] = repr(error)
        result["gc_final"] = {"enabled": gc.isenabled(), "thresholds": list(gc.get_threshold()),
                              "callbacks": len(gc.callbacks),
                              "owned_callback_removed": all(value is not recorder.callback for value in gc.callbacks)}
        try:
            if model is not None:
                for cache in views.values():
                    complete_pending(cache)
                torch.cuda.synchronize()
                for cache in views.values():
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
    print(json.dumps({"status": result["status"], "windows": len(result["windows"]),
                      "summary": result.get("summary"), "output": str(args.output)}, indent=2), flush=True)


if __name__ == "__main__":
    run(parse_args())
