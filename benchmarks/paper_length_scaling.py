"""Fixed-batch, fixed-budget decode profiling for the paper length sweep.

Run only on the CUDA host. This harness reuses the unchanged baseline, frozen
prefix, same-prefill numerical controls, and strict Nsight dependency analyzer.
It adds reversible NVTX scopes around the original Llama FFN operators. It
never replaces a model calculation or changes a cache policy.

Examples:
  python -m benchmarks.paper_length_scaling plan --output-root results/length
  python -m benchmarks.paper_length_scaling profile <observations_profile args>
  python -m benchmarks.paper_length_scaling analyze --database trace.sqlite \
      --profile trace.json --bare bare.json --output summary.json

Only the exclusive dependency path is additive. FFN means gate/up projection,
SwiGLU activation, and down projection; norms, residual adds, QKV and attention
output projections remain other model work. Loading includes K reconstruction,
cache maintenance, V loading, and generated-token KV appends. The named sparse
budget is not the complete attended set: its actual size is recorded.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def _validate_native_shape(budget, chunk_size):
    # kernels/gather_copy.cu dispatches reorder, K D2D, and V gather only
    # for these map sizes. Unsupported sizes silently launch no kernel.
    supported = (128, 256, 512, 1024)
    if chunk_size != 8 or budget % chunk_size or budget // chunk_size not in supported:
        raise ValueError("Original ShadowKV CPU profiling requires chunk_size=8 and "
                         f"budget/chunk_size in {supported}; got budget={budget}, "
                         f"chunk_size={chunk_size}. Unsupported native dispatch can "
                         "silently omit retrieval-cache updates and V loading.")


def _native_kernel_audit(connection, expected_count):
    # Exact CUDA function names come from kernels/map.cuh and copy.cuh,
    # launched by kernels/gather_copy.cu. Count GPU activities, not NVTX
    # wrappers or cudaFuncSetAttribute calls, which can exist without a launch.
    functions = dict(reorder="reorder_keys_and_mixed_offsets",
                     k_d2d="gather_copy_d2d", v_gather="gather_copy_var_midpoint_BP")
    connection.row_factory = sqlite3.Row
    columns = {row["name"] for row in connection.execute(
        "PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    if not {"start", "end", "demangledName", "shortName"}.issubset(columns):
        raise ValueError("Trace lacks the required Nsight GPU-kernel activity schema")
    strings = {row["id"]: row["value"] for row in connection.execute("SELECT * FROM StringIds")}
    counts = {key: 0 for key in functions}
    matched_names = {key: set() for key in functions}
    patterns = {key: re.compile(r"\b" + re.escape(name) + r"\b")
                for key, name in functions.items()}
    for row in connection.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        names = [strings.get(row[column], "") for column in ("demangledName", "shortName")]
        matched = [key for key, pattern in patterns.items()
                   if any(pattern.search(name) for name in names)]
        if len(matched) > 1:
            raise ValueError(f"Ambiguous native-kernel activity name: {names}")
        if matched:
            if row["end"] <= row["start"]:
                raise ValueError("Native GPU-kernel activity has no positive duration")
            key = matched[0]
            counts[key] += 1
            matched_names[key].add(names[0] or names[1])
    if any(count != expected_count for count in counts.values()):
        raise ValueError("Original baseline must actually launch each native refresh "
                         f"kernel once per measured layer-step; expected={expected_count}, "
                         f"observed={counts}, functions={functions}")
    return dict(passed=True, expected_per_kernel=expected_count, counts=counts,
                functions=functions,
                observed_demangled_names={key: sorted(names) for key, names in matched_names.items()})


def run_profile(argv):
    # Lazy imports keep plan generation and offline trace summaries CUDA-free.
    from benchmarks import observations_profile as profile

    # Apply this harness's default without changing the shared profile parser.
    # A later explicit user argument overrides the prepended default.
    args = profile.parse_args(["--sparse-budget", "1024", *argv])
    _validate_native_shape(args.sparse_budget, args.chunk_size)
    if args.method != "ShadowKV_CPU" or args.reference is None:
        raise ValueError("Length profiling requires the original baseline and a frozen prefix")
    if not args.no_observer and not args.nvtx:
        raise ValueError("Use --nvtx for phase attribution; CUDA-event brackets are not this protocol")
    if args.collect_telemetry:
        raise ValueError("Collect counters in a separate pass, outside the primary length trace")
    args.capture_local_wall_time = True
    from benchmarks.observations_profile_local_control import run
    from benchmarks.observation_trace import NVTXTrace
    metadata, observers = {}, []

    class FFNNVTXTrace(NVTXTrace):
        def __init__(self, *positional, **keywords):
            super().__init__(*positional, **keywords)
            observers.append(self)

        def attach_model_edges(self, model):
            import models.base as base
            import vllm

            labels = {}
            for layer in model.layers:
                for weight, label in (("gate_up_proj", "ffn_gate_up"),
                                      ("down_proj", "ffn_down"),
                                      ("wqkv", "qkv_projection"),
                                      ("wo", "attention_output_projection")):
                    if not hasattr(layer, weight):
                        raise TypeError("FFN attribution currently requires the Llama layer layout")
                    labels[id(getattr(layer, weight))] = label

            def linear_wrapper(original):
                def wrapped(*positional, **keywords):
                    weight = positional[1] if len(positional) > 1 else keywords["weight"]
                    label = labels.get(id(weight), "lm_head")
                    layer = -1 if label == "lm_head" else self.layer
                    with self.phase(label, layer):
                        return original(*positional, **keywords)
                return wrapped

            def regular(label, layer=-1):
                def wrapper(original):
                    def wrapped(*positional, **keywords):
                        index = self.layer if layer is None else layer
                        with self.phase(label, index):
                            return original(*positional, **keywords)
                    return wrapped
                return wrapper

            self._wrap(base.F, "linear", linear_wrapper)
            self._wrap(base.F, "embedding", regular("embedding"))
            self._wrap(base, "layer_norm", regular("final_norm"))
            self._wrap(vllm._custom_ops, "silu_and_mul", regular("ffn_activation", None))
            cache = self.cache
            metadata.update(
                ffn_definition="gate/up projection + SwiGLU activation + down projection",
                other_model_definition="QKV/output projections, norms, residual operations, embedding, lm_head and token processing",
                loading_definition="K reconstruction/cache maintenance + V loading + generated KV appends",
                weight_objects_classified=len(labels), layers=len(model.layers),
                sparse_budget=cache.sparse_budget,
                fixed_history_tokens=cache.sparse_end,
                cache_buffer_tokens=cache.k_cache_buffer.shape[-2],
                generated_slots=cache.k_cache_buffer.shape[-2] - cache.sparse_end,
                attended_tokens_first_measured=cache.sparse_end + args.warmup_steps + 1,
                attended_tokens_last_measured=cache.sparse_end + args.warmup_steps + args.profile_steps,
                local_prefill_tokens=cache.prefill_local,
                outlier_tokens=cache.outlier_chunk * cache.chunk_size,
                landmark_count=cache.k_landmark.shape[-2],
                attribution="NVTX scopes only; original operators and arguments unchanged")

    original = profile.NVTXTrace
    profile.NVTXTrace = FFNNVTXTrace
    try:
        run(args)
    finally:
        profile.NVTXTrace = original
        # Also restore partial attachments if a setup error preceded the old
        # harness's try/finally. Normal teardown leaves restore empty.
        for observer in observers:
            observer.detach()
    result = json.loads(args.output.read_text())
    result["length_scaling_audit"] = metadata
    result["length_scaling_harness_sha256"] = _digest(__file__)
    result["length_scaling_note"] = __doc__
    _write(args.output, result)


def run_analyze(argv):
    parser = argparse.ArgumentParser(description="Strict, exclusive retrieval/loading/attention/FFN attribution")
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--bare", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    capture = json.loads(args.profile.read_text())
    bare = json.loads(args.bare.read_text())
    local = capture.get("local_control", {})
    if capture.get("status") != "completed" or bare.get("status") != "completed":
        raise ValueError("Both capture and bare timing must be complete")
    if not local.get("reference_repeats_equal") or not local.get("profile_matches_both_local_controls"):
        raise ValueError("Same-prefill numerical controls did not pass")
    if not capture.get("pre_capture_device_synchronized"):
        raise ValueError("Full-device synchronization before capture is required")
    pa, ba = capture["args"], bare["args"]
    _validate_native_shape(pa["sparse_budget"], pa["chunk_size"])
    for left, right in (("batch_size", "batch_size"), ("prompt_length", "prompt_length"),
                        ("sparse_budget", "budget"), ("warmup_steps", "warmup_steps"),
                        ("profile_steps", "window_steps"), ("seed", "seed"),
                        ("rank", "rank"), ("chunk_size", "chunk_size"),
                        ("model_path", "model_path")):
        if pa[left] != ba[right]:
            raise ValueError(f"Bare/profile configuration mismatch: {left}")
    if capture["inputs"] != bare["inputs"]:
        raise ValueError("Bare/profile prompts differ")
    if (not local.get("teacher_tokens_sha256") or
            local["teacher_tokens_sha256"] != bare.get("frozen_prefix_sha256")):
        raise ValueError("Bare/profile input token prefixes differ")
    if not capture.get("length_scaling_audit", {}).get("ffn_definition"):
        raise ValueError("Capture lacks the new FFN scopes")
    passes = local.get("passes", [])
    if len(passes) != 2 or any(
            not isinstance(item.get("window_seconds"), (int, float))
            or not math.isfinite(item["window_seconds"]) or item["window_seconds"] <= 0
            or item.get("warmup_steps") != pa["warmup_steps"]
            or item.get("measured_steps") != pa["profile_steps"] for item in passes):
        raise ValueError("Two same-prefill reference timings with matching windows are required")
    local_reference_ms = [item["window_seconds"] * 1000 for item in passes]
    with sqlite3.connect(f"file:{args.database.resolve()}?mode=ro", uri=True) as connection:
        native_kernels = _native_kernel_audit(connection,
            pa["profile_steps"] * capture["length_scaling_audit"]["layers"])

    from benchmarks import nsys_compat
    from benchmarks import observations_nsys as nsys

    analysis_database, compat_receipt = nsys_compat.prepare_database(args.database)
    original = nsys.phase_category

    def category(phase):
        if phase.startswith("ffn_"):
            return "ffn"
        if phase == "cache_append":
            return "cache_append"
        return original(phase)

    nsys.phase_category = category
    try:
        trace = nsys.analyze(analysis_database, pre_capture_synchronized=True)
    finally:
        nsys.phase_category = original
    if trace["timestamp_consistency"] != "passed":
        raise ValueError("Trace timestamp validation failed")
    trace["length_scaling_harness_sha256"] = _digest(__file__)
    _write(args.output.with_suffix(".critical.json"), trace)
    coarse = dict(retrieval=0., loading=0., attention=0., ffn=0., other_model=0., residual=0.)
    phase_totals = trace["critical_path_ms"]
    for phase, duration in phase_totals.items():
        if phase == "selection":
            coarse["retrieval"] += duration
        elif phase in ("k_rebuild", "v_load", "cache_append"):
            coarse["loading"] += duration
        elif phase in ("attention", "ffn", "other_model"):
            coarse[phase] += duration
        else:
            coarse["residual"] += duration
    if abs(sum(coarse.values()) - trace["observed_span_ms"]) > 1e-5:
        raise AssertionError("Exclusive coarse categories do not recover observed span")
    windows = bare["results"]["baseline"]["windows"]
    bare_ms = bare["results"]["baseline"]["total_seconds"] * 1000 / len(windows)
    cross_process_equal = all(w["token_sha256"] == capture["token_sha256"] for w in windows)
    with sqlite3.connect(args.database) as connection:
        connection.row_factory = sqlite3.Row
        strings = {row["id"]:row["value"] for row in connection.execute("SELECT * FROM StringIds")}
        ffn_scopes = Counter()
        for row in connection.execute("SELECT * FROM NVTX_EVENTS"):
            row = dict(row)
            name = row.get("text") or strings.get(row.get("textId"), "")
            if name.startswith("obs:"):
                _, step, layer, kind, phase = name.split(":", 4)
                if phase.startswith("ffn_"):
                    if row.get("end") is None or row["end"] < row["start"]:
                        raise ValueError("Incomplete FFN NVTX range")
                    ffn_scopes[(int(step), int(layer), kind, phase)] += 1
    expected_ffn = Counter({(step, layer, "decode", phase): 1
        for step in range(pa["warmup_steps"], pa["warmup_steps"] + pa["profile_steps"])
        for layer in range(capture["length_scaling_audit"]["layers"])
        for phase in ("ffn_gate_up", "ffn_down", "ffn_activation")})
    if ffn_scopes != expected_ffn:
        raise ValueError("FFN scopes must occur exactly once per measured layer-step; "
                         f"missing={list((expected_ffn-ffn_scopes).items())[:8]}, "
                         f"extra={list((ffn_scopes-expected_ffn).items())[:8]}")
    result = dict(status="completed", length=pa["prompt_length"], batch=pa["batch_size"],
                  budget=pa["sparse_budget"], warmup_steps=pa["warmup_steps"],
                  measured_steps=pa["profile_steps"], profile_active_fraction=capture["profile_active_fraction"],
                  trace_span_ms=trace["observed_span_ms"], bare_window_ms=bare_ms,
                  profile_to_bare_ratio=capture["wall_seconds"] * 1000 / bare_ms,
                  local_reference_window_ms=local_reference_ms,
                  profile_to_local_reference_ratios=[capture["wall_seconds"] * 1000 / value
                                                    for value in local_reference_ms],
                  native_kernel_audit=native_kernels,
                  exclusive_phase_ms=phase_totals, exclusive_coarse_ms=coarse,
                  exclusive_coarse_ms_per_step={k:v / pa["profile_steps"] for k,v in coarse.items()},
                  exclusive_coarse_fraction={k:v / trace["observed_span_ms"] for k,v in coarse.items()},
                  kv_refresh_fraction=(coarse["retrieval"] + coarse["loading"]) / trace["observed_span_ms"],
                  same_prefill_controls_passed=True,
                  shared_input_prefix_sha256=local["teacher_tokens_sha256"],
                  ffn_scope_counts=dict(Counter(phase for (_, _, _, phase) in ffn_scopes)),
                  cross_process_bare_tokens_equal=cross_process_equal,
                  cross_process_reference_differences=local["passes"][0]["teacher_differences"],
                  cache=capture["length_scaling_audit"], inputs=capture["inputs"],
                  hardware=capture["hardware"],
                  sources={str(path):_digest(path) for path in (args.profile, args.bare)},
                  database_sha256=trace["database_sha256"],
                  trace_database_compatibility=compat_receipt,
                  analysis_source_sha256=trace["analysis_source_sha256"],
                  harness_sha256=_digest(__file__),
                  note="Exclusive categories include GPU work, host APIs, and between-API host intervals attributed to the next API's NVTX phase. Phase totals are not pure GPU arithmetic time. Unknown launch/scheduling gaps and unscoped work remain residual. Raw GPU activity and wait bounds are not added. Lengths use separately generated complete task prompts. Profile/bare ratios compare separate processes with different prefill and warmup histories. Local reference ratios share the same prefill and measured prefix, but references precede capture and run inside the Nsight-launched process; they do not isolate pure instrumentation overhead or prove low perturbation. These single-run profiles diagnose workload scaling; profile times are not production throughput measurements.")
    result.update({name + "_ms": value for name, value in coarse.items()})
    result.update(total_ms=trace["observed_span_ms"], decode_steps=pa["profile_steps"])
    _write(args.output, result)
    print(json.dumps(result, indent=2))


def run_export(argv):
    parser = argparse.ArgumentParser(description="Export with Nsight's bundled C++ runtime")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--nsys", required=True)
    parser.add_argument("--importer", required=True)
    args = parser.parse_args(argv)
    env = dict(os.environ)
    # The fresh host's Python environment predates the Nsight importer. Let
    # NVIDIA's official package resolve its own bundled runtime for offline
    # conversion; these changes do not affect the inference subprocess.
    for name in ("LD_PRELOAD", "LD_LIBRARY_PATH"):
        env.pop(name, None)
    report = args.source.with_suffix(".nsys-rep")
    if not report.exists():
        raw = args.source.with_suffix(".qdstrm")
        if not raw.exists():
            raise FileNotFoundError("Neither a report nor a raw capture exists")
        subprocess.run([args.importer, "-i", str(raw), "-o", str(report)],
                       env=env, check=True)
    database = args.source.with_suffix(".sqlite")
    if database.exists():
        raise FileExistsError("Preserve the existing exported trace")
    subprocess.run([args.nsys, "export", "--type", "sqlite", "--output",
                    str(database), str(report)], env=env, check=True)
    print(json.dumps(dict(database=str(database), report=str(report))))


def run_plan(argv):
    parser = argparse.ArgumentParser(description="Write commands; execute them only on the CUDA host")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--lengths", default="10240,15360,30720,61440")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--profile-steps", type=int, default=50)
    parser.add_argument("--task", default="qa_2")
    parser.add_argument("--response-style", choices=("original", "explanatory"), default="explanatory")
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--data-root", default="data/ruler/data")
    parser.add_argument("--model-path", default="weights/Llama-3-8B-Instruct-Gradient-1048k")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--nsys", default=os.environ.get("STRIDEKV_NSYS", "nsys"))
    parser.add_argument("--importer", default=os.environ.get("STRIDEKV_NSYS_IMPORTER", "QdstrmImporter"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    _validate_native_shape(args.budget, args.chunk_size)
    lengths = [int(v) for v in args.lengths.split(",")]
    if len(set(lengths)) != len(lengths) or any(v < 8192 for v in lengths):
        raise ValueError("Use unique complete long-context lengths >= 8192")
    if args.batch_size < 1 or args.budget < 1 or args.profile_steps < 1 or args.warmup_steps < 0:
        raise ValueError("Invalid run shape")
    random.Random(args.seed).shuffle(lengths)
    jobs = []
    for length in lengths:
        stem = args.output_root / f"l{length}_b{args.batch_size}_p{args.budget}"
        bare = stem.with_name(stem.name + "_bare.json")
        capture = stem.with_name(stem.name + "_capture")
        common = ["--batch-size", str(args.batch_size), "--prompt-length", str(length),
                  "--source-length", str(length - 256), "--sample-offset", str(args.sample_offset),
                  "--task", args.task, "--response-style", args.response_style,
                  "--data-root", args.data_root, "--model-path", args.model_path,
                  "--warmup-steps", str(args.warmup_steps), "--seed", str(args.seed),
                  "--chunk-size", str(args.chunk_size)]
        bare_cmd = [args.python, "-m", "benchmarks.observations_point", *common,
                    "--policies", "baseline", "--budget", str(args.budget), "--windows", "1",
                    "--window-steps", str(args.profile_steps), "--output", str(bare)]
        capture_cmd = [args.nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                       "--cuda-event-trace=false", "--capture-range=cudaProfilerApi",
                       "--capture-range-end=stop", "-o", str(capture), args.python,
                       "-m", "benchmarks.paper_length_scaling", "profile", *common,
                       "--method", "ShadowKV_CPU", "--sparse-budget", str(args.budget),
                       "--profile-steps", str(args.profile_steps), "--nvtx", "--cuda-profiler-api",
                       "--reference", str(bare.with_suffix(".prefix.pt")),
                       "--output", str(capture.with_suffix(".json"))]
        export_cmd = [args.python, "-m", "benchmarks.paper_length_scaling", "export",
                      "--source", str(capture), "--nsys", args.nsys,
                      "--importer", args.importer]
        analyze_cmd = [args.python, "-m", "benchmarks.paper_length_scaling", "analyze",
                       "--database", str(capture.with_suffix(".sqlite")),
                       "--profile", str(capture.with_suffix(".json")), "--bare", str(bare),
                       "--output", str(stem.with_name(stem.name + "_summary.json"))]
        jobs.append(dict(length=length, commands=[bare_cmd, capture_cmd, export_cmd, analyze_cmd]))
    plan = dict(args=vars(args), point_order=lengths, jobs=jobs,
                harness_sha256=_digest(__file__),
                prerequisites="Pinned Llama model; QA2 source profiles L-256 with at least offset+B distinct complete records; working baseline and Nsight with eventSyncId export support.",
                validation="Single-run bare control plus timed windows from two existing same-prefill reference replays outside capture. Strict timestamps, all FFN scopes, actual native reorder/K-copy/V-gather launches once per layer-step, and exact additive conservation required. Timing ratios are descriptive and do not establish low perturbation. Keep failures and all residuals.",
                note="Commands are argument arrays, not shell text. Execute each list sequentially on the remote host. One fixed B/budget across lengths; generate a separate plan for a different B/budget. Native profiler export may require its matching importer and C++ runtime.")
    destination = args.output_root / "plan.json"
    if destination.exists():
        raise FileExistsError("Preserve earlier plans; choose a fresh output root")
    _write(destination, plan)
    print(json.dumps(dict(plan=str(destination), points=len(jobs), command_groups=len(jobs) * 4)))


def run_aggregate(argv):
    parser = argparse.ArgumentParser(description="Checkpoint every completed length without inventing pending results")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text())
    records, pending = [], []
    fields = ("length", "batch", "budget", "decode_steps", "retrieval_ms", "loading_ms",
              "attention_ms", "ffn_ms", "other_model_ms", "residual_ms", "total_ms",
              "kv_refresh_fraction", "bare_window_ms", "profile_to_bare_ratio",
              "profile_active_fraction", "cross_process_bare_tokens_equal")
    for job in plan["jobs"]:
        command = job["commands"][-1]
        source = Path(command[command.index("--output") + 1])
        if not source.exists():
            pending.append(dict(length=job["length"], source=str(source), status="pending"))
            continue
        result = json.loads(source.read_text())
        if result.get("status") != "completed" or not result.get("same_prefill_controls_passed"):
            pending.append(dict(length=job["length"], source=str(source), status=result.get("status")))
            continue
        if (result["length"] != job["length"] or result["batch"] != plan["args"]["batch_size"]
                or result["budget"] != plan["args"]["budget"]):
            raise ValueError("Summary configuration differs from the planned sweep")
        row = {name:result[name] for name in fields}
        row.update(source=str(source), source_sha256=_digest(source))
        records.append(row)
    records.sort(key=lambda row: row["length"])
    _write(args.output, dict(status="completed" if not pending else "partial", records=records,
                            pending=pending, expected_points=len(plan["jobs"]),
                            plan_sha256=_digest(args.plan), harness_sha256=_digest(__file__),
                            units="milliseconds summed over decode_steps; divide by decode_steps for per-step latency"))
    destination = args.output.with_suffix(".csv")
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fields, "source", "source_sha256"])
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(dict(completed=len(records), pending=len(pending), output=str(args.output))))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("profile", "analyze", "plan", "aggregate", "export"):
        raise SystemExit("usage: paper_length_scaling {plan|profile|analyze|aggregate|export} [arguments]")
    {"profile":run_profile, "analyze":run_analyze, "plan":run_plan,
     "aggregate":run_aggregate, "export":run_export}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
