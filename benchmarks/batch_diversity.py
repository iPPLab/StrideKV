"""Fixed-B correction/timing comparison for replicated and distinct requests.

Run only on the remote CUDA host. Generate an immutable 32-request teacher with
benchmarks.observations_point (baseline, one window) before invoking this runner.
D unique consecutive population members are each repeated B/D times; all 32/D
physical groups together represent every population member equally. Bare timing
and correction-mask recording are separate replays of the same exact snapshot.
"""

import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import statistics
import sys
import time
import traceback

import torch

from benchmarks.adaptive_correction_matched import aggregate_groups, population_identity, write_json
from benchmarks.adaptive_correction_probability import (
    CorrectionRecorder, RUNTIME, graph_replay_validation, prepare, replay, summarize)
from benchmarks.adaptive_stability import (
    GCRecorder, cache_metadata, complete_pending, environment, graph_metadata,
    measure, read_optional, sha)
from benchmarks.common import seed_everything
from benchmarks.observations_point import PrefillSnapshot, validate_timing_reference
from benchmarks.observations_run import load_prompts, source_fingerprint, tensor_hash, valid_prediction_mask
from models.methods import resolve_method
from models.shadow_observations import bind_cache_view, shared_prefill_view


DEPENDENCIES = {
    "benchmarks/batch_diversity.py", "benchmarks/batch_diversity_prefill.py", "benchmarks/adaptive_correction_matched.py",
    "benchmarks/adaptive_correction_probability.py", "benchmarks/adaptive_stability.py",
    "benchmarks/observations_point.py", "benchmarks/observations_run.py", "benchmarks/common.py",
}
TEACHER_DEPENDENCIES = {
    "benchmarks/observations_point.py", "benchmarks/observations_run.py", "benchmarks/common.py",
}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str,
                                     separators=(",", ":")).encode()).hexdigest()


def runtime_fingerprint():
    root = Path(__file__).resolve().parents[1]
    fingerprint = {name: digest for name, digest in source_fingerprint().items()
                   if name.startswith(("models/", "kernels/")) or name in DEPENDENCIES}
    fingerprint.update({str(path.relative_to(root)): sha(path)
        for path in (root / "kernels").rglob("*")
        if path.is_file() and path.suffix in (".h", ".hpp", ".cuh")})
    return fingerprint


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--diversity", type=int, choices=(1, 2, 4, 8, 16, 32), required=True)
    parser.add_argument("--batch-size", type=int, choices=(32,), default=32)
    parser.add_argument("--population-size", type=int, choices=(32,), default=32)
    parser.add_argument("--group-index", type=int)
    parser.add_argument("--group-indices", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--prefill-mode", choices=("bank", "fresh"), default="bank")
    parser.add_argument("--followup-diversity", type=int, choices=(1, 2, 4, 8, 16, 32),
                        help="Run a second complete condition in the same process and with the same immutable prefill bank")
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
    parser.add_argument("--sample-offset", type=int, choices=(0,), default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.group_index is not None and args.group_indices is not None:
        parser.error("Use --group-index or --group-indices, not both")
    selected = ([args.group_index] if args.group_index is not None else args.group_indices)
    selected = list(range(args.population_size // args.diversity)) if selected is None else selected
    if len(selected) != len(set(selected)) or any(not 0 <= i < 32 // args.diversity for i in selected):
        parser.error("Group indices must be distinct and in [0,32/D)")
    if args.rounds < 1 or args.warmup_steps < 2 or args.window_steps < 1:
        parser.error("Require positive rounds/window and at least two warmup steps")
    if args.chunk_size != 8 or args.budget not in (1024, 2048) or not 0 <= args.corr <= 1:
        parser.error("Use budget1024/2048, chunk8 and corr in [0,1]")
    args.selected_groups = selected
    if args.followup_diversity is not None:
        if args.prefill_mode != "bank" or args.followup_diversity == args.diversity:
            parser.error("A followup condition requires bank mode and a different diversity")
        if args.group_index is not None or args.group_indices is not None:
            parser.error("A shared-bank campaign runs all groups; omit group selectors")
        if args.output == args.output.with_name(f"D{args.followup_diversity}.json"):
            parser.error("Primary output would collide with the followup output filename")
    # Required flags for the reused bare measure helper; diagnostics never run
    # inside its timing loop.
    args.audit_work = False
    args.cuda_profiler_api = False
    return args


def load_master(args, inputs):
    reference = torch.load(args.reference, map_location="cpu")
    steps = args.warmup_steps + args.window_steps
    validate_timing_reference(reference, inputs, args, steps)
    if reference["tokens"].dtype != torch.long:
        raise ValueError("Master tokens must be int64")
    if not args.reference.name.endswith(".prefix.pt"):
        raise ValueError("Master must be an observations_point .prefix.pt artifact")
    companion = args.reference.with_name(args.reference.name.removesuffix(".prefix.pt") + ".json")
    provenance = json.loads(companion.read_text())
    if provenance.get("status") != "completed" or provenance.get("stage") != "completed":
        raise ValueError("Master companion must be completed")
    if provenance.get("inputs") != inputs or provenance.get("frozen_prefix_sha256") != tensor_hash(reference["tokens"]):
        raise ValueError("Master companion/input/token identity mismatch")
    for name in ("batch_size", "sample_offset", "prompt_length", "source_length", "budget", "rank",
                 "chunk_size", "model_path", "seed", "task", "response_style", "data_root",
                 "warmup_steps", "window_steps"):
        if reference["args"].get(name) != getattr(args, name) or provenance.get("args", {}).get(name) != getattr(args, name):
            raise ValueError(f"Master configuration mismatch: {name}")
    if provenance["args"].get("policies") != "baseline" or provenance["args"].get("windows") != 1:
        raise ValueError("Master must use baseline and one window")
    current, previous = source_fingerprint(), provenance.get("source_sha256", {})
    protected = lambda name: name.startswith(("models/", "kernels/")) or name in TEACHER_DEPENDENCIES
    expected = {name for name in current if protected(name)}
    if not expected or any(previous.get(name) != current[name] for name in expected):
        changed = sorted(name for name in expected if previous.get(name) != current[name])
        raise ValueError(f"Master model/kernel/teacher-dependency source drift: {changed}")
    if any(protected(name) and name not in current for name in previous):
        raise ValueError("A master model/kernel/teacher dependency was removed")
    ignored_changes = {name: {"master_sha256": previous.get(name), "current_sha256": current.get(name)}
        for name in sorted(set(previous) | set(current))
        if previous.get(name) != current.get(name) and not protected(name)}
    return reference, {"path": str(args.reference), "sha256": sha(args.reference),
        "companion_path": str(companion), "companion_sha256": sha(companion),
        "master_prefix_sha256": tensor_hash(reference["tokens"]), "master_batch_size": 32,
        "validated_all_prompt_metadata": True, "validated_companion_and_tensor_identity": True,
        "source_validation_scope": "All models/*.py, kernels/*.py/*.cu and exact teacher benchmark dependencies",
        "non_teacher_benchmark_changes": ignored_changes,
        "source_validation_note": "Non-teacher benchmark changes are listed explicitly; model/kernel or teacher dependency drift is rejected."}


def group_indices(diversity, group_index, batch_size=32):
    unique = list(range(group_index * diversity, (group_index + 1) * diversity))
    return unique, [index for index in unique for _ in range(batch_size // diversity)]


def storage_validation(cache):
    result = {}
    for name in ("v_cache_cpu", "k_cache_buffer", "v_cache_buffer"):
        tensor = getattr(cache, name)
        # These canonical caches are [layer, batch, ...]. Each physical request
        # must occupy a disjoint memory region even for identical prompt rows.
        request = tensor[0, 0]
        request_span = 1 + sum((size - 1) * stride for size, stride in zip(request.shape, request.stride()))
        disjoint = tensor.shape[1] == 32 and tensor.stride(1) >= request_span
        if not disjoint:
            raise AssertionError(f"Physical request cache regions overlap: {name}")
        result[name] = {"shape": list(tensor.shape), "stride": list(tensor.stride()),
            "request_storage_span_elements": request_span, "distinct_physical_request_regions": True}
    return result


def prepare_window(model, cache, frozen, snapshot, args, adaptive):
    bind_cache_view(model, cache)
    if adaptive:
        prepare(model, cache, frozen, snapshot, args)
    else:
        snapshot.restore(cache)
        for step in range(args.warmup_steps):
            token = frozen[:, step:step + 1]
            model.inference(token, model.get_ctx(token))[:, -1].argmax(-1)
        complete_pending(cache)
        torch.cuda.synchronize(model.device)


def timing_summary(windows, batch, steps):
    result = {}
    for variant in ("baseline", "adaptive"):
        rows = [row for row in windows if row["variant"] == variant]
        seconds = sum(row["seconds"] for row in rows)
        values = [row["tokens_per_second"] for row in rows]
        result[variant] = {"windows": len(rows), "total_decode_seconds": seconds,
            "total_tokens": batch * steps * len(rows),
            "aggregate_tokens_per_second": batch * steps * len(rows) / seconds,
            "tokens_per_second_median": statistics.median(values),
            "tokens_per_second_min": min(values), "tokens_per_second_max": max(values)}
    result["speedup"] = result["baseline"]["total_decode_seconds"] / result["adaptive"]["total_decode_seconds"]
    result["gain_percent"] = 100 * (result["speedup"] - 1)
    return result


def duplicate_agreement(records, diversity, batch=32):
    repeats = batch // diversity
    request_disagreements = head_disagreements = 0
    for row in records["rows"]:
        for offset in range(0, batch, repeats):
            req = row["request_mask"][offset:offset + repeats]
            heads = row["kv_head_mask"][offset:offset + repeats]
            request_disagreements += any(value != req[0] for value in req[1:])
            head_disagreements += any(value != heads[0] for value in heads[1:])
    return {"unique_request_site_groups": len(records["rows"]) * diversity,
        "replica_groups_with_request_mask_disagreement": request_disagreements,
        "replica_groups_with_kv_head_mask_disagreement": head_disagreements,
        "replicas_per_unique_request": repeats}


def compact_group(result, path):
    keys = ("status", "group_index", "unique_population_indices", "global_sample_indices",
            "population_identity", "summary", "timing_summary", "validation", "runtime",
            "sampled_active_fraction", "frozen_prefix_sha256", "replica_agreement")
    return {**{name: result[name] for name in keys},
        "prefill_bank": result.get("prefill_bank"), "path": str(path), "sha256": sha(path)}


def run_group(model, base, prompts, master, inputs, identities, args, group_index,
              reference_info, fingerprint, configuration_sha256, hardware, prefill_bank=None):
    unique, indices = group_indices(args.diversity, group_index)
    path = args.output.with_suffix(".groups") / f"g{group_index:03d}.json"
    frozen_cpu = master["tokens"][indices].contiguous()
    result = {"format_version": 1, "status": "running", "stage": "prefill", "args": vars(args),
        "group_index": group_index, "unique_population_indices": unique,
        "global_sample_indices": indices, "population_identity": [identities[i] for i in indices],
        "inputs": {**inputs, "records": [inputs["records"][i] for i in indices]},
        "source_sha256": fingerprint, "configuration_sha256": configuration_sha256,
        "reference": reference_info, "hardware": hardware, "pid": os.getpid(),
        "started_at": time.time(), "frozen_prefix_sha256": tensor_hash(frozen_cpu), "windows": [],
        "notes": ["Every request owns separate physical KV storage; duplication does not enable prefix-cache sharing.",
                  "Bank mode restores rows of one immutable original B32 prefill; fresh mode independently recomputes each group prefill.",
                  "Bare AB/BA wall timings and recorded correction masks come from separate exact-reset replays.",
                  "CUDA joined span is a whole-window span; it is not correction waiting time or GPU busy time.",
                  "Timing windows share one process; they are not independent-process repetitions."]}
    write_json(path, result)
    snapshot = adaptive = None
    gc_recorder = GCRecorder()
    try:
        seed_everything(args.seed)
        bind_cache_view(model, base)
        prefill_start = time.perf_counter()
        if prefill_bank is None:
            initial = model.batch_prefill(prompts[indices].contiguous().to(model.device))[:, -1].argmax(-1, keepdim=True)
            base.H2D()
        else:
            initial = prefill_bank.restore(indices)
            result["prefill_bank"] = copy.deepcopy(prefill_bank.metadata)
        if base.prefilled_batch != args.batch_size or base.kv_offset != args.prompt_length:
            raise AssertionError("Fresh prefill did not finish every request")
        torch.cuda.synchronize(model.device)
        result["prefill_or_bank_restore_seconds"] = time.perf_counter() - prefill_start
        steps = args.warmup_steps + args.window_steps
        if steps > base.k_cache_buffer.shape[-2] - base.sparse_end:
            raise ValueError("Decode exceeds generated KV capacity")
        result["physical_cache_storage"] = storage_validation(base)
        snapshot = PrefillSnapshot(base, path.with_suffix(".snapshot"))
        result["snapshot"] = {"storage": snapshot.storage, "bytes": snapshot.bytes}
        frozen = frozen_cpu.to(model.device)
        result["local_initial_token_matches_reference"] = torch.equal(initial, frozen[:, :1])
        valid = valid_prediction_mask(frozen, {model.tokenizer.eos_token_id,
            model.tokenizer.convert_tokens_to_ids("<|eot_id|>")}).cpu()
        sampled_valid = valid[:, args.warmup_steps:]
        if tuple(sampled_valid.shape) != (args.batch_size, args.window_steps):
            raise AssertionError("Prefix sample validity shape mismatch")
        result["sampled_active_fraction"] = sampled_valid.float().mean().item()
        result["valid_steps_before_eos"] = valid.sum(-1).tolist()
        with environment(RUNTIME):
            adaptive = shared_prefill_view(base, resolve_method("ShadowKV_CPU_adaptive", corr=args.corr))
        result["runtime"] = cache_metadata(adaptive, RUNTIME)
        expected_hashes = {}
        gc_recorder.install()
        for round_index in range(args.rounds):
            order = ("baseline", "adaptive") if round_index % 2 == 0 else ("adaptive", "baseline")
            for position, label in enumerate(order):
                cache = base if label == "baseline" else adaptive
                result["stage"] = f"timing:{round_index}:{label}"
                write_json(path, result)
                prepare_window(model, cache, frozen, snapshot, args, label == "adaptive")
                before = graph_metadata(cache)
                torch.cuda.reset_peak_memory_stats()
                measured, predictions = measure(model, cache, frozen, args, gc_recorder)
                after = graph_metadata(cache)
                expected = expected_hashes.setdefault(label, measured["prediction_sha256"])
                measured.update(variant=label, round=round_index, order_position=position,
                    predictions_repeat_after_exact_reset=measured["prediction_sha256"] == expected,
                    graphs_before=before, graphs_after=after)
                if label == "baseline":
                    teacher_next = frozen[:, args.warmup_steps + 1:
                        args.warmup_steps + args.window_steps + 1]
                    teacher_equal = predictions == teacher_next
                    measured["teacher_top1_agreement"] = float(teacher_equal.float().mean().item())
                    measured["teacher_top1_disagreements"] = int((~teacher_equal).sum().item())
                if label == "adaptive":
                    measured["graph_validation"] = graph_replay_validation(before, after,
                        args.window_steps * cache.num_layers)
                if not measured["predictions_repeat_after_exact_reset"]:
                    raise AssertionError(f"{label} reset replay changed predictions")
                result["windows"].append(measured)
                write_json(path, result)
        gc_recorder.close()
        result["timing_summary"] = timing_summary(result["windows"], args.batch_size, args.window_steps)
        result["stage"] = "correction_mask_replay"
        write_json(path, result)
        prepare_window(model, adaptive, frozen, snapshot, args, True)
        before = graph_metadata(adaptive)
        with CorrectionRecorder(adaptive, args, sampled_valid) as recorder:
            sampled_predictions = replay(model, adaptive, frozen, args, recorder)
            result["correction_records"] = recorder.finish()
        after = graph_metadata(adaptive)
        result["sampled_graphs"] = {"before": before, "after": after,
            "validation": graph_replay_validation(before, after, args.window_steps * adaptive.num_layers)}
        sampled_hash = tensor_hash(sampled_predictions)
        if sampled_hash != expected_hashes["adaptive"]:
            raise AssertionError("Correction recording changed argmax predictions versus bare replay")
        result["validation"] = {"argmax_equal": True,
            "sampled_prediction_sha256": sampled_hash,
            "bare_prediction_sha256": expected_hashes,
            "all_bare_windows_repeatable": True, "full_logits_compared": False,
            "is_accuracy_evaluation": False, "observer_remained_none": adaptive.observer is None,
            "original_device_check_restored": adaptive._device_check is recorder.original}
        result["summary"] = summarize(result["correction_records"], args.batch_size)
        result["replica_agreement"] = duplicate_agreement(result["correction_records"], args.diversity)
        result.update(status="completed", stage="completed", finished_at=time.time())
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(), finished_at=time.time())
        raise
    finally:
        gc_recorder.close()
        try:
            if adaptive is not None:
                complete_pending(adaptive)
            torch.cuda.synchronize(model.device)
            if adaptive is not None:
                for name in ("_selection_graphs", "_refresh_graphs"):
                    graph = getattr(adaptive, name, None)
                    if graph is not None:
                        graph.close()
                        setattr(adaptive, name, None)
            if snapshot is not None:
                snapshot.close()
            bind_cache_view(model, base)
        except BaseException as error:
            result.update(status="failed", cleanup_error=repr(error))
            raise
        finally:
            write_json(path, result)
    return compact_group(result, path)


def aggregate_timing(groups, batch, steps):
    # Each group has identical physical work and equal replication multiplicity.
    result = {}
    for label in ("baseline", "adaptive"):
        rows = [group["timing_summary"][label] for group in groups]
        seconds = sum(row["total_decode_seconds"] for row in rows)
        windows = sum(row["windows"] for row in rows)
        result[label] = {"windows": windows, "total_decode_seconds": seconds,
            "total_tokens": batch * steps * windows,
            "aggregate_tokens_per_second": batch * steps * windows / seconds}
    result["speedup"] = result["baseline"]["total_decode_seconds"] / result["adaptive"]["total_decode_seconds"]
    result["gain_percent"] = 100 * (result["speedup"] - 1)
    return result


def run(args, shared_session=None):
    owns_session = shared_session is None
    session = {} if owns_session else shared_session
    seed_everything(args.seed)
    torch.cuda.set_device(0)
    if not args.resume and (args.output.exists() or args.output.with_suffix(".groups").exists()):
        raise FileExistsError("Use a new output path or --resume; existing results are never silently overwritten")
    fingerprint = runtime_fingerprint()
    configuration = {name: value for name, value in vars(args).items()
        if name not in ("output", "reference", "resume", "group_index", "group_indices", "selected_groups", "followup_diversity")}
    configuration_sha256 = canonical_hash(configuration)
    hardware = {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version,
        "conda_prefix": sys.prefix, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cgroup_cpu_max": read_optional("/sys/fs/cgroup/cpu.max"),
        "cgroup_memory_max": read_optional("/sys/fs/cgroup/memory.max")}
    result = {"format_version": 1, "status": "running", "stage": "initialization", "args": vars(args),
        "source_sha256": fingerprint, "configuration_sha256": configuration_sha256,
        "hardware": hardware, "started_at": time.time(), "pid": os.getpid(), "groups": [],
        "environment": {key: value for key, value in os.environ.items() if key.startswith("STRIDEKV_")
            or key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
                       "CUDA_DEVICE_MAX_CONNECTIONS", "PYTORCH_CUDA_ALLOC_CONF")},
        "protocol": {"batch_size": args.batch_size, "diversity": args.diversity,
            "population_size": args.population_size, "expected_groups": 32 // args.diversity,
            "replicas_per_unique_request": 32 // args.diversity,
            "population_weighting": "All 32 prompts equally represented only after all groups complete",
            "correction_samples_per_group": 1,
            "bare_windows_per_policy_per_group": args.rounds,
            "timing_and_mask_replays_separate": True,
            "teacher": "Immutable B32 baseline prefixes, indexed identically to input prompts",
            "critical_path_correction_wait_measured": False,
            "same_process_shared_prefill_campaign": not owns_session}}
    model = base = prefill_bank = None
    try:
        from models import choose_model_class
        steps = args.warmup_steps + args.window_steps
        common_configuration = {name: value for name, value in configuration.items() if name != "diversity"}
        if "model" not in session:
            model = choose_model_class("gradient_llama3")(
                model_name=args.model_path, model_key="gradient_llama3", device="cuda:0", batch_size=args.batch_size,
                max_length=args.prompt_length + steps + 8, method="ShadowKV_CPU", sparse_budget=args.budget,
                rank=args.rank, chunk_size=args.chunk_size)
            base = model.kv_cache
            session.update(model=model, base=base, common_configuration=common_configuration,
                           source_sha256=fingerprint, hardware=hardware, model_loads=1, distinct_prefills=0)
            prompts, inputs = load_prompts(model.tokenizer, args.data_root, args.task,
                args.source_length, args.prompt_length, args.population_size, args.sample_offset,
                response_style=args.response_style)
            master, reference_info = load_master(args, inputs)
            identities = population_identity(inputs, master["tokens"], steps)
            session.update(prompts=prompts, inputs=inputs, master=master,
                           reference_info=reference_info, identities=identities)
        else:
            if (session["common_configuration"] != common_configuration
                    or session["source_sha256"] != fingerprint or session["hardware"] != hardware):
                raise ValueError("Shared campaign changed runtime or a non-composition configuration")
            model, base = session["model"], session["base"]
            prompts, inputs = session["prompts"], session["inputs"]
            master, reference_info, identities = session["master"], session["reference_info"], session["identities"]
            if sha(args.reference) != reference_info["sha256"]:
                raise ValueError("Shared campaign teacher artifact changed")
            prefill_bank = session.get("prefill_bank")
        result.update(inputs=inputs, reference=reference_info, population_identity=identities,
            master_prefix_sha256=reference_info["master_prefix_sha256"])
        # Validate every existing completed group before accepting any of it;
        # source/config/reference changes need a separate experiment directory.
        completed = {}
        group_root = args.output.with_suffix(".groups")
        for path in sorted(group_root.glob("g*.json")):
            if not re.fullmatch(r"g[0-9]{3}\.json", path.name):
                continue
            old = json.loads(path.read_text())
            if old.get("configuration_sha256") != configuration_sha256 or old.get("source_sha256") != fingerprint:
                raise ValueError(f"Cannot resume source/configuration mismatch: {path}")
            if old.get("reference") != reference_info or old.get("hardware") != hardware:
                raise ValueError(f"Cannot pool different teacher/runtime/hardware: {path}")
            unique, indices = group_indices(args.diversity, old["group_index"])
            if old.get("global_sample_indices") != indices or old.get("unique_population_indices") != unique:
                raise ValueError(f"Cannot resume changed group identity: {path}")
            if old.get("frozen_prefix_sha256") != tensor_hash(master["tokens"][indices]):
                raise ValueError(f"Cannot resume changed group prefix: {path}")
            if old["status"] == "completed":
                completed[old["group_index"]] = compact_group(old, path)
            else:
                # Keep incomplete attempts as audit artifacts before retrying.
                path.rename(path.with_name(path.stem + f".failed-{time.time_ns()}.json"))
        result["groups"] = [completed[index] for index in sorted(completed)]
        if completed and args.prefill_mode == "bank":
            result["prefill_bank"] = result["groups"][0]["prefill_bank"]
            recorded_sha = result["prefill_bank"]["sha256"]
            if session.setdefault("expected_bank_sha256", recorded_sha) != recorded_sha:
                raise ValueError("Completed campaign conditions used different prefill banks")
        write_json(args.output, result)
        if args.prefill_mode == "bank" and any(index not in completed for index in args.selected_groups):
            from benchmarks.batch_diversity_prefill import PrefillBank
            result["stage"] = "prefill_bank"
            write_json(args.output, result)
            if prefill_bank is None:
                prefill_bank = PrefillBank(model, base, prompts, args.output.with_suffix(".prefill_bank"))
                session["prefill_bank"] = prefill_bank
                session["distinct_prefills"] += 1
            expected_bank = session.setdefault("expected_bank_sha256", prefill_bank.metadata["sha256"])
            if prefill_bank.metadata["sha256"] != expected_bank:
                raise ValueError("A campaign condition would use a different prefill bank")
            result["prefill_bank"] = copy.deepcopy(prefill_bank.metadata)
            result["protocol"]["shared_prefill_bank_sha256"] = expected_bank
            if any(group.get("prefill_bank", {}).get("sha256") != prefill_bank.metadata["sha256"]
                   for group in result["groups"]):
                raise ValueError("Resumed prefill bank differs from completed groups")
            write_json(args.output, result)
        for index in args.selected_groups:
            if index in completed:
                print(json.dumps({"event": "group_skipped_completed", "diversity": args.diversity,
                                  "group_index": index}), flush=True)
                continue
            result.update(stage="groups", active_group_index=index)
            write_json(args.output, result)
            print(json.dumps({"event": "group_start", "diversity": args.diversity,
                              "group_index": index, "expected_groups": 32 // args.diversity}), flush=True)
            entry = run_group(model, base, prompts, master, inputs, identities, args, index,
                reference_info, fingerprint, configuration_sha256, hardware, prefill_bank)
            if any(group["runtime"] != entry["runtime"] for group in completed.values()):
                raise ValueError("Native adaptive runtime differs between groups")
            completed[index] = entry
            if prefill_bank is None:
                base.clear()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(model.device)
            result["groups"] = [completed[key] for key in sorted(completed)]
            result["completed_groups"] = len(completed)
            result["summary"] = aggregate_groups(result["groups"])
            result["timing_summary"] = aggregate_timing(result["groups"], args.batch_size, args.window_steps)
            write_json(args.output, result)
            print(json.dumps({"event": "group_completed", "diversity": args.diversity,
                "group_index": index, "summary": entry["summary"], "timing": entry["timing_summary"]}), flush=True)
        all_complete = len(completed) == 32 // args.diversity
        result.update(status="completed" if all_complete else "partial", stage="completed" if all_complete else "partial",
            completed_groups=len(completed), finished_at=time.time(), population_complete=all_complete)
        if completed:
            result["summary"] = aggregate_groups(result["groups"])
            result["timing_summary"] = aggregate_timing(result["groups"], args.batch_size, args.window_steps)
        result.pop("active_group_index", None)
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(), finished_at=time.time())
        raise
    finally:
        if owns_session and prefill_bank is not None:
            prefill_bank.close()
        if model is not None:
            complete_pending(model.kv_cache)
            torch.cuda.synchronize(model.device)
        write_json(args.output, result)
    print(json.dumps({"status": result["status"], "diversity": args.diversity,
        "completed_groups": result["completed_groups"], "summary": result.get("summary"),
        "timing_summary": result.get("timing_summary"), "output": str(args.output)}, indent=2), flush=True)
    return result


def run_campaign(args):
    if args.followup_diversity is None:
        return run(args)
    followup = argparse.Namespace(**vars(args))
    followup.diversity = args.followup_diversity
    followup.output = args.output.with_name(f"D{followup.diversity}.json")
    followup.followup_diversity = None
    followup.selected_groups = list(range(args.population_size // followup.diversity))
    if not args.resume and (followup.output.exists() or followup.output.with_suffix(".groups").exists()):
        raise FileExistsError("Followup output already exists; choose a new campaign directory")
    shared_session = {}
    results = []
    try:
        for condition in (args, followup):
            print(json.dumps({"event": "campaign_condition_start", "diversity": condition.diversity,
                              "output": str(condition.output), "pid": os.getpid()}), flush=True)
            results.append(run(condition, shared_session=shared_session))
        hashes = {result["prefill_bank"]["sha256"] for result in results}
        if len(hashes) != 1:
            raise AssertionError("Shared-bank campaign produced different bank fingerprints")
        print(json.dumps({"event": "campaign_completed", "diversities": [result["args"]["diversity"] for result in results],
            "prefill_bank_sha256": next(iter(hashes)), "model_loads": shared_session.get("model_loads", 0),
            "distinct_prefills": shared_session.get("distinct_prefills", 0),
            "pid": os.getpid()}), flush=True)
        return results
    finally:
        model = shared_session.get("model")
        if model is not None:
            complete_pending(model.kv_cache)
            torch.cuda.synchronize(model.device)
        bank = shared_session.get("prefill_bank")
        if bank is not None:
            bank.close()


if __name__ == "__main__":
    run_campaign(parse_args())
