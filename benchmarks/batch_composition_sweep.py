"""Real physical-batch timing for replicated and distinct request populations.

Execute on a CUDA host. One original B32
prefill bank supplies every physical cache. Each condition covers the same 32
requests equally. Timing is bare; optional correction recording is a separate
restored replay and never contributes to throughput.
"""

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import platform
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
from benchmarks.batch_diversity import (
    canonical_hash, duplicate_agreement, load_master, runtime_fingerprint)
from benchmarks.common import seed_everything
from benchmarks.observations_point import PrefillSnapshot
from benchmarks.observations_run import load_prompts, tensor_hash, valid_prediction_mask
from models.methods import resolve_method
from models.shadow_observations import bind_cache_view, shared_prefill_view


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--policies", default="adaptive,fixed")
    parser.add_argument("--omit-baseline", action="store_true",
                        help="Time only the explicitly requested policies; do not compute speedups")
    parser.add_argument("--compositions", nargs="+", choices=("replicated", "distinct"),
                        default=["replicated", "distinct"])
    parser.add_argument("--interleave-compositions", action="store_true",
                        help="Spread composition groups across the run by normalized group position")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--fixed-stride", type=int, default=2)
    parser.add_argument("--record-corrections", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-groups-per-condition", type=int,
                        help="Smoke check only: partial populations are explicitly marked incomplete")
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
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.policy_names = args.policies.split(",")
    if len(args.compositions) != len(set(args.compositions)):
        parser.error("--compositions must not contain duplicates")
    if (len(args.batch_sizes) != len(set(args.batch_sizes)) or
            any(batch not in (1, 2, 4, 8, 16, 32) for batch in args.batch_sizes)):
        parser.error("Use distinct physical batch sizes from 1,2,4,8,16,32")
    if (not args.policy_names or len(args.policy_names) != len(set(args.policy_names)) or
            any(label not in ("adaptive", "fixed") for label in args.policy_names)):
        parser.error("--policies must contain adaptive, fixed, or adaptive,fixed")
    if args.rounds < 1 or args.fixed_stride < 1 or args.warmup_steps < 2 or args.window_steps < 1:
        parser.error("Use positive rounds/stride/window and at least two warmup steps")
    if args.chunk_size != 8 or args.budget not in (1024, 2048) or not 0 <= args.corr <= 1:
        parser.error("Use chunk8, budget1024/2048, corr in [0,1]")
    if args.max_groups_per_condition is not None and args.max_groups_per_condition < 1:
        parser.error("--max-groups-per-condition must be positive")
    args.population_size, args.sample_offset = 32, 0
    args.audit_work, args.cuda_profiler_api = False, False
    return args


def fingerprint():
    result = runtime_fingerprint()
    root = Path(__file__).resolve().parents[1]
    for name in ("benchmarks/batch_composition_sweep.py", "benchmarks/batch_composition_prefill.py"):
        result[name] = sha(root / name)
    return result


def physical_groups(batch, composition):
    if composition == "replicated":
        return [[index] * batch for index in range(32)]
    if composition == "distinct":
        return [list(range(index, index + batch)) for index in range(0, 32, batch)]
    raise ValueError(composition)


def policy_order(labels, offset, round_index):
    """Counterbalance a pair; preserve the original three-policy rotation."""
    if len(labels) == 2:
        shift = offset % 2
        order = labels[shift:] + labels[:shift]
    else:
        shift = (offset + round_index) % len(labels)
        order = labels[shift:] + labels[:shift]
    return list(reversed(order)) if round_index % 2 else order


def physical_schedule(batch, compositions, interleave=False, max_groups=None):
    """Return actual group jobs plus aliases, without duplicating B=1 timing.

    Interleaving uses normalized group position because replicated and distinct
    conditions have different group counts. A one-group distinct condition is
    placed near the middle of the replicated run, rather than always first or
    last. This reduces temporal separation; it does not create independent runs.
    """
    active = compositions[:1] if batch == 1 else compositions
    aliases = {label: active[0] for label in compositions[1:]} if batch == 1 else {}
    scheduled = []
    for ordinal, composition in enumerate(active):
        groups = physical_groups(batch, composition)
        selected = groups if max_groups is None else groups[:max_groups]
        for index, indices in enumerate(selected):
            position = (index + .5) / len(selected) if interleave else ordinal
            scheduled.append((position, ordinal, index, composition, indices))
    scheduled.sort(key=lambda item: item[:3])
    return [(composition, index, indices) for _, _, index, composition, indices in scheduled], aliases


def timing_summary(windows, batch, steps):
    labels = list(dict.fromkeys(row["variant"] for row in windows))
    result = {}
    for label in labels:
        rows = [row for row in windows if row["variant"] == label]
        seconds = sum(row["seconds"] for row in rows)
        tokens = len(rows) * batch * steps
        result[label] = {"windows": len(rows), "total_decode_seconds": seconds,
            "total_tokens": tokens, "aggregate_tokens_per_second": tokens / seconds}
    for label in labels if "baseline" in result else ():
        speedup = result[label]["aggregate_tokens_per_second"] / result["baseline"]["aggregate_tokens_per_second"]
        result[label].update(speedup=speedup, gain_percent=100 * (speedup - 1))
    return result


def first_window_summary(windows, batch, steps):
    """Descriptive first-window sensitivity; no windows are excluded from pooling."""
    first = {}
    for row in windows:
        first.setdefault(row["variant"], row)
    return timing_summary(list(first.values()), batch, steps)


def aggregate_timing(groups):
    labels = list(groups[0]["timing_summary"])
    result = {}
    for label in labels:
        rows = [group["timing_summary"][label] for group in groups]
        seconds = sum(row["total_decode_seconds"] for row in rows)
        tokens = sum(row["total_tokens"] for row in rows)
        result[label] = {"windows": sum(row["windows"] for row in rows),
            "total_decode_seconds": seconds, "total_tokens": tokens,
            "aggregate_tokens_per_second": tokens / seconds}
    for label in labels if "baseline" in result else ():
        speedup = result[label]["aggregate_tokens_per_second"] / result["baseline"]["aggregate_tokens_per_second"]
        result[label].update(speedup=speedup, gain_percent=100 * (speedup - 1))
    return result


def check_storage(cache):
    result = {}
    for name in ("v_cache_cpu", "k_cache_buffer", "v_cache_buffer"):
        tensor = getattr(cache, name)
        row = tensor[0, 0]
        span = 1 + sum((size - 1) * stride for size, stride in zip(row.shape, row.stride()))
        if tensor.shape[1] != cache.batch_size or tensor.stride(1) < span:
            raise AssertionError(f"Physical request storage overlaps: {name}")
        result[name] = {"shape": list(tensor.shape), "stride": list(tensor.stride()),
            "request_storage_span_elements": span, "distinct_physical_request_regions": True}
    return result


def prepare_policy(model, cache, frozen, snapshot, args, label):
    bind_cache_view(model, cache)
    if label == "adaptive":
        prepare(model, cache, frozen, snapshot, args)
        return
    snapshot.restore(cache)
    for step in range(args.warmup_steps):
        token = frozen[:, step:step + 1]
        model.inference(token, model.get_ctx(token))[:, -1].argmax(-1)
    complete_pending(cache)
    torch.cuda.synchronize(model.device)


def close_views(model, views):
    for cache in views.values():
        complete_pending(cache)
    torch.cuda.synchronize(model.device)
    for cache in views.values():
        for name in ("_selection_graphs", "_refresh_graphs"):
            graph = getattr(cache, name, None)
            if graph is not None:
                graph.close()
                setattr(cache, name, None)
    views.clear()


def run_group(model, base, views, bank, master, inputs, identities, args,
              composition, group_index, indices, common):
    path = args.output_dir / "groups" / f"B{args.batch_size}_{composition}" / f"g{group_index:03d}.json"
    frozen_cpu = master["tokens"][indices].contiguous()
    result = {**common, "format_version": 1, "status": "running", "stage": "bank_restore",
        "args": vars(args), "batch_size": args.batch_size, "composition": composition,
        "group_index": group_index, "population_indices": indices,
        "unique_population_indices": sorted(set(indices)),
        "population_identity": [identities[index] for index in indices],
        "inputs": {**inputs, "records": [inputs["records"][index] for index in indices]},
        "frozen_prefix_sha256": tensor_hash(frozen_cpu), "windows": [],
        "started_at": time.time(), "pid": os.getpid(),
        "prefill_bank_sha256": bank.metadata["sha256"],
        "lifecycle": {"model_weights_reloaded": False, "fresh_prompt_prefill": False,
            "independent_physical_request_storage": True, "graphs_reused_between_groups": True}}
    write_json(path, result)
    snapshot = None
    gc_recorder = GCRecorder()
    try:
        seed_everything(args.seed)
        initial = bank.restore(base, indices)
        result["restore_validation"] = copy.deepcopy(bank.metadata.get("last_restore"))
        result["physical_cache_storage"] = check_storage(base)
        if base.prefilled_batch != args.batch_size or base.kv_offset != args.prompt_length:
            raise AssertionError("Bank restore did not populate the expected physical cache")
        # View scalars are independent Python attributes; initialize them from
        # the freshly restored base before any policy replay.
        for cache in views.values():
            for name in PrefillSnapshot.scalars:
                setattr(cache, name, getattr(base, name))
        snapshot = PrefillSnapshot(base, path.with_suffix(".snapshot"))
        result["snapshot"] = {"storage": snapshot.storage, "bytes": snapshot.bytes}
        frozen = frozen_cpu.to(model.device)
        result["local_initial_token_matches_reference"] = torch.equal(initial, frozen[:, :1])
        valid = valid_prediction_mask(frozen, {model.tokenizer.eos_token_id,
            model.tokenizer.convert_tokens_to_ids("<|eot_id|>")}).cpu()
        sampled_valid = valid[:, args.warmup_steps:]
        if tuple(sampled_valid.shape) != (args.batch_size, args.window_steps):
            raise AssertionError("Frozen-prefix validity has the wrong shape")
        result["sampled_active_fraction"] = sampled_valid.float().mean().item()
        result["valid_steps_before_eos"] = valid.sum(-1).tolist()
        result["runtime"] = {label: cache_metadata(cache, RUNTIME if label == "adaptive" else {})
                             for label, cache in views.items()}
        expected_hashes = {}
        labels = list(views)
        # Rotate the first policy over groups and conditions. This is one bare
        # measurement per policy by default, not an independent repeated trial.
        offset = (group_index + args.batch_size.bit_length() - 1 +
                  int(composition == "distinct")) % len(labels)
        gc_recorder.install()
        for round_index in range(args.rounds):
            order = policy_order(labels, offset, round_index)
            for position, label in enumerate(order):
                cache = views[label]
                result["stage"] = f"timing:{round_index}:{label}"
                write_json(path, result)
                prepare_policy(model, cache, frozen, snapshot, args, label)
                before = graph_metadata(cache)
                torch.cuda.reset_peak_memory_stats()
                measured, predictions = measure(model, cache, frozen, args, gc_recorder)
                after = graph_metadata(cache)
                repeated = label in expected_hashes
                expected = expected_hashes.setdefault(label, measured["prediction_sha256"])
                measured.update(variant=label, round=round_index, order_position=position,
                    physical_tokens=args.batch_size * args.window_steps,
                    predictions_repeat_after_exact_reset=(measured["prediction_sha256"] == expected) if repeated else None,
                    graphs_before=before, graphs_after=after)
                if measured["prediction_sha256"] != expected:
                    raise AssertionError(f"{label} reset replay changed predictions")
                if label == "baseline":
                    teacher = frozen[:, args.warmup_steps + 1:args.warmup_steps + args.window_steps + 1]
                    equal = predictions == teacher
                    measured.update(teacher_top1_agreement=float(equal.float().mean().item()),
                                    teacher_top1_disagreements=int((~equal).sum().item()))
                if label == "adaptive":
                    measured["graph_validation"] = graph_replay_validation(
                        before, after, args.window_steps * cache.num_layers)
                result["windows"].append(measured)
                write_json(path, result)
        gc_recorder.close()
        result["timing_summary"] = timing_summary(result["windows"], args.batch_size, args.window_steps)
        result["first_window_timing_summary"] = first_window_summary(
            result["windows"], args.batch_size, args.window_steps)
        result["validation"] = {"bare_prediction_sha256": expected_hashes,
            "bare_windows_per_policy": args.rounds, "is_accuracy_evaluation": False,
            "full_logits_compared": False, "sampling_in_timed_windows": False}
        if "adaptive" in views and args.record_corrections:
            cache = views["adaptive"]
            result["stage"] = "correction_mask_replay"
            write_json(path, result)
            prepare_policy(model, cache, frozen, snapshot, args, "adaptive")
            before = graph_metadata(cache)
            with CorrectionRecorder(cache, args, sampled_valid) as recorder:
                predictions = replay(model, cache, frozen, args, recorder)
                result["correction_records"] = recorder.finish()
            after = graph_metadata(cache)
            result["sampled_graphs"] = {"before": before, "after": after,
                "validation": graph_replay_validation(before, after, args.window_steps * cache.num_layers)}
            sampled_hash = tensor_hash(predictions)
            if sampled_hash != expected_hashes["adaptive"]:
                raise AssertionError("Correction recording changed adaptive argmax predictions")
            result["validation"].update(argmax_equal=True, sampled_prediction_sha256=sampled_hash,
                observer_remained_none=cache.observer is None,
                original_device_check_restored=cache._device_check is recorder.original)
            result["summary"] = summarize(result["correction_records"], args.batch_size)
            diversity = 1 if composition == "replicated" else args.batch_size
            result["replica_agreement"] = duplicate_agreement(result["correction_records"], diversity, args.batch_size)
        result.update(status="completed", stage="completed", finished_at=time.time())
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(), finished_at=time.time())
        raise
    finally:
        gc_recorder.close()
        for cache in views.values():
            complete_pending(cache)
        torch.cuda.synchronize(model.device)
        if snapshot is not None:
            snapshot.close()
        bind_cache_view(model, base)
        write_json(path, result)
    keys = ("status", "batch_size", "composition", "group_index", "population_indices",
        "unique_population_indices", "population_identity", "frozen_prefix_sha256",
        "prefill_bank_sha256", "sampled_active_fraction", "timing_summary", "validation",
        "first_window_timing_summary")
    compact = {key: result[key] for key in keys}
    for key in ("summary", "replica_agreement"):
        if key in result:
            compact[key] = result[key]
    return {**compact, "path": str(path), "sha256": sha(path)}


@torch.inference_mode()
def run(args):
    seed_everything(args.seed)
    torch.cuda.set_device(0)
    if args.output_dir.exists():
        raise FileExistsError("Use a new output directory; old experiments are never overwritten")
    args.output_dir.mkdir(parents=True)
    top_path = args.output_dir / "campaign.json"
    sources = fingerprint()
    hardware = {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version,
        "conda_prefix": sys.prefix, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cgroup_cpu_max": read_optional("/sys/fs/cgroup/cpu.max"),
        "cgroup_memory_max": read_optional("/sys/fs/cgroup/memory.max")}
    configuration = {key: value for key, value in vars(args).items() if key not in ("output_dir", "reference")}
    top = {"format_version": 1, "status": "running", "stage": "model_load", "args": vars(args),
        "source_sha256": sources, "configuration_sha256": canonical_hash(configuration),
        "hardware": hardware, "pid": os.getpid(), "started_at": time.time(), "conditions": [],
        "protocol": {"population_size": 32, "physical_batch_sizes": args.batch_sizes,
            "policies": ([] if args.omit_baseline else ["baseline"]) + args.policy_names,
            "bare_windows_per_policy_per_group": args.rounds,
            "compositions": args.compositions, "interleave_compositions": args.interleave_compositions,
            "policy_order": "two-policy AB/BA; original cyclic/odd-reversal order for three policies",
            "group_order": "normalized group position" if args.interleave_compositions else "composition blocks",
            "distinct_prefills": 1, "model_loads": 1, "timing_and_mask_replays_separate": True,
            "correction_replays_per_group": int(args.record_corrections and "adaptive" in args.policy_names),
            "timing_aggregation": "total physical tokens divided by total bare wall time",
            "speedup": ("not computed: baseline omitted" if args.omit_baseline else
                        "policy pooled throughput divided by same-condition baseline pooled throughput"),
            "batch_one_alias": "Both compositions reference the same physical group records",
            "critical_path_correction_wait_measured": False,
            "population_weighting": "All32 underlying requests equally represented within each complete condition",
            "replicated_samples_are_independent_trials": False}}
    write_json(top_path, top)
    model = bank = base = None
    views = {}
    try:
        from models import choose_model_class
        from benchmarks.batch_composition_prefill import CompositionPrefillBank
        steps = args.warmup_steps + args.window_steps
        model = choose_model_class("gradient_llama3")(
            model_name=args.model_path, model_key="gradient_llama3", device="cuda:0", batch_size=32,
            max_length=args.prompt_length + steps + 8, method="ShadowKV_CPU", sparse_budget=args.budget,
            rank=args.rank, chunk_size=args.chunk_size)
        base = model.kv_cache
        prompts, inputs = load_prompts(model.tokenizer, args.data_root, args.task,
            args.source_length, args.prompt_length, 32, 0, response_style=args.response_style)
        master_args = argparse.Namespace(**{**vars(args), "batch_size": 32})
        master, reference_info = load_master(master_args, inputs)
        identities = population_identity(inputs, master["tokens"], steps)
        top.update(inputs=inputs, reference=reference_info, population_identity=identities,
            master_prefix_sha256=reference_info["master_prefix_sha256"], stage="prefill_bank")
        write_json(top_path, top)
        bank = CompositionPrefillBank(model, base, prompts, args.output_dir / "prefill_bank")
        top["prefill_bank"] = copy.deepcopy(bank.metadata)
        common = {"source_sha256": sources, "hardware": hardware,
            "reference": reference_info, "configuration_sha256": top["configuration_sha256"]}
        bank.detach_model_cache()
        base = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(model.device)
        for batch in args.batch_sizes:
            args_b = argparse.Namespace(**{**vars(args), "batch_size": batch})
            top.update(stage="batch_cache", active_batch_size=batch)
            write_json(top_path, top)
            base = bank.new_cache(batch)
            bank.restore(base, list(range(batch)))
            views = {} if args.omit_baseline else {"baseline": base}
            for label in args.policy_names:
                method = (resolve_method("ShadowKV_CPU_adaptive", corr=args.corr) if label == "adaptive"
                          else resolve_method("ShadowKV_CPU_fixed", s=args.fixed_stride))
                with environment(RUNTIME if label == "adaptive" else {}):
                    views[label] = shared_prefill_view(base, method)
            conditions = {}
            for composition in args.compositions:
                condition_path = args.output_dir / "conditions" / f"B{batch}_{composition}.json"
                expected = len(physical_groups(batch, composition))
                condition = {**common, "format_version": 1, "status": "running", "args": vars(args_b),
                    "batch_size": batch, "composition": composition, "groups": [], "pid": os.getpid(),
                    "prefill_bank_sha256": bank.metadata["sha256"], "expected_groups": expected,
                    "population_size": 32, "started_at": time.time()}
                conditions[composition] = condition
                write_json(condition_path, condition)
            jobs, aliases = physical_schedule(batch, args.compositions,
                args.interleave_compositions, args.max_groups_per_condition)
            for sequence_index, (composition, index, indices) in enumerate(jobs):
                condition = conditions[composition]
                expected = condition["expected_groups"]
                condition_path = args.output_dir / "conditions" / f"B{batch}_{composition}.json"
                condition["active_group_index"] = index
                write_json(condition_path, condition)
                top.update(stage="groups", active_composition=composition, active_group_index=index,
                    active_expected_groups=expected, completed_groups_this_condition=len(condition["groups"]))
                write_json(top_path, top)
                print(json.dumps({"event": "group_start", "batch_size": batch, "composition": composition,
                    "group_index": index, "expected_groups": expected, "sequence_index": sequence_index}), flush=True)
                entry = run_group(model, base, views, bank, master, inputs, identities, args_b,
                    composition, index, indices, {**common, "sequence_index_within_batch": sequence_index})
                condition["groups"].append(entry)
                condition["completed_groups"] = len(condition["groups"])
                condition["timing_summary"] = aggregate_timing(condition["groups"])
                if all("summary" in group for group in condition["groups"]):
                    condition["summary"] = aggregate_groups(condition["groups"])
                write_json(condition_path, condition)
                print(json.dumps({"event": "group_completed", "batch_size": batch,
                    "composition": composition, "group_index": index,
                    "timing_summary": entry["timing_summary"]}), flush=True)
            for composition in args.compositions:
                condition = conditions[composition]
                expected = condition["expected_groups"]
                condition_path = args.output_dir / "conditions" / f"B{batch}_{composition}.json"
                if composition in aliases:
                    source_composition = aliases[composition]
                    condition.update(groups=copy.deepcopy(conditions[source_composition]["groups"]),
                        alias_of=str(args.output_dir / "conditions" / f"B1_{source_composition}.json"),
                        alias_reason="B1 replicated and distinct compositions are the same physical experiment")
                complete = len(condition["groups"]) == expected
                condition.update(status="completed" if complete else "partial", population_complete=complete,
                    completed_groups=len(condition["groups"]), finished_at=time.time())
                condition.pop("active_group_index", None)
                condition["timing_summary"] = aggregate_timing(condition["groups"])
                if all("summary" in group for group in condition["groups"]):
                    condition["summary"] = aggregate_groups(condition["groups"])
                write_json(condition_path, condition)
                top["conditions"].append({"batch_size": batch, "composition": composition,
                    "status": condition["status"], "path": str(condition_path), "sha256": sha(condition_path),
                    "timing_summary": condition["timing_summary"], "completed_groups": condition["completed_groups"]})
                write_json(top_path, top)
            close_views(model, views)
            bank.detach_model_cache()
            base = None
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(model.device)
        complete = all(item["status"] == "completed" for item in top["conditions"])
        top.update(status="completed" if complete else "partial", stage="completed" if complete else "partial",
            finished_at=time.time())
        for name in ("active_batch_size", "active_composition", "active_group_index", "active_expected_groups"):
            top.pop(name, None)
    except BaseException as error:
        top.update(status="failed", stage="failed", error=repr(error), traceback=traceback.format_exc(), finished_at=time.time())
        raise
    finally:
        if model is not None:
            close_views(model, views)
        if bank is not None:
            bank.close()
        write_json(top_path, top)
    print(json.dumps({"event": "campaign_completed", "status": top["status"],
        "conditions": len(top["conditions"]), "output": str(top_path)}), flush=True)
    return top


if __name__ == "__main__":
    run(parse_args())
