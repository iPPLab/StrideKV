"""Measure correction masks for one fixed population at multiple physical B.

Invoke only on the remote CUDA host. One process loads model weights once,
then independently prefills consecutive groups of the same 32 prompts. Every
group replays its exact slice of one immutable B32 teacher prefix. The unsampled
replay is a numerical control, never an extra probability observation.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import torch

from benchmarks.adaptive_correction_probability import (
    CorrectionRecorder, RUNTIME, graph_replay_validation, prepare, replay,
    summarize)
from benchmarks.adaptive_stability import (
    cache_metadata, complete_pending, environment, graph_metadata, read_optional,
    sha)
from benchmarks.common import seed_everything
from benchmarks.observations_point import PrefillSnapshot, validate_timing_reference
from benchmarks.observations_run import (
    load_prompts, source_fingerprint, tensor_hash, valid_prediction_mask)
from models.methods import resolve_method
from models.shadow_observations import bind_cache_view, shared_prefill_view


ALLOWED_ADDED_REFERENCE_FILES = {
    "benchmarks/fixed_stability.py",
    "benchmarks/adaptive_correction_probability.py",
    "benchmarks/adaptive_correction_matched.py",
}


def write_json(path, data):
    """Atomic local-result replacement; group payloads are written only twice."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str) + "\n")
    temporary.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--population-size", type=int, default=32)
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
    if args.batch_size not in (1, 2, 4, 8, 16, 32) or args.population_size != 32 or args.sample_offset != 0:
        parser.error("Use physical B=1,2,4,8,16,32 and the same 32 prompts at offset zero")
    if args.warmup_steps < 2 or args.window_steps < 1:
        parser.error("At least two warmup steps and one sample step are required")
    if args.chunk_size != 8 or args.budget not in (1024, 2048) or not 0 <= args.corr <= 1:
        parser.error("Use supported budget1024/2048, chunk8, and corr in [0,1]")
    return args


def load_master(args, inputs, fingerprint):
    """Verify all 32 tokenized prompts and the completed master artifact first."""
    reference = torch.load(args.reference, map_location="cpu")
    master_args = argparse.Namespace(**{**vars(args), "batch_size": args.population_size})
    steps = args.warmup_steps + args.window_steps
    validate_timing_reference(reference, inputs, master_args, steps)
    tokens = reference["tokens"]
    if tokens.dtype != torch.long:
        raise ValueError("Teacher tokens must be int64 token IDs")
    companion = args.reference.with_name(args.reference.name.removesuffix(".prefix.pt") + ".json")
    if companion == args.reference:
        raise ValueError("Master must be a .prefix.pt artifact with its companion .json")
    provenance = json.loads(companion.read_text())
    if provenance.get("status") != "completed" or provenance.get("stage") != "completed":
        raise ValueError("Master companion did not complete")
    if provenance.get("inputs") != inputs or provenance.get("frozen_prefix_sha256") != tensor_hash(tokens):
        raise ValueError("Master companion inputs/token identity differs from its tensor artifact")
    for name in ("batch_size", "sample_offset", "prompt_length", "source_length", "budget", "rank",
                 "chunk_size", "model_path", "seed", "task", "response_style", "data_root",
                 "warmup_steps", "window_steps"):
        wanted = getattr(master_args, name)
        if reference["args"].get(name) != wanted or provenance.get("args", {}).get(name) != wanted:
            raise ValueError(f"Master configuration differs: {name}")
    if provenance["args"].get("policies") != "baseline" or provenance["args"].get("windows") != 1:
        raise ValueError("Master must be the completed single-window baseline reference")
    current_reference_scope = source_fingerprint()
    previous = provenance.get("source_sha256", {})
    changed = sorted(name for name, digest in previous.items() if current_reference_scope.get(name) != digest)
    added = set(current_reference_scope) - set(previous)
    if not previous or changed or not added.issubset(ALLOWED_ADDED_REFERENCE_FILES):
        raise ValueError(f"Master source drift: changed={changed}, added={sorted(added)}")
    for name, digest in current_reference_scope.items():
        if fingerprint.get(name) != digest:
            raise ValueError("Source changed after process fingerprint capture")
    return reference, {"path": str(args.reference), "sha256": sha(args.reference),
        "companion_path": str(companion), "companion_sha256": sha(companion),
        "master_batch_size": args.population_size, "master_prefix_sha256": tensor_hash(tokens),
        "token_shape": list(tokens.shape), "validated_all_prompt_metadata": True,
        "validated_companion_and_tensor_identity": True,
        "permitted_new_source_files": sorted(added)}


def population_identity(inputs, tokens, steps):
    return [{"population_index": index, "source_index": record["source_index"],
        "input_sha256": record["sha256"],
        "frozen_prefix_sha256": tensor_hash(tokens[index]),
        "consumed_prefix_sha256": tensor_hash(tokens[index, :steps])}
        for index, record in enumerate(inputs["records"])]


def group_replay(model, base, prompts, master, inputs, identities, args,
                 group_index, reference_info, fingerprint, top_hardware):
    """One fresh prefill, two restored replays, then release all adaptive state."""
    offset = group_index * args.batch_size
    indices = list(range(offset, offset + args.batch_size))
    group_path = args.output.with_suffix(".groups") / f"g{group_index:03d}.json"
    group_args = argparse.Namespace(**{**vars(args), "sample_offset": offset,
                                       "output": group_path})
    sliced_inputs = {**inputs, "records": inputs["records"][offset:offset + args.batch_size]}
    frozen_cpu = master["tokens"][offset:offset + args.batch_size].contiguous()
    result = {"format_version": 1, "status": "running", "stage": "prefill",
        "args": vars(group_args), "method": "ShadowKV_CPU_adaptive", "pid": os.getpid(),
        "started_at": time.time(), "group_index": group_index,
        "global_sample_indices": indices, "population_identity": identities[offset:offset + args.batch_size],
        "source_sha256": fingerprint, "hardware": top_hardware,
        "reference": reference_info, "inputs": sliced_inputs,
        "frozen_prefix_sha256": tensor_hash(frozen_cpu),
        "valid_for_speed_conclusions": False,
        "lifecycle": {"model_weights_reloaded": False, "base_cache_reused": True,
            "fresh_prompt_prefill": True, "base_cache_clear_before_prefill": True,
            "adaptive_state_new_for_group": True, "random_seed_reset_before_group": args.seed}}
    write_json(group_path, result)
    snapshot = cache = None
    try:
        seed_everything(args.seed)
        bind_cache_view(model, base)
        if hasattr(base, "_pending"):
            raise AssertionError("Prefill must use the original nonadaptive base cache")
        # batch_prefill invokes base.clear() before recomputing every prompt.
        initial_prediction = model.batch_prefill(prompts[offset:offset + args.batch_size].to(
            model.device))[:, -1].argmax(-1, keepdim=True)
        if base.prefilled_batch != args.batch_size or base.kv_offset != args.prompt_length:
            raise AssertionError("Fresh prefill did not finish every physical request")
        base.H2D()
        steps = args.warmup_steps + args.window_steps
        if steps > base.k_cache_buffer.shape[-2] - base.sparse_end:
            raise ValueError("Decode steps exceed generated-token slots")
        snapshot = PrefillSnapshot(base, group_path.with_suffix(".snapshot"))
        result["snapshot"] = {"storage": snapshot.storage, "bytes": snapshot.bytes}
        frozen = frozen_cpu.to(model.device)
        result["local_initial_token_matches_reference"] = torch.equal(initial_prediction, frozen[:, :1])
        valid = valid_prediction_mask(frozen, {model.tokenizer.eos_token_id,
            model.tokenizer.convert_tokens_to_ids("<|eot_id|>")}).cpu()
        sampled_valid = valid[:, args.warmup_steps:]
        if tuple(sampled_valid.shape) != (args.batch_size, args.window_steps):
            raise AssertionError("Sampled prefix validity has an unexpected shape")
        result["sampled_valid_prediction_mask"] = sampled_valid.tolist()
        result["sampled_active_fraction"] = sampled_valid.float().mean().item()
        result["valid_steps_before_eos"] = valid.sum(-1).tolist()
        with environment(RUNTIME):
            cache = shared_prefill_view(base, resolve_method("ShadowKV_CPU_adaptive", corr=args.corr))
        bind_cache_view(model, cache)
        result["runtime"] = cache_metadata(cache, RUNTIME)
        result["stage"] = "unsampled_reference_replay"
        prepare(model, cache, frozen, snapshot, group_args)
        before = graph_metadata(cache)
        reference_predictions = replay(model, cache, frozen, group_args)
        after = graph_metadata(cache)
        result["reference_graphs"] = {"before": before, "after": after,
            "validation": graph_replay_validation(before, after, args.window_steps * cache.num_layers)}
        result["stage"] = "sampled_replay"
        prepare(model, cache, frozen, snapshot, group_args)
        before = graph_metadata(cache)
        with CorrectionRecorder(cache, group_args, sampled_valid) as recorder:
            sampled_predictions = replay(model, cache, frozen, group_args, recorder)
            result["correction_records"] = recorder.finish()
        after = graph_metadata(cache)
        result["sampled_graphs"] = {"before": before, "after": after,
            "validation": graph_replay_validation(before, after, args.window_steps * cache.num_layers)}
        same = reference_predictions == sampled_predictions
        unequal = (~same).nonzero()
        first = None
        if len(unequal):
            first_step = int(unequal[:, 1].min())
            request = int(unequal[unequal[:, 1] == first_step, 0].min())
            first = {"request": request, "population_index": offset + request,
                "sample_step": first_step, "step": first_step + args.warmup_steps,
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
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(),
                      finished_at=time.time())
        raise
    finally:
        try:
            if cache is not None:
                complete_pending(cache)
            torch.cuda.synchronize(model.device)
            if cache is not None:
                for name in ("_selection_graphs", "_refresh_graphs"):
                    graph = getattr(cache, name, None)
                    if graph is not None:
                        graph.close()
                        setattr(cache, name, None)
            if snapshot is not None:
                snapshot.close()
            bind_cache_view(model, base)
            result["lifecycle"].update(pending_drained_before_release=True,
                adaptive_graphs_closed=True, snapshot_closed=True, base_rebound=True)
        except BaseException as error:
            result["cleanup_error"] = repr(error)
            if result["status"] == "completed":
                result.update(status="failed", stage="cleanup")
                raise
        finally:
            write_json(group_path, result)
    return {"group_index": group_index, "global_sample_indices": indices,
        "path": str(group_path), "sha256": sha(group_path), "status": result["status"],
        "frozen_prefix_sha256": result["frozen_prefix_sha256"],
        "population_identity": result["population_identity"],
        "summary": result["summary"], "validation": result["validation"],
        "lifecycle": result["lifecycle"], "runtime": result["runtime"],
        "sampled_active_fraction": result["sampled_active_fraction"],
        "site_count": result["correction_records"]["site_count"]}


def aggregate_groups(groups):
    result = {}
    for label in ("physical_batch", "all_requests_active"):
        fields = ("step_layer_sites", "sites_with_any_request_correction", "request_sites",
                  "corrected_request_sites", "kv_head_sites", "corrected_kv_head_sites")
        counts = {key: sum(group["summary"][label][key] for group in groups) for key in fields}
        for metric, numerator, denominator in (
                ("any_request_correction_probability", "sites_with_any_request_correction", "step_layer_sites"),
                ("request_correction_probability", "corrected_request_sites", "request_sites"),
                ("kv_head_correction_probability", "corrected_kv_head_sites", "kv_head_sites")):
            counts[metric] = counts[numerator] / counts[denominator] if counts[denominator] else None
        result[label] = counts
    return result


def run(args):
    seed_everything(args.seed)
    torch.cuda.set_device(0)
    if args.output.exists() or args.output.with_suffix(".groups").exists():
        raise FileExistsError("Use a new output path; matched observations are never overwritten")
    root = Path(__file__).resolve().parents[1]
    fingerprint = source_fingerprint()
    fingerprint.update({str(path.relative_to(root)): sha(path) for path in (root / "kernels").rglob("*")
        if path.is_file() and path.suffix in (".h", ".hpp", ".cuh")})
    result = {"format_version": 1, "status": "running", "stage": "initialization",
        "args": vars(args), "method": "ShadowKV_CPU_adaptive", "pid": os.getpid(),
        "started_at": time.time(), "source_sha256": fingerprint, "groups": [],
        "valid_for_speed_conclusions": False,
        "hardware": {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version,
            "conda_prefix": sys.prefix, "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "cgroup_cpu_max": read_optional("/sys/fs/cgroup/cpu.max"),
            "cgroup_memory_max": read_optional("/sys/fs/cgroup/memory.max")},
        "environment": {key: value for key, value in os.environ.items() if key.startswith("STRIDEKV_")
            or key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
                       "CUDA_DEVICE_MAX_CONNECTIONS", "PYTORCH_CUDA_ALLOC_CONF")},
        "sampling_protocol": {"physical_batch_size": args.batch_size,
            "population_size": args.population_size, "expected_groups": args.population_size // args.batch_size,
            "grouping": "Consecutive disjoint source indices; one physical group executed at a time",
            "sampled_replays_per_group": 1, "unsampled_validation_replays_per_group": 1,
            "warmup_steps_per_replay": args.warmup_steps,
            "sampled_distinct_decode_steps_per_request": args.window_steps,
            "repeated_probability_windows": False, "model_weight_loads": 1,
            "teacher": "Exact per-request slices of the same immutable B32 baseline-generated prefix",
            "initial_and_force_refresh_excluded": True},
        "notes": [
            "All B values cover exactly the same 32 distinct prompts and identical per-request token prefixes.",
            "The model executes actual physical batches; no virtual-subset replacement is used.",
            "Every group receives fresh original ShadowKV_CPU prefill, then a new adaptive view and exact snapshot restoration for both replays.",
            "The base CPU V allocation and model weights are reused; valid prompt ranges are overwritten by the fresh prefill. Old adaptive graphs, scratch and snapshots are released before the next prefill.",
            "A request corrects if any of its KV heads corrects. KV correction uses mean query-group cosine < corr, not OR of query-head masks.",
            "Correction probability is a policy-mask frequency, not a kernel-launch or critical-path waiting probability.",
            "Only sampled replay masks enter descriptive probabilities; unsampled replay validates argmax consistency only. No full-logits or task-accuracy equivalence is claimed.",
            "Mask clones add no observer or per-step waits but may perturb scheduling, so this run supports no throughput conclusion.",
            "Layers, steps, requests and groups are correlated. No independent-binomial inference is made.",
            "EOS-valid populations are reported separately; fixed prefixes isolate prefix/sample composition, not batch-shape floating-point effects."]}
    write_json(args.output, result)
    model = base = None
    try:
        from models import choose_model_class
        steps = args.warmup_steps + args.window_steps
        model = choose_model_class("gradient_llama3")(
            model_name=args.model_path, model_key="gradient_llama3", device="cuda:0",
            batch_size=args.batch_size, max_length=args.prompt_length + steps + 8,
            method="ShadowKV_CPU", sparse_budget=args.budget, rank=args.rank,
            chunk_size=args.chunk_size)
        base = model.kv_cache
        prompts, inputs = load_prompts(model.tokenizer, args.data_root, args.task,
            args.source_length, args.prompt_length, args.population_size, args.sample_offset,
            response_style=args.response_style)
        master, reference_info = load_master(args, inputs, fingerprint)
        identities = population_identity(inputs, master["tokens"], steps)
        master_valid = valid_prediction_mask(master["tokens"], {model.tokenizer.eos_token_id,
            model.tokenizer.convert_tokens_to_ids("<|eot_id|>")})[:, args.warmup_steps:]
        result.update(inputs=inputs, reference=reference_info,
            master_prefix_sha256=reference_info["master_prefix_sha256"],
            population_identity=identities,
            master_sampled_valid_prediction_mask=master_valid.tolist(), stage="matched_groups")
        write_json(args.output, result)
        for group_index in range(args.population_size // args.batch_size):
            result["active_group_index"] = group_index
            write_json(args.output, result)
            print(json.dumps({"event": "group_start", "batch_size": args.batch_size,
                "group_index": group_index, "group_count": args.population_size // args.batch_size,
                "sample_offset": group_index * args.batch_size}), flush=True)
            entry = group_replay(model, base, prompts, master, inputs, identities, args,
                group_index, reference_info, fingerprint, result["hardware"])
            # group_replay has returned and rebound base; collect recorder/view
            # cycles and release the old GPU backing before the next prefill.
            base.clear()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(model.device)
            if result.get("runtime", entry["runtime"]) != entry["runtime"]:
                raise AssertionError("Adaptive runtime/native implementation changed between groups")
            result["runtime"] = entry["runtime"]
            result["groups"].append(entry)
            result["completed_groups"] = len(result["groups"])
            result["summary"] = aggregate_groups(result["groups"])
            write_json(args.output, result)
            print(json.dumps({"event": "group_completed", "batch_size": args.batch_size,
                "group_index": group_index, "summary": entry["summary"]}), flush=True)
        covered = [index for group in result["groups"] for index in group["global_sample_indices"]]
        if covered != list(range(args.population_size)):
            raise AssertionError("Population was not sampled exactly once")
        expected_request_sites = args.population_size * args.window_steps * base.num_layers
        if result["summary"]["physical_batch"]["request_sites"] != expected_request_sites:
            raise AssertionError("Matched request-site denominator differs")
        result["validation"] = {"all_groups_argmax_equal": all(
            group["validation"]["argmax_equal"] for group in result["groups"]),
            "population_sampled_exactly_once": True, "covered_population_indices": covered,
            "all_32_prompts_verified_against_master": True,
            "all_prefixes_sliced_directly_from_master": True,
            "expected_request_sites": expected_request_sites, "model_weight_loads": 1,
            "fresh_prefills": len(result["groups"]), "all_adaptive_groups_released": True,
            "full_logits_compared": False, "is_accuracy_evaluation": False}
        result.pop("active_group_index", None)
        result.update(status="completed", stage="completed", finished_at=time.time())
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(),
                      finished_at=time.time())
        raise
    finally:
        try:
            if model is not None:
                complete_pending(model.kv_cache)
                torch.cuda.synchronize(model.device)
        finally:
            write_json(args.output, result)
    print(json.dumps({"status": result["status"], "batch_size": args.batch_size,
        "completed_groups": result.get("completed_groups"), "summary": result.get("summary"),
        "output": str(args.output)}, indent=2), flush=True)


if __name__ == "__main__":
    run(parse_args())
