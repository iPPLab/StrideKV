"""Final device/graph-backend same-prefix distribution study, never timing.

One model load, fresh prefills for consecutive physical groups, and one sparse
baseline-generated prefix per group. No observer, model hook or kernel change.
Adaptive graphs are prepared on a discarded warmup, then the exact prefill is
restored before all 58 evaluated steps (including the initial eight).
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
import traceback

import torch

from benchmarks.adaptive_correction_probability import RUNTIME, validate_runtime
from benchmarks.adaptive_stability import cache_metadata, complete_pending, environment, graph_metadata
from benchmarks.common import seed_everything
from benchmarks.observations_point import PrefillSnapshot, parse_policy
from benchmarks.observations_run import load_prompts, source_fingerprint, tensor_hash, valid_prediction_mask
from models.shadow_observations import bind_cache_view, shared_prefill_view


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")
    temporary.replace(path)


def memory_record():
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"process_peak_rss_gib": rss_kib / 1024**2}
    for name in ("memory.current", "memory.peak", "memory.max"):
        path = Path("/sys/fs/cgroup") / name
        if path.exists():
            value = path.read_text().strip()
            result["shared_cgroup_" + name.replace(".", "_")] = int(value) if value.isdigit() else value
    return result


def check_memory(limit_gib):
    record = memory_record()
    if record["process_peak_rss_gib"] >= limit_gib:
        raise MemoryError(f"Process RSS exceeded diagnostic limit {limit_gib} GiB: {record}")
    return record


def distribution_values(reference, candidate):
    """CPU float64 KL/TV, one vocabulary row batch at a time."""
    if reference.shape != candidate.shape or reference.ndim != 3:
        raise ValueError("Logits must share [request,step,vocabulary] shape")
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise ValueError("Nonfinite model logits")
    values = {name: [] for name in ("top1_match", "kl_ref_candidate", "tv")}
    for step in range(reference.shape[1]):
        p_log = reference[:, step].double().log_softmax(-1)
        q_log = candidate[:, step].double().log_softmax(-1)
        p, q = p_log.exp(), q_log.exp()
        values["top1_match"].append((reference[:, step].argmax(-1) == candidate[:, step].argmax(-1)).double())
        values["kl_ref_candidate"].append((p * (p_log - q_log)).sum(-1))
        values["tv"].append(.5 * (p - q).abs().sum(-1))
    return {name: torch.stack(rows, dim=1) for name, rows in values.items()}


def metric_summary(values, valid):
    result = {}
    counts = valid.sum(-1)
    for name, matrix in values.items():
        request_means = []
        for row, mask in zip(matrix, valid):
            request_means.append(row[mask].mean().item() if mask.any() else None)
        active = [value for value in request_means if value is not None]
        selected = matrix[valid]
        result[name] = {
            "request_macro_mean": sum(active) / len(active) if active else None,
            "token_weighted_mean": selected.mean().item() if selected.numel() else None,
            "valid_max": selected.max().item() if selected.numel() else None,
            "valid_p95": selected.quantile(.95).item() if selected.numel() else None,
            "per_request_mean": request_means, "valid_token_count": int(selected.numel()),
            "active_request_count": len(active), "per_request_valid_token_count": counts.tolist()}
    return result


def graph_delta(before, after, steps, layers):
    # Initial layer-step has correction but no complementary speculation.
    expected = {"selection": steps * layers, "refresh": (2 * steps - 1) * layers}
    result = {}
    for name, wanted in expected.items():
        actual = after[name]["replay_count"] - before[name]["replay_count"]
        stable = before[name]["graph_count"] == after[name]["graph_count"]
        result[name] = {"expected": wanted, "actual": actual, "graph_count_unchanged": stable}
        if actual != wanted or not stable:
            raise AssertionError(f"Full-prefix {name} graph path mismatch: {result[name]}")
    return result


def finish(cache, device):
    complete_pending(cache)
    torch.cuda.synchronize(device)


def close_view(cache, base, model):
    finish(cache, model.device)
    for name in ("_selection_graphs", "_refresh_graphs"):
        graph = getattr(cache, name, None)
        if graph is not None:
            graph.close()
            setattr(cache, name, None)
    bind_cache_view(model, base)


def replay_logits(model, cache, frozen, steps):
    """Retain GPU logits until the ordinary final drain; no per-step readback."""
    values = []
    for step in range(steps):
        token = frozen[:, step:step + 1]
        values.append(model.inference(token, model.get_ctx(token))[:, -1].detach())
    finish(cache, model.device)
    return torch.stack(values, dim=1).cpu()


def prepare_adaptive(model, cache, snapshot, frozen, warmup_steps):
    snapshot.restore(cache)
    for step in range(warmup_steps):
        token = frozen[:, step:step + 1]
        model.inference(token, model.get_ctx(token))
    finish(cache, model.device)
    validate_runtime(cache)
    preparation = graph_metadata(cache)
    snapshot.restore(cache)
    validate_runtime(cache)
    if any(query is not None for query in cache._previous_query) or any(event is not None for event in cache._pending):
        raise AssertionError("Snapshot restoration did not reset adaptive query/pending state")
    return preparation


def same_logits(reference, candidate):
    equal = torch.equal(reference, candidate)
    return {"all_logits_bitwise_equal": equal,
            "all_argmax_equal": torch.equal(reference.argmax(-1), candidate.argmax(-1)),
            "max_abs_logit_error": (reference - candidate).abs().max().item(),
            "reference_logits_sha256": tensor_hash(reference),
            "candidate_logits_sha256": tensor_hash(candidate),
            "compared_logits": reference.numel()}


def run_policy(model, base, snapshot, frozen, reference, valid, label, args, prefix, repeat=False):
    method = parse_policy(label)
    with environment(RUNTIME):
        cache = shared_prefill_view(base, method)
    bind_cache_view(model, cache)
    result = {"policy": label, "status": "running", "observer_installed": False,
              "evaluated_steps": args.steps, "graph_preparation_steps_not_scored": args.warmup_steps if label.startswith("adaptive:") else 0}
    try:
        if label.startswith("adaptive:"):
            result["graph_preparation"] = prepare_adaptive(model, cache, snapshot, frozen, args.warmup_steps)
            before = graph_metadata(cache)
            result["runtime"] = cache_metadata(cache, RUNTIME)
        else:
            snapshot.restore(cache)
            before = {"checks": cache._selector.checks, "refreshes": cache._selector.refreshes}
            result["runtime"] = cache_metadata(cache, {})
        candidate = replay_logits(model, cache, frozen, args.steps)
        if label.startswith("adaptive:"):
            validate_runtime(cache)
            after = graph_metadata(cache)
            result["graphs"] = {"before": before, "after": after,
                                "validation": graph_delta(before, after, args.steps, cache.num_layers)}
            result["observer_remained_none"] = cache.observer is None
        else:
            stride = 1 if label == "baseline" else method.s
            checks = cache._selector.checks - before["checks"]
            refreshes = cache._selector.refreshes - before["refreshes"]
            expected_refreshes = ((args.steps + stride - 1) // stride) * cache.num_layers
            result["selector_validation"] = {"checks": checks, "refreshes": refreshes,
                                             "expected_refreshes": expected_refreshes}
            if checks != args.steps * cache.num_layers or refreshes != expected_refreshes:
                raise AssertionError("Fixed/baseline selector did not follow its declared clock")
        result["comparison_to_reference"] = same_logits(reference, candidate)
        if label in ("baseline", "fixed:1") and not result["comparison_to_reference"]["all_logits_bitwise_equal"]:
            raise AssertionError(f"Exact-prefill full-logit control failed: {label}")
        if repeat:
            # Restore retains prepared graphs; no observer is introduced in
            # either replay. Compare complete vocabulary outputs in first group.
            snapshot.restore(cache)
            repeat_before = graph_metadata(cache)
            repeated = replay_logits(model, cache, frozen, args.steps)
            result["repeatability"] = same_logits(candidate, repeated)
            result["repeat_graph_validation"] = graph_delta(repeat_before, graph_metadata(cache), args.steps, cache.num_layers)
            if not result["repeatability"]["all_logits_bitwise_equal"]:
                raise AssertionError("Final graph backend is not repeatable from the exact snapshot")
            del repeated
        metrics = distribution_values(reference, candidate)
        artifact = prefix.with_name(prefix.name + "." + label.replace(":", "-") + ".metrics.pt")
        torch.save({"metrics": metrics, "valid": valid, "prediction_tokens": candidate.argmax(-1),
                    "policy": label, "prefix_sha256": tensor_hash(frozen),
                    "candidate_logits_sha256": tensor_hash(candidate)}, artifact)
        result["metrics_artifact"] = {"path": str(artifact), "sha256": sha(artifact)}
        result["distribution"] = metric_summary(metrics, valid)
        result["memory"] = check_memory(args.max_process_rss_gib)
        result.update(status="completed")
        return result
    finally:
        close_view(cache, base, model)


def run_group(model, prompts, inputs, task, group_index, args, source):
    start = group_index * args.batch_size
    prefix = args.output_root / task / f"g{group_index:03d}"
    path = prefix.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    base = model.kv_cache
    result = {"status": "running", "stage": "prefill", "task": task,
        "group_index": group_index, "population_indices": list(range(start, start + args.batch_size)),
        "pid": os.getpid(), "started_at": time.time(), "source_sha256": source, "args": vars(args),
        "inputs": {**inputs, "records": inputs["records"][start:start + args.batch_size]},
        "policies": {}, "lifecycle": {"one_model_load": True, "fresh_group_prefill": True,
                                      "exact_prefill_snapshot_shared": True}}
    write_json(path, result)
    snapshot = None
    try:
        seed_everything(args.seed)
        check_memory(args.max_process_rss_gib)
        initial = model.batch_prefill(prompts[start:start + args.batch_size].to(model.device))[:, -1]
        if base.kv_offset != args.prompt_length or base.prefilled_batch != args.batch_size:
            raise AssertionError("Group prefill is incomplete")
        base.H2D()
        if args.steps > base.k_cache_buffer.shape[-2] - base.sparse_end:
            raise ValueError("Original cache does not have enough generated-token slots")
        snapshot = PrefillSnapshot(base, prefix.with_suffix(".snapshot"))
        result["snapshot"] = {"storage": snapshot.storage, "bytes": snapshot.bytes}
        token = initial.argmax(-1, keepdim=True)
        tokens, logits = [token], []
        for step in range(args.steps):
            prediction = model.inference(token, model.get_ctx(token))[:, -1]
            logits.append(prediction.detach())
            token = prediction.argmax(-1, keepdim=True)
            tokens.append(token)
        finish(base, model.device)
        frozen = torch.cat(tokens, dim=1)
        reference = torch.stack(logits, dim=1).cpu()
        del logits, tokens, initial, prediction, token
        eos = {model.tokenizer.eos_token_id, model.tokenizer.convert_tokens_to_ids("<|eot_id|>")}
        valid = valid_prediction_mask(frozen.cpu(), eos)
        result["prefix_sha256"] = tensor_hash(frozen)
        result["valid_steps_per_request"] = valid.sum(-1).tolist()
        result["valid_mask"] = valid.tolist()
        result["reference_logits_sha256"] = tensor_hash(reference)
        ref_path = prefix.with_suffix(".reference.pt")
        torch.save({"inputs": result["inputs"], "tokens": frozen.cpu(), "logits": reference,
                    "args": vars(args), "valid": valid}, ref_path)
        result["reference_artifact"] = {"path": str(ref_path), "sha256": sha(ref_path)}
        labels = ["baseline", "fixed:1", *args.policies] if group_index == 0 else ["baseline", *args.policies]
        for label in labels:
            result["stage"] = "policy:" + label
            write_json(path, result)
            print(json.dumps({"stage": "policy_start", "task": task, "group": group_index, "policy": label}), flush=True)
            result["policies"][label] = run_policy(model, base, snapshot, frozen,
                reference, valid, label, args, prefix,
                repeat=(group_index == 0 and label == "adaptive:0.8"))
            write_json(path, result)
            gc.collect()
        result.update(status="completed", stage="completed", finished_at=time.time(),
                      memory=check_memory(args.max_process_rss_gib))
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(), finished_at=time.time())
        raise
    finally:
        try:
            finish(model.kv_cache, model.device)
            bind_cache_view(model, base)
            if snapshot is not None:
                snapshot.close()
            result["lifecycle"].update(final_work_drained=True, snapshot_closed=True, base_restored=True)
        finally:
            write_json(path, result)
    return {"path": str(path), "sha256": sha(path), "task": task, "group_index": group_index,
            "status": result["status"], "population_indices": result["population_indices"],
            "prefix_sha256": result["prefix_sha256"], "valid_steps_per_request": result["valid_steps_per_request"],
            "policies": result["policies"], "memory": result["memory"],
            "elapsed_seconds": result["finished_at"] - result["started_at"]}


def aggregate(groups, tasks, policies, population):
    summary = {}
    for task in tasks:
        rows = [row for row in groups if row["task"] == task]
        if [index for row in rows for index in row["population_indices"]] != list(range(population)):
            raise AssertionError("Task population is missing, duplicated or reordered")
        summary[task] = {}
        for policy in ["baseline", *policies]:
            metrics = {}
            for name in ("top1_match", "kl_ref_candidate", "tv"):
                values = [value for row in rows for value in row["policies"][policy]["distribution"][name]["per_request_mean"] if value is not None]
                maxima = [row["policies"][policy]["distribution"][name]["valid_max"] for row in rows
                          if row["policies"][policy]["distribution"][name]["valid_max"] is not None]
                metrics[name] = {"request_macro_mean": sum(values) / len(values) if values else None,
                                 "active_requests": len(values), "per_request_mean": values,
                                 "valid_max": max(maxima) if maxima else None}
            summary[task][policy] = metrics
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", default=["qa_2", "niah_multikey_2"])
    parser.add_argument("--population-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--prompt-length", type=int, default=15360)
    parser.add_argument("--source-length", type=int, default=15104)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--rank", type=int, default=160)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=58)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--policies", nargs="+", default=["fixed:2", "fixed:3", "adaptive:0.6", "adaptive:0.8", "adaptive:0.9"])
    parser.add_argument("--response-style", default="explanatory", choices=["original", "explanatory"])
    parser.add_argument("--model-path", default="weights/Llama-3-8B-Instruct-Gradient-1048k")
    parser.add_argument("--data-root", default="data/ruler/data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--max-process-rss-gib", type=float, default=48)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.population_size < args.batch_size or args.population_size % args.batch_size:
        parser.error("Population must consist of complete physical batches")
    if args.steps < args.warmup_steps or args.warmup_steps < 2:
        parser.error("Need at least two graph preparation steps and enough reference tokens")
    if args.chunk_size != 8 or args.budget not in (1024, 2048):
        parser.error("Use validated native chunk8 and budget1024/2048")
    if len(set(args.policies)) != len(args.policies) or any(p in ("baseline", "fixed:1") for p in args.policies):
        parser.error("Policies must be unique, excluding automatically inserted controls")
    for label in args.policies:
        parse_policy(label)
    return args


def run(args):
    from models import choose_model_class
    from kernels import shadowkv
    output = args.output_root / "manifest.json"
    if output.exists():
        raise FileExistsError("Use a fresh output directory; previous results are never overwritten")
    seed_everything(args.seed)
    torch.set_num_threads(args.cpu_threads)
    torch.cuda.set_device(0)
    source = source_fingerprint()
    result = {"status": "running", "stage": "model_load", "args": vars(args),
        "pid": os.getpid(), "argv": sys.argv, "started_at": time.time(), "source_sha256": source,
        "baseline_native": {"path": shadowkv.__file__, "sha256": sha(shadowkv.__file__)},
        "hardware": {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
                     "torch": torch.__version__, "cuda": torch.version.cuda,
                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                     "cpu_affinity": sorted(os.sched_getaffinity(0))},
        "protocol": {"reference": "per-step sparse ShadowKV_CPU, not dense full KV",
            "prefix": "one baseline-generated prefix and one exact prefill snapshot per physical group",
            "metrics": f"all {args.steps} steps, including initial steps; request mean over valid positions, then equal request mean",
            "eos": "include prediction of EOS; exclude predictions after EOS is consumed in the prefix",
            "adaptive": "final device/fused/identity/runtime-pool/selection-graph/refresh-graph backend",
            "observer": "never installed; no per-step host readback or drain",
            "warmup": "discarded graph preparation followed by exact prefill restoration",
            "controls": "baseline full-logit replay every group; fixed1 and adaptive.8 full-logit repeat on each task's first group",
            "no_speed_or_task_accuracy_claim": True},
        "groups": [], "inputs": {}}
    write_json(output, result)
    try:
        model = choose_model_class("gradient_llama3")(
            model_name=args.model_path, model_key="gradient_llama3", device="cuda:0",
            batch_size=args.batch_size, max_length=args.prompt_length + args.steps + 8,
            method="ShadowKV_CPU", sparse_budget=args.budget, rank=args.rank, chunk_size=args.chunk_size)
        for task in args.tasks:
            prompts, inputs = load_prompts(model.tokenizer, args.data_root, task,
                args.source_length, args.prompt_length, args.population_size, 0, args.response_style)
            result["inputs"][task] = {**inputs, "source_file_sha256": sha(inputs["file"])}
            write_json(output, result)
            for index in range(args.population_size // args.batch_size):
                result["stage"] = f"{task}:group{index}"
                write_json(output, result)
                group = run_group(model, prompts, inputs, task, index, args, source)
                result["groups"].append(group)
                result["memory"] = check_memory(args.max_process_rss_gib)
                write_json(output, result)
                print(json.dumps({"stage": "group_completed", "task": task, "group": index,
                                  "seconds": group["elapsed_seconds"], "memory": group["memory"]}), flush=True)
                gc.collect()
        current = source_fingerprint()
        changed = [name for name, digest in source.items() if current.get(name) != digest]
        if changed:
            raise AssertionError(f"Recorded source files changed during the experiment: {changed}")
        if sha(shadowkv.__file__) != result["baseline_native"]["sha256"]:
            raise AssertionError("Baseline native binary changed during the experiment")
        result["summary"] = aggregate(result["groups"], args.tasks, args.policies, args.population_size)
        result.update(status="completed", stage="completed", finished_at=time.time(), memory=memory_record())
        write_json(output, result)
        print(json.dumps({"status": "completed", "output": str(output), "summary": result["summary"]}, indent=2), flush=True)
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(), finished_at=time.time(), memory=memory_record())
        write_json(output, result)
        raise


if __name__ == "__main__":
    run(parse_args())
