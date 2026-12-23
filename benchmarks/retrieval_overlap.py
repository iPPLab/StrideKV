"""Record fresh ShadowKV CPU retrieval sets on freely generated trajectories.

Run this independent diagnostic only on the remote CUDA host. It does not
replace methods, selectors, kernels, or return values. A read-only copy of
selected_chunk_idx is queued on the producing stream after every inference.
These runs measure retrieved-set overlap, never throughput or task accuracy.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")
    temporary.replace(path)


def finite_list(value):
    """JSON uses null, rather than an illegal NaN, for empty request means."""
    value = np.asarray(value)
    return np.where(np.isfinite(value), value, None).tolist()


def common_start_mask(valid_query_mask, start_steps, lags):
    valid = np.asarray(valid_query_mask, dtype=bool)
    starts = np.asarray(start_steps, dtype=np.int64)
    lags = np.asarray(lags, dtype=np.int64)
    if valid.ndim != 2 or starts.ndim != 1 or lags.ndim != 1:
        raise ValueError("Expected validity [request,step] and one-dimensional starts/lags")
    if not len(starts) or not len(lags) or starts.min() < 0 or lags.min() < 1:
        raise ValueError("Nonempty starts and positive lags are required")
    if len(np.unique(starts)) != len(starts) or len(np.unique(lags)) != len(lags):
        raise ValueError("Starts and lags must each be unique")
    if starts.max() + lags.max() >= valid.shape[1]:
        raise ValueError("An endpoint falls outside the recorded query states")
    shared = valid[:, starts].copy()
    for lag in lags:
        shared &= valid[:, starts + lag]
    return shared


def validate_selection_arrays(selected, candidates, historical_chunks):
    """Reject duplicate, resident/outlier, padding, and out-of-range indices."""
    selected = np.asarray(selected)
    candidates = np.asarray(candidates)
    if selected.ndim != 5 or candidates.ndim != 4:
        raise ValueError("Expected selected [B,T,L,H,K] and candidates [B,L,H,C]")
    if selected.shape[0:1] + selected.shape[2:4] != candidates.shape[:3]:
        raise ValueError("Selected and candidate request/layer/KV-head dimensions differ")
    if not np.issubdtype(selected.dtype, np.integer) or not np.issubdtype(candidates.dtype, np.integer):
        raise ValueError("Chunk IDs must be integers")
    if historical_chunks < 1 or selected.shape[-1] < 1 or candidates.shape[-1] < selected.shape[-1]:
        raise ValueError("Insufficient candidate chunks for a fixed-size retrieval set")
    for label, values in (("selected", selected), ("candidate", candidates)):
        if np.any(values < 0) or np.any(values >= historical_chunks):
            raise ValueError(f"{label} chunk IDs outside historical retrieval region")
        if np.any(np.diff(np.sort(values, axis=-1), axis=-1) == 0):
            raise ValueError(f"Duplicate {label} chunk IDs")
    membership = np.zeros((*candidates.shape[:3], historical_chunks), dtype=bool)
    np.put_along_axis(membership, candidates, True, axis=-1)
    if not np.take_along_axis(membership[:, None], selected, axis=-1).all():
        raise ValueError("Selected chunk is not in the landmark candidate set (e.g. an outlier)")
    return {"unique_fixed_size_sets": True, "all_selected_in_landmark_candidates": True,
            "all_ids_in_historical_region": True, "selected_chunks_per_head": selected.shape[-1],
            "candidate_chunks_per_head": candidates.shape[-1],
            "historical_chunks_before_outlier_exclusion": historical_chunks}


def overlap_arrays(selected, candidates, historical_chunks, valid_query_mask, start_steps, lags):
    """Exact set intersections, with a common valid-origin mask for every lag.

    A dense boolean membership buffer bounds CPU work by O(B*T*L*H*C), avoiding
    quadratic K-by-K comparisons. At B4/L15K it is about 116 MiB and is released
    after one group. The raw selected order is preserved in a separate artifact.
    """
    selected = np.asarray(selected)
    validation = validate_selection_arrays(selected, candidates, historical_chunks)
    starts = np.asarray(start_steps, dtype=np.int64)
    lags = np.asarray(lags, dtype=np.int64)
    valid = np.asarray(valid_query_mask, dtype=bool)
    if valid.shape != selected.shape[:2]:
        raise ValueError("Query validity dimensions do not match selected states")
    shared = common_start_mask(valid, starts, lags)
    presence = np.zeros((*selected.shape[:-1], historical_chunks), dtype=bool)
    np.put_along_axis(presence, selected, True, axis=-1)
    reference = selected[:, starts]
    count_dtype = np.uint16 if selected.shape[-1] <= np.iinfo(np.uint16).max else np.uint32
    intersections = np.stack([
        np.take_along_axis(presence[:, starts + lag], reference, axis=-1).sum(-1)
        for lag in lags], axis=1).astype(count_dtype)
    del presence, reference
    k = selected.shape[-1]
    overlap = intersections.astype(np.float32) / k
    jaccard = intersections.astype(np.float32) / (2 * k - intersections.astype(np.float32))
    mask = shared[:, None, :, None, None]
    valid_origins = shared.sum(-1)
    denominator = valid_origins[:, None, None, None]
    shape = (selected.shape[0], len(lags), selected.shape[2], selected.shape[3])
    means = np.full(shape, np.nan, dtype=np.float64)
    jaccard_means = np.full(shape, np.nan, dtype=np.float64)
    np.divide((overlap.astype(np.float64) * mask).sum(2), denominator,
              out=means, where=denominator > 0)
    np.divide((jaccard.astype(np.float64) * mask).sum(2), denominator,
              out=jaccard_means, where=denominator > 0)
    arrays = {
        "intersection_counts": intersections,
        "overlap_fraction": overlap,
        "jaccard": jaccard,
        "shared_start_valid": shared,
        "start_steps": starts,
        "lags": lags,
        "per_request_valid_start_count": valid_origins,
        "per_request_layer_head_lag_mean": np.moveaxis(means, 1, -1),
        "per_request_lag_mean": means.mean(axis=(2, 3)),
        "per_request_layer_lag_mean": np.moveaxis(means.mean(axis=3), 1, -1),
        "per_request_lag_jaccard_mean": jaccard_means.mean(axis=(2, 3)),
    }
    return arrays, validation


def resident_arrays(candidates, historical_chunks, outlier_chunks, chunk_size,
                    prompt_length, generated_counts, kv_offsets):
    """Recover immutable resident IDs and check measured append-state offsets."""
    candidates = np.asarray(candidates)
    generated = np.asarray(generated_counts, dtype=np.int64)
    offsets = np.asarray(kv_offsets, dtype=np.int64)
    if not np.array_equal(generated, np.arange(1, len(generated) + 1)):
        raise ValueError("Recorded generation offsets must advance once after each inference")
    if not np.array_equal(offsets, prompt_length + generated):
        raise ValueError("Recorded KV offsets disagree with actual appended-token counts")
    if candidates.shape[-1] + outlier_chunks != historical_chunks:
        raise ValueError("Outlier count disagrees with landmark complement")
    if historical_chunks * chunk_size > prompt_length:
        raise ValueError("Historical chunks exceed the prompt")
    complement = np.ones((*candidates.shape[:3], historical_chunks), dtype=bool)
    np.put_along_axis(complement, candidates, False, axis=-1)
    universe = np.broadcast_to(np.arange(historical_chunks), complement.shape)
    outliers = universe[complement].reshape(*candidates.shape[:3], outlier_chunks).astype(np.int32)
    local = np.arange(historical_chunks * chunk_size, prompt_length, dtype=np.int64)
    return {"outlier_chunk_ids": outliers, "local_token_positions": local,
            "generated_counts": generated, "kv_offsets": offsets,
            "generated_token_ranges": np.stack((np.full_like(generated, prompt_length), offsets), axis=1),
            "resident_token_counts": outlier_chunks * chunk_size + len(local) + generated}


def add_full_working_set_statistics(overlap, residents, chunk_size, selected_chunks):
    """Include outliers, local prompt tokens and all generated KV states.

    Sets grow with decoding. Retention therefore uses the EARLIER set size;
    the later set's newly appended lag tokens only enlarge the Jaccard union.
    """
    starts, lags = overlap["start_steps"], overlap["lags"]
    resident_counts = np.asarray(residents["resident_token_counts"], dtype=np.int64)
    dynamic_tokens = selected_chunks * chunk_size
    origin_residents = resident_counts[starts][None, None, :, None, None]
    later_residents = resident_counts[starts[None, :] + lags[:, None]][None, :, :, None, None]
    dynamic_intersections = overlap["intersection_counts"].astype(np.int64) * chunk_size
    full_intersections = dynamic_intersections + origin_residents
    earlier_sizes = dynamic_tokens + origin_residents
    unions = 2 * dynamic_tokens - dynamic_intersections + later_residents
    retention = full_intersections / earlier_sizes
    jaccard = full_intersections / unions
    mask = overlap["shared_start_valid"][:, None, :, None, None]
    denominator = overlap["per_request_valid_start_count"][:, None, None, None]
    mean_shape = (retention.shape[0], retention.shape[1], retention.shape[3], retention.shape[4])
    means = np.full(mean_shape, np.nan, dtype=np.float64)
    jaccard_means = np.full(mean_shape, np.nan, dtype=np.float64)
    np.divide((retention * mask).sum(2), denominator, out=means, where=denominator > 0)
    np.divide((jaccard * mask).sum(2), denominator, out=jaccard_means, where=denominator > 0)
    overlap.update(full_intersection_tokens=full_intersections.astype(np.int32),
        full_retention=retention, full_jaccard=jaccard,
        full_working_set_sizes=dynamic_tokens + resident_counts,
        full_per_request_layer_head_lag_mean=np.moveaxis(means, 1, -1),
        full_per_request_lag_mean=means.mean(axis=(2, 3)),
        full_per_request_layer_lag_mean=np.moveaxis(means.mean(axis=3), 1, -1),
        full_per_request_lag_jaccard_mean=jaccard_means.mean(axis=(2, 3)))


def summarize_requests(requests, lags, num_layers, num_heads):
    """Aggregate requests equally; retain site-weighted means separately."""
    full = bool(requests) and all("full_retention_mean" in request for request in requests)
    result = {"request_count": len(requests),
              "primary_metric": "full_retention_earlier_set_denominator" if full else "dynamic_overlap_fraction",
              "requests_with_valid_starts": sum(r["valid_start_count"] > 0 for r in requests),
              "valid_start_count": sum(r["valid_start_count"] for r in requests),
              "per_lag": {}}
    for index, lag in enumerate(lags):
        active = [r for r in requests if r["valid_start_count"] > 0]
        mean_key = "full_retention_mean" if full else "overlap_mean"
        jaccard_key = "full_jaccard_mean" if full else "jaccard_mean"
        overlap = np.asarray([r[mean_key][index] for r in active], dtype=np.float64)
        jaccard = np.asarray([r[jaccard_key][index] for r in active], dtype=np.float64)
        weights = np.asarray([r["valid_start_count"] for r in active], dtype=np.float64)
        result["per_lag"][str(lag)] = {
            "request_macro_mean": float(overlap.mean()) if len(active) else None,
            "request_mean_p10": float(np.quantile(overlap, .1)) if len(active) else None,
            "request_mean_p50": float(np.quantile(overlap, .5)) if len(active) else None,
            "request_mean_p90": float(np.quantile(overlap, .9)) if len(active) else None,
            "pair_site_weighted_mean": float(np.average(overlap, weights=weights)) if len(active) else None,
            "jaccard_request_macro_mean": float(jaccard.mean()) if len(active) else None,
            "dynamic_request_macro_mean": float(np.mean([r["overlap_mean"][index] for r in active])) if active else None,
            "dynamic_jaccard_request_macro_mean": float(np.mean([r["jaccard_mean"][index] for r in active])) if active else None,
            "valid_request_layer_head_origin_pairs": result["valid_start_count"] * num_layers * num_heads,
            "request_count": len(active),
        }
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model", default="gradient_llama3", choices=("gradient_llama3",))
    parser.add_argument("--model-path", default="weights/Llama-3-8B-Instruct-Gradient-1048k")
    parser.add_argument("--data-root", default="data/ruler/data")
    parser.add_argument("--task", default="qa_2")
    parser.add_argument("--response-style", "--prompt-style", dest="response_style",
                        choices=("original", "explanatory"), default="explanatory")
    parser.add_argument("--source-length", type=int, default=15104)
    parser.add_argument("--prompt-length", type=int, default=15360)
    parser.add_argument("--population-size", type=int, default=32)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--rank", type=int, default=160)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--lags", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate-groups", choices=("first", "all"), default="first",
                        help="Exact-prefill unrecorded replay control; the first group is mandatory")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.population_size < 1 or args.population_size % args.batch_size:
        parser.error("Population must contain an integer number of full physical batches")
    if args.sample_offset < 0 or args.warmup_steps < 0 or args.sample_steps < 1:
        parser.error("Use nonnegative offsets/warmup and at least one sampled origin")
    if not args.lags or min(args.lags) < 1 or len(set(args.lags)) != len(args.lags):
        parser.error("Lags must be distinct positive integers")
    args.lags.sort()
    if args.chunk_size != 8 or args.budget not in (1024, 2048):
        parser.error("Use validated native chunk8 and budget1024/2048 configurations")
    if args.prompt_length <= args.budget or args.source_length < 1 or args.rank < 1:
        parser.error("Invalid prompt/source length or rank")
    return args


def selector_counts(cache):
    return {"checks": int(cache._selector.checks), "refreshes": int(cache._selector.refreshes)}


def check_decode_counts(cache, before, steps):
    after = selector_counts(cache)
    delta = {name: after[name] - before[name] for name in before}
    expected = steps * cache.num_layers
    if delta != {"checks": expected, "refreshes": expected}:
        raise AssertionError(f"Baseline did not refresh at every layer-step: {delta}, expected {expected}")
    return {"before": before, "after": after, "delta": delta,
            "expected_each": expected, "all_layer_steps_fresh": True}


def native_metadata():
    from kernels import shadowkv
    path = Path(shadowkv.__file__).resolve()
    return {"shadowkv": {"path": str(path), "sha256": file_sha(path),
                         "bytes": path.stat().st_size}}


def model_asset_metadata(path):
    root = Path(path)
    names = ("config.json", "generation_config.json", "tokenizer_config.json",
             "special_tokens_map.json", "model.safetensors.index.json")
    return {"path": str(root), "small_file_sha256": {
        name: file_sha(root / name) for name in names if (root / name).is_file()},
        "weight_files": [{"name": p.name, "bytes": p.stat().st_size}
                         for p in sorted(root.glob("*.safetensors"))],
        "weight_payloads_rehashed": False}


def run_group(model, prompts, inputs, args, group_index, fingerprint):
    import torch
    from benchmarks.common import seed_everything
    from benchmarks.observations_point import PrefillSnapshot
    from benchmarks.observations_run import valid_prediction_mask

    relative = Path("groups") / f"g{group_index:03d}.json"
    path = args.output_root / relative
    raw_path = path.with_suffix(".raw.npz")
    overlap_path = path.with_suffix(".overlap.npz")
    offset = group_index * args.batch_size
    population_indices = list(range(offset, offset + args.batch_size))
    source_positions = [args.sample_offset + index for index in population_indices]
    records = inputs["records"][offset:offset + args.batch_size]
    steps = args.warmup_steps + args.sample_steps + max(args.lags)
    starts = np.arange(args.warmup_steps, args.warmup_steps + args.sample_steps, dtype=np.int64)
    result = {"format_version": 1, "status": "running", "stage": "prefill",
              "group_index": group_index, "pid": os.getpid(), "started_at": time.time(),
              "args": vars(args), "source_sha256": fingerprint,
              "global_request_indices": population_indices, "source_row_positions": source_positions,
              "inputs": {**inputs, "records": records}, "total_inference_steps": steps,
              "start_steps": starts.tolist(), "valid_for_speed_conclusions": False,
              "lifecycle": {"weights_reloaded": False, "fresh_prefill": True,
                            "batch_prefill_clears_cache": True, "seed_reset_before_group": args.seed}}
    write_json(path, result)
    snapshot = None
    cache = model.kv_cache
    try:
        seed_everything(args.seed)
        torch.cuda.synchronize(model.device)
        initial_logits = model.batch_prefill(prompts[offset:offset + args.batch_size].to(model.device))
        if cache.kv_offset != args.prompt_length or cache.prefilled_batch != args.batch_size:
            raise AssertionError("Fresh prefill did not cover this complete physical batch")
        if cache.decode_tokens_seen != 0 or cache.gen_offset != 0 or selector_counts(cache) != {"checks": 0, "refreshes": 0}:
            raise AssertionError("Decode state was not reset by the fresh baseline prefill")
        cache.H2D()
        generated_slots = cache.k_cache_buffer.shape[-2] - cache.sparse_end
        if steps > generated_slots:
            raise ValueError(f"Need {steps} generated-token slots; original cache provides {generated_slots}")
        result["cache"] = {
            "type": type(cache).__name__, "method": cache.method_name,
            "num_layers": cache.num_layers, "num_kv_heads": cache.num_key_value_heads,
            "num_query_heads": cache.num_attention_heads,
            "query_heads_per_kv_head": cache.num_key_value_groups,
            "select_sets": cache.select_sets, "chunk_size": cache.chunk_size,
            "historical_chunks": cache.chunks, "candidate_chunks": cache.k_landmark_idx.shape[-1],
            "outlier_chunks": cache.outlier_chunk, "local_tokens": cache.prefill_local,
            "generated_slots": generated_slots, "sparse_start": cache.sparse_start,
            "sparse_end": cache.sparse_end,
            "uniform_independent_set_expected_overlap_fraction": cache.select_sets / cache.k_landmark_idx.shape[-1],
            "query_aggregation": "maximum landmark-softmax score over query heads sharing a KV head",
            "index_semantics": "original prompt chunk ID after landmark-index gather, before physical cache reorder",
            "dynamic_excluded_regions": ["outlier chunks", "resident local prompt tail", "generated-token cache"],
            "full_included_regions": ["selected historical chunks", "outlier chunks",
                                      "resident local prompt tail", "generated-token cache through this query"],
        }
        if cache.k_landmark_idx.shape[-1] != cache.chunks - cache.outlier_chunk:
            raise AssertionError("Landmark candidates do not match the historical minus outlier region")
        candidates = cache.k_landmark_idx.permute(1, 0, 2, 3).cpu().numpy().astype(np.int32)
        initial_token = initial_logits[:, -1].argmax(-1, keepdim=True)
        del initial_logits
        validation_required = args.validate_groups == "all" or group_index == 0
        if validation_required:
            snapshot = PrefillSnapshot(cache, path.with_suffix(".snapshot"))
            result["snapshot"] = {"storage": snapshot.storage, "bytes": snapshot.bytes}
        result["stage"] = "recorded_free_generation"
        write_json(path, result)
        # Producer and consumer use the current stream. The copy is queued
        # before the next inference can overwrite any layer's selected indices.
        raw_gpu = torch.empty((steps, *cache.selected_chunk_idx.shape), device=model.device,
                              dtype=cache.selected_chunk_idx.dtype)
        tokens = [initial_token]
        generated_counts, kv_offsets = [], []
        before = selector_counts(cache)
        for step in range(steps):
            logits = model.inference(tokens[-1], model.get_ctx(tokens[-1]))[:, -1]
            raw_gpu[step].copy_(cache.selected_chunk_idx, non_blocking=True)
            tokens.append(logits.argmax(-1, keepdim=True))
            generated_counts.append(int(cache.gen_offset))
            kv_offsets.append(int(cache.kv_offset))
        torch.cuda.synchronize(model.device)
        result["recorded_selector_validation"] = check_decode_counts(cache, before, steps)
        frozen = torch.cat(tokens, dim=1)
        prefix = frozen.cpu().numpy()
        selected = raw_gpu.permute(2, 0, 1, 3, 4).contiguous().cpu().numpy().astype(np.int32)
        del raw_gpu, logits, tokens
        eos_ids = sorted({int(value) for value in (model.tokenizer.eos_token_id,
            model.tokenizer.convert_tokens_to_ids("<|eot_id|>")) if value is not None})
        valid = valid_prediction_mask(frozen.cpu(), eos_ids).numpy()
        result["validation"] = {"required": validation_required,
            "scope": "all decode argmax predictions in this physical group" if validation_required else "not replayed",
            "full_logits_compared": False, "is_task_accuracy_validation": False,
            "same_prefill_snapshot": validation_required, "method_or_kernel_hooks_installed": False}
        if validation_required:
            result["stage"] = "unrecorded_same_prefix_control"
            write_json(path, result)
            snapshot.restore(cache)
            before = selector_counts(cache)
            predictions = []
            for step in range(steps):
                token = frozen[:, step:step + 1]
                logits = model.inference(token, model.get_ctx(token))[:, -1]
                predictions.append(logits.argmax(-1))
            torch.cuda.synchronize(model.device)
            unrecorded = torch.stack(predictions, dim=1).cpu().numpy()
            same = unrecorded == prefix[:, 1:]
            unequal = np.argwhere(~same)
            first = None
            if len(unequal):
                request, step = min(unequal.tolist(), key=lambda item: (item[1], item[0]))
                first = {"global_request_index": offset + request, "step": step,
                         "recorded_token": int(prefix[request, step + 1]),
                         "unrecorded_token": int(unrecorded[request, step])}
            result["validation"].update(
                argmax_equal=bool(same.all()), compared_prediction_count=int(same.size),
                first_divergence=first, recorded_argmax_sha256=array_sha(prefix[:, 1:]),
                unrecorded_argmax_sha256=array_sha(unrecorded),
                selector=check_decode_counts(cache, before, steps))
            if not same.all():
                raise AssertionError("Read-only index recording changed argmax predictions in the control group")
            snapshot.close()
            snapshot = None
            del predictions, unrecorded, logits
        del frozen
        result["stage"] = "cpu_set_statistics"
        write_json(path, result)
        overlap, index_validation = overlap_arrays(selected, candidates, cache.chunks, valid, starts, args.lags)
        residents = resident_arrays(candidates, cache.chunks, cache.outlier_chunk,
            cache.chunk_size, args.prompt_length, generated_counts, kv_offsets)
        if len(residents["local_token_positions"]) != cache.prefill_local:
            raise AssertionError("Resident local positions disagree with the cache's actual prefill tail")
        add_full_working_set_statistics(overlap, residents, cache.chunk_size, cache.select_sets)
        result["index_validation"] = index_validation
        result["resident_validation"] = {"outliers_from_exact_landmark_complement": True,
            "local_positions_match_prefill_tail": True, "actual_gen_offset_checked_at_every_step": True,
            "actual_kv_offset_checked_at_every_step": True,
            "full_set_size_by_step": overlap["full_working_set_sizes"].tolist(),
            "retention_denominator": "earlier working set, including its generated KV tokens",
            "resident_intersection_rule": "all earlier residents persist at the later endpoint",
            "generated_token_range_semantics": "half-open original sequence position range [prompt_length,kv_offset)"}
        np.savez_compressed(raw_path, selected_chunk_ids=selected, candidate_chunk_ids=candidates,
            prefix_tokens=prefix, valid_query_mask=valid, step_indices=np.arange(steps, dtype=np.int64),
            start_steps=starts, shared_start_valid=overlap["shared_start_valid"],
            global_request_indices=np.asarray(population_indices, dtype=np.int64),
            source_row_positions=np.asarray(source_positions, dtype=np.int64),
            lags=np.asarray(args.lags, dtype=np.int64),
            full_working_set_sizes=overlap["full_working_set_sizes"], **residents)
        np.savez_compressed(overlap_path, **overlap)
        result["artifacts"] = {
            "raw": {"path": str(raw_path.relative_to(args.output_root)), "sha256": file_sha(raw_path),
                    "selected_shape": list(selected.shape), "selected_dtype": str(selected.dtype),
                    "selected_array_sha256": array_sha(selected),
                    "candidate_array_sha256": array_sha(candidates),
                    "prefix_array_sha256": array_sha(prefix)},
            "overlap": {"path": str(overlap_path.relative_to(args.output_root)), "sha256": file_sha(overlap_path),
                        "intersection_shape": list(overlap["intersection_counts"].shape)},
        }
        requests = []
        for local, record in enumerate(records):
            requests.append({"global_request_index": offset + local,
                "source_row_position": source_positions[local], "source_index": record["source_index"],
                "input_sha256": record["sha256"], "prefix_sha256": array_sha(prefix[local]),
                "valid_query_count": int(valid[local].sum()),
                "valid_start_count": int(overlap["per_request_valid_start_count"][local]),
                "overlap_mean": finite_list(overlap["per_request_lag_mean"][local]),
                "jaccard_mean": finite_list(overlap["per_request_lag_jaccard_mean"][local]),
                "per_layer_lag_mean": finite_list(overlap["per_request_layer_lag_mean"][local]),
                "full_retention_mean": finite_list(overlap["full_per_request_lag_mean"][local]),
                "full_jaccard_mean": finite_list(overlap["full_per_request_lag_jaccard_mean"][local]),
                "full_per_layer_lag_mean": finite_list(overlap["full_per_request_layer_lag_mean"][local])})
        result["requests"] = requests
        result["eos"] = {"eos_token_ids": eos_ids,
            "validity_definition": "query is valid only while its consumed prefix has not emitted EOS/EOT",
            "shared_origin_rule": "origin and every requested lag endpoint must all be valid",
            "valid_query_count_per_request": valid.sum(-1).tolist(),
            "valid_start_count_per_request": overlap["per_request_valid_start_count"].tolist(),
            "zero_valid_requests_excluded_from_means": True,
            "generation_continues_to_fixed_length_for_raw_storage": True}
        result["summary"] = summarize_requests(requests, args.lags, cache.num_layers, cache.num_key_value_heads)
        result.update(status="completed", stage="completed", finished_at=time.time())
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(), finished_at=time.time())
        raise
    finally:
        try:
            torch.cuda.synchronize(model.device)
            if snapshot is not None:
                snapshot.close()
            result["lifecycle"].update(device_drained_before_group_release=True, snapshot_closed=True)
        finally:
            write_json(path, result)
    return {"group_index": group_index, "path": str(relative), "sha256": file_sha(path),
            "raw_path": str(raw_path.relative_to(args.output_root)), "raw_sha256": file_sha(raw_path),
            "overlap_path": str(overlap_path.relative_to(args.output_root)), "overlap_sha256": file_sha(overlap_path),
            "status": result["status"], "global_request_indices": population_indices,
            "summary": result["summary"], "validation": result["validation"],
            "requests": result["requests"], "artifacts": result["artifacts"], "cache": result["cache"]}


def run(args):
    import torch
    from benchmarks.common import seed_everything
    from benchmarks.observations_run import load_prompts, source_fingerprint
    from models import choose_model_class
    from models.kv_cache import ShadowKVCache_CPU
    from models.methods import SelectionPolicy

    manifest_path = args.output_root / "manifest.json"
    if manifest_path.exists() or (args.output_root / "groups").exists():
        raise FileExistsError("Use a new output root; existing runs are never overwritten or implicitly resumed")
    seed_everything(args.seed)
    torch.cuda.set_device(0)
    steps = args.warmup_steps + args.sample_steps + max(args.lags)
    fingerprint = source_fingerprint()
    result = {"format_version": 1, "status": "running", "stage": "load_model",
        "args": vars(args), "argv": sys.argv, "pid": os.getpid(), "started_at": time.time(),
        "method": "ShadowKV_CPU", "source_sha256": fingerprint,
        "hardware": {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
                     "torch": torch.__version__, "cuda": torch.version.cuda,
                     "cpu_affinity": sorted(os.sched_getaffinity(0)),
                     "environment": {key: os.environ.get(key) for key in (
                         "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES")}},
        "protocol": {"total_inference_steps": steps,
            "start_steps": list(range(args.warmup_steps, args.warmup_steps + args.sample_steps)),
            "generation": "baseline greedy free generation independently within each physical batch",
            "same_origins_for_all_lags": True,
            "primary_metric": "full retention: intersect all attended token positions, divided by the earlier set size",
            "full_set": "dynamic retrieved historical chunks + resident outlier chunks + local prompt tail + generated tokens appended through this query",
            "full_jaccard": "full token-position intersection divided by full token-position union",
            "dynamic_overlap_fraction": "intersection selected chunk count divided by fixed retrieval set size K",
            "dynamic_jaccard": "intersection selected chunk count divided by union chunk count (2K minus intersection)",
            "token_equivalence": "Dynamic selected chunks contain disjoint chunk_size prompt tokens, so their chunk/token fractions match; the full statistic also includes all residents and generated tokens",
            "primary_aggregation": "mean over valid starts, layers and KV heads within request, then equal request mean",
            "uncertainty_note": "Request quantiles are descriptive dispersion; no IID confidence interval",
            "is_dense_attention_topk": False, "valid_for_speed_conclusions": False,
            "is_task_accuracy_evaluation": False},
        "groups": []}
    write_json(manifest_path, result)
    try:
        model = choose_model_class(args.model)(model_name=args.model_path, model_key=args.model,
            device="cuda:0", batch_size=args.batch_size, max_length=args.prompt_length + steps + 8,
            method="ShadowKV_CPU", sparse_budget=args.budget, rank=args.rank, chunk_size=args.chunk_size)
        cache = model.kv_cache
        if type(cache) is not ShadowKVCache_CPU or cache.method_config.selection_policy is not SelectionPolicy.ALWAYS:
            raise AssertionError("This diagnostic requires the unchanged, always-refresh ShadowKV CPU cache")
        if hasattr(cache, "observer") or hasattr(cache, "_pending"):
            raise AssertionError("An instrumented/adaptive cache must not replace the baseline")
        result["native_binaries"] = native_metadata()
        result["model_assets"] = model_asset_metadata(args.model_path)
        prompts, inputs = load_prompts(model.tokenizer, args.data_root, args.task,
            args.source_length, args.prompt_length, args.population_size, args.sample_offset, args.response_style)
        result["inputs"] = inputs
        result["input_file_sha256"] = file_sha(inputs["file"])
        result["stage"] = "groups"
        write_json(manifest_path, result)
        for group_index in range(args.population_size // args.batch_size):
            print(json.dumps({"stage": "group_start", "group": group_index,
                              "groups": args.population_size // args.batch_size}), flush=True)
            group = run_group(model, prompts, inputs, args, group_index, fingerprint)
            result["groups"].append(group)
            write_json(manifest_path, result)
            gc.collect()
            print(json.dumps({"stage": "group_completed", "group": group_index,
                              "summary": group["summary"]}), flush=True)
        requests = [request for group in result["groups"] for request in group["requests"]]
        if [request["global_request_index"] for request in requests] != list(range(args.population_size)):
            raise AssertionError("The complete population was not recorded exactly once")
        if source_fingerprint() != fingerprint:
            raise AssertionError("Source changed during recording")
        if native_metadata() != result["native_binaries"]:
            raise AssertionError("Native binary changed during recording")
        result["summary"] = summarize_requests(requests, args.lags, cache.num_layers, cache.num_key_value_heads)
        result["requests"] = requests
        result.update(status="completed", stage="completed", finished_at=time.time())
        write_json(manifest_path, result)
        print(json.dumps({"status": "completed", "manifest": str(manifest_path),
                          "summary": result["summary"]}, indent=2), flush=True)
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc(), finished_at=time.time())
        write_json(manifest_path, result)
        raise


if __name__ == "__main__":
    run(parse_args())
