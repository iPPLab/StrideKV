"""Independently audit real retrieval records with expanded Python token sets.

Run on the remote CPU after the complete collector manifest is available.
This imports neither the collector nor any model/CUDA library. Full-set and
dynamic intersections are computed from original IDs, without using the
collector's analytical resident-contribution formula as an oracle.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checked_artifact(root, value, digest):
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    require(path.is_file(), f"Missing artifact: {path}")
    require(sha256(path) == digest, f"Artifact SHA256 mismatch: {path}")
    return path


def compare_float(recorded, expected, name, tolerance=1e-12):
    actual = float(recorded)
    require(math.isfinite(actual) and abs(actual - expected) <= tolerance,
            f"{name}: recorded={actual}, independent={expected}")


def expanded(chunks, chunk_size):
    return {int(chunk) * chunk_size + offset
            for chunk in chunks for offset in range(chunk_size)}


def audit_group(root, entry, rng, sites_per_group):
    group_path = checked_artifact(root, entry["path"], entry["sha256"])
    group = json.loads(group_path.read_text())
    require(group.get("status") == group.get("stage") == "completed", "Incomplete group")
    require(group["recorded_selector_validation"]["all_layer_steps_fresh"] is True,
            "Fresh baseline retrieval was not verified")
    require(group["valid_for_speed_conclusions"] is False, "Unexpected experiment type")
    if group["validation"]["required"]:
        require(group["validation"].get("argmax_equal") is True,
                "Unrecorded same-prefix replay did not pass")
    raw_entry, stats_entry = (group["artifacts"][key] for key in ("raw", "overlap"))
    raw_path = checked_artifact(root, raw_entry["path"], raw_entry["sha256"])
    stats_path = checked_artifact(root, stats_entry["path"], stats_entry["sha256"])
    cache = group["cache"]
    prompt_length = int(group["args"]["prompt_length"])
    chunk_size, k = int(cache["chunk_size"]), int(cache["select_sets"])
    history, outlier_count = int(cache["historical_chunks"]), int(cache["outlier_chunks"])
    with np.load(raw_path, allow_pickle=False) as raw, np.load(stats_path, allow_pickle=False) as stats:
        selected = raw["selected_chunk_ids"]
        candidates, outliers = raw["candidate_chunk_ids"], raw["outlier_chunk_ids"]
        prefix, valid = raw["prefix_tokens"], raw["valid_query_mask"]
        starts, lags = raw["start_steps"], raw["lags"]
        counts, offsets = raw["generated_counts"], raw["kv_offsets"]
        ranges, local = raw["generated_token_ranges"], raw["local_token_positions"]
        ids = raw["global_request_indices"]
        batch, steps, layers, heads, selected_k = selected.shape
        for name, array in (("selected", selected), ("candidates", candidates), ("outliers", outliers),
                            ("prefix", prefix), ("starts", starts), ("lags", lags),
                            ("generated counts", counts), ("offsets", offsets), ("ranges", ranges),
                            ("local positions", local), ("request IDs", ids)):
            require(array.dtype.kind in "iu", f"{name} must contain integer IDs/coordinates")
        require(valid.dtype.kind == "b", "Query validity must be boolean")
        require(selected_k == k and k * chunk_size == group["args"]["budget"], "Budget mismatch")
        require((batch, layers, heads) == (group["args"]["batch_size"],
                cache["num_layers"], cache["num_kv_heads"]), "Recorded shape mismatch")
        require(candidates.shape == (batch, layers, heads, history - outlier_count), "Candidate shape")
        require(outliers.shape == (batch, layers, heads, outlier_count), "Outlier shape")
        require(prefix.shape == (batch, steps + 1), "Prefix must include initial token and every prediction")
        require(valid.shape == (batch, steps), "Query validity shape")
        require(np.array_equal(raw["step_indices"], np.arange(steps)), "Step numbering")
        require(np.array_equal(counts, np.arange(1, steps + 1)), "Generated count off-by-one")
        require(np.array_equal(offsets, prompt_length + np.arange(1, steps + 1)), "KV offset mismatch")
        require(np.array_equal(ranges[:, 0], np.full(steps, prompt_length)), "Generated range lower bounds")
        require(np.array_equal(ranges[:, 1], offsets), "Generated range upper bounds")
        require(np.array_equal(local, np.arange(history * chunk_size, prompt_length)), "Local tail positions")
        require(len(local) == cache["local_tokens"], "Actual local-tail count")
        require(np.array_equal(ids, group["global_request_indices"]), "Request mapping")
        require(np.array_equal(starts, np.arange(group["args"]["warmup_steps"],
                group["args"]["warmup_steps"] + group["args"]["sample_steps"])), "Anchor steps")
        require(np.array_equal(lags, group["args"]["lags"]), "Lag list")
        require(int(starts[-1]) + int(max(lags)) < steps, "Missing final lag endpoint")
        # This independently implements consumed-prefix validity. If x_e is
        # the first EOS, call e-1 may predict it, while call e is excluded.
        eos_ids = set(group["eos"]["eos_token_ids"])
        expected_valid = np.zeros((batch, steps), dtype=bool)
        first_eos = []
        for request in range(batch):
            eos = next((index for index, token in enumerate(prefix[request])
                        if int(token) in eos_ids), None)
            stop = min(steps, eos) if eos is not None else steps
            expected_valid[request, :stop] = True
            first_eos.append(eos)
        require(np.array_equal(valid, expected_valid), "EOS/query validity off-by-one")
        shared = np.asarray([[bool(expected_valid[request, int(start)]) and
                              all(expected_valid[request, int(start + lag)] for lag in lags)
                              for start in starts] for request in range(batch)], dtype=bool)
        require(np.array_equal(shared, raw["shared_start_valid"]), "Raw shared EOS anchors")
        require(np.array_equal(shared, stats["shared_start_valid"]), "Statistic shared EOS anchors")
        require(np.array_equal(shared.sum(1), stats["per_request_valid_start_count"]), "Valid origin counts")
        require(np.array_equal(starts, stats["start_steps"]) and np.array_equal(lags, stats["lags"]),
                "Raw/statistic origin mapping")
        statistic_shape = (batch, len(lags), len(starts), layers, heads)
        for name in ("intersection_counts", "full_intersection_tokens", "full_retention",
                     "full_jaccard", "overlap_fraction", "jaccard"):
            require(stats[name].shape == statistic_shape, f"Statistic shape: {name}")
        expected_sizes = k * chunk_size + outlier_count * chunk_size + len(local) + np.arange(1, steps + 1)
        require(np.array_equal(raw["full_working_set_sizes"], expected_sizes), "Raw full sizes")
        require(np.array_equal(stats["full_working_set_sizes"], expected_sizes), "Statistic full sizes")
        require(np.array_equal(raw["resident_token_counts"], expected_sizes - k * chunk_size), "Resident counts")
        universe = set(range(history))
        for request in range(batch):
            for layer in range(layers):
                for head in range(heads):
                    candidate = set(map(int, candidates[request, layer, head]))
                    outlier = set(map(int, outliers[request, layer, head]))
                    require(len(candidate) == history - outlier_count and len(outlier) == outlier_count,
                            "Duplicate candidate/outlier IDs")
                    require(not candidate & outlier and candidate | outlier == universe,
                            "Outliers are not exactly the historical candidate complement")
        # Choose valid sites without replacement from request/anchor/layer/head
        # positions. Every chosen origin is audited at EVERY configured lag.
        origins = np.argwhere(shared)
        available = len(origins) * layers * heads
        require(available > 0, "No valid sites to audit; do not report a vacuous pass")
        samples = []
        for flat in np.sort(rng.choice(available, size=min(sites_per_group, available), replace=False)):
            origin_index, remainder = divmod(int(flat), layers * heads)
            layer, head = divmod(remainder, heads)
            request, anchor_index = map(int, origins[origin_index])
            start = int(starts[anchor_index])
            candidate = set(map(int, candidates[request, layer, head]))
            outlier_tokens = expanded(outliers[request, layer, head], chunk_size)
            local_tokens = set(map(int, local))
            def actual_set(step):
                chunks = set(map(int, selected[request, step, layer, head]))
                require(len(chunks) == k and chunks <= candidate, "Sampled dynamic uniqueness/membership")
                dynamic = expanded(chunks, chunk_size)
                generated = set(range(int(ranges[step, 0]), int(ranges[step, 1])))
                parts = (dynamic, outlier_tokens, local_tokens, generated)
                for index, part in enumerate(parts):
                    require(all(not part & other for other in parts[index + 1:]), "Token regions overlap")
                full = set().union(*parts)
                require(len(full) == int(expected_sizes[step]), "Explicit token-set size")
                return chunks, dynamic, full
            earlier_chunks, earlier_dynamic, earlier = actual_set(start)
            pairs = []
            for lag_index, lag_value in enumerate(lags):
                lag = int(lag_value)
                later_chunks, later_dynamic, later = actual_set(start + lag)
                dynamic_intersection = len(earlier_chunks & later_chunks)
                intersection, union = len(earlier & later), len(earlier | later)
                address = (request, lag_index, anchor_index, layer, head)
                require(int(stats["intersection_counts"][address]) == dynamic_intersection, "Dynamic intersection")
                require(len(earlier_dynamic & later_dynamic) == dynamic_intersection * chunk_size,
                        "Chunk/token intersection correspondence")
                require(int(stats["full_intersection_tokens"][address]) == intersection, "Full intersection")
                compare_float(stats["full_retention"][address], intersection / len(earlier), "Full retention")
                compare_float(stats["full_jaccard"][address], intersection / union, "Full Jaccard")
                compare_float(stats["overlap_fraction"][address], dynamic_intersection / k,
                              "Dynamic retention", tolerance=1e-7)
                compare_float(stats["jaccard"][address], len(earlier_dynamic & later_dynamic) /
                              len(earlier_dynamic | later_dynamic), "Dynamic Jaccard", tolerance=1e-7)
                pairs.append({"lag": lag, "dynamic_intersection_chunks": dynamic_intersection,
                              "full_intersection_tokens": intersection, "full_union_tokens": union,
                              "earlier_size": len(earlier), "later_size": len(later),
                              "full_retention": intersection / len(earlier), "full_jaccard": intersection / union})
            samples.append({"request": int(ids[request]), "layer": layer, "kv_head": head,
                            "anchor": start, "pairs": pairs})
        return {"group_index": int(group["group_index"]), "status": "passed",
                "group_json_sha256": entry["sha256"], "raw_sha256": raw_entry["sha256"],
                "statistics_sha256": stats_entry["sha256"], "request_indices": ids.tolist(),
                "valid_anchors_per_request": shared.sum(1).tolist(), "first_eos_prefix_index": first_eos,
                "sampled_sites": len(samples), "checked_pairs": len(samples) * len(lags),
                "shape": list(selected.shape), "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sites-per-group", type=int, default=16)
    args = parser.parse_args()
    require(args.sites_per_group > 0, "sites-per-group must be positive")
    root = args.root.resolve()
    output = args.output or root / "audit.json"
    result = {"status": "running", "started_at": time.time(), "seed": args.seed,
              "sites_per_group": args.sites_per_group, "script_sha256": sha256(__file__),
              "oracle": "Independent explicit Python token-set expansion and intersection/union",
              "sampling": "Seeded without replacement over valid request/anchor/layer/head sites; all lags per site",
              "scope": "Sampled true retrieval IDs plus complete offset/EOS/candidate-complement metadata checks",
              "not_claimed": "No new model generation, throughput measurement, full-logit equivalence or exhaustive set audit",
              "groups": []}
    try:
        manifest_path = root / "manifest.json"
        result["manifest_sha256"] = sha256(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        require(manifest.get("status") == manifest.get("stage") == "completed", "Manifest is not complete")
        require(manifest.get("method") == "ShadowKV_CPU", "Unexpected baseline method")
        expected_groups = manifest["args"]["population_size"] // manifest["args"]["batch_size"]
        groups = sorted(manifest["groups"], key=lambda item: item["group_index"])
        require([item["group_index"] for item in groups] == list(range(expected_groups)), "Missing/duplicate groups")
        rng = np.random.default_rng(args.seed)
        for entry in groups:
            result["groups"].append(audit_group(root, entry, rng, args.sites_per_group))
            save(output, result)
        ids = [request for group in result["groups"] for request in group["request_indices"]]
        require(ids == list(range(manifest["args"]["population_size"])), "Incomplete/duplicate request coverage")
        require(sha256(manifest_path) == result["manifest_sha256"], "Manifest changed during audit")
        result.update(status="passed", checked_groups=len(groups), checked_requests=len(ids),
                      checked_pairs=sum(group["checked_pairs"] for group in result["groups"]))
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        result["finished_at"] = time.time()
        save(output, result)
    print(json.dumps({key: result[key] for key in ("status", "checked_groups", "checked_requests", "checked_pairs")}))


if __name__ == "__main__":
    main()
