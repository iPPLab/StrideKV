#!/usr/bin/env python3
"""Validate paired QA2 free-running fidelity runs and generate Table 9 summaries."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.metrics import postprocess_pred, string_match_part

METHODS = ("ShadowKV_CPU", "StrideKV")
DEFAULT_STEPS = 58
BINS = ((1, 10), (11, 20), (21, 40), (41, 58))


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def token_ids(value) -> bool:
    return isinstance(value, list) and all(type(token) is int and token >= 0 for token in value)


def validate_request(request, expected, eos, steps=DEFAULT_STEPS):
    rid = expected["source_index"]
    require(
        type(request["request_id"]) is int and request["request_id"] == rid,
        f"Wrong request or request order at source index {rid}",
    )
    require(
        request["prompt_sha256"] == expected["sha256"] and request["answers"] == expected["answers"],
        f"Prompt or answer identity differs for request {rid}",
    )

    shared = request["shared_prefix"]
    reference = shared["reference_tokens"]
    stride = shared["stride_top1"]
    valid = shared["valid"]
    require(
        token_ids(reference) and len(reference) == steps + 1 and token_ids(stride) and len(stride) == steps,
        f"Invalid shared-prefix token horizons for request {rid}",
    )
    reference_stop = next((step for step, token in enumerate(reference) if token in eos), steps)
    require(
        isinstance(valid, list)
        and all(type(value) is bool for value in valid)
        and valid == [step <= reference_stop for step in range(1, steps + 1)],
        f"Shared-prefix mask differs from first reference EOS for request {rid}",
    )

    free = request["free_running"]
    require(set(free) == set(METHODS), f"Wrong paired methods for request {rid}")
    for method in METHODS:
        record = free[method]
        tokens = record["tokens"]
        stop = record["stop_reason"]
        require(
            token_ids(tokens) and 1 <= len(tokens) <= steps + 1 and tokens[0] == reference[0],
            f"Bad seed or output horizon for {method} request {rid}",
        )
        require(
            token_ids(record["decode_inputs"]) and record["decode_inputs"] == tokens[:-1],
            f"Independent token feedback differs for {method} request {rid}",
        )
        require(not (eos & set(tokens[:-1])), f"Tokens emitted after EOS for {method} request {rid}")
        require(
            stop == ("eos" if tokens[-1] in eos else "length")
            and (stop == "eos" or len(tokens) == steps + 1),
            f"Stop reason or length mismatch for {method} request {rid}",
        )
        score = record["score"]
        prediction = record["prediction"]
        require(
            isinstance(prediction, str)
            and type(score) in (int, float)
            and score == string_match_part(prediction, expected["answers"]),
            f"QA2 score differs for {method} request {rid}",
        )
    baseline = free[METHODS[0]]["tokens"]
    require(baseline == reference[:len(baseline)], f"Baseline teacher/free token mismatch for request {rid}")


def load_records(run: Path):
    manifest_bytes = (run / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    require(
        manifest.get("phase") == "full" and manifest.get("status") == "completed",
        "A completed full run is required for reporting",
    )
    config = manifest["config"]
    batch_size = config["batch_size"]
    steps = config["steps"]
    eos = manifest["eos_token_ids"]
    require(token_ids(eos) and len(eos) == len(set(eos)) >= 1, "Invalid tokenizer EOS IDs")

    cohort = manifest["prompt_metadata"]["records"]
    num_samples = config["num_samples"]
    require(
        len(cohort) == num_samples
        and len({row["sha256"] for row in cohort}) == num_samples
        and all(is_sha256(row["sha256"]) for row in cohort),
        "Invalid prompt cohort metadata in manifest",
    )
    groups = manifest["groups"]
    expected_groups = num_samples // batch_size
    require(
        [item["index"] for item in groups] == list(range(expected_groups)),
        f"Expected all {expected_groups} B{batch_size} groups in order",
    )
    requests = []
    for group_index, item in enumerate(groups):
        name = f"group_{group_index:02d}.json"
        require(item["path"] == name, f"Unexpected group filename for group {group_index}")
        group_bytes = (run / name).read_bytes()
        require(digest(group_bytes) == item["sha256"], f"Group SHA256 mismatch for {name}")
        group = json.loads(group_bytes)
        require(
            group["group_index"] == group_index
            and is_sha256(group["prefill_sha256"])
            and len(group["requests"]) == batch_size,
            f"Invalid paired prefill or batch coverage for {name}",
        )
        if group_index == 0:
            checks = group.get("invariance_checks") or group.get("smoke_checks") or {}
            require(
                all(
                    checks.get(key) is True
                    for key in (
                        "passed",
                        "retired_lane_invariance",
                        "first_refresh_logits_equal",
                        "paired_prefill_unchanged",
                    )
                ),
                "Group 0 lacks successful invariance verification",
            )
        for offset, request in enumerate(group["requests"]):
            validate_request(request, cohort[batch_size * group_index + offset], set(eos), steps=steps)
            requests.append(
                {
                    **request,
                    "group_index": group_index,
                    "prefill_state_id": group["prefill_sha256"],
                    "group_sha256": item["sha256"],
                }
            )
    return manifest, digest(manifest_bytes), requests


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    offset = (len(ordered) - 1) * fraction
    lower = math.floor(offset)
    upper = math.ceil(offset)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (offset - lower)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def mean(values):
    return ratio(sum(values), len(values))


def summarize(values):
    q1, q3 = quantile(values, 0.25), quantile(values, 0.75)
    return {
        "n": len(values),
        "mean": mean(values),
        "median": quantile(values, 0.5),
        "p10": quantile(values, 0.1),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1 if values else None,
        "p90": quantile(values, 0.9),
    }


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for left_pos, left_token in enumerate(left, 1):
        current = [left_pos]
        for right_pos, right_token in enumerate(right, 1):
            current.append(
                min(
                    previous[right_pos] + 1,
                    current[-1] + 1,
                    previous[right_pos - 1] + (left_token != right_token),
                )
            )
        previous = current
    return previous[-1]


def position_counts(length, values):
    matches = [0] * length
    denom = [0] * length
    for sequence in values:
        for index, value in enumerate(sequence):
            if value is not None:
                matches[index] += value
                denom[index] += 1
    return [{"matches": m, "valid": n, "agreement": ratio(m, n)} for m, n in zip(matches, denom)]


def analyze(requests):
    pairs = []
    shared_steps = []
    for request in requests:
        shared = request["shared_prefix"]
        comparison = []
        for step, (base, candidate, valid) in enumerate(
            zip(shared["reference_tokens"][1:], shared["stride_top1"], shared["valid"]), 1
        ):
            match = (base == candidate) if valid else None
            comparison.append(match)
            shared_steps.append(
                {
                    "request_id": request["request_id"],
                    "group_index": request["group_index"],
                    "prompt_sha256": request["prompt_sha256"],
                    "prefill_state_id": request["prefill_state_id"],
                    "group_sha256": request["group_sha256"],
                    "step": step,
                    "teacher_input_token_id": shared["reference_tokens"][step - 1],
                    "shadowkv_top1_token_id": base,
                    "stridekv_top1_token_id": candidate,
                    "valid": valid,
                    "match": match,
                }
            )

        left, right = (request["free_running"][method] for method in METHODS)
        a, b = left["tokens"], right["tokens"]
        overlapping = [x == y for x, y in zip(a, b)]
        first = next((position for position, match in enumerate(overlapping) if not match), None)
        first_terminal_extension = first is None and len(a) != len(b)
        if first_terminal_extension:
            first = min(len(a), len(b))
        a_eos = len(a) - 1 if left["stop_reason"] == "eos" else None
        b_eos = len(b) - 1 if right["stop_reason"] == "eos" else None
        pairs.append(
            {
                "request_id": request["request_id"],
                "group_index": request["group_index"],
                "shared_valid": sum(shared["valid"]),
                "shared_matches": sum(value is True for value in comparison),
                "shared_first_divergence": next(
                    (step for step, match in enumerate(comparison, 1) if match is False), None
                ),
                "shared_per_step": comparison,
                "free_per_step": overlapping,
                "free_first_divergence": first,
                "free_first_divergence_is_terminal_extension": first_terminal_extension,
                "asymmetric_eos": a_eos != b_eos,
                "shadowkv_eos_step": a_eos,
                "stridekv_eos_step": b_eos,
                "exact_match": a == b,
                "normalized_edit_distance": edit_distance(a, b) / max(len(a), len(b), 1),
                "shadowkv_length": len(a),
                "stridekv_length": len(b),
                "length_delta": len(b) - len(a),
                "shadowkv_score": left["score"],
                "stridekv_score": right["score"],
                "score_delta": right["score"] - left["score"],
            }
        )
    return pairs, shared_steps


def shared_summary(pairs):
    observed = [row for row in pairs if row["shared_valid"]]
    divergences = [
        row["shared_first_divergence"]
        for row in observed
        if row["shared_first_divergence"] is not None
    ]
    no_divergence = len(observed) - len(divergences)

    def early(percent):
        return sum(
            row["shared_first_divergence"] is not None
            and 100 * row["shared_first_divergence"] <= percent * row["shared_valid"]
            for row in observed
        )

    valid = sum(row["shared_valid"] for row in pairs)
    matches = sum(row["shared_matches"] for row in pairs)
    return {
        "requests": len(pairs),
        "observed_requests": len(observed),
        "unobserved_requests": len(pairs) - len(observed),
        "valid_positions": valid,
        "matching_positions": matches,
        "agreement": ratio(matches, valid),
        "divergent_requests": len(divergences),
        "no_divergence_requests": no_divergence,
        "no_divergence_rate": ratio(no_divergence, len(observed)),
        "early_10_requests": early(10),
        "early_10_rate": ratio(early(10), len(observed)),
        "early_25_requests": early(25),
        "early_25_rate": ratio(early(25), len(observed)),
        "conditional_first_divergence_steps": summarize(divergences),
    }


def free_summary(pairs):
    first = [row["free_first_divergence"] for row in pairs if row["free_first_divergence"] is not None]
    return {
        "requests": len(pairs),
        "exact_match_requests": sum(row["exact_match"] for row in pairs),
        "exact_match": mean([row["exact_match"] for row in pairs]),
        "normalized_edit_distance": summarize([row["normalized_edit_distance"] for row in pairs]),
        "conditional_first_divergence_steps": summarize(first),
        "divergent_requests": len(first),
        "no_divergence_requests": len(pairs) - len(first),
        "asymmetric_eos_requests": sum(row["asymmetric_eos"] for row in pairs),
        "terminal_extension_first_requests": sum(
            row["free_first_divergence_is_terminal_extension"] for row in pairs
        ),
        "length_delta": summarize([row["length_delta"] for row in pairs]),
        "score_delta": mean([row["score_delta"] for row in pairs]),
        "methods": {
            method: {
                "length": summarize([row[key + "_length"] for row in pairs]),
                "eos_requests": sum(row[key + "_eos_step"] is not None for row in pairs),
                "truncated_requests": sum(row[key + "_eos_step"] is None for row in pairs),
                "qa2_score": mean([row[key + "_score"] for row in pairs]),
            }
            for method, key in zip(METHODS, ("shadowkv", "stridekv"))
        },
    }


def horizon_summary(pairs, free_positions, shared_positions=None, bins=BINS):
    result = []
    for start, end in bins:
        visible = [row for row in pairs if len(row["free_per_step"]) > start]
        matches = sum(row["matches"] for row in free_positions[start:end + 1])
        valid = sum(row["valid"] for row in free_positions[start:end + 1])
        diverged = sum(
            row["free_first_divergence"] is not None and row["free_first_divergence"] <= end
            for row in pairs
        )
        entry = {
            "first_step": start,
            "last_step": end,
            "matching_positions": matches,
            "valid_positions": valid,
            "requests_with_any_paired_position_in_bin": len(visible),
            "position_agreement": ratio(matches, valid),
            "cumulative_first_divergence_requests": diverged,
            "all_paired_requests": len(pairs),
            "cumulative_first_divergence_rate": ratio(diverged, len(pairs)),
        }
        if shared_positions is not None:
            s_matches = sum(row["matches"] for row in shared_positions[start - 1:end])
            s_valid = sum(row["valid"] for row in shared_positions[start - 1:end])
            entry["shared_matching_positions"] = s_matches
            entry["shared_valid_positions"] = s_valid
            entry["shared_position_agreement"] = ratio(s_matches, s_valid)
        result.append(entry)
    return result


def paired_bootstrap(pairs, repetitions, seed):
    """Resample complete request pairs, preserving within-request token dependence."""
    rng = random.Random(seed)
    samples = {}
    for _ in range(repetitions):
        draws = rng.choices(pairs, k=len(pairs))
        a = shared_summary(draws)
        estimates = {
            "shared_position_agreement": a["agreement"],
            "shared_no_divergence": a["no_divergence_rate"],
            "shared_early_10": a["early_10_rate"],
            "shared_early_25": a["early_25_rate"],
            "free_exact_match": mean([row["exact_match"] for row in draws]),
            "mean_normalized_edit_distance": mean([row["normalized_edit_distance"] for row in draws]),
            "mean_length_delta_stride_minus_shadow": mean([row["length_delta"] for row in draws]),
            "mean_qa2_score_delta_stride_minus_shadow": mean([row["score_delta"] for row in draws]),
        }
        for name, value in estimates.items():
            samples.setdefault(name, [])
            if value is not None:
                samples[name].append(value)
    return {
        "resampling_unit": "paired_request",
        "repetitions": repetitions,
        "seed": seed,
        "confidence_level": 0.95,
        "intervals": {
            name: {
                "lower": quantile(values, 0.025),
                "upper": quantile(values, 0.975),
                "defined_replicates": len(values),
            }
            for name, values in samples.items()
        },
    }


def write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def percent(rate):
    return "N/A" if rate is None else f"{100 * rate:.2f}%"


def number(value):
    return "N/A" if value is None else f"{value:.3f}"


def distribution(stats):
    return f"{number(stats['median'])} / [{number(stats['q1'])}, {number(stats['q3'])}]"


def report_markdown(shared, free, bins, bootstrap, manifest, empty):
    n = free["requests"]
    observed = shared["observed_requests"]
    baseline, stride = (free["methods"][method] for method in METHODS)
    free_onset = free["conditional_first_divergence_steps"]
    horizon_rows = "\n".join(
        f"| {row['first_step']}–{row['last_step']} | "
        f"{percent(row.get('shared_position_agreement'))} | "
        f"{percent(row['position_agreement'])} | "
        f"{row['cumulative_first_divergence_requests']} / {n} |"
        for row in bins
    )
    return f"""# QA2 Shared-Prefix and Free-Running Greedy Fidelity Summary

## Overview

- Requests: {n} (physical batch size {manifest['config']['batch_size']}, {manifest['config']['context_length']} tokens, KV budget {manifest['config']['budget']}, up to {manifest['config']['steps']} decode steps)
- Shared-prefix top-1 agreement: **{percent(shared['agreement'])}** ({shared['matching_positions']}/{shared['valid_positions']} eligible predictions; {shared['divergent_requests']}/{observed} observed requests diverged)
- Free-running full-sequence exact match: **{percent(free['exact_match'])}** ({free['exact_match_requests']}/{n})
- Free-running onset of divergence (conditional across {free_onset['n']} diverged requests): median / [Q1, Q3] = **{distribution(free_onset)}**
- Mean normalized Levenshtein distance: **{number(free['normalized_edit_distance']['mean'])}**
- QA2 accuracy (`string_match_part`): ShadowKV **{percent(baseline['qa2_score'])}** vs. StrideKV **{percent(stride['qa2_score'])}** (empty after postprocessing: ShadowKV {empty[METHODS[0]]}, StrideKV {empty[METHODS[1]]})

## Decode-Step Window Breakdown (Table 9)

| Decode step window | Shared-prefix agreement | Free-running agreement | Cumulative diverged requests |
|---|---:|---:|---:|
{horizon_rows}

Bootstrap intervals use {bootstrap['repetitions']:,} request-paired percentile resamples.
"""


def write_summary(output: Path, manifest, manifest_sha: str, requests, repetitions: int, seed: int):
    steps = manifest["config"]["steps"]
    pairs, shared_steps = analyze(requests)
    shared = shared_summary(pairs)
    free = free_summary(pairs)
    shared_positions = position_counts(steps, [row["shared_per_step"] for row in pairs])
    free_positions = position_counts(steps + 1, [row["free_per_step"] for row in pairs])
    bins = horizon_summary(pairs, free_positions, shared_positions=shared_positions)
    bootstrap = paired_bootstrap(pairs, repetitions, seed)
    empty = {
        method: sum(not postprocess_pred(row["free_running"][method]["prediction"]) for row in requests)
        for method in METHODS
    }

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "shared_prefix_step_records.csv", shared_steps)
    write_csv(
        output / "paired_request_metrics.csv",
        [
            {key: value for key, value in row.items() if key not in {"shared_per_step", "free_per_step"}}
            for row in pairs
        ],
    )
    write_csv(
        output / "shared_prefix_position_agreement.csv",
        [{"step": step, **row} for step, row in enumerate(shared_positions, 1)],
    )
    write_csv(
        output / "free_running_position_agreement.csv",
        [{"step": step, **row} for step, row in enumerate(free_positions)],
    )
    write_csv(output / "horizon_bins.csv", bins)
    (output / "summary.md").write_text(
        report_markdown(shared, free, bins, bootstrap, manifest, empty), encoding="utf-8"
    )
    write_json(
        output / "summary.json",
        {
            "status": "completed",
            "worker_manifest_sha256": manifest_sha,
            "shared_prefix": shared,
            "free_running": free,
            "horizon_bins": bins,
            "bootstrap": bootstrap,
            "empty_after_postprocess": empty,
            "config": manifest["config"],
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="New directory for CSV/JSON/Markdown summaries")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args(argv)
    require(args.bootstrap_repetitions >= 100, "Use at least 100 bootstrap repetitions")
    require(args.validate_only != (args.output_dir is not None), "Select --validate-only or --output-dir")
    manifest, manifest_sha, requests = load_records(args.run_dir)
    if args.validate_only:
        print(json.dumps({"status": "validated", "requests": len(requests), "manifest_sha256": manifest_sha}))
        return
    write_summary(args.output_dir, manifest, manifest_sha, requests, args.bootstrap_repetitions, args.bootstrap_seed)
    print(json.dumps({"status": "completed", "output_dir": str(args.output_dir), "requests": len(requests)}))


if __name__ == "__main__":
    main()
