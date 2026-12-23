"""Audit and plot the matched physical-batch composition sweep.

Run on the remote host after ``benchmarks.batch_composition_sweep`` finishes.
The primary figure follows the paper's paired-throughput Figures 1(b) and 6: each
candidate is compared with its measured baseline, with the two batch
compositions displayed together at every physical batch size. Only compact
reports and figures should be copied back to the Mac.
"""

import argparse
from collections import Counter
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_batch_diversity import (  # noqa: E402
    COUNT_FIELDS, bank_metadata, check_bank, check_graphs, close, file_sha,
    finite_positive, rates, recount_masks, require,
)


BATCHES = (1, 2, 4, 8, 16, 32)
COMPOSITIONS = ("replicated", "distinct")
CONFIG_FIELDS = ("population_size", "prompt_length", "source_length", "budget", "rank",
                 "chunk_size", "corr", "warmup_steps", "window_steps", "rounds", "task",
                 "response_style", "model_path", "seed", "fixed_stride", "record_corrections",
                 "policy_names", "data_root")
POLICY_NAMES = {"adaptive": "Adaptive port", "fixed": "StrideKV ($s=2$)"}
COLORS = {"baseline": "#DEE3E8", "baseline_edge": "#7E8A96", "adaptive": "#E8BCA7",
          "adaptive_edge": "#A56749", "fixed": "#AAC9D4", "fixed_edge": "#467C8C",
          "ink": "#263341", "grid": "#E8EDF1", "replicated": "#567F9E",
          "distinct": "#AE7356"}


def load_json(path):
    return json.loads(Path(path).read_text())


def policy_names(args):
    value = args.get("policy_names", args.get("policies", ["adaptive", "fixed"]))
    return value.split(",") if isinstance(value, str) else list(value)


def configuration_hash(args):
    value = {key: value for key, value in args.items() if key not in ("output_dir", "reference")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def resolve_artifact(value, root, parent):
    path = Path(value)
    candidates = (path, root / path, parent / path, root / "groups" / path)
    return next((candidate for candidate in candidates if candidate.is_file()), candidates[0])


def same_metadata(actual, expected, errors, context):
    for key in ("source_sha256", "reference", "hardware"):
        require(bool(expected.get(key)) and actual.get(key) == expected.get(key),
                f"{context}: {key} differs from campaign", errors)
    require(actual.get("configuration_sha256") == expected.get("configuration_sha256"),
            f"{context}: declared campaign configuration hash differs", errors)
    args = actual.get("args", {})
    for key in CONFIG_FIELDS:
        if key in expected.get("args", {}):
            require(args.get(key) == expected["args"][key],
                    f"{context}: configuration {key} differs", errors)


def audit_windows(group, variants, batch, steps, rounds, errors):
    windows = group.get("windows", [])
    require(len(windows) == rounds * len(variants), "Window count differs from rounds x policies", errors)
    offset = (group.get("group_index", 0) + batch.bit_length() - 1 +
              int(group.get("composition") == "distinct")) % len(variants)
    expected_order = []
    for round_index in range(rounds):
        shift = (offset + round_index) % len(variants)
        order = variants[shift:] + variants[:shift]
        if round_index % 2:
            order = list(reversed(order))
        expected_order.extend((round_index, position, label) for position, label in enumerate(order))
        selected = [row for row in windows if row.get("round") == round_index]
        require(Counter(row.get("variant") for row in selected) == Counter(variants),
                f"Round {round_index}: incomplete/repeated policies", errors)
        require(sorted(row.get("order_position", -1) for row in selected) == list(range(len(variants))),
                f"Round {round_index}: invalid execution order", errors)
    require([(row.get("round"), row.get("order_position"), row.get("variant")) for row in windows] == expected_order,
            "Raw timing window order differs from the declared rotation schedule", errors)
    output = {}
    for variant in variants:
        selected = [row for row in windows if row.get("variant") == variant]
        require(len(selected) == rounds, f"{variant}: incorrect window count", errors)
        seconds = [row.get("seconds") for row in selected]
        if not seconds or not all(finite_positive(value) for value in seconds):
            errors.append(f"{variant}: missing/nonpositive timing")
            continue
        hashes = {row.get("prediction_sha256") for row in selected}
        require(len(hashes) == 1 and all(isinstance(value, str) and len(value) == 64 for value in hashes),
                f"{variant}: prediction hashes missing or not repeatable", errors)
        for row in selected:
            require(close(row.get("tokens_per_second"), batch * steps / row["seconds"]),
                    f"{variant}: throughput does not equal physical tokens / wall seconds", errors)
            for key in ("tokens", "total_tokens", "token_count", "physical_tokens"):
                if key in row:
                    require(row[key] == batch * steps, f"{variant}: exported physical-token count differs", errors)
            if "valid_for_speed_conclusions" in row:
                require(row["valid_for_speed_conclusions"] is True, f"{variant}: timing is not bare", errors)
            if row.get("round", 0) > 0:
                require(row.get("predictions_repeat_after_exact_reset") is True,
                        f"{variant}: repeated-window predictions differ", errors)
            if variant == "adaptive":
                check_graphs(row.get("graphs_before", {}), row.get("graphs_after", {}),
                             row.get("graph_validation", {}), steps * 32, errors,
                             f"adaptive round {row.get('round')}")
        total_tokens = batch * steps * len(selected)
        total_seconds = sum(seconds)
        output[variant] = {"windows": len(selected), "total_tokens": total_tokens,
                           "total_decode_seconds": total_seconds,
                           "aggregate_tokens_per_second": total_tokens / total_seconds,
                           "prediction_sha256": next(iter(hashes)) if len(hashes) == 1 else None}
        exported = group.get("timing_summary", {}).get(variant, {})
        for key in ("windows", "total_decode_seconds", "total_tokens", "aggregate_tokens_per_second"):
            require(close(exported.get(key), output[variant][key]),
                    f"{variant}: exported timing_summary.{key} differs", errors)
    if "baseline" in output:
        for variant in variants:
            if variant not in output:
                continue
            require(output[variant]["total_tokens"] == output["baseline"]["total_tokens"],
                    f"{variant}: token count differs from paired baseline", errors)
            speedup = output["baseline"]["total_decode_seconds"] / output[variant]["total_decode_seconds"]
            output[variant].update(speedup=speedup, gain_percent=100 * (speedup - 1))
    return output


def audit_condition(path, campaign, root, group_cache):
    condition = load_json(path)
    errors, groups = [], []
    batch, composition = condition.get("batch_size"), condition.get("composition")
    require(batch in BATCHES and composition in COMPOSITIONS, "Invalid batch/composition", errors)
    args = campaign.get("args", {})
    population, steps, rounds = args.get("population_size", 32), args.get("window_steps", 50), args.get("rounds", 1)
    policies = policy_names(args)
    variants = ["baseline"] + list(policies)
    same_metadata(condition, campaign, errors, "Condition")
    identities = campaign.get("population_identity", [])
    require(len(identities) == population, "Campaign identity population incomplete", errors)
    bank = bank_metadata(campaign.get("prefill_bank"))
    entries = condition.get("groups", [])
    expected_groups = population if composition == "replicated" else population // batch if batch else 0
    coverage = []
    physical_coverage = []
    for entry in entries:
        group_errors = []
        if not entry.get("path"):
            errors.append("Group entry missing artifact path")
            continue
        group_path = resolve_artifact(entry["path"], root, path.parent)
        if not group_path.is_file():
            errors.append(f"Missing group {group_path}")
            continue
        key = str(group_path.resolve())
        if key in group_cache:
            group, digest = group_cache[key]
        else:
            group, digest = load_json(group_path), file_sha(group_path)
            group_cache[key] = (group, digest)
        require(entry.get("sha256") == digest, "Group artifact SHA256 differs", group_errors)
        index = entry.get("group_index", group.get("group_index"))
        wanted_unique = [index] if composition == "replicated" else list(range(index * batch, (index + 1) * batch))
        wanted_physical = wanted_unique * batch if composition == "replicated" else wanted_unique
        require(group.get("status") == "completed", "Group not completed", group_errors)
        require(group.get("batch_size") == batch, "Physical batch size differs", group_errors)
        require(group.get("composition") == composition or batch == 1,
                "Group composition differs without B=1 alias", group_errors)
        require(group.get("group_index") == index, "Group index differs", group_errors)
        require(group.get("population_indices") == wanted_physical, "Physical request mapping differs", group_errors)
        require(group.get("unique_population_indices") == wanted_unique, "Unique request mapping differs", group_errors)
        require(entry.get("population_indices") == wanted_physical, "Manifest request mapping differs", group_errors)
        for key in ("timing_summary", "validation", "population_identity", "frozen_prefix_sha256", "prefill_bank_sha256"):
            require(entry.get(key) == group.get(key), f"Manifest {key} differs from raw group", group_errors)
        if len(identities) == population:
            require(group.get("population_identity") == [identities[i] for i in wanted_physical],
                    "Input/prefix identities differ from campaign population", group_errors)
        same_metadata(group, campaign, group_errors, f"Group {index}")
        require(group.get("prefill_bank_sha256") == bank.get("sha256"), "Group initial bank differs", group_errors)
        restore = group.get("restore_validation", {})
        for name in ("bitwise_equal", "storage_addresses_preserved", "independent_request_storage",
                     "all_physical_request_slots_checked"):
            require(restore.get(name) is True, f"Initial cache restore {name} failed/missing", group_errors)
        if "population_indices" in restore:
            require(restore["population_indices"] == wanted_physical, "Restored request mapping differs", group_errors)
        timing = audit_windows(group, variants, batch, steps, rounds, group_errors)
        corrections = None
        if args.get("record_corrections") and "adaptive" in policies:
            require(bool(group.get("correction_records")), "Missing planned correction replay", group_errors)
        if group.get("correction_records"):
            corrections = recount_masks(group, batch, steps,
                                        1 if composition == "replicated" else batch, group_errors)
            if corrections:
                require(close(corrections["sampled_active_fraction"], 1),
                        "Not all matched-prefix requests remain active throughout measurement", group_errors)
            sampled = group.get("sampled_graphs", {})
            check_graphs(sampled.get("before", {}), sampled.get("after", {}), sampled.get("validation", {}),
                         steps * group["correction_records"].get("num_layers", 32), group_errors, "sampled replay")
        validation = group.get("validation", {})
        require(validation.get("sampling_in_timed_windows") is False, "Timing contains mask sampling", group_errors)
        require(validation.get("bare_windows_per_policy") == rounds, "Declared bare-window count differs", group_errors)
        for variant in timing:
            require(timing[variant]["prediction_sha256"] == validation.get("bare_prediction_sha256", {}).get(variant),
                    f"{variant}: bare prediction hash differs from validation", group_errors)
        if corrections:
            require(validation.get("sampled_prediction_sha256") == timing.get("adaptive", {}).get("prediction_sha256"),
                    "Sampled adaptive prediction hash differs from bare measurement", group_errors)
        for name in ("argmax_equal", "all_bare_windows_repeatable", "observer_remained_none", "original_device_check_restored"):
            if name in validation:
                require(validation[name] is True, f"Replay validation {name} failed", group_errors)
        groups.append({"group_index": index, "path": str(group_path), "sha256": digest,
                       "population_indices": wanted_physical, "unique_population_indices": wanted_unique,
                       "errors": group_errors, "timing": timing, "corrections": corrections})
        coverage.extend(wanted_unique)
        physical_coverage.extend(wanted_physical)
        errors.extend(f"Group {index}: {error}" for error in group_errors)
    require(len(set(group["group_index"] for group in groups)) == len(groups), "Duplicated group index", errors)
    complete = condition.get("status") == "completed" and len(groups) == expected_groups and sorted(coverage) == list(range(population))
    if condition.get("status") == "completed":
        require(complete, "Completed condition does not equally cover all requests", errors)
        wanted_repeats = batch if composition == "replicated" else 1
        require(Counter(physical_coverage) == Counter({i: wanted_repeats for i in range(population)}),
                "Physical request weighting is unequal", errors)
    total = {}
    for variant in variants:
        rows = [group["timing"][variant] for group in groups if variant in group["timing"]]
        if not rows:
            continue
        tokens, seconds = sum(row["total_tokens"] for row in rows), sum(row["total_decode_seconds"] for row in rows)
        total[variant] = {"windows": sum(row["windows"] for row in rows), "total_tokens": tokens,
                          "total_decode_seconds": seconds, "aggregate_tokens_per_second": tokens / seconds}
    if "baseline" in total:
        for variant in total:
            require(total[variant]["total_tokens"] == total["baseline"]["total_tokens"], "Unequal paired tokens", errors)
            speedup = total["baseline"]["total_decode_seconds"] / total[variant]["total_decode_seconds"]
            total[variant].update(speedup=speedup, gain_percent=100 * (speedup - 1))
            for key, value in total[variant].items():
                require(close(condition.get("timing_summary", {}).get(variant, {}).get(key), value),
                        f"Condition {variant}.{key} differs from pooled raw windows", errors)
    counted = [group["corrections"] for group in groups if group["corrections"]]
    correction = None
    if counted:
        counts = {field: sum(row["summary"]["physical_batch"][field] for row in counted) for field in COUNT_FIELDS}
        correction = rates(counts)
        correction["replica_mask_mismatch_sites"] = sum(row["replica_mask_mismatch_sites"] for row in counted)
    return {"path": str(path), "sha256": file_sha(path), "batch_size": batch, "composition": composition,
            "status": "completed" if complete and not errors else "invalid" if errors else "incomplete",
            "errors": errors, "expected_groups": expected_groups, "audited_groups": len(groups),
            "timing": total, "correction": correction, "groups": groups,
            "alias_of": condition.get("alias_of")}


def matched_correction_decisions(conditions, group_cache, population, steps):
    """Compare each base request once, without counting its replicas as trials."""
    by_batch, by_request, errors = [], [], []
    index = {(row["batch_size"], row["composition"]): row for row in conditions}
    for batch in BATCHES:
        pair = [index.get((batch, composition)) for composition in COMPOSITIONS]
        if not all(row and row["status"] == "completed" and row.get("correction") for row in pair):
            by_batch.append({"batch_size": batch, "status": "not_available",
                             "reason": "Both complete audited compositions and correction records are required"})
            continue
        maps, artifacts, layers, heads = {}, {}, None, None
        batch_errors = []
        for composition, condition in zip(COMPOSITIONS, pair):
            selected = {}
            artifacts[composition] = []
            for entry in condition["groups"]:
                artifact_key = str(Path(entry["path"]).resolve())
                group, digest = group_cache[artifact_key]
                artifacts[composition].append((artifact_key, digest))
                records = group["correction_records"]
                current_layers, current_heads = records["num_layers"], records["num_key_value_heads"]
                if layers is None:
                    layers, heads = current_layers, current_heads
                require((layers, heads) == (current_layers, current_heads),
                        "Cross-composition layer/head dimensions differ", batch_errors)
                slots = [(0, group["population_indices"][0])] if composition == "replicated" else list(enumerate(group["population_indices"]))
                for slot, request in slots:
                    require(request not in selected, "Base request appears in multiple matched groups", batch_errors)
                    trace = {}
                    for row in records["rows"]:
                        site = (row["sample_step"], row["layer"])
                        require(site not in trace, "Duplicate site in matched correction trace", batch_errors)
                        trace[site] = tuple(row["kv_head_mask"][slot])
                    require(set(trace) == {(step, layer) for step in range(steps) for layer in range(layers)},
                            "Matched correction trace has missing step/layer sites", batch_errors)
                    selected[request] = trace
            require(set(selected) == set(range(population)), "Matched comparison does not cover the complete base population", batch_errors)
            maps[composition] = selected
        aggregate = {"batch_size": batch, "status": "completed" if not batch_errors else "invalid",
                     "requests": population, "request_sites_compared": 0, "request_mask_disagreements": 0,
                     "kv_head_sites_compared": 0, "kv_head_mask_disagreements": 0,
                     "replicated_corrected_request_sites": 0, "distinct_corrected_request_sites": 0,
                     "replicated_corrected_kv_head_sites": 0, "distinct_corrected_kv_head_sites": 0,
                     "shared_physical_artifacts": artifacts["replicated"] == artifacts["distinct"],
                     "comparison_scope": "same_artifact_alias" if batch == 1 else "different_composition_replays",
                     "replicated_slot_used": 0,
                     "independent_process_repetitions": False,
                     "errors": batch_errors}
        if not batch_errors:
            for request in range(population):
                replicated, distinct = maps["replicated"][request], maps["distinct"][request]
                row = {"batch_size": batch, "population_index": request,
                       "request_sites_compared": len(replicated), "request_mask_disagreements": 0,
                       "kv_head_sites_compared": len(replicated) * heads, "kv_head_mask_disagreements": 0,
                       "replicated_corrected_request_sites": 0, "distinct_corrected_request_sites": 0,
                       "replicated_corrected_kv_head_sites": 0, "distinct_corrected_kv_head_sites": 0,
                       "shared_physical_artifacts": aggregate["shared_physical_artifacts"]}
                for site, a in replicated.items():
                    b = distinct[site]
                    row["request_mask_disagreements"] += any(a) != any(b)
                    row["kv_head_mask_disagreements"] += sum(x != y for x, y in zip(a, b))
                    row["replicated_corrected_request_sites"] += any(a)
                    row["distinct_corrected_request_sites"] += any(b)
                    row["replicated_corrected_kv_head_sites"] += sum(a)
                    row["distinct_corrected_kv_head_sites"] += sum(b)
                for field in ("request_sites_compared", "request_mask_disagreements", "kv_head_sites_compared",
                              "kv_head_mask_disagreements", "replicated_corrected_request_sites",
                              "distinct_corrected_request_sites", "replicated_corrected_kv_head_sites",
                              "distinct_corrected_kv_head_sites"):
                    aggregate[field] += row[field]
                by_request.append(row)
            aggregate["request_mask_disagreement_rate"] = aggregate["request_mask_disagreements"] / aggregate["request_sites_compared"]
            aggregate["kv_head_mask_disagreement_rate"] = aggregate["kv_head_mask_disagreements"] / aggregate["kv_head_sites_compared"]
        errors.extend(f"B{batch}: {error}" for error in batch_errors)
        by_batch.append(aggregate)
    return {"by_batch": by_batch, "by_request": by_request, "errors": errors,
            "protocol": "Compare replicated slot 0 with the same base request in a distinct batch; each base request contributes once. Other replica slots are checked separately by the within-batch mask audit. B=1 is the same measured artifact, not an independent comparison."}


def audit_campaign(path):
    campaign = load_json(path)
    root, errors = path.parent, []
    require(campaign.get("status") == "completed", "Campaign has not completed", errors)
    require(campaign.get("configuration_sha256") == configuration_hash(campaign.get("args", {})),
            "Campaign configuration SHA differs from arguments", errors)
    bank = check_bank(campaign.get("prefill_bank"), campaign.get("args", {}).get("population_size", 32), errors)
    group_cache = {}
    conditions = []
    for batch in BATCHES:
        for composition in COMPOSITIONS:
            condition_path = root / "conditions" / f"B{batch}_{composition}.json"
            if not condition_path.is_file():
                errors.append(f"Missing condition {condition_path}")
                continue
            result = audit_condition(condition_path, campaign, root, group_cache)
            entries = [entry for entry in campaign.get("conditions", []) if entry.get("batch_size") == batch
                       and entry.get("composition") == composition]
            require(len(entries) == 1 and entries[0].get("sha256") == result["sha256"],
                    f"Condition {batch}/{composition} file SHA differs from campaign", errors)
            require(result["batch_size"] == batch and result["composition"] == composition,
                    f"Condition filename/content mismatch {condition_path}", errors)
            conditions.append(result)
            errors.extend(f"B{batch} {composition}: {error}" for error in result["errors"])
    b1 = [condition for condition in conditions if condition["batch_size"] == 1]
    if len(b1) == 2:
        a, b = b1
        require([(group["path"], group["sha256"]) for group in a["groups"]] ==
                [(group["path"], group["sha256"]) for group in b["groups"]],
                "B=1 identical conditions should alias the same physical run", errors)
    matched = matched_correction_decisions(conditions, group_cache,
        campaign.get("args", {}).get("population_size", 32), campaign.get("args", {}).get("window_steps", 50))
    errors.extend(f"Matched decisions: {error}" for error in matched["errors"])
    complete = len(conditions) == 12 and all(row["status"] == "completed" for row in conditions)
    return {"generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "status": "completed" if complete and not errors else "incomplete_or_invalid", "errors": errors,
            "campaign": {"path": str(path), "sha256": file_sha(path), "args": campaign.get("args"),
                         "hardware": campaign.get("hardware"), "reference": campaign.get("reference"),
                         "source_sha256": campaign.get("source_sha256"),
                         "population_identity": campaign.get("population_identity"), "prefill_bank": bank},
            "conditions": conditions, "matched_correction_decisions": matched,
            "notes": ["Throughput is total physical decoded tokens divided by total bare wall seconds.",
                      "Speedup uses the baseline measured on the same request composition and batch size.",
                      "Replicated batches rotate over all 32 base requests; copies are not independent requests.",
                      "B=1 replicated and distinct labels reuse the same measured groups.",
                      "One bare window per policy and group by default; execution order rotates across groups.",
                      "These observations are not independent process repetitions; no confidence interval is claimed.",
                      "Adaptive is the FreeKV-inspired ShadowKV CPU port, not native upstream FreeKV."]}


def table_rows(report):
    rows = []
    for condition in report["conditions"]:
        for policy, values in condition["timing"].items():
            correction = condition.get("correction") or {}
            rows.append({"batch_size": condition["batch_size"], "composition": condition["composition"],
                         "policy": policy, "status": condition["status"], **values,
                         "batch_correction_percent": 100 * correction["any_request_correction_probability"]
                         if correction.get("any_request_correction_probability") is not None else None,
                         "request_correction_percent": 100 * correction["request_correction_probability"]
                         if correction.get("request_correction_probability") is not None else None,
                         "kv_head_correction_percent": 100 * correction["kv_head_correction_probability"]
                         if correction.get("kv_head_correction_probability") is not None else None,
                         "audited_groups": condition["audited_groups"]})
    return rows


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def draw_figures(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none", "axes.labelcolor": COLORS["ink"],
                         "text.color": COLORS["ink"], "xtick.color": COLORS["ink"], "ytick.color": COLORS["ink"]})
    indexed = {(row["batch_size"], row["composition"]): row for row in report["conditions"]}
    policies = policy_names(report["campaign"]["args"])
    fig, axs = plt.subplots(1, len(policies), figsize=(6.4 * len(policies), 4.65), squeeze=False, sharey=True)
    axs = axs[0]
    fig.subplots_adjust(left=0.066, right=0.991, top=0.81, bottom=0.24, wspace=0.15)
    maximum = max(values["aggregate_tokens_per_second"] for row in indexed.values() for values in row["timing"].values())
    x, width = np.arange(len(BATCHES)), 0.172
    for panel, (ax, policy) in enumerate(zip(axs, policies)):
        fill, edge = COLORS[policy], COLORS[policy + "_edge"]
        for composition, center, hatch in (("replicated", -.195, "///"), ("distinct", .195, None)):
            base = [indexed[(batch, composition)]["timing"]["baseline"]["aggregate_tokens_per_second"] for batch in BATCHES]
            candidate = [indexed[(batch, composition)]["timing"][policy]["aggregate_tokens_per_second"] for batch in BATCHES]
            ax.bar(x + center - width / 2, base, width, color=COLORS["baseline"],
                   edgecolor=COLORS["baseline_edge"], hatch=hatch, linewidth=.7, zorder=3)
            ax.bar(x + center + width / 2, candidate, width, color=fill, edgecolor=edge,
                   hatch=hatch, linewidth=.7, zorder=3)
            for i, batch in enumerate(BATCHES):
                gain = indexed[(batch, composition)]["timing"][policy]["gain_percent"]
                y = max(base[i], candidate[i]) + maximum * (.071 if composition == "replicated" else .022)
                ax.text(i + center, y, f"{gain:+.1f}%", ha="center", va="bottom", fontsize=9.5,
                        color=edge, bbox={"facecolor": "white", "edgecolor": "none", "pad": .25})
        title = POLICY_NAMES[policy]
        if policy == "adaptive":
            title += f" ($\\gamma={report['campaign']['args'].get('corr', 0.8):g}$)"
        ax.set_title(f"({chr(97 + panel)}) {title}", loc="left", fontweight="bold", fontsize=14, pad=11)
        ax.set(xticks=x, xticklabels=BATCHES, xlabel="Physical batch size $B$", ylim=(0, maximum * 1.23),
               xlim=(-.6, 5.6))
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=COLORS["grid"], linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(COLORS["baseline_edge"])
        ax.legend(handles=[Patch(facecolor=COLORS["baseline"], edgecolor=COLORS["baseline_edge"], label="Paired ShadowKV CPU"),
                           Patch(facecolor=fill, edgecolor=edge, label=POLICY_NAMES[policy])],
                  frameon=False, loc="upper left", fontsize=10, handlelength=1.15)
    axs[0].set_ylabel("Decode throughput (token/s)")
    fig.legend(handles=[Patch(facecolor="white", edgecolor=COLORS["baseline_edge"], hatch="///", label="Replicated request"),
                        Patch(facecolor="white", edgecolor=COLORS["baseline_edge"], label="Distinct requests")],
               frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, .995), fontsize=12)
    args = report["campaign"]["args"]
    hardware = report["campaign"].get("hardware", {}).get("gpu", "GPU model unavailable")
    fig.text(.5, .071, f"{hardware} · {args.get('prompt_length',15360):,} tokens · budget {args.get('budget',2048):,} · "
             "the same 32 base requests at every $B$", ha="center", fontsize=10.4)
    fig.text(.5, .025, "Labels: gain over the paired baseline · $B=1$: same measured groups · "
             f"{args.get('rounds',1)} bare window(s) per policy and group", ha="center", fontsize=10.1)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"batch_composition_throughput.{extension}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # A compact companion makes small positive/negative gains easy to compare.
    fig, axs = plt.subplots(1, len(policies), figsize=(5.2 * len(policies), 3.85), squeeze=False, sharey=True)
    for panel, (ax, policy) in enumerate(zip(axs[0], policies)):
        for composition, marker, style in (("replicated", "s", "--"), ("distinct", "o", "-")):
            values = [indexed[(batch, composition)]["timing"][policy]["gain_percent"] for batch in BATCHES]
            ax.plot(x, values, color=COLORS[composition], marker=marker, linestyle=style,
                    linewidth=2, markersize=6, markerfacecolor="white" if composition == "replicated" else COLORS[composition],
                    label="Replicated request" if composition == "replicated" else "Distinct requests")
        ax.axhline(0, color=COLORS["baseline_edge"], linestyle=":", linewidth=1)
        ax.set(xticks=x, xticklabels=BATCHES, xlabel="Physical batch size $B$")
        ax.set_title(f"({chr(97 + panel)}) {POLICY_NAMES[policy]}", loc="left", fontsize=13, fontweight="bold")
        ax.yaxis.grid(True, color=COLORS["grid"])
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=10)
    axs[0][0].set_ylabel("Throughput change vs. paired baseline (%)")
    fig.tight_layout()
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"batch_composition_gain.{extension}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    if all(row.get("correction") for row in indexed.values()):
        fig, ax = plt.subplots(figsize=(6.9, 4.2))
        for composition, marker, style in (("replicated", "s", "--"), ("distinct", "o", "-")):
            values = [100 * indexed[(batch, composition)]["correction"]["any_request_correction_probability"]
                      for batch in BATCHES]
            ax.plot(x, values, color=COLORS[composition], marker=marker, linestyle=style,
                    linewidth=2.2, markersize=6.5,
                    markerfacecolor="white" if composition == "replicated" else COLORS[composition],
                    label="Replicated request" if composition == "replicated" else "Distinct requests")
            ax.annotate(f"{values[-1]:.1f}%", (x[-1], values[-1]), xytext=(-6, 10),
                        textcoords="offset points", ha="right", color=COLORS[composition], fontsize=11)
        ax.set(xticks=x, xticklabels=BATCHES, xlabel="Physical batch size $B$", ylabel="Batch correction frequency (%)",
               ylim=(0, 101), xlim=(-.2, 5.25), yticks=[0, 25, 50, 75, 100])
        ax.yaxis.grid(True, color=COLORS["grid"])
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left", fontsize=12)
        fig.tight_layout()
        for extension in ("png", "pdf", "svg"):
            fig.savefig(output / f"correction_frequency.{extension}", dpi=240, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def write_report(report, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = table_rows(report)
    write_csv(output / "summary.csv", rows)
    write_csv(output / "correction_rates.csv", [
        {"batch_size": condition["batch_size"], "composition": condition["composition"], **condition["correction"]}
        for condition in report["conditions"] if condition.get("correction")])
    write_csv(output / "matched_decisions_by_request.csv", report["matched_correction_decisions"]["by_request"])
    write_csv(output / "matched_decisions_by_batch.csv", report["matched_correction_decisions"]["by_batch"])
    write_csv(output / "groups.csv", [{"batch_size": condition["batch_size"], "composition": condition["composition"],
               "group_index": group["group_index"], "path": group["path"], "sha256": group["sha256"],
               "policy": policy, **timing} for condition in report["conditions"] for group in condition["groups"]
              for policy, timing in group["timing"].items()])
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Matched batch-composition throughput sweep", "", f"Audit status: **{report['status']}**", "",
             "| B | Composition | Policy | Token/s | Speedup | Gain |", "|---:|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['batch_size']} | {row['composition']} | {row['policy']} | "
                     f"{row['aggregate_tokens_per_second']:.2f} | {row['speedup']:.4f}x | {row['gain_percent']:+.2f}% |")
    lines += ["", "## Protocol", ""] + [f"- {note}" for note in report["notes"]]
    lines += ["", "## Matched correction decisions", "", report["matched_correction_decisions"]["protocol"], "",
              "| B | Request mask differences | KV-head mask differences | Artifact relationship |",
              "|---:|---:|---:|---|"]
    for row in report["matched_correction_decisions"]["by_batch"]:
        if row["status"] == "completed":
            lines.append(f"| {row['batch_size']} | {row['request_mask_disagreements']}/{row['request_sites_compared']} | "
                         f"{row['kv_head_mask_disagreements']}/{row['kv_head_sites_compared']} | {row['comparison_scope']} |")
    lines += ["", "## Audit errors", ""] + ([f"- {error}" for error in report["errors"]] or ["None."])
    if report["status"] == "completed":
        draw_figures(report, output)
        lines += ["", "![Paired throughput](batch_composition_throughput.png)", "",
                  "![Normalized gains](batch_composition_gain.png)", "",
                  "![Batch correction frequency](correction_frequency.png)"]
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    report = audit_campaign(args.campaign)
    write_report(report, args.output_dir)
    print(json.dumps({"status": report["status"], "errors": report["errors"], "output_dir": str(args.output_dir)}, indent=2))
    return 0 if report["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
