"""Audit six isolated physical-B campaigns without running inference or plotting.

Each campaign contains one B, both compositions and one bare window per group
for baseline/adaptive/fixed. Run from the repository root so runner manifest
paths resolve, and pass all six campaign directories with --campaign-dirs.
Only Python's standard library and the existing JSON audit helpers are used.
"""

import argparse
from collections import Counter
import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_batch_composition_sweep import (  # noqa: E402
    BATCHES, COMPOSITIONS, audit_condition, configuration_hash, load_json,
    policy_names, table_rows,
)
from summarize_batch_diversity import check_bank, close, file_sha, finite_positive, require  # noqa: E402


VARIANTS = ("baseline", "adaptive", "fixed")
CONFIG_EXCLUSIONS = {"batch_size", "batch_sizes", "output_dir", "reference", "model_path", "data_root"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def common_configuration(args):
    return {key: value for key, value in args.items() if key not in CONFIG_EXCLUSIONS}


def content_identity(value):
    """Ignore location labels, retaining artifact/token hashes and runtime flags."""
    if isinstance(value, dict):
        return {key: content_identity(item) for key, item in value.items()
                if key not in {"path", "companion_path", "file"}}
    if isinstance(value, list):
        return [content_identity(item) for item in value]
    return value


def check_protocol(campaign, path, errors):
    args = campaign.get("args", {})
    require(campaign.get("status") == "completed" and campaign.get("stage") == "completed",
            "Campaign has not completed", errors)
    require(campaign.get("configuration_sha256") == configuration_hash(args),
            "Campaign configuration SHA differs from arguments", errors)
    batches = args.get("batch_sizes", [])
    require(isinstance(batches, list) and len(batches) == 1 and batches[0] in BATCHES,
            "Each campaign must contain exactly one supported B", errors)
    require(policy_names(args) == ["adaptive", "fixed"], "Expected adaptive,fixed plus implicit baseline", errors)
    for key, expected in {"population_size": 32, "rounds": 1, "fixed_stride": 2,
                          "record_corrections": False, "interleave_compositions": True,
                          "audit_work": False, "cuda_profiler_api": False}.items():
        require(args.get(key) == expected, f"Expected {key}={expected!r}", errors)
    require(Counter(args.get("compositions", [])) == Counter(COMPOSITIONS),
            "Expected both compositions exactly once", errors)
    require(args.get("max_groups_per_condition") is None, "Partial group selection is not a formal campaign", errors)
    require(isinstance(campaign.get("pid"), int) and not isinstance(campaign.get("pid"), bool)
            and campaign["pid"] > 0, "Missing/invalid process PID", errors)
    require(finite_positive(campaign.get("started_at")) and finite_positive(campaign.get("finished_at"))
            and campaign["finished_at"] > campaign["started_at"], "Invalid campaign start/end timestamps", errors)
    identities = campaign.get("population_identity", [])
    require(len(identities) == 32 and [row.get("population_index") for row in identities] == list(range(32)),
            "Expected all 32 ordered population identities", errors)
    for key in ("input_sha256", "frozen_prefix_sha256", "consumed_prefix_sha256"):
        require(all(isinstance(row.get(key), str) and len(row[key]) == 64 for row in identities),
                f"Missing population {key}", errors)
    require(len({row.get("input_sha256") for row in identities}) == 32,
            "The 32 base prompts must be distinct", errors)
    reference = campaign.get("reference", {})
    require(campaign.get("master_prefix_sha256") == reference.get("master_prefix_sha256")
            and isinstance(reference.get("master_prefix_sha256"), str)
            and len(reference["master_prefix_sha256"]) == 64, "Missing/mismatched master-prefix hash", errors)
    for key in ("validated_all_prompt_metadata", "validated_companion_and_tensor_identity"):
        require(reference.get(key) is True, f"Reference {key} is not true", errors)
    require(bool(campaign.get("source_sha256")) and bool(campaign.get("hardware")),
            "Missing source/hardware fingerprints", errors)
    require(campaign.get("protocol", {}).get("policies") == list(VARIANTS),
            "Declared policies differ from the three-method protocol", errors)
    return batches[0] if isinstance(batches, list) and len(batches) == 1 and batches[0] in BATCHES else None


def audit_one(path, group_cache):
    campaign = load_json(path)
    errors, conditions, windows = [], [], []
    batch = check_protocol(campaign, path, errors)
    check_bank(campaign.get("prefill_bank"), 32, errors)
    runtime = None
    physical_paths = set()
    if batch is not None:
        entries = campaign.get("conditions", [])
        require(Counter((entry.get("batch_size"), entry.get("composition")) for entry in entries)
                == Counter((batch, composition) for composition in COMPOSITIONS),
                "Campaign manifest must contain exactly the two expected conditions", errors)
        for composition in COMPOSITIONS:
            condition_path = path.parent / "conditions" / f"B{batch}_{composition}.json"
            try:
                condition = audit_condition(condition_path, campaign, path.parent, group_cache)
                raw_condition = load_json(condition_path)
                manifest = [entry for entry in entries if entry.get("batch_size") == batch
                            and entry.get("composition") == composition]
                require(len(manifest) == 1 and manifest[0].get("sha256") == condition["sha256"],
                        f"{composition}: condition file SHA differs from campaign manifest", errors)
                require((condition["batch_size"], condition["composition"]) == (batch, composition),
                        f"{composition}: filename/content mismatch", errors)
                require(raw_condition.get("pid") == campaign.get("pid"),
                        f"{composition}: condition PID differs from campaign", errors)
                condition.update(pid=campaign.get("pid"), campaign_path=str(path),
                                 prefill_bank_sha256=campaign.get("prefill_bank", {}).get("sha256"))
                conditions.append(condition)
                errors.extend(f"{composition}: {error}" for error in condition["errors"])
                require(condition["status"] == "completed", f"{composition}: condition audit is not complete", errors)
                for group_entry in condition["groups"]:
                    key = str(Path(group_entry["path"]).resolve())
                    group, group_sha = group_cache[key]
                    require(Path(key).is_relative_to(path.parent.resolve()),
                            f"{composition}: group resolves outside its campaign directory: {key}", errors)
                    require(group.get("pid") == campaign.get("pid"), f"{key}: group PID differs", errors)
                    require(close(group.get("sampled_active_fraction"), 1),
                            f"{key}: not all teacher-prefix requests remain active during timing", errors)
                    restore = group.get("restore_validation", {})
                    require(restore.get("working_cpu_v_pinned") is True and restore.get("physical_batch_size") == batch
                            and restore.get("prefilled_batch") == batch, f"{key}: physical/pinned cache validation failed", errors)
                    current_runtime = content_identity(group.get("runtime", {}))
                    require(set(current_runtime) == set(VARIANTS), f"{key}: missing method runtime metadata", errors)
                    if runtime is None:
                        runtime = current_runtime
                    else:
                        require(current_runtime == runtime, f"{key}: runtime/binary fingerprint changed", errors)
                    group_entry.update(pid=group.get("pid"), frozen_prefix_sha256=group.get("frozen_prefix_sha256"))
                    if key in physical_paths:
                        require(batch == 1, "Only B1 may alias physical groups", errors)
                        continue
                    physical_paths.add(key)
                    group_windows = group.get("windows", [])
                    baseline = next((row for row in group_windows if row.get("variant") == "baseline"), {})
                    for window in group_windows:
                        seconds = window.get("seconds")
                        base_seconds = baseline.get("seconds")
                        ratio = base_seconds / seconds if finite_positive(seconds) and finite_positive(base_seconds) else None
                        windows.append({**window, "batch_size": batch, "composition": group.get("composition"),
                            "composition_labels": list(COMPOSITIONS) if batch == 1 else [composition],
                            "group_index": group.get("group_index"), "pid": group.get("pid"),
                            "campaign_path": str(path), "group_path": key, "group_sha256": group_sha,
                            "population_indices": group.get("population_indices"),
                            "frozen_prefix_sha256": group.get("frozen_prefix_sha256"),
                            "prefill_bank_sha256": group.get("prefill_bank_sha256"),
                            "baseline_seconds": base_seconds,
                            "baseline_tokens_per_second": baseline.get("tokens_per_second"),
                            "paired_speedup": ratio,
                            "paired_gain_percent": 100 * (ratio - 1) if ratio is not None else None})
            except (OSError, ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError) as error:
                errors.append(f"{composition}: could not audit condition: {type(error).__name__}: {error}")
        if batch == 1 and len(conditions) == 2:
            a, b = conditions
            require([(row["path"], row["sha256"]) for row in a["groups"]]
                    == [(row["path"], row["sha256"]) for row in b["groups"]],
                    "B1 conditions must alias exactly the same physical groups", errors)
            require(sum(bool(row.get("alias_of")) for row in conditions) == 1,
                    "B1 must declare exactly one alias condition", errors)
            require(a["timing"] == b["timing"], "B1 alias throughput differs", errors)
        expected_physical = 32 if batch == 1 else 32 + 32 // batch
        require(len(physical_paths) == expected_physical, "Physical group count differs after alias deduplication", errors)
        require(len(windows) == expected_physical * len(VARIANTS), "Physical window count differs", errors)
    summary = {"path": str(path), "sha256": file_sha(path), "batch_size": batch,
               "status": "completed" if not errors else "invalid", "errors": errors,
               "pid": campaign.get("pid"), "started_at": campaign.get("started_at"),
               "finished_at": campaign.get("finished_at"), "args": campaign.get("args", {}),
               "configuration_sha256": campaign.get("configuration_sha256"),
               "common_configuration": common_configuration(campaign.get("args", {})),
               "hardware": campaign.get("hardware"), "source_sha256": campaign.get("source_sha256"),
               "reference": campaign.get("reference"), "inputs": campaign.get("inputs"),
               "population_identity": campaign.get("population_identity"), "runtime": runtime,
               "prefill_bank": campaign.get("prefill_bank"),
               "physical_groups": len(physical_paths), "physical_windows": len(windows)}
    return summary, conditions, windows


def audit_campaigns(directories):
    paths = [(path / "campaign.json" if path.is_dir() else path).resolve() for path in directories]
    errors, campaigns, conditions, windows, group_cache = [], [], [], [], {}
    require(len(paths) == 6 and len(set(paths)) == 6, "Supply six distinct campaign directories", errors)
    for path in paths:
        try:
            campaign, rows, raw_windows = audit_one(path, group_cache)
            campaigns.append(campaign)
            conditions.extend(rows)
            windows.extend(raw_windows)
            errors.extend(f"{path}: {error}" for error in campaign["errors"])
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            errors.append(f"{path}: {type(error).__name__}: {error}")
    require(Counter(row["batch_size"] for row in campaigns) == Counter(BATCHES),
            "Expected exactly one completed input campaign for each B=1,2,4,8,16,32", errors)
    require(len({row["pid"] for row in campaigns}) == 6, "Each B must have a different process PID", errors)
    reference = campaigns[0] if campaigns else {}
    compared_fields = ("common_configuration", "source_sha256", "hardware", "population_identity", "runtime")
    for campaign in campaigns[1:]:
        for field in compared_fields:
            require(campaign.get(field) == reference.get(field),
                    f"B{campaign['batch_size']}: cross-campaign {field} differs", errors)
        for field in ("reference", "inputs"):
            require(content_identity(campaign.get(field)) == content_identity(reference.get(field)),
                    f"B{campaign['batch_size']}: cross-campaign {field} content identity differs", errors)
    timed = sorted((row for row in campaigns if finite_positive(row["started_at"])
                    and finite_positive(row["finished_at"])), key=lambda row: row["started_at"])
    for previous, current in zip(timed, timed[1:]):
        require(previous["finished_at"] <= current["started_at"],
                f"Campaign execution intervals overlap: B{previous['batch_size']} and B{current['batch_size']}", errors)
    require(len(conditions) == 12 and all(row["status"] == "completed" for row in conditions),
            "All twelve batch/composition conditions must pass audit", errors)
    require(sum(row["physical_groups"] for row in campaigns) == 223 and len(windows) == 669,
            "Expected 223 physical groups and 669 bare windows; B1 aliases count once", errors)
    campaigns.sort(key=lambda row: row["batch_size"] or 0)
    conditions.sort(key=lambda row: (row["batch_size"], COMPOSITIONS.index(row["composition"])))
    notes = [
        "Each batch size B runs in a separate process; each physical request group times baseline, adaptive, and fixed s=2 once.",
        "Within each B, all three policies restore the same initial prefill cache and consume the same reference prefix; compositions are interleaved.",
        "Every B uses the same 32 source requests, master prefix, source tree, and runtime environment.",
        "Each per-B process builds a fresh prefill bank; cross-process bitwise prefill identity is not assumed.",
        "Aggregate throughput divides total physical generated tokens by total measured wall seconds; gains are relative to the paired baseline at the same B and composition.",
        "At B=1, replicated and distinct labels refer to the same physical records and are counted once in window totals.",
        "Each batch size runs once; no cross-trial confidence intervals are reported.",
        "Correction mask recording is disabled during timing windows; correction probabilities are measured in a separate sweep.",
        "ShadowKV-Adaptive is a FreeKV-inspired port on the ShadowKV CPU backend. This report measures decode throughput only.",
    ]
    return {"format_version": 1, "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": "completed" if not errors else "incomplete_or_invalid", "errors": errors,
        "campaigns": campaigns,
        "campaign": {"kind": "aggregate_of_six_isolated_batch_processes",
                     "args": {**reference.get("common_configuration", {}), "batch_sizes": list(BATCHES)},
                     "hardware": reference.get("hardware", {}), "reference": reference.get("reference")},
        "common_configuration_sha256": digest(reference.get("common_configuration", {})),
        "cross_campaign_audit": {"compared_fields": list(compared_fields) + ["reference_content", "inputs_content"],
            "bank_hash_equality_required": False, "initial_cache_match_scope": "within each B/process across policies",
            "unique_processes": len({row["pid"] for row in campaigns}), "independent_repeats_per_configuration": 1,
            "confidence_intervals": None},
        "counts": {"campaigns": len(campaigns), "conditions": len(conditions),
                   "physical_groups": sum(row["physical_groups"] for row in campaigns), "physical_windows": len(windows)},
        "conditions": conditions, "windows": windows, "notes": notes}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                             if isinstance(value, (dict, list)) else value for key, value in row.items()})


def write_report(report, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    by_condition = {(row["batch_size"], row["composition"]): row for row in report["conditions"]}
    rows = table_rows(report)
    for row in rows:
        condition = by_condition[(row["batch_size"], row["composition"])]
        row.update(pid=condition["pid"], campaign_path=condition["campaign_path"],
                   prefill_bank_sha256=condition["prefill_bank_sha256"], alias_of=condition.get("alias_of"),
                   baseline_tokens_per_second=condition["timing"].get("baseline", {}).get("aggregate_tokens_per_second"),
                   independent_repeats=1)
    write_csv(output / "summary.csv", rows)
    write_csv(output / "windows.csv", report["windows"])
    lines = ["# Isolated Per-Batch Throughput Summary", "", f"Audit status: **{report['status']}**.", "",
             "| B | Composition | Policy | Throughput (tok/s) | Gain vs. Paired Baseline | PID |",
             "|---:|---|---|---:|---:|---:|"]
    for row in rows:
        gain = row.get("gain_percent")
        gain_text = f"{gain:+.2f}%" if gain is not None else "failed paired check"
        comp_label = "Replicated" if row["composition"] == "replicated" else "Distinct"
        lines.append(f"| {row['batch_size']} | {comp_label} | "
                     f"{row['policy']} | {row['aggregate_tokens_per_second']:.2f} | {gain_text} | {row['pid']} |")
    lines += ["", "## Measurement Scope", ""] + [f"- {note}" for note in report["notes"]]
    lines += ["", f"Total: {report['counts']['physical_groups']} physical groups and "
              f"{report['counts']['physical_windows']} timed windows. Raw wall times, token counts, execution order, "
              "and paired baselines are recorded in `windows.csv` and `summary.json`; B=1 labels are counted once.", "",
              "## Audit Findings", ""] + ([f"- {error}" for error in report["errors"]] or ["None."])
    if report["status"] != "completed":
        lines += ["", "Incomplete or invalid records were detected; values above are diagnostic only."]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = audit_campaigns(args.campaign_dirs)
    write_report(report, args.output_dir)
    print(json.dumps({"status": report["status"], "counts": report["counts"],
                      "errors": len(report["errors"]), "output_dir": str(args.output_dir)}, ensure_ascii=False))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
