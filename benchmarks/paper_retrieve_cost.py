"""Plan and summarize original-baseline retrieval-cost profiles on the CUDA host.

Reuses paper_length_scaling's capture, same-prefill controls, native-kernel
audit, and strict dependency graph. No model/cache implementation is changed.
Mandatory generated-token appends are separate from historical retrieval.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from benchmarks import paper_length_scaling as length_harness


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def integers(value):
    result = [int(item) for item in value.split(",") if item]
    if len(set(result)) != len(result) or any(item <= 0 for item in result):
        raise ValueError("Use unique positive integers")
    return result


def plan(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batches", default="1,2,4,8,16,32")
    parser.add_argument("--length", type=int, default=15360)
    parser.add_argument("--extra-lengths", default="")
    parser.add_argument("--length-batch", type=int, default=8)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--profile-steps", type=int, default=50)
    parser.add_argument("--data-root", default="data/ruler/data")
    parser.add_argument("--model-path", default="weights/Llama-3-8B-Instruct-Gradient-1048k")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--nsys", default=os.environ.get("STRIDEKV_NSYS", "nsys"))
    parser.add_argument("--importer", default=os.environ.get("STRIDEKV_NSYS_IMPORTER", "QdstrmImporter"))
    parser.add_argument("--cpus", default="", help="Optional CPU affinity mask passed to taskset -c")
    args = parser.parse_args(argv)
    destination = args.output_root / "plan.json"
    if destination.exists():
        raise FileExistsError("Use a fresh output root; previous campaigns are preserved")
    batches, extra_lengths = integers(args.batches), integers(args.extra_lengths)
    length_harness._validate_native_shape(args.budget, 8)
    points = [(args.length, batch) for batch in batches]
    for length in extra_lengths:
        if (length, args.length_batch) not in points:
            points.append((length, args.length_batch))
    jobs = []
    for length, batch in points:
        name = f"l{length}_b{batch}_p{args.budget}"
        point_root = args.output_root / name
        length_harness.run_plan([
            "--output-root", str(point_root), "--lengths", str(length),
            "--batch-size", str(batch), "--budget", str(args.budget),
            "--warmup-steps", str(args.warmup_steps), "--profile-steps", str(args.profile_steps),
            "--data-root", args.data_root, "--model-path", args.model_path,
            "--python", args.python, "--nsys", args.nsys, "--importer", args.importer,
        ])
        point_plan = json.loads((point_root / "plan.json").read_text())
        commands = point_plan["jobs"][0]["commands"]
        supervised = []
        for stage, command in zip(("bare", "capture"), commands[:2]):
            module_index = command.index("-m")
            python_index = module_index - 1
            if command[-2] != "--output":
                raise ValueError("Unexpected upstream command layout")
            prefix = ["taskset", "-c", args.cpus, *command[:python_index]] if args.cpus else list(command[:python_index])
            supervised.append(dict(
                id=f"{name}_{stage}", module=command[module_index + 1],
                args=command[module_index + 2:-2], output=command[-1],
                prefix=prefix,
                timeout_seconds=3600,
            ))
        gpu_plan = point_root / "supervised.json"
        write(gpu_plan, dict(output_root=str(point_root / "supervisor"), jobs=supervised))
        jobs.append(dict(id=name, length=length, batch=batch, budget=args.budget,
                         supervised_plan=str(gpu_plan), commands=commands,
                         summary=commands[-1][-1]))
    write(destination, dict(
        args=vars(args), jobs=jobs,
        harness_sources={str(Path(__file__)): digest(__file__),
                         str(Path(length_harness.__file__)): digest(length_harness.__file__)},
        design="One fresh bare process and one capture process per configuration; 8 warmup and 50 measured steps by default. Each capture includes two existing same-prefill numerical controls. Batch points use the first B distinct QA2 records (nested population), not B copies of one request. Each context uses complete separately generated tasks. No independent-run error bars are implied.",
        accounting="Historical retrieve = selection + K reconstruction/cache maintenance + V loading on the exclusive dependency-critical path. Mandatory new-token appends remain a separate category and remain part of the total decode-time denominator. Selected wait bounds are annotations and must never be added to exclusive phase totals.",
    ))
    print(json.dumps(dict(plan=str(destination), points=len(jobs))))


def run(argv):
    parser = argparse.ArgumentParser(description="Sequential CUDA capture and CPU trace analysis")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--only", help="Comma-separated point IDs; omitted runs the full plan")
    args = parser.parse_args(argv)
    document = json.loads(args.plan.read_text())
    for source, expected in document["harness_sources"].items():
        if digest(source) != expected:
            raise ValueError(f"Harness changed after planning: {source}")
    selected = set(args.only.split(",")) if args.only else {job["id"] for job in document["jobs"]}
    known = {job["id"] for job in document["jobs"]}
    if not selected or selected - known:
        raise ValueError(f"Unknown or empty point selection: {selected - known}")
    from benchmarks.observations_suite import run as run_supervised
    for job in document["jobs"]:
        if job["id"] not in selected:
            continue
        run_supervised(Path(job["supervised_plan"]))
        export, analyze = job["commands"][2:]
        sqlite = Path(analyze[analyze.index("--database") + 1])
        if not sqlite.exists():
            subprocess.run(export, check=True)
        summary = Path(job["summary"])
        if not summary.exists():
            subprocess.run(analyze, check=True)
        elif json.loads(summary.read_text()).get("status") != "completed":
            raise ValueError(f"Preserve and investigate incomplete analysis: {summary}")
        aggregate(["--plan", str(args.plan), "--output", str(args.plan.parent / "summary.json")])


def exclusive_breakdown(phases, span):
    """No wait/activity sums: these bins partition the selected path exactly."""
    if not math.isfinite(span) or span <= 0:
        raise ValueError("Invalid trace span")
    if any(not math.isfinite(value) or value < 0 for value in phases.values()):
        raise ValueError("Invalid phase duration")
    if abs(sum(phases.values()) - span) > 1e-5:
        raise ValueError("Exclusive phases do not conserve elapsed time")
    bins = dict(retrieve=0., append=0., attention=0., ffn=0., other_model=0., residual=0.)
    for phase, value in phases.items():
        if phase in ("selection", "k_rebuild", "v_load"):
            bins["retrieve"] += value
        elif phase == "cache_append":
            bins["append"] += value
        elif phase in ("attention", "ffn", "other_model"):
            bins[phase] += value
        else:
            bins["residual"] += value
    if abs(sum(bins.values()) - span) > 1e-5:
        raise AssertionError("Coarse accounting is not additive")
    return bins


def aggregate(argv):
    parser = argparse.ArgumentParser(description="Retain all points and report perturbation without selecting a trend")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    document = json.loads(args.plan.read_text())
    rows, pending = [], []
    from benchmarks.observations_trace_summary import summarize
    for job in document["jobs"]:
        source = Path(job["summary"])
        if not source.exists():
            pending.append(dict(id=job["id"], status="pending"))
            continue
        result = json.loads(source.read_text())
        if result.get("status") != "completed" or not result.get("same_prefill_controls_passed"):
            pending.append(dict(id=job["id"], status=result.get("status", "invalid")))
            continue
        if any(result[key] != job[key] for key in ("length", "batch", "budget")):
            raise ValueError(f"Configuration mismatch: {source}")
        critical = source.with_suffix(".critical.json")
        detail = summarize(critical)
        if (detail["database_sha256"] != result["database_sha256"] or
                detail["exclusive_phase_ms"] != result["exclusive_phase_ms"]):
            raise ValueError(f"Critical trace and summary mismatch: {source}")
        bins = exclusive_breakdown(result["exclusive_phase_ms"], result["total_ms"])
        row = dict(id=job["id"], length=result["length"], batch=result["batch"],
                   budget=result["budget"], decode_steps=result["decode_steps"],
                   total_ms=result["total_ms"], bare_window_ms=result["bare_window_ms"],
                   profile_to_bare_ratio=result["profile_to_bare_ratio"],
                   profile_to_local_reference_ratios=result["profile_to_local_reference_ratios"],
                   exclusive_ms=bins,
                   exclusive_ms_per_step={key: value / result["decode_steps"] for key, value in bins.items()},
                   exclusive_fraction={key: value / result["total_ms"] for key, value in bins.items()},
                   selected_wait_bounds=detail["selected_wait_bounds"],
                   residual_detail_ms={key: value for key, value in result["exclusive_phase_ms"].items()
                                       if key not in ("selection", "k_rebuild", "v_load", "cache_append", "attention", "ffn", "other_model")},
                   hardware=result["hardware"], profile_active_fraction=result["profile_active_fraction"],
                   source=str(source), source_sha256=digest(source), critical_sha256=digest(critical))
        rows.append(row)
    rows.sort(key=lambda row: (row["length"], row["batch"]))
    write(args.output, dict(status="completed" if not pending else "partial", records=rows, pending=pending,
          plan_sha256=digest(args.plan), expected_points=len(document["jobs"]),
          accounting=document["accounting"], design=document["design"],
          timing_note="Capture/bare and capture/local ratios are diagnostic, not a correction factor. Local controls occur before capture inside the Nsight-launched process; a ratio near one cannot establish absence of profiler perturbation. Retain all residuals, failed captures, and nonmonotonic results."))
    fields = ("id", "length", "batch", "budget", "decode_steps", "total_ms", "bare_window_ms", "profile_to_bare_ratio")
    bin_names = ("retrieve", "append", "attention", "ffn", "other_model", "residual")
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, *[f"{key}_fraction" for key in bin_names],
                                                     *[f"{key}_ms_per_step" for key in bin_names]])
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row[key] for key in fields},
                             **{f"{key}_fraction": row["exclusive_fraction"][key] for key in bin_names},
                             **{f"{key}_ms_per_step": row["exclusive_ms_per_step"][key] for key in bin_names}})
    print(json.dumps(dict(completed=len(rows), pending=len(pending), output=str(args.output))))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("plan", "run", "aggregate"):
        raise SystemExit("usage: paper_retrieve_cost {plan|run|aggregate} [arguments]")
    {"plan": plan, "run": run, "aggregate": aggregate}[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
