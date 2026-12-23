"""Make compact, nonadditive-safe tables from validated dependency traces."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from benchmarks.observations_nsys import interval_union


def summarize(source, per_cell=False):
    trace = json.loads(source.read_text())
    if trace.get("timestamp_consistency") != "passed":
        raise ValueError(f"Strict timestamp validation is missing: {source}")
    group, cells = defaultdict(float), defaultdict(float)
    for segment in trace["critical_path"]:
        group[(segment["kind"],segment["category"],segment["resource"])]+=segment["duration_ns"]/1e6
        if per_cell:
            cells[(segment["step"],segment["layer"],segment["kind"],segment["category"],segment["resource"])]+=segment["duration_ns"]/1e6
    waits, cell_waits = defaultdict(list), defaultdict(list)
    for wait in trace["waits"]:
        if wait.get("on_selected_critical_path") and "minimum_exposed_interval_ns" in wait:
            waits[(wait["kind"],wait["phase"])].append(wait["minimum_exposed_interval_ns"])
            if per_cell:
                cell_waits[(wait["step"],wait["layer"],wait["kind"],wait["phase"])].append(wait["minimum_exposed_interval_ns"])
    result = dict(source=str(source), database=trace["database"],
        database_sha256=trace["database_sha256"], analysis_source_sha256=trace["analysis_source_sha256"],
        observed_span_ms=trace["observed_span_ms"],
        exclusive_phase_ms=trace["critical_path_ms"], exclusive_resource_ms=trace["critical_resources_ms"],
        critical_kind_phase_resource_ms=[dict(kind=k[0],phase=k[1],resource=k[2],ms=v) for k,v in sorted(group.items())],
        gpu_activity_sum_ms=trace["gpu_activity_sum_ms"],
        scheduling_gap_concurrent_activity_ms=trace["critical_scheduling_gap_concurrent_gpu_activity_ms"],
        selected_wait_bounds=[dict(kind=k[0],phase=k[1],waits=len(v),
            union_minimum_exposed_ms=sum(end-start for start,end in interval_union(v))/1e6)
            for k,v in sorted(waits.items())],
        note="Only exclusive phase/resource tables sum to elapsed trace time. Activity sums and concurrent-activity intersections can overlap. Wait annotations are conservative bounds for known GPU dependencies, not additional elapsed time or a no-correction counterfactual. Scheduling gaps remain a separate category.")
    if per_cell:
        if abs(sum(cells.values())-trace["observed_span_ms"]) > 1e-5:
            raise ValueError("Per-cell exclusive accounting does not recover elapsed time")
        result["exclusive_cells"] = [dict(step=k[0],layer=k[1],kind=k[2],phase=k[3],resource=k[4],ms=v)
                                     for k,v in sorted(cells.items())]
        result["wait_cells"] = [dict(step=k[0],layer=k[1],kind=k[2],phase=k[3],selected_waits=len(v),
            union_minimum_exposed_ms=sum(end-start for start,end in interval_union(v))/1e6)
            for k,v in sorted(cell_waits.items())]
        result["per_cell_note"] = ("Step/layer identify the captured host scope, with -1 retaining unscoped work. "
            "Exclusive cell contributions sum to observed span. Per-cell wait bounds can overlap each other "
            "and the exclusive contributions, so their sum is not total elapsed wait. Join these tables to "
            "the separately verified telemetry using step/layer; an absent scoped contribution is not evidence "
            "that no correction work ran off the selected critical path.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--per-cell",action="store_true",help="Export layer/step contributions and nonadditive wait bounds")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    results = [summarize(path,args.per_cell) for path in args.inputs]
    if args.per_cell:
        for result in results:
            for key in ("exclusive_cells","wait_cells"):
                rows = result.pop(key)
                destination = args.output/(Path(result["source"]).stem+"."+key+".csv")
                if rows:
                    with destination.open("w",newline="") as stream:
                        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows(rows)
                result[key+"_artifact"] = dict(path=str(destination) if rows else None,rows=len(rows))
    (args.output/"trace_summary.json").write_text(json.dumps(results,indent=2)+"\n")
    with (args.output/"exclusive_phase.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=("source","phase","milliseconds","fraction_of_span"))
        writer.writeheader()
        for result in results:
            for phase,ms in result["exclusive_phase_ms"].items():
                writer.writerow(dict(source=result["source"],phase=phase,milliseconds=ms,
                                     fraction_of_span=ms/result["observed_span_ms"]))
    print(json.dumps(dict(status="completed",traces=len(results),output=str(args.output))))
