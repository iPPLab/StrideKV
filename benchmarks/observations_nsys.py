"""Export and analyze Nsight CUDA/NVTX traces without summing overlapping work.

The graph contains host API order, stream command order, event record/wait
edges, and blocking synchronization edges. Event occurrences use eventSyncId.
Nsight's synchronization activity spans describe the API, not GPU wait time.
Unexplained launch/scheduling gaps remain separate from measured kernel work.
"""

import argparse
from bisect import bisect_right
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess


def export_sqlite(source):
    nsys = os.environ.get("STRIDEKV_NSYS") or shutil.which("nsys") or "nsys"
    importer = (
        os.environ.get("STRIDEKV_NSYS_IMPORTER")
        or shutil.which("QdstrmImporter")
        or "QdstrmImporter"
    )
    env = dict(os.environ)
    preload = os.environ.get("STRIDEKV_NSYS_LD_PRELOAD")
    if preload:
        env["LD_PRELOAD"] = preload
    report = source.with_suffix(".nsys-rep")
    if not report.exists():
        subprocess.run([importer, "-i", str(source.with_suffix(".qdstrm")),
                        "-o", str(report)], env=env, check=True)
    database = source.with_suffix(".sqlite")
    if not database.exists():
        subprocess.run([nsys, "export", "--type", "sqlite",
                        "--output", str(database), str(report)], env=env, check=True)
    return database


def phase_category(phase):
    if phase.startswith("selection"):
        return "selection"
    if phase in ("correction_check", "k_rebuild", "v_load", "attention"):
        return phase
    if "wait" in phase:
        return "waiting_residual"
    return "other_model" if phase != "unscoped" else "unscoped_host"


class Scopes:
    def __init__(self, rows):
        self.by_thread = defaultdict(list)
        for row in rows:
            name = row.get("text") or ""
            if name.startswith("obs:") and row["end"] is not None:
                _, step, layer, kind, phase = name.split(":", 4)
                self.by_thread[row["globalTid"]].append(dict(
                    start=row["start"], end=row["end"], step=int(step), layer=int(layer),
                    kind=kind, phase=phase))
        self.starts = {}
        for tid, spans in self.by_thread.items():
            spans.sort(key=lambda x: (x["start"], -x["end"]))
            self.starts[tid] = [x["start"] for x in spans]

    def at(self, tid, timestamp):
        spans = self.by_thread.get(tid, [])
        index = bisect_right(self.starts.get(tid, []), timestamp) - 1
        # Scopes are shallow; a containing outer scope may precede a completed
        # inner scope. The original NVTX observer currently emits flat scopes.
        for j in range(index, max(-1, index - 16), -1):
            span = spans[j]
            if span["start"] <= timestamp <= span["end"]:
                return {k: span[k] for k in ("step", "layer", "kind", "phase")}
        return dict(step=-1, layer=-1, kind="unscoped", phase="unscoped")


def exclusive_path(nodes, end):
    """Latest-ready predecessor path. Every interval is counted exactly once."""
    segments, selected, cursor = [], set(), end
    while nodes[cursor]["parents"]:
        if cursor in selected:
            raise ValueError("cycle in timeline dependencies")
        selected.add(cursor)
        node = nodes[cursor]
        parent = max(node["parents"], key=lambda i: nodes[i]["time"])
        start, stop = nodes[parent]["time"], node["time"]
        if stop < start:
            raise ValueError(f"negative dependency {parent}->{cursor}: {stop - start} ns")
        if stop > start:
            segments.append(dict(start_ns=start, end_ns=stop, duration_ns=stop-start,
                                 category=node["category"], resource=node["resource"],
                                 phase=node["phase"], kind=node["kind"], step=node["step"],
                                 layer=node["layer"], node=cursor, parent=parent))
        cursor = parent
    selected.add(cursor)
    return list(reversed(segments)), selected


def interval_union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def intersection_ns(first, second):
    total = i = j = 0
    while i < len(first) and j < len(second):
        total += max(0, min(first[i][1], second[j][1])-max(first[i][0], second[j][0]))
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return total


def analyze(database, pre_capture_synchronized=False, account_same_stream_overlap=False):
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    def rows(table):
        return [dict(r) for r in connection.execute("SELECT * FROM " + table)] if table in tables else []
    strings = {r["id"]: r["value"] for r in rows("StringIds")}
    nvtx = rows("NVTX_EVENTS")
    for row in nvtx:
        row["text"] = row.get("text") or strings.get(row.get("textId"), "")
    scopes = Scopes(nvtx)
    runtime = sorted(rows("CUPTI_ACTIVITY_KIND_RUNTIME"), key=lambda r: r["start"])
    if not runtime or not scopes.by_thread:
        raise ValueError("Trace lacks CUDA API or observation NVTX scopes")
    apis = {r["correlationId"]: r for r in runtime}
    if len(apis) != len(runtime):
        raise ValueError("Analysis requires one process with unique runtime correlations")
    origin = min(r["start"] for r in runtime)
    nodes = []
    def node(timestamp, parents, resource, meta=None, category=None, **extra):
        meta = meta or dict(phase="unscoped", kind="unscoped", step=-1, layer=-1)
        nodes.append(dict(time=timestamp, parents=list(dict.fromkeys(parents)),
                          resource=resource, category=category or phase_category(meta["phase"]),
                          **meta, **extra))
        return len(nodes)-1
    root = node(origin, [], "origin", category="origin")
    host_last = {}
    for api in runtime:
        tid = api["globalTid"]
        meta = scopes.at(tid, api["start"])
        api["meta"], api["name"] = meta, strings[api["nameId"]]
        start = node(api["start"], [host_last.get(tid, root)], "host_between_apis", meta)
        end = node(api["end"], [start], "host_api", meta, api_name=api["name"])
        api["start_node"], api["end_node"] = start, end
        host_last[tid] = end

    commands = []
    for table, resource in (("CUPTI_ACTIVITY_KIND_KERNEL", "kernel"),
                            ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"),
                            ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
        for row in rows(table):
            api = apis.get(row["correlationId"])
            if api is None:
                raise ValueError(f"GPU activity lacks runtime correlation: {row['correlationId']}")
            name = strings.get(row.get("shortName"), resource)
            commands.append(dict(type="work", resource=resource, name=name, api=api,
                                 start=row["start"], end=row["end"],
                                 stream=(row["deviceId"], row["contextId"], row["streamId"])))
    events = rows("CUPTI_ACTIVITY_KIND_CUDA_EVENT")
    if not events or any(not e.get("eventSyncId") for e in events):
        raise ValueError("Event record occurrences/eventSyncId required for this dependency analysis")
    for row in events:
        commands.append(dict(type="event", api=apis[row["correlationId"]], end=row["timestamp"],
                             key=(row["contextId"], row["eventSyncId"]),
                             stream=(row["deviceId"], row["contextId"], row["streamId"])))
    captured_event_keys = {(row["contextId"],row["eventSyncId"]) for row in events}
    pre_capture_events = []
    incomplete_queries = []
    excluded_boundary_sync = []
    for row in rows("CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"):
        api = apis.get(row["correlationId"])
        if api is None:
            if row["start"] >= max(r["end"] for r in runtime) or row["end"] <= origin:
                excluded_boundary_sync.append(row)
                continue
            raise ValueError(f"Synchronization inside capture lacks runtime API: {row}")
        if "Query" in api["name"] and api.get("returnValue",0) != 0:
            # Nsight exports unsuccessful event/stream queries in the same
            # activity table as synchronization. Not-ready queries do not
            # wait for the device and must never create blocking edges.
            incomplete_queries.append(dict(correlation=api["correlationId"], name=api["name"],
                                           return_value=api["returnValue"]))
            continue
        # Nsight's exported syncType groups operations differently from
        # CUPTI's synchronization enum (both StreamWaitEvent and
        # StreamSynchronize can be 2). The API name determines whether the
        # host blocks; never reinterpret the exported integer as CUPTI.
        name = api["name"]
        if "StreamWaitEvent" in name:
            sync_type = 2
        elif "StreamSynchronize" in name or "StreamQuery" in name:
            sync_type = 3
        elif "DeviceSynchronize" in name or "CtxSynchronize" in name:
            sync_type = 4
        elif "EventSynchronize" in name or "EventQuery" in name:
            sync_type = 1
        else:
            raise ValueError(f"Unknown synchronization API {name}: {row}")
        commands.append(dict(type="sync", api=api, sync_type=sync_type,
                             exported_sync_type=row["syncType"],
                             key=(row["contextId"], row.get("eventSyncId")),
                             stream=(row["deviceId"], row["contextId"], row["streamId"])))
    commands.sort(key=lambda r: (r["api"]["start"], r.get("start", 0)))
    tails, recorded, waits, activity = {}, {}, [], defaultdict(int)
    event_markers = []
    timestamp_overlaps = []
    pending_waits = defaultdict(list)
    for command in commands:
        api, stream = command["api"], command["stream"]
        tail, launch = tails.get(stream, root), api["start_node"]
        meta = api["meta"]
        if command["type"] == "work":
            parents = [tail, launch]
            ready = max(nodes[i]["time"] for i in parents)
            accounting_start = command["start"]
            if command["start"] < ready:
                # Occasionally the raw trace places a memcpy's start before
                # the preceding same-stream kernel ends. Strict analysis is
                # the default. An explicit diagnostic option can assign the
                # shared interval to its predecessor, preserving every raw
                # timestamp and reporting the exact attribution ambiguity.
                # This does not repair cross-stream/event dependency errors.
                same_stream_work = (nodes[tail]["resource"] in ("kernel", "memcpy", "memset")
                                    and nodes[tail]["time"] == ready
                                    and nodes[launch]["time"] <= command["start"])
                if not account_same_stream_overlap or not same_stream_work or command["end"] < ready:
                    raise ValueError(f"Measured GPU activity precedes known dependency by {ready-command['start']} ns: {command}")
                timestamp_overlaps.append(dict(stream=stream, correlation=api["correlationId"],
                    resource=command["resource"], predecessor=tail, raw_start_ns=command["start"],
                    raw_end_ns=command["end"], accounting_start_ns=ready,
                    overlap_ns=ready-command["start"], phase=meta))
                accounting_start = ready
            start = node(accounting_start, parents, "launch_or_scheduling_gap", meta,
                         category="launch_or_scheduling_gap", stream=stream)
            end = node(command["end"], [start], command["resource"], meta,
                       stream=stream, kernel=command["name"])
            tails[stream] = end
            consumer_waits = pending_waits.pop(stream, [])
            for wait in consumer_waits:
                others = [nodes[w["dependency"]]["time"] for w in consumer_waits if w is not wait]
                # API end is a conservative host-ready bound; the GPU can
                # begin before an asynchronous launch API returns. Preserve
                # API-start and API-end bounds, never add these to path time.
                before = max(nodes[wait["previous"]]["time"], *others, origin)
                source_end = nodes[wait["dependency"]]["time"]
                wait.update(consumer=start, consumer_phase=meta,
                            minimum_exposed_interval_ns=[min(source_end,max(before,api["end"])),source_end],
                            minimum_exposed_kernel_wait_ns=max(0, source_end-max(before, api["end"])),
                            kernel_wait_using_api_start_ns=max(0, source_end-max(before, api["start"])))
            activity[phase_category(meta["phase"])] += command["end"] - command["start"]
            command["start_node"], command["end_node"] = start, end
        elif command["type"] == "event":
            ready = max(nodes[i]["time"] for i in (tail, launch))
            # Event record order supplies dependency edges. The extra
            # device-completion markers can disagree across streams and are
            # instrumented operations themselves. Do not shift physical
            # timestamps or count those markers as real loading work. Use
            # the known producer/API readiness and retain unobserved event
            # processing in the consumer's launch/scheduling residual.
            end = node(ready, [tail, launch], "event_record_ready", meta,
                       category="event_anchor", stream=stream)
            event_markers.append(dict(key=command["key"], known_ready_ns=ready,
                                      observed_completion_ns=command["end"]))
            tails[stream] = recorded[command["key"]] = end
        elif command["sync_type"] == 2:
            if command["key"] not in recorded:
                if not pre_capture_synchronized or command["key"] in captured_event_keys:
                    raise ValueError("Wait references an unready/unverified event outside the captured trace")
                recorded[command["key"]] = root
                pre_capture_events.append(command["key"])
            dependency = recorded[command["key"]]
            parents = [tail, launch, dependency]
            join = node(max(nodes[i]["time"] for i in parents), parents, "stream_wait_join", meta,
                        category="waiting_residual", stream=stream)
            tails[stream] = join
            wait = dict(node=join, previous=tail, dependency=dependency, launch=launch,
                        stream=stream, dependency_phase={k:nodes[dependency][k]
                            for k in ("phase", "kind", "step", "layer")}, **meta)
            waits.append(wait)
            pending_waits[stream].append(wait)
        else:
            if command["sync_type"] == 1:
                if command["key"] not in recorded:
                    if not pre_capture_synchronized or command["key"] in captured_event_keys:
                        raise ValueError("Event sync/query lacks a verified recorded occurrence")
                    recorded[command["key"]] = root
                    pre_capture_events.append(command["key"])
                dependencies = [recorded[command["key"]]]
            elif command["sync_type"] == 3:
                dependencies = [tail]
            elif command["sync_type"] == 4:
                dependencies = [v for s, v in tails.items() if s[:2] == stream[:2]]
            else:
                raise ValueError(f"Unknown sync type {command['sync_type']}")
            for dependency in dependencies:
                if nodes[dependency]["time"] > api["end"]:
                    raise ValueError(f"Blocking API ends {nodes[dependency]['time']-api['end']} ns before dependency: {command}; dependency={nodes[dependency]}")
                nodes[api["end_node"]]["parents"].append(dependency)

    last_api = max(runtime, key=lambda r: r["end"])
    end = node(max(last_api["end"], max(nodes[i]["time"] for i in tails.values())),
               [last_api["end_node"], *tails.values()], "capture_tail", category="capture_tail")
    path, selected = exclusive_path(nodes, end)
    totals, resources, cells = defaultdict(int), defaultdict(int), defaultdict(int)
    for segment in path:
        totals[segment["category"]] += segment["duration_ns"]
        resources[segment["resource"]] += segment["duration_ns"]
        cells[(segment["category"], segment["resource"])] += segment["duration_ns"]
    if sum(totals.values()) != nodes[end]["time"]-origin:
        raise AssertionError("Exclusive path does not recover the observed timeline")
    gaps = interval_union((s["start_ns"],s["end_ns"]) for s in path
                          if s["resource"] == "launch_or_scheduling_gap")
    work_intervals = defaultdict(list)
    for command in commands:
        if command["type"] == "work":
            category = phase_category(command["api"]["meta"]["phase"])
            work_intervals[category].append((command["start"],command["end"]))
    work_intervals["selection_k_v_union"] = [interval for category in ("selection","k_rebuild","v_load")
                                             for interval in work_intervals[category]]
    concurrent = {category:intersection_ns(gaps,interval_union(intervals))/1e6
                  for category,intervals in work_intervals.items()}
    # A selected join indicates a causal branch on this observed critical path.
    # The readiness delay at enqueue is an annotation, not another additive
    # contribution; later host work can hide it before the next GPU consumer.
    for wait in waits:
        ready = max(nodes[wait["previous"]]["time"], nodes[wait["launch"]]["time"])
        wait["enqueue_dependency_delay_ns"] = max(0, nodes[wait["dependency"]]["time"]-ready)
        wait["on_selected_critical_path"] = wait["node"] in selected
    connection.close()
    digest = hashlib.sha256()
    with Path(database).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return dict(status="completed", database=str(database), clock="Nsight monotonic nanoseconds",
                database_sha256=digest.hexdigest(),
                analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                origin_ns=origin, end_ns=nodes[end]["time"],
                observed_span_ms=(nodes[end]["time"]-origin)/1e6,
                critical_path_ms={k:v/1e6 for k,v in totals.items()},
                critical_resources_ms={k:v/1e6 for k,v in resources.items()},
                critical_phase_resource_ms=[dict(category=k[0], resource=k[1], ms=v/1e6)
                                            for k,v in cells.items()],
                gpu_activity_sum_ms={k:v/1e6 for k,v in activity.items()},
                critical_scheduling_gap_concurrent_gpu_activity_ms=concurrent,
                concurrency_note="These are intersections of measured GPU activity with the exclusive path's launch/scheduling gaps. Categories can overlap; their values are not additive. Concurrent work suggests possible resource contention but does not prove a causal scheduling dependency. Such gaps remain unattributed in the primary decomposition.",
                waits=waits, critical_path=path,
                counts=dict(nodes=len(nodes), runtime=len(runtime), events=len(events),
                            commands=len(commands), waits=len(waits)),
                excluded_boundary_sync=excluded_boundary_sync,
                pre_capture_synchronized=pre_capture_synchronized,
                pre_capture_event_keys=pre_capture_events,
                nonblocking_incomplete_queries=incomplete_queries,
                timestamp_overlaps=timestamp_overlaps,
                timestamp_overlap_total_ms=sum(r["overlap_ns"] for r in timestamp_overlaps)/1e6,
                timestamp_consistency="inconsistent_same_stream_intervals" if timestamp_overlaps else "passed",
                overlap_accounting_note="When explicitly enabled, overlapping prefixes of consecutive same-stream work are assigned to the predecessor. Raw GPU activity durations are unchanged. The overlap total measures attribution ambiguity, not additional wait or a statistical confidence bound. Strict causal consistency has not passed when this list is nonempty.",
                event_completion_markers=event_markers,
                note="Activity sums can overlap. Only the exclusive path is additive. Host API gaps are attributed to the next launch scope, with unscoped gaps explicit. Event records supply stream dependencies using producer/API readiness; extra device event markers are retained separately and never used to shift measured timestamps. Unobserved event processing belongs to launch/scheduling residuals. Exposed kernel-wait annotations are lower bounds on waiting for known GPU work, not additional elapsed time. Event tracing itself can introduce overhead/false dependencies: validate against event-tracing-off and bare runs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pre-capture-synchronized",action="store_true",
                        help="Assert a verified full-device sync before capture; required for old trace metadata")
    parser.add_argument("--account-same-stream-overlap",action="store_true",
                        help="Diagnostic exclusive accounting with explicitly reported raw timestamp overlaps")
    args = parser.parse_args()
    database = args.input if args.input.suffix == ".sqlite" else export_sqlite(args.input)
    metadata = args.input.with_suffix(".json")
    synced = args.pre_capture_synchronized
    if metadata.exists():
        synced |= json.loads(metadata.read_text()).get("pre_capture_device_synchronized",False)
    result = analyze(database, synced, args.account_same_stream_overlap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:result[k] for k in ("status", "observed_span_ms", "critical_path_ms", "critical_resources_ms", "counts")}, indent=2))
