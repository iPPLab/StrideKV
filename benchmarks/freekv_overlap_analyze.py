"""Analyze Nsight Systems SQLite traces and counter dumps for FreeKV CUDA profiling.

Nsight timestamps are intervals on one clock. Activity overlap and causal
dependency waits are reported separately: the wait estimator tracks each named
recall completion, the consuming stream, and the next GPU command's API return,
leaving unresolved prerequisites in the unattributed wall-time residual.
"""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from benchmarks.observations_nsys import interval_union, intersection_ns


RECALL = frozenset({"recall_spec", "recall_corr", "recall_init", "recall_unscoped", "recall_shadow"})
SELECT = frozenset({"select_spec", "select_corr", "select_init", "select_shadow"})
MODEL = frozenset({"attention", "qkv", "ffn", "other_model"})
WAITS = dict(wait_spec="recall_spec", wait_corr="recall_corr", wait_init="recall_init")
RUNTIME = "CUPTI_ACTIVITY_KIND_RUNTIME"
DRIVER = "CUPTI_ACTIVITY_KIND_DRIVER"
KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
MEMCPY = "CUPTI_ACTIVITY_KIND_MEMCPY"
MEMSET = "CUPTI_ACTIVITY_KIND_MEMSET"
EVENT = "CUPTI_ACTIVITY_KIND_CUDA_EVENT"
SYNC = "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"
NVTX = "NVTX_EVENTS"
PHASE_PATTERN = re.compile(r"^freekv_profile/([^/]+)(?:/(\d+))?(?:/(-?\d+))?$")


@dataclass(frozen=True)
class Scope:
    phase: str
    step: int | None
    layer: int | None
    start: int
    end: int
    thread: int | None


@dataclass(frozen=True)
class Api:
    correlation: int
    name: str
    start: int
    end: int
    scope: Scope | None


@dataclass(frozen=True)
class Activity:
    name: str
    kind: str
    start: int
    end: int
    stream: tuple
    api: Api | None
    phase: str


def ns(intervals):
    return sum(end - start for start, end in intervals)


def clipped(intervals, window):
    start, end = window
    return interval_union(
        (max(a, start), min(b, end))
        for a, b in intervals
        if a < end and b > start and b > a
    )


def subtract(intervals, occupied):
    """Difference of two sorted unions, preserving disjoint boundaries."""
    result, occupied_index = [], 0
    for begin, end in intervals:
        while occupied_index < len(occupied) and occupied[occupied_index][1] <= begin:
            occupied_index += 1
        i = occupied_index
        while i < len(occupied) and occupied[i][0] < end:
            stop, resume = occupied[i]
            if stop > begin:
                result.append([begin, stop])
            begin = max(begin, resume)
            if begin >= end:
                break
            i += 1
        if begin < end:
            result.append([begin, end])
    return result


def intersect(first, second):
    i = j = 0
    result = []
    while i < len(first) and j < len(second):
        lo = max(first[i][0], second[j][0])
        hi = min(first[i][1], second[j][1])
        if lo < hi:
            result.append([lo, hi])
        if first[i][1] <= second[j][1]:
            i += 1
        else:
            j += 1
    return result


class ScopeIndex:
    """Track the most specific complete NVTX range at each host launch time."""

    def __init__(self, scopes):
        by_thread = defaultdict(list)
        for scope in scopes:
            by_thread[scope.thread].append(scope)
        self.segments = {}
        for thread, values in by_thread.items():
            changes = sorted(
                (time, opening, index)
                for index, scope in enumerate(values)
                for time, opening in ((scope.start, True), (scope.end, False))
            )
            active, times, winners = set(), [], []
            for time, opening, index in changes:
                if opening:
                    active.add(index)
                else:
                    active.discard(index)

                # A layer or step annotation is less specific than a work phase.
                def priority(item):
                    scope = values[item]
                    is_work = scope.phase not in ("window", "step", "layer")
                    return is_work, scope.start, -scope.end, item

                selected = max(active, key=priority) if active else None
                times.append(time)
                winners.append(values[selected] if selected is not None else None)
            self.segments[thread] = times, winners

    def at(self, thread, time):
        times, values = self.segments.get(thread, ((), ()))
        index = bisect_right(times, time) - 1
        return values[index] if index >= 0 else None


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def name_for(row, strings, fields):
    for field in fields:
        value = row.get(field)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, int) and value in strings:
            return strings[value]
    return ""


def device_stream(row):
    return row.get("deviceId"), row.get("contextId"), row.get("streamId")


def identify_phase(name, kind, api):
    scope = api.scope if api else None
    phase = scope.phase if scope else None
    if kind == "kernel" and ("recall_zero_copy" in name or "recall_cuda_cpy" in name):
        if phase == "launch_spec":
            return "recall_spec"
        return phase if phase in RECALL else "recall_unscoped"
    if phase in RECALL and kind in ("memcpy", "kernel"):
        return phase
    if phase in SELECT or phase in ("gate", "probe", "key_shadow"):
        return phase
    if phase in ("attention", "ffn", "qkv"):
        return phase if kind == "kernel" else "other_device"
    if kind == "kernel" and scope and scope.step is not None:
        return "other_model"
    return "other_device"


def read_trace(path):
    path = Path(path).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {NVTX, KERNEL}
        if not required <= names or not ({RUNTIME, DRIVER} & names):
            raise ValueError("Nsight export lacks NVTX, device kernels, or CUDA launch provenance")

        def rows(table):
            if table in names:
                for row in db.execute('SELECT * FROM "' + table + '"'):
                    yield dict(row)

        strings = {r["id"]: r["value"] for r in rows("StringIds")}
        scopes = []
        for row in rows(NVTX):
            match = PHASE_PATTERN.fullmatch(name_for(row, strings, ("text", "textId", "nameId")))
            if match is None or not row.get("end") or row["end"] <= row["start"]:
                continue
            phase, step, layer = match.groups()
            scopes.append(
                Scope(
                    phase,
                    int(step) if step else None,
                    int(layer) if layer else None,
                    row["start"],
                    row["end"],
                    row.get("globalTid"),
                )
            )
        index = ScopeIndex(scopes)
        apis = defaultdict(list)
        for table in (RUNTIME, DRIVER):
            for row in rows(table):
                correlation = row.get("correlationId")
                name = name_for(row, strings, ("name", "nameId"))
                if correlation is None or not name:
                    continue
                scope = index.at(row.get("globalTid"), row["start"])
                apis[correlation].append(Api(correlation, name, row["start"], row["end"], scope))

        def launch(correlation):
            candidates = apis.get(correlation, ())
            annotated = [a for a in candidates if a.scope is not None]
            if len({a.scope.thread for a in annotated}) > 1:
                raise ValueError(f"CUDA correlation {correlation} spans annotated host threads")
            return min(annotated or candidates, key=lambda a: a.end - a.start, default=None)

        activities = []
        for table, kind in ((KERNEL, "kernel"), (MEMCPY, "memcpy"), (MEMSET, "memset")):
            for row in rows(table):
                name = name_for(row, strings, ("shortName", "demangledName", "mangledName", "name"))
                api = launch(row.get("correlationId"))
                phase = identify_phase(name, kind, api)
                if row["end"] > row["start"]:
                    activities.append(
                        Activity(name, kind, row["start"], row["end"], device_stream(row), api, phase)
                    )

        def api_rows(table, op):
            out = []
            for row in rows(table):
                api = next((a for a in apis.get(row.get("correlationId"), ()) if op in a.name), None)
                if api:
                    out.append((row, api))
            return out

        events = api_rows(EVENT, "EventRecord")
        sync = api_rows(SYNC, "StreamWaitEvent")
        return scopes, activities, apis, events, sync, names


def _step_phase(api):
    if api and api.scope:
        return api.scope.phase, api.scope.step, api.scope.layer
    return None, None, None


def _event_key(row):
    generation = row.get("eventSyncId")
    return (row.get("contextId"), generation) if generation else None


def _recall_target(api):
    phase, step, layer = _step_phase(api)
    if phase not in WAITS or step is None or layer is None:
        return None
    return WAITS[phase], step - 1 if phase == "wait_spec" else step, layer


def _cuda_waits(apis, sync, compute_streams):
    by_api = {api.correlation: row for row, api in sync}
    for candidates in apis.values():
        api = next((a for a in candidates if "StreamWaitEvent" in a.name), None)
        if api is None:
            continue
        row = by_api.get(api.correlation)
        target = _recall_target(api)
        if row:
            yield api, device_stream(row), _event_key(row), target
        elif target and len(compute_streams) == 1:
            yield api, next(iter(compute_streams)), None, target


def dependency_wait(activities, apis, events, sync, window):
    """Exclusive lower bounds for the GPU activity blocking a known consumer."""
    compute_streams = {a.stream for a in activities if a.phase == "attention" and a.kind == "kernel"}
    if not compute_streams:
        return (
            dict(
                status="unavailable",
                reason="no annotated attention stream",
                exposed_ns=None,
                counts={},
            ),
            {},
        )
    per_stream = defaultdict(list)
    recall_jobs = defaultdict(list)
    for activity in activities:
        if activity.api is not None:
            per_stream[activity.stream].append(activity)
            phase, step, layer = _step_phase(activity.api)
            if activity.phase in RECALL and step is not None and layer is not None:
                recall_jobs[activity.phase, step, layer].append(activity)
    api_starts = {}
    for stream, span in per_stream.items():
        span.sort(key=lambda a: (a.api.start, a.start))
        api_starts[stream] = [a.api.start for a in span]

    event_records = {}
    for row, api in events:
        key = _event_key(row)
        timestamp = row.get("timestamp")
        if key is not None and timestamp is not None:
            event_records[key] = row, api, timestamp
    waiting = defaultdict(list)
    counts = Counter()
    for api, stream, key, target in _cuda_waits(apis, sync, compute_streams):
        if stream not in compute_streams:
            continue
        if api.start >= window[1] or api.end <= window[0]:
            continue
        counts["candidate_recall_wait_apis"] += int(target is not None)
        span = per_stream[stream]
        i = bisect_left(api_starts[stream], api.end)
        if i >= len(span):
            counts["without_consumer"] += int(target is not None)
            continue
        waiting[stream, i].append((api, key, target))

    intervals = defaultdict(list)
    matches = []
    for (stream, i), candidates in waiting.items():
        if not any(target for _, _, target in candidates):
            continue
        consumer = per_stream[stream][i]
        prior_end = max(window[0], per_stream[stream][i - 1].end if i else window[0])
        other_ready = max(prior_end, consumer.api.end)
        recall_ready = {}
        uncertain = False
        for api, key, target in candidates:
            record = event_records.get(key)
            if target is None:
                if record:
                    other_ready = max(other_ready, record[2])
                else:
                    uncertain = True
                continue
            if record:
                record_phase, record_step, record_layer = _step_phase(record[1])
                if record_phase not in (*RECALL, "launch_spec", "spec_submit") or (
                    record_step,
                    record_layer,
                ) != target[1:]:
                    counts["unexpected_event_producer"] += 1
                    uncertain = True
                    continue
            work = recall_jobs.get(target)
            if not work or any(item.api.start >= api.start for item in work):
                counts["missing_recall_producer"] += 1
                uncertain = True
                continue
            done = max(item.end for item in work)
            if done > consumer.start:
                counts["inconsistent_timestamps"] += 1
                uncertain = True
                continue
            counts["event_occurrence_matches" if record else "native_scope_matches"] += 1
            recall_ready[target] = max(done, recall_ready.get(target, 0))
        if uncertain or not recall_ready:
            counts["unresolved_consumer_groups"] += 1
            continue
        phases = defaultdict(list)
        for (phase, _, _), finish in recall_ready.items():
            phases[phase].append(finish)
        largest = max(max(done) for done in phases.values())
        labels = [phase for phase, done in phases.items() if max(done) == largest]
        if len(labels) != 1:
            other_ready = max(other_ready, largest)
        phase = labels[0]
        for label, done in phases.items():
            if label != phase:
                other_ready = max(other_ready, max(done))
        if largest > other_ready:
            spans = clipped([(other_ready, largest)], window)
            intervals[phase].extend(spans)
            matches.extend(
                dict(
                    phase=phase,
                    start=a,
                    end=b,
                    consumer_step=_step_phase(consumer.api)[1],
                    producer_jobs=[list(k) for k in recall_ready],
                )
                for a, b in spans
            )
        counts["resolved_consumer_groups"] += 1
    union = interval_union(span for spans in intervals.values() for span in spans)
    status = "partial_lower_bound" if counts["resolved_consumer_groups"] else "unavailable"
    return (
        dict(
            status=status,
            exposed_ns=ns(union) if status != "unavailable" else None,
            by_phase_ns={k: ns(interval_union(v)) for k, v in intervals.items()},
            counts=dict(counts),
            exposed_intervals=matches,
            note=(
                "Lower bound from last native recall work minus consumer launch return, "
                "preceding stream work, and other known prerequisites. Unresolved or "
                "ambiguous joins are omitted and cannot imply zero wait."
            ),
        ),
        intervals,
    )


def trace_report(path, expect_steps=None):
    scopes, acts, apis, events, sync, tables = read_trace(path)
    windows = [s for s in scopes if s.phase == "window"]
    if len(windows) != 1:
        raise ValueError(f"Expected one complete freekv_profile/window, found {len(windows)}")
    bounds = windows[0]
    tails = [s for s in scopes if s.phase == "tail" and bounds.start <= s.start <= s.end]
    if len(tails) > 1:
        raise ValueError("Expected no more than one freekv_profile/tail")
    wall = bounds.start, bounds.end
    tail = (tails[0].start, tails[0].end) if tails else None
    steady = bounds.start, min(bounds.end, tail[0]) if tail else bounds.end
    if wall[1] <= wall[0] or steady[1] <= steady[0]:
        raise ValueError("Invalid trace measurement window")
    steps = sorted(
        {
            s.step
            for s in scopes
            if s.phase == "step" and s.step is not None and wall[0] <= s.start and s.end <= wall[1]
        }
    )
    if not steps or steps != list(range(steps[0], steps[-1] + 1)):
        raise ValueError(f"Measured NVTX decode steps are incomplete: {steps}")
    if expect_steps is not None and len(steps) != expect_steps:
        raise ValueError(f"Expected {expect_steps} measured steps but saw {len(steps)}")
    device = {a.stream[0] for a in acts if a.start < wall[1] and a.end > wall[0]}
    if len(device) != 1:
        raise ValueError(f"Expected one GPU in the measured interval, observed {device}")
    reported_acts = [a for a in acts if a.start < wall[1] and a.end > wall[0]]
    stats = defaultdict(list)
    for a in reported_acts:
        stats[a.phase].append((a.start, a.end))

    def activity_view(window):
        compute = clipped((p for k in MODEL for p in stats[k]), window)
        recall_by_type = {k: clipped(stats[k], window) for k in sorted(RECALL)}
        recall = interval_union(i for spans in recall_by_type.values() for i in spans)

        def describe(spans):
            total = ns(spans)
            overlapped = intersection_ns(spans, compute)
            return dict(
                active_ns=total,
                overlapped_with_model_compute_ns=overlapped,
                nonoverlapped_ns=total - overlapped,
                overlap_fraction=overlapped / total if total else None,
            )

        return dict(
            model_compute_union_ns=ns(compute),
            recall=describe(recall),
            phases={k: describe(v) for k, v in recall_by_type.items()},
            phase_work_ns={
                k: sum(
                    min(b, window[1]) - max(a, window[0])
                    for a, b in spans
                    if a < window[1] and b > window[0]
                )
                for k, spans in sorted(stats.items())
            },
        )

    waits, wait_intervals = dependency_wait(acts, apis, events, sync, steady)
    wall_stats = activity_view(wall)
    steady_stats = activity_view(steady)
    gate_sync = clipped(
        (
            (api.start, api.end)
            for c in apis.values()
            for api in c
            if "StreamSynchronize" in api.name and _step_phase(api)[0] == "gate"
        ),
        steady,
    )
    compute_streams = {a.stream for a in reported_acts if a.phase == "attention" and a.kind == "kernel"}
    exclusive_inputs = {}
    for phase in (
        "gate",
        "probe",
        "select_corr",
        "select_init",
        "select_shadow",
        "key_shadow",
        "recall_shadow",
        "attention",
        "qkv",
        "ffn",
        "other_model",
    ):
        exclusive_inputs[phase] = [
            (a.start, a.end)
            for a in reported_acts
            if a.stream in compute_streams and a.phase == phase
        ]
    exclusive_inputs.update({f"exposed_{phase}": spans for phase, spans in sorted(wait_intervals.items())})
    steady_assigned, totals = [], {}
    for phase, spans in exclusive_inputs.items():
        contribution = subtract(clipped(spans, steady), steady_assigned)
        totals[phase] = ns(contribution)
        steady_assigned = interval_union([*steady_assigned, *contribution])
    totals["unattributed_steady_residual"] = steady[1] - steady[0] - ns(steady_assigned)
    totals["tail_drain"] = wall[1] - steady[1]
    assert sum(totals.values()) == wall[1] - wall[0]
    tail_recall = clipped(((a.start, a.end) for a in acts if a.phase in RECALL), tail) if tail else []
    return dict(
        path=str(path),
        sha256=fingerprint(path),
        timestamp_unit="ns",
        interval_ns=list(wall),
        steady_interval_ns=list(steady),
        measured_steps=steps,
        tail_wall_ns=(tail[1] - tail[0]) if tail else 0,
        tail_recall_active_ns=ns(tail_recall),
        tail_interval_ns=list(tail) if tail else None,
        wall_ns=wall[1] - wall[0],
        steady_activity=steady_stats,
        full_window_activity=wall_stats,
        correction_gate_host_sync_api_wall_union_ns=ns(gate_sync),
        dependency_wait=waits,
        exclusive_accounting_ns=totals,
        exclusive_accounting_ms_per_step={k: v / len(steps) / 1e6 for k, v in totals.items()},
        annotated_attention_stream_count=len(compute_streams),
        optional_tables_missing=sorted({MEMCPY, MEMSET, EVENT, SYNC} - tables),
        launch_unmatched_activity_count=sum(a.api is None or a.api.scope is None for a in reported_acts),
        notes=[
            "Recall activities include the linked zero-copy GPU kernels, even without CUDA memcpy rows.",
            "Recall concurrency uses activity interval unions. Nonoverlapped activity and actual decoder waits are distinct.",
            "Gate host synchronization time includes upstream CUDA work and is a separate descriptive figure.",
            "Exclusive accounting uses identified model-stream work and established recall-wait lower bounds; the rest is residual.",
        ],
    )


def counter_report(data):
    rows = data.get("counters")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Counter artifact has no per-layer observations")
    start = data.get("measured_first_step")
    end = data.get("measured_last_step")
    counts = Counter()
    shape = cells = None
    seen, positions = set(), set()
    per_step = defaultdict(Counter)
    for row in rows:
        step, layer = row["step"], row["layer"]
        if (start is not None and step < start) or (end is not None and step > end):
            continue
        if (step, layer) in seen:
            raise ValueError(f"Duplicate per-layer row {step}/{layer}")
        seen.add((step, layer))
        positions.add(step)
        cumulative = per_step[step]
        cumulative["recorded_layer_steps"] += 1
        mask = row.get("corrected_heads")
        if mask is not None:
            if not mask or not mask[0] or any(
                len(request) != len(mask[0]) or any(type(head) is not bool for head in request)
                for request in mask
            ):
                raise ValueError(f"Invalid corrected-head mask at {step}/{layer}")
            here = len(mask), len(mask[0])
            shape = shape or here
            if shape != here:
                raise ValueError("Corrected-head mask shape changed")
            cells = here
            triggered = any(map(any, mask))
            if bool(row.get("correction_trigger")) != triggered:
                raise ValueError(f"Correction branch disagrees with head mask at {step}/{layer}")
            cumulative["eligible_layer_steps"] += 1
            cumulative["eligible_request_layer_steps"] += here[0]
            cumulative["eligible_kv_head_layer_steps"] += here[0] * here[1]
            cumulative["corrected_kv_head_layer_steps"] += sum(sum(request) for request in mask)
            cumulative["corrected_request_layer_steps"] += sum(map(any, mask))
            cumulative["corrected_layer_steps"] += int(triggered)
        branch = row.get("reselection")
        if branch in ("init", "corr"):
            cumulative[f"reselected_{branch}_layer_steps"] += 1
        elif branch is not None:
            raise ValueError(f"Unexpected reselection branch {branch}")
        for phase in ("spec", "corr", "init"):
            pages = row.get(f"recall_{phase}_pages")
            if pages is None:
                continue
            if not pages or not pages[0] or any(
                len(request) != len(pages[0]) or any(type(i) is not int or i < 0 for i in request)
                for request in pages
            ):
                raise ValueError(f"Invalid {phase} page counters at {step}/{layer}")
            page_shape = len(pages), len(pages[0])
            if cells is not None and cells != page_shape:
                raise ValueError("Recall page counters do not match the mask shape")
            cells = page_shape
            n = sum(sum(request) for request in pages)
            cumulative[f"recall_{phase}_layer_calls"] += 1
            cumulative[f"recall_{phase}_zero_page_layer_calls"] += int(n == 0)
            cumulative[f"recall_{phase}_pages"] += n
            if phase == "corr" and mask is not None:
                cumulative["recall_corr_pages_on_untriggered_heads"] += sum(
                    n_poc
                    for row_p, row_m in zip(pages, mask)
                    for n_poc, hit in zip(row_p, row_m)
                    if not hit
                )
    if not positions:
        raise ValueError("No counter records in measured step range")
    for recorded in per_step.values():
        counts.update(recorded)
    rates = {}
    for scope in ("layer_steps", "request_layer_steps", "kv_head_layer_steps"):
        eligible = counts[f"eligible_{scope}"]
        rates[scope] = dict(
            eligible=eligible,
            corrected=counts[f"corrected_{scope}"],
            fraction=counts[f"corrected_{scope}"] / eligible if eligible else None,
        )
    bytes_per_page = data.get("logical_bytes_per_recalled_head_page")
    if bytes_per_page is not None and (type(bytes_per_page) is not int or bytes_per_page < 1):
        raise ValueError("Invalid logical bytes per recalled KV-head page")
    logical_bytes = (
        {phase: counts[f"recall_{phase}_pages"] * bytes_per_page for phase in ("spec", "corr", "init")}
        if bytes_per_page
        else None
    )
    return dict(
        counts=dict(counts),
        measured_steps=sorted(positions),
        mask_shape=list(shape) if shape else None,
        logical_recall_bytes_per_phase=logical_bytes,
        logical_bytes_per_recalled_head_page=bytes_per_page,
        correction_rates=rates,
        by_step={str(k): dict(v) for k, v in sorted(per_step.items())},
        note=(
            "Each denominator is eligible (post-bootstrap) work. Layer-step any, "
            "request-layer-step any, and individual KV-head rates differ."
        ),
    )


def _load_json(path):
    return json.loads(Path(path).read_bytes())


def _token_identity(data):
    return data.get("output_token_sha256") or data.get("output_sha256")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--counters", type=Path)
    parser.add_argument("--trace-worker", type=Path, help="Worker JSON for the traced execution")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    if not any((args.trace, args.timing, args.counters)):
        parser.error("Supply at least one trace, timing, or counter artifact")
    result = dict(status="completed", analysis_sha256=fingerprint(__file__))
    source_reports = {}
    for name in ("timing", "counters", "trace_worker"):
        path = getattr(args, name)
        if path:
            data = _load_json(path)
            source_reports[name] = data
            result[f"{name}_source"] = dict(
                path=str(path),
                sha256=fingerprint(path),
                output_token_sha256=_token_identity(data),
            )
    identities = [identity for d in source_reports.values() if (identity := _token_identity(d))]
    if len(set(identities)) > 1:
        raise ValueError("Worker modes produced different token traces")
    workloads = [d["workload_identity"] for d in source_reports.values() if "workload_identity" in d]
    if workloads and any(workload != workloads[0] for workload in workloads[1:]):
        raise ValueError("Worker modes disagree on the captured workload")
    if workloads:
        result["workload_identity"] = workloads[0]
    result["output_token_identity"] = dict(
        artifacts_with_hash=len(identities),
        submitted_worker_artifacts=len(source_reports),
        all_workers_match=(len(identities) == len(source_reports) and len(identities) > 1),
    )
    if args.trace:
        result["trace"] = trace_report(args.trace, args.steps)
    if args.counters:
        result["counters"] = counter_report(source_reports["counters"])
    if args.timing:
        keys = (
            "wall_seconds",
            "final_pending_tail_seconds",
            "ms_per_batch_step",
            "useful_tokens_per_second",
            "measured_steps",
            "measured_first_step",
            "measured_last_step",
            "timing_eligible",
        )
        result["timing"] = {k: source_reports["timing"][k] for k in keys if k in source_reports["timing"]}
    if args.timing and args.trace_worker:
        bare_wall = source_reports["timing"].get("wall_seconds")
        traced_wall = source_reports["trace_worker"].get("wall_seconds")
        if bare_wall and traced_wall:
            result["trace_to_bare_wall_ratio"] = traced_wall / bare_wall
    if args.trace and args.counters and result["trace"]["measured_steps"] != result["counters"]["measured_steps"]:
        raise ValueError("Trace and counters cover different decode steps")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output),
                "matched_worker_token_hashes": result["output_token_identity"]["all_workers_match"],
            }
        )
    )


if __name__ == "__main__":
    main()
