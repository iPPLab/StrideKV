"""Nsight SQLite compatibility wrapper for Figure 2(a) decode-time analysis.

Handles Nsight exports where optional event completion timestamps are absent or
where post-decode profiler shutdown synchronization records appear after the
measured device drain, while keeping the original archived SQLite export intact.
"""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def shutdown_after_decode(connection):
    """Identify profiler shutdown only after the measured GPU queue is drained."""
    connection.row_factory = sqlite3.Row
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    required = {
        "NVTX_EVENTS", "ThreadNames", "StringIds", "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION", "CUPTI_ACTIVITY_KIND_KERNEL",
    }
    if not required <= tables:
        return None
    scope = connection.execute("""
        SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) AS name
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
        WHERE COALESCE(n.text, s.value) LIKE 'obs:%' AND n.end IS NOT NULL
        ORDER BY n.end DESC LIMIT 1
    """).fetchone()
    if scope is None or not scope["name"].endswith(":decode:drain_wait"):
        return None
    drain = connection.execute("""
        SELECT y.*, r.start AS runtime_start, r.end AS runtime_end,
               r.globalTid AS runtime_thread, s.value AS runtime_name
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON s.id=r.nameId
        JOIN CUPTI_ACTIVITY_KIND_SYNCHRONIZATION y ON y.correlationId=r.correlationId
        WHERE r.globalTid=? AND r.start>=? AND s.value LIKE 'cudaDeviceSynchronize%'
          AND y.syncType=4 AND y.contextId>0
          AND y.start>=r.start AND y.end<=r.end
        ORDER BY r.end DESC LIMIT 1
    """, (scope["globalTid"], scope["end"])).fetchone()
    if drain is None:
        return None
    gpu_end = max(
        connection.execute(f"SELECT COALESCE(MAX(end), 0) FROM {table}").fetchone()[0]
        for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")
        if table in tables
    )
    if not (scope["end"] <= gpu_end <= drain["end"]):
        return None

    boundary = drain["runtime_end"]
    runtime = [dict(row) for row in connection.execute("""
        SELECT r.*, s.value AS name FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON s.id=r.nameId WHERE r.end>? ORDER BY r.start
    """, (boundary,))]
    sync = [dict(row) for row in connection.execute("""
        SELECT y.*, r.globalTid AS runtime_thread
        FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION y
        LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=y.correlationId
        WHERE y.end>? ORDER BY y.start
    """, (boundary,))]
    if not runtime:
        return None
    profiler_threads = {row[0] for row in connection.execute("""
        SELECT t.globalTid FROM ThreadNames t JOIN StringIds s ON s.id=t.nameId
        WHERE s.value='[NSys Comms]'
    """)}
    if any(
        row["start"] < boundary or row["globalTid"] not in profiler_threads
        or row["name"] != "cuCtxSynchronize"
        for row in runtime
    ):
        raise ValueError("Unexpected CUDA API after Figure 2(a) device drain")
    paired_runtime = {row["correlationId"]: row for row in runtime}
    paired_sync = set()
    sentinel = 2**32 - 1
    for row in sync:
        if (
            row["start"] < boundary or row["syncType"] != 4
            or row["globalPid"] != drain["globalPid"] or row["deviceId"] != drain["deviceId"]
            or any(row[key] != sentinel for key in ("streamId", "eventId", "eventSyncId"))
        ):
            raise ValueError("Unexpected synchronization after Figure 2(a) device drain")
        correlation = row["correlationId"]
        if row["runtime_thread"] is None:
            first_profiler = runtime[0]
            if not (
                drain["correlationId"] < correlation < first_profiler["correlationId"]
                and row["contextId"] == drain["contextId"] and row["end"] <= first_profiler["start"]
            ):
                raise ValueError("Unverified orphan synchronization after Figure 2(a) device drain")
        else:
            api = paired_runtime[correlation]
            if not (row["contextId"] == 0 and api["start"] <= row["start"] <= row["end"] <= api["end"]):
                raise ValueError("Unexpected profiler context synchronization timing")
            paired_sync.add(correlation)
    if paired_sync != set(paired_runtime):
        raise ValueError("Incomplete profiler shutdown synchronization records")
    return {
        "terminal_decode_scope": dict(scope),
        "final_model_device_synchronize": dict(drain),
        "last_gpu_activity_end_ns": gpu_end,
        "cuda_runtime_excluded": runtime,
        "cuda_synchronizations_excluded": sync,
    }


def prepare_database(database):
    database = database.resolve(strict=True)
    archived_sha256 = sha256(database)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as original:
        columns = {row[1] for row in original.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_CUDA_EVENT)")}
        if columns and "eventSyncId" not in columns:
            raise ValueError("Nsight export lacks CUDA event record occurrence IDs")
        add_timestamp = bool(columns) and "timestamp" not in columns
        shutdown = shutdown_after_decode(original)
        if not add_timestamp and shutdown is None:
            return database, {
                "archived_path": str(database),
                "archived_sha256": archived_sha256,
                "analysis_path": str(database),
                "analysis_sha256": archived_sha256,
                "nullable_completion_timestamp_added": False,
                "post_decode_profiler_shutdown": None,
            }

        suffix = ".decode_boundary_compat.sqlite" if shutdown else ".event_timestamp_compat.sqlite"
        compat = database.with_suffix(suffix)
        with tempfile.TemporaryDirectory(dir=database.parent) as directory:
            candidate = Path(directory) / compat.name
            with closing(sqlite3.connect(candidate)) as derived:
                original.backup(derived)
                if add_timestamp:
                    derived.execute("ALTER TABLE CUPTI_ACTIVITY_KIND_CUDA_EVENT ADD COLUMN timestamp INTEGER")
                if shutdown:
                    for table, records in (
                        ("CUPTI_ACTIVITY_KIND_RUNTIME", shutdown["cuda_runtime_excluded"]),
                        ("CUPTI_ACTIVITY_KIND_SYNCHRONIZATION", shutdown["cuda_synchronizations_excluded"]),
                    ):
                        removed = derived.executemany(
                            f"DELETE FROM {table} WHERE correlationId=?",
                            [(row["correlationId"],) for row in records],
                        )
                        if removed.rowcount != len(records):
                            raise ValueError(f"Unexpected number of profiler rows in {table}")
                derived.commit()
            if sha256(database) != archived_sha256:
                raise ValueError("The archived export changed during compatibility preparation")
            derived_sha256 = sha256(candidate)
            try:
                compat.hardlink_to(candidate)
            except FileExistsError:
                if sha256(compat) != derived_sha256:
                    raise ValueError(f"Existing compatibility database differs: {compat}")

    return compat, {
        "archived_path": str(database),
        "archived_sha256": archived_sha256,
        "analysis_path": str(compat),
        "analysis_sha256": derived_sha256,
        "nullable_completion_timestamp_added": add_timestamp,
        "post_decode_profiler_shutdown": shutdown,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--bare", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from benchmarks.paper_length_scaling import run_analyze

    database, receipt = prepare_database(args.database)
    run_analyze([
        "--database", str(database), "--profile", str(args.profile),
        "--bare", str(args.bare), "--output", str(args.output),
    ])
    summary = json.loads(args.output.read_text())
    if summary["database_sha256"] != receipt["analysis_sha256"]:
        raise ValueError("The analyzed database SHA256 differs from its compatibility receipt")
    summary["trace_database_compatibility"] = receipt
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
