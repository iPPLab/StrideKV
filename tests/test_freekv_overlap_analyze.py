"""Pure-Python tests for FreeKV CUDA activity overlap and dependency-wait accounting."""

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from benchmarks import freekv_overlap_analyze as a


class FreeKVOverlapAnalysisTests(unittest.TestCase):
    def test_interval_difference_and_clipping(self):
        self.assertEqual(
            a.subtract([[10, 30], [35, 50]], [[0, 13], [17, 23], [25, 38]]),
            [[13, 17], [23, 25], [38, 50]],
        )
        self.assertEqual(a.clipped([(5, 15), (10, 25), (35, 38)], (8, 36)), [[8, 25], [35, 36]])

    def trace_fixture(self, path, events=True):
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(
                """
CREATE TABLE NVTX_EVENTS (globalTid INTEGER, start INTEGER, end INTEGER, text TEXT);
CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME
    (globalTid INTEGER, correlationId INTEGER, start INTEGER, end INTEGER, name TEXT);
CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
    (deviceId INTEGER, contextId INTEGER, streamId INTEGER, correlationId INTEGER,
     start INTEGER, end INTEGER, shortName TEXT);
"""
            )
            tags = [
                (0, 90, "step/8"),
                (53, 85, "recall_spec/8/2"),
                (100, 300, "window"),
                (101, 280, "step/9"),
                (102, 108, "qkv/9/2"),
                (108, 132, "gate/9/2"),
                (132, 137, "wait_spec/9/2"),
                (137, 145, "attention/9/2"),
                (180, 205, "select_corr/9/3"),
                (205, 218, "wait_corr/9/3"),
                (206, 214, "recall_corr/9/3"),
                (218, 224, "attention/9/3"),
                (253, 263, "recall_spec/9/3"),
                (301, 330, "tail"),
            ]
            db.executemany(
                "INSERT INTO NVTX_EVENTS VALUES (1,?,?,?)",
                [(start, end, f"freekv_profile/{name}") for start, end, name in tags],
            )
            apis = [
                (1, 65, 69, "cudaLaunchKernel"),
                (2, 103, 104, "cudaLaunchKernel"),
                (3, 109, 110, "cudaLaunchKernel"),
                (4, 111, 132, "cudaStreamSynchronize"),
                (5, 133, 134, "cudaStreamWaitEvent"),
                (6, 134, 135, "cudaStreamWaitEvent"),
                (7, 138, 141, "cudaLaunchKernel"),
                (8, 199, 200, "cudaLaunchKernel"),
                (9, 206, 207, "cudaLaunchKernel"),
                (10, 214, 215, "cudaStreamWaitEvent"),
                (11, 218, 219, "cudaLaunchKernel"),
                (12, 255, 257, "cudaLaunchKernel"),
                (13, 70, 72, "cudaEventRecord"),
                (14, 212, 213, "cudaEventRecord"),
            ]
            db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1,?,?,?,?)", apis)
            activities = [
                (2, 1, 95, 145, "recall_zero_copy_kernel"),
                (1, 2, 110, 126, "QKV"),
                (1, 3, 126, 131, "corr_blend_kernel"),
                (1, 7, 145, 175, "attention"),
                (1, 8, 201, 205, "selection"),
                (2, 9, 207, 225, "recall_zero_copy_kernel"),
                (1, 11, 225, 240, "attention"),
                (2, 12, 275, 312, "recall_zero_copy_kernel"),
            ]
            db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,1,?,?,?,?,?)", activities)
            if events:
                db.executescript(
                    """
CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION
    (deviceId INTEGER, contextId INTEGER, streamId INTEGER, correlationId INTEGER, eventSyncId INTEGER);
CREATE TABLE CUPTI_ACTIVITY_KIND_CUDA_EVENT
    (deviceId INTEGER, contextId INTEGER, streamId INTEGER, correlationId INTEGER,
     eventSyncId INTEGER, timestamp INTEGER);
INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (0,1,1,5,20),(0,1,1,6,20),(0,1,1,10,21);
INSERT INTO CUPTI_ACTIVITY_KIND_CUDA_EVENT VALUES (0,1,2,13,20,145),(0,1,2,14,21,225);
"""
                )

    def test_real_sqlite_schema_shape_and_cross_step_waits(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.sqlite"
            self.trace_fixture(trace)
            r = a.trace_report(trace, expect_steps=1)
        self.assertEqual(r["measured_steps"], [9])
        self.assertEqual(r["wall_ns"], 200)
        self.assertEqual(r["tail_wall_ns"], 29)
        self.assertEqual(r["tail_recall_active_ns"], 11)
        self.assertEqual(
            r["steady_activity"]["recall"],
            dict(
                active_ns=88,
                overlapped_with_model_compute_ns=16,
                nonoverlapped_ns=72,
                overlap_fraction=16 / 88,
            ),
        )
        wait = r["dependency_wait"]
        self.assertEqual(wait["counts"]["event_occurrence_matches"], 3)
        self.assertEqual(wait["exposed_ns"], 10)
        self.assertEqual(wait["by_phase_ns"], dict(recall_spec=4, recall_corr=6))
        self.assertEqual(wait["exposed_intervals"][0]["producer_jobs"], [["recall_spec", 8, 2]])
        self.assertEqual(sum(r["exclusive_accounting_ns"].values()), 200)

    def test_native_scope_fallback_uncounted_unknown_activity(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.sqlite"
            self.trace_fixture(trace, events=False)
            r = a.trace_report(trace)
        w = r["dependency_wait"]
        self.assertEqual(w["counts"]["native_scope_matches"], 3)
        self.assertEqual(w["exposed_ns"], 10)
        self.assertGreater(r["exclusive_accounting_ns"]["unattributed_steady_residual"], 0)

    def test_unresolved_producer_does_not_report_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.sqlite"
            self.trace_fixture(trace)
            with closing(sqlite3.connect(trace)) as db, db:
                db.execute(
                    "UPDATE NVTX_EVENTS SET text='freekv_profile/recall_spec/6/2' "
                    "WHERE text='freekv_profile/recall_spec/8/2'"
                )
                db.execute(
                    "UPDATE NVTX_EVENTS SET text='freekv_profile/recall_corr/7/3' "
                    "WHERE text='freekv_profile/recall_corr/9/3'"
                )
            r = a.trace_report(trace)
        w = r["dependency_wait"]
        self.assertIsNone(w["exposed_ns"])
        self.assertEqual(w["counts"]["unresolved_consumer_groups"], 2)

    def test_counter_denominators_and_native_untriggered_pages(self):
        d = dict(
            measured_first_step=9,
            measured_last_step=10,
            logical_bytes_per_recalled_head_page=16384,
            counters=[
                dict(step=8, layer=4, corrected_heads=[[True, True], [True, True]], correction_trigger=True),
                dict(
                    step=9,
                    layer=4,
                    corrected_heads=[[False, True], [False, False]],
                    correction_trigger=True,
                    reselection="corr",
                    recall_corr_pages=[[2, 3], [0, 1]],
                ),
                dict(
                    step=10,
                    layer=4,
                    corrected_heads=[[False, False], [False, False]],
                    correction_trigger=False,
                    recall_spec_pages=[[0, 0], [0, 0]],
                ),
            ],
        )
        r = a.counter_report(d)
        self.assertEqual(r["correction_rates"]["layer_steps"], dict(eligible=2, corrected=1, fraction=0.5))
        self.assertEqual(r["correction_rates"]["request_layer_steps"]["fraction"], 0.25)
        self.assertEqual(r["correction_rates"]["kv_head_layer_steps"]["fraction"], 0.125)
        self.assertEqual(r["counts"]["recall_corr_pages_on_untriggered_heads"], 3)
        self.assertEqual(r["logical_recall_bytes_per_phase"]["corr"], 6 * 16384)
        self.assertEqual(r["counts"]["recall_spec_zero_page_layer_calls"], 1)


if __name__ == "__main__":
    unittest.main()
