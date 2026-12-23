import sqlite3
import tempfile
from pathlib import Path
import unittest

from benchmarks.observations_nsys import analyze


class NsightDependencyTests(unittest.TestCase):
    def trace(self, path, late_host=False):
        c = sqlite3.connect(path)
        c.executescript('''
        CREATE TABLE StringIds(id INTEGER, value TEXT);
        CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,text TEXT,globalTid INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,
                                                correlationId INTEGER,nameId INTEGER,returnValue INTEGER DEFAULT 0);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,deviceId INTEGER,
                   contextId INTEGER,streamId INTEGER,correlationId INTEGER,shortName INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_CUDA_EVENT(timestamp INTEGER,deviceId INTEGER,
                   contextId INTEGER,streamId INTEGER,correlationId INTEGER,eventId INTEGER,eventSyncId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(start INTEGER,end INTEGER,deviceId INTEGER,
                   contextId INTEGER,streamId INTEGER,correlationId INTEGER,syncType INTEGER,eventSyncId INTEGER);
        ''')
        c.executemany('INSERT INTO StringIds VALUES (?,?)', [(1,'cudaLaunchKernel'),(2,'cudaEventRecord'),
                      (3,'cudaStreamWaitEvent'),(4,'cudaDeviceSynchronize'),(5,'kernel'),(6,'cudaEventQuery')])
        late = 10500 if late_host else 2800
        apis = [(0,100,1,1),(1000,1500,2,2),(1600,1700,3,3),(1800,2000,4,1),
                (2100,2300,5,1),(2400,2500,6,2),(2600,2700,7,3),
                (late,late+100,8,1),(late+200,12100,9,4)]
        c.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME (start,end,globalTid,correlationId,nameId) VALUES (?,?,?,?,?)',
                      [(a,b,10,i,n) for a,b,i,n in apis])
        c.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?,?)',(2750,2760,10,10,6,600))
        for start,end,corr,name in apis:
            phase = {1:'selection',4:'v_load',5:'k_rebuild',8:'attention'}.get(corr,'kv_join_wait')
            c.execute('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)',
                      (start,end,'obs:0:0:refresh:'+phase,10))
        c.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)',
                      [(2000,4000,0,1,7,1,5),(5000,10000,0,1,13,4,5),
                       (5000,8000,0,1,7,5,5),(10700 if late_host else 10200,12000,0,1,7,8,5)])
        # Same reusable eventId, different record occurrences. Joining eventId
        # instead of eventSyncId creates a false edge and breaks this example.
        c.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_CUDA_EVENT VALUES (?,?,?,?,?,?,?)',
                      [(4500,0,1,7,2,99,1),(10100,0,1,13,6,99,2)])
        c.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (?,?,?,?,?,?,?,?)',
                      [(1600,1700,0,1,13,3,2,1),(2600,2700,0,1,7,7,2,2),
                       (late+200,12100,0,1,4294967295,9,4,4294967295),
                       (2750,2760,0,1,4294967295,10,1,2)])
        c.commit()
        c.close()

    def test_parallel_k_v_only_counts_the_critical_branch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.sqlite'
            self.trace(path)
            result = analyze(path)
        self.assertAlmostEqual(sum(result['critical_path_ms'].values()), .0121)
        self.assertAlmostEqual(result['critical_path_ms']['v_load'], .005)
        self.assertEqual(result['critical_path_ms'].get('k_rebuild',0), 0)
        self.assertAlmostEqual(result['gpu_activity_sum_ms']['k_rebuild'], .003)
        self.assertEqual(result['waits'][1]['minimum_exposed_kernel_wait_ns'], 2000)
        self.assertEqual(len(result['nonblocking_incomplete_queries']),1)

    def test_host_launch_delay_hides_a_finished_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.sqlite'
            self.trace(path, late_host=True)
            result = analyze(path)
        self.assertEqual(result['waits'][1]['kernel_wait_using_api_start_ns'], 0)
        self.assertFalse(result['waits'][1]['on_selected_critical_path'])

    def test_timestamp_overlap_requires_explicit_diagnostic_accounting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.sqlite'
            self.trace(path)
            c = sqlite3.connect(path)
            c.execute('INSERT INTO StringIds VALUES (7,"cudaMemcpyAsync")')
            c.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (2950,2990,10,11,7,0)')
            c.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY AS SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE 0')
            c.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (11990,12080,0,1,7,11,5)')
            c.commit()
            c.close()
            with self.assertRaisesRegex(ValueError, 'precedes known dependency'):
                analyze(path)
            result = analyze(path, account_same_stream_overlap=True)
        self.assertAlmostEqual(result['timestamp_overlap_total_ms'], .00001)
        self.assertEqual(result['timestamp_consistency'], 'inconsistent_same_stream_intervals')
        self.assertEqual(result['timestamp_overlaps'][0]['raw_start_ns'], 11990)
        self.assertAlmostEqual(sum(result['critical_path_ms'].values()), .0121)

    def test_stream_synchronize_is_blocking_even_when_exported_type_is_two(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.sqlite'
            self.trace(path)
            c = sqlite3.connect(path)
            c.execute('INSERT INTO StringIds VALUES (7,"cudaStreamSynchronize_v3020")')
            c.execute('UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET nameId=7 WHERE correlationId=9')
            c.execute('UPDATE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION SET syncType=2,streamId=7 WHERE correlationId=9')
            c.commit()
            c.close()
            result = analyze(path)
        self.assertEqual(len(result['waits']), 2)
        self.assertAlmostEqual(result['critical_path_ms']['v_load'], .005)
        self.assertAlmostEqual(result['critical_resources_ms']['kernel'], .0088)


if __name__ == '__main__':
    unittest.main()
