"""CPU-only set-statistics controls; execute in the remote StrideKV environment."""

import unittest

import numpy as np

from benchmarks.retrieval_overlap import (
    add_full_working_set_statistics, common_start_mask, overlap_arrays, resident_arrays,
    summarize_requests, validate_selection_arrays)


class RetrievalOverlapTests(unittest.TestCase):
    def fixture(self):
        # One request, five query states, one layer/head, two retrieved chunks.
        selected = np.asarray([[0, 1], [1, 0], [1, 2], [2, 3], [0, 3]],
                              dtype=np.int32)[None, :, None, None, :]
        candidates = np.asarray([[[[0, 1, 2, 3]]]], dtype=np.int32)
        return selected, candidates

    def test_exact_intersection_jaccard_and_order_invariance(self):
        selected, candidates = self.fixture()
        stats, _ = overlap_arrays(selected, candidates, 5, np.ones((1, 5), bool), [0, 1], [1, 2, 3])
        np.testing.assert_array_equal(stats["intersection_counts"][0, :, :, 0, 0],
                                      [[2, 1], [1, 0], [0, 1]])
        np.testing.assert_allclose(stats["overlap_fraction"][0, :, :, 0, 0],
                                   [[1, .5], [.5, 0], [0, .5]])
        np.testing.assert_allclose(stats["jaccard"][0, :, :, 0, 0],
                                   [[1, 1 / 3], [1 / 3, 0], [0, 1 / 3]])
        permuted, _ = overlap_arrays(selected[..., ::-1], candidates, 5,
                                     np.ones((1, 5), bool), [0, 1], [1, 2, 3])
        np.testing.assert_array_equal(stats["intersection_counts"], permuted["intersection_counts"])

    def test_all_lags_use_same_eos_valid_origins_and_exclude_empty_requests(self):
        selected, candidates = self.fixture()
        selected = np.repeat(selected, 2, axis=0)
        candidates = np.repeat(candidates, 2, axis=0)
        valid = np.asarray([[1, 1, 1, 1, 0], [1, 0, 0, 0, 0]], dtype=bool)
        stats, _ = overlap_arrays(selected, candidates, 5, valid, [0, 1], [1, 2, 3])
        np.testing.assert_array_equal(stats["shared_start_valid"], [[1, 0], [0, 0]])
        np.testing.assert_array_equal(stats["per_request_valid_start_count"], [1, 0])
        np.testing.assert_allclose(stats["per_request_lag_mean"][0], [1, .5, 0])
        self.assertTrue(np.isnan(stats["per_request_lag_mean"][1]).all())

    def test_invalid_duplicates_and_outliers_are_rejected(self):
        selected, candidates = self.fixture()
        bad = selected.copy()
        bad[0, 0, 0, 0] = [0, 0]
        with self.assertRaisesRegex(ValueError, "Duplicate selected"):
            validate_selection_arrays(bad, candidates, 5)
        bad[0, 0, 0, 0] = [0, 4]  # In historical region but removed as outlier.
        with self.assertRaisesRegex(ValueError, "not in the landmark"):
            validate_selection_arrays(bad, candidates, 5)
        bad[0, 0, 0, 0] = [0, 5]  # Resident tail/generated region.
        with self.assertRaisesRegex(ValueError, "outside historical"):
            validate_selection_arrays(bad, candidates, 5)

    def test_common_origins_do_not_silently_drop_last_endpoint(self):
        mask = common_start_mask(np.ones((2, 62), bool), np.arange(8, 58), [1, 2, 3, 4])
        self.assertEqual(mask.shape, (2, 50))
        self.assertTrue(mask.all())
        with self.assertRaisesRegex(ValueError, "outside"):
            common_start_mask(np.ones((2, 61), bool), np.arange(8, 58), [1, 2, 3, 4])

    def test_request_macro_mean_is_not_silently_site_weighted(self):
        requests = [dict(valid_start_count=1, overlap_mean=[1.0], jaccard_mean=[1.0]),
                    dict(valid_start_count=3, overlap_mean=[0.0], jaccard_mean=[0.0]),
                    dict(valid_start_count=0, overlap_mean=[None], jaccard_mean=[None])]
        result = summarize_requests(requests, [1], 2, 3)
        self.assertEqual(result["requests_with_valid_starts"], 2)
        self.assertEqual(result["per_lag"]["1"]["request_macro_mean"], .5)
        self.assertEqual(result["per_lag"]["1"]["pair_site_weighted_mean"], .25)
        self.assertEqual(result["per_lag"]["1"]["valid_request_layer_head_origin_pairs"], 24)

    def test_full_retention_matches_explicit_token_sets_and_growing_union(self):
        selected, candidates = self.fixture()
        stats, _ = overlap_arrays(selected, candidates, 5, np.ones((1, 5), bool), [0, 1], [1, 2, 3])
        # Chunk 4 is resident outlier, positions 10,11 are resident local tail.
        resident = resident_arrays(candidates, 5, 1, 2, 12, np.arange(1, 6), np.arange(13, 18))
        add_full_working_set_statistics(stats, resident, 2, 2)
        def actual_set(step):
            dynamic = {int(chunk * 2 + i) for chunk in selected[0, step, 0, 0] for i in (0, 1)}
            return dynamic | {8, 9, 10, 11} | set(range(12, 13 + step))
        for lag_index, lag in enumerate([1, 2, 3]):
            for origin_index, origin in enumerate([0, 1]):
                earlier, later = actual_set(origin), actual_set(origin + lag)
                self.assertEqual(stats["full_intersection_tokens"][0, lag_index, origin_index, 0, 0],
                                 len(earlier & later))
                self.assertAlmostEqual(stats["full_retention"][0, lag_index, origin_index, 0, 0],
                                       len(earlier & later) / len(earlier))
                self.assertAlmostEqual(stats["full_jaccard"][0, lag_index, origin_index, 0, 0],
                                       len(earlier & later) / len(earlier | later))
        np.testing.assert_array_equal(stats["full_working_set_sizes"], [9, 10, 11, 12, 13])
        with self.assertRaisesRegex(ValueError, "generation offsets"):
            resident_arrays(candidates, 5, 1, 2, 12, np.arange(5), np.arange(12, 17))


if __name__ == "__main__":
    unittest.main()
