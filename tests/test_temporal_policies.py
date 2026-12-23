import math
import unittest

import torch

from models.temporal_policies import (
    LServeController, RefreshKVController, TokenSelectController,
)


def query(angle=0.0, batch=1, heads=2):
    radians = math.radians(angle)
    row = torch.tensor([math.cos(radians), math.sin(radians)], dtype=torch.float64)
    return row.expand(batch, heads, 1, 2).clone()


def step(controller, index, q, layer=0, initialized=True):
    refresh = controller.should_refresh(layer, index, initialized, q)
    if refresh:
        controller.commit_refresh(layer)
    return refresh


class TemporalPolicyTest(unittest.TestCase):
    def test_lserve_matches_official_absolute_history_modulo(self):
        for length in (0, 7, 8, 61_440):
            controller = LServeController(2, interval=4, prefill_tokens=length)
            for layer in range(2):
                observed = [step(controller, i, None, layer, i > 0) for i in range(13)]
                expected = [i == 0 or (length + i) % 4 == 0 for i in range(13)]
                self.assertEqual(observed, expected)

    def test_lserve_interval_four_is_stride_four_for_aligned_prompt(self):
        controller = LServeController(1, prefill_tokens=128 * 1024)
        observed = [step(controller, i, None, initialized=i > 0) for i in range(24)]
        self.assertEqual(observed, [i % 4 == 0 for i in range(24)])
        self.assertIn("fixed_stride", controller.metadata()["equivalence"])

    def test_tokenselect_uses_last_selection_query_not_previous_decode(self):
        controller = TokenSelectController(1, threshold=0.9)
        self.assertTrue(step(controller, 0, query(0), initialized=False))
        self.assertFalse(step(controller, 1, query(20)))
        self.assertTrue(step(controller, 2, query(40)))
        # cos(40-20) > .9, but cos(40-0) < .9: updating on a hit is wrong.
        self.assertFalse(step(controller, 3, query(50)))
        self.assertEqual(controller.committed_refreshes, 2)

    def test_similarity_matches_independent_scalar_reference(self):
        gen = torch.Generator().manual_seed(41)
        for cls, threshold in [(TokenSelectController, .55), (RefreshKVController, .55)]:
            kwargs = {"check_interval": 1} if cls is RefreshKVController else {}
            controller = cls(1, threshold=threshold, **kwargs)
            reference = torch.randn(3, 4, 1, 6, generator=gen)
            current = torch.randn(3, 4, 1, 6, generator=gen)
            self.assertTrue(step(controller, 0, reference, initialized=False))
            def flatten(q):
                if cls is RefreshKVController:
                    return [[sum(float(q[b, h, 0, d]) for h in range(4)) / 4
                             for d in range(6)] for b in range(3)]
                return [[float(q[b, h, 0, d]) for h in range(4) for d in range(6)]
                        for b in range(3)]
            cosines = []
            for x, y in zip(flatten(current), flatten(reference)):
                cosines.append(sum(a*b for a, b in zip(x, y)) /
                               math.sqrt(sum(a*a for a in x) * sum(b*b for b in y)))
            rows = tuple(i for i, c in enumerate(cosines)
                         if (c < threshold if cls is TokenSelectController else c <= threshold))
            expected = True if len(rows) == len(cosines) else (rows or False)
            self.assertEqual(step(controller, 1, current), expected)
            torch.testing.assert_close(controller.last_similarities[0],
                                       torch.tensor(cosines), atol=1e-6, rtol=1e-6)

    def test_head_flatten_and_mean_are_distinct_policies(self):
        initial = torch.tensor([[[[10., 1.]], [[-10., 1.]]]])
        changed = torch.tensor([[[[-10., 1.]], [[10., 1.]]]])
        token = TokenSelectController(1)
        refresh = RefreshKVController(1, check_interval=1)
        for controller in (token, refresh):
            self.assertTrue(step(controller, 0, initial, initialized=False))
        self.assertTrue(step(token, 1, changed))
        self.assertFalse(step(refresh, 1, changed))

    def test_mixed_batch_updates_only_the_references_that_refreshed(self):
        for make_controller in (lambda: TokenSelectController(1),
                                lambda: RefreshKVController(1, check_interval=1)):
            batched = make_controller()
            singles = [make_controller() for _ in range(3)]
            for index, angles in enumerate(((0, 0, 0), (20, 60, 0), (45, 61, 0),
                                            (46, 61, 65), (0, 0, 0), (0, 0, 0))):
                queries = [query(angle) for angle in angles]
                actual = step(batched, index, torch.cat(queries), initialized=index > 0)
                actual_rows = [actual] * len(singles) if isinstance(actual, bool) else [
                    row in actual for row in range(len(singles))
                ]
                expected_rows = [step(controller, index, q, initialized=index > 0)
                                 for controller, q in zip(singles, queries)]
                self.assertEqual(actual_rows, expected_rows, angles)
                torch.testing.assert_close(batched.previous_queries[0],
                                           torch.cat([c.previous_queries[0] for c in singles]))

    def test_failed_partial_refresh_retries_only_pending_rows_at_a_skipped_step(self):
        controller = RefreshKVController(1, check_interval=5)
        step(controller, 0, query(batch=2), initialized=False)
        failed = torch.cat([query(90), query()])
        self.assertEqual(controller.should_refresh(0, 5, True, failed), (0,))
        retry = torch.cat([query(), query(90)])
        self.assertEqual(controller.should_refresh(0, 6, True, retry), (0,))
        controller.commit_refresh(0)
        self.assertEqual(step(controller, 10, retry), (1,))

    def test_layer_references_are_independent(self):
        controller = TokenSelectController(2)
        step(controller, 0, query(0), layer=0, initialized=False)
        step(controller, 0, query(90), layer=1, initialized=False)
        self.assertFalse(step(controller, 1, query(0), layer=0))
        self.assertTrue(step(controller, 1, query(0), layer=1))

    def test_refreshkv_only_checks_at_qc_candidates(self):
        controller = RefreshKVController(1, check_interval=5)
        self.assertTrue(step(controller, 0, query(0), initialized=False))
        for i in range(1, 5):
            self.assertFalse(step(controller, i, query(90)))
        self.assertEqual(controller.gate_checks, 0)
        self.assertTrue(step(controller, 5, query(90)))
        self.assertFalse(step(controller, 10, query(90)))
        self.assertEqual(controller.gate_checks, 2)

    def test_threshold_equality_matches_each_papers_inequality(self):
        initial = torch.tensor([[[[1., 0.]]]])
        orthogonal = torch.tensor([[[[0., 1.]]]])
        token = TokenSelectController(1, threshold=0)
        refresh = RefreshKVController(1, threshold=0, check_interval=1)
        for controller in (token, refresh):
            step(controller, 0, initial, initialized=False)
        self.assertFalse(step(token, 1, orthogonal))
        self.assertTrue(step(refresh, 1, orthogonal))

    def test_failed_loading_does_not_commit_query_reference(self):
        controller = TokenSelectController(1)
        step(controller, 0, query(0), initialized=False)
        old_reference = controller.previous_queries[0].clone()
        self.assertTrue(controller.should_refresh(0, 1, True, query(90)))
        torch.testing.assert_close(controller.previous_queries[0], old_reference)
        # Even a similar query cannot reuse a working set with an uncommitted refresh.
        self.assertTrue(controller.should_refresh(0, 2, True, query(0)))
        controller.commit_refresh(0)
        self.assertEqual(controller.committed_refreshes, 2)

    def test_pending_reference_does_not_alias_mutated_query_buffer(self):
        controller = TokenSelectController(1)
        q = query(0)
        self.assertTrue(controller.should_refresh(0, 0, False, q))
        q.zero_()
        controller.commit_refresh(0)
        self.assertFalse(step(controller, 1, query(0)))

    def test_commit_requires_an_actual_refresh_decision(self):
        controller = TokenSelectController(1)
        with self.assertRaisesRegex(RuntimeError, "pending refresh"):
            controller.commit_refresh(0)
        step(controller, 0, query(), initialized=False)
        self.assertFalse(step(controller, 1, query()))
        with self.assertRaisesRegex(RuntimeError, "pending refresh"):
            controller.commit_refresh(0)

    def test_zero_norm_is_not_a_cache_hit_even_at_threshold_zero(self):
        for controller in (TokenSelectController(1, threshold=0),
                           RefreshKVController(1, threshold=0, check_interval=1)):
            step(controller, 0, query(), initialized=False)
            self.assertTrue(step(controller, 1, torch.zeros_like(query())))
            self.assertTrue(step(controller, 2, query()))

    def test_refreshkv_head_cancellation_is_not_a_valid_similarity(self):
        controller = RefreshKVController(1, threshold=0, check_interval=1)
        q = torch.tensor([[[[1., 0.]], [[-1., 0.]]]])
        step(controller, 0, q, initialized=False)
        self.assertTrue(step(controller, 1, q))

    def test_nonfinite_model_query_errors_are_not_retried_as_resource_errors(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            for cls in (TokenSelectController, RefreshKVController):
                controller = cls(1)
                q = query()
                q[0, 0, 0, 0] = value
                with self.assertRaisesRegex(ValueError, "nonfinite query"):
                    controller.should_refresh(0, 0, False, q)

    def test_reset_clears_query_and_prompt_state_between_requests(self):
        controller = TokenSelectController(1)
        controller.set_prefill_tokens(10)
        step(controller, 0, query(), initialized=False)
        controller.reset()
        self.assertEqual(controller.checks, 0)
        self.assertEqual(controller.prefill_tokens, 0)
        self.assertTrue(step(controller, 1, query(), initialized=True))

    def test_seed_does_not_claim_sparse_cache_initialized(self):
        controller = RefreshKVController(1)
        controller.seed_reference(0, query())
        self.assertTrue(step(controller, 1, query(), initialized=False))
        self.assertFalse(step(controller, 2, query()))

    def test_shape_or_device_identity_requires_reset(self):
        controller = TokenSelectController(1)
        step(controller, 0, query(), initialized=False)
        with self.assertRaisesRegex(ValueError, "layout/device changed"):
            controller.should_refresh(0, 1, True, query(batch=2))
        for invalid in (torch.ones(1, 2, 2), torch.ones(1, 2, 3, 2),
                        torch.ones(1, 0, 1, 2), torch.ones(1, 2, 1, 2, dtype=torch.int64)):
            with self.assertRaises(ValueError):
                controller.should_refresh(0, 1, True, invalid)

    def test_invalid_policy_parameters_fail_before_any_model_work(self):
        for value in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                LServeController(1, interval=value)
            with self.assertRaises(ValueError):
                RefreshKVController(1, check_interval=value)
        for value in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                TokenSelectController(1, threshold=value)

    def test_metadata_does_not_claim_full_original_system(self):
        for controller, batch_gate in ((LServeController(1), "shared_fixed_schedule_at_equal_history_lengths"),
                                       (TokenSelectController(1), "request_local"),
                                       (RefreshKVController(1), "request_local")):
            self.assertFalse(controller.metadata()["original_system_reproduction"])
            self.assertIn("port", controller.describe())
            self.assertEqual(controller.metadata()["batch_gate"], batch_gate)
        refresh = RefreshKVController(1).metadata()
        self.assertNotEqual(refresh["original_refresh_action"], refresh["port_refresh_action"])


if __name__ == "__main__":
    unittest.main()
