from types import SimpleNamespace
import unittest

import torch

from benchmarks.observations_point import balanced_policy_order, validate_timing_reference


class TimingControlsTests(unittest.TestCase):
    def test_three_policy_trials_cover_every_position_once(self):
        policies = ["baseline", "fixed:2", "adaptive:0.8"]
        orders = [balanced_policy_order(policies, trial, 42) for trial in (1, 2, 3)]
        for position in range(3):
            self.assertEqual({order[position] for order in orders}, set(policies))
        self.assertEqual(policies, ["baseline", "fixed:2", "adaptive:0.8"])
        self.assertEqual(orders[0], balanced_policy_order(policies, 4, 42))

    def test_reference_must_match_shape_inputs_and_cache_configuration(self):
        args = SimpleNamespace(batch_size=2, budget=2048, rank=160, chunk_size=8,
                               model_path="verified-model", seed=42)
        inputs = {"records": [{"sha256": "one"}, {"sha256": "two"}]}
        reference = dict(tokens=torch.zeros(2, 9, dtype=torch.long), inputs=inputs,
                         args=vars(args).copy())
        validate_timing_reference(reference, inputs, args, 8)
        for field in ("budget", "rank", "chunk_size", "model_path", "seed"):
            bad = dict(reference, args=dict(reference["args"], **{field: "changed"}))
            with self.assertRaisesRegex(ValueError, "configuration"):
                validate_timing_reference(bad, inputs, args, 8)
        with self.assertRaisesRegex(ValueError, "batch/step"):
            validate_timing_reference(reference, inputs, args, 7)
        with self.assertRaisesRegex(ValueError, "metadata"):
            validate_timing_reference(reference, {"records": []}, args, 8)


if __name__ == "__main__":
    unittest.main()
