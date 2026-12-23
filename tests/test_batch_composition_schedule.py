"""CPU-only checks of benchmark scheduling, without importing CUDA dependencies."""

import argparse
import ast
from collections import Counter
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "benchmarks" / "batch_composition_sweep.py"
TREE = ast.parse(SOURCE.read_text())
NAMES = {"parse_args", "physical_groups", "physical_schedule", "policy_order",
         "timing_summary", "first_window_summary", "aggregate_timing"}
PURE = ast.Module(body=[node for node in TREE.body
                       if isinstance(node, ast.FunctionDef) and node.name in NAMES],
                  type_ignores=[])
FUNCTIONS = {"argparse": argparse, "Path": Path, "__doc__": "schedule test"}
exec(compile(PURE, str(SOURCE), "exec"), FUNCTIONS)


class BatchCompositionScheduleTests(unittest.TestCase):
    def test_two_policy_rounds_have_balanced_ab_ba_orders(self):
        labels = ["baseline", "adaptive"]
        for offset in range(6):
            orders = [FUNCTIONS["policy_order"](labels, offset, index) for index in range(12)]
            self.assertEqual(Counter(tuple(order) for order in orders),
                             {tuple(labels): 6, tuple(reversed(labels)): 6})
            self.assertTrue(all(a == b[::-1] for a, b in zip(orders, orders[1:])))

    def test_three_policy_default_keeps_previous_order(self):
        labels = ["baseline", "adaptive", "fixed"]
        for offset in range(3):
            for index in range(12):
                shift = (offset + index) % 3
                old = labels[shift:] + labels[:shift]
                if index % 2:
                    old = old[::-1]
                self.assertEqual(FUNCTIONS["policy_order"](labels, offset, index), old)

    def test_complete_population_coverage_and_b1_alias(self):
        actual_count = 0
        for batch in (1, 2, 4, 8, 16, 32):
            jobs, aliases = FUNCTIONS["physical_schedule"](
                batch, ["replicated", "distinct"], interleave=True)
            actual_count += len(jobs)
            self.assertEqual(aliases, {"distinct": "replicated"} if batch == 1 else {})
            for composition in ("replicated", "distinct"):
                source = aliases.get(composition, composition)
                selected = [job for job in jobs if job[0] == source]
                counts = Counter(index for _, _, indices in selected for index in indices)
                self.assertEqual(set(counts), set(range(32)))
                self.assertEqual(set(counts.values()), {batch if source == "replicated" else 1})
                self.assertEqual(len({index for _, index, _ in selected}), len(selected))
        self.assertEqual(actual_count, 223)

    def test_distinct_only_and_reversed_composition_order(self):
        for batch in (1, 2, 4, 8, 16, 32):
            jobs, aliases = FUNCTIONS["physical_schedule"](batch, ["distinct"])
            self.assertFalse(aliases)
            self.assertEqual(len(jobs), 32 // batch)
            self.assertTrue(all(composition == "distinct" for composition, _, _ in jobs))
        jobs, aliases = FUNCTIONS["physical_schedule"](1, ["distinct", "replicated"])
        self.assertEqual(aliases, {"replicated": "distinct"})
        self.assertEqual(len(jobs), 32)

    def test_interleaving_spreads_unequal_group_counts(self):
        jobs, _ = FUNCTIONS["physical_schedule"](16, ["replicated", "distinct"], True)
        positions = [index for index, job in enumerate(jobs) if job[0] == "distinct"]
        self.assertEqual(positions, [8, 25])
        jobs, _ = FUNCTIONS["physical_schedule"](32, ["replicated", "distinct"], True)
        self.assertEqual([index for index, job in enumerate(jobs) if job[0] == "distinct"], [16])
        jobs, _ = FUNCTIONS["physical_schedule"](16, ["replicated", "distinct"])
        self.assertEqual([job[0] for job in jobs], ["replicated"] * 32 + ["distinct"] * 2)

    def test_partial_selector_does_not_change_expected_population(self):
        jobs, _ = FUNCTIONS["physical_schedule"](16, ["replicated", "distinct"], True, 1)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(len(FUNCTIONS["physical_groups"](16, "distinct")), 2)
        self.assertEqual(len(FUNCTIONS["physical_groups"](16, "replicated")), 32)

    def test_first_window_diagnostic_does_not_discard_pooled_windows(self):
        windows = [{"variant": label, "seconds": seconds} for label, seconds in (
            ("adaptive", 2), ("baseline", 4), ("baseline", 2), ("adaptive", 2))]
        first = FUNCTIONS["first_window_summary"](windows, 1, 50)
        pooled = FUNCTIONS["timing_summary"](windows, 1, 50)
        self.assertEqual(first["adaptive"]["speedup"], 2)
        self.assertEqual(pooled["adaptive"]["speedup"], 1.5)
        self.assertEqual(pooled["adaptive"]["windows"], 2)
        self.assertEqual(len(windows), 4)

    def test_cli_defaults_and_distinct_only(self):
        common = ["--output-dir", "new", "--reference", "master.prefix.pt"]
        default = FUNCTIONS["parse_args"](common)
        self.assertEqual(default.compositions, ["replicated", "distinct"])
        self.assertFalse(default.interleave_compositions)
        args = FUNCTIONS["parse_args"](common + ["--policies", "adaptive", "--rounds", "12",
            "--compositions", "distinct", "--interleave-compositions", "--batch-sizes", "16"])
        self.assertEqual(args.compositions, ["distinct"])
        self.assertEqual(args.policy_names, ["adaptive"])
        self.assertTrue(args.interleave_compositions)
        self.assertEqual(args.batch_sizes, [16])

    def test_fixed_only_has_no_implicit_baseline_or_invented_speedup(self):
        args = FUNCTIONS["parse_args"](["--output-dir", "new", "--reference", "master.prefix.pt",
            "--policies", "fixed", "--omit-baseline", "--compositions", "distinct"])
        self.assertTrue(args.omit_baseline)
        self.assertEqual(args.policy_names, ["fixed"])
        self.assertEqual(FUNCTIONS["policy_order"](["fixed"], 0, 0), ["fixed"])
        timing = FUNCTIONS["timing_summary"]([{"variant": "fixed", "seconds": 2}], 8, 50)
        pooled = FUNCTIONS["aggregate_timing"]([{"timing_summary": timing}] * 4)
        self.assertEqual(set(pooled), {"fixed"})
        self.assertEqual(pooled["fixed"]["total_tokens"], 1600)
        self.assertEqual(pooled["fixed"]["aggregate_tokens_per_second"], 200)
        self.assertNotIn("speedup", pooled["fixed"])
        self.assertNotIn("gain_percent", pooled["fixed"])


if __name__ == "__main__":
    unittest.main()
