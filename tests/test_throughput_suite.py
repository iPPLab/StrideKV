import unittest
from pathlib import Path

from benchmarks.throughput_suite import (
    build_method_runs,
    load_config,
    resolve_length,
    validate_accuracy_alignment,
)


class ThroughputSuiteConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()

    def build(self, model="gradient_llama3", length="128k", s=2):
        return build_method_runs(
            self.config,
            model=model,
            length_name=length,
            s=s,
            run_root=Path("results/test-suite"),
        )

    def test_length_aliases(self):
        self.assertEqual(resolve_length("61440"), "60k")
        self.assertEqual(resolve_length("128K"), "128k")
        self.assertEqual(resolve_length("250k"), "256k")
        with self.assertRaises(ValueError):
            resolve_length("64k")

    def test_every_invocation_builds_all_four_methods_in_order(self):
        runs = self.build()
        self.assertEqual(
            [run.logical_method for run in runs],
            ["FullAttention", "ShadowKV_CPU", "FreeKV_CPU", "StrideKV"],
        )

    def test_s_is_only_passed_to_stridekv(self):
        runs = self.build(s=4)
        for run in runs:
            with self.subTest(method=run.logical_method):
                if run.logical_method == "StrideKV":
                    self.assertIn("--s", run.command)
                    self.assertEqual(run.command[run.command.index("--s") + 1], "4")
                else:
                    self.assertNotIn("--s", run.command)

    def test_128k_profile_matches_accuracy_configuration(self):
        validate_accuracy_alignment(self.config)
        runs = {run.logical_method: run for run in self.build()}
        freekv = runs["FreeKV_CPU"].command
        self.assertEqual(freekv[freekv.index("--budget") + 1], "2048")
        self.assertEqual(freekv[freekv.index("--sink") + 1], "128")
        self.assertEqual(freekv[freekv.index("--recent") + 1], "128")
        shadow = runs["ShadowKV_CPU"].command
        self.assertEqual(shadow[shadow.index("--sparse-budget") + 1], "2048")
        self.assertEqual(shadow[shadow.index("--rank") + 1], "160")
        self.assertEqual(shadow[shadow.index("--chunk-size") + 1], "8")

    def test_sparse_working_sets_are_matched(self):
        expected = {
            "60k": {"ShadowKV_CPU": 1280, "FreeKV_CPU": 1280, "StrideKV": 1280},
            "128k": {"ShadowKV_CPU": 2496, "FreeKV_CPU": 2304, "StrideKV": 2496},
            "256k": {"ShadowKV_CPU": 4928, "FreeKV_CPU": 4928, "StrideKV": 4928},
        }
        for length, values in expected.items():
            runs = {run.logical_method: run for run in self.build(length=length)}
            actual = {name: runs[name].initial_kv_tokens for name in values}
            self.assertEqual(actual, values)
            self.assertLessEqual(max(actual.values()) - min(actual.values()), 512)

    def test_cpu_batch_sizes_follow_model_length_table(self):
        expected = {
            "gradient_llama3": {"60k": 48, "128k": 24, "256k": 12},
            "llama31": {"60k": 48, "128k": 24, "256k": 12},
            "glm4": {"60k": 50, "128k": 25, "256k": 12},
        }
        for model, lengths in expected.items():
            for length, batch_size in lengths.items():
                with self.subTest(model=model, length=length):
                    runs = self.build(model=model, length=length)
                    self.assertEqual(runs[0].batch_size, 1)
                    self.assertTrue(
                        all(run.batch_size == batch_size for run in runs[1:])
                    )

    def test_full_attention_disables_compression_on_every_layer(self):
        for model, layers in (("gradient_llama3", 32), ("glm4", 40)):
            run = self.build(model=model, length="60k")[0]
            command = run.command
            self.assertEqual(run.logical_method, "FullAttention")
            self.assertEqual(command[command.index("--budget") + 1], "61440")
            self.assertEqual(command[command.index("--page-size") + 1], "61440")
            self.assertEqual(command[command.index("--skip-layers") + 1], str(layers))
            self.assertEqual(command[command.index("--sink") + 1], "0")
            self.assertEqual(command[command.index("--recent") + 1], "0")


if __name__ == "__main__":
    unittest.main()
