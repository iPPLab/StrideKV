import unittest

from benchmarks.accuracy import parse_args
from benchmarks.common import resolve_budget, resolve_run
from models.methods import (
    CacheLocation,
    SelectionPolicy,
    method_names,
    resolve_method,
)


class MethodRegistryTest(unittest.TestCase):
    def test_public_methods_include_matched_shadow_observation_modes(self):
        self.assertEqual(
            method_names(),
            (
                "FullAttention",
                "FreeKV_GPU",
                "FreeKV_CPU",
                "ShadowKV_GPU",
                "ShadowKV_CPU",
                "StrideKV",
                "ShadowKV_CPU_fixed",
                "ShadowKV_CPU_adaptive",
                "ShadowKV_CPU_Lserve",
                "ShadowKV_CPU_TokenSelect",
                "ShadowKV_CPU_RefreshKV",
            ),
        )

    def test_storage_and_selection_policies(self):
        self.assertEqual(resolve_method("FreeKV_GPU").cache_location, CacheLocation.GPU)
        self.assertEqual(
            resolve_method("FreeKV_CPU").selection_policy, SelectionPolicy.ADAPTIVE
        )
        self.assertEqual(
            resolve_method("ShadowKV_CPU").selection_policy, SelectionPolicy.ALWAYS
        )
        self.assertEqual(resolve_method("StrideKV", s=4).s, 4)

    def test_named_temporal_ports_keep_distinct_parameters(self):
        from benchmarks.common import method_kwargs, run_name

        lserve = resolve_method("ShadowKV_CPU_Lserve")
        token = resolve_method("ShadowKV_CPU_TokenSelect")
        refresh = resolve_method("ShadowKV_CPU_RefreshKV")
        self.assertEqual(method_kwargs(lserve), {"s": 4})
        self.assertEqual(method_kwargs(token), {"corr": 0.9})
        self.assertEqual(method_kwargs(refresh), {"s": 5, "corr": 0.85})
        self.assertNotEqual(run_name(token), run_name(resolve_method(token.name, corr=0.95)))
        self.assertNotEqual(run_name(refresh), run_name(resolve_method(refresh.name, s=1)))
        with self.assertRaises(ValueError):
            resolve_method(token.name, s=4)
        with self.assertRaises(ValueError):
            resolve_method(lserve.name, corr=0.9)

    def test_stride_s_long_alias_avoids_torchrun_option_prefix(self):
        args = parse_args(["--method", "StrideKV", "--stride-s", "2"])
        method, _, _ = resolve_run(args)
        self.assertEqual(method.s, 2)

    def test_method_specific_arguments_are_rejected_elsewhere(self):
        with self.assertRaises(ValueError):
            resolve_method("ShadowKV_CPU", s=2)
        with self.assertRaises(ValueError):
            resolve_method("StrideKV", corr=0.8)
        with self.assertRaises(ValueError):
            resolve_method("FreeKV_GPU", s=2)
        with self.assertRaises(ValueError):
            resolve_method("StrideKV", s=0)

    def test_backend_specific_cli_arguments_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "FreeKV-only"):
            resolve_run(parse_args(["--method", "ShadowKV_CPU", "--sink", "128"]))
        with self.assertRaisesRegex(ValueError, "FreeKV_CPU-only"):
            resolve_run(
                parse_args(["--method", "FreeKV_GPU", "--recall-impl", "cuda_cpy"])
            )
        method, _, _ = resolve_run(
            parse_args(["--method", "FreeKV_CPU", "--gqa-policy", "avgSM"])
        )
        self.assertEqual(method.name, "FreeKV_CPU")
        with self.assertRaisesRegex(ValueError, "only valid for FreeKV"):
            resolve_run(parse_args(["--method", "StrideKV", "--budget", "2048"]))
        with self.assertRaisesRegex(ValueError, "only one"):
            resolve_run(
                parse_args(
                    [
                        "--method",
                        "FreeKV_GPU",
                        "--budget",
                        "2048",
                        "--sparse-budget",
                        "2048",
                    ]
                )
            )

    def test_freekv_budget_uses_native_page_semantics(self):
        args = parse_args(
            [
                "--method",
                "FreeKV_GPU",
                "--budget",
                "2048",
                "--chunk-size",
                "7",
            ]
        )
        method, _, _ = resolve_run(args)
        self.assertEqual(resolve_budget(args, method), 2048)
        default_args = parse_args(["--method", "FreeKV_GPU"])
        default_method, _, _ = resolve_run(default_args)
        self.assertEqual(resolve_budget(default_args, default_method), 2048)


if __name__ == "__main__":
    unittest.main()
