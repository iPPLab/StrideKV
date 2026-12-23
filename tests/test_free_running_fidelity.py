"""Pure-Python unit tests for QA2 free-running fidelity protocol, prefill copy, and reporting."""

from copy import deepcopy
import sys
import tempfile
import types
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks import free_running_fidelity as runner
from benchmarks import free_running_protocol as protocol
from models.methods import resolve_method
import scripts.summarize_free_running_fidelity as report


class FreeRunningProtocolTest(unittest.TestCase):
    def test_teacher_inputs_and_eos_mask(self):
        reference = protocol.teacher_prefix(
            [3, 4, 9, 6], lambda row, tick: [token + tick + 1 for token in row], steps=3
        )
        feedback = []

        def compare(tokens, tick):
            feedback.append(tokens)
            return [12] * 4

        rows = protocol.shared_prefix(reference, compare, {5, 9}, steps=3)
        self.assertEqual(feedback, [[3, 4, 9, 6], [4, 5, 10, 7], [6, 7, 12, 9]])
        self.assertEqual(rows[0]["valid"], [True, True, True])
        self.assertEqual(rows[1]["valid"], [True, False, False])
        self.assertEqual(rows[2]["valid"], [False, False, False])
        self.assertEqual(rows[3]["valid"], [True, True, False])
        self.assertEqual(rows[0]["stride_top1"], [12] * 3)

    def test_own_feedback_and_sticky_eos_on_physical_four(self):
        calls = []

        def advance(inputs, tick):
            calls.append(inputs)
            return [[7, 8, 10, 11], [9, 1, 9, 12], [20, 20, 20, 13]][tick]

        rows = protocol.free_running([1, 9, 2, 3], advance, {9}, 9, steps=3)
        self.assertEqual(calls, [[1, 9, 2, 3], [7, 9, 10, 11], [9, 9, 9, 12]])
        self.assertEqual(rows[0], {"tokens": [1, 7, 9], "decode_inputs": [1, 7], "stop_reason": "eos"})
        self.assertEqual(rows[1], {"tokens": [9], "decode_inputs": [], "stop_reason": "eos"})
        self.assertEqual(rows[2]["tokens"], [2, 10, 9])
        self.assertEqual(
            rows[3], {"tokens": [3, 11, 12, 13], "decode_inputs": [3, 11, 12], "stop_reason": "length"}
        )

    def test_decode_limit_and_all_finished_skip_backend(self):
        reached = protocol.free_running([1] * 4, lambda ids, _: ids, {9}, 9)
        self.assertEqual(len(reached[0]["tokens"]), 59)
        self.assertEqual(len(reached[0]["decode_inputs"]), 58)

        def unexpected(*args):
            self.fail("All ended batch should not call the backend")

        rows = protocol.free_running([9] * 4, unexpected, {9}, 9)
        self.assertTrue(all(row["tokens"] == [9] for row in rows))

    def test_malformed_batch_rejected(self):
        with self.assertRaises(ValueError):
            protocol.teacher_prefix([3, 4, 5], None)
        with self.assertRaises(ValueError):
            protocol.free_running([3] * 4, lambda *_: [-1] * 4, {9}, 9, steps=1)


class _FakeTensor:
    def __init__(self, value, device, pinned=False):
        self.value = list(value)
        self.device = device
        self.pinned = pinned
        self.dtype = "bf16"
        self.shape = (len(value),)

    def copy_(self, source):
        self.value[:] = source.value

    def clone(self):
        return _FakeTensor(self.value, self.device)

    def numel(self):
        return len(self.value)

    def data_ptr(self):
        return id(self.value)

    def is_pinned(self):
        return self.pinned


class _FakeCache:
    def _init_selection_policy(self, config):
        self.method_config = config
        self._selector = object()


class PrefillCopyTest(unittest.TestCase):
    def test_prefill_copy_uses_disjoint_pinned_and_device_storage(self):
        cpu, cuda = types.SimpleNamespace(type="cpu"), types.SimpleNamespace(type="cuda")
        cache = _FakeCache()
        cache.config = object()
        cache._init_selection_policy(resolve_method("ShadowKV_CPU"))
        cache.decode_tokens_seen = 0
        cache.copy_stream = object()
        cache.device = "cuda:0"
        cache._needs_sparse_refresh = [True] * 32
        cache.v_cache_cpu = _FakeTensor([4, 5], cpu, pinned=True)
        cache.k_cache_buffer = _FakeTensor([6, 7], cuda)
        fake_torch = types.SimpleNamespace(
            is_tensor=lambda value: isinstance(value, _FakeTensor),
            empty=lambda shape, dtype, device, pin_memory: _FakeTensor([0] * shape[0], cpu, pin_memory),
            cuda=types.SimpleNamespace(Stream=lambda device: object()),
            dtype=str,
            device=str,
        )
        with patch.dict(sys.modules, {"models.kv_cache": types.SimpleNamespace(ShadowKVCache_CPU=_FakeCache)}):
            stride = runner.copy_prefill(cache, "StrideKV", fake_torch, stride=2)
        self.assertEqual(stride.method_config.s, 2)
        self.assertTrue(stride.v_cache_cpu.is_pinned())
        self.assertIsNot(stride.copy_stream, cache.copy_stream)
        self.assertIsNot(stride._selector, cache._selector)
        self.assertEqual(stride.v_cache_cpu.value, [4, 5])
        stride.v_cache_cpu.value[0] = 9
        stride.k_cache_buffer.value[0] = 9
        stride._needs_sparse_refresh[0] = False
        self.assertEqual(cache.v_cache_cpu.value, [4, 5])
        self.assertEqual(cache.k_cache_buffer.value, [6, 7])
        self.assertTrue(cache._needs_sparse_refresh[0])


class FreeRunningSummaryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.records = [
            {"source_index": i, "sha256": f"{i:064x}", "answers": [f"answer-{i}"]}
            for i in range(32)
        ]
        self.eos = [128001, 128009]
        self.run = self.root / "run"
        self.run.mkdir()
        self.manifest = {
            "status": "completed",
            "phase": "full",
            "config": {
                "batch_size": 4,
                "num_samples": 32,
                "context_length": 15360,
                "steps": 58,
                "budget": 2048,
            },
            "prompt_metadata": {"records": self.records},
            "eos_token_ids": self.eos,
            "groups": [],
        }
        for group_index in range(8):
            group = {
                "group_index": group_index,
                "prefill_sha256": "b" * 64,
                "requests": [self.request(r) for r in self.records[4 * group_index : 4 * group_index + 4]],
            }
            if group_index == 0:
                group["invariance_checks"] = dict(
                    passed=True,
                    retired_lane_invariance=True,
                    first_refresh_logits_equal=True,
                    paired_prefill_unchanged=True,
                )
            name = f"group_{group_index:02d}.json"
            path = self.run / name
            report.write_json(path, group)
            self.manifest["groups"].append(
                {"index": group_index, "path": name, "sha256": report.digest(path.read_bytes())}
            )
        report.write_json(self.run / "manifest.json", self.manifest)

    def request(self, expected):
        rid = expected["source_index"]
        eos = self.eos[0]
        base = [7, eos]
        stride = list(base)
        if rid == 0:
            base = stride = [eos]
        elif rid == 1:
            base, stride = [7, 20, eos], [7, 20, 21, eos]
        elif rid == 2:
            base = list(range(7, 66))
            stride = list(base)
            stride[12] = 100
        teacher = base + [24] * (report.DEFAULT_STEPS + 1 - len(base))
        first_eos = teacher.index(eos) if eos in teacher else report.DEFAULT_STEPS
        stride_top1 = stride[1:] + [25] * (report.DEFAULT_STEPS + 1 - len(stride))

        def trajectory(tokens):
            prediction = expected["answers"][0]
            return {
                "tokens": tokens,
                "decode_inputs": tokens[:-1],
                "prediction": prediction,
                "stop_reason": "eos" if tokens[-1] in self.eos else "length",
                "score": 1.0,
            }

        return {
            "request_id": rid,
            "prompt_sha256": expected["sha256"],
            "answers": expected["answers"],
            "shared_prefix": {
                "reference_tokens": teacher,
                "stride_top1": stride_top1,
                "valid": [index <= first_eos for index in range(1, report.DEFAULT_STEPS + 1)],
            },
            "free_running": {
                method: trajectory(tokens) for method, tokens in zip(report.METHODS, (base, stride))
            },
        }

    def test_horizons_first_divergence_and_paired_denominators(self):
        _, _, requests = report.load_records(self.run)
        pairs, steps = report.analyze(requests)
        self.assertEqual(len(steps), 32 * 58)
        self.assertEqual(pairs[0]["shared_valid"], 0)
        self.assertTrue(pairs[0]["exact_match"])
        self.assertEqual(pairs[1]["shared_first_divergence"], 2)
        self.assertEqual(pairs[1]["normalized_edit_distance"], 0.25)
        self.assertTrue(pairs[1]["asymmetric_eos"])
        shared = report.shared_summary(pairs)
        self.assertEqual(shared["observed_requests"], 31)
        self.assertEqual(shared["no_divergence_requests"], 29)
        self.assertEqual(shared["divergent_requests"], 2)
        free = report.free_summary(pairs)
        self.assertEqual(free["exact_match_requests"], 30)
        self.assertEqual(free["asymmetric_eos_requests"], 1)
        shared_positions = report.position_counts(58, [pair["shared_per_step"] for pair in pairs])
        free_positions = report.position_counts(59, [pair["free_per_step"] for pair in pairs])
        bins = report.horizon_summary(pairs, free_positions, shared_positions=shared_positions)
        self.assertEqual(bins[0]["cumulative_first_divergence_requests"], 1)
        self.assertEqual(bins[1]["cumulative_first_divergence_requests"], 2)
        self.assertIn("shared_position_agreement", bins[0])
        out = self.root / "summary"
        report.write_summary(out, self.manifest, "a" * 64, requests, 100, 42)
        self.assertTrue((out / "summary.md").is_file())
        self.assertTrue((out / "summary.json").is_file())

    def test_rejects_feedback_mask_score_and_hash_corruption(self):
        expected = self.records[1]
        data = self.request(expected)
        corrupt = deepcopy(data)
        corrupt["free_running"]["StrideKV"]["decode_inputs"][1] = 999
        with self.assertRaisesRegex(ValueError, "token feedback"):
            report.validate_request(corrupt, expected, set(self.eos))
        corrupt = deepcopy(data)
        corrupt["shared_prefix"]["valid"][2] = True
        with self.assertRaisesRegex(ValueError, "prefix mask"):
            report.validate_request(corrupt, expected, set(self.eos))
        corrupt = deepcopy(data)
        corrupt["free_running"]["StrideKV"]["score"] = 0
        with self.assertRaisesRegex(ValueError, "QA2 score"):
            report.validate_request(corrupt, expected, set(self.eos))
        path = self.run / "group_01.json"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            report.load_records(self.run)


if __name__ == "__main__":
    unittest.main()
