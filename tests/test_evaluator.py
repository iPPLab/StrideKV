import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmarks.common import DistConfig
from benchmarks.evaluator import Evaluator


class _Dataset:
    dataset_name = "ruler/test"
    gen_len = 1
    metric = staticmethod(lambda prediction, target: float(prediction == target))

    def __init__(self):
        self.is_sharded = True
        self.source_indices = [10, 12]
        self.items = [
            (torch.tensor([1]), ["first"]),
            (torch.tensor([2]), ["second"]),
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class _Model:
    batch_size = 1
    device = "cpu"
    model_spec = SimpleNamespace(key="model")

    def __init__(self):
        self.calls = 0

    def generate(self, *args, **kwargs):
        self.calls += 1
        return ["second"]


class EvaluatorResumeTest(unittest.TestCase):
    def test_resume_only_generates_missing_records(self):
        dist = DistConfig(False, 0, 1, "cpu", True)
        dataset = _Dataset()
        model = _Model()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "task.jsonl"
            output.write_text(
                json.dumps(
                    {
                        "index": 10,
                        "prediction": "first",
                        "ground_truth": ["first"],
                        "score": 1.0,
                        "running_average": 1.0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            summary = Evaluator(dist, resume=True).test(
                model, dataset, output, "method"
            )
            records = [json.loads(line) for line in output.read_text().splitlines()]

        self.assertEqual(model.calls, 1)
        self.assertEqual([record["index"] for record in records], [10, 12])
        self.assertEqual(summary["score"], 1.0)
        self.assertEqual(summary["samples"], 2)

    def test_resume_rejects_mismatched_indices(self):
        dist = DistConfig(False, 0, 1, "cpu", True)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "task.jsonl"
            output.write_text(
                json.dumps({"index": 11, "score": 1.0}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "expected 10"):
                Evaluator(dist, resume=True).test(
                    _Model(), _Dataset(), output, "method"
                )


if __name__ == "__main__":
    unittest.main()
