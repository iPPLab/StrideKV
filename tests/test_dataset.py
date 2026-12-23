import json
import tempfile
import unittest
from pathlib import Path

import torch

from data.dataset import Dataset


class _Tokenizer:
    def encode(self, text, **_kwargs):
        return text


class _TensorTokenizer:
    def encode(self, text, **_kwargs):
        return torch.tensor([[ord(char) for char in text]], dtype=torch.long)


class DatasetMappingTest(unittest.TestCase):
    def test_loader_uses_registry_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = (
                Path(directory)
                / "llama-3.1"
                / "65536"
                / "qa_2"
                / "validation.jsonl"
            )
            path.parent.mkdir(parents=True)
            with path.open("w", encoding="utf-8") as stream:
                stream.write(json.dumps({"input": "prompt", "outputs": ["answer"]}) + "\n")

            dataset = Dataset(
                "ruler/qa_2", _Tokenizer(), 65536, -1, "llama31", data_root=directory
            )
            self.assertEqual(dataset[0], ("prompt", ["answer"]))
            self.assertEqual(dataset.source_indices, [0])
            self.assertEqual(dataset.gen_len, 32)

    def test_batch_uses_distinct_equal_length_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = (
                Path(directory)
                / "llama-3.1"
                / "65536"
                / "qa_2"
                / "validation.jsonl"
            )
            path.parent.mkdir(parents=True)
            with path.open("w", encoding="utf-8") as stream:
                for index, prompt in enumerate(("abcd", "WXYZ")):
                    stream.write(
                        json.dumps(
                            {"index": index, "input": prompt, "outputs": ["answer"]}
                        )
                        + "\n"
                    )

            dataset = Dataset(
                "ruler/qa_2", _TensorTokenizer(), 65536, -1, "llama31", data_root=directory
            )
            batch = dataset.batch((0, 1))
            self.assertEqual(tuple(batch.shape), (2, 4))
            self.assertFalse(torch.equal(batch[0], batch[1]))
            with self.assertRaisesRegex(ValueError, "distinct"):
                dataset.batch((0, 0))


if __name__ == "__main__":
    unittest.main()
