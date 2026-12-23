import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from data.ruler.generate import DEFAULT_LENGTHS, DEFAULT_TASKS, generate
from data.ruler.prepare import validate_generated_file


class GenerationManifestTest(unittest.TestCase):
    def test_default_lengths_include_60k_profile(self):
        self.assertEqual(DEFAULT_LENGTHS, (61440, 65536, 131072, 262144))

    def test_default_tasks_match_shadowkv_paper_table(self):
        self.assertEqual(
            DEFAULT_TASKS,
            (
                "niah_single_1",
                "niah_single_2",
                "niah_multikey_1",
                "niah_multikey_2",
                "niah_multiquery",
                "niah_multivalue",
                "qa_1",
                "qa_2",
                "vt",
                "fwe",
            ),
        )

    def _args(self, root, length):
        return SimpleNamespace(
            model="gradient_llama3",
            tokenizer_path="/tmp/tokenizer",
            output_root=Path(root),
            lengths=(length,),
            tasks=("niah_multikey_2",),
            num_samples=96,
            seed=42,
            overwrite=False,
        )

    def _write_existing(self, root, length, samples):
        output = (
            Path(root)
            / "llama-3"
            / str(length)
            / "niah_multikey_2"
            / "validation.jsonl"
        )
        output.parent.mkdir(parents=True)
        with output.open("w", encoding="utf-8") as stream:
            for index in range(samples):
                stream.write(json.dumps({"index": index}) + "\n")

    def test_partial_runs_merge_manifest_records(self):
        with tempfile.TemporaryDirectory() as directory:
            self._write_existing(directory, 131072, 2)
            generate(self._args(directory, 131072))
            self._write_existing(directory, 262144, 3)
            generate(self._args(directory, 262144))

            manifest_path = Path(directory) / "llama-3" / "generation_manifest.json"
            with manifest_path.open(encoding="utf-8") as stream:
                manifest = json.load(stream)
            self.assertEqual(manifest["lengths"], [131072, 262144])
            self.assertEqual(
                [record["samples"] for record in manifest["generation_records"]],
                [2, 3],
            )

    def test_generated_file_validation_rejects_overlong_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "validation.jsonl"
            output.write_text(
                json.dumps({"input": "prompt", "outputs": ["answer"], "length": 129})
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "expected 1..128"):
                validate_generated_file(output, max_seq_length=128, expected_samples=1)

    def test_generated_file_validation_accepts_complete_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "validation.jsonl"
            output.write_text(
                json.dumps({"input": "prompt", "outputs": ["answer"], "length": 128})
                + "\n",
                encoding="utf-8",
            )
            validate_generated_file(output, max_seq_length=128, expected_samples=1)


if __name__ == "__main__":
    unittest.main()
