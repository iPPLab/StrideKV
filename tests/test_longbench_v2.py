"""Pure-Python unit tests for LongBench v2 cohort preparation, validation, and scoring."""

from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.longbench_v2 import parse_args, summarize
from benchmarks.longbench_v2_tasks import (
    LONGBENCH_DATA_SHA256,
    LONGBENCH_LIMITS,
    LONGBENCH_PROMPT,
    LONGBENCH_PROMPT_SHA256,
    LONGBENCH_REVISION,
    LONGBENCH_TASK,
    canonical_hash,
    extract_longbench_answer,
    file_hash,
    load_records,
    longbench_prompt,
    score_longbench,
    task_protocol,
    validate_longbench_cohort,
)
from scripts.prepare_longbench_v2 import (
    coverage_report,
    iter_json_array,
    length_reasons,
    select_stratified,
)


def source_row():
    return {
        "_id": "sample",
        "domain": "Single-Document QA",
        "sub_domain": "Academic",
        "difficulty": "hard",
        "length": "short",
        "context": "  Source text  ",
        "question": " Pick one. ",
        "choice_A": " One ",
        "choice_B": " Two ",
        "choice_C": " Three ",
        "choice_D": " Four ",
        "answer": "B",
    }


class LongBenchV2Tests(unittest.TestCase):
    def test_exact_pinned_prompt_and_sequential_expansion(self):
        self.assertEqual(hashlib.sha256(LONGBENCH_PROMPT.encode()).hexdigest(), LONGBENCH_PROMPT_SHA256)
        row = source_row()
        row["context"] = " contains $Q$ "
        prompt = longbench_prompt(row)
        self.assertIn("<text>\ncontains Pick one.\n</text>", prompt)
        self.assertIn("(A) One\n(B) Two", prompt)
        with self.assertRaises(ValueError):
            longbench_prompt({**row, "answer": "b"})

    def test_official_extraction_priority_case_and_lax_boundary(self):
        cases = [
            ("**The correct answer is (B)**", "B"),
            ("The correct answer is A. Later The correct answer is (C)", "C"),
            ("The correct answer is (D), The correct answer is (A)", "D"),
            ("the correct answer is (B)", None),
            ("The correct answer is Apple", "A"),
            ("", None),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(extract_longbench_answer(text), expected)

    def test_record_loading_and_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cohort.jsonl"
            path.write_text(json.dumps({**source_row(), "_cohort": {"source_index": 73}}))
            records, count = load_records(path)
            self.assertEqual((count, records[0].source_index), (1, 73))
            self.assertEqual(records[0].metadata["difficulty"], "hard")
            self.assertEqual(score_longbench("The correct answer is (B)", records[0].answers[0])["score"], 1.0)
            self.assertEqual(score_longbench("B", records[0].answers[0])["score"], 0.0)

    def test_whole_input_cap_inclusive_boundaries(self):
        self.assertEqual(length_reasons(120000, 130944), [])
        self.assertEqual(length_reasons(120001, 130944), ["exceeds_official_raw_prompt_cap"])
        self.assertEqual(length_reasons(120000, 130945), ["exceeds_total_token_support"])
        self.assertEqual(len(length_reasons(120001, 130945)), 2)

    def test_eligible_stratification_deterministic_and_capacity_aware(self):
        rows = [
            {
                "source_id": str(i),
                "source_index": i,
                "eligible": i != 40,
                "domain": "a" if i < 10 else "b",
                "length": "short" if i < 20 else "long",
                "difficulty": "easy",
                "exclusion_reasons": [] if i != 40 else ["x:exceeds_official_raw_prompt_cap"],
            }
            for i in range(41)
        ]
        selected, strata = select_stratified(rows, 32, 42)
        self.assertEqual(len(selected), 32)
        self.assertNotIn("40", [row["source_id"] for row in selected])
        self.assertEqual(selected, select_stratified(list(reversed(rows)), 32, 42)[0])
        self.assertTrue(all(1 <= row["selected"] <= row["eligible"] for row in strata))
        self.assertEqual([row["source_index"] for row in selected], sorted(row["source_index"] for row in selected))
        with self.assertRaises(ValueError):
            select_stratified(rows, 41)
        coverage = coverage_report(rows)
        self.assertEqual(coverage["eligible"]["samples"], 40)
        self.assertEqual(coverage["excluded"]["length"], {"long": 1})

    def test_stream_array_chunk_boundaries_and_invalid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.json"
            data = [{"text": "a" * 1100000}, {"text": "second"}]
            path.write_text(json.dumps(data))
            self.assertEqual(list(iter_json_array(path)), data)
            for invalid in ("[{}", "[{},]", "[] x", "{}"):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    list(iter_json_array(path))

    def test_cohort_binds_payload_tokenizer_prompt_order_and_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, path = root / "cohort.jsonl", root / "manifest.json"
            data.write_text(json.dumps(source_row()))
            records, _ = load_records(data)
            tokens = [[10, 20, 30]]
            manifest = {
                "status": "complete",
                "task_protocol": task_protocol(LONGBENCH_TASK),
                "limits": LONGBENCH_LIMITS,
                "dataset": {"sha256": LONGBENCH_DATA_SHA256, "revision": LONGBENCH_REVISION, "samples": 503},
                "files": {"cohort.jsonl": {"sha256": file_hash(data)}},
                "tokenizers": {"gradient": {"fingerprint": "abc"}},
                "selected": [
                    {
                        "source_id": "sample",
                        "tokenizers": {
                            "gradient": {
                                "raw_prompt_tokens": 1,
                                "chat_prompt_tokens": 3,
                                "chat_prompt_token_sha256": canonical_hash(tokens[0]),
                            }
                        },
                    }
                ],
                "coverage": {},
                "selection": {},
            }
            path.write_text(json.dumps(manifest))
            info = {"fingerprint": "abc"}
            self.assertEqual(validate_longbench_cohort(path, data, records, tokens, info)["cohort_samples"], 1)
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                validate_longbench_cohort(path, data, records, tokens, {"fingerprint": "different"})
            with self.assertRaisesRegex(ValueError, "prompt mismatch"):
                validate_longbench_cohort(path, data, records, [[10, 20, 31]], info)
            data.write_text(data.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "file changed"):
                validate_longbench_cohort(path, data, records, tokens, info)

    def test_cli_requires_cohort_manifest_and_exact_output_limit(self):
        base = [
            "--data", "/tmp/cohort.jsonl",
            "--model-path", "/tmp/model",
            "--output-dir", "/tmp/results",
            "--max-new-tokens", "128",
            "--max-prompt-tokens", "130944",
        ]
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(base)
        args = parse_args(base + ["--cohort-manifest", "/tmp/manifest.json"])
        self.assertEqual(args.max_new_tokens, 128)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(base + ["--cohort-manifest", "/tmp/manifest.json", "--max-new-tokens", "129"])

    def test_summary_aggregates_metadata_accuracy(self):
        row = {
            "task": LONGBENCH_TASK,
            "score": 1.0,
            "generated_tokens": 3,
            "e2e_seconds": 1.0,
            "decode_seconds": 0.2,
            "stop_reason": "eos",
            "source_id": "x",
            "session_id": "s",
            "task_metadata": {key: source_row()[key] for key in ("domain", "sub_domain", "difficulty", "length")},
        }
        report = summarize([row], 297, "hash")
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["accuracy_by_metadata"]["difficulty"]["hard"]["accuracy_percent"], 100.0)


if __name__ == "__main__":
    unittest.main()
