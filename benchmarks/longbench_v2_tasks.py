"""CPU-only LongBench v2 prompt formatting, cohort validation, and answer scoring.

Implements the official LongBench v2 direct 0-shot prompt and exact four-choice
answer extraction while excluding overlength inputs rather than truncating them.
"""

from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re


LONGBENCH_TASK = "longbenchv2/direct"
LONGBENCH_COMMIT = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
LONGBENCH_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
LONGBENCH_DATA_SHA256 = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
LONGBENCH_DATA_BYTES = 465490535
LONGBENCH_PROMPT = (
    "Please read the following text and answer the question below.\n\n<text>\n$DOC$\n</text>\n\n"
    "What is the correct answer to this question: $Q$\nChoices:\n"
    "(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$\n\n"
    'Format your response as follows: "The correct answer is (insert answer here)".'
)
LONGBENCH_PROMPT_SHA256 = "68a162252bc9ff71d5d7abca3d69bb31aac3c35f832d657a2866f2018b8a6950"
LONGBENCH_SCORE_VERSION = "longbench_v2_official_direct_extraction_v1"
LONGBENCH_LIMITS = {
    "raw_prompt_tokens": 120000,
    "total_tokens": 131072,
    "max_new_tokens": 128,
    "truncation": False,
}


def canonical_hash(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class TaskRecord:
    source_id: str
    source_index: int
    task: str
    prompt: str
    answers: tuple[str, ...]
    metadata: dict

    def identity(self) -> str:
        return canonical_hash(asdict(self))


def task_protocol(task: str = LONGBENCH_TASK) -> dict:
    if task != LONGBENCH_TASK:
        raise ValueError(f"Unsupported task {task!r}; expected {LONGBENCH_TASK!r}")
    return {
        "prompt_version": "longbench_v2_official_direct_v1",
        "prompt_sha256": LONGBENCH_PROMPT_SHA256,
        "source": f"https://github.com/THUDM/LongBench/blob/{LONGBENCH_COMMIT}/prompts/0shot.txt",
        "score_source": f"https://github.com/THUDM/LongBench/blob/{LONGBENCH_COMMIT}/pred.py",
        "score_version": LONGBENCH_SCORE_VERSION,
        "chat_template": "single user message; tokenizer.apply_chat_template; add_generation_prompt=True",
        "few_shots": 0,
        "official_temperature": 0.1,
        "evaluation_temperature": 0.0,
        "decoding_protocol": "greedy_variant",
        "limits": dict(LONGBENCH_LIMITS),
        "note": (
            "Official direct prompt and exact answer extraction with greedy decoding. "
            "Overlength inputs are excluded rather than truncated."
        ),
    }


def longbench_prompt(row: dict) -> str:
    required = (
        "_id", "domain", "sub_domain", "difficulty", "length", "question",
        "choice_A", "choice_B", "choice_C", "choice_D", "answer", "context",
    )
    if not isinstance(row, dict) or any(
        not isinstance(row.get(key), str) or not row[key].strip() for key in required
    ):
        raise ValueError("LongBench v2 requires all 12 nonempty string fields")
    if row["answer"] not in ("A", "B", "C", "D"):
        raise ValueError("LongBench v2 gold answer must be A, B, C, or D")
    if row["difficulty"] not in ("easy", "hard") or row["length"] not in ("short", "medium", "long"):
        raise ValueError("Unexpected LongBench v2 difficulty or length label")
    # Preserve upstream's sequential replacements, including placeholders in source text.
    prompt = LONGBENCH_PROMPT
    for marker, field in (
        ("$DOC$", "context"),
        ("$Q$", "question"),
        ("$C_A$", "choice_A"),
        ("$C_B$", "choice_B"),
        ("$C_C$", "choice_C"),
        ("$C_D$", "choice_D"),
    ):
        prompt = prompt.replace(marker, row[field].strip())
    return prompt


def extract_longbench_answer(prediction: str) -> str | None:
    prediction = prediction.strip().replace("*", "")
    for pattern in (r"The correct answer is \(([A-D])\)", r"The correct answer is ([A-D])"):
        match = re.search(pattern, prediction)
        if match:
            return match.group(1)
    return None


def score_longbench(prediction: str, gold_answer: str) -> dict:
    extracted = extract_longbench_answer(prediction)
    return {
        "score": float(extracted == gold_answer),
        "extracted_answer": extracted,
        "extraction_failed": extracted is None,
        "scorer": LONGBENCH_SCORE_VERSION,
    }


def load_records(path, *, sample_offset: int = 0, max_samples: int | None = None, sample_ids=None):
    if sample_offset < 0 or (max_samples is not None and max_samples < 1):
        raise ValueError("sample-offset must be >= 0 and max-samples must be positive")
    if sample_ids and sample_offset:
        raise ValueError("sample-ids and sample-offset cannot be combined")
    records, seen = [], set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = longbench_prompt(row)
            source_id = str(row["_id"])
            if source_id in seen:
                raise ValueError(f"Duplicate source ID {source_id!r} at {path}:{line_number}")
            seen.add(source_id)
            cohort_meta = row.get("_cohort") or {}
            index = cohort_meta.get("source_index", len(records))
            metadata = {
                key: row[key]
                for key in ("domain", "sub_domain", "difficulty", "length", "_cohort")
                if key in row
            }
            records.append(TaskRecord(source_id, index, LONGBENCH_TASK, prompt, (row["answer"],), metadata))
    total = len(records)
    if sample_ids is not None:
        wanted = [str(x) for x in sample_ids]
        if not wanted or len(wanted) != len(set(wanted)):
            raise ValueError("sample-ids must be nonempty and unique")
        unknown = set(wanted) - seen
        if unknown:
            raise ValueError(f"Unknown sample IDs: {sorted(unknown)}")
        records = [record for record in records if record.source_id in set(wanted)]
    else:
        records = records[sample_offset:]
    if max_samples is not None:
        records = records[:max_samples]
    if not records:
        raise ValueError("No evaluation records selected")
    return records, total


def tokenize_record(record: TaskRecord, tokenizer):
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("LongBench v2 requires the model's official chat_template")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": record.prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )


def tokenizer_identity(path, tokenizer) -> dict:
    path = Path(path)
    names = (
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "added_tokens.json", "tokenizer.model", "spiece.model",
        "vocab.json", "merges.txt", "chat_template.jinja",
    )
    files = {name: file_hash(path / name) for name in names if (path / name).is_file()}
    if not files or not getattr(tokenizer, "chat_template", None):
        raise ValueError("A local tokenizer with its official chat template is required")
    versions = {}
    for package in ("transformers", "tokenizers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    identity = {
        "files_sha256": files,
        "chat_template_sha256": canonical_hash(tokenizer.chat_template),
        "class": type(tokenizer).__name__,
        "packages": versions,
        "loading": {"use_fast": True, "legacy": False, "local_files_only": True},
    }
    return {**identity, "fingerprint": canonical_hash(identity)}


def validate_longbench_cohort(manifest_path, data_path, records, tokenized, tokenizer_info) -> dict:
    """Bind an evaluation cohort to the frozen CPU preparation manifest and tokenizer."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if len(records) != len(tokenized):
        raise ValueError("LongBench v2 tokenized record count mismatch")
    if (
        manifest.get("status") != "complete"
        or manifest.get("limits") != LONGBENCH_LIMITS
        or manifest.get("dataset", {}).get("samples") != 503
    ):
        raise ValueError("LongBench v2 preparation manifest is incomplete or incompatible")
    if file_hash(data_path) != manifest["files"]["cohort.jsonl"]["sha256"]:
        raise ValueError("LongBench v2 cohort file changed after preparation")
    names = [
        name for name, info in manifest["tokenizers"].items()
        if info["fingerprint"] == tokenizer_info["fingerprint"]
    ]
    if not names:
        raise ValueError("Current tokenizer does not match the prepared LongBench v2 cohort")
    name = names[0]
    selected = {row["source_id"]: row for row in manifest["selected"]}
    expected_order = [
        row["source_id"] for row in manifest["selected"]
        if row["source_id"] in {record.source_id for record in records}
    ]
    if expected_order != [record.source_id for record in records]:
        raise ValueError("LongBench v2 subset IDs or order differ from prepared cohort")
    for record, tokens in zip(records, tokenized):
        expected = selected[record.source_id]["tokenizers"][name]
        if (
            expected["raw_prompt_tokens"] > LONGBENCH_LIMITS["raw_prompt_tokens"]
            or len(tokens) + LONGBENCH_LIMITS["max_new_tokens"] > LONGBENCH_LIMITS["total_tokens"]
            or expected["chat_prompt_tokens"] != len(tokens)
            or expected["chat_prompt_token_sha256"] != canonical_hash(tokens)
        ):
            raise ValueError(f"LongBench v2 whole-input prompt mismatch: {record.source_id}")
    return {
        "manifest_sha256": file_hash(manifest_path),
        "tokenizer_name": name,
        "tokenizer_fingerprint": tokenizer_info["fingerprint"],
        "dataset": manifest["dataset"],
        "coverage": manifest["coverage"],
        "selection": manifest["selection"],
        "cohort_samples": len(manifest["selected"]),
    }
