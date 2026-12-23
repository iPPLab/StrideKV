"""CPU-only whole-input LongBench v2 preparation script (Table 5).

Filters the 503-example official LongBench v2 ``data.json`` to the complete set
of examples whose untrimmed prompts fit within the evaluation context limit
(297 examples on Llama-3-8B-1M), writing an immutable ``cohort.jsonl`` and
``manifest.json``.

Example::

  python scripts/prepare_longbench_v2.py \
    --data data/longbench_v2/data.json \
    --tokenizer gradient=weights/Llama-3-8B-Instruct-Gradient-1048k \
    --output-dir data/longbench_v2/gradient_full297
"""

import argparse
from collections import Counter, defaultdict
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.longbench_v2_tasks import (
    LONGBENCH_DATA_BYTES,
    LONGBENCH_DATA_SHA256,
    LONGBENCH_LIMITS,
    LONGBENCH_REVISION,
    LONGBENCH_TASK,
    TaskRecord,
    canonical_hash,
    file_hash,
    longbench_prompt,
    task_protocol,
    tokenize_record,
    tokenizer_identity,
)


def iter_json_array(path):
    """Stream one record at a time to bound peak host memory on 465 MB data.json."""
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8") as stream:
        buffer, position, eof = "", 0, False

        def fill():
            nonlocal buffer, position, eof
            chunk = stream.read(1024 * 1024)
            buffer, position = buffer[position:] + chunk, 0
            eof = not chunk

        def next_nonspace():
            nonlocal position
            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if position < len(buffer):
                    return buffer[position]
                if eof:
                    raise ValueError("Unexpected end of JSON array")
                fill()

        if next_nonspace() != "[":
            raise ValueError("Expected a top-level JSON array")
        position += 1
        if next_nonspace() == "]":
            position += 1
        else:
            while True:
                next_nonspace()
                while True:
                    try:
                        row, end = decoder.raw_decode(buffer, position)
                        position = end
                        break
                    except json.JSONDecodeError:
                        if eof:
                            raise
                        fill()
                yield row
                separator = next_nonspace()
                position += 1
                if separator == "]":
                    break
                if separator != ",":
                    raise ValueError("Missing JSON array separator")
        if buffer[position:].strip() or stream.read().strip():
            raise ValueError("Unexpected trailing content after JSON array")


def length_reasons(raw_tokens: int, chat_tokens: int) -> list[str]:
    reasons = []
    if raw_tokens > LONGBENCH_LIMITS["raw_prompt_tokens"]:
        reasons.append("exceeds_official_raw_prompt_cap")
    if chat_tokens + LONGBENCH_LIMITS["max_new_tokens"] > LONGBENCH_LIMITS["total_tokens"]:
        reasons.append("exceeds_total_token_support")
    if raw_tokens < 1 or chat_tokens < 1:
        reasons.append("empty_tokenized_prompt")
    return reasons


def select_stratified(rows, count: int = 32, seed: int = 42):
    eligible = [row for row in rows if row["eligible"]]
    groups = defaultdict(list)
    for row in eligible:
        groups[(row["domain"], row["length"])].append(row)
    if count < len(groups) or count > len(eligible):
        raise ValueError(
            f"Cannot select {count} with one per {len(groups)} eligible strata "
            f"from {len(eligible)} eligible samples"
        )
    keys = sorted(groups)
    remaining = count - len(keys)
    capacity = sum(len(groups[key]) - 1 for key in keys)
    allocation = {key: 1 for key in keys}
    remainders = {}
    for key in keys:
        numerator = remaining * (len(groups[key]) - 1)
        whole, remainder = divmod(numerator, capacity) if capacity else (0, 0)
        allocation[key] += whole
        remainders[key] = remainder
    for key in sorted(keys, key=lambda key: (-remainders[key], key))[: count - sum(allocation.values())]:
        allocation[key] += 1
    selected = []
    for key in keys:
        ranked = sorted(
            groups[key],
            key=lambda row: (
                hashlib.sha256(f"{seed}:{row['source_id']}".encode()).hexdigest(),
                row["source_id"],
            ),
        )
        selected.extend(ranked[: allocation[key]])
    selected.sort(key=lambda row: row["source_index"])
    strata = [
        {"domain": key[0], "length": key[1], "eligible": len(groups[key]), "selected": allocation[key]}
        for key in keys
    ]
    return selected, strata


def coverage_report(rows) -> dict:
    groups = {}
    for state in ("all", "eligible", "excluded"):
        subset = [row for row in rows if state == "all" or row["eligible"] == (state == "eligible")]
        groups[state] = {"samples": len(subset)}
        for field in ("domain", "length", "difficulty"):
            groups[state][field] = dict(
                sorted(Counter(row.get(field) or "invalid_schema" for row in subset).items())
            )
    groups["excluded_reasons"] = dict(
        sorted(Counter(reason for row in rows for reason in row["exclusion_reasons"]).items())
    )
    groups["excluded_reasons_by_length"] = {
        length: dict(
            sorted(
                Counter(
                    reason
                    for row in rows
                    if row.get("length") == length
                    for reason in row["exclusion_reasons"]
                ).items()
            )
        )
        for length in ("short", "medium", "long")
    }
    return groups


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(stream, value) -> None:
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def prepare(args):
    started = time.monotonic()
    data_bytes = args.data.stat().st_size
    data_sha256 = file_hash(args.data)
    if args.strict_official_hash and (
        data_bytes != LONGBENCH_DATA_BYTES or data_sha256 != LONGBENCH_DATA_SHA256
    ):
        raise ValueError("Source does not match the pinned official LongBench v2 payload")

    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        USE_TORCH="0",
        USE_TF="0",
        USE_FLAX="0",
        TOKENIZERS_PARALLELISM="false",
        RAYON_NUM_THREADS=str(args.threads),
    )
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    if "torch" in sys.modules:
        raise RuntimeError("Run preparation in a fresh CPU-only process without torch imported")

    from transformers import AutoTokenizer

    tokenizers, identities, paths = {}, {}, {}
    for item in args.tokenizer:
        name, separator, raw_path = item.partition("=")
        path = Path(raw_path).expanduser().resolve()
        if not separator or not name or name in tokenizers or not path.is_dir():
            raise ValueError("Each --tokenizer must be a unique NAME=existing-local-PATH")
        tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, use_fast=True, legacy=False
        )
        tokenizers[name] = tokenizer
        identities[name] = tokenizer_identity(path, tokenizer)
        paths[name] = str(path)

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = {
        "status": "running",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pid": os.getpid(),
        "cuda_visible_devices": "",
        "threads": args.threads,
    }
    write_json(output / "preparation_status.json", status)
    rows, seen = [], set()
    try:
        with (output / "eligibility.jsonl").open("x", encoding="utf-8") as audit:
            for index, row in enumerate(iter_json_array(args.data)):
                entry = {
                    "source_index": index,
                    "source_id": row.get("_id") if isinstance(row, dict) else None,
                    "source_row_sha256": canonical_hash(row),
                    "tokenizers": {},
                    "exclusion_reasons": [],
                }
                for key in ("domain", "sub_domain", "difficulty", "length"):
                    if isinstance(row, dict):
                        entry[key] = row.get(key)
                try:
                    prompt = longbench_prompt(row)
                except ValueError as error:
                    entry.update(eligible=False, exclusion_reasons=["invalid_schema"], error=str(error))
                else:
                    if row["_id"] in seen:
                        raise ValueError(f"Duplicate source ID: {row['_id']}")
                    seen.add(row["_id"])
                    record = TaskRecord(row["_id"], index, LONGBENCH_TASK, prompt, (row["answer"],), {})
                    for name, tokenizer in tokenizers.items():
                        raw_ids = tokenizer.encode(prompt)
                        raw_count, raw_hash = len(raw_ids), canonical_hash(raw_ids)
                        del raw_ids
                        chat_ids = tokenize_record(record, tokenizer)
                        chat_count, chat_hash = len(chat_ids), canonical_hash(chat_ids)
                        del chat_ids
                        reasons = length_reasons(raw_count, chat_count)
                        entry["tokenizers"][name] = {
                            "raw_prompt_tokens": raw_count,
                            "raw_prompt_token_sha256": raw_hash,
                            "chat_prompt_tokens": chat_count,
                            "chat_prompt_token_sha256": chat_hash,
                            "exclusion_reasons": reasons,
                        }
                        entry["exclusion_reasons"].extend(f"{name}:{reason}" for reason in reasons)
                    entry["eligible"] = not entry["exclusion_reasons"]
                rows.append(entry)
                append_jsonl(audit, entry)
        if len(rows) != 503:
            raise ValueError(f"Expected 503 LongBench v2 records, found {len(rows)}")

        if args.samples is None:
            selected = [row for row in rows if row["eligible"]]
            selection_info = {
                "mode": "all_eligible",
                "samples": len(selected),
                "execution_order": "original source order",
            }
        else:
            selected, strata = select_stratified(rows, args.samples, args.seed)
            selection_info = {
                "mode": "stratified",
                "samples": args.samples,
                "seed": args.seed,
                "strata": strata,
                "execution_order": "original source order",
            }

        selected_by_id = {row["source_id"]: row for row in selected}
        with (output / "cohort.jsonl").open("x", encoding="utf-8") as cohort:
            for row in iter_json_array(args.data):
                if row.get("_id") in selected_by_id:
                    append_jsonl(cohort, {**row, "_cohort": selected_by_id[row["_id"]]})

        manifest = {
            "status": "complete",
            "schema_version": "longbench_v2_whole_input_v1",
            "dataset": {
                "repo_id": "zai-org/LongBench-v2",
                "revision": LONGBENCH_REVISION,
                "sha256": data_sha256,
                "bytes": data_bytes,
                "samples": len(rows),
            },
            "task_protocol": task_protocol(LONGBENCH_TASK),
            "limits": dict(LONGBENCH_LIMITS),
            "tokenizers": identities,
            "tokenizer_paths": paths,
            "selected": selected,
            "coverage": coverage_report(rows),
            "selection": selection_info,
            "files": {
                name: {"sha256": file_hash(output / name), "bytes": (output / name).stat().st_size}
                for name in ("cohort.jsonl", "eligibility.jsonl")
            },
            "elapsed_seconds": time.monotonic() - started,
        }
        write_json(output / "manifest.json", manifest)
        write_json(
            output / "preparation_status.json",
            {
                **status,
                "status": "complete",
                "manifest_sha256": file_hash(output / "manifest.json"),
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        print(json.dumps({"status": "complete", "selected": len(selected), "coverage": manifest["coverage"]}))
        return manifest
    except Exception as error:
        write_json(
            output / "preparation_status.json",
            {**status, "status": "failed", "processed": len(rows), "error": repr(error)},
        )
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Path to LongBench v2 data.json")
    parser.add_argument(
        "--tokenizer",
        action="append",
        required=True,
        help="Tokenizer specification NAME=/path/to/local/model (repeatable)",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Optional stratified subset size; omit to keep all non-truncated eligible examples (297 on Llama-3-8B-1M)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--strict-official-hash",
        action="store_true",
        help="Require exact SHA-256 match against the pinned official LongBench v2 data.json",
    )
    return parser.parse_args(argv)


def main(argv=None):
    prepare(parse_args(argv))


if __name__ == "__main__":
    main()
