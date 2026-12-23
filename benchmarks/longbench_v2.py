"""Evaluate LongBench v2 non-truncated accuracy at B=1 (Section 5.1, Table 5).

Evaluates all 297 whole-input eligible examples prepared by
``scripts/prepare_longbench_v2.py`` using greedy decoding and a maximum of 128
generated tokens. Supports ``FullAttention``, ``FreeKV_CPU``, ``ShadowKV_CPU``,
and ``StrideKV``.

Example::

  CUDA_VISIBLE_DEVICES=0 python -m benchmarks.longbench_v2 \
    --data data/longbench_v2/gradient_full297/cohort.jsonl \
    --cohort-manifest data/longbench_v2/gradient_full297/manifest.json \
    --model gradient_llama3 \
    --model-path weights/Llama-3-8B-Instruct-Gradient-1048k \
    --method StrideKV --s 2 --budget 2048 \
    --output-dir results/longbench_v2/stridekv_s2 --resume
"""

import argparse
from dataclasses import asdict
import datetime
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import sys
import time
import uuid

from benchmarks.longbench_v2_tasks import (
    LONGBENCH_LIMITS,
    LONGBENCH_TASK,
    canonical_hash,
    file_hash,
    load_records,
    score_longbench,
    task_protocol,
    tokenize_record,
    tokenizer_identity,
    validate_longbench_cohort,
)

SCHEMA_VERSION = "longbench_v2_eval_v1"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared cohort.jsonl")
    parser.add_argument("--cohort-manifest", type=Path, required=True, help="Prepared manifest.json")
    parser.add_argument("--model", default="gradient_llama3")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--method", default="StrideKV")
    parser.add_argument("--s", "--stride-s", dest="s", type=int)
    parser.add_argument("--corr", type=float)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--rank", type=int, default=160)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=LONGBENCH_LIMITS["max_new_tokens"])
    parser.add_argument("--max-prompt-tokens", type=int, default=LONGBENCH_LIMITS["total_tokens"] - LONGBENCH_LIMITS["max_new_tokens"])
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--sample-ids", help="Optional comma-separated source IDs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--raw-limit", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--minference", action="store_true")
    parser.add_argument("--no-spec-ret", action="store_true")
    for name in ("sink", "recent", "page-size", "spec-ret-steps", "skip-layers",
                 "thread-pool-size", "n-recall-streams"):
        parser.add_argument("--" + name, type=int)
    for name in ("gpu-pool-gib", "cpu-pool-gib", "workspace-mib"):
        parser.add_argument("--" + name, type=float)
    for name in ("page-rep", "gqa-policy", "score-impl", "corr-group", "recall-impl", "cpu-layout"):
        parser.add_argument("--" + name)
    args = parser.parse_args(argv)
    for name in ("data", "cohort_manifest", "output_dir", "raw_dir"):
        if getattr(args, name) is not None:
            setattr(args, name, Path(getattr(args, name)).expanduser().resolve())
    if args.max_new_tokens != LONGBENCH_LIMITS["max_new_tokens"] or args.max_prompt_tokens > 130944:
        parser.error("LongBench v2 requires max-new-tokens=128 and max-prompt-tokens<=130944")
    if args.minference:
        parser.error("LongBench v2 evaluation does not enable MInference")
    return args


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, value) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_completed(path: Path, config_hash: str, records):
    completed = []
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if len(completed) >= len(records):
                raise ValueError("More completed records than configured samples")
            expected = records[len(completed)]
            if (
                row.get("status") != "ok"
                or row.get("config_hash") != config_hash
                or row.get("source_id") != expected.source_id
                or row.get("record_hash") != expected.identity()
            ):
                raise ValueError(f"Incompatible resume record at line {line_number}")
            completed.append(row)
    return completed


def validate_generation(result: dict, prompt_tokens: int, max_new_tokens: int) -> dict:
    required = {
        "text", "token_ids", "stop_reason", "prompt_tokens", "generated_tokens",
        "prefill_seconds", "ttft_seconds", "decode_seconds", "e2e_seconds", "cache_mode",
    }
    if not isinstance(result, dict) or required - result.keys():
        raise RuntimeError("generate(return_stats=True) missing required statistics")
    tokens = result["token_ids"]
    if (
        not isinstance(tokens, list)
        or not tokens
        or any(type(x) is not int for x in tokens)
        or len(tokens) > max_new_tokens
        or len(tokens) != result["generated_tokens"]
        or result["prompt_tokens"] != prompt_tokens
    ):
        raise ValueError("Generated token count or prompt length violates protocol")
    for key in ("prefill_seconds", "ttft_seconds", "decode_seconds", "e2e_seconds"):
        if not isinstance(result[key], (float, int)) or not math.isfinite(result[key]) or result[key] < 0:
            raise ValueError(f"Invalid timing value for {key}")
    return result


def summarize(rows, expected: int, config_hash: str) -> dict:
    completed = len(rows)
    values = [row["score"] for row in rows]
    correct = sum(value == 1.0 for value in values)
    generated = sum(row["generated_tokens"] for row in rows)
    decode_tokens = sum(max(0, row["generated_tokens"] - 1) for row in rows)
    e2e = sum(row["e2e_seconds"] for row in rows)
    decode = sum(row["decode_seconds"] for row in rows)
    latencies = sorted(row["e2e_seconds"] for row in rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "config_hash": config_hash,
        "status": "complete" if completed == expected else "partial",
        "expected_samples": expected,
        "completed_samples": completed,
        "correct_count": correct,
        "accuracy_percent": (100.0 * correct / completed) if completed else None,
        "generated_tokens": generated,
        "decode_generated_tokens": decode_tokens,
        "total_e2e_seconds": e2e,
        "total_decode_seconds": decode,
        "decode_tokens_per_second": decode_tokens / decode if decode else None,
        "request_latency_median_seconds": statistics.median(latencies) if latencies else None,
    }
    if rows:
        by_meta = {}
        for field in ("domain", "sub_domain", "difficulty", "length"):
            groups = {}
            for row in rows:
                key = row["task_metadata"][field]
                group = groups.setdefault(key, {"n": 0, "correct": 0})
                group["n"] += 1
                group["correct"] += int(row["score"] == 1.0)
            by_meta[field] = {
                key: {**val, "accuracy_percent": 100.0 * val["correct"] / val["n"]}
                for key, val in sorted(groups.items())
            }
        summary["accuracy_by_metadata"] = by_meta
    return summary


def run(args):
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from benchmarks.common import build_freekv_config, method_kwargs, resolve_run, seed_everything
    from models import choose_model_class

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for LongBench v2 evaluation")
    torch.cuda.set_device(0)
    seed_everything(args.seed)

    records, dataset_size = load_records(
        args.data,
        sample_offset=args.sample_offset,
        max_samples=args.max_samples,
        sample_ids=args.sample_ids.split(",") if args.sample_ids else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, local_files_only=True, use_fast=True, legacy=False
    )
    common_args = argparse.Namespace(**vars(args))
    common_args.sparse_budget = None
    if not args.method.lower().startswith("freekv"):
        common_args.sparse_budget, common_args.budget = args.budget, None
    method, model_spec, model_path = resolve_run(common_args)
    freekv = build_freekv_config(common_args, method, args.budget)

    tokenized = [tokenize_record(record, tokenizer) for record in records]
    lengths = [len(tokens) for tokens in tokenized]
    if not min(lengths) or max(lengths) > args.max_prompt_tokens:
        raise ValueError(f"Prompt length range {min(lengths)}..{max(lengths)} exceeds limit")
    cohort = validate_longbench_cohort(
        args.cohort_manifest, args.data, records, tokenized, tokenizer_identity(model_path, tokenizer)
    )
    maximum_length = max(lengths) + args.max_new_tokens
    model_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    supported_context = getattr(model_config, "max_position_embeddings", None)
    if supported_context and maximum_length > supported_context:
        raise ValueError(f"Required length {maximum_length} exceeds model limit {supported_context}")

    identity = {
        "schema_version": SCHEMA_VERSION,
        "dataset_sha256": file_hash(args.data),
        "dataset_size": dataset_size,
        "prepared_cohort": cohort,
        "selected_ids": [record.source_id for record in records],
        "prompt_tokens": lengths,
        "max_length": maximum_length,
        "method_config": asdict(method),
        "freekv_config": asdict(freekv) if freekv else None,
        "task_protocol": task_protocol(LONGBENCH_TASK),
        "seed": args.seed,
        "dtype": "bfloat16",
    }
    config_hash = canonical_hash(identity)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "run_config.json"
    results_path = output / "results.jsonl"
    if config_path.exists():
        if not args.resume:
            raise FileExistsError("Output already exists; pass --resume or choose a fresh directory")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("config_hash") != config_hash:
            raise ValueError("Resume refused: configuration or cohort identity changed")
    else:
        write_json(config_path, {"config_hash": config_hash, "identity": identity})

    completed = read_completed(results_path, config_hash, records)
    if len(completed) == len(records):
        summary = summarize(completed, len(records), config_hash)
        write_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return summary

    raw_dir = args.raw_dir or (output / "raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    session_id = str(uuid.uuid4())
    llm = choose_model_class(model_spec.key)(
        model_name=model_path,
        model_key=model_spec.key,
        batch_size=1,
        device="cuda:0",
        max_length=maximum_length,
        method=method.name,
        dtype=torch.bfloat16,
        sparse_budget=args.budget,
        rank=args.rank,
        chunk_size=args.chunk_size,
        minference=False,
        freekv_config=freekv,
        **method_kwargs(method),
    )

    for position in range(len(completed), len(records)):
        record = records[position]
        prompt = torch.tensor([tokenized[position]], dtype=torch.long, device="cuda:0")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        result = validate_generation(
            llm.generate(
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                top_k=50,
                verbose=False,
                return_stats=True,
            ),
            len(tokenized[position]),
            args.max_new_tokens,
        )
        score = score_longbench(result["text"], record.answers[0])
        row = {k: v for k, v in result.items() if k not in {"text", "token_ids"}}
        row.update(score)
        row.update({
            "schema_version": SCHEMA_VERSION,
            "status": "ok",
            "config_hash": config_hash,
            "session_id": session_id,
            "source_id": record.source_id,
            "source_index": record.source_index,
            "record_hash": record.identity(),
            "task": record.task,
            "task_metadata": record.metadata,
            "prompt_token_sha256": canonical_hash(tokenized[position]),
            "output_token_sha256": canonical_hash(result["token_ids"]),
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cpu_process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        })
        if position < args.raw_limit:
            raw_path = raw_dir / f"{position:06d}-{canonical_hash(record.source_id)[:12]}.json"
            write_json(raw_path, {
                "source_id": record.source_id,
                "prediction": result["text"],
                "answer": record.answers[0],
                "score": score,
            })
            row["raw_path"] = str(raw_path)
        append_jsonl(results_path, row)
        completed.append(row)
        summary = summarize(completed, len(records), config_hash)
        write_json(output / "summary.json", summary)
        print(
            json.dumps({
                "source_id": record.source_id,
                "completed": len(completed),
                "expected": len(records),
                "score": score["score"],
                "accuracy_percent": summary["accuracy_percent"],
            }),
            flush=True,
        )
    return summary


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
