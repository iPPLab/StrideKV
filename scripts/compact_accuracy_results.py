#!/usr/bin/env python3
"""Persist compact accuracy summaries without retaining generated predictions."""

import argparse
import csv
import json
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-samples", type=int, default=96)
    return parser.parse_args()


def load_records(paths):
    records = []
    for path in sorted(paths):
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSON in {path}:{line_number}") from error
                if not isinstance(record.get("index"), int):
                    raise ValueError(f"missing integer index in {path}:{line_number}")
                if not isinstance(record.get("score"), (int, float)):
                    raise ValueError(f"missing numeric score in {path}:{line_number}")
                records.append(record)
    return records


def main():
    args = parse_args()
    if args.expected_samples < 1:
        raise ValueError("expected-samples must be positive")
    run_config_path = args.input_dir / "run_config.json"
    summary_path = args.input_dir / "summary.csv"
    if not run_config_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("input directory needs run_config.json and summary.csv")

    with run_config_path.open(encoding="utf-8") as stream:
        run_config = json.load(stream)
    tasks = [name.split("/", 1)[-1] for name in run_config["datasets"]]

    compact_tasks = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir = args.output_dir / "tasks"
    tasks_dir.mkdir(exist_ok=True)
    for task in tasks:
        paths = list(args.input_dir.glob(f"{task}.rank*.jsonl"))
        if not paths:
            paths = list(args.input_dir.glob(f"{task}.jsonl"))
        records = load_records(paths)
        if len(records) != args.expected_samples:
            raise ValueError(
                f"{task} has {len(records)} records; expected {args.expected_samples}"
            )
        by_index = {record["index"]: float(record["score"]) for record in records}
        if len(by_index) != len(records):
            raise ValueError(f"{task} contains duplicate sample indices")
        ordered = sorted(by_index.items())
        correct = [index for index, score in ordered if score == 1.0]
        incorrect = [index for index, score in ordered if score != 1.0]
        task_result = {
            "task": task,
            "accuracy": sum(score for _, score in ordered) / len(ordered),
            "samples": len(ordered),
            "correct_count": len(correct),
            "incorrect_count": len(incorrect),
            "correct_indices": correct,
            "incorrect_indices": incorrect,
        }
        with (tasks_dir / f"{task}.json").open("w", encoding="utf-8") as stream:
            json.dump(task_result, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        compact_tasks[task] = task_result

    with summary_path.open(newline="", encoding="utf-8") as stream:
        summary_rows = list(csv.DictReader(stream))
    manifest = {
        "format": "stridekv-compact-accuracy-v1",
        "model": run_config["model"],
        "method": run_config["method"],
        "datalen": run_config["datalen"],
        "expected_samples_per_task": args.expected_samples,
        "tasks": compact_tasks,
        "summary": summary_rows,
        "raw_predictions_persisted": False,
    }
    with (args.output_dir / "result_manifest.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    shutil.copy2(run_config_path, args.output_dir / "run_config.json")
    shutil.copy2(summary_path, args.output_dir / "summary.csv")


if __name__ == "__main__":
    main()
