"""Generate complete, model-specific RULER datasets."""

import argparse
import json
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from data.ruler.profiles import get_ruler_profile
from models.registry import model_keys


DEFAULT_LENGTHS = (61440, 65536, 131072, 262144)
DEFAULT_TASKS = (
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
)


def corpus_identity(task):
    names = {"qa_1": "squad.json", "qa_2": "hotpotqa.json",
             "niah_single_2": "PaulGrahamEssays.json", "niah_single_3": "PaulGrahamEssays.json",
             "niah_multikey_1": "PaulGrahamEssays.json", "niah_multiquery": "PaulGrahamEssays.json",
             "niah_multivalue": "PaulGrahamEssays.json"}
    if task not in names:
        return None
    root = Path(os.environ.get("STRIDEKV_RULER_CORPUS_ROOT", Path(__file__).parent / "synthetic/json"))
    path = (root / names[task]).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _csv_ints(value):
    return tuple(int(item) for item in value.split(",") if item)


def _csv_strings(value):
    return tuple(item.strip() for item in value.split(",") if item.strip())


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=tuple(model_keys()))
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--output-root", type=Path, default=Path("data/ruler/data"))
    parser.add_argument("--lengths", type=_csv_ints, default=DEFAULT_LENGTHS)
    parser.add_argument("--tasks", type=_csv_strings, default=DEFAULT_TASKS)
    parser.add_argument("--num-samples", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def generate(args):
    profile = get_ruler_profile(args.model, args.tokenizer_path)
    model_root = args.output_root.expanduser().resolve() / profile.output_dir
    manifest_path = model_root / "generation_manifest.json"
    previous_records = {}
    if manifest_path.is_file():
        with manifest_path.open(encoding="utf-8") as stream:
            previous_manifest = json.load(stream)
        previous_records = {
            record["file"]: record
            for record in previous_manifest.get("generation_records", [])
        }
        if not previous_records:
            for old_file in previous_manifest.get("generated_files", []):
                old_path = Path(old_file)
                try:
                    relative = old_path.relative_to(model_root)
                    length = int(relative.parts[0])
                    task = relative.parts[1]
                except (ValueError, IndexError):
                    continue
                previous_records[str(relative)] = {
                    "file": str(relative),
                    "length": length,
                    "task": task,
                    "samples": previous_manifest.get("num_samples"),
                    "seed": previous_manifest.get("seed"),
                }
    generation_records = dict(previous_records)

    for length in args.lengths:
        save_dir = model_root / str(length)
        for task in args.tasks:
            output = save_dir / task / "validation.jsonl"
            relative_output = str(output.relative_to(model_root))
            if output.exists() and not args.overwrite:
                print(f"Skip existing file: {output}")
                if relative_output not in generation_records:
                    with output.open(encoding="utf-8") as stream:
                        actual_samples = sum(bool(line.strip()) for line in stream)
                    generation_records[relative_output] = {
                        "file": relative_output,
                        "length": length,
                        "task": task,
                        "samples": actual_samples,
                        "seed": None,
                    }
                continue
            command = [
                sys.executable,
                "-m",
                "data.ruler.prepare",
                "--save-dir",
                str(save_dir),
                "--task",
                task,
                "--model",
                profile.model.key,
                "--tokenizer-path",
                profile.tokenizer_path,
                "--max-seq-length",
                str(length),
                "--num-samples",
                str(args.num_samples),
                "--random-seed",
                str(args.seed),
            ]
            corpus = corpus_identity(task)
            subprocess.run(command, check=True)
            generation_records[relative_output] = {
                "corpus_identity": corpus,
                "file": relative_output,
                "length": length,
                "task": task,
                "samples": args.num_samples,
                "seed": args.seed,
            }

    model_root.mkdir(parents=True, exist_ok=True)
    records = sorted(
        generation_records.values(), key=lambda record: (record["length"], record["task"])
    )
    manifest = {
        "model_key": profile.model.key,
        "model_id": profile.model.hf_id,
        "tokenizer_path": profile.tokenizer_path,
        "dataset_dir": profile.output_dir,
        "template": profile.model.template,
        "lengths": sorted({record["length"] for record in records}),
        "tasks": sorted({record["task"] for record in records}),
        "generation_records": records,
    }
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(f"RULER profile complete: {model_root} ({len(records)} files recorded)")


def main(argv=None):
    generate(parse_args(argv))


if __name__ == "__main__":
    main()
