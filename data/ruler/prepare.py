"""Generate one RULER task for one model profile and sequence length."""

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from data.ruler.profiles import get_ruler_profile


ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--subset", default="validation", choices=("validation", "test"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--max-seq-length", type=int, required=True)
    parser.add_argument("--num-samples", type=int, default=96)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--remove-newline-tab", action="store_true")
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--chunk-amount", type=int, default=1)
    return parser.parse_args(argv)


def _argument_pair(name, value):
    if isinstance(value, bool):
        return [f"--{name}"] if value else []
    return [f"--{name}", str(value)]


def validate_generated_file(
    output: Path, max_seq_length: int, expected_samples: int
) -> None:
    rows = 0
    with output.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row.get("input"), str) or not row["input"]:
                raise ValueError(f"{output}:{line_number} has an invalid input")
            if not isinstance(row.get("outputs"), list) or not row["outputs"]:
                raise ValueError(f"{output}:{line_number} has invalid outputs")
            length = row.get("length")
            if not isinstance(length, int) or not 0 < length <= max_seq_length:
                raise ValueError(
                    f"{output}:{line_number} has length {length}; "
                    f"expected 1..{max_seq_length}"
                )
            rows += 1
    if rows != expected_samples:
        raise ValueError(f"{output} has {rows} rows; expected {expected_samples}")


def prepare_dataset(args) -> Path:
    started = time.time()
    args.save_dir = args.save_dir.expanduser().resolve()
    profile = get_ruler_profile(args.model, args.tokenizer_path)

    with (ROOT / "synthetic.yaml").open(encoding="utf-8") as stream:
        tasks = yaml.safe_load(stream)
    if args.task not in tasks:
        raise ValueError(f"Unknown RULER task {args.task!r}")

    from data.ruler.synthetic.constants import TASKS

    task_config = copy.deepcopy(tasks[args.task])
    task_config.update(TASKS[task_config["task"]])
    wrapper_args = []
    if profile.model.key == "qwen2_7b" and task_config["task"] == "niah":
        prefix, suffix = profile.render_prompt("{task_body}").split("{task_body}")
        prompt = task_config["template"] + "{prompt_suffix}"
        wrapper_args = ["--prompt_prefix", prefix, "--prompt_suffix", suffix]
    else:
        prompt = profile.render_prompt(task_config["template"])
    prompt += task_config.get("answer_prefix", "")

    if args.chunk_amount < 1 or not 0 <= args.chunk_idx < args.chunk_amount:
        raise ValueError("chunk-idx must be in [0, chunk-amount)")
    chunk_sizes = [
        args.num_samples // args.chunk_amount
        + int(index < args.num_samples % args.chunk_amount)
        for index in range(args.chunk_amount)
    ]
    chunk_samples = chunk_sizes[args.chunk_idx]
    previous_samples = sum(chunk_sizes[: args.chunk_idx])

    script = ROOT / "synthetic" / f"{task_config['task']}.py"
    command = [
        sys.executable,
        str(script),
        "--save_dir",
        str(args.save_dir),
        "--save_name",
        args.task,
        "--subset",
        args.subset,
        "--tokenizer_path",
        profile.tokenizer_path,
        "--tokenizer_type",
        "hf",
        "--max_seq_length",
        str(args.max_seq_length),
        "--tokens_to_generate",
        str(task_config["tokens_to_generate"]),
        "--num_samples",
        str(chunk_samples),
        "--random_seed",
        str(args.random_seed + args.chunk_idx),
        "--template",
        prompt,
    ]
    command.extend(wrapper_args)
    for name, value in task_config["args"].items():
        command.extend(_argument_pair(name, value))
    if args.remove_newline_tab:
        command.append("--remove_newline_tab")
    if task_config["task"] == "qa":
        command.extend(("--pre_samples", str(previous_samples)))

    subprocess.run(command, check=True, cwd=ROOT)
    output = args.save_dir / args.task / f"{args.subset}.jsonl"
    validate_generated_file(output, args.max_seq_length, chunk_samples)
    elapsed = (time.time() - started) / 60
    print(f"Generated {args.task}: {output} ({elapsed:.1f} min)")
    return output


def main(argv=None):
    prepare_dataset(parse_args(argv))


if __name__ == "__main__":
    main()
