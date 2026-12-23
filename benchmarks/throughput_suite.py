"""Run the matched four-method throughput suite for one model/length/S tuple.

Each invocation always considers, in order, Full Attention, ShadowKV_CPU,
FreeKV_CPU, and StrideKV.  Every backend is launched in a fresh process so GPU
and pinned-host allocators cannot leak state between measurements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from models.registry import MODEL_SPECS


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "throughput_matrix.json"
ACCURACY_CONFIG = ROOT / "configs" / "accuracy_128k.json"

LENGTH_ALIASES = {
    "60k": "60k",
    "61440": "60k",
    "128k": "128k",
    "124928": "128k",
    "256k": "256k",
    "250k": "256k",
    "249856": "256k",
}


@dataclass(frozen=True)
class MethodRun:
    logical_method: str
    backend_method: str
    batch_size: int
    initial_kv_tokens: int
    end_kv_tokens: int
    output_root: Path
    result_path: Path
    command: tuple[str, ...]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_length(value: str) -> str:
    key = value.strip().lower()
    try:
        return LENGTH_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(("60k", "128k", "256k"))
        raise ValueError(f"Unsupported length {value!r}; use one of {supported}") from exc


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = _read_json(path)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    if config.get("schema_version") != 1:
        raise ValueError("throughput matrix schema_version must be 1")
    expected_order = ["FullAttention", "ShadowKV_CPU", "FreeKV_CPU", "StrideKV"]
    if config.get("method_order") != expected_order:
        raise ValueError(f"method_order must be {expected_order}")

    generated_tokens = int(config["shared"]["generated_tokens"])
    for length_name, profile in config["lengths"].items():
        chunk_size = int(config["methods"]["ShadowKV_CPU"]["chunk_size"])
        sparse_budget = int(profile["sparse_budget"])
        shadow_tokens = (
            sparse_budget
            + int(profile["shadowkv_outlier_chunk"]) * chunk_size
            + int(profile["shadowkv_aligned_local_tokens"])
        )
        freekv_tokens = (
            sparse_budget
            + int(profile["freekv_sink"])
            + int(profile["freekv_recent"])
        )
        recorded = profile["sparse_initial_working_set_tokens"]
        expected = {
            "ShadowKV_CPU": shadow_tokens,
            "FreeKV_CPU": freekv_tokens,
            "StrideKV": shadow_tokens,
        }
        if recorded != expected:
            raise ValueError(
                f"{length_name} recorded sparse working set {recorded} != {expected}"
            )
        if max(expected.values()) - min(expected.values()) > 512:
            raise ValueError(f"{length_name} sparse KV working sets differ by >512 tokens")
        if generated_tokens < 1:
            raise ValueError("generated_tokens must be positive")
        page_size = int(config["methods"]["FreeKV_CPU"]["page_size"])
        for key in ("sparse_budget", "freekv_sink", "freekv_recent"):
            if int(profile[key]) % page_size:
                raise ValueError(f"{length_name} {key} must be divisible by page_size")

    for model, profile in config["models"].items():
        if model not in MODEL_SPECS:
            raise ValueError(f"Unknown model profile {model}")
        for length_name in config["lengths"]:
            if int(profile["cpu_batch_size"][length_name]) < 1:
                raise ValueError(f"{model}/{length_name} has invalid CPU batch size")


def validate_accuracy_alignment(
    throughput_config: dict[str, Any], accuracy_path: Path = ACCURACY_CONFIG
) -> None:
    accuracy = _read_json(accuracy_path)
    profile = throughput_config["lengths"]["128k"]
    freekv = accuracy["methods"]["FreeKV_CPU"]
    shadow = accuracy["methods"]["ShadowKV_CPU"]
    pairs = {
        "FreeKV budget": (profile["sparse_budget"], freekv["budget"]),
        "FreeKV sink": (profile["freekv_sink"], freekv["sink"]),
        "FreeKV recent": (profile["freekv_recent"], freekv["recent"]),
        "ShadowKV sparse_budget": (
            profile["sparse_budget"], shadow["sparse_budget"]
        ),
        "ShadowKV outlier_chunk": (
            profile["shadowkv_outlier_chunk"], shadow["outlier_chunk"]
        ),
    }
    for name, (throughput_value, accuracy_value) in pairs.items():
        if throughput_value != accuracy_value:
            raise ValueError(
                f"128K accuracy alignment failed for {name}: "
                f"{throughput_value} != {accuracy_value}"
            )
    for key in ("rank", "chunk_size"):
        if throughput_config["methods"]["ShadowKV_CPU"][key] != shadow[key]:
            raise ValueError(f"128K accuracy alignment failed for ShadowKV {key}")


def _base_args(
    config: dict[str, Any],
    model: str,
    length_name: str,
    batch_size: int,
    output_root: Path,
) -> list[str]:
    shared = config["shared"]
    model_profile = config["models"][model]
    length_profile = config["lengths"][length_name]
    return [
        sys.executable,
        "-m",
        "benchmarks.throughput",
        "--model",
        model,
        "--model-path",
        model_profile["model_path"],
        "--prompt-length",
        str(length_profile["prompt_length"]),
        "--batch-size",
        str(batch_size),
        "--gen-len",
        str(shared["generated_tokens"]),
        "--temperature",
        str(shared["temperature"]),
        "--dataset",
        shared["dataset"],
        "--data-root",
        shared["data_root"],
        "--seed",
        str(shared["seed"]),
        "--output-root",
        str(output_root),
    ]


def build_method_runs(
    config: dict[str, Any],
    *,
    model: str,
    length_name: str,
    s: int,
    run_root: Path,
) -> list[MethodRun]:
    if model not in config["models"]:
        supported = ", ".join(config["models"])
        raise ValueError(f"Unsupported model {model!r}; use one of {supported}")
    length_name = resolve_length(length_name)
    if s < 1:
        raise ValueError("S must be >= 1")

    model_profile = config["models"][model]
    length_profile = config["lengths"][length_name]
    prompt_length = int(length_profile["prompt_length"])
    generated_tokens = int(config["shared"]["generated_tokens"])
    cpu_batch_size = int(model_profile["cpu_batch_size"][length_name])
    sparse_working_sets = length_profile["sparse_initial_working_set_tokens"]
    runs: list[MethodRun] = []

    for logical_method in config["method_order"]:
        method_profile = config["methods"][logical_method]
        backend_method = method_profile["backend_method"]
        slug = logical_method.lower()
        output_root = run_root / slug
        batch_size = 1 if logical_method == "FullAttention" else cpu_batch_size
        command = _base_args(
            config, model, length_name, batch_size, output_root
        )
        command.extend(("--method", backend_method))

        if logical_method == "FullAttention":
            command.extend(
                (
                    "--budget", str(prompt_length),
                    "--corr", "0.8",
                    "--sink", "0",
                    "--recent", "0",
                    "--page-size", str(prompt_length),
                    "--skip-layers", str(model_profile["num_layers"]),
                )
            )
            initial_tokens = prompt_length
            end_tokens = prompt_length + generated_tokens
            filename = f"FreeKV_GPU_corr0.8_{prompt_length}.json"
        elif logical_method == "FreeKV_CPU":
            command.extend(
                (
                    "--budget", str(length_profile["sparse_budget"]),
                    "--corr", str(method_profile["corr"]),
                    "--sink", str(length_profile["freekv_sink"]),
                    "--recent", str(length_profile["freekv_recent"]),
                    "--page-size", str(method_profile["page_size"]),
                    "--page-rep", method_profile["page_rep"],
                    "--gqa-policy", method_profile["gqa_policy"],
                    "--score-impl", method_profile["score_impl"],
                    "--spec-ret-steps", str(method_profile["spec_ret_steps"]),
                    "--corr-group", method_profile["corr_group"],
                    "--skip-layers", str(method_profile["skip_layers"]),
                    "--recall-impl", method_profile["recall_impl"],
                    "--cpu-layout", method_profile["cpu_layout"],
                    "--thread-pool-size", str(method_profile["thread_pool_size"]),
                    "--n-recall-streams", str(method_profile["n_recall_streams"]),
                    "--gpu-pool-gib",
                    str(model_profile["freekv_gpu_pool_gib"][length_name]),
                    "--cpu-pool-gib",
                    str(model_profile["freekv_cpu_pool_gib"][length_name]),
                    "--workspace-mib", str(method_profile["workspace_mib"]),
                )
            )
            initial_tokens = int(sparse_working_sets[logical_method])
            end_tokens = initial_tokens
            filename = f"FreeKV_CPU_corr{method_profile['corr']:g}_{prompt_length}.json"
        else:
            command.extend(
                (
                    "--sparse-budget", str(length_profile["sparse_budget"]),
                    "--rank", str(method_profile["rank"]),
                    "--chunk-size", str(method_profile["chunk_size"]),
                )
            )
            if logical_method == "StrideKV":
                command.extend(("--s", str(s)))
                filename = f"StrideKV_s{s}_{prompt_length}.json"
            else:
                filename = f"ShadowKV_CPU_{prompt_length}.json"
            initial_tokens = int(sparse_working_sets[logical_method])
            end_tokens = initial_tokens + generated_tokens

        result_path = output_root / model / filename
        runs.append(
            MethodRun(
                logical_method=logical_method,
                backend_method=backend_method,
                batch_size=batch_size,
                initial_kv_tokens=initial_tokens,
                end_kv_tokens=end_tokens,
                output_root=output_root,
                result_path=result_path,
                command=tuple(command),
            )
        )
    return runs


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    temporary.replace(path)


def _write_summary(run_root: Path, rows: list[dict[str, Any]]) -> None:
    _write_json(run_root / "summary.json", rows)
    fields = (
        "logical_method",
        "backend_method",
        "status",
        "batch_size",
        "initial_kv_tokens",
        "end_kv_tokens",
        "throughput_tokens_per_second",
        "result_path",
    )
    temporary = run_root / "summary.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})
    temporary.replace(run_root / "summary.csv")


def _load_result_row(run: MethodRun, status: str) -> dict[str, Any]:
    payload = _read_json(run.result_path) if run.result_path.exists() else {}
    return {
        "logical_method": run.logical_method,
        "backend_method": run.backend_method,
        "status": status,
        "batch_size": run.batch_size,
        "initial_kv_tokens": run.initial_kv_tokens,
        "end_kv_tokens": run.end_kv_tokens,
        "throughput_tokens_per_second": payload.get("throughput_tokens_per_second"),
        "result_path": str(run.result_path),
    }


def _run_one(
    run: MethodRun,
    *,
    gpu: int,
    cpu_affinity: str | None,
) -> None:
    run.output_root.mkdir(parents=True, exist_ok=True)
    command = list(run.command)
    if cpu_affinity and shutil.which("taskset"):
        command = ["taskset", "-c", cpu_affinity, *command]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["PYTHONUNBUFFERED"] = "1"
    log_path = run.output_root.parent / "logs" / f"{run.logical_method}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {run.logical_method} (B={run.batch_size}) ===", flush=True)
    print(" ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)
    if not run.result_path.is_file():
        raise RuntimeError(
            f"{run.logical_method} exited successfully but did not create {run.result_path}"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run Full Attention, ShadowKV_CPU, FreeKV_CPU, and StrideKV"
    )
    parser.add_argument("--model", required=True, choices=tuple(MODEL_SPECS))
    parser.add_argument("--length", required=True, help="60k, 128k, or 256k")
    parser.add_argument("--s", required=True, type=int, help="StrideKV refresh interval")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--output-root", type=Path, default=Path("results/throughput_matrix")
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--cpu-affinity",
        help="Optional CPU list passed to taskset -c (overrides config cpu_affinity)",
    )
    parser.add_argument("--no-affinity", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    length_name = resolve_length(args.length)
    if args.s < 1:
        raise ValueError("S must be >= 1")
    config = load_config(args.config)
    validate_accuracy_alignment(config)
    run_root = args.output_root / args.model / length_name / f"s{args.s}"
    runs = build_method_runs(
        config,
        model=args.model,
        length_name=length_name,
        s=args.s,
        run_root=run_root,
    )

    resolved = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "length": length_name,
        "s": args.s,
        "gpu": args.gpu,
        "config_path": str(args.config.resolve()),
        "config_sha256": _sha256(args.config),
        "accuracy_config_path": str(ACCURACY_CONFIG.resolve()),
        "accuracy_config_sha256": _sha256(ACCURACY_CONFIG),
        "runs": [
            {
                **asdict(run),
                "output_root": str(run.output_root),
                "result_path": str(run.result_path),
                "command": list(run.command),
            }
            for run in runs
        ],
    }
    if args.dry_run:
        print(json.dumps(resolved, indent=2, ensure_ascii=False, default=str))
        return 0

    model_path = ROOT / config["models"][args.model]["model_path"]
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")
    dataset_dir = MODEL_SPECS[args.model].dataset_dir
    dataset_path = (
        ROOT
        / config["shared"]["data_root"]
        / dataset_dir
        / str(config["shared"]["source_length"])
        / "niah_multikey_2"
        / "validation.jsonl"
    )
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset does not exist: {dataset_path}")
    with dataset_path.open(encoding="utf-8") as stream:
        sample_count = sum(1 for _ in stream)
    required_samples = max(run.batch_size for run in runs)
    if sample_count < required_samples:
        raise ValueError(
            f"{dataset_path} has {sample_count} samples; {required_samples} required"
        )
    resolved["dataset_path"] = str(dataset_path)
    resolved["dataset_samples"] = sample_count
    _write_json(run_root / "run_config.json", resolved)

    rows: list[dict[str, Any]] = []
    cpu_affinity = (
        None
        if args.no_affinity
        else (args.cpu_affinity if args.cpu_affinity is not None else config["shared"].get("cpu_affinity"))
    )
    for run in runs:
        if args.resume and run.result_path.is_file():
            print(f"Resume: keep completed {run.logical_method}: {run.result_path}")
            rows.append(_load_result_row(run, "resumed"))
            _write_summary(run_root, rows)
            continue
        try:
            _run_one(run, gpu=args.gpu, cpu_affinity=cpu_affinity)
        except Exception:
            rows.append(_load_result_row(run, "failed"))
            _write_summary(run_root, rows)
            raise
        rows.append(_load_result_row(run, "completed"))
        _write_summary(run_root, rows)
        # Let the CUDA driver and pinned allocator finish deferred cleanup
        # before the next isolated backend process starts.
        time.sleep(3)

    print(f"Completed four-method suite: {run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
