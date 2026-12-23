import argparse
import gc
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from benchmarks.common import (
    add_model_and_method_args,
    build_freekv_config,
    comma_list,
    ensure_output_dir,
    init_distributed,
    method_kwargs,
    resolve_budget,
    resolve_run,
    run_name,
    seed_everything,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="RULER accuracy evaluation")
    add_model_and_method_args(parser)
    parser.add_argument(
        "--datasets", type=comma_list, default=("ruler/niah_single_1",)
    )
    parser.add_argument("--num-samples", type=int, default=-1)
    parser.add_argument("--datalen", type=int, default=131072)
    parser.add_argument("--data-root", type=Path, default=Path("data/ruler/data"))
    parser.add_argument("--output-root", type=Path, default=Path("results/accuracy"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume compatible per-rank result files instead of overwriting them",
    )
    return parser.parse_args(argv)


def validate_resume_config(path: Path, current: dict) -> None:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as stream:
        previous = json.load(stream)
    identity_keys = (
        "model",
        "model_path",
        "method",
        "method_config",
        "datalen",
        "max_length",
        "datasets",
        "data_root",
        "num_samples",
        "budget",
        "sparse_budget",
        "rank",
        "chunk_size",
        "minference",
        "freekv",
        "generation",
        "world_size",
    )
    mismatches = [key for key in identity_keys if previous.get(key) != current.get(key)]
    if mismatches:
        raise ValueError(
            f"Cannot resume {path}: incompatible fields: {', '.join(mismatches)}"
        )


def main(argv=None):
    args = parse_args(argv)
    method, model_spec, model_path = resolve_run(args)
    dist_config = init_distributed()
    seed_everything(args.seed + dist_config.rank)

    from benchmarks.evaluator import Evaluator
    from data.dataset import Dataset
    from models import choose_model_class

    model_class = choose_model_class(model_spec.key)
    sparse_budget = resolve_budget(args, method)
    freekv_config = build_freekv_config(args, method, sparse_budget)
    llm = model_class(
        model_name=model_path,
        model_key=model_spec.key,
        batch_size=1,
        device=dist_config.device,
        max_length=args.datalen + 2048,
        method=method.name,
        dtype=torch.bfloat16,
        sparse_budget=sparse_budget,
        rank=args.rank,
        chunk_size=args.chunk_size,
        minference=args.minference,
        freekv_config=freekv_config,
        **method_kwargs(method),
    )
    if dist_config.master_process:
        llm.print_kv_stats()

    evaluator = Evaluator(dist_config, resume=args.resume)
    result_dir = ensure_output_dir(
        args.output_root / model_spec.key / run_name(method) / str(args.datalen)
    )
    run_config = {
        "model": model_spec.key,
        "model_path": model_path,
        "method": method.name,
        "method_config": {
            "cache_location": method.cache_location.value,
            "selection_policy": method.selection_policy.value,
            "s": method_kwargs(method).get("s"),
            "corr": method_kwargs(method).get("corr"),
        },
        "datalen": args.datalen,
        "max_length": args.datalen + 2048,
        "datasets": list(args.datasets),
        "data_root": str(args.data_root.expanduser().resolve()),
        "num_samples": args.num_samples,
        "budget": sparse_budget if method.name.startswith("FreeKV") else None,
        "sparse_budget": (
            None if method.name.startswith("FreeKV") else sparse_budget
        ),
        "rank": args.rank if not method.name.startswith("FreeKV") else None,
        "chunk_size": args.chunk_size if not method.name.startswith("FreeKV") else None,
        "minference": args.minference,
        "freekv": asdict(freekv_config) if freekv_config is not None else None,
        "generation": {
            "temperature": 0.0,
            "top_k": 50,
            "top_p": 1.0,
            "seed": args.seed,
        },
        "world_size": dist_config.world_size,
        "resume": args.resume,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(dist_config.device),
        "command": [sys.executable, "-m", "benchmarks.accuracy", *sys.argv[1:]],
    }
    if hasattr(llm, "adapter_identity"):
        run_config["adapter_identity"] = llm.adapter_identity
    if method.name in ("ShadowKV_CPU_Lserve", "ShadowKV_CPU_TokenSelect", "ShadowKV_CPU_RefreshKV"):
        run_config["selection_identity"] = llm.kv_cache.selection_identity()
    if dist_config.master_process:
        config_path = result_dir / "run_config.json"
        if args.resume:
            validate_resume_config(config_path, run_config)
        with config_path.open("w", encoding="utf-8") as stream:
            json.dump(run_config, stream, indent=2)
            stream.write("\n")
    for dataset_name in args.datasets:
        dataset = Dataset(
            dataset_name,
            llm.tokenizer,
            args.datalen,
            args.num_samples,
            model_spec.key,
            dist_config.rank,
            dist_config.world_size,
            args.data_root,
        )
        task = dataset_name.split("/", 1)[1]
        evaluator.test(llm, dataset, result_dir / f"{task}.jsonl", run_name(method))
    evaluator.summarize(result_dir / "summary.csv")

    correction_stats = getattr(llm.kv_cache, "correction_stats", None)
    if correction_stats is not None:
        stats_path = result_dir / f"backend_stats.rank{dist_config.rank}.json"
        with stats_path.open("w", encoding="utf-8") as stream:
            json.dump(correction_stats(), stream, indent=2)
            stream.write("\n")

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
