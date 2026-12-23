import argparse
import gc
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from benchmarks.common import (
    add_model_and_method_args,
    build_freekv_config,
    ensure_output_dir,
    method_kwargs,
    resolve_budget,
    resolve_run,
    run_name,
    seed_everything,
)
from models.methods import CacheLocation


ROOT = Path(__file__).resolve().parents[1]


def dataset_length_for_prompt(prompt_length: int) -> int:
    """Return a RULER artifact long enough for an exact prompt slice."""
    if prompt_length not in (61440, 124928, 249856):
        raise ValueError(f"Unsupported throughput prompt length: {prompt_length}")
    return 262144


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ShadowKV-style decode throughput")
    add_model_and_method_args(parser)
    parser.add_argument(
        "--prompt-length", type=int, default=124928, choices=(61440, 124928, 249856)
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gen-len", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--dataset", default="ruler/qa_2")
    parser.add_argument("--dataset-length", type=int, help="Source artifact length; must contain the exact token slice")
    parser.add_argument("--data-root", type=Path, default=Path("data/ruler/data"))
    parser.add_argument("--output-root", type=Path, default=Path("results/throughput"))
    parser.add_argument(
        "--cpu-pool-allocator",
        choices=("torch", "exact"),
        default="torch",
        help="Host pinned-memory allocator for FreeKV_CPU ('exact' avoids power-of-two rounding)",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    method, model_spec, model_path = resolve_run(args)
    seed_everything(args.seed)

    with (ROOT / "configs" / "throughput.yaml").open(encoding="utf-8") as stream:
        configs = yaml.safe_load(stream)
    length_config = configs[model_spec.key][args.prompt_length]
    shared_budget = length_config["sparse_budget"]
    sparse_budget = resolve_budget(args, method, shared_budget)
    freekv_config = build_freekv_config(args, method, sparse_budget)
    default_batch = (
        1
        if method.cache_location is CacheLocation.GPU or method.name == "FreeKV_CPU"
        else length_config["cpu_batch_size"]
    )
    batch_size = args.batch_size or default_batch
    if method.cache_location is CacheLocation.GPU and batch_size != 1:
        raise ValueError(f"{method.name} requires --batch-size 1")

    from contextlib import nullcontext
    from data.dataset import Dataset
    from models import choose_model_class

    if args.cpu_pool_allocator == "exact":
        if method.name != "FreeKV_CPU":
            raise ValueError("--cpu-pool-allocator exact is only supported for FreeKV_CPU")
        from freekv.pinned_pool import install_exact_mapped_pools
        pool_ctx = install_exact_mapped_pools()
    else:
        pool_ctx = nullcontext()

    model_class = choose_model_class(model_spec.key)
    with pool_ctx:
        llm = model_class(
            model_name=model_path,
            model_key=model_spec.key,
            device="cuda:0",
            batch_size=batch_size,
            max_length=args.prompt_length + args.gen_len + 8,
            method=method.name,
            sparse_budget=sparse_budget,
            rank=args.rank,
            chunk_size=args.chunk_size,
            minference=args.minference,
            freekv_config=freekv_config,
            **method_kwargs(method),
        )
    # RULER generation lengths are upper bounds, so their tokenized prompts can
    # be slightly shorter than the profile name. The canonical 262144 artifact
    # is long enough for every supported exact-length throughput slice.
    dataset_length = args.dataset_length or (
        (65536 if args.prompt_length == 61440 else 131072)
        if model_spec.family == "qwen2" else dataset_length_for_prompt(args.prompt_length)
    )
    if dataset_length < args.prompt_length:
        raise ValueError("Dataset artifact is shorter than the requested prompt")
    dataset = Dataset(
        args.dataset,
        llm.tokenizer,
        dataset_length,
        batch_size,
        model_spec.key,
        data_root=args.data_root,
    )
    input_ids = dataset.batch(range(batch_size), max_length=args.prompt_length)
    if input_ids.shape[-1] != args.prompt_length:
        raise ValueError(
            f"Dataset prompt has {input_ids.shape[-1]} tokens; "
            f"{args.prompt_length} are required"
        )

    _, throughput = llm.batch_generate(
        input_ids.to(llm.device),
        gen_len=args.gen_len,
        benchmark=True,
        temperature=args.temperature,
    )
    correction_stats = getattr(llm.kv_cache, "correction_stats", None)
    result = {
        "model": model_spec.key,
        "model_path": model_path,
        "method": method.name,
        "s": method_kwargs(method).get("s"),
        "corr": method_kwargs(method).get("corr"),
        "prompt_length": args.prompt_length,
        "batch_size": batch_size,
        "generated_tokens": args.gen_len,
        "timed_decode_steps": args.gen_len,
        "returned_token_limit": args.gen_len + 1,
        "generation": {
            "temperature": args.temperature,
            "top_k": 50,
            "top_p": -1,
            "seed": args.seed,
        },
        "budget": sparse_budget if method.name.startswith("FreeKV") else None,
        "sparse_budget": (
            None if method.name.startswith("FreeKV") else sparse_budget
        ),
        "rank": args.rank if not method.name.startswith("FreeKV") else None,
        "chunk_size": args.chunk_size if not method.name.startswith("FreeKV") else None,
        "minference": args.minference,
        "dataset": args.dataset,
        "dataset_length": dataset_length,
        "data_root": str(args.data_root.expanduser().resolve()),
        "freekv": asdict(freekv_config) if freekv_config is not None else None,
        "backend_stats": correction_stats() if correction_stats is not None else None,
        "throughput_tokens_per_second": throughput,
        "seed": args.seed,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(llm.device),
        "command": [sys.executable, "-m", "benchmarks.throughput", *sys.argv[1:]],
    }
    if hasattr(llm, "adapter_identity"):
        result["adapter_identity"] = llm.adapter_identity
    if hasattr(llm.kv_cache, "selection_identity"):
        result["selection_identity"] = llm.kv_cache.selection_identity()
    output_dir = ensure_output_dir(args.output_root / model_spec.key)
    output = output_dir / f"{run_name(method)}_{args.prompt_length}.json"
    with output.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
