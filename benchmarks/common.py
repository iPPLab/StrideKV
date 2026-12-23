import argparse
import datetime
import os
import random
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from models.methods import MethodConfig, SelectionPolicy, method_names, resolve_method
from models.registry import resolve_model_path


@dataclass(frozen=True)
class DistConfig:
    is_distributed: bool
    rank: int
    world_size: int
    device: str
    master_process: bool


def init_distributed() -> DistConfig:
    rank = int(os.environ.get("RANK", -1))
    if rank < 0:
        torch.cuda.set_device(0)
        return DistConfig(False, 0, 1, "cuda:0", True)

    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])
    device_count = torch.cuda.device_count()
    if device_count < 1:
        raise RuntimeError("Accuracy evaluation requires at least one CUDA device")

    device_index = local_rank % device_count
    torch.cuda.set_device(device_index)
    # Gloo permits multiple evaluator processes to share one GPU. The accuracy
    # runner only gathers small Python result objects, so no CUDA collective is
    # needed when processes outnumber devices.
    backend = "gloo" if world_size > device_count else "nccl"
    dist.init_process_group(
        backend=backend, timeout=datetime.timedelta(minutes=90)
    )
    return DistConfig(True, rank, world_size, f"cuda:{device_index}", rank == 0)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def comma_list(value: str):
    return tuple(item.strip() for item in value.split(",") if item.strip())


def add_model_and_method_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="gradient_llama3")
    parser.add_argument(
        "--model-path",
        help="Local model directory. Defaults to the registry Hugging Face id.",
    )
    parser.add_argument(
        "--method",
        default="StrideKV",
        help=f"Method name: {', '.join(method_names())}",
    )
    parser.add_argument(
        "--s",
        "--stride-s",
        dest="s",
        type=int,
        help="Stride interval, LServe reuse interval, or RefreshKV query-check interval",
    )
    parser.add_argument(
        "--corr", type=float, help="Query-similarity threshold for adaptive/TokenSelect/RefreshKV policies"
    )
    parser.add_argument("--sink", type=int, help="FreeKV sink tokens")
    parser.add_argument("--recent", type=int, help="FreeKV recent tokens")
    parser.add_argument("--page-size", type=int, help="FreeKV retrieval page size")
    parser.add_argument(
        "--page-rep", choices=("quest", "arkv"), help="FreeKV page representation"
    )
    parser.add_argument(
        "--gqa-policy",
        choices=("maxQ", "avgQ", "maxS", "avgS", "maxSM", "avgSM"),
        help="FreeKV grouped-query score aggregation",
    )
    parser.add_argument(
        "--score-impl",
        choices=("python", "cuda"),
        help="FreeKV page scorer (cuda implements the upstream avgS scorer)",
    )
    parser.add_argument(
        "--spec-ret-steps", type=int, help="FreeKV lagged-query ring slots"
    )
    parser.add_argument(
        "--corr-group", choices=("max", "avg"), help="FreeKV correction aggregation"
    )
    parser.add_argument("--skip-layers", type=int, help="Initial full-attention layers")
    parser.add_argument(
        "--recall-impl",
        choices=("arkvale", "torch_cpy", "cuda_cpy", "zero_copy"),
        help="FreeKV_CPU recall implementation",
    )
    parser.add_argument(
        "--cpu-layout", choices=("NHD", "HND"), help="FreeKV_CPU backing layout"
    )
    parser.add_argument("--thread-pool-size", type=int, help="FreeKV_CPU recall threads")
    parser.add_argument("--n-recall-streams", type=int, help="FreeKV_CPU CUDA streams")
    parser.add_argument("--gpu-pool-gib", type=float, help="FreeKV_CPU GPU page pool GiB")
    parser.add_argument("--cpu-pool-gib", type=float, help="FreeKV_CPU pinned pool GiB")
    parser.add_argument(
        "--workspace-mib", type=float, help="FreeKV_CPU FlashInfer workspace MiB"
    )
    parser.add_argument(
        "--no-spec-ret",
        action="store_true",
        help="Use the current query for FreeKV_CPU retrieval",
    )
    parser.add_argument(
        "--budget", type=int, help="FreeKV dynamically selected KV tokens"
    )
    parser.add_argument("--sparse-budget", type=int)
    parser.add_argument("--rank", type=int, default=160)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--minference", action="store_true")


def resolve_run(args) -> tuple[MethodConfig, object, str]:
    if args.chunk_size < 1:
        raise ValueError("chunk-size must be positive")
    if args.rank < 1:
        raise ValueError("rank must be positive")
    method = resolve_method(args.method, s=args.s, corr=args.corr)
    freekv_common = (
        "sink",
        "recent",
        "page_size",
        "skip_layers",
        "page_rep",
        "gqa_policy",
        "score_impl",
        "spec_ret_steps",
        "corr_group",
    )
    freekv_gpu = ()
    freekv_cpu = (
        "recall_impl",
        "cpu_layout",
        "thread_pool_size",
        "n_recall_streams",
        "gpu_pool_gib",
        "cpu_pool_gib",
        "workspace_mib",
    )
    if not method.name.startswith("FreeKV"):
        if args.budget is not None:
            raise ValueError(f"--budget is only valid for FreeKV, not {method.name}")
        if args.sparse_budget is not None:
            if args.sparse_budget < 1:
                raise ValueError("sparse-budget must be positive")
            if args.sparse_budget % args.chunk_size:
                raise ValueError("sparse-budget must be divisible by chunk-size")
        invalid = [
            name
            for name in freekv_common + freekv_gpu + freekv_cpu
            if getattr(args, name) is not None
        ]
        if args.no_spec_ret:
            invalid.append("no_spec_ret")
        if invalid:
            raise ValueError(
                f"FreeKV-only arguments are invalid for {method.name}: "
                + ", ".join(invalid)
            )
    elif method.name == "FreeKV_GPU":
        invalid = [name for name in freekv_cpu if getattr(args, name) is not None]
        if args.no_spec_ret:
            invalid.append("no_spec_ret")
        if invalid:
            raise ValueError(
                "FreeKV_CPU-only arguments are invalid for FreeKV_GPU: "
                + ", ".join(invalid)
            )
    else:
        invalid = [name for name in freekv_gpu if getattr(args, name) is not None]
        if invalid:
            raise ValueError(
                "FreeKV_GPU-only arguments are invalid for FreeKV_CPU: "
                + ", ".join(invalid)
            )
    if method.name.startswith("FreeKV"):
        if args.budget is not None and args.sparse_budget is not None:
            raise ValueError("FreeKV accepts only one of --budget and --sparse-budget")
        budget = args.budget if args.budget is not None else args.sparse_budget
        page_size = 32 if args.page_size is None else args.page_size
        if page_size < 1:
            raise ValueError("FreeKV page-size must be positive")
        if budget is not None:
            if budget < 1:
                raise ValueError("FreeKV budget must be positive")
            if budget % page_size:
                raise ValueError("FreeKV budget must be divisible by page-size")
    model_spec, model_path = resolve_model_path(args.model, args.model_path)
    return method, model_spec, model_path


def method_kwargs(method: MethodConfig):
    kwargs = {}
    if method.selection_policy in (SelectionPolicy.STRIDE, SelectionPolicy.LSERVE, SelectionPolicy.REFRESHKV):
        kwargs["s"] = method.s
    if method.selection_policy in (SelectionPolicy.ADAPTIVE, SelectionPolicy.TOKENSELECT, SelectionPolicy.REFRESHKV):
        kwargs["corr"] = method.corr
    return kwargs


def default_sparse_budget(method: MethodConfig, shared_budget: int = 2048) -> int:
    # FreeKV budget is normalized to dynamically selected middle-region tokens
    # for both GPU and CPU backends.
    return shared_budget


def resolve_budget(args, method: MethodConfig, shared_budget: int = 2048) -> int:
    if method.name.startswith("FreeKV") and args.budget is not None:
        return args.budget
    if args.sparse_budget is not None:
        return args.sparse_budget
    return default_sparse_budget(method, shared_budget)


def build_freekv_config(args, method: MethodConfig, budget: int):
    if not method.name.startswith("FreeKV"):
        return None
    from freekv.config import FreeKVConfig, GIB

    if method.name == "FreeKV_GPU":
        config = FreeKVConfig.gpu_defaults(budget=budget, corr=method.corr)
    else:
        config = FreeKVConfig.cpu_defaults(budget=budget, corr=method.corr)
    overrides = {
        "sink": args.sink,
        "recent": args.recent,
        "page_size": args.page_size,
        "page_rep": args.page_rep,
        "gqa_policy": args.gqa_policy,
        "score_impl": args.score_impl,
        "spec_ret_steps": args.spec_ret_steps,
        "corr_group": args.corr_group,
        "skip_layers": args.skip_layers,
        "recall_impl": args.recall_impl,
        "cpu_layout": args.cpu_layout,
        "thread_pool_size": args.thread_pool_size,
        "n_recall_streams": args.n_recall_streams,
        "gpu_pool_bytes": None if args.gpu_pool_gib is None else int(args.gpu_pool_gib * GIB),
        "cpu_pool_bytes": None if args.cpu_pool_gib is None else int(args.cpu_pool_gib * GIB),
        "workspace_bytes": (
            None if args.workspace_mib is None else int(args.workspace_mib * (1 << 20))
        ),
    }
    if method.name == "FreeKV_CPU" and args.no_spec_ret:
        overrides["spec_ret"] = False
    return replace(config, **{key: value for key, value in overrides.items() if value is not None})


def run_name(method: MethodConfig) -> str:
    if method.selection_policy is SelectionPolicy.LSERVE:
        return f"{method.name}_interval{method.s}"
    if method.selection_policy is SelectionPolicy.TOKENSELECT:
        return f"{method.name}_corr{method.corr:g}"
    if method.selection_policy is SelectionPolicy.REFRESHKV:
        return f"{method.name}_check{method.s}_corr{method.corr:g}"
    if method.name == "StrideKV":
        return f"{method.name}_s{method.s}"
    if method.name.startswith("FreeKV"):
        return f"{method.name}_corr{method.corr:g}"
    return method.name


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
