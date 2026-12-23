"""Paired shared-prefix and free-running greedy fidelity study on QA2 (Table 9).

Starting from the exact same prefill KV cache for each physical batch of four
requests, this runner evaluates:
  1. Shared-prefix top-1 agreement (teacher-forced by ShadowKV s=1).
  2. Free-running greedy trajectories for ShadowKV (s=1) and StrideKV (s=2),
     where each method feeds back its own predicted tokens and stops at its own
     EOS token, up to 58 decode steps.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import traceback

from benchmarks import free_running_protocol as p

PREFILL_TENSORS = (
    "v_cache_cpu",
    "U",
    "SV",
    "k_landmark",
    "k_landmark_idx",
    "k_cache_buffer",
    "v_cache_buffer",
    "position_ids",
    "selected_chunk_idx",
)
PREFILL_SCALARS = (
    "kv_offset",
    "prefill",
    "gen_offset",
    "decode_tokens_seen",
    "prefilled_batch",
    "prefill_local",
    "sparse_start",
    "sparse_end",
    "chunks",
    "generation_capacity",
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gradient_llama3")
    parser.add_argument("--model-path", default="weights/Llama-3-8B-Instruct-Gradient-1048k")
    parser.add_argument("--data-root", type=Path, default=Path("data/ruler/data"))
    parser.add_argument("--task", default="qa_2")
    parser.add_argument("--source-length", type=int, default=p.SOURCE_LENGTH)
    parser.add_argument("--context-length", type=int, default=p.CONTEXT_LENGTH)
    parser.add_argument("--num-samples", type=int, default=p.POPULATION)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--steps", type=int, default=p.STEPS)
    parser.add_argument("--budget", type=int, default=p.BUDGET)
    parser.add_argument("--rank", type=int, default=p.RANK)
    parser.add_argument("--chunk-size", type=int, default=p.CHUNK_SIZE)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=p.SEED)
    parser.add_argument(
        "--smoke-first-group",
        action="store_true",
        help="Run only group 0 with extra invariance checks",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args(argv)


def copy_prefill(cache, method, torch, stride=2):
    """Deep-copy production cache state so each decode arm has isolated tensors."""
    from models.kv_cache import ShadowKVCache_CPU
    from models.methods import resolve_method

    if type(cache) is not ShadowKVCache_CPU or cache.decode_tokens_seen != 0:
        raise RuntimeError("Expected untouched sparse CPU prefill state")
    target = copy.copy(cache)
    for key, value in vars(cache).items():
        if key in ("_selector", "config"):
            continue
        if key == "copy_stream":
            setattr(target, key, torch.cuda.Stream(device=cache.device))
        elif torch.is_tensor(value):
            if value.device.type == "cpu" and value.is_pinned():
                cloned = torch.empty(value.shape, dtype=value.dtype, device="cpu", pin_memory=True)
                cloned.copy_(value)
            else:
                cloned = value.clone()
            if value.numel() and cloned.data_ptr() == value.data_ptr():
                raise RuntimeError(f"Cache tensor is aliased: {key}")
            if cloned.device != value.device or cloned.is_pinned() != value.is_pinned():
                raise RuntimeError(f"Cache storage class changed: {key}")
            setattr(target, key, cloned)
        elif isinstance(value, (list, dict, set)):
            setattr(target, key, copy.deepcopy(value))
        elif value is not None and not isinstance(value, (str, int, float, bool, torch.dtype, torch.device)):
            if key != "method_config":
                raise RuntimeError(f"Unclassified state on cache: {key}")
    target._init_selection_policy(
        resolve_method(method, **({"s": stride} if method == "StrideKV" else {}))
    )
    if (
        target._selector is cache._selector
        or target.copy_stream == cache.copy_stream
        or not target.v_cache_cpu.is_pinned()
        or target.v_cache_cpu.device.type != "cpu"
    ):
        raise RuntimeError("Copied cache failed selector/stream/pinned CPU V isolation")
    return target


def prefill_fingerprint(cache, torch):
    """Hash the complete prefill state once per physical group."""
    header = {name: getattr(cache, name) for name in PREFILL_SCALARS}
    value = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
    for name in PREFILL_TENSORS:
        tensor = getattr(cache, name)
        value.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        for layer in tensor:
            cpu = layer.detach().contiguous().view(torch.uint8).cpu()
            value.update(memoryview(cpu.numpy()))
    return value.hexdigest()


def bind(model, cache):
    model.kv_cache = cache
    model.method_config = cache.method_config
    model.attn_mode = cache.method_config.name


def step_logits(model, inputs, torch):
    tokens = torch.tensor(inputs, dtype=torch.long, device=model.device).view(p.BATCH_SIZE, 1)
    logits = model.inference(tokens, model.get_ctx(tokens))[:, -1]
    if logits.shape[0] != p.BATCH_SIZE or not torch.isfinite(logits).all().item():
        raise RuntimeError("Malformed or non-finite physical-B4 decode logits")
    return logits


def assert_selector(cache, physical_steps, stride):
    checks, refreshes = cache._selector.checks, cache._selector.refreshes
    expected_checks = physical_steps * cache.num_layers
    expected_refreshes = ((physical_steps + stride - 1) // stride) * cache.num_layers
    if (checks, refreshes, cache.decode_tokens_seen) != (expected_checks, expected_refreshes, physical_steps):
        raise RuntimeError(f"Invalid s={stride} decode clock: checks={checks}, refreshes={refreshes}")
    return {"steps": physical_steps, "checks": checks, "refreshes": refreshes}


def run_branch(model, prefill, method, operation, torch, stride=2, first_logits=None):
    cache = copy_prefill(prefill, method, torch, stride=stride)
    bind(model, cache)
    step_count = 0

    def predict(inputs, tick):
        nonlocal step_count
        if tick != step_count or cache.decode_tokens_seen != tick:
            raise RuntimeError("Branch decode step or state is out of order")
        logits = step_logits(model, inputs, torch)
        if first_logits is not None and tick == 0:
            first_logits.append(logits.cpu())
        step_count += 1
        return logits.argmax(-1).tolist()

    effective_stride = 1 if method == "ShadowKV_CPU" else stride
    try:
        payload = operation(predict)
        return payload, assert_selector(cache, step_count, effective_stride)
    finally:
        model.synchronize()
        bind(model, prefill)


def check_retired_lane(model, prefill, seed, eos_ids, torch, stride=2):
    """Verify a retired EOS lane cannot perturb live lanes' logits or chunk selections."""
    stop = min(eos_ids)
    alternate = next(token for token in range(model.vocab_size) if token not in eos_ids)
    for method in p.METHODS:
        outcomes = []
        effective_stride = 1 if method == "ShadowKV_CPU" else stride
        for filler in (stop, alternate):
            cache = copy_prefill(prefill, method, torch, stride=stride)
            bind(model, cache)
            active = seed[1:]
            frames = []
            try:
                for _ in range(3):
                    outputs = step_logits(model, [filler, *active], torch)[1:]
                    frames.append((outputs.cpu(), cache.selected_chunk_idx[:, 1:].cpu()))
                    active = outputs.argmax(-1).tolist()
                assert_selector(cache, 3, effective_stride)
                outcomes.append(frames)
            finally:
                model.synchronize()
                bind(model, prefill)
        if not all(torch.equal(a, b) for left, right in zip(*outcomes) for a, b in zip(left, right)):
            raise RuntimeError(f"{method}: retired lane changed another lane's logits or selection")


def checked_eos_ids(tokenizer):
    ids = {tokenizer.eos_token_id}
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        ids.add(eot)
    ids = sorted(token for token in ids if isinstance(token, int) and token >= 0)
    if not ids:
        raise RuntimeError("Tokenizer did not expose a valid EOS token ID")
    return ids


def run_group(model, prompts, records, index, eos_ids, *, steps, context_length, stride, seed_val, verify_invariance, torch):
    from benchmarks.common import seed_everything
    from data.metrics import string_match_part
    from models.kv_cache import ShadowKVCache_CPU

    start = index * p.BATCH_SIZE
    seed_everything(seed_val)
    model._generation_reserve_tokens = steps
    seed_logits = model.batch_prefill(prompts[start:start + p.BATCH_SIZE].to(model.device))[:, -1]
    if seed_logits.shape[0] != p.BATCH_SIZE or not torch.isfinite(seed_logits).all().item():
        raise RuntimeError("Invalid physical B4 prefill logits")
    seed = seed_logits.argmax(-1).tolist()
    prefill = model.kv_cache
    if (
        type(prefill) is not ShadowKVCache_CPU
        or prefill.method_name != "ShadowKV_CPU"
        or prefill.cache_mode != "sparse_history"
        or prefill.prefilled_batch != p.BATCH_SIZE
        or prefill.kv_offset != context_length
        or prefill.decode_tokens_seen != 0
        or prefill.gen_offset != 0
        or prefill.k_cache_buffer.shape[-2] - prefill.sparse_end < steps
    ):
        raise RuntimeError("Sparse CPU prefill state or generation capacity is incomplete")
    prefill.H2D()
    prefill_sha = prefill_fingerprint(prefill, torch)
    if verify_invariance:
        check_retired_lane(model, prefill, seed, eos_ids, torch, stride=stride)
    first_reference = [] if verify_invariance else None
    first_candidate = [] if verify_invariance else None
    reference, reference_clock = run_branch(
        model,
        prefill,
        "ShadowKV_CPU",
        lambda predict: p.teacher_prefix(seed, predict, steps=steps),
        torch,
        stride=stride,
        first_logits=first_reference,
    )
    shared, shared_clock = run_branch(
        model,
        prefill,
        "StrideKV",
        lambda predict: p.shared_prefix(reference, predict, eos_ids, steps=steps),
        torch,
        stride=stride,
        first_logits=first_candidate,
    )
    if verify_invariance and not torch.equal(first_reference[0], first_candidate[0]):
        raise RuntimeError("First refresh differed under identical paired state and prefix")
    free, free_clocks = {}, {}
    for method in p.METHODS:
        free[method], free_clocks[method] = run_branch(
            model,
            prefill,
            method,
            lambda predict: p.free_running(seed, predict, eos_ids, min(eos_ids), steps=steps),
            torch,
            stride=stride,
        )
    if prefill.decode_tokens_seen or prefill.gen_offset or prefill._selector.checks:
        raise RuntimeError("Immutable source prefill was modified by a decode arm")
    if verify_invariance and prefill_fingerprint(prefill, torch) != prefill_sha:
        raise RuntimeError("A decode arm modified the paired prefill source")
    rows = []
    for lane, record in enumerate(records[start:start + p.BATCH_SIZE]):
        for method in p.METHODS:
            trajectory = free[method][lane]
            trajectory["prediction"] = model.tokenizer.decode(trajectory["tokens"], skip_special_tokens=True)
            trajectory["score"] = string_match_part(trajectory["prediction"], record["answers"])
        baseline = free["ShadowKV_CPU"][lane]["tokens"]
        if baseline != reference[lane][:len(baseline)]:
            raise RuntimeError("ShadowKV free-run disagrees with its own teacher before EOS")
        rows.append(
            {
                "request_id": record["source_index"],
                "prompt_sha256": record["sha256"],
                "answers": record["answers"],
                "shared_prefix": shared[lane],
                "free_running": {method: free[method][lane] for method in p.METHODS},
            }
        )
    return {
        "group_index": index,
        "prefill_sha256": prefill_sha,
        "requests": rows,
        "selector_audit": {"teacher": reference_clock, "shared_stride": shared_clock, "free": free_clocks},
        "invariance_checks": {
            "passed": True,
            "retired_lane_invariance": True,
            "first_refresh_logits_equal": True,
            "paired_prefill_unchanged": True,
        }
        if verify_invariance
        else None,
    }


def main(argv=None):
    args = parse_args(argv)
    if args.num_samples < p.BATCH_SIZE or args.num_samples % p.BATCH_SIZE != 0:
        raise ValueError(f"--num-samples must be a positive multiple of {p.BATCH_SIZE}")
    if args.stride < 2:
        raise ValueError("--stride must be >= 2")

    import torch
    from transformers import AutoTokenizer
    from benchmarks.common import resolve_run
    from benchmarks.observations_run import load_prompts
    from models import choose_model_class

    resolve_args = argparse.Namespace(
        model=args.model,
        model_path=args.model_path,
        method="ShadowKV_CPU",
        s=None,
        corr=None,
        sparse_budget=args.budget,
        budget=None,
        rank=args.rank,
        chunk_size=args.chunk_size,
        minference=False,
    )
    _, model_spec, model_path = resolve_run(resolve_args)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output_dir / "manifest.json"
    config = {
        "model": model_spec.key,
        "model_path": model_path,
        "task": args.task,
        "batch_size": p.BATCH_SIZE,
        "num_samples": args.num_samples,
        "sample_offset": args.sample_offset,
        "context_length": args.context_length,
        "source_length": args.source_length,
        "steps": args.steps,
        "budget": args.budget,
        "rank": args.rank,
        "chunk_size": args.chunk_size,
        "seed": args.seed,
        "dtype": "bfloat16",
        "greedy": True,
        "max_length": args.context_length + args.steps + 8,
        "methods": {"ShadowKV_CPU": 1, "StrideKV": args.stride},
    }
    manifest = {
        "status": "running",
        "phase": "smoke" if args.smoke_first_group else "full",
        "started_at": utc(),
        "config": config,
        "groups": [],
        "argv": sys.argv,
    }
    write_json(manifest_path, manifest)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, legacy=False)
        prompts, prompt_meta = load_prompts(
            tokenizer,
            args.data_root,
            args.task,
            args.source_length,
            args.context_length,
            args.num_samples,
            offset=args.sample_offset,
            response_style="explanatory",
        )
        eos_ids = checked_eos_ids(tokenizer)
        manifest["eos_token_ids"] = eos_ids
        manifest["prompt_metadata"] = prompt_meta
        manifest["runtime"] = {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu_model": torch.cuda.get_device_name(),
        }
        write_json(manifest_path, manifest)

        model = choose_model_class(model_spec.key)(
            model_name=model_path,
            model_key=model_spec.key,
            device="cuda:0",
            batch_size=p.BATCH_SIZE,
            max_length=config["max_length"],
            method="ShadowKV_CPU",
            sparse_budget=args.budget,
            rank=args.rank,
            chunk_size=args.chunk_size,
            dtype=torch.bfloat16,
        )
        group_count = 1 if args.smoke_first_group else args.num_samples // p.BATCH_SIZE
        for index in range(group_count):
            name = f"group_{index:02d}.json"
            path = args.output_dir / name
            print(json.dumps({"stage": "group_start", "index": index, "at": utc()}), flush=True)
            group = run_group(
                model,
                prompts,
                prompt_meta["records"],
                index,
                eos_ids,
                steps=args.steps,
                context_length=args.context_length,
                stride=args.stride,
                seed_val=args.seed,
                verify_invariance=(index == 0),
                torch=torch,
            )
            write_json(path, group)
            manifest["groups"].append({"index": index, "path": name, "sha256": sha256_file(path)})
            write_json(manifest_path, manifest)
            print(json.dumps({"stage": "group_complete", "index": index, "at": utc()}), flush=True)

        model.synchronize()
        manifest.update(
            status="completed",
            finished_at=utc(),
            max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        write_json(manifest_path, manifest)
    except BaseException as error:
        manifest.update(
            status="failed",
            error=repr(error),
            finished_at=utc(),
            traceback=traceback.format_exc(),
        )
        write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
