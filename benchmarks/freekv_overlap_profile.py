"""Steady-state CUDA decode profiling for complete FreeKV (and ShadowKV).

Supports three modes on identical distinct-request batches:
  - ``bare``: uninstrumented timing pass for median decode latency.
  - ``trace``: NVTX-scoped execution intended to run under ``nsys profile`` for
    speculative recall overlap and correction-cost decomposition (Table 1).
  - ``counters``: per-layer/request/KV-head correction mask and recalled-page
    capture (excluded from timing).
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import datetime
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time

from benchmarks.common import (
    add_model_and_method_args,
    method_kwargs,
    resolve_run,
    seed_everything,
)
from benchmarks.freekv_overlap_instrument import Observer

GIB = 1024 ** 3
SUPPORTED_LENGTHS = (15360, 61440)
SCHEMA_VERSION = "freekv_overlap_run_v1"


def canonical_hash(value):
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_and_method_args(parser)
    parser.set_defaults(
        model="gradient_llama3",
        method="FreeKV_CPU",
        sparse_budget=2048,
        corr=0.8,
        rank=160,
        chunk_size=8,
    )
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--prompt-length", type=int, choices=SUPPORTED_LENGTHS, default=61440)
    parser.add_argument("--dataset", default="ruler/qa_2")
    parser.add_argument(
        "--dataset-length",
        type=int,
        help="Source RULER artifact length (defaults to 262144 for 60K / 15K slices)",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/ruler/data"))
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--mode", choices=("bare", "trace", "counters"), required=True)
    parser.add_argument(
        "--trace-whole-process",
        action="store_true",
        help="Let Nsight capture externally without calling cudaProfilerStart/Stop",
    )
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-pool-gib", type=float)
    parser.add_argument("--gpu-pool-gib", type=float)
    parser.add_argument(
        "--cpu-pool-allocator",
        choices=("torch", "exact"),
        default="torch",
        help="Host pinned-memory allocator for FreeKV_CPU ('exact' avoids power-of-two rounding)",
    )
    parser.add_argument(
        "--replay-result",
        type=Path,
        help="Optional completed bare-run JSON whose greedy tokens are replayed",
    )
    parser.add_argument("--record-replay-divergence", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def free_config(args, model_config, budget, corr):
    from freekv.config import FreeKVConfig

    layers = model_config["num_hidden_layers"]
    heads = model_config["num_key_value_heads"]
    head_dim = model_config["hidden_size"] // model_config["num_attention_heads"]
    cfg = FreeKVConfig.cpu_defaults(budget, corr=corr)
    max_new = args.warmup_steps + args.steps + 16
    page_bytes = 2 * cfg.page_size * heads * head_dim * 2
    reserve_pages = math.ceil((args.prompt_length + max_new) / cfg.page_size)
    sparse_layers = layers - cfg.skip_layers
    cpu_lower = args.batch_size * sparse_layers * reserve_pages * page_bytes / GIB
    digest_pages = sparse_layers * math.ceil(reserve_pages / cfg.page_size)
    gpu_lower = (
        args.batch_size
        * (
            cfg.skip_layers * reserve_pages
            + sparse_layers * cfg.cpu_capacity_pages
            + digest_pages
        )
        * page_bytes
        / GIB
    )
    cpu_gib = args.cpu_pool_gib if args.cpu_pool_gib is not None else math.ceil(cpu_lower) + 1
    gpu_gib = args.gpu_pool_gib if args.gpu_pool_gib is not None else max(6, math.ceil(gpu_lower) + 2)
    if not all(math.isfinite(v) and v > 0 for v in (cpu_gib, gpu_gib)):
        raise ValueError("Page pools must be positive finite GiB values")
    cfg = replace(cfg, cpu_pool_bytes=int(cpu_gib * GIB), gpu_pool_bytes=int(gpu_gib * GIB))
    cfg.validate("cpu", layers)
    return cfg


def stream_evidence(state):
    if state is None:
        return None

    def events(handles):
        return [[int(handle.cuda_event) for handle in pair] for pair in handles]

    return dict(
        compute_stream=int(state.compute_stream.cuda_stream),
        selection_streams=[int(s.cuda_stream) for s in state.async_select_streams],
        recall_streams=[int(s.cuda_stream) for s in state.recall_streams],
        query_ready=[int(e.cuda_event) for e in state.async_query_ready_events],
        selection_ready=[int(e.cuda_event) for e in state.async_selection_ready_events],
        safe_to_overwrite=[int(e.cuda_event) for e in state.async_safe_to_overwrite_events],
        speculative_completion=events(state.spec_ret_recall_events),
        correction_or_initial_completion=events(state.blocking_recall_events),
        speculative_producer_consumer="recall_spec(t, layer) is consumed by wait_spec(t+1, layer)",
    )


def _counter_snapshot(cache):
    return cache.correction_stats() if hasattr(cache, "correction_stats") else None


def replay_tokens(path, identity, num_steps, batch_size, vocab_size):
    if path is None:
        return None, None
    raw = path.read_bytes()
    result = json.loads(raw)
    if (
        result.get("schema_version") != SCHEMA_VERSION
        or result.get("status") != "completed"
        or result.get("mode") != "bare"
        or result.get("workload_identity") != identity
    ):
        raise ValueError("Replay requires an identical completed bare-run workload")
    tokens = result.get("tokens")
    if (
        not isinstance(tokens, list)
        or len(tokens) != num_steps + 1
        or any(
            not isinstance(row, list)
            or len(row) != batch_size
            or any(type(token) is not int or not 0 <= token < vocab_size for token in row)
            for row in tokens
        )
        or result.get("output_token_sha256") != canonical_hash(tokens)
    ):
        raise ValueError("Replay token history is incomplete or corrupt")
    return tokens, hashlib.sha256(raw).hexdigest()


def run_decode(torch, model, input_ids, forced, args):
    """Profile the warmed pipeline without draining pending jobs before the window."""
    observer = Observer(torch, model, args.mode, args.warmup_steps + 1)
    cache = model.kv_cache
    steps = args.steps + args.warmup_steps
    trace_first_step = max(1, args.warmup_steps - 1)
    model._generation_reserve_tokens = steps
    logits = model.batch_prefill(input_ids)
    cache.H2D()
    first = logits[:, -1].argmax(dim=-1, keepdim=True)
    token = first
    observed = [first]
    default = torch.cuda.current_stream()

    def do_forward(step):
        observer.step = step
        feed_token = token if forced is None else forced[step - 1]
        with observer.range(f"step/{step}"):
            output = model.inference(feed_token, model.get_ctx(feed_token))
            with observer.scope("token_choice"):
                return output[:, -1].argmax(dim=-1, keepdim=True)

    with observer.install():
        started = False
        try:
            for step in range(1, args.warmup_steps + 1):
                if observer.tracing and step == trace_first_step and not args.trace_whole_process:
                    torch.cuda.cudart().cudaProfilerStart()
                    started = True
                token = do_forward(step)
                observed.append(token)

            before = _counter_snapshot(cache)
            # Compute predictions through the end of warmup without draining pending
            # speculative recalls or altering event generations.
            with observer.range("boundary"):
                default.synchronize()
            with observer.range("window"):
                start = time.perf_counter()
                for step in range(args.warmup_steps + 1, steps + 1):
                    token = do_forward(step)
                    observed.append(token)
                default.synchronize()
                wall_seconds = time.perf_counter() - start
            after = _counter_snapshot(cache)
            with observer.range("tail"):
                tail_start = time.perf_counter()
                model.synchronize()
                tail_seconds = time.perf_counter() - tail_start
        finally:
            if started:
                torch.cuda.cudart().cudaProfilerStop()

    actual_tokens = torch.cat(observed, dim=1).transpose(0, 1).contiguous().cpu().tolist()
    return actual_tokens, observer.counters, before, after, wall_seconds, tail_seconds, trace_first_step


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.method not in ("FreeKV_CPU", "ShadowKV_CPU"):
        raise ValueError("freekv_overlap_profile supports --method FreeKV_CPU or ShadowKV_CPU")
    if args.steps < 1 or args.warmup_steps < 2:
        raise ValueError("Require --steps >= 1 and --warmup-steps >= 2")
    if args.trace_whole_process and args.mode != "trace":
        raise ValueError("--trace-whole-process requires --mode trace")
    if args.record_replay_divergence and args.replay_result is None:
        raise ValueError("--record-replay-divergence requires --replay-result")
    if args.mode == "counters" and args.method != "FreeKV_CPU":
        raise ValueError("Per-head correction counters require FreeKV_CPU")
    if args.method != "FreeKV_CPU" and any(v is not None for v in (args.cpu_pool_gib, args.gpu_pool_gib)):
        raise ValueError("Configurable byte pools apply only to FreeKV_CPU")
    if args.cpu_pool_allocator == "exact" and args.method != "FreeKV_CPU":
        raise ValueError("--cpu-pool-allocator exact is only supported for FreeKV_CPU")

    import torch
    from transformers import AutoConfig
    from data.dataset import Dataset
    from models import choose_model_class

    method, model_spec, model_path = resolve_run(args)
    seed_everything(args.seed)
    config_path = Path(model_path) / "config.json"
    if config_path.is_file():
        model_config = json.loads(config_path.read_bytes())
    else:
        model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True).to_dict()

    budget = args.budget if args.budget is not None else args.sparse_budget
    if budget is None or budget < 32 or budget % 32 != 0:
        raise ValueError("Budget must be a positive multiple of 32")
    corr = args.corr if args.corr is not None else 0.8
    cfg = free_config(args, model_config, budget, corr) if args.method == "FreeKV_CPU" else None

    smoke = None
    if args.cpu_pool_allocator == "exact":
        from freekv import pinned_pool

        smoke = pinned_pool.verify_mapped_pool()
        allocation_context = pinned_pool.install_exact_mapped_pools()
    else:
        allocation_context = nullcontext(None)

    num_steps = args.steps + args.warmup_steps
    model_class = choose_model_class(model_spec.key)
    with torch.inference_mode(), allocation_context as mapped:
        model = model_class(
            model_name=model_path,
            model_key=model_spec.key,
            batch_size=args.batch_size,
            max_length=args.prompt_length + num_steps + 16,
            dtype=torch.bfloat16,
            device="cuda:0",
            method=method.name,
            sparse_budget=budget,
            rank=args.rank,
            chunk_size=args.chunk_size,
            minference=False,
            freekv_config=cfg,
            **method_kwargs(method),
        )

    state = getattr(model.kv_cache, "state", None)
    if cfg is not None and (
        getattr(state, "recall_impl", None) != "zero_copy"
        or not state.spec_ret
        or state.corr_impl != "managed_cuda"
    ):
        raise RuntimeError(
            "Complete FreeKV profiling requires zero-copy async recall and managed CUDA correction"
        )

    dataset_length = args.dataset_length or 262144
    if dataset_length < args.prompt_length:
        raise ValueError("Dataset artifact is shorter than --prompt-length")
    dataset = Dataset(
        args.dataset,
        model.tokenizer,
        dataset_length,
        args.sample_offset + args.batch_size,
        model_spec.key,
        data_root=args.data_root,
    )
    indices = range(args.sample_offset, args.sample_offset + args.batch_size)
    input_ids_cpu = dataset.batch(indices, max_length=args.prompt_length)
    if input_ids_cpu.shape != (args.batch_size, args.prompt_length):
        raise ValueError(
            f"Expected prompt batch {(args.batch_size, args.prompt_length)}, got {tuple(input_ids_cpu.shape)}"
        )
    row_hashes = [canonical_hash(row.tolist()) for row in input_ids_cpu]
    if len(set(row_hashes)) != args.batch_size:
        raise ValueError("Prompt slice produced duplicate request prefixes")

    identity = dict(
        method=method.name,
        model=model_spec.key,
        dataset=args.dataset,
        dataset_length=dataset_length,
        batch_size=args.batch_size,
        sample_offset=args.sample_offset,
        prompt_tokens=args.prompt_length,
        request_hashes=row_hashes,
        budget=budget,
        rank=args.rank,
        chunk_size=args.chunk_size,
        seed=args.seed,
        warmup_steps=args.warmup_steps,
        measured_steps=args.steps,
        free_config=asdict(cfg) if cfg is not None else None,
        cpu_pool_allocator=args.cpu_pool_allocator,
    )
    reference, replay_sha = replay_tokens(
        args.replay_result, identity, num_steps, args.batch_size, model_config["vocab_size"]
    )
    forced = (
        None
        if reference is None
        else torch.as_tensor(reference, dtype=torch.long, device="cuda:0").unsqueeze(-1)
    )
    input_ids = input_ids_cpu.to("cuda:0")

    with torch.inference_mode():
        tokens, counters, before, after, elapsed, tail, trace_first_step = run_decode(
            torch, model, input_ids, forced, args
        )

    mismatches = (
        None
        if reference is None
        else [
            [step, lane]
            for step, (observed, expected) in enumerate(zip(tokens, reference))
            for lane, (actual, target) in enumerate(zip(observed, expected))
            if actual != target
        ]
    )
    if mismatches and not args.record_replay_divergence:
        raise RuntimeError(f"Replayed prediction differs at generated token {mismatches[0][0]}")
    if args.mode == "counters" and cfg is not None:
        measured_checks = after["total_checks"] - before["total_checks"]
        measured_triggers = after["total_triggers"] - before["total_triggers"]
        if (
            sum(row["corrected_heads"] is not None for row in counters) != measured_checks
            or sum(row["correction_trigger"] for row in counters) != measured_triggers
        ):
            raise RuntimeError("Per-head counters disagree with the native batch-layer gate totals")

    props = torch.cuda.get_device_properties(0)
    result = dict(
        schema_version=SCHEMA_VERSION,
        status="completed",
        mode=args.mode,
        method=method.name,
        model=model_spec.key,
        batch_size=args.batch_size,
        prompt_tokens=args.prompt_length,
        budget=budget,
        workload_identity=identity,
        model_config=asdict(method),
        measured_steps=args.steps,
        measured_first_step=args.warmup_steps + 1,
        measured_last_step=num_steps,
        trace_first_step=(1 if args.trace_whole_process else trace_first_step)
        if args.mode == "trace"
        else None,
        trace_capture=("whole_process" if args.trace_whole_process else "cuda_profiler_api")
        if args.mode == "trace"
        else None,
        output_token_sha256=canonical_hash(tokens),
        tokens=tokens,
        feed_token_ids=(tokens if reference is None else reference)[:-1],
        replay_sha256=replay_sha,
        replay_prediction_mismatches=mismatches,
        wall_seconds=elapsed,
        ms_per_batch_step=elapsed * 1000 / args.steps,
        useful_tokens_per_second=args.steps * args.batch_size / elapsed,
        final_pending_tail_seconds=tail,
        timing_eligible=args.mode == "bare",
        streams=stream_evidence(state),
        counters=counters,
        native_correction_counters_before=before,
        native_correction_counters_after=after,
        logical_bytes_per_recalled_head_page=(
            2 * cfg.page_size * model.head_dim * 2 if cfg is not None else None
        ),
        allocation_probe=smoke,
        exact_mapped_allocations=None if mapped is None else mapped.allocations,
        torch_cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        torch_cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        host_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        gpu_name=props.name,
        command=sys.argv,
        completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            dict(
                event="completed",
                output=str(args.output),
                ms_per_batch_step=round(result["ms_per_batch_step"], 3),
                useful_tokens_per_second=round(result["useful_tokens_per_second"], 3),
                output_token_sha256=result["output_token_sha256"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
