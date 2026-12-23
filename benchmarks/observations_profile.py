"""Profile a matched policy with a non-overlapping event dependency ledger."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import torch

from benchmarks.common import (add_model_and_method_args, method_kwargs,
                               resolve_run, seed_everything)
from benchmarks.observations_run import load_prompts, tensor_hash, source_fingerprint, valid_prediction_mask
from benchmarks.observation_trace import ObservationTrace, NVTXTrace


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_and_method_args(parser)
    parser.set_defaults(method="ShadowKV_CPU", sparse_budget=2048,
                        model_path="weights/Llama-3-8B-Instruct-Gradient-1048k")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--prompt-length", type=int, default=15360)
    parser.add_argument("--source-length", type=int, default=15104)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--profile-steps", type=int, default=32)
    parser.add_argument("--task", default="niah_multikey_2")
    parser.add_argument("--response-style", choices=("original", "explanatory"), default="original")
    parser.add_argument("--data-root", default="data/ruler/data")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--no-profiler", action="store_true")
    parser.add_argument("--no-observer", action="store_true")
    parser.add_argument("--nvtx", action="store_true", help="NVTX-only scopes for external Nsight capture")
    parser.add_argument("--collect-telemetry", action="store_true", help="separate diagnostic counter pass")
    parser.add_argument("--cuda-profiler-api", action="store_true", help="delimit external Nsight capture")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def run(args):
    method, spec, path = resolve_run(args)
    seed_everything(args.seed)
    torch.cuda.set_device(0)
    from models import choose_model_class
    steps = args.warmup_steps + args.profile_steps
    if args.profile_steps < 1 or args.warmup_steps < 0:
        raise ValueError("invalid step counts")
    model = choose_model_class(spec.key)(
        model_name=path, model_key=spec.key, device="cuda:0", batch_size=args.batch_size,
        max_length=args.prompt_length + steps + 8, method=method.name,
        sparse_budget=args.sparse_budget, rank=args.rank, chunk_size=args.chunk_size,
        minference=args.minference, **method_kwargs(method),
    )
    cache = model.kv_cache
    prompts, inputs = load_prompts(model.tokenizer, args.data_root, args.task,
                                  args.source_length, args.prompt_length, args.batch_size,
                                  args.sample_offset, args.response_style)
    forced = None
    if args.reference:
        reference = torch.load(args.reference, map_location="cpu")
        if reference["inputs"] != inputs or reference["tokens"].shape[1] < steps:
            raise ValueError("incompatible reference prompts or prefix length")
        forced = reference["tokens"].to(model.device)
    logits = model.batch_prefill(prompts.to(model.device))
    if steps > cache.k_cache_buffer.shape[-2] - cache.sparse_end:
        raise ValueError("decode would overflow the original generated-token slots")
    cache.H2D()
    token = logits[:, -1].argmax(-1, keepdim=True)
    prefix_tokens = [token]
    for step in range(args.warmup_steps):
        if forced is not None:
            token = forced[:, step:step + 1]
        logits = model.inference(token, model.get_ctx(token))
        token = logits[:, -1].argmax(-1, keepdim=True)
        prefix_tokens.append(token)
    if hasattr(cache, "synchronize_pending"):
        cache.synchronize_pending()
    torch.cuda.synchronize()
    result = {"args": vars(args), "inputs": inputs, "status": "profiling",
              "implementation": {"correction": getattr(cache, "correction_impl", None),
                                  "identity_copy_fastpath": getattr(cache, "identity_fastpath", False)},
              "pre_capture_device_synchronized": True,
              "source_sha256": source_fingerprint(),
              "generation": "baseline-prefix replay" if forced is not None else "greedy free generation",
              "hardware": {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, default=str, indent=2) + "\n")
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    profiler = None if (args.no_profiler or args.nvtx) else torch.profiler.profile(activities=activities)
    observer = None
    tokens = []
    # Exclude profiler construction/teardown from the timed decode interval.
    with profiler if profiler is not None else nullcontext():
        if not args.no_observer:
            observer = (NVTXTrace(cache, collect=args.collect_telemetry) if args.nvtx
                        else ObservationTrace(cache, annotate=profiler is not None))
            if hasattr(cache, "attend"):
                cache.observer = observer
            else:
                observer.attach_baseline(model)
            observer.attach_model_edges(model)
        try:
            torch.cuda.synchronize()
            if args.cuda_profiler_api:
                torch.cuda.cudart().cudaProfilerStart()
            if observer is not None and hasattr(observer, "nodes"):
                observer.nodes[0]["event"].record()
            start = time.perf_counter()
            for step in range(args.warmup_steps, steps):
                if observer is not None:
                    observer.step = step
                context = observer.phase("token_and_position", -1) if observer else nullcontext()
                with context:
                    if forced is not None:
                        token = forced[:, step:step + 1]
                    position = model.get_ctx(token)
                logits = model.inference(token, position)
                context = observer.phase("token_choice", -1) if observer else nullcontext()
                with context:
                    token = logits[:, -1].argmax(-1, keepdim=True)
                tokens.append(token)
                prefix_tokens.append(token)
            context = observer.phase("drain_wait", -1) if observer else nullcontext()
            with context:
                if hasattr(cache, "synchronize_pending"):
                    cache.synchronize_pending()
            torch.cuda.synchronize()
            result["wall_seconds"] = time.perf_counter() - start
            if args.cuda_profiler_api:
                torch.cuda.cudart().cudaProfilerStop()
        finally:
            if observer is not None:
                observer.detach()
    if observer is not None:
        ledger = observer.finish()
        ledger_path = args.output.with_suffix(".events.json")
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
        result["events"] = str(ledger_path)
        for key in ("critical_path_contributions_ms", "phase_spans_ms", "total_device_span_ms"):
            if key in ledger:
                result[key] = ledger[key]
    if profiler is not None:
        trace = args.output.with_suffix(".trace.json")
        profiler.export_chrome_trace(str(trace))
        result["trace"] = str(trace)
        # These are activity totals; custom record_function spans may overlap
        # in device time and must not be added to obtain critical latency.
        activity = []
        for event in profiler.events():
            if event.name.startswith("obs:"):
                activity.append({"name": event.name, "cpu_time_us": event.cpu_time_total,
                                 "cuda_kernel_sum_us": event.cuda_time_total,
                                 "kernels": [{"name": k.name, "duration_us": k.duration}
                                             for k in event.kernels]})
        activity_path = args.output.with_suffix(".activity.json")
        activity_path.write_text(json.dumps(activity, indent=2) + "\n")
        result["kernel_activity"] = str(activity_path)
    result["token_sha256"] = tensor_hash(torch.cat(tokens, dim=1))
    prefix = forced[:, :steps + 1] if forced is not None else torch.cat(prefix_tokens, dim=1)
    if prefix.shape[1] != steps + 1:
        raise ValueError("Reference must include the token after the last prediction")
    valid = valid_prediction_mask(prefix, (model.tokenizer.eos_token_id,
                                          model.tokenizer.convert_tokens_to_ids("<|eot_id|>")))
    result["valid_step_mask"] = valid[:, args.warmup_steps:].cpu().tolist()
    result["profile_active_fraction"] = valid[:, args.warmup_steps:].float().mean().item()
    result["profile_tokens_per_second"] = args.batch_size * args.profile_steps / result["wall_seconds"]
    result["status"] = "completed"
    result["note"] = "Use unprofiled paired trials for throughput claims; compare no-observer/no-profiler controls to quantify overhead. Unknown event gaps remain explicit."
    args.output.write_text(json.dumps(result, default=str, indent=2) + "\n")
    print(json.dumps({key: result.get(key) for key in ("status", "wall_seconds", "critical_path_contributions_ms", "token_sha256")}, indent=2))


if __name__ == "__main__":
    run(parse_args())
