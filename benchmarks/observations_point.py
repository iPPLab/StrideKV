"""One independent timing trial for a (length, batch, budget) point.

Build prefill once, restore its exact mutable state between policies/windows,
and replay the baseline tokens. No profiling/counter reads in timed decode.
Run this module in three separate processes to obtain independent trials.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import sys
import time
import traceback

import torch

from benchmarks.common import seed_everything
from benchmarks.observations_run import load_prompts, tensor_hash, source_fingerprint, valid_prediction_mask
from models.methods import resolve_method
from models.shadow_observations import bind_cache_view, shared_prefill_view


class PrefillSnapshot:
    fields = ("k_cache_buffer", "v_cache_buffer", "position_ids", "selected_chunk_idx")
    scalars = ("kv_offset", "prefill", "gen_offset", "prefilled_batch", "decode_tokens_seen")

    def __init__(self, cache, directory):
        torch.cuda.synchronize()
        self.scalars_saved = {name: getattr(cache, name) for name in self.scalars}
        self.bytes = sum(getattr(cache, name).numel() * getattr(cache, name).element_size()
                         for name in self.fields)
        free, _ = torch.cuda.mem_get_info()
        self.storage = "gpu" if self.bytes + 2 * 1024**3 < free else "disk"
        self.directory = Path(directory)
        self.data = {}
        if self.storage == "gpu":
            self.data = {name: getattr(cache, name).clone() for name in self.fields}
        else:
            self.directory.mkdir(parents=True, exist_ok=True)
            for name in self.fields:
                tensor = getattr(cache, name)
                paths = []
                for layer in range(tensor.shape[0]):
                    path = self.directory / f"{name}-{layer}.pt"
                    torch.save(tensor[layer].cpu(), path)
                    paths.append(path)
                self.data[name] = paths
        torch.cuda.synchronize()

    def restore(self, cache):
        if hasattr(cache, "synchronize_pending"):
            cache.synchronize_pending()
        torch.cuda.synchronize()
        for name, saved in self.data.items():
            destination = getattr(cache, name)
            if self.storage == "gpu":
                destination.copy_(saved)
            else:
                for layer, path in enumerate(saved):
                    destination[layer].copy_(torch.load(path, map_location="cpu"))
        for name, value in self.scalars_saved.items():
            setattr(cache, name, value)
        cache._reset_selection_policy()
        cache.cnts.zero_()
        cache.offsets.zero_()
        cache.signals.zero_()
        if hasattr(cache, "_previous_query"):
            cache._previous_query = [None] * cache.num_layers
            cache._pending = [None] * cache.num_layers
            cache._scratch_spec["signals"].zero_()
        torch.cuda.synchronize()

    def close(self):
        if self.storage == "disk":
            # Only remove the exact per-run scratch files this object created.
            for paths in self.data.values():
                for path in paths:
                    path.unlink()
            self.directory.rmdir()
        self.data.clear()


def parse_policy(value):
    if value == "baseline":
        return resolve_method("ShadowKV_CPU")
    name, parameter = value.split(":")
    if name == "fixed":
        return resolve_method("ShadowKV_CPU_fixed", s=int(parameter))
    if name == "adaptive":
        return resolve_method("ShadowKV_CPU_adaptive", corr=float(parameter))
    raise ValueError(f"Unknown policy: {value}")


def balanced_policy_order(labels, trial, seed):
    """Every policy occupies every position once in a full cycle of trials."""
    if not labels or len(set(labels)) != len(labels) or trial < 1:
        raise ValueError("Expected unique policies and a positive trial")
    order = list(labels)
    random.Random(seed).shuffle(order)
    offset = (trial - 1) % len(order)
    return order[offset:] + order[:offset]


def validate_timing_reference(reference, inputs, args, total_steps):
    if reference["inputs"] != inputs:
        raise ValueError("Reference prompt metadata differ")
    if reference["tokens"].shape != (args.batch_size, total_steps + 1):
        raise ValueError("Reference batch/step count differ")
    for name in ("budget", "rank", "chunk_size", "model_path", "seed"):
        if reference["args"][name] != getattr(args, name):
            raise ValueError(f"Reference configuration differs: {name}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--prompt-length", type=int, default=15360)
    parser.add_argument("--source-length", type=int, default=15104)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--rank", type=int, default=160)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--task", default="niah_multikey_2")
    parser.add_argument("--response-style", choices=("original", "explanatory"), default="original")
    parser.add_argument("--data-root", default="data/ruler/data")
    parser.add_argument("--model-path", default="weights/Llama-3-8B-Instruct-Gradient-1048k")
    parser.add_argument("--policies", default="baseline,fixed:2,adaptive:0.8")
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--window-steps", type=int, default=50)
    parser.add_argument("--windows", type=int, default=2)
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path,
                        help="Freeze the same baseline-generated teacher prefix across processes")
    parser.add_argument("--validate-equivalence", action="store_true")
    return parser.parse_args(argv)


def run(args):
    seed_everything(args.seed)
    torch.cuda.set_device(0)
    memory_limit = None
    for path in (Path("/sys/fs/cgroup/memory.max"),
                 Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        try:
            memory_limit = path.read_text().strip()
        except OSError:
            continue
        break
    result = {"status": "running", "stage": "model_and_cache", "args": vars(args),
              "source_sha256": source_fingerprint(),
              "pid": os.getpid(), "started_at": time.time(), "results": {},
              "hardware": {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
                           "torch": torch.__version__, "cuda": torch.version.cuda,
                           "cpu_affinity": sorted(os.sched_getaffinity(0)),
                           "cgroup_memory_limit": memory_limit}}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    save()
    snapshot = None
    try:
        from models import choose_model_class
        total_steps = args.warmup_steps + args.window_steps
        model = choose_model_class("gradient_llama3")(
            model_name=args.model_path, model_key="gradient_llama3", device="cuda:0",
            batch_size=args.batch_size, max_length=args.prompt_length + total_steps + 8,
            method="ShadowKV_CPU", sparse_budget=args.budget, rank=args.rank,
            chunk_size=args.chunk_size,
        )
        prompts, inputs = load_prompts(model.tokenizer, args.data_root, args.task,
                                      args.source_length, args.prompt_length, args.batch_size,
                                      args.sample_offset,
                                      response_style=args.response_style)
        result["inputs"] = inputs
        result["stage"] = "prefill"
        save()
        logits = model.batch_prefill(prompts.to(model.device))
        base = model.kv_cache
        capacity = base.k_cache_buffer.shape[-2] - base.sparse_end
        if total_steps > capacity:
            raise ValueError(f"{total_steps} decode steps exceed {capacity} actual slots")
        result["stage"] = "H2D"
        save()
        base.H2D()
        initial_token = logits[:, -1].argmax(-1, keepdim=True)
        result["cache"] = {"generated_slots": capacity, "sparse_start": base.sparse_start,
                           "sparse_end": base.sparse_end, "local_tokens": base.prefill_local,
                           "outlier_chunks": base.outlier_chunk,
                           "host_v_bytes": base.v_cache_cpu.numel() * base.v_cache_cpu.element_size(),
                           "gpu_allocated_prefill": torch.cuda.memory_allocated()}
        result["stage"] = "snapshot"
        save()
        snapshot = PrefillSnapshot(base, args.output.with_suffix(".snapshot"))
        result["snapshot"] = {"storage": snapshot.storage, "bytes": snapshot.bytes,
                              "gpu_bytes": snapshot.bytes if snapshot.storage == "gpu" else 0,
                              "note": "untimed exact mutable-cache snapshot, excluded from algorithm memory"}

        def complete_pending(cache):
            if hasattr(cache, "synchronize_pending"):
                cache.synchronize_pending()

        # Independent prefills may differ numerically. An external teacher fixes
        # inputs across processes; each process still measures its own fresh
        # baseline predictions as the exact-reset numerical control.
        result["stage"] = "frozen_prefix"
        save()
        reference = None
        if args.reference is not None:
            reference = torch.load(args.reference, map_location="cpu")
            validate_timing_reference(reference, inputs, args, total_steps)
            teacher = reference["tokens"].to(model.device)
            result["teacher_reference"] = dict(path=str(args.reference),
                file_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest())
        token = initial_token
        frozen = [token]
        gold_logits, local_predictions = [], []
        for step in range(total_steps):
            if reference is not None:
                token = teacher[:, step:step+1]
            prediction = model.inference(token, model.get_ctx(token))[:, -1]
            token = prediction.argmax(-1, keepdim=True)
            local_predictions.append(token)
            frozen.append(token)
            if args.validate_equivalence and step < 16:
                gold_logits.append(prediction.detach().cpu())
        torch.cuda.synchronize()
        frozen = torch.cat(frozen, dim=1) if reference is None else teacher
        local_predictions = torch.cat(local_predictions, dim=1)
        result["local_baseline_prediction_sha256"] = tensor_hash(local_predictions)
        result["local_baseline_teacher_differences"] = (
            local_predictions != frozen[:, 1:]).nonzero().cpu().tolist()
        result["local_initial_token_matches_teacher"] = torch.equal(initial_token, frozen[:, :1])
        result["frozen_prefix_sha256"] = tensor_hash(frozen)
        reference_path = args.output.with_suffix(".prefix.pt")
        torch.save({"tokens": frozen.cpu(), "inputs": inputs, "args": vars(args)}, reference_path)
        result["prefix_artifact"] = str(reference_path)
        eos = {model.tokenizer.eos_token_id, model.tokenizer.convert_tokens_to_ids("<|eot_id|>")}
        valid = valid_prediction_mask(frozen, eos)
        result["valid_steps_before_eos"] = valid.sum(-1).cpu().tolist()
        result["timed_active_fraction"] = valid[:, args.warmup_steps:].float().mean().item()
        result["prefix_note"] = "Timing uses fixed-step replay including any post-EOS steps. Natural-generation distribution/trigger analysis must separately mask post-EOS tokens."

        if args.validate_equivalence:
            result["stage"] = "restore_and_policy_equivalence"
            save()
            checks = {}
            for label in ("baseline", "fixed:1", "adaptive:1"):
                cache = shared_prefill_view(base, parse_policy(label))
                if label.startswith("adaptive"):
                    cache.force_refresh = True
                bind_cache_view(model, cache)
                snapshot.restore(cache)
                got = []
                for step in range(len(gold_logits)):
                    token = frozen[:, step:step + 1]
                    got.append(model.inference(token, model.get_ctx(token))[:, -1].cpu())
                complete_pending(cache)
                torch.cuda.synchronize()
                target, actual = torch.stack(gold_logits), torch.stack(got)
                checks[label] = {"bitwise_equal": torch.equal(target, actual),
                                 "max_abs_error": (target - actual).abs().max().item()}
                if not checks[label]["bitwise_equal"]:
                    raise AssertionError(f"Restored {label} does not equal fresh baseline: {checks[label]}")
                bind_cache_view(model, base)
                del cache
            result["equivalence"] = checks
            save()

        labels = args.policies.split(",")
        labels = balanced_policy_order(labels, args.trial, args.seed)
        result["policy_order"] = labels
        result["policy_order_design"] = "seeded permutation cyclically rotated by trial; full positional balance over a cycle of len(policies) trials"
        for label in labels:
            result["stage"] = "timing:" + label
            save()
            cache = shared_prefill_view(base, parse_policy(label))
            bind_cache_view(model, cache)
            windows = []
            for window in range(args.windows):
                snapshot.restore(cache)
                for step in range(args.warmup_steps):
                    token = frozen[:, step:step + 1]
                    model.inference(token, model.get_ctx(token))[:, -1].argmax(-1)
                complete_pending(cache)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                predictions = []
                start = time.perf_counter()
                for step in range(args.warmup_steps, total_steps):
                    token = frozen[:, step:step + 1]
                    prediction = model.inference(token, model.get_ctx(token))[:, -1].argmax(-1)
                    predictions.append(prediction)
                complete_pending(cache)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                predictions = torch.stack(predictions, dim=1)
                if label == "baseline" and not torch.equal(predictions, local_predictions[:, args.warmup_steps:total_steps]):
                    raise AssertionError("Restored baseline token sequence diverged")
                windows.append({"window": window, "seconds": seconds,
                                "tokens_per_second": args.batch_size * args.window_steps / seconds,
                                "token_sha256": tensor_hash(predictions),
                                "gpu_peak_allocated_including_snapshot": torch.cuda.max_memory_allocated(),
                                "gpu_peak_minus_snapshot": torch.cuda.max_memory_allocated() - result["snapshot"]["gpu_bytes"]})
            if len({window["token_sha256"] for window in windows}) != 1:
                raise AssertionError(f"{label} is not repeatable after exact reset")
            elapsed = sum(window["seconds"] for window in windows)
            result["results"][label] = {"windows": windows, "total_seconds": elapsed,
                                        "implementation": {"correction": getattr(cache, "correction_impl", None),
                                            "identity_copy_fastpath": getattr(cache, "identity_fastpath", False)},
                                        "timed_decode_steps": args.windows * args.window_steps,
                                        "tokens_per_second": args.batch_size * args.windows * args.window_steps / elapsed}
            save()
            bind_cache_view(model, base)
            del cache
            gc.collect()
        baseline = result["results"].get("baseline")
        if baseline is not None:
            for policy in result["results"].values():
                policy["speedup_over_shadowkv_cpu"] = policy["tokens_per_second"] / baseline["tokens_per_second"]
        result.update(status="completed", stage="completed", finished_at=time.time(),
                      process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save()
        print(json.dumps({"status": result["status"], "batch": args.batch_size,
                          "budget": args.budget, "results": result["results"]}, indent=2), flush=True)
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        save()
        raise
    finally:
        if snapshot is not None:
            snapshot.close()


if __name__ == "__main__":
    run(parse_args())
