"""One resumable observation run; invoke only on the CUDA host."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import torch

from benchmarks.common import (add_model_and_method_args, method_kwargs,
                               resolve_run, seed_everything)


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def source_fingerprint():
    root = Path(__file__).resolve().parents[1]
    paths = [p for directory in ("models", "benchmarks", "kernels")
             for p in (root / directory).glob("*.py")]
    paths += list((root / "kernels").glob("*.cu"))
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def response_prompt(text, response_style):
    if response_style == "original":
        return text
    if response_style != "explanatory":
        raise ValueError("Unknown response style")
    text = text.replace("Only give me the answer and do not output any other words.", "")
    boundary = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
    end = text.rindex(boundary)
    return (text[:end] + "\nState the answer, then write a detailed explanation grounded in the passage. "
            "Discuss the relevant evidence and how it supports the answer in at least 200 words."
            + boundary)


def valid_prediction_mask(prefix_tokens, eos_ids):
    """Include the prediction of EOS itself, exclude predictions after EOS."""
    eos_mask = torch.zeros_like(prefix_tokens, dtype=torch.bool)
    for token_id in eos_ids:
        if token_id is not None:
            eos_mask |= prefix_tokens == token_id
    return ~eos_mask.cumsum(-1).bool()[:, :-1]


def load_prompts(tokenizer, root, task, source_length, length, batch, offset=0, response_style="original"):
    path = Path(root) / "llama-3" / str(source_length) / task / "validation.jsonl"
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    rows = rows[offset:offset + batch]
    if len(rows) != batch:
        raise ValueError(f"Need {batch} distinct records at offset {offset}; have {len(rows)}")
    prompts, records = [], []
    newline = tokenizer.encode("\n", add_special_tokens=False)
    if len(newline) != 1:
        raise ValueError("exact-length padding expects a single newline token")
    marker = "<|start_header_id|>user<|end_header_id|>"
    for index, row in enumerate(rows, offset):
        text = response_prompt(row["input"], response_style)
        split = text.index(marker) + len(marker)
        header = tokenizer.encode(text[:split], add_special_tokens=False)
        body = tokenizer.encode(text[split:], add_special_tokens=False)
        original = tokenizer.encode(text, add_special_tokens=False)
        if header + body != original:
            raise ValueError("tokenization across padding insertion boundary changed")
        padding = length - len(original)
        if padding < 0:
            raise ValueError(f"Prompt {index} exceeds target by {-padding}; regenerate, do not truncate")
        prompt = torch.tensor(header + newline * padding + body, dtype=torch.long)
        prompts.append(prompt)
        records.append({"source_index": row.get("index", index), "original_tokens": len(original),
                        "padding_tokens": padding, "sha256": tensor_hash(prompt),
                        "answers": row["outputs"]})
    if len({record["sha256"] for record in records}) != batch:
        raise ValueError("Duplicate prompts in batch")
    metadata = {"file": str(path), "task": task, "source_length": source_length,
                "length": length, "padding": "newline tokens at user-body start", "records": records}
    if response_style != "original":
        metadata["response_style"] = response_style
        metadata["response_style_note"] = "Long-response workload derived from RULER passages/questions; removes the original answer prefix and short-answer-only instruction. Not the official RULER accuracy prompt."
    return torch.stack(prompts), metadata


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_and_method_args(parser)
    parser.set_defaults(method="ShadowKV_CPU", sparse_budget=2048,
                        model_path="weights/Llama-3-8B-Instruct-Gradient-1048k")
    parser.add_argument("--mode", choices=("reference", "replay"), default="reference")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-length", type=int, default=15360)
    parser.add_argument("--source-length", type=int, default=15104)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--task", default="niah_multikey_2")
    parser.add_argument("--response-style", choices=("original", "explanatory"), default="original")
    parser.add_argument("--data-root", default="data/ruler/data")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--store-logits", action="store_true")
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def distribution_metrics(reference, candidate):
    logp, logq = reference.double().log_softmax(-1), candidate.double().log_softmax(-1)
    p, q = logp.exp(), logq.exp()
    logm = torch.logaddexp(logp, logq) - 0.6931471805599453
    target = reference.argmax(-1, keepdim=True)
    entropy = -(p * logp).sum(-1)
    cross_entropy = -(p * logq).sum(-1)
    return {
        "top1_match": (reference.argmax(-1) == candidate.argmax(-1)).float(),
        "kl_ref_candidate": (p * (logp - logq)).sum(-1),
        "js": .5 * ((p * (logp - logm)).sum(-1) + (q * (logq - logm)).sum(-1)),
        "tv": .5 * (p - q).abs().sum(-1),
        "reference_entropy": entropy, "cross_entropy": cross_entropy,
        "excess_cross_entropy": cross_entropy - entropy,
        "reference_token_nll_delta": (logp.gather(-1, target) - logq.gather(-1, target)).squeeze(-1),
    }


def run(args):
    method, spec, path = resolve_run(args)
    seed_everything(args.seed)
    torch.cuda.set_device(0)
    result = {"args": vars(args), "status": "running", "stage": "model_and_cache",
              "source_sha256": source_fingerprint(),
              "hardware": {"gpu": torch.cuda.get_device_name(), "hostname": platform.node(),
                           "torch": torch.__version__, "cuda": torch.version.cuda},
              "started_at": time.time()}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, default=str, indent=2) + "\n")
    save()
    try:
        from models import choose_model_class
        llm = choose_model_class(spec.key)(
            model_name=path, model_key=spec.key, device="cuda:0", batch_size=args.batch_size,
            max_length=args.prompt_length + args.steps + 8, method=method.name,
            sparse_budget=args.sparse_budget, rank=args.rank, chunk_size=args.chunk_size,
            minference=args.minference, **method_kwargs(method),
        )
        if args.force_refresh:
            if method.name != "ShadowKV_CPU_adaptive":
                raise ValueError("--force-refresh is an adaptive correctness control")
            llm.kv_cache.force_refresh = True
        result["stage"] = "input"
        save()
        prompts, inputs = load_prompts(llm.tokenizer, args.data_root, args.task,
                                      args.source_length, args.prompt_length, args.batch_size,
                                      args.sample_offset, args.response_style)
        result["inputs"] = inputs
        reference = None
        if args.mode == "replay":
            if args.reference is None:
                raise ValueError("replay requires --reference")
            reference = torch.load(args.reference, map_location="cpu")
            if reference["inputs"] != inputs or reference["tokens"].shape != (args.batch_size, args.steps + 1):
                raise ValueError("Reference prompt hashes/batch/step count differ")
            forced = reference["tokens"].to(llm.device)
        result["stage"] = "prefill"
        save()
        logits = llm.batch_prefill(prompts.to(llm.device))
        cache = llm.kv_cache
        available_steps = cache.k_cache_buffer.shape[-2] - cache.sparse_end
        if args.steps > available_steps:
            raise ValueError(f"Original cache has {available_steps} generated slots, requested {args.steps}")
        result["cache"] = {"generated_slots": available_steps, "sparse_start": cache.sparse_start,
                           "sparse_end": cache.sparse_end, "allocated_tokens": cache.k_cache_buffer.shape[-2],
                           "outlier_chunks": cache.outlier_chunk, "local_tokens": cache.prefill_local}
        result["implementation"] = {"correction": getattr(cache, "correction_impl", None),
                                    "identity_copy_fastpath": getattr(cache, "identity_fastpath", False)}
        result["stage"] = "H2D"
        save()
        cache.H2D()
        prefill_logits = logits[:, -1].detach().cpu()
        token = logits[:, -1].argmax(-1, keepdim=True)
        tokens = [token]
        all_logits = []
        result["stage"] = "decode"
        save()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for step in range(args.steps):
            if reference is not None:
                token = forced[:, step:step + 1]
            logits = llm.inference(token, llm.get_ctx(token))[:, -1]
            token = logits.argmax(-1, keepdim=True)
            tokens.append(token)
            if args.store_logits or (reference is not None and reference.get("logits") is not None):
                all_logits.append(logits.detach().cpu())
        if hasattr(cache, "synchronize_pending"):
            cache.synchronize_pending()
        torch.cuda.synchronize()
        result["diagnostic_wall_seconds"] = time.perf_counter() - start
        result["timing_note"] = "diagnostic only: cold decode, optional logits CPU copies; not throughput"
        result["stage"] = "comparison"
        candidate_tokens = torch.cat(tokens, dim=1).cpu()
        candidate_logits = torch.stack(all_logits, dim=1) if all_logits else None
        prefix_tokens = candidate_tokens if reference is None else reference["tokens"]
        valid = valid_prediction_mask(prefix_tokens, (llm.tokenizer.eos_token_id,
                                                      llm.tokenizer.convert_tokens_to_ids("<|eot_id|>")))
        result["valid_step_mask"] = valid.tolist()
        result["valid_steps_per_sample"] = valid.sum(-1).tolist()
        result["eos_note"] = "valid_mean excludes next-token predictions after the prefix has already emitted EOS/EOT; mean includes all fixed diagnostic steps."
        result["token_sha256"] = tensor_hash(candidate_tokens)
        result["prefill_logits_sha256"] = tensor_hash(prefill_logits)
        result["logits_sha256"] = tensor_hash(candidate_logits) if candidate_logits is not None else None
        if reference is not None and reference.get("logits") is not None:
            target = reference["logits"]
            result["logits_bitwise_equal"] = torch.equal(target, candidate_logits)
            result["max_abs_logit_error"] = (target - candidate_logits).abs().max().item()
            metrics = distribution_metrics(target, candidate_logits)
            result["distribution"] = {
                name: {"mean": values.mean().item(), "max": values.max().item(),
                       "valid_mean": values[valid].mean().item() if valid.any() else None,
                       "valid_count": int(valid.sum()),
                       "per_sample_step": values.tolist()} for name, values in metrics.items()
            }
        if args.mode == "reference":
            artifact = args.output.with_suffix(".pt")
            torch.save({"inputs": inputs, "tokens": candidate_tokens, "logits": candidate_logits,
                        "prefill_logits": prefill_logits, "valid_step_mask": valid,
                        "args": vars(args)}, artifact)
            result["reference_artifact"] = str(artifact)
        result["gpu_peak_allocated"] = torch.cuda.max_memory_allocated()
        result["status"] = "completed"
        result["stage"] = "completed"
        result["finished_at"] = time.time()
        save()
        print(json.dumps({key: result.get(key) for key in (
            "status", "token_sha256", "logits_bitwise_equal", "max_abs_logit_error",
            "cache", "reference_artifact")}, indent=2), flush=True)
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        save()
        raise


if __name__ == "__main__":
    run(parse_args())
