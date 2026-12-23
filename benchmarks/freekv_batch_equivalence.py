"""Compare per-sample FreeKV_CPU behavior between B=1 and a real batch.

The public ``generate`` and ``batch_generate`` helpers intentionally have
different stopping policies.  This benchmark therefore drives the same fixed
number of greedy decode steps for every run and records a per-sample digest of
the state that can affect later tokens.
"""

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.common import seed_everything
from data.dataset import Dataset
from freekv.config import FreeKVConfig
from models import choose_model_class
from models.registry import resolve_model_path


TRACE_NAMES = (
    "prefill_pages",
    "prefill_page_sets",
    "pages",
    "page_sets",
    "corrections",
    "decode_qkv",
    "decode_attention",
    "decode_scores",
    "prefill_hidden",
    "decode_hidden",
)

FIRST_VALUE_TRACES = {
    "pages",
    "page_sets",
    "decode_qkv",
    "decode_attention",
    "decode_scores",
    "decode_hidden",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Record one B=1 or batched run")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--model", default="gradient_llama3")
    run.add_argument("--model-path")
    run.add_argument("--dataset", default="ruler/niah_multikey_2")
    run.add_argument("--data-root", type=Path, default=Path("data/ruler/data"))
    run.add_argument("--datalen", type=int, default=262144)
    run.add_argument("--prompt-length", type=int, default=61440)
    run.add_argument("--sample-indices", type=int, nargs="+", required=True)
    run.add_argument(
        "--decode-steps",
        type=int,
        default=128,
        help="Fixed autoregressive steps after the token produced by prefill",
    )
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--budget", type=int, default=2048)
    run.add_argument(
        "--cpu-pool-gib",
        type=float,
        default=20.0,
        help="Pinned CPU KV-pool capacity; B=4 at 61K needs about 31 GiB",
    )
    run.add_argument("--corr", type=float, default=0.8)
    run.add_argument(
        "--disable-corr",
        action="store_true",
        help="Disable speculative-query correction for component isolation",
    )
    run.add_argument(
        "--no-spec-ret",
        action="store_true",
        help="Use current-query blocking retrieval instead of async speculative retrieval",
    )
    run.add_argument(
        "--score-impl",
        choices=("cuda", "python"),
        default="cuda",
        help="Digest-page scorer implementation",
    )
    run.add_argument(
        "--selector",
        choices=("native", "python"),
        default="native",
        help="Deterministic native selector or the vectorized PyTorch reference",
    )
    run.add_argument(
        "--recall-impl",
        choices=("zero_copy", "cuda_cpy"),
        default="zero_copy",
        help="CPU-to-GPU recall implementation",
    )
    run.add_argument(
        "--token-only",
        action="store_true",
        help="Disable all trace hooks and record only fixed-step greedy output",
    )
    run.add_argument(
        "--rowwise-decode-gemm",
        action="store_true",
        help=(
            "Diagnostic only: execute decode F.linear calls one sample at a "
            "time while leaving attention and retrieval batched"
        ),
    )

    compare = subparsers.add_parser(
        "compare", help="Compare two single-sample runs with one B=2 run"
    )
    compare.add_argument("--singles", type=Path, nargs="+", required=True)
    compare.add_argument("--batched", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


class PerSampleDigests:
    def __init__(self, batch_size):
        self.batch_size = batch_size
        self.hashers = {
            name: [hashlib.sha256() for _ in range(batch_size)]
            for name in TRACE_NAMES
        }
        self.events = {name: [0] * batch_size for name in TRACE_NAMES}
        self.event_hashes = {
            name: [[] for _ in range(batch_size)] for name in TRACE_NAMES
        }
        self.first_values = {
            name: [None] * batch_size for name in FIRST_VALUE_TRACES
        }

    def update(self, name, step, layer_idx, values):
        array = np.asarray(values)
        if array.shape[0] != self.batch_size:
            raise RuntimeError(
                f"{name} batch mismatch: got {array.shape[0]}, "
                f"expected {self.batch_size}"
            )
        prefix = struct.pack("<II", step, layer_idx)
        for batch_idx in range(self.batch_size):
            row = np.ascontiguousarray(array[batch_idx])
            self.hashers[name][batch_idx].update(prefix)
            self.hashers[name][batch_idx].update(row.tobytes(order="C"))
            event = hashlib.sha256()
            event.update(prefix)
            event.update(row.tobytes(order="C"))
            self.event_hashes[name][batch_idx].append(event.hexdigest())
            if name in FIRST_VALUE_TRACES and self.events[name][batch_idx] == 0:
                self.first_values[name][batch_idx] = (
                    row.astype(np.float32, copy=False).reshape(-1).tolist()
                )
            self.events[name][batch_idx] += 1

    def summary(self, batch_idx):
        return {
            f"{name}_sha256": self.hashers[name][batch_idx].hexdigest()
            for name in TRACE_NAMES
        } | {
            f"{name}_events": self.events[name][batch_idx]
            for name in TRACE_NAMES
        } | {
            f"{name}_event_sha256": self.event_hashes[name][batch_idx]
            for name in TRACE_NAMES
        } | {
            f"{name}_first_values": self.first_values[name][batch_idx]
            for name in FIRST_VALUE_TRACES
        }


def _stop_token_ids(tokenizer):
    ids = {tokenizer.eos_token_id}
    for token in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>", "<|end|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            ids.add(token_id)
    ids.update((151329, 151336, 151338))
    return {token_id for token_id in ids if token_id is not None}


def _effective_tokens(token_ids, stop_ids):
    for index, token_id in enumerate(token_ids):
        if token_id in stop_ids:
            return token_ids[: index + 1]
    return token_ids


@contextmanager
def _rowwise_decode_gemm(enabled, batch_size):
    """Temporarily make decode projections independent of batch shape."""
    original_linear = F.linear
    if enabled and batch_size > 1:

        def rowwise_linear(input_tensor, weight, bias=None):
            if (
                input_tensor.ndim == 3
                and input_tensor.shape[0] == batch_size
                and input_tensor.shape[1] == 1
            ):
                return torch.cat(
                    [
                        original_linear(
                            input_tensor[row : row + 1], weight, bias
                        )
                        for row in range(batch_size)
                    ],
                    dim=0,
                )
            return original_linear(input_tensor, weight, bias)

        F.linear = rowwise_linear
    try:
        yield
    finally:
        F.linear = original_linear


def _record_fixed_decode(
    llm, input_ids, decode_steps, rowwise_decode_gemm=False
):
    cache = llm.kv_cache
    batch_size = input_ids.shape[0]
    digests = PerSampleDigests(batch_size)
    page_steps = [0] * cache.num_layers
    correction_steps = [0] * cache.num_layers
    hidden_events = {"prefill": 0, "decode": 0}
    qkv_steps = [0] * cache.num_layers
    attention_steps = [0] * cache.num_layers
    score_steps = [0] * cache.num_layers
    record_decode_components = False

    original_probe_query = cache._probe_query
    original_trace_hook = cache.retrieval_trace_hook
    original_layer_compute = llm.layer_compute
    original_pre_attention_compute = llm.pre_attention_compute
    original_cache_layer_attention = cache.layer_attention
    original_estimate_scores = cache.state.estimate_scores

    def traced_estimate_scores(layer_idx, query_states, n_groups=None):
        scores = original_estimate_scores(layer_idx, query_states, n_groups)
        if record_decode_components:
            values = (
                scores.detach()
                .reshape(batch_size, -1)
                .float()
                .cpu()
                .numpy()
                .copy()
            )
            digests.update(
                "decode_scores", score_steps[layer_idx], layer_idx, values
            )
            score_steps[layer_idx] += 1
        return scores

    def traced_pre_attention_compute(
        hidden_states, buffer, num_heads, num_key_value_heads, head_dim
    ):
        query, key, value = original_pre_attention_compute(
            hidden_states, buffer, num_heads, num_key_value_heads, head_dim
        )
        if hidden_states.shape[1] == 1:
            layer_idx = buffer.layer_idx
            values = torch.cat(
                [
                    query.reshape(batch_size, -1),
                    key.reshape(batch_size, -1),
                    value.reshape(batch_size, -1),
                ],
                dim=-1,
            ).detach().float().cpu().numpy().copy()
            digests.update(
                "decode_qkv", qkv_steps[layer_idx], layer_idx, values
            )
            qkv_steps[layer_idx] += 1
        return query, key, value

    def traced_cache_layer_attention(layer_idx, query, key, value):
        output = original_cache_layer_attention(layer_idx, query, key, value)
        if query.shape[2] == 1:
            values = (
                output.detach().reshape(batch_size, -1).float().cpu().numpy().copy()
            )
            digests.update(
                "decode_attention",
                attention_steps[layer_idx],
                layer_idx,
                values,
            )
            attention_steps[layer_idx] += 1
        return output

    def traced_probe_query(layer_idx, query):
        probe = original_probe_query(layer_idx, query)
        step = correction_steps[layer_idx]
        correction_steps[layer_idx] += 1
        actual = cache.last_correction_mask[layer_idx]
        if actual is None:
            corrected = np.zeros(
                (batch_size, cache.num_kv_heads), dtype=np.bool_
            )
        else:
            corrected = (
                actual.detach()
                .reshape(batch_size, cache.num_kv_heads)
                .cpu()
                .numpy()
                .copy()
            )
        digests.update("corrections", step, layer_idx, corrected)
        return probe

    def traced_retrieval(layer_idx):
        logical = cache.last_attention_gc2cc[layer_idx]
        if logical is None:
            logical = cache.state.kv_caches[layer_idx].gc2cc
        logical = (
            logical.detach()
            .reshape(batch_size, cache.num_kv_heads, -1)
            .cpu()
            .numpy()
            .copy()
        )
        step = page_steps[layer_idx]
        page_steps[layer_idx] += 1
        digests.update("pages", step, layer_idx, logical)
        digests.update("page_sets", step, layer_idx, np.sort(logical, axis=-1))

    def traced_layer_compute(buffer, layer_idx, hidden_states, position_ids):
        output = original_layer_compute(
            buffer, layer_idx, hidden_states, position_ids
        )
        values = output[:, -1].detach().float().cpu().numpy().copy()
        if hidden_states.shape[1] > 1:
            step = hidden_events["prefill"] // cache.num_layers
            hidden_events["prefill"] += 1
            digests.update("prefill_hidden", step, layer_idx, values)
        else:
            step = hidden_events["decode"] // cache.num_layers
            hidden_events["decode"] += 1
            digests.update("decode_hidden", step, layer_idx, values)
        return output

    cache._probe_query = traced_probe_query
    cache.retrieval_trace_hook = traced_retrieval
    llm.layer_compute = traced_layer_compute
    llm.pre_attention_compute = traced_pre_attention_compute
    cache.layer_attention = traced_cache_layer_attention
    cache.state.estimate_scores = traced_estimate_scores
    try:
        logits = llm.batch_prefill(input_ids)
        for layer_idx in range(cache.config.skip_layers, cache.num_layers):
            logical = (
                cache.state.kv_caches[layer_idx]
                .gc2cc.detach()
                .reshape(batch_size, cache.num_kv_heads, -1)
                .cpu()
                .numpy()
                .copy()
            )
            digests.update("prefill_pages", 0, layer_idx, logical)
            digests.update(
                "prefill_page_sets", 0, layer_idx, np.sort(logical, axis=-1)
            )
        record_decode_components = True
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = [next_token[:, 0].detach().cpu()]
        cache.H2D()
        with _rowwise_decode_gemm(rowwise_decode_gemm, batch_size):
            for _ in range(decode_steps):
                logits = llm.inference(next_token, llm.get_ctx(next_token))
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated.append(next_token[:, 0].detach().cpu())
        cache.state.synchronize_async_recalls()
    finally:
        cache._probe_query = original_probe_query
        cache.retrieval_trace_hook = original_trace_hook
        llm.layer_compute = original_layer_compute
        llm.pre_attention_compute = original_pre_attention_compute
        cache.layer_attention = original_cache_layer_attention
        cache.state.estimate_scores = original_estimate_scores

    sparse_layers = range(cache.config.skip_layers, cache.num_layers)
    if any(page_steps[layer] != decode_steps for layer in sparse_layers):
        raise RuntimeError(f"Incomplete page trace: {page_steps}")
    if any(correction_steps[layer] != decode_steps for layer in sparse_layers):
        raise RuntimeError(f"Incomplete correction trace: {correction_steps}")
    if hidden_events["prefill"] != cache.num_layers:
        raise RuntimeError(f"Incomplete prefill hidden trace: {hidden_events}")
    if hidden_events["decode"] != decode_steps * cache.num_layers:
        raise RuntimeError(f"Incomplete decode hidden trace: {hidden_events}")
    if any(step != decode_steps for step in qkv_steps):
        raise RuntimeError(f"Incomplete decode QKV trace: {qkv_steps}")
    if any(step != decode_steps for step in attention_steps):
        raise RuntimeError(f"Incomplete decode attention trace: {attention_steps}")

    token_ids = torch.stack(generated, dim=1).tolist()
    return token_ids, digests


def _record_tokens_only(llm, input_ids, decode_steps, rowwise_decode_gemm=False):
    """Run the same fixed-step loop without callbacks or host-side trace copies."""
    cache = llm.kv_cache
    batch_size = input_ids.shape[0]
    logits = llm.batch_prefill(input_ids)
    next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [next_token[:, 0].detach().cpu()]
    cache.H2D()
    with _rowwise_decode_gemm(rowwise_decode_gemm, batch_size):
        for _ in range(decode_steps):
            logits = llm.inference(next_token, llm.get_ctx(next_token))
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_token[:, 0].detach().cpu())
    cache.state.synchronize_async_recalls()
    return torch.stack(generated, dim=1).tolist()


def run(args):
    if args.prompt_length < 1 or args.decode_steps < 1:
        raise ValueError("prompt-length and decode-steps must be positive")
    if any(index < 0 for index in args.sample_indices):
        raise ValueError("sample indices must be non-negative")
    if args.cpu_pool_gib <= 0:
        raise ValueError("cpu-pool-gib must be positive")
    if len(set(args.sample_indices)) != len(args.sample_indices):
        raise ValueError("sample indices must be distinct")

    seed_everything(args.seed)
    model_spec, model_path = resolve_model_path(args.model, args.model_path)
    corr = None if args.disable_corr else args.corr
    config = replace(
        FreeKVConfig.cpu_defaults(budget=args.budget, corr=corr),
        spec_ret=not args.no_spec_ret,
        score_impl=args.score_impl,
        recall_impl=args.recall_impl,
        cpu_pool_bytes=int(args.cpu_pool_gib * (1 << 30)),
    )
    if args.selector == "python":
        os.environ["FREEKV_PYTHON_SELECT"] = "1"
    else:
        os.environ.pop("FREEKV_PYTHON_SELECT", None)
    model_class = choose_model_class(model_spec.key)
    llm = model_class(
        model_name=model_path,
        model_key=model_spec.key,
        batch_size=len(args.sample_indices),
        device="cuda:0",
        max_length=args.prompt_length + args.decode_steps + 8,
        method="FreeKV_CPU",
        dtype=torch.bfloat16,
        sparse_budget=args.budget,
        rank=160,
        chunk_size=8,
        minference=False,
        corr=args.corr,
        freekv_config=config,
    )
    dataset = Dataset(
        args.dataset,
        llm.tokenizer,
        args.datalen,
        max(args.sample_indices) + 1,
        model_spec.key,
        data_root=args.data_root,
    )
    prompts = dataset.batch(args.sample_indices, max_length=args.prompt_length)
    if prompts.shape[-1] != args.prompt_length:
        raise RuntimeError(
            f"Expected {args.prompt_length} prompt tokens, got {prompts.shape[-1]}"
        )

    if args.token_only:
        token_ids = _record_tokens_only(
            llm,
            prompts.to(llm.device),
            args.decode_steps,
            rowwise_decode_gemm=args.rowwise_decode_gemm,
        )
        traces = None
    else:
        token_ids, traces = _record_fixed_decode(
            llm,
            prompts.to(llm.device),
            args.decode_steps,
            rowwise_decode_gemm=args.rowwise_decode_gemm,
        )
    stop_ids = _stop_token_ids(llm.tokenizer)
    samples = []
    for batch_idx, sample_index in enumerate(args.sample_indices):
        effective_ids = _effective_tokens(token_ids[batch_idx], stop_ids)
        fixed_prediction = llm.tokenizer.decode(
            token_ids[batch_idx], skip_special_tokens=True
        )
        effective_prediction = llm.tokenizer.decode(
            effective_ids, skip_special_tokens=True
        )
        ground_truth = dataset.gt[sample_index]
        samples.append(
            {
                "sample_index": sample_index,
                "source_index": dataset.source_indices[sample_index],
                "token_ids": token_ids[batch_idx],
                "effective_token_ids": effective_ids,
                "fixed_prediction": fixed_prediction,
                "effective_prediction": effective_prediction,
                "ground_truth": ground_truth,
                "score": dataset.metric(effective_prediction, ground_truth[0]),
                **({} if traces is None else traces.summary(batch_idx)),
            }
        )

    result = {
        "gpu": torch.cuda.get_device_name(llm.device),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "model": model_spec.key,
        "model_path": model_path,
        "method": "FreeKV_CPU",
        "dataset": args.dataset,
        "data_root": str(args.data_root.expanduser().resolve()),
        "datalen": args.datalen,
        "prompt_length": args.prompt_length,
        "batch_size": len(args.sample_indices),
        "sample_indices": args.sample_indices,
        "decode_steps": args.decode_steps,
        "returned_tokens": args.decode_steps + 1,
        "trace_enabled": not args.token_only,
        "rowwise_decode_gemm": args.rowwise_decode_gemm,
        "seed": args.seed,
        "freekv": {
            "budget": config.budget,
            "sink": config.sink,
            "recent": config.recent,
            "page_size": config.page_size,
            "gqa_policy": config.gqa_policy,
            "score_impl": config.score_impl,
            "selector": args.selector,
            "spec_ret": config.spec_ret,
            "spec_ret_steps": config.spec_ret_steps,
            "corr": config.corr,
            "recall_impl": config.recall_impl,
            "thread_pool_size": config.thread_pool_size,
            "n_recall_streams": config.n_recall_streams,
            "cpu_pool_bytes": config.cpu_pool_bytes,
        },
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(args):
    batched = _load(args.batched)
    if batched["batch_size"] < 2:
        raise ValueError("batched input must contain at least two distinct samples")
    batched_by_index = {
        sample["sample_index"]: sample for sample in batched["samples"]
    }
    comparisons = []
    for path in args.singles:
        single = _load(path)
        if single["batch_size"] != 1:
            raise ValueError(f"single input is not B=1: {path}")
        sample = single["samples"][0]
        sample_index = sample["sample_index"]
        if sample_index not in batched_by_index:
            raise ValueError(f"sample {sample_index} is absent from batched input")
        batch_sample = batched_by_index[sample_index]
        exact = {
            "token_ids": sample["token_ids"] == batch_sample["token_ids"],
            "effective_token_ids": (
                sample["effective_token_ids"]
                == batch_sample["effective_token_ids"]
            ),
            "fixed_prediction": (
                sample["fixed_prediction"] == batch_sample["fixed_prediction"]
            ),
            "effective_prediction": (
                sample["effective_prediction"]
                == batch_sample["effective_prediction"]
            ),
            "score": sample["score"] == batch_sample["score"],
        }
        for name in TRACE_NAMES:
            exact[name] = (
                sample[f"{name}_events"] == batch_sample[f"{name}_events"]
                and sample[f"{name}_sha256"] == batch_sample[f"{name}_sha256"]
            )
        first_differences = {}
        for name in TRACE_NAMES:
            single_events = sample.get(f"{name}_event_sha256", [])
            batch_events = batch_sample.get(f"{name}_event_sha256", [])
            limit = min(len(single_events), len(batch_events))
            first_differences[name] = next(
                (
                    index
                    for index in range(limit)
                    if single_events[index] != batch_events[index]
                ),
                None if len(single_events) == len(batch_events) else limit,
            )
        comparisons.append(
            {
                "sample_index": sample_index,
                "single": str(path),
                "exact": exact,
                "all_exact": all(exact.values()),
                "first_differences": first_differences,
                "single_score": sample["score"],
                "batched_score": batch_sample["score"],
                "single_prediction": sample["effective_prediction"],
                "batched_prediction": batch_sample["effective_prediction"],
            }
        )

    result = {
        "same_prompt_length": all(
            _load(path)["prompt_length"] == batched["prompt_length"]
            for path in args.singles
        ),
        "same_decode_steps": all(
            _load(path)["decode_steps"] == batched["decode_steps"]
            for path in args.singles
        ),
        "all_samples_exact": all(item["all_exact"] for item in comparisons),
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main(argv=None):
    args = parse_args(argv)
    if args.command == "run":
        run(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
