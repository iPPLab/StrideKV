"""Check FreeKV output and page-selection reproducibility."""

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from benchmarks.common import seed_everything
from data.dataset import Dataset
from freekv.config import FreeKVConfig
from models import choose_model_class
from models.registry import resolve_model_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run repeated trials on one visible GPU")
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--model", default="gradient_llama3")
    run.add_argument("--model-path")
    run.add_argument("--dataset", default="ruler/niah_multikey_2")
    run.add_argument("--data-root", type=Path, default=Path("data/ruler/data"))
    run.add_argument("--datalen", type=int, default=131072)
    run.add_argument("--sample-index", type=int, default=0)
    run.add_argument(
        "--prompt-length",
        type=int,
        help="Slice the selected canonical dataset record to an exact token length",
    )
    run.add_argument(
        "--gen-len",
        type=int,
        help="Override the dataset generation length for longer scheduling tests",
    )
    run.add_argument("--trials", type=int, default=5)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument(
        "--vary-seed",
        action="store_true",
        help="Use seed + trial instead of resetting every trial to the same seed",
    )
    run.add_argument(
        "--method", choices=("FreeKV_GPU", "FreeKV_CPU"), default="FreeKV_GPU"
    )
    run.add_argument("--budget", type=int)
    run.add_argument("--corr", type=float, default=0.8)
    run.add_argument(
        "--gqa-policy",
        choices=("maxQ", "avgQ", "maxS", "avgS", "maxSM", "avgSM"),
    )
    run.add_argument("--score-impl", choices=("python", "cuda"))
    run.add_argument(
        "--recall-impl",
        choices=("arkvale", "torch_cpy", "cuda_cpy", "zero_copy"),
    )
    run.add_argument("--thread-pool-size", type=int)
    run.add_argument("--n-recall-streams", type=int)
    run.add_argument(
        "--validate-recall",
        action="store_true",
        help="Compare every recalled middle page with its pinned-CPU source",
    )

    compare = subparsers.add_parser("compare", help="Compare run directories")
    compare.add_argument("--inputs", type=Path, nargs="+", required=True)
    compare.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _correction_mask(cache, layer_idx, current):
    corrected = np.zeros(cache.num_kv_heads, dtype=np.bool_)
    if (
        cache.config.corr is None
        or cache.q_count[layer_idx] < cache.config.spec_ret_steps
    ):
        return corrected
    past = cache.q_cache[layer_idx][
        :, cache.q_ptr[layer_idx] : cache.q_ptr[layer_idx] + 1
    ]
    similarity = torch.nn.functional.cosine_similarity(
        current, past, dim=-1
    ).reshape(cache.batch_size, 1, cache.num_kv_heads, -1)
    if cache.config.corr_group == "max":
        similarity = similarity.max(dim=-1).values
    else:
        similarity = similarity.mean(dim=-1)
    return (
        similarity.lt(cache.config.corr)
        .detach()
        .squeeze(0)
        .squeeze(0)
        .cpu()
        .numpy()
        .copy()
    )


def _trace_gpu_trial(cache, page_events, correction_events):
    page_steps = [0] * cache.num_layers
    correction_steps = [0] * cache.num_layers
    original_selected_kv = cache._selected_kv
    original_probe_query = cache._probe_query

    def traced_probe_query(layer_idx, query, *, apply_correction=True):
        probe = original_probe_query(
            layer_idx, query, apply_correction=apply_correction
        )
        step = correction_steps[layer_idx]
        correction_steps[layer_idx] += 1
        corrected = (
            _correction_mask(cache, layer_idx, query.transpose(1, 2))
            if apply_correction
            else np.zeros(cache.num_kv_heads, dtype=np.bool_)
        )
        correction_events.append((step, layer_idx, corrected))
        return probe

    def traced_selected_kv(layer_idx, probe):
        result = original_selected_kv(layer_idx, probe)
        step = page_steps[layer_idx]
        page_steps[layer_idx] += 1
        selected = (
            cache.selected_pages[layer_idx]
            .detach()
            .squeeze(0)
            .cpu()
            .numpy()
            .copy()
        )
        page_events.append((step, layer_idx, selected))
        return result

    cache._probe_query = traced_probe_query
    cache._selected_kv = traced_selected_kv

    def restore():
        cache._probe_query = original_probe_query
        cache._selected_kv = original_selected_kv

    return page_steps, correction_steps, restore


def _validate_cpu_recall(cache, layer_idx, logical_pages=None):
    state = cache.state
    gpu_cache = state.kv_caches[layer_idx]
    cpu_cache = state.cpu_kv_caches[layer_idx]
    middle_end = gpu_cache.budget - state.n_win_pages
    for batch_idx in range(gpu_cache.batch_size):
        physical = gpu_cache.c2p[batch_idx, :middle_end].to(torch.long)
        for head_idx in range(cache.num_kv_heads):
            mapping = gpu_cache.gc2cc if logical_pages is None else logical_pages
            logical = mapping[
                batch_idx, head_idx, :middle_end
            ].to(torch.long)
            cpu_physical = cpu_cache.c2p[batch_idx].gather(0, logical.cpu())
            gpu_values = gpu_cache.buffer[physical, :, :, head_idx, :]
            cpu_values = cpu_cache.buffer[cpu_physical, head_idx]
            if not torch.equal(gpu_values.cpu(), cpu_values):
                different = gpu_values.cpu().ne(cpu_values)
                first = torch.nonzero(different, as_tuple=False)[0].tolist()
                raise RuntimeError(
                    "FreeKV_CPU recall mismatch at "
                    f"layer={layer_idx}, batch={batch_idx}, head={head_idx}, "
                    f"resident_slot={first[0]}, element={first[1:]}"
                )


def _trace_cpu_trial(
    cache, page_events, correction_events, *, validate_recall=False
):
    page_steps = [0] * cache.num_layers
    correction_steps = [0] * cache.num_layers
    original_probe_query = cache._probe_query
    original_trace_hook = cache.retrieval_trace_hook

    def traced_probe_query(layer_idx, query):
        probe = original_probe_query(layer_idx, query)
        step = correction_steps[layer_idx]
        correction_steps[layer_idx] += 1
        actual = cache.last_correction_mask[layer_idx]
        corrected = (
            np.zeros(cache.num_kv_heads, dtype=np.bool_)
            if actual is None
            else actual.detach().reshape(-1).cpu().numpy().copy()
        )
        correction_events.append((step, layer_idx, corrected))
        return probe

    def traced_retrieval(layer_idx):
        logical_source = cache.last_attention_gc2cc[layer_idx]
        if logical_source is None:
            logical_source = cache.state.kv_caches[layer_idx].gc2cc
        if validate_recall:
            _validate_cpu_recall(cache, layer_idx, logical_source)
        step = page_steps[layer_idx]
        page_steps[layer_idx] += 1
        # gc2cc maps every resident physical slot to its logical CPU page ID.
        logical_pages = (
            logical_source.detach()
            .squeeze(0)
            .cpu()
            .numpy()
            .copy()
        )
        page_events.append((step, layer_idx, logical_pages))

    cache._probe_query = traced_probe_query
    cache.retrieval_trace_hook = traced_retrieval

    def restore():
        cache._probe_query = original_probe_query
        cache.retrieval_trace_hook = original_trace_hook

    return page_steps, correction_steps, restore


def _trace_trial(llm, prompt, gen_len, *, validate_recall=False):
    cache = llm.kv_cache
    page_events = []
    correction_events = []
    prefill_hidden = []
    decode_hidden = []
    if hasattr(cache, "state"):
        page_steps, correction_steps, restore = _trace_cpu_trial(
            cache,
            page_events,
            correction_events,
            validate_recall=validate_recall,
        )
    else:
        page_steps, correction_steps, restore = _trace_gpu_trial(
            cache, page_events, correction_events
        )
    original_layer_compute = llm.layer_compute

    def traced_layer_compute(buffer, layer_idx, hidden_states, position_ids):
        output = original_layer_compute(
            buffer, layer_idx, hidden_states, position_ids
        )
        if hidden_states.shape[1] > 1:
            prefill_hidden.append(
                output[:, -1].detach().float().cpu().numpy().copy()
            )
        else:
            decode_hidden.append(output[:, -1].detach().float().cpu().numpy().copy())
        return output

    llm.layer_compute = traced_layer_compute
    try:
        prediction = llm.generate(
            prompt.to(llm.device),
            gen_len=gen_len,
            top_p=1.0,
            temperature=0.0,
        )[0]
    finally:
        llm.layer_compute = original_layer_compute
        restore()

    sparse_layers = range(cache.config.skip_layers, cache.num_layers)
    decode_steps = max((page_steps[layer] for layer in sparse_layers), default=0)
    if any(page_steps[layer] != decode_steps for layer in sparse_layers):
        raise RuntimeError(f"Incomplete FreeKV page trace: {page_steps}")
    if any(correction_steps[layer] != decode_steps for layer in sparse_layers):
        raise RuntimeError(f"Incomplete correction trace: {correction_steps}")

    page_budget = (
        cache.state.layer2budget[cache.config.skip_layers]
        if hasattr(cache, "state")
        else cache.config.retrieval_pages
    )
    pages = np.full(
        (decode_steps, cache.num_layers, cache.num_kv_heads, page_budget),
        -1,
        dtype=np.int64,
    )
    corrections = np.zeros(
        (decode_steps, cache.num_layers, cache.num_kv_heads), dtype=np.bool_
    )
    page_seen = np.zeros((decode_steps, cache.num_layers), dtype=np.bool_)
    correction_seen = np.zeros_like(page_seen)
    for step, layer_idx, selected in page_events:
        pages[step, layer_idx] = selected
        page_seen[step, layer_idx] = True
    for step, layer_idx, corrected in correction_events:
        corrections[step, layer_idx] = corrected
        correction_seen[step, layer_idx] = True
    if not page_seen[:, cache.config.skip_layers :].all():
        raise RuntimeError("Page trace is missing a sparse layer event")
    if not correction_seen[:, cache.config.skip_layers :].all():
        raise RuntimeError("Correction trace is missing a sparse layer event")
    if len(prefill_hidden) != cache.num_layers:
        raise RuntimeError(
            f"Expected {cache.num_layers} prefill layer states, got {len(prefill_hidden)}"
        )
    expected_decode_layers = decode_steps * cache.num_layers
    if len(decode_hidden) != expected_decode_layers:
        raise RuntimeError(
            f"Expected {expected_decode_layers} decode layer states, "
            f"got {len(decode_hidden)}"
        )
    return (
        prediction,
        pages,
        np.sort(pages, axis=-1),
        corrections,
        np.concatenate(prefill_hidden, axis=0),
        np.concatenate(decode_hidden, axis=0).reshape(
            decode_steps, cache.num_layers, -1
        ),
    )


def run_trials(args):
    if args.trials < 1:
        raise ValueError("trials must be positive")
    if args.sample_index < 0:
        raise ValueError("sample-index must be non-negative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    model_spec, model_path = resolve_model_path(args.model, args.model_path)
    budget = args.budget
    if budget is None:
        budget = 2048
    config_factory = (
        FreeKVConfig.gpu_defaults
        if args.method == "FreeKV_GPU"
        else FreeKVConfig.cpu_defaults
    )
    config = config_factory(budget=budget, corr=args.corr)
    config = replace(
        config,
        **{
            key: value
            for key, value in {
                "gqa_policy": args.gqa_policy,
                "score_impl": args.score_impl,
                "recall_impl": args.recall_impl,
                "thread_pool_size": args.thread_pool_size,
                "n_recall_streams": args.n_recall_streams,
            }.items()
            if value is not None
        },
    )
    model_class = choose_model_class(model_spec.key)
    llm = model_class(
        model_name=model_path,
        model_key=model_spec.key,
        batch_size=1,
        device="cuda:0",
        max_length=args.datalen + 2048,
        method=args.method,
        dtype=torch.bfloat16,
        sparse_budget=budget,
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
        args.sample_index + 1,
        model_spec.key,
        data_root=args.data_root,
    )
    prompt, ground_truth = dataset[args.sample_index]
    if args.prompt_length is not None:
        if args.prompt_length < 1:
            raise ValueError("prompt-length must be positive")
        prompt = dataset.batch(
            [args.sample_index], max_length=args.prompt_length
        )
        if prompt.shape[-1] != args.prompt_length:
            raise RuntimeError(
                f"Expected {args.prompt_length} prompt tokens, got {prompt.shape[-1]}"
            )
    gen_len = dataset.gen_len if args.gen_len is None else args.gen_len
    if gen_len < 1:
        raise ValueError("gen-len must be positive")

    summaries = []
    for trial in range(args.trials):
        trial_seed = args.seed + trial if args.vary_seed else args.seed
        seed_everything(trial_seed)
        (
            prediction,
            pages,
            page_sets,
            corrections,
            prefill_hidden,
            decode_hidden,
        ) = _trace_trial(
            llm,
            prompt,
            gen_len,
            validate_recall=args.validate_recall,
        )
        archive = args.output_dir / f"trial_{trial:02d}.npz"
        np.savez_compressed(
            archive,
            pages=pages,
            page_sets=page_sets,
            corrections=corrections,
            prefill_hidden=prefill_hidden,
            decode_hidden=decode_hidden,
        )
        summary = {
            "trial": trial,
            "seed": trial_seed,
            "prediction": prediction,
            "ground_truth": ground_truth,
            "score": dataset.metric(prediction, ground_truth[0]),
            "decode_steps": int(pages.shape[0]),
            "pages_shape": list(pages.shape),
            "pages_sha256": digest(pages),
            "page_sets_sha256": digest(page_sets),
            "corrections_sha256": digest(corrections),
            "prefill_hidden_sha256": digest(prefill_hidden),
            "decode_hidden_sha256": digest(decode_hidden),
            "corrected_kv_heads": int(corrections.sum()),
            "correction_slots": int(corrections[:, config.skip_layers :].size),
            "archive": archive.name,
        }
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    metadata = {
        "gpu": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "model": model_spec.key,
        "model_path": model_path,
        "dataset": args.dataset,
        "datalen": args.datalen,
        "prompt_length": int(prompt.shape[-1]),
        "gen_len": gen_len,
        "sample_index": args.sample_index,
        "method": args.method,
        "budget": budget,
        "attended_tokens": config.attended_tokens,
        "sink": config.sink,
        "recent": config.recent,
        "page_size": config.page_size,
        "gqa_policy": config.gqa_policy,
        "score_impl": config.score_impl,
        "recall_impl": config.recall_impl,
        "thread_pool_size": config.thread_pool_size,
        "n_recall_streams": config.n_recall_streams,
        "corr": config.corr,
        "spec_ret_steps": config.spec_ret_steps,
        "skip_layers": config.skip_layers,
        "base_seed": args.seed,
        "vary_seed": args.vary_seed,
        "validate_recall": args.validate_recall,
        "trials": summaries,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def compare_trials(args):
    trials = []
    for input_dir in args.inputs:
        metadata = json.loads((input_dir / "summary.json").read_text(encoding="utf-8"))
        for summary in metadata["trials"]:
            archive = np.load(input_dir / summary["archive"])
            trials.append(
                {
                    "run": input_dir.name,
                    "trial": summary["trial"],
                    "prediction": summary["prediction"],
                    "score": summary["score"],
                    "pages": archive["pages"],
                    "page_sets": archive["page_sets"],
                    "corrections": archive["corrections"],
                    "prefill_hidden": archive["prefill_hidden"],
                    "decode_hidden": archive["decode_hidden"],
                }
            )
    if not trials:
        raise ValueError("No trials found")

    reference = trials[0]
    comparisons = []
    for trial in trials:
        same_shape = trial["pages"].shape == reference["pages"].shape
        page_mismatches = (
            int(np.count_nonzero(trial["pages"] != reference["pages"]))
            if same_shape
            else None
        )
        page_set_shape = trial["page_sets"].shape == reference["page_sets"].shape
        page_set_mismatches = (
            int(np.count_nonzero(trial["page_sets"] != reference["page_sets"]))
            if page_set_shape
            else None
        )
        correction_shape = (
            trial["corrections"].shape == reference["corrections"].shape
        )
        correction_mismatches = (
            int(
                np.count_nonzero(
                    trial["corrections"] != reference["corrections"]
                )
            )
            if correction_shape
            else None
        )
        prefill_shape = (
            trial["prefill_hidden"].shape == reference["prefill_hidden"].shape
        )
        prefill_mismatch = None
        first_prefill_mismatch_layer = None
        if prefill_shape:
            different = trial["prefill_hidden"] != reference["prefill_hidden"]
            prefill_mismatch = int(np.count_nonzero(different))
            rows = np.flatnonzero(np.any(different, axis=-1))
            if rows.size:
                first_prefill_mismatch_layer = int(rows[0])
        decode_shape = trial["decode_hidden"].shape == reference["decode_hidden"].shape
        decode_mismatch = None
        first_decode_mismatch = None
        if decode_shape:
            different = trial["decode_hidden"] != reference["decode_hidden"]
            decode_mismatch = int(np.count_nonzero(different))
            positions = np.argwhere(np.any(different, axis=-1))
            if positions.size:
                first_decode_mismatch = [int(value) for value in positions[0]]
        comparisons.append(
            {
                "run": trial["run"],
                "trial": trial["trial"],
                "same_prediction": trial["prediction"] == reference["prediction"],
                "same_score": trial["score"] == reference["score"],
                "same_page_shape": same_shape,
                "page_mismatches": page_mismatches,
                "same_page_set_shape": page_set_shape,
                "page_set_mismatches": page_set_mismatches,
                "same_correction_shape": correction_shape,
                "correction_mismatches": correction_mismatches,
                "same_prefill_shape": prefill_shape,
                "prefill_hidden_mismatches": prefill_mismatch,
                "first_prefill_mismatch_layer": first_prefill_mismatch_layer,
                "same_decode_shape": decode_shape,
                "decode_hidden_mismatches": decode_mismatch,
                "first_decode_mismatch_step_layer": first_decode_mismatch,
            }
        )

    result = {
        "reference": {"run": reference["run"], "trial": reference["trial"]},
        "runs": len(args.inputs),
        "trials": len(trials),
        "all_predictions_equal": all(item["same_prediction"] for item in comparisons),
        "all_scores_equal": all(item["same_score"] for item in comparisons),
        "all_page_arrays_bitwise_equal": all(
            item["same_page_shape"] and item["page_mismatches"] == 0
            for item in comparisons
        ),
        "all_page_sets_bitwise_equal": all(
            item["same_page_set_shape"] and item["page_set_mismatches"] == 0
            for item in comparisons
        ),
        "all_correction_arrays_bitwise_equal": all(
            item["same_correction_shape"] and item["correction_mismatches"] == 0
            for item in comparisons
        ),
        "all_prefill_hidden_bitwise_equal": all(
            item["same_prefill_shape"] and item["prefill_hidden_mismatches"] == 0
            for item in comparisons
        ),
        "all_decode_hidden_bitwise_equal": all(
            item["same_decode_shape"] and item["decode_hidden_mismatches"] == 0
            for item in comparisons
        ),
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main(argv=None):
    args = parse_args(argv)
    if args.command == "run":
        run_trials(args)
    else:
        compare_trials(args)


if __name__ == "__main__":
    main()
