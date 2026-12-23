"""Render real adjacent-query working-set retention on the remote CPU host.

This script consumes completed retrieval-overlap records. It does not load a
model, infer missing samples, or construct illustrative measurements. All
aggregates are recomputed from recorded intersection counts. The example is
selected by distance to the overall median, never by maximum overlap.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


BLUE = "#0072B2"
ORANGE = "#D55E00"
RESIDENT = "#737373"
LAG_COLORS = (BLUE, ORANGE, "#009E73", "#CC79A7")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def resolve_path(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def checked_path(root, entry, path_key, hash_key):
    require(path_key in entry and hash_key in entry, f"Missing {path_key}/{hash_key}")
    path = resolve_path(root, entry[path_key])
    require(path.is_file(), f"Missing recorded artifact: {path}")
    require(digest(path) == entry[hash_key], f"Recorded artifact changed: {path}")
    return path


def read_array(payload, name, shape=None, kind=None):
    require(name in payload, f"Missing array: {name}")
    value = payload[name]
    if shape is not None:
        require(tuple(value.shape) == tuple(shape), f"Unexpected shape of {name}: {value.shape}")
    if kind is not None:
        require(value.dtype.kind in kind, f"Unexpected dtype of {name}: {value.dtype}")
    return value


def request_means(values, valid):
    """values[B,lag,start,layer,head], valid[B,start]."""
    batch, lags, _, layers, heads = values.shape
    by_layer_head = np.full((batch, layers, heads, lags), np.nan, dtype=np.float64)
    by_request = np.full((batch, lags), np.nan, dtype=np.float64)
    for request in range(batch):
        if valid[request].any():
            means = values[request][:, valid[request]].mean(axis=1)
            by_layer_head[request] = means.transpose(1, 2, 0)
            by_request[request] = means.mean(axis=(1, 2))
    return by_request, by_layer_head


def finite_json(value):
    if isinstance(value, dict):
        return {str(key): finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def merged_intervals(token_positions):
    """Return exact contiguous integer ranges, without binning or gap filling."""
    positions = np.unique(np.asarray(token_positions, dtype=np.int64))
    if not len(positions):
        return []
    boundaries = np.flatnonzero(np.diff(positions) != 1) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries - 1, len(positions) - 1]
    return [(int(positions[start]), int(positions[end] - positions[start] + 1))
            for start, end in zip(starts, ends)]


def expand_chunks(chunks, chunk_size):
    return (np.asarray(chunks, dtype=np.int64)[:, None] * chunk_size
            + np.arange(chunk_size, dtype=np.int64)[None, :]).reshape(-1)


def setup_plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 10, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .65, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.facecolor": "white"})
    return plt


def save_figure(fig, output, stem):
    result = {}
    for extension in ("pdf", "svg", "png"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.06)
        result[extension] = {"path": str(path), "sha256": digest(path)}
    return result


def strip_panel(ax, example, title=True, large=False):
    from matplotlib.patches import Patch
    common = np.asarray(example["common_dynamic_tokens"])
    previous = np.asarray(example["earlier_only_dynamic_tokens"])
    following = np.asarray(example["later_only_dynamic_tokens"])
    positions = (np.asarray(example["earlier_resident_tokens"]),
                 np.asarray(example["later_resident_tokens"]))
    xmax = example["later_total_sequence_length"]
    height = .27
    for y, changed, resident in ((1, previous, positions[0]), (0, following, positions[1])):
        ax.broken_barh([(0, xmax)], (y - height / 2, height),
                      facecolors="white", edgecolors="#AFAFAF", linewidth=.5, zorder=0)
        for tokens, color in ((common, BLUE), (changed, ORANGE), (resident, RESIDENT)):
            ax.broken_barh(merged_intervals(tokens), (y - height / 2, height),
                          facecolors=color, edgecolors="none", linewidth=0, zorder=2)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-.47, 1.6)
    ax.set_yticks([1, 0], [r"$q_t$", r"$q_{t+1}$"])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_position(("data", -.37))
    ticks = sorted(set([0, *range(4096, example["prompt_length"], 4096),
                        example["prompt_length"]]))
    ax.set_xticks(ticks, [f"{value:,}" for value in ticks])
    ax.set_xlabel("Absolute token position", labelpad=6)
    if title:
        ax.set_title("(a) Adjacent query working sets", loc="left", fontweight="bold", pad=19)
    subtitle = (f"request {example['global_request_index']} · layer {example['layer'] + 1} · "
        f"KV head {example['kv_head'] + 1} · t = {example['earlier_step']}\n"
        f"Full retention {100 * example['full_retention']:.1f}%  |  "
        f"Retrieved-history overlap {100 * example['dynamic_overlap']:.1f}%")
    ax.text(0, 1.03 if large else 1.51, subtitle,
            transform=ax.transAxes if large else ax.get_yaxis_transform(),
            ha="left", va="bottom" if large else "top", fontsize=9 if large else 8)
    legend = [Patch(facecolor=BLUE, label="Shared retrieved"),
              Patch(facecolor=ORANGE, label="Changed retrieved"),
              Patch(facecolor=RESIDENT, label="Resident + generated")]
    ax.legend(handles=legend, ncol=3, frameon=False, fontsize=8 if large else 7,
              loc="upper left", bbox_to_anchor=(-.01, -.25), handlelength=1.2,
              handletextpad=.4, columnspacing=.9, borderaxespad=0)


def lag_panel(ax, summary, show_random=False):
    lags = np.asarray(summary["lags"])
    full = np.asarray(summary["full_request_balanced_mean"]) * 100
    dynamic = np.asarray(summary["dynamic_request_balanced_mean"]) * 100
    low = np.asarray(summary["full_request_p10"]) * 100
    high = np.asarray(summary["full_request_p90"]) * 100
    ax.fill_between(lags, low, high, color=BLUE, alpha=.16, linewidth=0,
                    label="Full-set request P10-P90")
    ax.plot(lags, full, "o-", color=BLUE, linewidth=1.6, markersize=4,
            label="Full working-set retention")
    ax.plot(lags, dynamic, "s--", color="#858585", linewidth=1.2, markersize=3.2,
            label="Retrieved-history overlap")
    for lag, value in zip(lags, full):
        offset = -12 if value >= 95 else 7
        ax.annotate(f"{value:.1f}%", (lag, value), textcoords="offset points",
                    xytext=(0, offset), ha="center", fontsize=8, color=BLUE)
    if show_random:
        reference = np.asarray(summary["full_uniform_retrieval_expectation"]) * 100
        ax.plot(lags, reference, ":", color="#B6B6B6", linewidth=.9,
                label="Uniform retrieval + resident KV")
    ax.set_title("(b) Retention across query distances", loc="left", fontweight="bold", pad=19)
    ax.set_xticks(lags)
    ax.set_xlim(float(lags.min()) - .2, float(lags.max()) + .2)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Retained / overlapping states (%)")
    ax.set_xlabel(r"Query distance $\Delta$")
    ax.grid(axis="y", color="#E6E6E6", linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=7, handlelength=1.8,
              borderaxespad=.3, labelspacing=.5)


def figures(summary, example, output, show_random=False):
    plt = setup_plotting()
    fig = plt.figure(figsize=(8.4, 3.0))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.6, 1), wspace=.35,
                           left=.055, right=.99, bottom=.25, top=.81)
    strip_panel(fig.add_subplot(grid[0, 0]), example)
    lag_panel(fig.add_subplot(grid[0, 1]), summary, show_random)
    outputs = {"main": save_figure(fig, output, "retrieval_overlap_combined")}
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12.0, 2.6))
    fig.subplots_adjust(left=.055, right=.99, bottom=.32, top=.78)
    strip_panel(ax, example, title=False, large=True)
    outputs["expanded_strips"] = save_figure(fig, output, "retrieval_overlap_strips")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.7), sharex=True)
    layers = np.arange(1, summary["num_layers"] + 1)
    for ax, field, label in zip(axes,
            ("full_request_balanced_by_layer", "dynamic_request_balanced_by_layer"),
            ("Full working-set retention (%)", "Retrieved-history overlap (%)")):
        values = np.asarray(summary[field]) * 100
        for index, (lag, color) in enumerate(zip(summary["lags"], LAG_COLORS)):
            ax.plot(layers, values[:, index], color=color, linewidth=1.35,
                    marker="o", markersize=2.4, label=rf"$\Delta={lag}$")
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel(label, fontsize=8)
        ax.grid(axis="y", color="#E6E6E6", linewidth=.6)
        ax.set_xlim(1, summary["num_layers"])
    axes[0].legend(ncol=4, loc="lower left", frameon=False, fontsize=8)
    axes[0].set_title("Layer dependence under the same request population", loc="left", fontsize=10)
    axes[-1].set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    axes[-1].set_xlabel("Transformer layer")
    fig.tight_layout(h_pad=1.3)
    outputs["by_layer"] = save_figure(fig, output, "retrieval_overlap_by_layer")
    plt.close(fig)
    return outputs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--show-random-reference", action="store_true",
        help="Show the analytical full-set expectation for independent uniform dynamic retrieval")
    return parser.parse_args(argv)


def load_group(root, entry, args):
    json_path = checked_path(root, entry, "path", "sha256")
    group = json.loads(json_path.read_text())
    require(group.get("status") == group.get("stage") == "completed", "Incomplete group")
    require(group.get("valid_for_speed_conclusions") is False, "Wrong experiment type")
    require(group["recorded_selector_validation"]["all_layer_steps_fresh"] is True,
            "The recorded sets are not verified fresh selections")
    validation = group["validation"]
    require(validation["method_or_kernel_hooks_installed"] is False, "Unexpected model instrumentation")
    if validation["required"]:
        require(validation["argmax_equal"] is True and validation["first_divergence"] is None,
                "The recording-control replay did not pass")
    for field in ("batch_size", "population_size", "prompt_length", "budget", "chunk_size",
                  "warmup_steps", "sample_steps", "lags"):
        require(group["args"][field] == args[field], f"Group parameter differs: {field}")
    paths = {}
    for label in ("raw", "overlap"):
        artifact = group["artifacts"][label]
        paths[label] = checked_path(root, artifact, "path", "sha256")
        require(entry["artifacts"][label] == artifact, "Manifest/group artifact identities differ")
    cache = group["cache"]
    require(cache["method"] == "ShadowKV_CPU" and cache["type"] == "ShadowKVCache_CPU",
            "Expected the unchanged ShadowKV CPU baseline")
    batch, layers, heads = args["batch_size"], cache["num_layers"], cache["num_kv_heads"]
    k, chunk, prompt = cache["select_sets"], cache["chunk_size"], args["prompt_length"]
    c, o = cache["candidate_chunks"], cache["outlier_chunks"]
    history, local = cache["historical_chunks"], cache["local_tokens"]
    require(k * chunk == args["budget"] and c + o == history, "Cache geometry mismatch")
    require(local == prompt - history * chunk, "Resident tail geometry mismatch")
    with np.load(paths["raw"], allow_pickle=False) as raw, np.load(paths["overlap"], allow_pickle=False) as ov:
        lags = read_array(raw, "lags", kind="iu")
        starts = read_array(raw, "start_steps", kind="iu")
        steps = read_array(raw, "step_indices", kind="iu")
        require(lags.tolist() == [1, 2, 3, 4] == args["lags"], "The figure requires lags 1,2,3,4")
        require(starts.tolist() == list(range(args["warmup_steps"],
            args["warmup_steps"] + args["sample_steps"])), "Unexpected sample origins")
        total = len(steps)
        require(steps.tolist() == list(range(total)), "Query steps must be absolute contiguous decode indices")
        require(starts[-1] + lags[-1] < total, "Missing lag endpoint")
        ids = read_array(raw, "global_request_indices", (batch,), "iu")
        require(ids.tolist() == group["global_request_indices"], "Request identities differ")
        valid = read_array(raw, "valid_query_mask", (batch, total), "b")
        shared = read_array(raw, "shared_start_valid", (batch, len(starts)), "b")
        expected_shared = valid[:, starts].copy()
        for lag in lags:
            expected_shared &= valid[:, starts + lag]
        require(np.array_equal(shared, expected_shared), "Shared EOS-valid origins mismatch")
        prefix = read_array(raw, "prefix_tokens", (batch, total + 1), "iu")
        eos_mask = np.isin(prefix, group["eos"]["eos_token_ids"])
        expected_valid = ~np.cumsum(eos_mask, axis=1).astype(bool)[:, :-1]
        require(np.array_equal(valid, expected_valid), "Query validity does not match consumed EOS/EOT prefix")
        candidates = read_array(raw, "candidate_chunk_ids", (batch, layers, heads, c), "iu")
        outliers = read_array(raw, "outlier_chunk_ids", (batch, layers, heads, o), "iu")
        combined = np.concatenate((candidates, outliers), axis=-1)
        require(np.array_equal(np.sort(combined, axis=-1),
            np.broadcast_to(np.arange(history), combined.shape)),
            "Candidate/outlier indices do not exactly partition the historical chunks")
        local_positions = read_array(raw, "local_token_positions", (local,), "iu")
        require(np.array_equal(local_positions, np.arange(history * chunk, prompt)),
                "Local resident positions differ from the actual prompt tail")
        generated = read_array(raw, "generated_counts", (total,), "iu")
        offsets = read_array(raw, "kv_offsets", (total,), "iu")
        ranges = read_array(raw, "generated_token_ranges", (total, 2), "iu")
        sizes = read_array(raw, "full_working_set_sizes", (total,), "iu")
        require(np.array_equal(generated, steps + 1), "Current-query append count is not t+1")
        require(np.array_equal(offsets, prompt + generated), "Runtime KV offset disagrees with appended tokens")
        require(np.array_equal(ranges[:, 0], np.full(total, prompt))
                and np.array_equal(ranges[:, 1], offsets), "Generated-token ranges are not [L,L+gen)")
        resident = o * chunk + local + generated
        require(np.array_equal(read_array(raw, "resident_token_counts", (total,), "iu"), resident),
                "Recorded resident-token counts disagree with the retained regions")
        require(np.array_equal(sizes, k * chunk + resident), "Full working-set denominator mismatch")
        shape = (batch, len(lags), len(starts), layers, heads)
        count = read_array(ov, "intersection_counts", shape, "iu").astype(np.int64)
        require(np.all((count >= 0) & (count <= k)), "Invalid dynamic intersection counts")
        require(np.array_equal(read_array(ov, "shared_start_valid", shared.shape, "b"), shared),
                "Raw/overlap validity differs")
        require(np.array_equal(read_array(ov, "start_steps"), starts)
                and np.array_equal(read_array(ov, "lags"), lags), "Raw/overlap coordinates differ")
        dynamic = count.astype(np.float64) / k
        np.testing.assert_allclose(read_array(ov, "overlap_fraction", shape), dynamic, rtol=0, atol=1e-7)
        dynamic_jaccard = count / (2 * k - count)
        np.testing.assert_allclose(read_array(ov, "jaccard", shape), dynamic_jaccard, rtol=0, atol=1e-7)
        expected_full_count = count * chunk + resident[starts][None, None, :, None, None]
        full_count = read_array(ov, "full_intersection_tokens", shape, "iu")
        require(np.array_equal(full_count, expected_full_count), "Full-set intersection formula mismatch")
        earlier_size = sizes[starts][None, None, :, None, None]
        later_size = np.stack([sizes[starts + lag] for lag in lags])[None, :, :, None, None]
        full = full_count.astype(np.float64) / earlier_size
        full_jaccard = full_count / (earlier_size + later_size - full_count)
        np.testing.assert_allclose(read_array(ov, "full_retention", shape), full, rtol=0, atol=1e-7)
        np.testing.assert_allclose(read_array(ov, "full_jaccard", shape), full_jaccard, rtol=0, atol=1e-7)
        dynamic_request, dynamic_head = request_means(dynamic, shared)
        full_request, full_head = request_means(full, shared)
        np.testing.assert_allclose(read_array(ov, "per_request_lag_mean"), dynamic_request,
                                   rtol=0, atol=1e-7, equal_nan=True)
        np.testing.assert_allclose(read_array(ov, "per_request_layer_head_lag_mean"), dynamic_head,
                                   rtol=0, atol=1e-7, equal_nan=True)
        np.testing.assert_allclose(read_array(ov, "full_per_request_lag_mean"), full_request,
                                   rtol=0, atol=1e-7, equal_nan=True)
        np.testing.assert_allclose(read_array(ov, "full_per_request_layer_head_lag_mean"), full_head,
                                   rtol=0, atol=1e-7, equal_nan=True)
        jaccard_request, _ = request_means(full_jaccard, shared)
        # Use exactly the same eligible origins as the four-lag curves.
        adjacent_valid = shared.copy()
        adjacent = full[:, 0].copy()
        eligible = shared.any(axis=1)
        uniform_full = (chunk * k * k / c + resident[starts]) / sizes[starts]
        null_means = np.full(batch, np.nan)
        resident_means = np.full(batch, np.nan)
        for index in np.flatnonzero(eligible):
            null_means[index] = uniform_full[shared[index]].mean()
            resident_means[index] = (resident[starts] / sizes[starts])[shared[index]].mean()
        return {"group_index": group["group_index"], "json_path": str(json_path),
            "raw_path": str(paths["raw"]), "overlap_path": str(paths["overlap"]),
            "group": group, "cache": cache, "ids": ids.copy(), "starts": starts.copy(),
            "lags": lags.copy(), "valid_origin_counts": shared.sum(1),
            "full_request": full_request, "dynamic_request": dynamic_request,
            "full_layer": full_head.mean(2), "dynamic_layer": dynamic_head.mean(2),
            "full_jaccard_request": jaccard_request, "adjacent_values": adjacent,
            "adjacent_valid": adjacent_valid, "null_full_request": null_means,
            "null_dynamic_request": np.where(eligible, k / c, np.nan),
            "resident_fraction_request": resident_means,
            "all_checks_passed": True}


def make_example(record, coordinate, cohort_median):
    local_request, start_index, layer, head = map(int, coordinate)
    step = int(record["starts"][start_index])
    cache = record["cache"]
    k, chunk = cache["select_sets"], cache["chunk_size"]
    with np.load(record["raw_path"], allow_pickle=False) as raw:
        selected = raw["selected_chunk_ids"]
        earlier_chunks = selected[local_request, step, layer, head].astype(np.int64)
        later_chunks = selected[local_request, step + 1, layer, head].astype(np.int64)
        require(len(np.unique(earlier_chunks)) == len(np.unique(later_chunks)) == k,
                "Representative selection has missing or duplicated chunks")
        candidates = raw["candidate_chunk_ids"][local_request, layer, head]
        require(np.isin(earlier_chunks, candidates).all() and np.isin(later_chunks, candidates).all(),
                "Representative includes a non-candidate historical chunk")
        outliers = expand_chunks(raw["outlier_chunk_ids"][local_request, layer, head], chunk)
        local = raw["local_token_positions"]
        ranges = raw["generated_token_ranges"]
        earlier_resident = np.concatenate((outliers, local, np.arange(*ranges[step])))
        later_resident = np.concatenate((outliers, local, np.arange(*ranges[step + 1])))
        earlier_dynamic = expand_chunks(earlier_chunks, chunk)
        later_dynamic = expand_chunks(later_chunks, chunk)
        require(not len(np.intersect1d(earlier_dynamic, earlier_resident))
                and not len(np.intersect1d(later_dynamic, later_resident)),
                "Retrieved and resident regions overlap")
        common = np.intersect1d(earlier_dynamic, later_dynamic)
        earlier_only = np.setdiff1d(earlier_dynamic, later_dynamic)
        later_only = np.setdiff1d(later_dynamic, earlier_dynamic)
        earlier_full = np.union1d(earlier_dynamic, earlier_resident)
        later_full = np.union1d(later_dynamic, later_resident)
        intersection = np.intersect1d(earlier_full, later_full)
        full_retention = len(intersection) / len(earlier_full)
        require(math.isclose(full_retention,
            float(record["adjacent_values"][local_request, start_index, layer, head]),
            abs_tol=1e-14, rel_tol=0), "Representative raw sets disagree with its reported retention")
        identity = record["group"]["inputs"]["records"][local_request]
        return {"selection_rule": "Nearest full-retention value to median over adjacent request/start/layer/KV-head pairs at the same four-lag-valid origins used by the curves; ties by global request, decode step, layer, head",
            "cohort_adjacent_full_retention_median": float(cohort_median),
            "distance_to_median": abs(full_retention - cohort_median),
            "group_index": record["group_index"], "local_request_index": local_request,
            "global_request_index": int(record["ids"][local_request]),
            "source_index": identity["source_index"], "input_sha256": identity["sha256"],
            "layer": layer, "kv_head": head, "display_layer": layer + 1,
            "display_kv_head": head + 1, "earlier_step": step, "later_step": step + 1,
            "earlier_query_token_id": int(raw["prefix_tokens"][local_request, step]),
            "later_query_token_id": int(raw["prefix_tokens"][local_request, step + 1]),
            "prompt_length": int(record["group"]["args"]["prompt_length"]),
            "later_total_sequence_length": int(ranges[step + 1, 1]),
            "dynamic_chunk_budget": k, "dynamic_token_budget": k * chunk,
            "chunk_size": chunk, "candidate_chunks": cache["candidate_chunks"],
            "dynamic_intersection_tokens": len(common), "dynamic_overlap": len(common) / (k * chunk),
            "full_intersection_tokens": len(intersection), "earlier_set_size": len(earlier_full),
            "later_set_size": len(later_full), "full_retention": full_retention,
            "full_jaccard": len(intersection) / len(np.union1d(earlier_full, later_full)),
            "common_dynamic_tokens": common.tolist(), "earlier_only_dynamic_tokens": earlier_only.tolist(),
            "later_only_dynamic_tokens": later_only.tolist(),
            "earlier_resident_tokens": np.sort(earlier_resident).tolist(),
            "later_resident_tokens": np.sort(later_resident).tolist()}


def aggregate(manifest_path):
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get("status") == manifest.get("stage") == "completed", "Manifest is not completed")
    require(manifest.get("method") == "ShadowKV_CPU", "Unexpected source method")
    args = manifest["args"]
    groups = [load_group(root, entry, args) for entry in manifest["groups"]]
    require(bool(groups), "No completed data groups")
    ids = np.concatenate([record["ids"] for record in groups])
    require(sorted(ids.tolist()) == list(range(args["population_size"])),
            "The intended request population is missing or duplicated")
    require(all(record["cache"] == groups[0]["cache"] for record in groups),
            "Cache geometry differs between groups")
    require(groups[0]["cache"]["num_layers"] == 32 and groups[0]["cache"]["num_kv_heads"] == 8,
            "The figure layout expects the measured 32-layer, 8-KV-head model")
    order = np.argsort(ids)
    full = np.concatenate([record["full_request"] for record in groups])[order]
    dynamic = np.concatenate([record["dynamic_request"] for record in groups])[order]
    full_layer = np.concatenate([record["full_layer"] for record in groups])[order]
    dynamic_layer = np.concatenate([record["dynamic_layer"] for record in groups])[order]
    jaccard = np.concatenate([record["full_jaccard_request"] for record in groups])[order]
    valid_counts = np.concatenate([record["valid_origin_counts"] for record in groups])[order]
    valid = valid_counts > 0
    require(valid.any(), "No requests have common valid origins across all four lags")
    require(manifest["summary"]["primary_metric"] == "full_retention_earlier_set_denominator",
            "The source summary does not include resident KV in its primary metric")
    for index, lag in enumerate(groups[0]["lags"]):
        exported = manifest["summary"]["per_lag"][str(int(lag))]
        for field, actual in (("request_macro_mean", full[valid, index].mean()),
                ("request_mean_p10", np.quantile(full[valid, index], .1)),
                ("request_mean_p90", np.quantile(full[valid, index], .9)),
                ("dynamic_request_macro_mean", dynamic[valid, index].mean()),
                ("jaccard_request_macro_mean", jaccard[valid, index].mean())):
            require(math.isclose(exported[field], float(actual), rel_tol=0, abs_tol=1e-7),
                    f"Recomputed statistics differ from source summary: lag={lag}, {field}")
    null_full = np.concatenate([record["null_full_request"] for record in groups])[order]
    null_dynamic = np.concatenate([record["null_dynamic_request"] for record in groups])[order]
    resident_fraction = np.concatenate([record["resident_fraction_request"] for record in groups])[order]
    adjacent = np.concatenate([record["adjacent_values"][record["adjacent_valid"]].reshape(-1)
                               for record in groups])
    require(len(adjacent) > 0, "No valid adjacent query pairs")
    median = float(np.median(adjacent))
    candidates = []
    for record in groups:
        distances = np.abs(record["adjacent_values"] - median)
        distances[~record["adjacent_valid"]] = np.inf
        minimum = float(distances.min())
        if not math.isfinite(minimum):
            continue
        coordinates = np.argwhere(distances == minimum)
        coordinate = min(coordinates.tolist(), key=lambda item:
            (int(record["ids"][item[0]]), int(record["starts"][item[1]]), item[2], item[3]))
        request, start, layer, head = coordinate
        candidates.append((minimum, int(record["ids"][request]), int(record["starts"][start]),
                           layer, head, record, coordinate))
    winner = min(candidates, key=lambda value: value[:5])
    example = make_example(winner[-2], winner[-1], median)
    lags = groups[0]["lags"].tolist()
    summary = {"status": "completed", "source_manifest": str(manifest_path),
        "source_manifest_sha256": digest(manifest_path), "script_sha256": digest(Path(__file__)),
        "method": manifest["method"], "args": args, "lags": lags,
        "num_layers": groups[0]["cache"]["num_layers"],
        "num_kv_heads": groups[0]["cache"]["num_kv_heads"],
        "request_count": len(ids), "eligible_request_count": int(valid.sum()),
        "valid_origins_per_request": valid_counts, "excluded_zero_valid_requests": np.flatnonzero(~valid),
        "full_request_balanced_mean": full[valid].mean(0),
        "full_request_p10": np.quantile(full[valid], .1, axis=0),
        "full_request_p90": np.quantile(full[valid], .9, axis=0),
        "dynamic_request_balanced_mean": dynamic[valid].mean(0),
        "dynamic_request_p10": np.quantile(dynamic[valid], .1, axis=0),
        "dynamic_request_p90": np.quantile(dynamic[valid], .9, axis=0),
        "full_jaccard_request_balanced_mean": jaccard[valid].mean(0),
        "full_request_balanced_by_layer": full_layer[valid].mean(0),
        "dynamic_request_balanced_by_layer": dynamic_layer[valid].mean(0),
        "full_uniform_retrieval_expectation": [float(null_full[valid].mean())] * len(lags),
        "dynamic_uniform_set_expectation": [float(null_dynamic[valid].mean())] * len(lags),
        "resident_fraction_request_balanced_mean": float(resident_fraction[valid].mean()),
        "adjacent_valid_site_count_for_example": int(len(adjacent)),
        "adjacent_full_site_median_for_example": median,
        "per_request_full_means": full, "per_request_dynamic_means": dynamic,
        "representative": example,
        "audit": {"all_group_and_npz_hashes_match": True, "all_array_and_runtime_checks_passed": True,
            "all_request_means_recomputed": True, "representative_recomputed_from_raw_sets": True,
            "groups": [{"group_index": record["group_index"], "path": record["json_path"],
                        "raw_path": record["raw_path"], "overlap_path": record["overlap_path"]}
                       for record in groups]},
        "definitions": {
            "full_set": "retrieved historical tokens union permanent outliers union resident prompt tail union all generated KV states appended through the query step",
            "full_retention": "|A_t intersect A_(t+lag)| / |A_t|; earlier denominator because generated KV count grows",
            "dynamic_overlap": "|S_t intersect S_(t+lag)| / K; fixed-size historical chunk sets",
            "full_jaccard": "|A_t intersect A_(t+lag)| / |A_t union A_(t+lag)|",
            "request_balancing": "mean over common valid origins and all layers/KV heads within each request, then equal mean of nonempty requests",
            "band": "10th–90th percentiles of request means; descriptive dispersion, not a confidence interval",
            "example_population": "adjacent pairs at exactly the common EOS-valid origins used by the four-lag curves",
            "resident_contribution": "resident states of the earlier query remain present at the later query and necessarily raise full retention relative to dynamic-only overlap",
            "is_dense_attention_weight_overlap": False, "is_task_accuracy_measurement": False,
            "new_inference_runs_by_plotter": 0, "valid_for_speed_conclusions": False}}
    return finite_json(summary), example


def caption(summary):
    example = summary["representative"]
    means = ", ".join(f"{100 * value:.2f}%" for value in summary["full_request_balanced_mean"])
    return ("Full attention working-set retention along original ShadowKV CPU generation. "
        "(a) An adjacent query pair chosen deterministically as the nearest observation to the median "
        "full retention over adjacent request/layer/KV-head pairs at the same valid origins used in (b). Absolute token positions "
        "are preserved. Shared retrieved historical tokens are blue, changed retrieved tokens orange, "
        "and permanently resident outliers, the local prompt tail, and generated KV states gray. "
        "White denotes tokens outside the attended working set at that query. "
        f"This example uses request {example['global_request_index']}, layer {example['layer'] + 1}, "
        f"KV head {example['kv_head'] + 1}, decode steps {example['earlier_step']} and {example['later_step']}; "
        f"full retention is {100 * example['full_retention']:.2f}% and dynamic-only overlap is "
        f"{100 * example['dynamic_overlap']:.2f}%. "
        "(b) Full retention is |A_t ∩ A_(t+Δ)| / |A_t|, using the earlier set's size because "
        "generated KV states accumulate. The dashed curve reports fixed-budget retrieved-history "
        "overlap separately. Means first average common valid origins, layers, and KV heads within "
        f"each request, then weight the {summary['eligible_request_count']} eligible requests equally. "
        f"For Δ=1,2,3,4 the full means are {means}. "
        "The shaded region is the 10th–90th percentile of request means, a description of dispersion "
        "rather than a confidence interval. Resident KV retention contributes mechanically to the full "
        "metric. These are set measurements; they do not measure attention-weight similarity or task accuracy.\n")


def main():
    args = parse_args()
    summary, example = aggregate(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary["figures"] = figures(summary, example, args.output_dir, args.show_random_reference)
    (args.output_dir / "plot_summary.json").write_text(json.dumps(finite_json(summary), indent=2,
        allow_nan=False) + "\n")
    (args.output_dir / "figure_caption.md").write_text(caption(summary))
    print(json.dumps({"status": "completed", "output_dir": str(args.output_dir),
        "full_means": summary["full_request_balanced_mean"],
        "dynamic_means": summary["dynamic_request_balanced_mean"],
        "eligible_requests": summary["eligible_request_count"],
        "representative": {key: example[key] for key in ("global_request_index", "layer", "kv_head",
            "earlier_step", "full_retention", "dynamic_overlap", "distance_to_median")}}, indent=2))


if __name__ == "__main__":
    main()
