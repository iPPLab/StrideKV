"""CPU-only audit and compact table of a completed final-backend quality run."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha(value):
    return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()


def close(a, b, name):
    if a is None or b is None:
        if a is not b:
            raise AssertionError(f"Null/number mismatch: {name}")
    elif abs(float(a) - float(b)) > 1e-12:
        raise AssertionError(f"Numeric mismatch {name}: {a} vs {b}")


def checked_file(item, repo):
    path = Path(item["path"])
    if not path.is_absolute():
        path = repo / path
    if sha(path) != item["sha256"]:
        raise AssertionError(f"Artifact SHA mismatch: {path}")
    return path


def audit(args):
    torch.set_num_threads(2)
    repo = Path(__file__).resolve().parents[1]
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("status") != "completed" or manifest.get("stage") != "completed":
        raise ValueError("Incomplete runs cannot produce a final evidence table")
    exit_file = args.manifest.parent / "exit_code.txt"
    if not exit_file.exists() or exit_file.read_text().strip() != "0":
        raise ValueError("Runner's enclosing process has not recorded successful completion")
    config = manifest["args"]
    steps, batch = config["steps"], config["batch_size"]
    distributions, active_counts, maxima = {}, {}, {}
    completed = []
    native_anchors = {}
    for group_item in manifest["groups"]:
        group_path = checked_file(group_item, repo)
        group = json.loads(group_path.read_text())
        if group["status"] != "completed" or group["pid"] != manifest["pid"]:
            raise AssertionError("Group status/PID differs from completed manifest")
        if group["source_sha256"] != manifest["source_sha256"]:
            raise AssertionError("Group source fingerprint differs")
        task = group["task"]
        group_index = group["group_index"]
        expected_indices = list(range(group_index * batch, (group_index + 1) * batch))
        if group["population_indices"] != expected_indices:
            raise AssertionError("Group population ordering differs")
        expected_records = manifest["inputs"][task]["records"][expected_indices[0]:expected_indices[-1] + 1]
        if group["inputs"]["records"] != expected_records:
            raise AssertionError("Input identities differ across group and manifest")
        reference_path = checked_file(group["reference_artifact"], repo)
        reference = torch.load(reference_path, map_location="cpu", mmap=True)
        tokens = reference["tokens"]
        valid = reference["valid"]
        if tokens.shape != (batch, steps + 1) or valid.shape != (batch, steps):
            raise AssertionError("Reference token/validity shape differs")
        if tensor_sha(tokens) != group["prefix_sha256"]:
            raise AssertionError("Reference prefix hash differs")
        if valid.tolist() != group["valid_mask"] or valid.sum(-1).tolist() != group["valid_steps_per_request"]:
            raise AssertionError("Reference validity differs from group metadata")
        for policy, report in group["policies"].items():
            if report["status"] != "completed" or report["observer_installed"]:
                raise AssertionError("Incomplete or observer-instrumented quality policy")
            if policy in ("baseline", "fixed:1") and not report["comparison_to_reference"]["all_logits_bitwise_equal"]:
                raise AssertionError("Baseline/fixed1 identity control failed")
            if policy.startswith("adaptive:"):
                if not report["observer_remained_none"]:
                    raise AssertionError("Adaptive observer disabled final graph path")
                runtime = report["runtime"]
                expected = {"adaptive_impl": "device", "runtime_pool_enabled": True,
                            "correction_impl": "device", "reorder_impl": "fused", "identity_fastpath": True}
                if any(runtime.get(k) != value for k, value in expected.items()):
                    raise AssertionError("Final adaptive backend flags differ")
                for label, item in runtime["binaries"].items():
                    anchor = native_anchors.setdefault(label, item["sha256"])
                    if item["sha256"] != anchor:
                        raise AssertionError("Adaptive native binary differs across policies/groups")
                layers = report["graphs"]["after"]["selection"]["graph_count"]
                for name, wanted in (("selection", steps * layers), ("refresh", (2 * steps - 1) * layers)):
                    row = report["graphs"]["validation"][name]
                    if row["actual"] != wanted or row["expected"] != wanted or not row["graph_count_unchanged"]:
                        raise AssertionError("Incorrect full-prefix graph count")
                    if report["graphs"]["after"][name]["build_info"]["status"] != "ready":
                        raise AssertionError("Adaptive graph preparation did not finish")
                if group_index == 0 and policy == "adaptive:0.8" and not report["repeatability"]["all_logits_bitwise_equal"]:
                    raise AssertionError("First-group adaptive full-logit repeat control failed")
            metric_path = checked_file(report["metrics_artifact"], repo)
            artifact = torch.load(metric_path, map_location="cpu")
            if artifact["policy"] != policy or artifact["prefix_sha256"] != group["prefix_sha256"] or not torch.equal(artifact["valid"], valid):
                raise AssertionError("Policy metrics prefix/validity does not match its group")
            if artifact["candidate_logits_sha256"] != report["comparison_to_reference"]["candidate_logits_sha256"]:
                raise AssertionError("Metric and comparison logits identities differ")
            key = (task, policy)
            active_counts[key] = active_counts.get(key, 0) + int(valid.sum())
            for name, values in artifact["metrics"].items():
                if values.shape != (batch, steps) or not torch.isfinite(values).all():
                    raise AssertionError("Per-step distribution metric is invalid")
                recomputed = [values[i, valid[i]].mean().item() if valid[i].any() else None for i in range(batch)]
                saved = report["distribution"][name]["per_request_mean"]
                for index, (a, b) in enumerate(zip(recomputed, saved)):
                    close(a, b, f"{task}/{policy}/{name}/request{expected_indices[index]}")
                nonempty = [value for value in recomputed if value is not None]
                close(sum(nonempty) / len(nonempty) if nonempty else None,
                      report["distribution"][name]["request_macro_mean"], "group macro mean")
                dkey = (*key, name)
                distributions.setdefault(dkey, []).extend(recomputed)
                maxima[dkey] = max(maxima.get(dkey, float("-inf")),
                                   values[valid].max().item() if valid.any() else float("-inf"))
            del artifact
        completed.append((task, expected_indices))
        del reference
    rows, per_request = [], {}
    for task in config["tasks"]:
        actual_indices = [index for name, indices in completed if name == task for index in indices]
        if actual_indices != list(range(config["population_size"])):
            raise AssertionError("Full task population was not recorded exactly once")
        per_request[task] = {}
        for policy in ["baseline", *config["policies"]]:
            metric_means = {}
            per_request[task][policy] = {}
            for name in ("top1_match", "kl_ref_candidate", "tv"):
                values = distributions[(task, policy, name)]
                good = [v for v in values if v is not None]
                if not good:
                    raise ValueError(f"No EOS-valid request remains for {task}/{policy}; no mean may be reported")
                mean = sum(good) / len(good) if good else None
                close(mean, manifest["summary"][task][policy][name]["request_macro_mean"], "manifest macro mean")
                metric_means[name] = mean
                per_request[task][policy][name] = values
            rows.append({"task": task, "policy": policy,
                "requests": sum(v is not None for v in distributions[(task, policy, "top1_match")]),
                "valid_predictions": active_counts[(task, policy)],
                "top1_agreement_percent": 100 * metric_means["top1_match"] if metric_means["top1_match"] is not None else None,
                "mean_kl_nats": metric_means["kl_ref_candidate"], "mean_tv": metric_means["tv"],
                "max_kl_nats": maxima[(task, policy, "kl_ref_candidate")]})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"status": "completed", "audit": "passed", "manifest": str(args.manifest),
        "manifest_sha256": sha(args.manifest), "args": config, "pid": manifest["pid"],
        "elapsed_seconds": manifest["finished_at"] - manifest["started_at"],
        "process_peak_rss_gib": manifest["memory"]["process_peak_rss_gib"],
        "native_binary_anchors": native_anchors, "rows": rows, "per_request": per_request,
        "notes": ["Final device/graph runtime; no eager-forcing observer.",
                  f"All {steps} steps scored, including initial steps; preparation warmup discarded and prefill restored.",
                  "Metrics are request-balanced same-prefix fidelity to sparse ShadowKV, not task accuracy or throughput.",
                  "Candidate vocabulary logits are hashed, not persisted; metrics and token predictions are persisted.",
                  "Audit rechecks artifact hashes, runtime/control/graph assertions, population coverage and per-request aggregation."]}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (args.output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Final graph-backend same-prefix fidelity", "",
        "Artifact and aggregation audit: **passed**. Reference: per-step sparse ShadowKV CPU. "
        f"B={batch}, context {config['prompt_length']:,}, budget {config['budget']:,}, "
        f"{config['response_style']} prompts, {config['population_size']} requests per task, all {steps} steps.", "",
        "| Task | Policy | Requests | Top-1 agreement | Mean KL (nats) | Mean TV | Max KL |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['task']} | {row['policy']} | {row['requests']} | {row['top1_agreement_percent']:.4f}% | "
                     f"{row['mean_kl_nats']:.8f} | {row['mean_tv']:.8f} | {row['max_kl_nats']:.6f} |")
    lines.extend(["", "These are distribution-fidelity measurements, not free-generation task scores. "
                  "KL is excess cross entropy, not cross entropy itself. "
                  "Means average valid steps within each request and then weight requests equally.", "",
                  f"Process {manifest['pid']}; peak RSS {summary['process_peak_rss_gib']:.2f} GiB; "
                  f"elapsed {summary['elapsed_seconds']/60:.1f} minutes."])
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"audit": "passed", "output_dir": str(args.output_dir), "rows": rows}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    audit(parser.parse_args())
