import json
from pathlib import Path

import pandas as pd
import torch.distributed as dist
from tqdm import tqdm


class Evaluator:
    """RULER scoring behavior retained from ShadowKV's evaluator."""

    def __init__(self, dist_config, resume=False):
        self.dist_config = dist_config
        self.resume = resume
        self.stats = []

    @staticmethod
    def _existing_records(path: Path, expected_indices):
        if not path.is_file():
            return []
        records = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from error
                if len(records) >= len(expected_indices):
                    raise ValueError(f"{path} has more records than the dataset shard")
                expected_index = expected_indices[len(records)]
                if record.get("index") != expected_index:
                    raise ValueError(
                        f"{path}:{line_number} has index {record.get('index')}; "
                        f"expected {expected_index}"
                    )
                if not isinstance(record.get("score"), (int, float)):
                    raise ValueError(f"{path}:{line_number} has an invalid score")
                records.append(record)
        return records

    def test(self, llm, dataset, output_path: Path, setting: str):
        if llm.batch_size != 1:
            raise ValueError("Accuracy evaluation requires batch-size=1")
        if not dataset.is_sharded:
            dataset.shard(self.dist_config.rank, self.dist_config.world_size)

        shard_path = output_path
        if self.dist_config.is_distributed:
            shard_path = output_path.with_suffix(f".rank{self.dist_config.rank}.jsonl")
        shard_path.parent.mkdir(parents=True, exist_ok=True)

        existing = (
            self._existing_records(shard_path, dataset.source_indices)
            if self.resume
            else []
        )
        scores = [float(record["score"]) for record in existing]
        start_index = len(existing)
        mode = "a" if self.resume and shard_path.exists() else "w"
        with shard_path.open(mode, encoding="utf-8") as stream:
            progress = tqdm(
                range(start_index, len(dataset)),
                total=len(dataset),
                initial=start_index,
                desc=f"{setting} accuracy",
                disable=not self.dist_config.master_process,
            )
            for index in progress:
                prompt, ground_truth = dataset[index]
                prediction = llm.generate(
                    prompt.to(llm.device),
                    gen_len=dataset.gen_len,
                    verbose=False,
                    top_p=1.0,
                    temperature=0.0,
                )[0]
                target = ground_truth[0] if len(ground_truth) == 1 else ground_truth
                score = dataset.metric(prediction, target)
                scores.append(score)
                record = {
                    "index": dataset.source_indices[index],
                    "prediction": prediction,
                    "ground_truth": ground_truth,
                    "score": score,
                    "running_average": sum(scores) / len(scores),
                }
                if hasattr(getattr(llm, "kv_cache", None), "selection_identity"):
                    record["selection_identity"] = llm.kv_cache.selection_identity()
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                progress.set_postfix(score=record["running_average"])

        local = {
            "model": llm.model_spec.key,
            "dataset": dataset.dataset_name,
            "method": setting,
            "score_sum": float(sum(scores)),
            "samples": len(scores),
        }
        gathered = [None] * self.dist_config.world_size
        if self.dist_config.is_distributed:
            dist.all_gather_object(gathered, local)
        else:
            gathered[0] = local

        total_score = sum(item["score_sum"] for item in gathered)
        total_samples = sum(item["samples"] for item in gathered)
        if total_samples == 0:
            raise ValueError("No evaluation samples remained after sharding")
        summary = {
            "model": local["model"],
            "dataset": local["dataset"],
            "method": setting,
            "score": total_score / total_samples,
            "samples": total_samples,
        }
        self.stats.append(summary)
        return summary

    def summarize(self, output_path: Path):
        if not self.dist_config.master_process:
            return None
        frame = pd.DataFrame(self.stats)
        if not frame.empty:
            average = {
                "model": "mean",
                "dataset": "mean",
                "method": "mean",
                "score": frame["score"].mean(),
                "samples": frame["samples"].sum(),
            }
            frame = pd.concat((frame, pd.DataFrame([average])), ignore_index=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
        print(frame.to_markdown(index=False))
        return frame
