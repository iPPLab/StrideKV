"""RULER dataset loader shared by accuracy and throughput benchmarks."""

import json
from pathlib import Path

from .metrics import multi_number, multi_words, needle_score, string_match_part
from models.registry import resolve_model_spec


METRICS = {
    "niah": needle_score,
    "multi": multi_number,
    "vt": multi_words,
    "cwe": multi_words,
    "fwe": multi_words,
    "qa": string_match_part,
}


class Dataset:
    def __init__(
        self,
        dataset_name,
        tokenizer,
        datalen,
        num_samples,
        model,
        rank=0,
        world_size=1,
        data_root=None,
    ):
        if not dataset_name.startswith("ruler/"):
            raise ValueError("StrideKV currently evaluates RULER datasets as ruler/<task>")
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.datalen = datalen
        self.num_samples = num_samples
        self.model_spec = resolve_model_spec(model)
        self.rank = rank
        self.world_size = world_size
        self.is_sharded = False
        self.data_root = Path(data_root or Path(__file__).parent / "ruler" / "data")

        self.tokenized_prompts, self.gt, self.source_indices = self._load_ruler()
        self.num_samples = len(self.tokenized_prompts)
        self.gen_len = self._get_gen_len()
        self.metric = self._get_metric()

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        return self.tokenized_prompts[index], self.gt[index]

    def batch(self, indices, *, max_length=None):
        """Return a batch of distinct, equally sized tokenized prompts.

        Keeping batch construction here makes it explicit that throughput
        experiments use separate dataset records rather than repeating one
        prompt to simulate a larger batch.
        """
        import torch

        indices = list(indices)
        if not indices:
            raise ValueError("batch requires at least one dataset index")
        if len(set(indices)) != len(indices):
            raise ValueError("batch indices must refer to distinct dataset samples")

        prompts = []
        lengths = []
        for index in indices:
            if index < 0 or index >= len(self.tokenized_prompts):
                raise IndexError(f"dataset index {index} is out of range")
            prompt = self.tokenized_prompts[index]
            if max_length is not None:
                prompt = prompt[:, :max_length]
            prompts.append(prompt)
            lengths.append(prompt.shape[-1])
        if len(set(lengths)) != 1:
            raise ValueError(
                "batch prompts must have equal token lengths; "
                f"got lengths {lengths} for indices {indices}"
            )
        return torch.cat(prompts, dim=0)

    def __str__(self):
        return (
            f"Dataset: {self.dataset_name}, model: {self.model_spec.key}, "
            f"samples: {self.num_samples}, length: {self.datalen}"
        )

    def shard(self, rank, world_size):
        if world_size > 1:
            start = len(self.tokenized_prompts) * rank // world_size
            end = len(self.tokenized_prompts) * (rank + 1) // world_size
            self.tokenized_prompts = self.tokenized_prompts[start:end]
            self.gt = self.gt[start:end]
            self.source_indices = self.source_indices[start:end]
            self.num_samples = len(self.tokenized_prompts)
        self.is_sharded = True

    def _load_ruler(self):
        task = self.dataset_name.split("/", 1)[1]
        path = (
            self.data_root
            / self.model_spec.dataset_dir
            / str(self.datalen)
            / task
            / "validation.jsonl"
        )
        if not path.is_file():
            raise FileNotFoundError(
                f"RULER data not found: {path}. Run "
                f"scripts/generate_{self.model_spec.key}.sh first."
            )
        records = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from error
                if "input" not in record or "outputs" not in record:
                    raise ValueError(
                        f"RULER record {path}:{line_number} needs input and outputs"
                    )
                records.append(record)
                if self.num_samples >= 0 and len(records) >= self.num_samples:
                    break

        prompts = []
        ground_truth = []
        source_indices = []
        for row_index, record in enumerate(records):
            prompts.append(
                self.tokenizer.encode(
                    record["input"], return_tensors="pt", add_special_tokens=False
                )
            )
            ground_truth.append(record["outputs"])
            source_indices.append(record.get("index", row_index))
        return prompts, ground_truth, source_indices

    def _get_gen_len(self):
        task = self.dataset_name.split("/", 1)[1]
        if task.startswith("niah"):
            return 128
        if task == "vt":
            return 30
        if task == "cwe":
            return 120
        if task == "fwe":
            return 50
        if task.startswith("qa"):
            return 32
        raise ValueError(f"No generation length for {task!r}")

    def _get_metric(self):
        task = self.dataset_name.split("/", 1)[1]
        if "multiquery" in task or "multivalue" in task:
            return METRICS["multi"]
        if task.startswith("niah"):
            return METRICS["niah"]
        if task in ("vt", "cwe", "fwe"):
            return METRICS[task]
        if task.startswith("qa"):
            return METRICS["qa"]
        raise ValueError(f"No metric for {task!r}")
