"""Configuration and validation shared by the two upstream FreeKV paths."""

from dataclasses import dataclass, replace


GIB = 1 << 30


@dataclass(frozen=True)
class FreeKVConfig:
    # Dynamic middle-region tokens selected by FreeKV on both backends.
    budget: int
    sink: int
    recent: int
    page_size: int = 32
    page_rep: str = "quest"
    gqa_policy: str = "avgSM"
    # ``python`` is the behavior-preserving scorer used by the initial port.
    # ``cuda`` is FreeKV's fused Quest scorer and implements avgS aggregation.
    score_impl: str = "python"
    spec_ret_steps: int = 2
    corr: float | None = 0.8
    corr_group: str = "avg"
    skip_layers: int = 1
    cpu_layout: str = "HND"
    recall_impl: str = "cuda_cpy"
    spec_ret: bool = True
    # A single host submitter is intentional: two workers racing to submit to
    # the same recall stream pair can reorder CUDA event dependencies and hang.
    thread_pool_size: int = 1
    n_recall_streams: int = 2
    gpu_pool_bytes: int = 6 * GIB
    cpu_pool_bytes: int = 20 * GIB
    workspace_bytes: int = 64 * 1024 * 1024

    @classmethod
    def gpu_defaults(cls, budget: int = 2048, corr: float | None = 0.8):
        """Accuracy defaults with 2048 dynamically selected tokens."""
        return cls(budget=budget, sink=128, recent=128, corr=corr)

    @classmethod
    def cpu_defaults(cls, budget: int = 2048, corr: float | None = 0.8):
        """Deterministic asynchronous CPU-offload defaults."""
        return cls(
            budget=budget,
            sink=128,
            recent=128,
            corr=corr,
            gqa_policy="avgS",
            score_impl="cuda",
            skip_layers=1,
            recall_impl="zero_copy",
            n_recall_streams=4,
        )

    def with_corr(self, corr: float | None):
        return replace(self, corr=corr)

    @property
    def attended_tokens(self) -> int:
        return self.sink + self.budget + self.recent

    @property
    def retrieval_pages(self) -> int:
        return self.budget // self.page_size

    @property
    def cpu_capacity_pages(self) -> int:
        return self.attended_tokens // self.page_size

    def validate(self, backend: str, n_layers: int | None = None) -> None:
        if backend not in {"gpu", "cpu"}:
            raise ValueError(f"Unknown FreeKV backend: {backend}")
        for name in ("budget", "sink", "recent", "page_size"):
            if getattr(self, name) < 0:
                raise ValueError(f"FreeKV {name} must be non-negative")
        if self.page_size < 1:
            raise ValueError("FreeKV page_size must be positive")
        for name in ("budget", "sink", "recent"):
            if getattr(self, name) % self.page_size:
                raise ValueError(f"FreeKV {name} must be divisible by page_size")
        if self.budget == 0:
            raise ValueError("FreeKV budget must select at least one page")
        if self.spec_ret_steps < 1:
            raise ValueError("FreeKV spec_ret_steps must be positive")
        if self.corr is not None and not 0.0 <= self.corr <= 1.0:
            raise ValueError("FreeKV corr must be in [0, 1]")
        if self.page_rep not in {"quest", "arkv"}:
            raise ValueError("FreeKV page_rep must be quest or arkv")
        if self.gqa_policy not in {"maxQ", "avgQ", "maxS", "avgS", "maxSM", "avgSM"}:
            raise ValueError(f"Unsupported FreeKV GQA policy: {self.gqa_policy}")
        if self.score_impl not in {"python", "cuda"}:
            raise ValueError(f"Unsupported FreeKV score_impl: {self.score_impl}")
        if self.score_impl == "cuda" and self.gqa_policy != "avgS":
            raise ValueError("FreeKV CUDA scorer implements only avgS aggregation")
        if self.score_impl == "cuda" and self.page_rep != "quest":
            raise ValueError("FreeKV CUDA scorer currently requires quest page summaries")
        if self.corr_group not in {"max", "avg"}:
            raise ValueError("FreeKV corr_group must be max or avg")
        if self.cpu_layout not in {"NHD", "HND"}:
            raise ValueError("FreeKV cpu_layout must be NHD or HND")
        if self.recall_impl not in {"arkvale", "torch_cpy", "cuda_cpy", "zero_copy"}:
            raise ValueError(f"Unsupported FreeKV recall_impl: {self.recall_impl}")
        if self.n_recall_streams < 2 or self.n_recall_streams % 2:
            raise ValueError("FreeKV n_recall_streams must be a positive even number")
        if self.thread_pool_size < 1:
            raise ValueError("FreeKV thread_pool_size must be positive")
        if backend == "cpu" and self.spec_ret and self.thread_pool_size != 1:
            raise ValueError(
                "deterministic FreeKV_CPU async recall requires thread_pool_size=1"
            )
        if self.gpu_pool_bytes < 1 or self.cpu_pool_bytes < 1:
            raise ValueError("FreeKV page-pool sizes must be positive")
        if self.workspace_bytes < 1:
            raise ValueError("FreeKV workspace_bytes must be positive")
        if self.skip_layers < 0:
            raise ValueError("FreeKV skip_layers must be non-negative")
        if n_layers is not None and not 0 <= self.skip_layers <= n_layers:
            raise ValueError("FreeKV skip_layers is outside the model layer range")
