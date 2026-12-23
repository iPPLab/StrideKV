"""Adapter from the upstream optimized FreeKV runtime to shared model code."""

import os

import torch
import torch.nn.functional as F

from .config import FreeKVConfig


class FreeKVCPUCache:
    """Pinned-CPU FreeKV storage with GPU-reference retrieval semantics."""

    def __init__(
        self,
        config,
        max_length: int,
        device: str,
        dtype: torch.dtype,
        batch_size: int,
        freekv_config: FreeKVConfig,
    ) -> None:
        freekv_config.validate("cpu", config.num_hidden_layers)
        try:
            from .infer_state import InferState
        except ImportError as exc:
            raise ImportError(
                "FreeKV_CPU requires the freekv_cpp extension. Build it with "
                "`TORCH_CUDA_ARCH_LIST=8.0 pip install -e . --no-build-isolation`."
            ) from exc

        self.config = freekv_config
        self.max_length = max_length
        self.device = torch.device(device)
        self.dtype = dtype
        self.batch_size = batch_size
        self.num_layers = config.num_hidden_layers
        self.num_query_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        page_capacity = freekv_config.cpu_capacity_pages
        self.state = InferState(
            n_layers=self.num_layers,
            n_qo_heads=self.num_query_heads,
            n_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            page_size=freekv_config.page_size,
            dtype=dtype,
            device=self.device,
            # InferState's page budget is the complete GPU working set. Its
            # top-k is adjusted by sink/recent pages internally, leaving exactly
            # config.retrieval_pages dynamically selected pages.
            page_budgets=page_capacity,
            page_topks=page_capacity - 1,
            n_unlimited_layers=freekv_config.skip_layers,
            n_sink_pages=freekv_config.sink // freekv_config.page_size,
            n_win_pages=freekv_config.recent // freekv_config.page_size,
            n_max_bytes=freekv_config.gpu_pool_bytes,
            n_max_cpu_bytes=freekv_config.cpu_pool_bytes,
            group_size=1,
            cpu_layout=freekv_config.cpu_layout,
            spec_ret=freekv_config.spec_ret,
            thread_pool_size=freekv_config.thread_pool_size,
            n_recall_stream=freekv_config.n_recall_streams,
            recall_impl=freekv_config.recall_impl,
            corr=freekv_config.corr,
            corr_max_batch=batch_size,
            workspace_bytes=freekv_config.workspace_bytes,
            page_rep=freekv_config.page_rep,
            gqa_policy=freekv_config.gqa_policy,
            score_impl=freekv_config.score_impl,
        )
        self.compute_stream = self.state.compute_stream
        self.q_cache = [None] * self.num_layers
        self.q_ptr = [0] * self.num_layers
        self.q_count = [0] * self.num_layers
        self.corr_checks = [0] * self.num_layers
        self.corr_triggers = [0] * self.num_layers
        self.probe_cache = [None] * self.num_layers
        self.last_probe_corrected = [False] * self.num_layers
        self.last_correction_mask = [None] * self.num_layers
        self.last_attention_gc2cc = [None] * self.num_layers
        self._seq_len = 0
        self.retrieval_trace_hook = None
        self._chunked_prefill = False
        self._prefill_batch_start = 0
        self._prefill_batch_end = 0
        self._forward_is_prefill = False

    def clear(self) -> None:
        self.state.synchronize_async_recalls()
        self.q_cache = [None] * self.num_layers
        self.q_ptr = [0] * self.num_layers
        self.q_count = [0] * self.num_layers
        self.corr_checks = [0] * self.num_layers
        self.corr_triggers = [0] * self.num_layers
        self.probe_cache = [None] * self.num_layers
        self.last_probe_corrected = [False] * self.num_layers
        self.last_correction_mask = [None] * self.num_layers
        self.last_attention_gc2cc = [None] * self.num_layers
        self._seq_len = 0
        self._chunked_prefill = False
        self._prefill_batch_start = 0
        self._prefill_batch_end = 0

    def begin_chunked_prefill(self, batch_size: int, query_length: int) -> None:
        if batch_size != self.batch_size:
            raise ValueError(
                f"FreeKV_CPU batch size changed from {self.batch_size} to {batch_size}"
            )
        self.clear()
        self.state.prepare_chunked_prefill(batch_size, query_length)
        self._chunked_prefill = True
        # get_ctx() must still produce [0, query_length) positions for every
        # row group. The complete length becomes visible only after all groups
        # have populated their cache rows.
        self._seq_len = 0

    def set_chunked_prefill_slice(self, batch_start: int, batch_end: int) -> None:
        if not self._chunked_prefill:
            raise RuntimeError("FreeKV_CPU chunked prefill has not started")
        if not 0 <= batch_start < batch_end <= self.batch_size:
            raise ValueError("invalid FreeKV_CPU chunked prefill slice")
        self._prefill_batch_start = batch_start
        self._prefill_batch_end = batch_end

    def finish_chunked_prefill(self, query_length: int) -> None:
        if not self._chunked_prefill:
            raise RuntimeError("FreeKV_CPU chunked prefill has not started")
        self.state.finish_chunked_prefill(self.batch_size, query_length)
        self._chunked_prefill = False
        self._seq_len = query_length
        self._prefill_batch_start = 0
        self._prefill_batch_end = 0

    def begin_forward(self, batch_size: int, query_length: int) -> None:
        if self._chunked_prefill:
            self._forward_is_prefill = True
            expected = self._prefill_batch_end - self._prefill_batch_start
            if batch_size != expected:
                raise ValueError(
                    f"FreeKV_CPU prefill slice has {batch_size} rows; expected {expected}"
                )
            return
        if batch_size != self.batch_size:
            raise ValueError(
                f"FreeKV_CPU batch size changed from {self.batch_size} to {batch_size}"
            )
        if query_length < 1:
            raise ValueError("FreeKV_CPU query length must be positive")
        self._forward_is_prefill = self._seq_len == 0
        if not self._forward_is_prefill and query_length != 1:
            raise ValueError("FreeKV continuation must append one token at a time")
        if self._seq_len + query_length > self.max_length:
            raise ValueError("FreeKV_CPU KV length exceeds max_length")
        self.state.begin_forward(batch_size, query_length, is_prefill=self._forward_is_prefill)

    def end_forward(self, batch_size: int, query_length: int) -> None:
        if self._chunked_prefill:
            return
        self.state.end_forward(batch_size, query_length, is_prefill=self._forward_is_prefill)
        self._seq_len += query_length

    def get_kv_len(self) -> int:
        return self._seq_len

    @property
    def cache_mode(self) -> str:
        if self._seq_len == 0:
            return "native_freekv_uninitialized"
        compressed = any(cache.budget is not None and cache.n_pages > cache.budget
                         for cache in self.state.kv_caches)
        return "native_freekv_sparse" if compressed else "native_freekv_dense"

    def H2D(self) -> None:
        return None

    def print_stats(self) -> None:
        print(
            "FreeKV_CPU: pinned-CPU offload with GPU-aligned retrieval, "
            f"page={self.config.page_size}, sink={self.config.sink}, "
            f"retrieved={self.config.budget}, "
            f"recent={self.config.recent}, recall={self.config.recall_impl}, "
            f"attended={self.config.attended_tokens}, "
            f"query_lag={self.config.spec_ret}, "
            f"recall_mode={'deterministic_async' if self.state.spec_ret else 'blocking'}, "
            f"score={self.config.score_impl}/{self.config.gqa_policy}, "
            f"corr={self.config.corr}"
        )

    def correction_stats(self) -> dict:
        checks = sum(self.corr_checks)
        triggers = sum(self.corr_triggers)
        return {
            "total_checks": checks,
            "total_triggers": triggers,
            "total_rate": triggers / checks if checks else 0.0,
            "layer_checks": list(self.corr_checks),
            "layer_triggers": list(self.corr_triggers),
        }

    def _probe_query(self, layer_idx: int, query: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "last_probe_corrected"):
            self.last_probe_corrected = [False] * len(self.q_cache)
        if not hasattr(self, "probe_cache"):
            self.probe_cache = [None] * len(self.q_cache)
        if not hasattr(self, "last_correction_mask"):
            self.last_correction_mask = [None] * len(self.q_cache)
        self.last_probe_corrected[layer_idx] = False
        self.last_correction_mask[layer_idx] = None
        if not self.config.spec_ret:
            return query
        steps = self.config.spec_ret_steps
        if self.q_cache[layer_idx] is None:
            self.q_cache[layer_idx] = torch.empty(
                self.batch_size,
                steps,
                self.num_query_heads,
                self.head_dim,
                dtype=query.dtype,
                device=query.device,
            )
        ptr = self.q_ptr[layer_idx]
        self.q_cache[layer_idx][:, ptr].copy_(query[:, 0])
        self.q_ptr[layer_idx] = (ptr + 1) % steps
        self.q_count[layer_idx] += 1
        past = (
            query
            if self.q_count[layer_idx] < steps
            else self.q_cache[layer_idx][
                :, self.q_ptr[layer_idx] : self.q_ptr[layer_idx] + 1
            ]
        )
        if self.config.corr is None or self.q_count[layer_idx] < steps:
            return past

        if (
            getattr(getattr(self, "state", None), "corr_impl", None)
            == "managed_cuda"
            and self.config.corr_group == "avg"
            and os.getenv("FREEKV_CORR_IMPL") != "torch"
        ):
            if not past.is_contiguous():
                past = past.contiguous()
            if self.probe_cache[layer_idx] is None:
                self.probe_cache[layer_idx] = torch.empty_like(query)
            corrected = self.state.to_corr_managed[layer_idx][: self.batch_size]
            need_correction = self.state.kernels_get_corr_probe(
                query,
                past,
                self.num_kv_heads,
                self.config.corr,
                self.probe_cache[layer_idx],
                corrected,
            )
            self.last_correction_mask[layer_idx] = corrected
            self.corr_checks[layer_idx] += 1
            if need_correction:
                self.corr_triggers[layer_idx] += 1
                self.last_probe_corrected[layer_idx] = True
            return self.probe_cache[layer_idx]

        similarity = F.cosine_similarity(query, past, dim=-1).reshape(
            self.batch_size, 1, self.num_kv_heads, -1
        )
        if self.config.corr_group == "max":
            kv_similarity = similarity.max(dim=-1).values
        else:
            kv_similarity = similarity.mean(dim=-1)
        correct = kv_similarity < self.config.corr
        self.last_correction_mask[layer_idx] = correct
        self.corr_checks[layer_idx] += 1
        if not torch.any(correct):
            return past
        self.corr_triggers[layer_idx] += 1
        self.last_probe_corrected[layer_idx] = True
        query_mask = correct.repeat_interleave(
            self.num_query_heads // self.num_kv_heads, dim=-1
        )
        return torch.where(query_mask.unsqueeze(-1), query, past)

    def layer_attention(
        self,
        layer_idx: int,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        state = self.state
        query_nhd = query.transpose(1, 2).contiguous()
        keys_nhd = keys.transpose(1, 2).contiguous()
        values_nhd = values.transpose(1, 2).contiguous()
        cache = state.kv_caches[layer_idx]
        budget = state.layer2budget[layer_idx]

        if self._forward_is_prefill:
            if self._chunked_prefill:
                return state.chunked_prefill_layer(
                    layer_idx,
                    query_nhd,
                    keys_nhd,
                    values_nhd,
                    self._prefill_batch_start,
                    self._prefill_batch_end,
                )
            cache.prefill_alloc_n_tokens(query.shape[2], state.alloc_page)
        state.append_paged_kv_cache(layer_idx, keys_nhd, values_nhd)

        if self._forward_is_prefill:
            if budget is not None:
                # Prefill append runs on the dedicated compute stream.  The
                # upstream implementation normally used the default stream,
                # whose implicit ordering hid this dependency.  Without an
                # explicit wait here, the backup stream can read KV pages
                # before append has finished; the race changes with batch
                # size and later recalls deterministic-but-stale CPU data.
                state.prefill_backup_stream.wait_stream(state.compute_stream)
                with torch.cuda.stream(state.prefill_backup_stream):
                    state.prefill_backup_pages(layer_idx)
                    event = torch.cuda.Event()
                    event.record(state.prefill_backup_stream)
                    state.prefill_backup_events[layer_idx] = event
                state.prefill_save_digests(layer_idx, keys_nhd)
            output = state.prefill_sdpa(layer_idx, query_nhd)
            state.prefill_evict_extra_pages(layer_idx, query_nhd[:, -1:].contiguous())
            return output

        attention_pages = cache.c2p
        if budget is None or cache.n_pages <= budget:
            return state.decode_sdpa(layer_idx, query_nhd, attention_pages)

        probe = self._probe_query(layer_idx, query_nhd)
        if state.spec_ret:
            pending_ready = state.wait_async_recall(layer_idx)
            if not pending_ready:
                state.estimate_select_recall(layer_idx, probe)
            elif self.last_probe_corrected[layer_idx]:
                state.estimate_select_recall(layer_idx, probe)
                self.last_attention_gc2cc[layer_idx] = cache.gc2cc
            else:
                self.last_attention_gc2cc[layer_idx] = cache.gc2cc

            # Selection for token t+1 may read q_t as soon as its producer has
            # completed. The cache pages cannot be overwritten until token t's
            # attention has finished reading them, so a second event gates H2D.
            query_ready = state.async_query_ready_events[layer_idx]
            query_ready.record(state.compute_stream)
            self._trace_retrieval(layer_idx)
            output = state.decode_sdpa(layer_idx, query_nhd, attention_pages)
            safe_to_overwrite = state.async_safe_to_overwrite_events[layer_idx]
            safe_to_overwrite.record(state.compute_stream)
            state.launch_async_recall(layer_idx, query_nhd)
            return output

        state.estimate_select_recall(layer_idx, probe)
        self._trace_retrieval(layer_idx)
        return state.decode_sdpa(layer_idx, query_nhd, attention_pages)

    def _trace_retrieval(self, layer_idx: int) -> None:
        if self.retrieval_trace_hook is not None:
            self.retrieval_trace_hook(layer_idx)
