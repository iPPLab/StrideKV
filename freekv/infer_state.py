from typing import List, Union, Dict, Tuple, Optional
from collections import defaultdict
import os

import torch
from torch import Tensor

from .kv_cache import KvPool, KvCache
from . import kernels
from . import utils
import atexit

Digest = Tuple[Tensor, Tensor]


class InferState:
    def __init__(
        self,
        n_layers,
        n_qo_heads,
        n_kv_heads,
        head_dim,
        page_size,
        dtype: torch.dtype,
        device: torch.device,
        page_budgets: Union[int, List[int]] = None,
        n_max_pages=None,
        n_unlimited_layers=None,
        n_max_bytes=None,
        page_topks: Union[int, List[int]] = None,
        n_max_cpu_pages=None,
        n_max_cpu_bytes=None,
        n_sink_pages=2,
        n_win_pages=2,
        use_sparse_attn=False,
        group_size=None,
        n_groups=None,
        cpu_layout="NHD",
        spec_ret=False,
        thread_pool_size=2,
        n_recall_stream=2,
        recall_impl=None,
        corr=None,
        corr_impl=None,
        corr_max_batch=16,
        workspace_bytes=64 * 1024 * 1024,
        page_rep="arkv",
        gqa_policy="avgS",
        score_impl="python",
        **kwargs,
    ) -> None:
        self.n_layers = n_layers
        self.n_qo_heads = n_qo_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim

        self.dtype = dtype
        self.device = device

        if n_max_pages is None:
            assert n_max_bytes is not None
            n_max_pages = n_max_bytes // (
                2 * page_size * n_kv_heads * head_dim * dtype.itemsize
            )
        if n_max_cpu_pages is None:
            assert n_max_cpu_bytes is not None
            n_max_cpu_pages = n_max_cpu_bytes // (
                2 * page_size * n_kv_heads * head_dim * dtype.itemsize
            )
        if n_unlimited_layers is None:
            n_unlimited_layers = 0
        if not isinstance(page_budgets, (list, tuple)):
            page_budgets = [None] * n_unlimited_layers + [page_budgets] * (
                n_layers - n_unlimited_layers
            )
        full_attn_layers_env = os.getenv("FULLKV_LAYERS")
        if full_attn_layers_env:
            full_attn_layers = [
                int(x.strip()) for x in full_attn_layers_env.split(",") if x.strip()
            ]
            for layer_idx in full_attn_layers:
                assert 0 <= layer_idx < n_layers, (
                    f"FULL_ATTN_LAYERS has out-of-range layer index {layer_idx}, "
                    f"valid range is [0, {n_layers - 1}]"
                )
                page_budgets[layer_idx] = None
        if page_topks is None:
            page_topks = [b and b // 2 for b in page_budgets]
        elif not isinstance(page_topks, (list, tuple)):
            page_topks = [None] * n_unlimited_layers + [page_topks] * (
                n_layers - n_unlimited_layers
            )

        self.page_size = page_size
        self.n_max_pages = n_max_pages
        self.layer2budget = page_budgets
        self.budget2layers = defaultdict(list)
        for i, b in enumerate(page_budgets):
            self.budget2layers[b].append(i)
        self.layer2topk = page_topks
        self.n_sink_pages = n_sink_pages
        self.n_win_pages = n_win_pages
        assert n_win_pages >= 2
        self.use_sparse_attn = use_sparse_attn
        self.page_rep = page_rep
        self.gqa_policy = gqa_policy
        self.score_impl = score_impl
        assert self.page_rep in ("quest", "arkv")
        assert self.gqa_policy in ("maxQ", "avgQ", "maxS", "avgS", "maxSM", "avgSM")
        assert self.score_impl in ("python", "cuda")

        for i in range(n_layers):
            b = self.layer2budget[i]
            k = self.layer2topk[i]
            if b is not None:
                assert k is not None and k < b
                k = k - n_sink_pages - (n_win_pages - 1)
                assert k > 0
                self.layer2topk[i] = k

        self.layout = "NHD"
        self._i32 = dict(dtype=torch.int32, device=self.device)
        self._u8 = dict(dtype=torch.uint8, device=self.device)
        self._fp = dict(dtype=self.dtype, device=self.device)
        self._bool = dict(dtype=torch.bool, device=self.device)
        self._cpu_bool = dict(dtype=torch.bool, device=torch.device("cpu"))

        self._pool = KvPool(n_max_pages, page_size, n_kv_heads, head_dim, dtype, device)
        self.kv_caches: List[KvCache] = [None] * self.n_layers
        self.dg_caches: List[KvCache] = [None] * self.n_layers
        # Keep CPU KV pools below the pinned allocator's 256-GiB size-class
        # boundary.  A request just above that boundary is rounded up sharply
        # and can be killed even when the requested aggregate capacity fits in
        # RAM.  Layers in a group still share one contiguous pool, exactly as
        # before; decode kernels already consume a layer-local buffer and c2p
        # map, so grouping adds no copies or synchronization to the hot path.
        cpu_layer_indices = [
            i for i, budget in enumerate(self.layer2budget) if budget is not None
        ]
        self._cpu_pools: List[KvPool] = []
        self._cpu_layer_pools: List[Optional[KvPool]] = [None] * self.n_layers
        if cpu_layer_indices:
            cpu_pages_per_layer = n_max_cpu_pages // len(cpu_layer_indices)
            if cpu_pages_per_layer <= 0:
                raise ValueError(
                    "CPU KV pool is too small to provide one page per sparse layer"
                )
            cpu_page_bytes = (
                2 * page_size * n_kv_heads * head_dim * dtype.itemsize
            )
            max_pinned_pool_gib = float(
                os.getenv("FREEKV_MAX_PINNED_POOL_GIB", "255")
            )
            max_pinned_pool_pages = int(
                max_pinned_pool_gib * (1 << 30) // cpu_page_bytes
            )
            if max_pinned_pool_pages < cpu_pages_per_layer:
                raise ValueError(
                    "FREEKV_MAX_PINNED_POOL_GIB is too small for one layer's "
                    "CPU KV allocation"
                )
            layers_per_pool = max_pinned_pool_pages // cpu_pages_per_layer
            for group_start in range(0, len(cpu_layer_indices), layers_per_pool):
                group = cpu_layer_indices[
                    group_start : group_start + layers_per_pool
                ]
                pool = KvPool(
                    cpu_pages_per_layer * len(group),
                    page_size,
                    n_kv_heads,
                    head_dim,
                    dtype,
                    torch.device("cpu"),
                    layout=cpu_layout,
                )
                self._cpu_pools.append(pool)
                for layer_idx in group:
                    self._cpu_layer_pools[layer_idx] = pool
        self.cpu_kv_caches: List[KvCache] = [None] * self.n_layers
        self.topk_dout: Tensor = None
        self.topk_iout: Tensor = None
        self.topk_newi: Tensor = None
        self.topk_rids: Tensor = None
        self.topk_buff: Tensor = None

        self.kv_last_page_len = 0
        self.kv_last_page_lens: Tensor = None
        self.kv_indptrs_tab: Dict[int, Tensor] = {b: None for b in self.budget2layers}
        self.kv_decode_indptrs_tab: Dict[int, Tensor] = {
            b: None for b in self.budget2layers
        }

        self.dg_last_page_len = 0
        self.dg_last_page_lens: Tensor = None
        self.dg_indptrs: Tensor = None

        # Keep one configurable FlashInfer workspace per distinct layer budget.
        wbufs = [torch.empty(workspace_bytes, **self._u8) for _ in self.budget2layers]
        self.prefill_handler = kernels.BatchPrefillWithPagedKVCacheWrapper(
            wbufs[0], self.layout
        )
        # Large CPU-offload batches are prefetched in small row groups so the
        # QKV projection does not materialize B * sequence_length activations.
        # Keep a separate wrapper because the regular handler remains planned
        # for the complete batch until _finish_prefill finalizes the state.
        self.prefill_chunk_handler = kernels.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(workspace_bytes, **self._u8), self.layout
        )
        self.prefill_handler_tab = {
            b: kernels.BatchPrefillWithPagedKVCacheWrapper(w, self.layout)
            for b, w in zip(self.budget2layers, wbufs)
        }
        self.decode_handler_tab = {
            b: kernels.BatchDecodeWithPagedKVCacheWrapper(w, self.layout)
            for b, w in zip(self.budget2layers, wbufs)
        }

        self.default_stream = torch.cuda.default_stream(self.device)
        self.prefill_backup_stream = torch.cuda.Stream(self.device)
        self.prefill_backup_events = [None] * self.n_layers
        self.prefill_evicted_pages = [None] * self.n_layers
        self.decode_backup_stream = torch.cuda.Stream(self.device)

        # kv heads within the same group have common selection indices
        assert group_size is None or n_groups is None
        if group_size is None and n_groups is None:
            n_groups = 1
            group_size = n_kv_heads
        elif group_size is None:
            assert n_kv_heads % n_groups == 0
            group_size = n_kv_heads // n_groups
        else:
            assert n_kv_heads % group_size == 0
            n_groups = n_kv_heads // group_size
        self.group_size = group_size
        self.n_groups = n_groups

        assert recall_impl in ("arkvale", "torch_cpy", "cuda_cpy", "zero_copy"), f"Unknown recall_impl: {recall_impl}"
        self.recall_impl = recall_impl
        self.recall_buf1 = torch.empty((0), **self._fp)
        self.recall_buf2 = torch.empty((0), **self._fp)
        if page_budgets[-1] is not None and cpu_layout == "HND" and recall_impl in ("cuda_cpy", "zero_copy"):
            recall_shape = (
                page_budgets[-1], group_size, 2, page_size, head_dim
            )
            # The upstream asynchronous path shares two staging buffers across
            # all layers. Multiple worker threads can then interleave a later
            # H2D copy with an earlier dispatch. Per-layer buffers remove that
            # race for a modest amount of GPU memory.
            if spec_ret:
                recall_shape = (n_layers, *recall_shape)
            self.recall_buf1 = torch.empty(recall_shape, **self._fp)
            self.recall_buf2 = torch.empty(recall_shape, **self._fp)

        assert n_recall_stream % 2 == 0
        self.n_recall_stream = n_recall_stream
        self.recall_streams = [torch.cuda.Stream(self.device)
                                for _ in range(n_recall_stream)]
        # Blocking CPU recall uses these per-layer events to turn the final
        # device-wide stream synchronize into a dependency on the active
        # compute stream. The old host-synchronous path remains available via
        # FREEKV_LEGACY_RECALL for debugging and A/B measurements.
        self.blocking_recall_events = [
            (torch.cuda.Event(), torch.cuda.Event()) for _ in range(n_layers)
        ]
        for recall_evt1, recall_evt2 in self.blocking_recall_events:
            recall_evt1.record()
            recall_evt2.record()

        self.spec_ret = spec_ret
        self.corr_impl = corr_impl or os.getenv("CORR_IMPL", "managed_cuda")
        assert self.corr_impl in ("torch", "managed_cuda")
        self.corr_max_batch = corr_max_batch
        assert self.corr_max_batch > 0
        self.to_corr_gpu = torch.empty((self.corr_max_batch, self.n_kv_heads), **self._bool)
        self.need_corr_gpu = torch.empty((1,), **self._bool)
        self.to_corr_cpu_pinned = torch.empty(
            (self.corr_max_batch, self.n_kv_heads), pin_memory=True, **self._cpu_bool
        )
        self.need_corr_cpu_pinned = torch.empty((1,), pin_memory=True, **self._cpu_bool)
        self.to_corr_managed = None
        if self.corr_impl == "managed_cuda":
            # A correction mask can outlive the layer call while the
            # complementary recall runs on the worker. Per-layer managed
            # storage prevents the next layer from overwriting that mask.
            self.to_corr_managed = [
                kernels.alloc_managed_bool(
                    self.corr_max_batch, self.n_kv_heads
                )
                for _ in range(self.n_layers)
            ]
        if spec_ret:
            assert self.recall_impl in ("cuda_cpy", "zero_copy") and cpu_layout == "HND", f"{self.recall_impl=} {cpu_layout=}"
            self.compute_stream = torch.cuda.Stream(self.device)
            self.spec_ret_recall_status = [None] * n_layers
            self.async_recall_jobs = [None] * n_layers
            self.async_select_streams = [
                torch.cuda.Stream(self.device) for _ in range(n_layers)
            ]
            self.async_query_ready_events = [
                torch.cuda.Event() for _ in range(n_layers)
            ]
            self.async_selection_ready_events = [
                torch.cuda.Event() for _ in range(n_layers)
            ]
            self.async_safe_to_overwrite_events = [
                torch.cuda.Event() for _ in range(n_layers)
            ]
            self.spec_ret_recall_events = [
                (torch.cuda.Event(), torch.cuda.Event()) for _ in range(n_layers)
            ]
            for e1, e2 in self.spec_ret_recall_events:
                # init to be a valid event...
                e1.record()
                e2.record()
            if self.recall_impl == "cuda_cpy":
                try:
                    kernels.init_recall_thread_pool(thread_pool_size)
                    atexit.register(self._shutdown_cpp_pool)
                except Exception as e:
                    raise RuntimeError("cannot initialize thread pool") from e
            self.corr = corr
            self.last_step_q = [None] * n_layers
        else:
            self.compute_stream = self.default_stream
            self.async_recall_jobs = []
            self.async_select_streams = []
            self.async_query_ready_events = []
            self.async_selection_ready_events = []
            self.async_safe_to_overwrite_events = []
            self.spec_ret_recall_events = []

        self.recall_stat_ms = []
        self.sel_stat_ms = []
        self.corr_checks = [0] * n_layers
        self.corr_triggers = [0] * n_layers

        # Kept as an instance attribute so tests and experiment variants can
        # replace the fused correction implementation without patching module
        # globals.
        self.kernels_get_corr_probe = kernels.get_corr_probe_managed_cuda
        self.cpu_c2p_gpu = [None] * self.n_layers

    def _shutdown_cpp_pool(self):
        try:
            kernels.shutdown_recall_thread_pool()
        except Exception as e:
            raise RuntimeError("cannot shutdown thread pool") from e

    def _recall_buffers(self, layer_idx: int):
        if self.recall_buf1.dim() == 6:
            return self.recall_buf1[layer_idx], self.recall_buf2[layer_idx]
        return self.recall_buf1, self.recall_buf2


    def get_corr_trigger_stats(self):
        total_checks = sum(self.corr_checks)
        total_triggers = sum(self.corr_triggers)
        total_rate = (total_triggers / total_checks) if total_checks > 0 else 0.0
        return {
            "total_checks": total_checks,
            "total_triggers": total_triggers,
            "total_rate": total_rate,
            "layer_checks": self.corr_checks,
            "layer_triggers": self.corr_triggers,
        }

    @property
    def seq_len(self):
        return self.kv_caches[0].seq_len

    @property
    def n_pages(self):
        return self.kv_caches[0].n_pages

    @property
    def batch_size(self):
        return self.kv_caches[0].batch_size

    def _prepare_prefill(self, bsz, q_len):
        self._pool.clear()
        self.kv_caches = [
            KvCache(
                self._pool,
                bsz,
                self.layer2budget[i],
                self.n_sink_pages,
                self.n_win_pages,
                n_groups=self.n_groups,
            )
            for i in range(self.n_layers)
        ]
        self.dg_caches = [
            self.layer2budget[i] and KvCache(self._pool, bsz)
            for i in range(self.n_layers)
        ]
        for pool in self._cpu_pools:
            pool.clear()
        self.cpu_kv_caches = [
            None if pool is None else KvCache(pool, bsz)
            for pool in self._cpu_layer_pools
        ]

        max_topk = max([k for k in self.layer2topk if k] + [0])
        max_cap = max([b for b in self.layer2budget if b] + [0])
        bsz1 = bsz * self.n_groups
        self.topk_dout = torch.empty([self.n_layers, bsz1 * max_cap], **self._fp)
        self.topk_iout = torch.empty(
            [self.n_layers, bsz1 * (max_topk + self.n_sink_pages + self.n_win_pages)], **self._i32
        )
        self.topk_newi = torch.empty([self.n_layers, bsz1 * max_cap], **self._fp)
        self.topk_rids = torch.empty([self.n_layers, bsz1 * (max_topk + 1)], **self._i32)

        self.topk_buff = torch.empty([self.n_layers, bsz1 * (1 << 10)], **self._u8)
        # we do not pre-allocate real kv-pages before prefill
        [kvc.prefill_alloc_n_tokens(q_len) for kvc in self.cpu_kv_caches if kvc]
        self.cpu_c2p_gpu = [
            None if kvc is None else kvc.c2p.to(self.device)
            for kvc in self.cpu_kv_caches
        ]
        n_kv_pages = (q_len + self.page_size - 1) // self.page_size
        self.kv_last_page_len = (q_len - 1) % self.page_size + 1
        self.kv_last_page_lens = torch.tensor(
            [self.kv_last_page_len] * bsz, **self._i32
        )
        for b in self.kv_indptrs_tab:
            self.kv_indptrs_tab[b] = kv_indptr = torch.arange(
                0, bsz * n_kv_pages + 1, n_kv_pages, **self._i32
            )

        n_filled_kv_pages = n_kv_pages - 1
        [
            dgc.prefill_alloc_n_tokens(n_filled_kv_pages, self.alloc_page)
            for dgc in self.dg_caches
            if dgc
        ]
        n_dg_pages = (n_filled_kv_pages + self.page_size - 1) // self.page_size
        self.dg_last_page_len = ((n_filled_kv_pages - 1) % self.page_size + 1
                                 if n_filled_kv_pages else 0)
        self.dg_last_page_lens = torch.tensor(
            [self.dg_last_page_len] * bsz, **self._i32
        )
        self.dg_indptrs = (torch.arange(0, bsz * n_dg_pages + 1, n_dg_pages, **self._i32)
                          if n_dg_pages else torch.zeros(bsz + 1, **self._i32))

        self.rope_indptr = torch.arange(0, (bsz+1)*q_len, q_len, **self._i32)
        self.rope_offsets = torch.zeros(bsz, **self._i32)

        qo_indptr = torch.arange(0, bsz * q_len + 1, q_len, **self._i32)
        self.prefill_handler.begin_forward(
            qo_indptr,
            kv_indptr,
            self.kv_last_page_lens,
            self.n_qo_heads,
            self.n_kv_heads,
            self.head_dim,
            self.page_size,
            self.dtype,
        )

    def prepare_chunked_prefill(self, bsz: int, q_len: int) -> None:
        """Allocate one logical batch while allowing row-group prefill.

        Decode still sees a single batch of ``bsz`` requests.  Only the
        untimed prefill projection/attention is split into smaller row groups.
        """
        self._prepare_prefill(bsz, q_len)
        n_kv_pages = (q_len + self.page_size - 1) // self.page_size
        for layer_idx, kvc in enumerate(self.kv_caches):
            kvc.seq_len = q_len
            kvc.c2p = torch.full(
                (bsz, n_kv_pages), -1, **kvc._i32
            )
            if kvc.budget is not None:
                kvc.cc2gp = torch.full(
                    (bsz, n_kv_pages), -1, **kvc._i32
                )
                real_pages = min(n_kv_pages, kvc.budget)
                kvc.gc2cc = torch.arange(real_pages, **kvc._i32).expand(bsz, -1).clone()

    def _chunk_indptr(self, bsz: int, pages: int) -> Tensor:
        return torch.arange(0, bsz * pages + 1, pages, **self._i32)

    def _allocate_prefill_slice(
        self, layer_idx: int, batch_start: int, batch_end: int
    ) -> None:
        kvc = self.kv_caches[layer_idx]
        rows = batch_end - batch_start
        pages = kvc.n_pages
        physical = torch.tensor(
            [self.alloc_page() for _ in range(rows * pages)], **self._i32
        ).reshape(rows, pages)
        kvc.c2p[batch_start:batch_end].copy_(physical)
        if kvc.budget is not None:
            kvc.cc2gp[batch_start:batch_end].copy_(physical)

    def append_paged_kv_cache_slice(
        self,
        layer_idx: int,
        keys: Tensor,
        vals: Tensor,
        batch_start: int,
        batch_end: int,
    ) -> None:
        kvc = self.kv_caches[layer_idx]
        rows = batch_end - batch_start
        kernels.append_paged_kv_cache(
            keys,
            vals,
            kvc.buffer,
            kvc.c2p[batch_start:batch_end],
            self._chunk_indptr(rows, kvc.n_pages),
            self.kv_last_page_lens[:rows],
            self.layout,
        )

    def _copy_prefill_slice_to_cpu(
        self, layer_idx: int, batch_start: int, batch_end: int
    ) -> None:
        """Copy one row group into pinned HND storage in a few large transfers."""
        kvc = self.kv_caches[layer_idx]
        cpu_kvc = self.cpu_kv_caches[layer_idx]
        if cpu_kvc is None:
            return
        cpu_ids = cpu_kvc.c2p[batch_start:batch_end].reshape(-1).to(torch.long)
        sorted_cpu_ids, order = cpu_ids.sort()
        if sorted_cpu_ids.numel() == 0:
            return
        first = int(sorted_cpu_ids[0])
        last = int(sorted_cpu_ids[-1])
        contiguous = last - first + 1 == sorted_cpu_ids.numel()
        if contiguous and torch.equal(
            sorted_cpu_ids,
            torch.arange(first, last + 1, dtype=torch.long),
        ):
            gpu_ids = kvc.c2p[batch_start:batch_end].reshape(-1)
            gpu_ids = gpu_ids[order.to(gpu_ids.device)]
            source = kvc.buffer[gpu_ids]
            if cpu_kvc.layout == "HND":
                source = source.permute(0, 3, 1, 2, 4).contiguous()
            cpu_kvc.buffer[first : last + 1].copy_(source, non_blocking=True)
            return

        # This path is not expected for a fresh monotonic pool, but preserves
        # correctness if a future allocator returns fragmented CPU page ids.
        for cpu_id, gpu_id in zip(cpu_ids, kvc.c2p[batch_start:batch_end].reshape(-1)):
            page = kvc.buffer[gpu_id]
            if cpu_kvc.layout == "HND":
                page = page.permute(2, 0, 1, 3).contiguous()
            cpu_kvc.buffer[cpu_id].copy_(page, non_blocking=True)

    def _save_prefill_digests_slice(
        self,
        layer_idx: int,
        keys: Tensor,
        batch_start: int,
        batch_end: int,
    ) -> None:
        dgc = self.dg_caches[layer_idx]
        if dgc is None:
            return
        filled_pages = dgc.seq_len
        if filled_pages == 0:
            return
        filled_keys = keys[:, : filled_pages * self.page_size].reshape(
            keys.shape[0],
            filled_pages,
            self.page_size,
            self.n_kv_heads,
            self.head_dim,
        )
        maximum, minimum = self._summarize_keys(filled_keys)
        rows = batch_end - batch_start
        kernels.append_paged_kv_cache(
            maximum,
            minimum,
            dgc.buffer,
            dgc.c2p[batch_start:batch_end],
            self._chunk_indptr(rows, dgc.n_pages),
            self.dg_last_page_lens[:rows],
            self.layout,
        )

    def prefill_sdpa_slice(
        self,
        layer_idx: int,
        query: Tensor,
        batch_start: int,
        batch_end: int,
    ) -> Tensor:
        kvc = self.kv_caches[layer_idx]
        rows, q_len = query.shape[:2]
        qo_indptr = torch.arange(0, rows * q_len + 1, q_len, **self._i32)
        kv_indptr = self._chunk_indptr(rows, kvc.n_pages)
        last_page_lens = self.kv_last_page_lens[:rows]
        self.prefill_chunk_handler.begin_forward(
            qo_indptr,
            kv_indptr,
            last_page_lens,
            self.n_qo_heads,
            self.n_kv_heads,
            self.head_dim,
            self.page_size,
            self.dtype,
        )
        try:
            return self.prefill_chunk_handler.forward(
                query,
                kvc.buffer,
                kvc.c2p[batch_start:batch_end],
            )
        finally:
            self.prefill_chunk_handler.end_forward()

    def _estimate_prefill_scores_slice(
        self,
        layer_idx: int,
        query: Tensor,
        batch_start: int,
        batch_end: int,
    ) -> Tensor:
        dgc = self.dg_caches[layer_idx]
        rows = batch_end - batch_start
        c2p = dgc.c2p[batch_start:batch_end]
        indptr = self._chunk_indptr(rows, dgc.n_pages)
        last_page_lens = self.dg_last_page_lens[:rows]
        if self.score_impl == "cuda":
            return kernels.estimate_scores(
                query,
                dgc.buffer,
                c2p,
                indptr,
                last_page_lens,
                dgc.seq_len,
                self.layout,
                1,
            )
        digest_pages = dgc.buffer[c2p]
        maximum = digest_pages[:, :, 0].reshape(
            rows, -1, self.n_kv_heads, self.head_dim
        )[:, : dgc.seq_len]
        minimum = digest_pages[:, :, 1].reshape(
            rows, -1, self.n_kv_heads, self.head_dim
        )[:, : dgc.seq_len]
        return utils.quest_scores(
            query,
            minimum,
            maximum,
            self.gqa_policy,
            self.n_qo_heads,
            self.n_kv_heads,
        )

    def _evict_prefill_slice(
        self,
        layer_idx: int,
        query: Tensor,
        batch_start: int,
        batch_end: int,
    ) -> None:
        kvc = self.kv_caches[layer_idx]
        if kvc.budget is None or kvc.n_pages <= kvc.budget:
            return
        # The CPU backup must consume the full pages before they are returned
        # to the shared GPU pool.
        self.prefill_backup_stream.synchronize()
        rows = batch_end - batch_start
        ns = max(2, kvc.n_sink_pages)
        nw = kvc.n_win_pages
        topk = kvc.budget - ns - nw
        scores = self._estimate_prefill_scores_slice(
            layer_idx, query, batch_start, batch_end
        ).reshape(rows, -1)
        logical_pages = scores.shape[-1] + 1
        selected = utils.stable_topk_indices(
            scores[:, ns : logical_pages - nw], topk
        ).to(torch.long).add_(ns)
        sink = torch.arange(ns, device=self.device, dtype=torch.long).expand(rows, -1)
        recent = torch.arange(
            logical_pages - nw,
            logical_pages,
            device=self.device,
            dtype=torch.long,
        ).expand(rows, -1)
        logical = torch.cat((sink, selected, recent), dim=-1)
        row_maps = kvc.cc2gp[batch_start:batch_end]
        physical = row_maps.gather(1, logical)
        evicted = row_maps.clone()
        evicted.scatter_(1, logical, -1)
        kvc.c2p[batch_start:batch_end, : kvc.budget].copy_(physical)
        kvc.c2p[batch_start:batch_end, kvc.budget :].fill_(-1)
        kvc.gc2cc[batch_start:batch_end].copy_(logical.to(torch.int32))
        row_maps.fill_(-1)
        row_maps.scatter_(1, logical, physical)
        for page_id in evicted[evicted.ge(0)].tolist():
            kvc.pool.free_page(page_id)

    def chunked_prefill_layer(
        self,
        layer_idx: int,
        query: Tensor,
        keys: Tensor,
        values: Tensor,
        batch_start: int,
        batch_end: int,
    ) -> Tensor:
        self._allocate_prefill_slice(layer_idx, batch_start, batch_end)
        self.append_paged_kv_cache_slice(
            layer_idx, keys, values, batch_start, batch_end
        )
        budget = self.layer2budget[layer_idx]
        if budget is not None:
            self.prefill_backup_stream.wait_stream(self.compute_stream)
            with torch.cuda.stream(self.prefill_backup_stream):
                self._copy_prefill_slice_to_cpu(layer_idx, batch_start, batch_end)
            self._save_prefill_digests_slice(
                layer_idx, keys, batch_start, batch_end
            )
        output = self.prefill_sdpa_slice(
            layer_idx, query, batch_start, batch_end
        )
        if budget is not None:
            self._evict_prefill_slice(
                layer_idx,
                query[:, -1:].contiguous(),
                batch_start,
                batch_end,
            )
        return output

    def finish_chunked_prefill(self, bsz: int, q_len: int) -> None:
        self.prefill_backup_stream.synchronize()
        for kvc in self.kv_caches:
            if kvc.budget is None:
                continue
            kvc.c2p = kvc.c2p[:, : kvc.budget].contiguous()
            kvc.gc2cc = (
                kvc.gc2cc.reshape(bsz, 1, kvc.n_real_pages)
                .expand(bsz, self.n_groups, kvc.n_real_pages)
                .contiguous()
            )
            kvc.cc2gp = (
                kvc.cc2gp.reshape(bsz, 1, -1)
                .expand(bsz, self.n_groups, kvc.cc2gp.shape[-1])
                .contiguous()
            )
        self.cpu_c2p_gpu = [
            None if kvc is None else kvc.c2p.to(self.device)
            for kvc in self.cpu_kv_caches
        ]
        self._finish_prefill(bsz, q_len)

    def _finish_prefill(self, bsz, q_len):
        # Every bounded layer backs up its full prefill KV on this stream. Pool
        # pressure waits some events while allocating later layers, but the last
        # outstanding backups may otherwise race the first decode recall.
        self.prefill_backup_stream.synchronize()
        for b, ls in self.budget2layers.items():
            n_kv_pages = utils.all_eq(self.kv_caches[l].n_real_pages for l in ls)
            self.kv_decode_indptrs_tab[b] = self.kv_indptrs_tab[b] = torch.arange(
                0, bsz * n_kv_pages + 1, n_kv_pages, **self._i32
            )
            if b is not None and self.use_sparse_attn:
                topk = utils.all_eq(self.layer2topk[l] for l in ls)
                n_kv_pages = min(
                    self.n_sink_pages + topk + self.n_win_pages, n_kv_pages
                )
                self.kv_decode_indptrs_tab[b] = torch.arange(
                    0, bsz * n_kv_pages + 1, n_kv_pages, **self._i32
                )
        self.prefill_handler.end_forward()

    def _prepare_decode(self, bsz):
        if self.spec_ret and self.kv_last_page_len == self.page_size:
            # Page allocation mutates every layer's forward/reverse maps. Make
            # all selectors from the preceding token visible first; this wait
            # occurs only once per page rather than once per decode step.
            self.wait_all_async_recalls()
        if self.kv_last_page_len + 1 >= self.page_size:
            self.compute_stream.wait_stream(self.decode_backup_stream)
        pre = [kvc.n_real_pages for kvc in self.kv_caches]
        n_new_kv_pages = utils.all_eq(
            kvc.decode_alloc_1_token(self.alloc_page) for kvc in self.kv_caches
        )
        self.kv_last_page_len = utils.all_eq(
            kvc.last_page_len for kvc in self.kv_caches
        )
        self.kv_last_page_lens = torch.tensor(
            [self.kv_last_page_len] * bsz, **self._i32
        )
        cpu_new_pages = [
            kvc.decode_alloc_1_token() for kvc in self.cpu_kv_caches if kvc
        ]
        if cpu_new_pages and utils.all_eq(cpu_new_pages) > 0:
            self.cpu_c2p_gpu = [
                None if kvc is None else kvc.c2p.to(self.device)
                for kvc in self.cpu_kv_caches
            ]

        if n_new_kv_pages > 0:
            assert n_new_kv_pages == 1

            cur = [kvc.n_real_pages for kvc in self.kv_caches]
            for b, ls in self.budget2layers.items():
                n_new_kv_real_pages = utils.all_eq(cur[l] - pre[l] for l in ls)
                if n_new_kv_real_pages > 0:
                    n_kv_pages = self.kv_caches[ls[0]].n_real_pages
                    self.kv_decode_indptrs_tab[b] = self.kv_indptrs_tab[b] = (
                        torch.arange(0, bsz * n_kv_pages + 1, n_kv_pages, **self._i32)
                    )
                    if b is not None and self.use_sparse_attn:
                        topk = utils.all_eq(self.layer2topk[l] for l in ls)
                        n_kv_pages = min(
                            self.n_sink_pages + topk + self.n_win_pages, n_kv_pages
                        )
                        self.kv_decode_indptrs_tab[b] = torch.arange(
                            0, bsz * n_kv_pages + 1, n_kv_pages, **self._i32
                        )

            dg_caches = [dgc for dgc in self.dg_caches if dgc]
            if len(dg_caches) > 0:
                n_new_dg_pages = utils.all_eq(
                    dgc.decode_alloc_1_token(self.alloc_page) for dgc in dg_caches
                )
                self.dg_last_page_len = utils.all_eq(
                    dgc.last_page_len for dgc in dg_caches
                )
                self.dg_last_page_lens = torch.tensor(
                    [self.dg_last_page_len] * bsz, **self._i32
                )
                if n_new_dg_pages > 0:
                    assert n_new_dg_pages == 1
                    n_dg_pages = utils.all_eq(dgc.n_real_pages for dgc in dg_caches)
                    self.dg_indptrs = torch.arange(
                        0, bsz * n_dg_pages + 1, n_dg_pages, **self._i32
                    )

                with torch.cuda.stream(self.decode_backup_stream):
                    [self.decode_backup_1_page(l) for l in range(self.n_layers)]
                # The page that just left the recent window is immediately
                # eligible for retrieval. Make its CPU copy visible before
                # selection can recall it on another CUDA stream.
                self.compute_stream.wait_stream(self.decode_backup_stream)
                [self.decode_save_1_digest(l) for l in range(self.n_layers)]

        self.rope_indptr = torch.arange(0, bsz+1, 1, **self._i32)
        self.rope_offsets = torch.full((bsz,), self.seq_len, **self._i32)

        for b, h in self.decode_handler_tab.items():
            h.begin_forward(
                self.kv_decode_indptrs_tab[b],
                self.kv_last_page_lens,
                self.n_qo_heads,
                self.n_kv_heads,
                self.head_dim,
                self.page_size,
                data_type=self.dtype,
            )

    def _finish_decode(self, bsz):
        for handler in self.decode_handler_tab.values():
            handler.end_forward()

    def begin_forward(self, bsz, q_len, is_prefill=None):
        if is_prefill is None:
            is_prefill = q_len > 1
        if is_prefill:
            self._prepare_prefill(bsz, q_len)
        else:
            self._prepare_decode(bsz)

    def end_forward(self, bsz, q_len, is_prefill=None):
        if is_prefill is None:
            is_prefill = q_len > 1
        if is_prefill:
            self._finish_prefill(bsz, q_len)
        else:
            self._finish_decode(bsz)

    def append_paged_kv_cache(self, layer_idx: int, keys: Tensor, vals: Tensor):
        kvc = self.kv_caches[layer_idx]
        kernels.append_paged_kv_cache(
            keys,
            vals,
            kvc.buffer,
            kvc.c2p,
            self.kv_indptrs_tab[self.layer2budget[layer_idx]],
            self.kv_last_page_lens,
            self.layout,
        )

    def save_digests(self, layer_idx: int, digest: Digest):
        dgc = self.dg_caches[layer_idx]
        kernels.append_paged_kv_cache(
            *digest,
            dgc.buffer,
            dgc.c2p,
            self.dg_indptrs,
            self.dg_last_page_lens,
            self.layout,
        )

    def estimate_scores(
        self, layer_idx: int, query_states: Tensor, n_groups: int = None
    ):
        dgc = self.dg_caches[layer_idx]
        if n_groups is None:
            n_groups = self.n_groups
        if self.score_impl == "cuda":
            return kernels.estimate_scores(
                query_states,
                dgc.buffer,
                dgc.c2p,
                self.dg_indptrs,
                self.dg_last_page_lens,
                dgc.seq_len,
                self.layout,
                n_groups,
            )
        digest_pages = dgc.buffer[dgc.c2p]
        maximum = digest_pages[:, :, 0].reshape(
            self.batch_size, -1, self.n_kv_heads, self.head_dim
        )[:, : dgc.seq_len]
        minimum = digest_pages[:, :, 1].reshape(
            self.batch_size, -1, self.n_kv_heads, self.head_dim
        )[:, : dgc.seq_len]
        if n_groups is not None:
            per_query_head = utils.quest_per_query_scores(
                query_states,
                minimum,
                maximum,
                self.n_qo_heads,
                self.n_kv_heads,
            )
            return per_query_head.reshape(
                query_states.shape[0],
                n_groups,
                self.n_qo_heads // n_groups,
                dgc.seq_len,
            ).mean(dim=2)
        return utils.quest_scores(
            query_states,
            minimum,
            maximum,
            self.gqa_policy,
            self.n_qo_heads,
            self.n_kv_heads,
        )

    def select_topk(self, layer_idx: int, scores: Tensor):
        """Select and map pages with deterministic score-tie handling.

        The upstream RAFT radix selector does not define an order for equal
        bfloat16 scores. Equal scores are common after avgSM aggregation, so its
        output can vary between launches. Stable argsort preserves logical page
        order for ties while retaining FreeKV's score-based Top-K and CPU recall.
        """
        bsz = self.batch_size * self.n_groups
        budget = self.layer2budget[layer_idx]
        topk = self.layer2topk[layer_idx]
        kvc = self.kv_caches[layer_idx]
        ns = self.n_sink_pages
        nw = self.n_win_pages
        eids_range = topk + ns + nw
        eids = self.topk_iout[layer_idx, : bsz * eids_range].view(bsz, eids_range)
        rids = self.topk_rids[layer_idx, : bsz * (topk + 1)].view(bsz, topk + 1)
        scores = scores.reshape(bsz, -1)
        cc2gp = kvc.cc2gp.reshape(bsz, -1)
        gc2cc = kvc.gc2cc.reshape(bsz, -1)
        logical_pages = cc2gp.shape[-1]
        assert logical_pages == scores.shape[-1] + 1
        assert budget == gc2cc.shape[-1] == eids_range

        if scores.is_cuda and scores.dtype == torch.bfloat16 and os.getenv(
            "FREEKV_PYTHON_SELECT"
        ) != "1":
            kernels.select_topk_deterministic_bf16(
                scores, eids, cc2gp, gc2cc, rids, topk, ns, nw
            )
            return eids, rids

        candidates = scores[:, ns : logical_pages - nw]
        selected = utils.stable_topk_indices(candidates, topk)
        selected = selected.to(torch.long).add_(ns)
        recent = torch.arange(
            logical_pages - nw, logical_pages, device=self.device, dtype=torch.long
        )

        # The reference implementation above this block is deliberately kept
        # as a fallback for debugging. The vectorized path below preserves its
        # ordering and mapping rules without a Python loop over batch/GQA rows.
        if os.getenv("FREEKV_LEGACY_SELECT") == "1":
            rids.zero_()
            middle_slots = torch.arange(
                ns, budget - nw, device=self.device, dtype=torch.long
            )
            for row in range(bsz):
                row_map = cc2gp[row]
                row_reverse = gc2cc[row]
                row_selected = selected[row]
                selected_pool = row_map.gather(0, row_selected)
                resident = selected_pool.ne(-1)
                resident_pool = selected_pool[resident]
                missing_pages = row_selected[~resident]
                n_recall = missing_pages.numel()

                eids[row, :ns] = row_map[:ns]
                n_resident = resident_pool.numel()
                eids[row, ns : ns + n_resident] = resident_pool

                if n_recall:
                    resident_middle_pages = row_reverse.gather(0, middle_slots)
                    resident_scores = scores[row].gather(
                        0, resident_middle_pages.to(torch.long)
                    )
                    evict_order = utils.stable_topk_indices(
                        resident_scores, n_recall, largest=False
                    )
                    evict_slots = middle_slots.gather(0, evict_order)
                    old_pages = row_reverse.gather(0, evict_slots).to(torch.long)
                    recalled_pool = row_map.gather(0, old_pages)

                    row_map.scatter_(0, old_pages, -1)
                    row_map.scatter_(0, missing_pages, recalled_pool)
                    row_reverse.scatter_(0, evict_slots, missing_pages.to(torch.int32))

                    eids[row, ns + n_resident : ns + topk] = recalled_pool
                    rids[row, 0] = n_recall
                    rids[row, 1 : n_recall + 1] = missing_pages.to(torch.int32)

                eids[row, ns + topk :] = row_map.gather(0, recent)
            return eids, rids

        rids.zero_()
        eids.fill_(-1)
        row_ids = torch.arange(bsz, device=scores.device, dtype=torch.long)
        row_grid = row_ids[:, None].expand(bsz, topk)
        selected_pool = cc2gp.gather(1, selected)
        resident = selected_pool.ne(-1)
        missing = ~resident
        n_recall = missing.sum(dim=1, dtype=torch.long)
        n_resident = resident.sum(dim=1, dtype=torch.long)

        # Compact the selected resident pages in their score order.
        resident_rank = resident.to(torch.long).cumsum(dim=1) - 1
        resident_valid = resident
        eids[row_grid[resident_valid], ns + resident_rank[resident_valid]] = (
            selected_pool[resident_valid]
        )
        eids[:, :ns] = cc2gp[:, :ns]

        # Compact missing logical pages. These are kept in selected-page order,
        # matching the recall-id order used by the existing kernel.
        missing_rank = missing.to(torch.long).cumsum(dim=1) - 1
        missing_compact = torch.zeros_like(selected)
        missing_compact[row_grid[missing], missing_rank[missing]] = selected[missing]

        middle_slots = torch.arange(
            ns, budget - nw, device=scores.device, dtype=torch.long
        )
        resident_middle_pages = gc2cc[:, middle_slots]
        resident_scores = scores.gather(1, resident_middle_pages.to(torch.long))
        evict_order = utils.stable_topk_indices(
            resident_scores, middle_slots.numel(), largest=False
        )
        evict_slots = middle_slots.expand(bsz, -1).gather(1, evict_order)
        old_pages = gc2cc.gather(1, evict_slots)
        recalled_pool = cc2gp.gather(1, old_pages.to(torch.long))
        recall_rank = torch.arange(
            evict_slots.shape[1], device=scores.device, dtype=torch.long
        )[None, :].expand(bsz, -1)
        recall_valid = recall_rank < n_recall[:, None]
        recall_rows = row_ids[:, None].expand_as(recall_valid)[recall_valid]
        recall_slots = evict_slots[recall_valid]
        recall_pages = missing_compact[:, : evict_slots.shape[1]][recall_valid]
        recall_pool = recalled_pool[recall_valid]

        # Advanced indexing updates only valid entries, avoiding duplicate
        # scatter indices for rows with fewer recalls than top-k.
        cc2gp[recall_rows, old_pages[recall_valid].to(torch.long)] = -1
        cc2gp[recall_rows, recall_pages.to(torch.long)] = recall_pool
        gc2cc[recall_rows, recall_slots] = recall_pages.to(torch.int32)

        eids[row_grid[recall_valid], ns + n_resident[:, None].expand_as(recall_valid)[recall_valid] + recall_rank[recall_valid]] = recall_pool
        rids[:, 0] = n_recall.to(rids.dtype)
        rids[:, 1 : topk + 1] = missing_compact[:, :topk].to(rids.dtype)
        eids[:, ns + topk :] = cc2gp.gather(1, recent.expand(bsz, -1))
        return eids, rids

    def recall(self, layer_idx: int,
               eids: Tensor, rids: Tensor,
               blocking=True,
               recall_evt1=None,
               recall_evt2=None,
               need_recall_corr=None,):
        nw = self.n_win_pages
        kvc = self.kv_caches[layer_idx]
        cpu_kvc = self.cpu_kv_caches[layer_idx]
        bsz = kvc.batch_size
        gs = self.group_size
        ng = self.n_groups
        eids = eids.reshape(bsz, ng, -1)
        rids = rids.reshape(bsz, ng, -1)
        impl = self.recall_impl

        torch.cuda.nvtx.range_push("recall")
        if impl == "arkvale":
            for i in range(kvc.batch_size):
                for j in range(self.n_groups):
                    nr = rids[i, j, 0]
                    if nr == 0:
                        continue
                    heads = slice(j * gs, (j + 1) * gs)
                    if cpu_kvc.layout == "NHD":
                        for ei, ri in zip(eids[i, j, -(nr + nw) : -nw], rids[i, j, 1 : nr + 1]):
                            kvc.pool[ei][..., heads, :].copy_(
                                cpu_kvc[i, ri][..., heads, :], non_blocking=True
                            )
                    else:
                        for ei, ri in zip(eids[i, j, -(nr + nw) : -nw], rids[i, j, 1 : nr + 1]):
                            kvc.pool[ei][..., heads, :].copy_(
                                cpu_kvc[i, ri][heads, ...].view(2, self.page_size, gs, -1),
                                non_blocking=True
                            )
            torch.cuda.synchronize(self.device)
        else:
            if impl in ("cuda_cpy", "zero_copy") and cpu_kvc.layout == "HND":
                # NOTE: need_recall only valid here
                rs_group = layer_idx % (self.n_recall_stream // 2)
                recall_stream1 = self.recall_streams[rs_group*2]
                recall_stream2 = self.recall_streams[rs_group*2 + 1]
                recall_buf1, recall_buf2 = self._recall_buffers(layer_idx)
                if blocking:
                    mask_is_empty = (
                        need_recall_corr is None
                        or need_recall_corr.numel() == 0
                    )
                    if impl == "zero_copy" and mask_is_empty:
                        # A correction step selects on the compute stream and
                        # consumes the recalled pages immediately.  Keep that
                        # ordering with events, but let the GPU pull KV pages
                        # directly from mapped pinned storage instead of
                        # falling back to the host-submitted staging path.
                        selection_ready = self.async_selection_ready_events[
                            layer_idx
                        ]
                        safe_to_overwrite = self.async_safe_to_overwrite_events[
                            layer_idx
                        ]
                        selection_ready.record(self.compute_stream)
                        safe_to_overwrite.record(self.compute_stream)
                        recall_evt1, recall_evt2 = self.blocking_recall_events[
                            layer_idx
                        ]
                        kernels.recall_zero_copy_async(
                            rids,
                            eids,
                            self.cpu_c2p_gpu[layer_idx],
                            cpu_kvc.buffer,
                            kvc.buffer,
                            ng,
                            gs,
                            nw,
                            recall_stream1.cuda_stream,
                            selection_ready.cuda_event,
                            safe_to_overwrite.cuda_event,
                            recall_evt1.cuda_event,
                            recall_evt2.cuda_event,
                            torch.Tensor(),
                        )
                        self.compute_stream.wait_event(recall_evt1)
                        self.compute_stream.wait_event(recall_evt2)
                    elif os.getenv("FREEKV_LEGACY_RECALL") == "1":
                        kernels.recall_cuda_cpy_cpuhnd_2buf(
                            rids, eids, cpu_kvc.c2p, cpu_kvc.buffer, kvc.buffer,
                            ng, gs, nw, recall_buf1, recall_buf2,
                            recall_stream1.cuda_stream, recall_stream2.cuda_stream,
                            need_recall_corr
                        )
                    else:
                        recall_evt1, recall_evt2 = self.blocking_recall_events[layer_idx]
                        kernels.recall_cuda_cpy_cpuhnd_2buf_async(
                            rids, eids, cpu_kvc.c2p, cpu_kvc.buffer, kvc.buffer,
                            ng, gs, nw, recall_buf1, recall_buf2,
                            recall_stream1.cuda_stream, recall_stream2.cuda_stream,
                            recall_evt1.cuda_event, recall_evt2.cuda_event,
                            need_recall_corr
                        )
                        # Attention consumes the recalled pages immediately;
                        # wait only on the compute stream instead of blocking
                        # the host and every other CUDA stream.
                        self.compute_stream.wait_event(recall_evt1)
                        self.compute_stream.wait_event(recall_evt2)
                else:
                    # non-blocking double buffer
                    kernels.recall_cuda_cpy_cpuhnd_2buf_pool(
                        rids, eids, cpu_kvc.c2p, cpu_kvc.buffer, kvc.buffer,
                        ng, gs, nw, recall_buf1, recall_buf2,
                        recall_stream1.cuda_stream,
                        recall_stream2.cuda_stream,
                        recall_evt1.cuda_event,
                        recall_evt2.cuda_event,
                        need_recall_corr
                    )
            else:
                recall_buf1, _ = self._recall_buffers(layer_idx)
                kernels.recall(rids, eids, cpu_kvc.c2p, cpu_kvc.buffer, kvc.buffer,
                                ng, gs, nw, impl, cpu_kvc.layout, recall_buf1)
        torch.cuda.nvtx.range_pop()

    def estimate_select_recall(self, layer_idx: int, q: Tensor):
        torch.cuda.nvtx.range_push("score&topk")
        scores = self.estimate_scores(layer_idx, q)
        eids, rids = self.select_topk(layer_idx, scores)
        torch.cuda.nvtx.range_pop()

        self.recall(layer_idx, eids, rids, blocking=True, need_recall_corr=torch.Tensor())

    def estimate_select(self, layer_idx: int, q: Tensor):
        torch.cuda.nvtx.range_push("score&topk")
        scores = self.estimate_scores(layer_idx, q)
        eids, rids = self.select_topk(layer_idx, scores)
        torch.cuda.nvtx.range_pop()
        return eids, rids

    def wait_async_recall(self, layer_idx: int) -> bool:
        """Arm and enqueue stream waits for one layer's pending recall."""
        if not self.spec_ret:
            return False
        job_id = self.async_recall_jobs[layer_idx]
        if job_id is None:
            return False
        # The worker records completion events only after it has consumed the
        # selector outputs and enqueued every H2D/dispatch operation. Waiting
        # for this short host-side milestone prevents reuse of an event whose
        # newest record has not been issued yet.
        if job_id >= 0:
            kernels.wait_recall_job_events_armed(job_id)
        completion1, completion2 = self.spec_ret_recall_events[layer_idx]
        self.compute_stream.wait_event(completion1)
        self.compute_stream.wait_event(completion2)
        self.async_recall_jobs[layer_idx] = None
        self.spec_ret_recall_status[layer_idx] = None
        return True

    def wait_all_async_recalls(self) -> None:
        if not self.spec_ret:
            return
        for layer_idx in range(self.n_layers):
            self.wait_async_recall(layer_idx)

    def synchronize_async_recalls(self) -> None:
        if not self.spec_ret:
            return
        self.wait_all_async_recalls()
        self.compute_stream.synchronize()

    def launch_async_recall(
        self,
        layer_idx: int,
        q: Tensor = None,
        eids: Tensor = None,
        rids: Tensor = None,
        need_recall_corr: Tensor = None,
    ) -> None:
        """Select next-step pages off-stream and recall after attention is safe."""
        assert self.spec_ret
        assert self.async_recall_jobs[layer_idx] is None
        kvc = self.kv_caches[layer_idx]
        cpu_kvc = self.cpu_kv_caches[layer_idx]
        bsz = kvc.batch_size
        ng = self.n_groups
        gs = self.group_size
        nw = self.n_win_pages
        query_ready = self.async_query_ready_events[layer_idx]
        selection_ready = self.async_selection_ready_events[layer_idx]
        safe_to_overwrite = self.async_safe_to_overwrite_events[layer_idx]
        select_stream = self.async_select_streams[layer_idx]
        if eids is None or rids is None:
            assert q is not None
            select_stream.wait_event(query_ready)
            q.record_stream(select_stream)
            with torch.cuda.stream(select_stream):
                scores = self.estimate_scores(layer_idx, q)
                eids, rids = self.select_topk(layer_idx, scores)
                selection_ready.record(select_stream)
        else:
            # A correction step already scored/selected the current query.
            # Reuse those outputs and split H2D by correction mask rather than
            # paying for a second selector and a second full recall.
            selection_ready.record(self.compute_stream)

        eids = eids.reshape(bsz, ng, -1)
        rids = rids.reshape(bsz, ng, -1)
        stream_group = layer_idx % (self.n_recall_stream // 2)
        recall_stream1 = self.recall_streams[stream_group * 2]
        recall_stream2 = self.recall_streams[stream_group * 2 + 1]
        completion1, completion2 = self.spec_ret_recall_events[layer_idx]
        recall_buf1, recall_buf2 = self._recall_buffers(layer_idx)
        if self.recall_impl == "zero_copy":
            kernels.recall_zero_copy_async(
                rids,
                eids,
                self.cpu_c2p_gpu[layer_idx],
                cpu_kvc.buffer,
                kvc.buffer,
                ng,
                gs,
                nw,
                recall_stream1.cuda_stream,
                selection_ready.cuda_event,
                safe_to_overwrite.cuda_event,
                completion1.cuda_event,
                completion2.cuda_event,
                torch.Tensor() if need_recall_corr is None else need_recall_corr,
            )
            job_id = -1
        else:
            job_id = kernels.recall_cuda_cpy_cpuhnd_2buf_ordered_pool(
                rids,
                eids,
                cpu_kvc.c2p,
                cpu_kvc.buffer,
                kvc.buffer,
                ng,
                gs,
                nw,
                recall_buf1,
                recall_buf2,
                recall_stream1.cuda_stream,
                recall_stream2.cuda_stream,
                selection_ready.cuda_event,
                safe_to_overwrite.cuda_event,
                completion1.cuda_event,
                completion2.cuda_event,
                torch.Tensor() if need_recall_corr is None else need_recall_corr,
            )
        self.async_recall_jobs[layer_idx] = int(job_id)
        self.spec_ret_recall_status[layer_idx] = (completion1, completion2)

    def estimate_select_recall_pool(self, layer_idx: int, q: Tensor,
                                    recall_evt1: torch.cuda.Event,
                                    recall_evt2: torch.cuda.Event):
        kvc = self.kv_caches[layer_idx]
        cpu_kvc = self.cpu_kv_caches[layer_idx]
        dgc = self.dg_caches[layer_idx]
        bsz = self.batch_size * self.n_groups
        budget = self.layer2budget[layer_idx]
        topk = self.layer2topk[layer_idx]
        ng = self.n_groups
        gs = self.group_size
        ns = self.n_sink_pages
        nw = self.n_win_pages
        eids_range = topk + ns + nw
        dout = self.topk_dout[layer_idx, : bsz * topk].view(bsz, topk)
        eids = self.topk_iout[layer_idx, : bsz * eids_range].view(bsz, eids_range)
        newi = self.topk_newi[layer_idx, : bsz * budget].view(bsz, budget)
        rids = self.topk_rids[layer_idx, : bsz * (topk + 1)].view(bsz, topk + 1)
        buff = self.topk_buff[layer_idx]
        cc2gp = kvc.cc2gp.reshape(bsz, -1)
        gc2cc = kvc.gc2cc.reshape(bsz, -1)

        rs_group = layer_idx % (self.n_recall_stream // 2)
        recall_stream1 = self.recall_streams[rs_group*2]
        recall_stream2 = self.recall_streams[rs_group*2 + 1]
        recall_buf1, recall_buf2 = self._recall_buffers(layer_idx)
        kernels.estimate_select_recall_pool(
            # for estimate
            q, dgc.buffer, dgc.c2p, dgc.seq_len,
            self.dg_indptrs, self.dg_last_page_lens,
            # for topk
            dout, eids, rids, newi, buff,
            cc2gp, gc2cc, topk,
            # for recall
            cpu_kvc.c2p, cpu_kvc.buffer,
            kvc.buffer,
            ng, gs, ns, nw,
            recall_buf1, recall_buf2,
            recall_stream1.cuda_stream, recall_stream2.cuda_stream,
            recall_evt1.cuda_event, recall_evt2.cuda_event
        )

    def prefill_backup_pages(self, layer_idx: int):
        kvc = self.kv_caches[layer_idx]
        cpu_kvc = self.cpu_kv_caches[layer_idx]
        if kvc.budget is None:
            return
        for ci, gi in zip(cpu_kvc.c2p.reshape(-1), kvc.c2p.reshape(-1)):
            if cpu_kvc.layout == "HND":
                # [2, page_size, n_kv_heads, head_dim] => [n_kv_heads, 2, page_size, head_dim]
                cpu_kvc.buffer[ci].copy_(kvc.buffer[gi].permute(2, 0, 1, 3).contiguous(),
                                         non_blocking=True)
            else:
                cpu_kvc.buffer[ci].copy_(kvc.buffer[gi], non_blocking=True)

    def decode_backup_1_page(self, layer_idx: int):
        kvc = self.kv_caches[layer_idx]
        cpu_kvc = self.cpu_kv_caches[layer_idx]
        if kvc.budget is None:
            return
        for i in range(kvc.batch_size):
            if cpu_kvc.layout == "HND":
                cpu_kvc[i, -2].copy_(kvc[i, kvc.evict_idx].permute(2, 0, 1, 3).contiguous(),
                                     non_blocking=True)
            else:
                cpu_kvc[i, -2].copy_(kvc[i, kvc.evict_idx], non_blocking=True)

    def _summarize_keys(self, filled_keys: Tensor) -> Digest:
        maxs = filled_keys.max(dim=2).values
        mins = filled_keys.min(dim=2).values
        if self.page_rep == "quest":
            return maxs, mins
        centers = (maxs + mins) / 2
        dists = (
            (
                centers.reshape(*filled_keys.shape[:2], 1, -1, self.head_dim)
                - filled_keys
            )
            .abs()
            .mean(dim=2)
        )
        mins = centers - dists
        maxs = centers + dists
        return maxs, mins

    def prefill_save_digests(self, layer_idx: int, keys: Tensor):
        if self.layer2budget[layer_idx] is None:
            return
        bsz, q_len, *_ = keys.shape
        n_filled_pages = (q_len + self.page_size - 1) // self.page_size - 1
        if n_filled_pages == 0:
            return
        filled_keys = keys[:, : n_filled_pages * self.page_size, ...].reshape(
            bsz, n_filled_pages, self.page_size, self.n_kv_heads, self.head_dim
        )
        self.save_digests(layer_idx, self._summarize_keys(filled_keys))

    def decode_save_1_digest(self, layer_idx: int):
        kvc = self.kv_caches[layer_idx]
        if kvc.budget is None:
            return
        filled_keys = torch.cat(
            [kvc[i, kvc.evict_idx][:1][None, ...] for i in range(self.batch_size)],
            dim=0,
        )
        self.save_digests(layer_idx, self._summarize_keys(filled_keys))

    def prefill_evict_extra_pages(self, layer_idx: int, query_states: Tensor):
        kvc = self.kv_caches[layer_idx]
        bsz = kvc.batch_size
        ng = self.n_groups
        if kvc.budget is None:
            return
        if kvc.n_real_pages > kvc.budget:
            ns = max(2, kvc.n_sink_pages)
            nw = kvc.n_win_pages
            assert ns + nw <= kvc.budget
            topk = kvc.budget - ns - nw
            kvc.c2p = torch.empty([bsz, kvc.budget], **kvc._i32)
            kvc.gc2cc = torch.empty([bsz, kvc.budget], **kvc._i32)
            ev_gpi = kvc.cc2gp.clone()
            kvc.cc2gp.fill_(-1)
            scores = self.estimate_scores(layer_idx, query_states, n_groups=1)
            scores = scores.reshape(bsz, -1)
            logical_pages = scores.shape[-1] + 1
            candidates = scores[:, ns : logical_pages - nw]
            selected = utils.stable_topk_indices(candidates, topk)
            selected = selected.to(torch.long).add_(ns)
            sink = torch.arange(ns, device=self.device, dtype=torch.long).expand(
                bsz, -1
            )
            recent = torch.arange(
                logical_pages - nw,
                logical_pages,
                device=self.device,
                dtype=torch.long,
            ).expand(bsz, -1)
            logical = torch.cat((sink, selected, recent), dim=-1)
            physical = ev_gpi.gather(1, logical)
            kvc.c2p.copy_(physical)
            kvc.gc2cc.copy_(logical.to(torch.int32))
            kvc.cc2gp.scatter_(1, logical, physical)
            ev_gpi.scatter_(1, logical, -1)
            self.prefill_evicted_pages[layer_idx] = ev_gpi
        kvc.cc2gp = (
            kvc.cc2gp.reshape(bsz, 1, -1)
            .expand(bsz, ng, kvc.cc2gp.shape[-1])
            .contiguous()
        )
        kvc.gc2cc = (
            kvc.gc2cc.reshape(bsz, 1, -1)
            .expand(bsz, ng, kvc.gc2cc.shape[-1])
            .contiguous()
        )

    def alloc_page(self):
        if len(self._pool._free_ids) <= 0:
            for i in range(self.n_layers):
                kvc = self.kv_caches[i]
                evt = self.prefill_backup_events[i]
                ev_gpi = self.prefill_evicted_pages[i]
                if ev_gpi is None:
                    continue
                assert evt is not None
                self.compute_stream.wait_event(evt)
                [
                    kvc.pool.free_page(pid)
                    for pid in ev_gpi.reshape(-1).tolist()
                    if pid >= 0
                ]
                self.prefill_backup_events[i] = None
                self.prefill_evicted_pages[i] = None
                break
        return self._pool.alloc_page()

    def prefill_sdpa(self, layer_idx: int, q: Tensor, page_ids: Tensor = None):
        kvc = self.kv_caches[layer_idx]
        if page_ids is None:
            page_ids = kvc.c2p
        return self.prefill_handler.forward(q, kvc.buffer, page_ids)

    def decode_sdpa(self, layer_idx: int, q: Tensor, page_ids: Tensor = None):
        kvc = self.kv_caches[layer_idx]
        if page_ids is None:
            page_ids = kvc.c2p
        return self.decode_handler_tab[kvc.budget].forward(q, kvc.buffer, page_ids)
