"""Fixed-shape selector graphs owned only by ShadowKV_CPU_adaptive.

The original eager GEMM/softmax, GQA max, torch.topk and landmark gather are
captured unchanged. This helper does not install itself or modify K/V storage.
"""

import gc
import time

import torch


class AdaptiveSelectionGraphs:
    """Capture one selector per layer, with a shared input on one main lane.

    Each graph owns an independent allocation pool and selected output. Before
    replaying a layer again, the caller must join that layer's pending consumers
    on the owning main stream. The adaptive attend path already performs this
    join before computing its correction mask and selection. Other layers have
    independent selected outputs, so their speculative readers may overlap.

    A same-storage snapshot restore is supported. Close this helper before
    clearing the cache or replacing its scratch/landmark storage. An attached
    observer returns None from try_select so the caller can run the eager path.
    """

    _storage_fields = ("k_landmark", "k_landmark_idx")
    _scratch_fields = ("gemm_o", "softmax_o", "norm", "sum")
    _shape_fields = ("num_layers", "batch_size", "num_key_value_heads",
                     "num_key_value_groups", "head_dim", "select_sets")

    def __init__(self, cache, *, eager_select=None, warmup=2):
        if cache.adaptive_impl != "device":
            raise ValueError("Selection graphs require the adaptive device path")
        if cache.observer is not None:
            raise ValueError("Prepare selection graphs before attaching an observer")
        if (any(event is not None for event in cache._pending) or
                any(query is not None for query in cache._previous_query)):
            raise ValueError("Build selection graphs before adaptive query history exists")
        if not isinstance(warmup, int) or isinstance(warmup, bool) or warmup < 1:
            raise ValueError("Warmup must be a positive integer")
        self.cache = cache
        self.eager_select = eager_select or cache._select_eager
        self.native = cache.native
        self.closed = False
        self.graphs = {}
        self.outputs = {}
        self.replay_count = 0
        self.storage = {name: getattr(cache, name) for name in self._storage_fields}
        self.storage_signatures = {name: self._signature(value)
                                   for name, value in self.storage.items()}
        self.scratch = cache._scratch_corr
        self.scratch_tensors = {name: self.scratch[name] for name in self._scratch_fields}
        self.scratch_signatures = {name: self._signature(value)
                                   for name, value in self.scratch_tensors.items()}
        self.shapes = {name: getattr(cache, name) for name in self._shape_fields}
        self.query_input = torch.zeros(
            (cache.batch_size, cache.num_key_value_heads * cache.num_key_value_groups,
             1, cache.head_dim), device=cache.device, dtype=cache.dtype)
        self.owner_stream = torch.cuda.current_stream(cache.device)
        self.capture_stream = torch.cuda.Stream(device=cache.device)
        self.build_info = {
            "status": "building", "graph_count": 0,
            "warmup_per_graph": warmup, "verified_selection_layers": [],
            "batch_size": cache.batch_size, "layers": cache.num_layers,
            "sparse_budget": cache.select_sets * cache.chunk_size,
            "scope": "selection only; original eager arithmetic; independent per-layer graph pools and outputs",
            "query_input": "one permanent contiguous input, serialized on the owning main stream",
            "warmup_query": "zero; no K/V cache writes or model inference",
            "performs_model_inference_during_build": False,
        }
        started = time.perf_counter()
        try:
            cache.synchronize_pending()
            torch.cuda.synchronize()
            # The torch.cuda.graph context performs this on every entry. Do it
            # once, then use its same begin/end operations explicitly per graph.
            gc.collect()
            torch.cuda.empty_cache()
            self._build(warmup)
            self.build_info.update(status="ready", graph_count=len(self.graphs))
        except BaseException:
            self.build_info["status"] = "failed"
            self.close()
            raise
        finally:
            self.build_info["seconds"] = time.perf_counter() - started

    @staticmethod
    def _signature(tensor):
        return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()),
                tensor.dtype, tensor.device)

    def _body(self, layer):
        return self.eager_select(layer, self.query_input, self.scratch, "selection_current")

    def _check_output(self, selected):
        expected_shape = (self.cache.batch_size, self.cache.num_key_value_heads,
                          self.cache.select_sets)
        if (tuple(selected.shape) != expected_shape or selected.dtype != torch.int64 or
                selected.device != self.query_input.device or not selected.is_contiguous()):
            raise ValueError("Selector must return contiguous CUDA int64 [B,KVH,select_sets]")
        if any(selected.untyped_storage().data_ptr() == other.untyped_storage().data_ptr()
               for other in self.outputs.values()):
            raise AssertionError("Selection graphs must own independent per-layer output storage")

    def _build(self, warmup):
        origin = self.capture_stream
        origin.wait_stream(self.owner_stream)
        for layer in range(self.cache.num_layers):
            # Only the selector's four temporary reduction buffers are written.
            # Holding the eager result keeps its ordinary allocation distinct
            # from the independent allocation pool used for the new graph.
            with torch.cuda.stream(origin):
                for _ in range(warmup):
                    expected = self._body(layer)
            origin.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(origin):
                graph.capture_begin(capture_error_mode="global")
                try:
                    selected = self._body(layer)
                finally:
                    graph.capture_end()
                graph.replay()
            origin.synchronize()
            self._check_output(selected)
            if not torch.equal(selected, expected):
                raise AssertionError(f"Selection graph differs from zero-query eager output at layer {layer}")
            self.graphs[layer] = graph
            self.outputs[layer] = selected
            self.build_info["verified_selection_layers"].append(layer)
            del expected
        # Scratch values and selected outputs are ephemeral; each live replay
        # overwrites them. No prefill/cache snapshot restoration is necessary.
        torch.cuda.synchronize()

    def valid_for(self):
        if self.closed:
            return False
        cache = self.cache
        return (cache.adaptive_impl == "device" and cache.native is self.native
                and cache._scratch_corr is self.scratch
                and all(getattr(cache, name) == value for name, value in self.shapes.items())
                and all(getattr(cache, name) is value and
                        self._signature(value) == self.storage_signatures[name]
                        for name, value in self.storage.items())
                and all(self.scratch[name] is value and
                        self._signature(value) == self.scratch_signatures[name]
                        for name, value in self.scratch_tensors.items()))

    def try_select(self, layer, query, scratch, kind):
        if self.cache.observer is not None:
            return None
        if not self.valid_for():
            raise RuntimeError("Adaptive selection graph storage/implementation changed; rebuild explicitly")
        if (not isinstance(layer, int) or isinstance(layer, bool) or
                not 0 <= layer < self.cache.num_layers or scratch is not self.scratch):
            raise ValueError("Selection graph layer or scratch differs from capture")
        if torch.cuda.current_stream(self.query_input.device).cuda_stream != self.owner_stream.cuda_stream:
            raise ValueError("Selection graph shared input must run on its owning main stream")
        if (query.shape != self.query_input.shape or query.dtype != self.query_input.dtype or
                query.device != self.query_input.device):
            raise ValueError("Selection graph query shape/dtype/device differs from capture")
        # copy_ accepts strided queries, matching eager query.contiguous(). All
        # graph reads complete on this lane before another layer reuses input.
        # Output[layer] remains live until its next replay, guarded by the
        # caller's existing wait on that layer's pending speculative consumer.
        self.query_input.copy_(query)
        self.graphs[layer].replay()
        self.replay_count += 1
        return self.outputs[layer]

    def close(self):
        if self.closed:
            return
        self.cache.synchronize_pending()
        torch.cuda.synchronize()
        self.closed = True
        self.graphs.clear()
        self.outputs.clear()
        self.query_input = None
