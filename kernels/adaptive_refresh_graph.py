"""Optional fixed-shape refresh graphs, owned only by an adaptive cache view.

The caller prepares this object before decode work is submitted (or at the
first attend before any adaptive work/pending event exists). Supply the eager
refresh body explicitly if the model's _refresh method already dispatches to
graphs. This module does not install itself on any cache or model.
"""

import gc
import time

import torch


class AdaptiveRefreshGraphs:
    """Capture one complete K/V fork/join per layer and correction/spec phase.

    try_replay returns False only for observers so the caller can run its
    existing eager body. Stale storage or unsupported calls raise. Selection,
    cosine decisions, attention, generated-token append, and outer stream/event
    ordering remain outside the graph. No batch-one special case is used.
    """

    _storage_fields = ("position_ids", "selected_chunk_idx", "k_cache_buffer",
                       "v_cache_buffer", "v_cache_cpu", "U", "SV")

    def __init__(self, cache, cos_sin, *, eager_refresh=None, warmup=2):
        if cache.adaptive_impl != "device" or cache.reorder_impl != "fused":
            raise ValueError("Refresh graphs require the adaptive device/fused path")
        if cache.observer is not None:
            raise ValueError("Prepare refresh graphs before attaching an observer")
        if any(event is not None for event in cache._pending):
            raise ValueError("Build refresh graphs before the first adaptive decode")
        if any(query is not None for query in cache._previous_query):
            raise ValueError("Build refresh graphs before adaptive query history exists")
        if warmup < 1:
            raise ValueError("Warmup must be positive")
        self.cache = cache
        self.cos_sin = cos_sin
        self.eager_refresh = eager_refresh or cache._refresh
        self.native = cache.native
        self.closed = False
        self.graphs = {}
        self.replay_count = 0
        self.storage = {name: getattr(cache, name) for name in self._storage_fields}
        self.scratches = {"correction": cache._scratch_corr, "speculation": cache._scratch_spec}
        self.copy_streams = {"correction": cache.copy_stream,
                             "speculation": cache._spec_copy_stream}
        self.masks = tuple(cache._device_check.mask)
        self.inputs = {phase: torch.empty_like(cache.position_ids[0]) for phase in self.scratches}
        self.capture_stream = torch.cuda.Stream(device=cache.device)
        self.build_info = {"status": "building", "graph_count": 0,
                           "warmup_per_graph": warmup, "verified_identity_layers": [],
                           "batch_size": cache.batch_size, "layers": cache.num_layers,
                           "sparse_budget": cache.sparse_budget,
                           "scope": "refresh only; complete K/V fork and join; independent graph memory pools",
                           "performs_model_inference_during_build": False}
        started = time.perf_counter()
        try:
            cache.synchronize_pending()
            torch.cuda.synchronize()
            # torch.cuda.graph performs these preparations on every entry.
            # Do them once for the complete set of graphs; each capture below
            # still has its own stream, pool, warmup and validation.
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

    def _body(self, layer, phase):
        self.eager_refresh(
            layer, self.inputs[phase], self.scratches[phase], self.copy_streams[phase],
            self.cos_sin, phase, mask=self.masks[layer], invert=phase == "speculation")

    def _build(self, warmup):
        cache = self.cache
        origin = self.capture_stream
        for layer in range(cache.num_layers):
            # Peak validation storage is one layer, not a second complete cache.
            saved = {name: self.storage[name][layer].clone() for name in
                     ("position_ids", "selected_chunk_idx", "k_cache_buffer", "v_cache_buffer")}
            saved_mask = self.masks[layer].clone()
            try:
                for phase in self.scratches:
                    # Force every group through masked reorder's INACTIVE path.
                    # This is safe even for duplicated/uninitialized prefill
                    # positions: no hash map is built, offsets are identity,
                    # cnt==K, and K reconstruction / V transport do no work.
                    self.masks[layer].fill_(phase == "speculation")
                    self.inputs[phase].copy_(saved["position_ids"])
                    origin.wait_stream(torch.cuda.current_stream(cache.device))
                    with torch.cuda.stream(origin):
                        for _ in range(warmup):
                            self._body(layer, phase)
                    origin.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    # _refresh forks its copy stream after reorder and joins it
                    # after reconstruction. Both edges are inside this capture.
                    with torch.cuda.stream(origin):
                        graph.capture_begin(capture_error_mode="global")
                        try:
                            self._body(layer, phase)
                        finally:
                            graph.capture_end()
                        graph.replay()
                    origin.synchronize()
                    for name in ("position_ids", "k_cache_buffer", "v_cache_buffer"):
                        if not torch.equal(self.storage[name][layer], saved[name]):
                            raise AssertionError(f"Identity graph preparation changed {name} at layer {layer}/{phase}")
                    if bool(self.scratches[phase]["signals"].any()):
                        raise AssertionError("V copy signals did not reset after graph preparation")
                    self.graphs[(layer, phase)] = graph
                self.build_info["verified_identity_layers"].append(layer)
            finally:
                # Always restore real cache state and live mask, including on a
                # failed identity check. Captured addresses remain unchanged.
                torch.cuda.synchronize()
                for name, value in saved.items():
                    self.storage[name][layer].copy_(value)
                self.masks[layer].copy_(saved_mask)
                for scratch in self.scratches.values():
                    scratch["signals"].zero_()
                torch.cuda.synchronize()
        # Scratch offsets/counts/output are ephemeral and overwritten by the
        # next refresh; zeroing offset state avoids stale diagnostic sentinels.
        for scratch in self.scratches.values():
            scratch["offsets"].zero_()
            scratch["cnts"].zero_()
        torch.cuda.synchronize()

    def valid_for(self, cos_sin):
        if self.closed or cos_sin is not self.cos_sin:
            return False
        cache = self.cache
        return (cache.adaptive_impl == "device" and cache.reorder_impl == "fused"
                and cache.native is self.native
                and cache._scratch_corr is self.scratches["correction"]
                and cache._scratch_spec is self.scratches["speculation"]
                and all(getattr(cache, name) is value for name, value in self.storage.items()))

    def try_replay(self, layer, selected, scratch, copy_stream, cos_sin, kind,
                   mask=None, invert=False):
        if self.cache.observer is not None:
            return False
        if not self.valid_for(cos_sin):
            raise RuntimeError("Adaptive refresh graph storage/implementation changed; rebuild explicitly")
        phase = "speculation" if invert else "correction"
        if (scratch is not self.scratches[phase] or copy_stream is not self.copy_streams[phase]
                or not 0 <= layer < self.cache.num_layers or mask is not self.masks[layer]):
            raise ValueError("Refresh graph phase, stream, layer or live mask differs from capture")
        target = self.inputs[phase]
        if selected.shape != target.shape or selected.dtype != target.dtype or selected.device != target.device:
            raise ValueError("Refresh graph selected input shape/dtype/device differs from capture")
        # Caller retains the existing producer wait/record_stream for selected.
        # Each phase executes serially on its owning lane, so the two permanent
        # input buffers cannot be overwritten while their graphs consume them.
        target.copy_(selected)
        self.graphs[(layer, phase)].replay()
        self.replay_count += 1
        return True

    def close(self):
        if self.closed:
            return
        self.cache.synchronize_pending()
        torch.cuda.synchronize()
        self.closed = True
        self.graphs.clear()
        self.inputs.clear()
