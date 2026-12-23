"""CUDA event dependency ledger plus optional CPU/CUDA profiler annotations.

Phase spans are not kernel-active times. Critical-path contributions select
the latest ready predecessor at each measured join; raw overlapping activities
remain separate. Unattributed gaps are explicitly retained, never called math.
"""

from collections import defaultdict
from contextlib import contextmanager
import time

import torch


def critical_path(nodes, end):
    """Recover an exclusive measured event path, preserving unknown gaps."""
    cursor, segments = end, []
    while cursor:
        node = nodes[cursor]
        parent = max(node["parents"], key=lambda p: nodes[p]["ms"])
        delta = node["ms"] - nodes[parent]["ms"]
        if delta < -.03:
            raise ValueError(f"Dependency event finishes after consumer: {parent}->{cursor}: {delta} ms")
        segments.append({"start_ms": nodes[parent]["ms"], "end_ms": node["ms"],
                         "duration_ms": max(0., delta), "category": node["category"],
                         "name": node["name"], "kind": node["kind"],
                         "step": node["step"], "layer": node["layer"],
                         "source_node": parent, "target_node": cursor})
        cursor = parent
    segments.reverse()
    totals = defaultdict(float)
    for segment in segments:
        totals[segment["category"]] += segment["duration_ms"]
    return segments, dict(totals)


class ObservationTrace:
    def __init__(self, cache, annotate=True):
        self.cache = cache
        self.annotate = annotate
        self.step = 0
        self.layer = -1
        self.nodes = []
        self.spans = []
        self.last_stream = {}
        self.latest = {}
        self.spec_done = {}
        self.corrections = []
        self.transfers = []
        self.restore = []
        origin = torch.cuda.Event(enable_timing=True)
        origin.record()
        self.nodes.append({"event": origin, "parents": [], "category": "origin",
                           "name": "origin", "kind": "decode", "step": 0, "layer": -1})

    def _point(self, parents, category, name, layer, kind):
        stream = torch.cuda.current_stream()
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        index = len(self.nodes)
        self.nodes.append({"event": event, "parents": list(dict.fromkeys(parents or [0])),
                           "category": category, "name": name, "kind": kind,
                           "step": self.step, "layer": layer, "stream": stream.cuda_stream,
                           "cpu_ns": time.perf_counter_ns()})
        return index

    @staticmethod
    def _category(name):
        if name.startswith("selection") or name == "correction_check":
            return "selection_and_check"
        if name == "k_rebuild":
            return "k_rebuild"
        if name == "v_load":
            return "v_load"
        if name == "attention":
            return "attention"
        if "wait" in name:
            return "waiting_residual"
        return "other_model"

    @contextmanager
    def phase(self, name, layer, kind="decode"):
        stream = torch.cuda.current_stream().cuda_stream
        parents = [self.last_stream.get(stream, 0)]
        if name == "v_load":
            parents += [self.latest.get(("selection_reorder", layer, kind),
                                        self.latest.get(("selection", layer, kind), 0))]
        if name == "selection" and kind == "speculation":
            parents += [self.latest.get(("correction_check", layer, "decode"), 0)]
        if name == "selection_reorder" and kind == "speculation":
            parents += [self.latest.get(("attention", layer, "decode"), 0)]
        if name == "attention" and not hasattr(self.cache, "attend"):
            parents += [self.latest.get(("v_load", layer, "refresh"), 0)]
        start = self._point(parents, "unattributed_gap", name + ":ready", layer, kind)
        annotation = None
        if self.annotate:
            annotation = torch.profiler.record_function(f"obs:{self.step}:{layer}:{kind}:{name}")
            annotation.__enter__()
        try:
            yield
        finally:
            if annotation is not None:
                annotation.__exit__(None, None, None)
            dependencies = []
            if name == "kv_join_wait":
                dependencies = [self.latest.get(("v_load", layer, kind), 0)]
            elif name == "prefetch_wait":
                dependencies = [self.spec_done.get(layer, 0)]
            elif name == "drain_wait":
                dependencies = list(self.spec_done.values())
            end = self._point([start, *dependencies], self._category(name), name, layer, kind)
            self.last_stream[stream] = end
            self.latest[(name, layer, kind)] = end
            if name == "kv_join_wait" and kind == "speculation":
                self.spec_done[layer] = end
            self.spans.append({"start_node": start, "end_node": end, "name": name,
                               "kind": kind, "step": self.step, "layer": layer,
                               "stream": stream, "wait_dependencies": dependencies})

    def traffic(self, layer, kind, counts, cache, offsets=None):
        # Clone on the producing stream, transfer only after the profiled loop.
        record = {"step": self.step, "layer": layer, "kind": kind,
                  "hit_chunks": counts.detach().clone()}
        if getattr(cache, "identity_fastpath", False):
            positions = (cache.offsets if offsets is None else offsets).view(-1, cache.select_sets)
            identity = (positions == torch.arange(cache.select_sets, device=positions.device)).all(-1)
            record["copy_active"] = ((counts != cache.select_sets) | ~identity).detach().clone()
        self.transfers.append(record)

    def correction(self, layer, mask, query_mask, first, force, refresh=True):
        self.corrections.append({"step": self.step, "layer": layer, "initial": first,
                                 "forced": force, "refresh": refresh,
                                 "mask": None if mask is None else mask.detach().clone(),
                                 "query_mask": None if query_mask is None else query_mask.detach().clone()})

    def _wrap(self, owner, name, wrapper):
        original = getattr(owner, name)
        self.restore.append((owner, name, original))
        setattr(owner, name, wrapper(original))

    def attach_baseline(self, model):
        import models.base as base

        def layer_wrapper(original):
            def wrapped(buffer, layer, hidden, positions):
                self.layer = layer
                return original(buffer, layer, hidden, positions)
            return wrapped
        self._wrap(model, "layer_compute", layer_wrapper)

        def regular(name, layer=None, kind="decode"):
            def wrapper(original):
                def wrapped(*args, **kwargs):
                    idx = self.layer if layer is None else layer(args, kwargs)
                    with self.phase(name, idx, kind):
                        return original(*args, **kwargs)
                return wrapped
            return wrapper

        self._wrap(model, "pre_attention_compute", regular("model_pre"))
        self._wrap(model, "post_attention_compute", regular("model_post"))
        self._wrap(model, "apply_rotary_pos_emb", regular("rope"))
        self._wrap(self.cache, "update_kv_cache", regular("cache_append"))
        self._wrap(base, "flash_attn_with_kvcache", regular("attention"))

        def selection_wrapper(original):
            def wrapped(*args, **kwargs):
                layer = kwargs.get("layer_idx", args[0] if args else self.layer)
                with self.phase("selection", layer, "refresh"):
                    result = original(*args, **kwargs)
                    refresh = self.cache._needs_sparse_refresh[layer]
                    if refresh:
                        self.traffic(layer, "refresh", self.cache.cnts, self.cache)
                self.correction(layer, None, None, self.step == 0, True, refresh)
                return result
            return wrapped
        self._wrap(self.cache, "get_retrieval_position_ids", selection_wrapper)
        self._wrap(self.cache, "get_value_cache", regular("v_load", kind="refresh"))
        self._wrap(self.cache, "get_key_cache", regular("k_rebuild", kind="refresh"))

    def attach_model_edges(self, model):
        # These Python call sites are outside the fused per-layer JIT functions.
        import models.base as base
        for owner, name, label in ((base.F, "embedding", "embedding"),
                                    (base.F, "linear", "lm_head"),
                                    (base, "layer_norm", "final_norm")):
            def wrapper(original, label=label):
                def wrapped(*args, **kwargs):
                    with self.phase(label, -1):
                        return original(*args, **kwargs)
                return wrapped
            self._wrap(owner, name, wrapper)

    def detach(self):
        for owner, name, original in reversed(self.restore):
            setattr(owner, name, original)
        self.restore.clear()
        if hasattr(self.cache, "observer"):
            self.cache.observer = None

    def finish(self):
        torch.cuda.synchronize()
        origin = self.nodes[0]["event"]
        nodes = []
        for i, node in enumerate(self.nodes):
            nodes.append({key: value for key, value in node.items() if key != "event"})
            nodes[-1]["ms"] = 0. if i == 0 else origin.elapsed_time(node["event"])
        end = self.last_stream[torch.cuda.current_stream().cuda_stream]
        path, critical = critical_path(nodes, end)
        work = defaultdict(float)
        spans = []
        for span in self.spans:
            start, stop = nodes[span["start_node"]]["ms"], nodes[span["end_node"]]["ms"]
            duration = max(0., stop - start)
            work[span["name"]] += duration
            dependency_end = max([start] + [nodes[i]["ms"] for i in span["wait_dependencies"]])
            spans.append({**span, "start_ms": start, "end_ms": stop, "duration_ms": duration,
                          "dependency_wait_ms": max(0., min(stop, dependency_end) - start)})
        transfers = []
        bytes_per_chunk = self.cache.chunk_size * self.cache.head_dim * 2
        for record in self.transfers:
            hits = record["hit_chunks"].cpu().reshape(self.cache.batch_size, -1)
            misses = self.cache.select_sets - hits
            active = record.get("copy_active")
            active = torch.ones_like(hits, dtype=torch.bool) if active is None else active.cpu().view_as(hits)
            transfers.append({**{k: v for k, v in record.items() if k not in ("hit_chunks", "copy_active")},
                              "hit_chunks": hits.tolist(), "new_chunks": misses.tolist(),
                              "copy_active_heads": active.tolist(),
                              "logical_v_h2d_bytes": int(misses.sum()) * bytes_per_chunk,
                              "v_d2d_payload_bytes": int(active.sum()) * self.cache.select_sets * bytes_per_chunk,
                              "k_d2d_payload_bytes": int((hits*active).sum()) * bytes_per_chunk,
                              "k_reconstruction_output_bytes": int(misses.sum()) * bytes_per_chunk})
        corrections = []
        for record in self.corrections:
            mask = record["mask"]
            if mask is None:
                mask = torch.full((self.cache.batch_size, self.cache.num_key_value_heads),
                                  record["refresh"], dtype=torch.bool)
            else:
                mask = mask.cpu()
            query_mask = record["query_mask"]
            corrections.append({**{k: v for k, v in record.items() if k not in ("mask", "query_mask")},
                                "any_trigger": bool(mask.any()),
                                "requests": int(mask.any(-1).sum()), "kv_heads": int(mask.sum()),
                                "request_mask": mask.any(-1).tolist(), "kv_head_mask": mask.tolist(),
                                "raw_query_heads_below_corr": None if query_mask is None else int(query_mask.sum()),
                                "affected_query_heads": int(mask.sum()) * self.cache.num_key_value_groups})
        return {"clock": "CUDA event milliseconds relative to origin",
                "note": "Phase spans include launch gaps; only critical_path_contributions_ms is additive. Kernel activity comes from the separate CUPTI trace. Dependency waits are causal annotations and must not be added again.",
                "total_device_span_ms": nodes[end]["ms"], "phase_spans_ms": dict(work),
                "critical_path_contributions_ms": critical, "critical_path": path,
                "nodes": nodes, "spans": spans, "transfers": transfers,
                "corrections": corrections,
                "bytes_note": "BF16 logical payload, not physical PCIe transactions. D2D counts copied elements once, not read+write bus bytes; unchanged heads can incur identity D2D copies in the original kernels."}


class NVTXTrace(ObservationTrace):
    """Low-overhead scopes for Nsight; no per-phase CUDA events or host copies.

Collect counters in a separate pass when requested. Primary performance traces
disable counters so even the small GPU clones do not perturb their schedules.
    """
    def __init__(self, cache, collect=False):
        self.cache, self.collect = cache, collect
        self.step, self.layer = 0, -1
        self.restore, self.transfers, self.corrections = [], [], []

    @contextmanager
    def phase(self, name, layer, kind="decode"):
        torch.cuda.nvtx.range_push(f"obs:{self.step}:{layer}:{kind}:{name}")
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()

    def traffic(self, *args, **kwargs):
        if self.collect:
            return super().traffic(*args, **kwargs)

    def correction(self, *args, **kwargs):
        if self.collect:
            return super().correction(*args, **kwargs)

    def finish(self):
        torch.cuda.synchronize()
        transfers, corrections = [], []
        cache = self.cache
        width = cache.chunk_size * cache.head_dim * 2
        for record in self.transfers:
            hits = record["hit_chunks"].cpu().reshape(cache.batch_size, -1)
            misses = cache.select_sets - hits
            active = record.get("copy_active")
            active = torch.ones_like(hits, dtype=torch.bool) if active is None else active.cpu().view_as(hits)
            transfers.append({**{k: v for k, v in record.items() if k not in ("hit_chunks", "copy_active")},
                              "hit_chunks": hits.tolist(), "new_chunks": misses.tolist(),
                              "copy_active_heads": active.tolist(),
                              "logical_v_h2d_bytes": int(misses.sum()) * width,
                              "v_d2d_payload_bytes": int(active.sum()) * cache.select_sets * width,
                              "k_d2d_payload_bytes": int((hits*active).sum()) * width})
        for record in self.corrections:
            mask = record["mask"]
            mask = (torch.full((cache.batch_size, cache.num_key_value_heads), record["refresh"], dtype=torch.bool)
                    if mask is None else mask.cpu())
            raw = record["query_mask"]
            corrections.append({**{k: v for k, v in record.items() if k not in ("mask", "query_mask")},
                                "any_trigger": bool(mask.any()), "requests": int(mask.any(-1).sum()),
                                "kv_heads": int(mask.sum()), "kv_head_mask": mask.tolist(),
                                "request_mask": mask.any(-1).tolist(),
                                "raw_query_heads_below_corr": None if raw is None else int(raw.sum()),
                                "affected_query_heads": int(mask.sum()) * cache.num_key_value_groups})
        return {"mode": "NVTX", "collect_telemetry": self.collect,
                "note": "Use the Nsight CUDA/NVTX timeline for duration and dependency analysis; no CUDA-event phase times are collected here. Byte counts are logical BF16 payloads, not physical bus counters.",
                "transfers": transfers, "corrections": corrections}
