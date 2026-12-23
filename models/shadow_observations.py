"""Matched policies over the original ShadowKV CPU cache representation.

The original ShadowKV decode method and kernels are not replaced. Adaptive
decode is installed only on models explicitly requesting the new method.
"""

from contextlib import nullcontext
import math
import os
from types import MethodType

import torch
import torch.nn.functional as F

from .kv_cache import ShadowKVCache_CPU


def fixed_refresh(step, initialized, stride):
    if stride < 1 or step < 0:
        raise ValueError("stride must be positive and step nonnegative")
    return not initialized or step % stride == 0


def correction_mask(query, previous, kv_heads, corr):
    """Float32 cosine per Q head, mean across the GQA group, strict threshold."""
    if query.shape != previous.shape or query.shape[-2] != 1:
        raise ValueError("correction expects matching [B,QH,1,D] tensors")
    if query.shape[1] % kv_heads or not 0 <= corr <= 1:
        raise ValueError("invalid KV head count or cosine threshold")
    scores = F.cosine_similarity(query.float(), previous.float(), dim=-1)
    scores = scores.reshape(query.shape[0], kv_heads, -1)
    return scores.mean(-1) < corr, scores < corr


class ShadowKVCPUFixed(ShadowKVCache_CPU):
    def _should_refresh(self, layer_idx, query_states):
        # update_kv_cache advances the counter BEFORE retrieval in the final
        # layer. Normalize to one zero-based step for all layers.
        step = self.gen_offset - int(layer_idx == self.num_layers - 1)
        refresh = fixed_refresh(step, self._sparse_cache_initialized[layer_idx],
                                self.method_config.s)
        self._selector.checks += 1
        self._selector.refreshes += int(refresh)
        return refresh


class ShadowKVCPUAdaptive(ShadowKVCache_CPU):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.initialize_policy_runtime()

    def initialize_policy_runtime(self):
        from kernels.observation_build import load_extension
        self.adaptive_impl = os.environ.get("STRIDEKV_ADAPTIVE_IMPL", "device")
        if self.adaptive_impl not in ("legacy", "device"):
            raise ValueError("Invalid adaptive implementation selector")
        # Keep the initial prototype reproducible while stronger primitives
        # undergo independent validation. The formal suite selects them
        # explicitly and records both implementation choices in its results.
        self.correction_impl = os.environ.get("STRIDEKV_OBSERVATION_CORR_IMPL", "torch")
        identity = os.environ.get("STRIDEKV_OBSERVATION_IDENTITY_COPY",
                                  "1" if self.adaptive_impl == "device" else "0")
        if self.correction_impl not in ("torch", "fused") or identity not in ("0", "1"):
            raise ValueError("Invalid observation implementation selector")
        self.identity_fastpath = identity == "1"
        self.native = load_extension(identity=self.identity_fastpath)
        self._fused_check = None
        self._device_check = None
        self.reorder_impl = os.environ.get("STRIDEKV_ADAPTIVE_REORDER_IMPL", "fused")
        if self.reorder_impl not in ("blend", "fused"):
            raise ValueError("Invalid adaptive reorder implementation selector")
        graph_mode = os.environ.get("STRIDEKV_ADAPTIVE_REFRESH_GRAPH", "1")
        if graph_mode not in ("0", "1"):
            raise ValueError("Invalid adaptive refresh graph selector")
        self.refresh_graph_enabled = self.adaptive_impl == "device" and graph_mode == "1"
        self._refresh_graphs = None
        selection_graph = os.environ.get("STRIDEKV_ADAPTIVE_SELECTION_GRAPH", "1")
        if selection_graph not in ("0", "1"):
            raise ValueError("Invalid adaptive selection graph selector")
        self.selection_graph_enabled = self.refresh_graph_enabled and selection_graph == "1"
        self._selection_graphs = None
        if self.refresh_graph_enabled:
            from kernels.adaptive_native_build import load_extension as load_adaptive_native
            self.native = load_adaptive_native(identity=self.identity_fastpath)
        if self.adaptive_impl == "device":
            from kernels.adaptive_device import DeviceCorrection
            self._device_check = DeviceCorrection(
                self.num_layers, self.batch_size,
                self.num_key_value_heads * self.num_key_value_groups,
                self.num_key_value_heads, self.device)
            self.correction_impl = "device"
        elif self.correction_impl == "fused":
            from kernels.observation_correction import FusedCorrection
            self._fused_check = FusedCorrection(self.batch_size, self.num_key_value_heads*self.num_key_value_groups,
                                                self.num_key_value_heads, self.device)
        self.observer = None
        self.force_refresh = False  # Explicit diagnostic, not corr=1 semantics.
        self._spec_stream = torch.cuda.Stream(device=self.device)
        self._spec_copy_stream = torch.cuda.Stream(device=self.device)
        self._previous_query = [None] * self.num_layers
        self._pending = [None] * self.num_layers
        self._scratch_spec = None
        self._scratch_corr = None
        runtime_pool = os.environ.get("STRIDEKV_ADAPTIVE_RUNTIME_POOL", "1")
        if runtime_pool not in ("0", "1"):
            raise ValueError("Invalid adaptive runtime pool selector")
        self.runtime_pool_enabled = self.adaptive_impl == "device" and runtime_pool == "1"
        self._query_history_buffers = None
        self._attention_done_events = None
        self._spec_done_events = None

    def _phase(self, name, layer, kind="decode"):
        if self.observer is None:
            return nullcontext()
        return self.observer.phase(name, layer, kind=kind)

    def H2D(self):
        super().H2D()
        if getattr(self, "dense_fallback", False):
            return
        self.initialize_scratch()

    def initialize_scratch(self):
        if self._selection_graphs is not None:
            self._selection_graphs.close()
            self._selection_graphs = None
        if self._refresh_graphs is not None:
            self._refresh_graphs.close()
            self._refresh_graphs = None
        names = ("gemm_o", "softmax_o", "norm", "sum", "offsets", "cnts",
                 "temp", "signals", "output")
        self._scratch_corr = {name: getattr(self, name) for name in names}
        self._scratch_spec = {name: torch.zeros_like(getattr(self, name)) for name in names}
        if self.adaptive_impl == "device":
            shape = (self.batch_size, self.num_key_value_heads, self.select_sets)
            for scratch in (self._scratch_corr, self._scratch_spec):
                scratch["selected"] = torch.empty(shape, dtype=torch.int64, device=self.device)
                scratch["positions_i32"] = torch.empty(shape, dtype=torch.int32, device=self.device)
        if self.runtime_pool_enabled:
            shape = (self.batch_size, self.num_key_value_heads * self.num_key_value_groups,
                     1, self.head_dim)
            self._query_history_buffers = [torch.empty(shape, dtype=self.dtype, device=self.device)
                                           for _ in range(self.num_layers)]
            self._attention_done_events = [torch.cuda.Event() for _ in range(self.num_layers)]
            self._spec_done_events = [torch.cuda.Event() for _ in range(self.num_layers)]
        torch.cuda.synchronize()

    def synchronize_pending(self):
        current = torch.cuda.current_stream(self.device)
        for event in self._pending:
            if event is not None:
                current.wait_event(event)

    def clear(self):
        if self._selection_graphs is not None:
            self._selection_graphs.close()
            self._selection_graphs = None
        if self._refresh_graphs is not None:
            self._refresh_graphs.close()
            self._refresh_graphs = None
        self.synchronize_pending()
        torch.cuda.synchronize()
        super().clear()
        self._previous_query = [None] * self.num_layers
        self._pending = [None] * self.num_layers
        self._scratch_spec = None
        self._scratch_corr = None
        self._query_history_buffers = None
        self._attention_done_events = None
        self._spec_done_events = None

    def _select(self, layer, query, scratch, kind):
        if self._selection_graphs is not None:
            selected = self._selection_graphs.try_select(layer, query, scratch, kind)
            if selected is not None:
                return selected
        return self._select_eager(layer, query, scratch, kind)

    def _select_eager(self, layer, query, scratch, kind):
        with self._phase("selection", layer, kind):
            self.native.batch_gemm_softmax(
                query.contiguous(), self.k_landmark[layer].contiguous(),
                scratch["gemm_o"], scratch["norm"], scratch["sum"], scratch["softmax_o"],
                self.batch_size * self.num_key_value_heads, self.num_key_value_groups,
                self.k_landmark[layer].shape[-2], self.head_dim, 1 / math.sqrt(128), 0,
            )
            scores = scratch["softmax_o"].view(
                self.batch_size, self.num_key_value_heads, self.num_key_value_groups, -1
            )
            if self.num_key_value_groups > 1:
                scores = scores.max(-2).values
            else:
                scores = scores.squeeze(-2)
            indices = torch.topk(scores, k=self.select_sets, dim=-1).indices
            return self.k_landmark_idx[layer].gather(-1, indices)

    def _reconstruct(self, layer, scratch, cos_sin, positions=None):
        native = self.native
        cnts, offsets = scratch["cnts"], scratch["offsets"]
        native.gather_copy_d2d_with_offsets(
            self.k_cache_buffer[layer], offsets, cnts, self.batch_size,
            self.num_key_value_heads, self.sparse_budget * self.head_dim,
            self.kernel_offset, self.kernel_stride, self.select_sets,
        )
        if positions is None:
            positions = self.position_ids[layer].to(torch.int32).contiguous()
        output = scratch["output"]
        native.batch_gather_gemm(
            self.U[layer].contiguous(), self.SV[layer].contiguous(),
            cos_sin.contiguous(), cos_sin.contiguous(), positions, output,
            self.batch_size, self.num_key_value_heads, self.U.shape[-2], self.head_dim,
            self.rank, self.sparse_budget, self.k_cache_buffer.shape[-2], self.chunk_size, cnts,
        )
        cache = self.k_cache_buffer[layer]
        rope = (native.apply_rotary_pos_emb_push_cache_opt if cos_sin.shape[-1] == 128
                else native.apply_rotary_pos_emb_push_cache_opt_glm)
        rope(output, cos_sin, positions, cache, cnts,
             self.batch_size, self.num_key_value_heads, self.sparse_budget, self.head_dim,
             *output.stride(), cos_sin.stride(0), *positions.stride(),
             *cache.stride()[:3], self.sparse_start, self.sparse_end,
             self.head_dim // 2, self.chunk_size)

    def _refresh(self, layer, selected, scratch, copy_stream, cos_sin, kind,
                 mask=None, invert=False):
        if self._refresh_graphs is not None and self._refresh_graphs.try_replay(
                layer, selected, scratch, copy_stream, cos_sin, kind, mask, invert):
            return
        self._refresh_eager(layer, selected, scratch, copy_stream, cos_sin, kind, mask, invert)

    def _refresh_eager(self, layer, selected, scratch, copy_stream, cos_sin, kind,
                       mask=None, invert=False):
        current = torch.cuda.current_stream(self.device)
        positions = None
        with self._phase("selection_reorder", layer, kind):
            if mask is not None and self.reorder_impl == "fused":
                positions = scratch["positions_i32"]
                self._device_check.reorder_masked(
                    selected, self.position_ids[layer], self.selected_chunk_idx[layer],
                    positions, mask, invert, scratch["offsets"], scratch["cnts"])
            else:
                self.selected_chunk_idx[layer].copy_(selected)
                self.native.reorder_keys_and_compute_offsets(
                    self.position_ids[layer], selected, scratch["offsets"], scratch["cnts"],
                    self.batch_size, self.num_key_value_heads, self.select_sets,
                )
            if self.observer is not None:
                self.observer.traffic(layer, kind, scratch["cnts"], self, offsets=scratch["offsets"])

        with torch.cuda.stream(copy_stream):
            copy_stream.wait_stream(current)
            with self._phase("v_load", layer, kind):
                cpu_stride = self.v_cache_cpu[layer].shape[-2] * self.v_cache_cpu[layer].shape[-1]
                self.native.gather_copy_with_offsets(
                    self.v_cache_cpu[layer], self.v_cache_buffer[layer], scratch["temp"],
                    scratch["offsets"], scratch["cnts"], scratch["signals"],
                    self.batch_size, self.num_key_value_heads, cpu_stride,
                    self.sparse_budget * self.head_dim, self.kernel_offset,
                    self.kernel_stride, self.select_sets,
                )
        with self._phase("k_rebuild", layer, kind):
            self._reconstruct(layer, scratch, cos_sin, positions)
        with self._phase("kv_join_wait", layer, kind):
            current.wait_stream(copy_stream)

    def attend(self, layer, query, keys, values, cos_sin, attention):
        if self.adaptive_impl == "device":
            return self._attend_device(layer, query, keys, values, cos_sin, attention)
        return self._attend_legacy(layer, query, keys, values, cos_sin, attention)

    def _attend_device(self, layer, query, keys, values, cos_sin, attention):
        """FreeKV-style complementary group refresh, with GPU-resident decisions.

        Every batch uses the same per-request/per-KV-head rule. Pending work
        joins before reusing this layer's mask; each layer owns its mask until
        the speculative lane finishes reading it. No host decision is read.
        """
        if (self.refresh_graph_enabled and self._refresh_graphs is None
                and self.observer is None
                and all(previous is None for previous in self._previous_query)
                and all(event is None for event in self._pending)):
            if self.selection_graph_enabled and self._selection_graphs is None:
                from kernels.adaptive_selection_graph import AdaptiveSelectionGraphs
                self._selection_graphs = AdaptiveSelectionGraphs(
                    self, eager_select=self._select_eager)
            from kernels.adaptive_refresh_graph import AdaptiveRefreshGraphs
            self._refresh_graphs = AdaptiveRefreshGraphs(
                self, cos_sin, eager_refresh=self._refresh_eager)
        current = torch.cuda.current_stream(self.device)
        with self._phase("cache_append", layer):
            self.update_kv_cache(keys, values, layer)
        previous = self._previous_query[layer]
        first = previous is None
        if self._pending[layer] is not None:
            with self._phase("prefetch_wait", layer):
                current.wait_event(self._pending[layer])
        with self._phase("correction_check", layer):
            mask, query_head_mask = self._device_check(
                layer, query, previous, self.method_config.corr,
                force=self.force_refresh)
        if self.observer is not None:
            self.observer.correction(layer, mask, query_head_mask, first, self.force_refresh)

        if self.runtime_pool_enabled:
            # The cosine kernel has already read the previous value on this
            # same stream. Keep a permanent per-layer owner instead of creating
            # a new tensor/allocator lifetime on every generated token.
            history = self._query_history_buffers[layer]
            history.copy_(query)
            query = history
        else:
            query = query.clone()
        selected = self._select(layer, query, self._scratch_corr,
                                "initial" if first else "selection_current")
        correction_selected = selected
        if self.reorder_impl == "blend":
            correction_selected = self._scratch_corr["selected"]
            self._device_check.blend_selected(selected, self.position_ids[layer],
                                              mask, False, correction_selected)
        self._refresh(layer, correction_selected, self._scratch_corr,
                      self.copy_stream, cos_sin, "initial" if first else "correction",
                      mask=mask)
        self._previous_query[layer] = query
        gen_offset = self.gen_offset if layer == self.num_layers - 1 else self.gen_offset + 1
        with self._phase("attention", layer):
            hidden = attention(
                q=query.transpose(1, 2),
                k_cache=self.k_cache_buffer[layer][:, :, :self.sparse_end + gen_offset].transpose(1, 2),
                v_cache=self.v_cache_buffer[layer][:, :, :self.sparse_end + gen_offset].transpose(1, 2),
                causal=True,
            )
        if not first and not self.force_refresh:
            if self.runtime_pool_enabled:
                self._attention_done_events[layer].record(current)
            with torch.cuda.stream(self._spec_stream):
                if self.runtime_pool_enabled:
                    self._spec_stream.wait_event(self._attention_done_events[layer])
                else:
                    self._spec_stream.wait_stream(current)
                selected.record_stream(self._spec_stream)
                speculative_selected = selected
                if self.reorder_impl == "blend":
                    speculative_selected = self._scratch_spec["selected"]
                    self._device_check.blend_selected(selected, self.position_ids[layer],
                                                      mask, True, speculative_selected)
                self._refresh(layer, speculative_selected, self._scratch_spec,
                              self._spec_copy_stream, cos_sin, "speculation",
                              mask=mask, invert=True)
                # The old pending wait was submitted above. CUDA waits retain
                # the recorded state they observed even when an event is later
                # recorded again, so a per-layer event may be reused safely.
                event = (self._spec_done_events[layer] if self.runtime_pool_enabled
                         else torch.cuda.Event())
                event.record(self._spec_stream)
                self._pending[layer] = event
        else:
            self._pending[layer] = None
        return hidden

    def _attend_legacy(self, layer, query, keys, values, cos_sin, attention):
        current = torch.cuda.current_stream(self.device)
        # The newly appended token occupies the generated region, disjoint
        # from speculative writes to the sparse region. Query comparison and
        # selection do not consume the sparse cache either. Delay their join
        # until the first operation that actually needs the prefetched cache.
        with self._phase("cache_append", layer):
            self.update_kv_cache(keys, values, layer)
        previous = self._previous_query[layer]
        first = previous is None
        mask = query_head_mask = None
        with self._phase("correction_check", layer):
            if first or self.force_refresh:
                correct = True
            elif self._fused_check is not None:
                mask, query_head_mask, correct = self._fused_check(query, previous, self.method_config.corr)
            else:
                mask, query_head_mask = correction_mask(
                    query, previous, self.num_key_value_heads, self.method_config.corr
                )
                correct = bool(mask.any().item())
        if self.observer is not None:
            self.observer.correction(layer, mask, query_head_mask, first, self.force_refresh)

        query = query.clone()  # Persistent previous-query owner for async readers.
        selected = None
        if correct:
            kind = "initial" if first else "correction"
            selected = self._select(layer, query, self._scratch_corr, kind)
            if self._pending[layer] is not None:
                with self._phase("prefetch_wait", layer):
                    current.wait_event(self._pending[layer])
            current_selection = selected
            if mask is not None:
                current_selection = torch.where(mask[..., None], selected,
                                                self.position_ids[layer])
            self._refresh(layer, current_selection, self._scratch_corr,
                          self.copy_stream, cos_sin, kind)
        elif not self.force_refresh:
            # Selection has no cache writes, so it may overlap this attention.
            with torch.cuda.stream(self._spec_stream):
                self._spec_stream.wait_stream(current)
                selected = self._select(layer, query, self._scratch_spec, "speculation")

        if not correct and self._pending[layer] is not None:
            with self._phase("prefetch_wait", layer):
                current.wait_event(self._pending[layer])

        self._previous_query[layer] = query
        gen_offset = self.gen_offset if layer == self.num_layers - 1 else self.gen_offset + 1
        with self._phase("attention", layer):
            hidden = attention(
                q=query.transpose(1, 2),
                k_cache=self.k_cache_buffer[layer][:, :, :self.sparse_end + gen_offset].transpose(1, 2),
                v_cache=self.v_cache_buffer[layer][:, :, :self.sparse_end + gen_offset].transpose(1, 2),
                causal=True,
            )
        if not first and not self.force_refresh:
            with torch.cuda.stream(self._spec_stream):
                # This wait is after attention was submitted. No cache write can
                # race attention; the single spec lane also protects its scratch.
                self._spec_stream.wait_stream(current)
                selected.record_stream(self._spec_stream)
                query.record_stream(self._spec_stream)
                self._refresh(layer, selected, self._scratch_spec,
                              self._spec_copy_stream, cos_sin, "speculation")
                event = torch.cuda.Event()
                event.record(self._spec_stream)
                self._pending[layer] = event
        else:
            self._pending[layer] = None
        return hidden


def _adaptive_layer_compute(model, buffer, layer_idx, hidden_states, position_ids):
    from .base import LLM, flash_attn_with_kvcache
    if (hidden_states.shape[1] != 1 or getattr(model.kv_cache, "_is_prefill", False)
            or getattr(model.kv_cache, "dense_fallback", False)):
        return LLM.layer_compute(model, buffer, layer_idx, hidden_states, position_ids)
    cache = model.kv_cache
    residual = hidden_states
    bsz, q_len, _ = hidden_states.shape
    with cache._phase("model_pre", layer_idx):
        q, k, v = model.pre_attention_compute(hidden_states, buffer, model.num_heads,
                                             model.num_key_value_heads, model.head_dim)
        q, k = model.apply_rotary_pos_emb(q, k, position_ids)
    hidden_states = cache.attend(layer_idx, q, k, v, model.cos_sin_cache,
                                flash_attn_with_kvcache)
    with cache._phase("model_post", layer_idx):
        return model.post_attention_compute(
            hidden_states.reshape(bsz, q_len, model.hidden_size), residual, buffer
        )


def init_observation_cache(model, config, method, budget, rank, chunk):
    cls = ShadowKVCPUAdaptive if method.name.endswith("adaptive") else ShadowKVCPUFixed
    model.kv_cache = cls(config, max_length=model.max_length, device=model.device,
                         dtype=model.dtype, batch_size=model.batch_size,
                         sparse_budget=budget, rank=rank, chunk_size=chunk,
                         method_config=method)
    if method.name.endswith("adaptive"):
        model.layer_compute = MethodType(_adaptive_layer_compute, model)


def shared_prefill_view(base_cache, method):
    """Untimed experiment helper; caller MUST restore an exact prefill snapshot.

All views share the same immutable backing and mutable buffer storage. Execute
only one view at a time and join pending work before changing views. Policy
state and speculative scratch are owned separately by each view.
    """
    classes = {"ShadowKV_CPU": ShadowKVCache_CPU, "ShadowKV_CPU_fixed": ShadowKVCPUFixed,
               "ShadowKV_CPU_adaptive": ShadowKVCPUAdaptive}
    view = object.__new__(classes[method.name])
    view.__dict__ = base_cache.__dict__.copy()
    view._init_selection_policy(method)
    if method.name == "ShadowKV_CPU_adaptive":
        view.initialize_policy_runtime()
        view.initialize_scratch()
    return view


def bind_cache_view(model, cache):
    from .base import LLM
    model.kv_cache = cache
    model.method_config = cache.method_config
    model.attn_mode = cache.method_config.name
    model.layer_compute = MethodType(
        _adaptive_layer_compute if isinstance(cache, ShadowKVCPUAdaptive) else LLM.layer_compute,
        model,
    )
