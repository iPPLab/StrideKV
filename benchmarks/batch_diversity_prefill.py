"""Untimed, independent-slot prefill replay for the batch-diversity experiment.

This helper does not alter model or decode code.  It runs the original distinct
request prefill once, then copies each request's complete state into separate
physical cache slots.  The immutable bank uses ordinary (not pinned) CPU memory.
"""

import hashlib
import json
from pathlib import Path
import time

import torch

from models.shadow_observations import bind_cache_view


class PrefillBank:
    # All persistent request-dependent state, with layer and request axes 0, 1.
    fields = ("v_cache_cpu", "U", "SV", "k_landmark", "k_landmark_idx",
              "k_cache_buffer", "v_cache_buffer", "position_ids", "selected_chunk_idx")
    scalars = ("kv_offset", "prefill", "gen_offset", "prefilled_batch",
               "decode_tokens_seen", "max_ctx_chunks_len", "chunks",
               "prefill_local", "sparse_start", "sparse_end", "kernel_offset",
               "kernel_stride")
    scratch_fields = ("gemm_o", "softmax_o", "norm", "sum", "temp", "output",
                      "offsets", "cnts", "signals")

    @torch.inference_mode()
    def __init__(self, model, base, prompts, directory):
        started = time.time()
        self.model = model
        self.base = base
        self.data = {}
        self.initial = None
        self.closed = False
        self.restore_count = 0
        if tuple(prompts.shape) != (base.batch_size, prompts.shape[-1]):
            raise ValueError("Prefill bank needs one prompt for every physical slot")
        bind_cache_view(model, base)
        initial_logits = model.batch_prefill(prompts.contiguous().to(model.device))
        self.initial = initial_logits[:, -1].argmax(-1, keepdim=True).cpu()
        del initial_logits
        if base.prefilled_batch != base.batch_size or base.kv_offset != prompts.shape[-1]:
            raise AssertionError("Bank prefill did not populate all request slots")
        base.H2D()
        torch.cuda.synchronize(model.device)
        self.scalars_saved = {name: getattr(base, name) for name in self.scalars}
        self.optional_scalars = {"incoming_q_len": getattr(base, "incoming_q_len", None)}
        self.addresses = {}
        descriptions = {}
        combined = hashlib.sha256()
        for name in self.fields:
            source = getattr(base, name)
            self._check_layout(name, source)
            saved = torch.empty(source.shape, dtype=source.dtype, device="cpu", pin_memory=False)
            for layer in range(base.num_layers):
                saved[layer].copy_(source[layer], non_blocking=False)
            if saved.is_pinned():
                raise AssertionError("Immutable bank must use pageable CPU memory")
            if source.device.type == "cpu" and source.untyped_storage().data_ptr() == saved.untyped_storage().data_ptr():
                raise AssertionError("Immutable bank aliases the working CPU KV cache")
            self.data[name] = saved
            self.addresses[name] = self._address(source)
            digest = hashlib.sha256()
            # Zero-copy byte views avoid an extra tensor-sized bytes allocation.
            for layer in range(base.num_layers):
                digest.update(memoryview(saved[layer].view(torch.uint8).numpy()).cast("B"))
            description = {"shape": list(source.shape), "dtype": str(source.dtype),
                "bytes": source.numel() * source.element_size(), "sha256": digest.hexdigest(),
                "working_device": str(source.device), "bank_device": "cpu", "bank_pinned": False}
            descriptions[name] = description
            combined.update(name.encode())
            combined.update(json.dumps(description, sort_keys=True).encode())
        combined.update(json.dumps(self.scalars_saved, sort_keys=True).encode())
        combined.update(memoryview(self.initial.view(torch.uint8).numpy()).cast("B"))
        initial_sha256 = hashlib.sha256(memoryview(self.initial.view(torch.uint8).numpy()).cast("B")).hexdigest()
        self.metadata = {"format_version": 1, "protocol": "original_distinct_prefill_then_independent_slot_copy",
            "directory_label": str(Path(directory)), "persistent_bank_files": False,
            "population_size": base.batch_size, "fields": descriptions,
            "bytes": sum(item["bytes"] for item in descriptions.values()),
            "sha256": combined.hexdigest(), "scalars": self.scalars_saved.copy(),
            "initial_tokens_sha256": initial_sha256,
            "initial_token_ids": self.initial.flatten().tolist(),
            "copies_in_timed_decode": False, "physical_request_slots_are_independent": True,
            "notes": ["Prefill uses the original distinct-request batch and its existing internal chunking.",
                      "Every condition uses identical request-level prefill values; no repeated SVD.",
                      "CPU V and GPU states are physically copied, never expanded or shared across requests.",
                      "The bank is pageable CPU memory; the working V cache remains separately pinned."]}
        # One complete round trip is checked bitwise. Later groups check bounded
        # sentinels in every row of three layers, plus exact address/layout tests.
        self.restore(list(range(base.batch_size)))
        self.metadata["identity_roundtrip"] = self._verify(list(range(base.batch_size)), full=True)
        self.metadata["construction_seconds"] = time.time() - started

    def _check_layout(self, name, tensor):
        if not torch.is_tensor(tensor) or tensor.ndim < 3:
            raise AssertionError(f"Invalid bank field: {name}")
        if tensor.shape[:2] != (self.base.num_layers, self.base.batch_size):
            raise AssertionError(f"Unexpected layer/request axes for {name}: {tensor.shape}")
        row_elements = tensor[0, 0].numel()
        if not tensor.is_contiguous() or tensor.stride(1) != row_elements or tensor.stride(1) <= 0:
            raise AssertionError(f"Request slots must own contiguous, nonoverlapping storage: {name}")

    @staticmethod
    def _address(tensor):
        return (str(tensor.device), tensor.untyped_storage().data_ptr(), tensor.storage_offset(),
                tuple(tensor.shape), tuple(tensor.stride()))

    def _verify(self, indices, full=False):
        layers = list(range(self.base.num_layers)) if full else sorted({0, self.base.num_layers // 2, self.base.num_layers - 1})
        compared_bytes = 0
        for name, saved in self.data.items():
            destination = getattr(self.base, name)
            self._check_layout(name, destination)
            if self._address(destination) != self.addresses[name]:
                raise AssertionError(f"Working storage address or layout changed: {name}")
            for layer in layers:
                if full:
                    actual = destination[layer].detach().cpu()
                    expected = saved[layer]
                else:
                    # At most 192 elements per physical request, irrespective
                    # of context length. This cannot allocate a large gather.
                    row_size = destination[layer, 0].numel()
                    starts = (0, max(0, row_size // 2 - 32), max(0, row_size - 64))
                    positions = sorted({offset for start in starts
                        for offset in range(start, min(start + 64, row_size))})
                    sample = torch.tensor(positions, dtype=torch.long)
                    actual = destination[layer].reshape(self.base.batch_size, -1).index_select(
                        1, sample.to(destination.device)).cpu()
                    expected = saved[layer].reshape(self.base.batch_size, -1).index_select(1, sample)
                if indices == list(range(self.base.batch_size)):
                    matches = torch.equal(actual, expected)
                else:
                    matches = all(torch.equal(actual[slot], expected[source])
                                  for slot, source in enumerate(indices))
                if not matches:
                    raise AssertionError(f"Prefill bank restore differs bitwise: {name}, layer {layer}")
                compared_bytes += actual.numel() * actual.element_size()
        for name, value in self.scalars_saved.items():
            if getattr(self.base, name) != value:
                raise AssertionError(f"Restored prefill scalar differs: {name}")
        return {"bitwise_equal": True, "full": full, "layers": layers,
            "scope": "all_values" if full else "up_to_192_sentinel_elements_per_request_per_field_per_layer",
            "all_physical_request_slots_checked": True, "compared_bytes": compared_bytes,
            "storage_addresses_preserved": True, "independent_request_storage": True}

    @torch.inference_mode()
    def restore(self, indices):
        if self.closed:
            raise RuntimeError("Prefill bank is closed")
        indices = [int(index) for index in indices]
        if len(indices) != self.base.batch_size or any(index < 0 or index >= self.base.batch_size for index in indices):
            raise ValueError("Expected one valid population index per physical request slot")
        current_cache = self.model.kv_cache
        if hasattr(current_cache, "synchronize_pending"):
            current_cache.synchronize_pending()
        torch.cuda.synchronize(self.model.device)
        bind_cache_view(self.model, self.base)
        for name, saved in self.data.items():
            destination = getattr(self.base, name)
            self._check_layout(name, destination)
            if self._address(destination) != self.addresses[name]:
                raise AssertionError(f"Cannot restore reallocated working state: {name}")
            for layer in range(self.base.num_layers):
                for slot, source in enumerate(indices):
                    destination[layer, slot].copy_(saved[layer, source], non_blocking=False)
        for name, value in self.scalars_saved.items():
            setattr(self.base, name, value)
        for name, value in self.optional_scalars.items():
            if value is None:
                if hasattr(self.base, name):
                    delattr(self.base, name)
            else:
                setattr(self.base, name, value)
        self.base._reset_selection_policy()
        for name in self.scratch_fields:
            getattr(self.base, name).zero_()
        torch.cuda.synchronize(self.model.device)
        self.restore_count += 1
        self.metadata["last_restore"] = {"population_indices": indices,
            "count": self.restore_count, **self._verify(indices, full=False)}
        return self.initial[indices].contiguous().to(self.model.device)

    def close(self):
        if self.closed:
            return
        torch.cuda.synchronize(self.model.device)
        self.data.clear()
        self.initial = None
        self.closed = True
