"""Untimed replay of one distinct-request prefill at real physical batch sizes.

The model and policy kernels are unchanged.  One immutable pageable CPU bank
holds all population rows, while only the current batch owns a native pinned
CPU V cache and GPU buffers.  Repeated population rows are copied into separate
physical slots, never expanded or aliased.
"""

import copy

import torch

from benchmarks.batch_diversity_prefill import PrefillBank
from models.kv_cache import ShadowKVCache_CPU
from models.shadow_observations import bind_cache_view


class CompositionPrefillBank:
    fields = PrefillBank.fields
    scratch_fields = PrefillBank.scratch_fields

    @torch.inference_mode()
    def __init__(self, model, base, prompts, directory):
        if base.method_config.name != "ShadowKV_CPU":
            raise ValueError("The bank must originate from the unchanged CPU baseline")
        original = PrefillBank(model, base, prompts, directory)
        self.model = model
        self.data = original.data
        self.initial = original.initial
        self.scalars_saved = original.scalars_saved.copy()
        self.optional_scalars = original.optional_scalars.copy()
        self.metadata = copy.deepcopy(original.metadata)
        self.population_size = base.batch_size
        self.num_layers = base.num_layers
        self.closed = False
        self.restore_count = 0
        self.constructor = {name: getattr(base, name) for name in (
            "config", "max_length", "device", "dtype", "sparse_budget",
            "chunk_size", "rank", "method_config")}
        self.field_devices = {name: getattr(base, name).device for name in self.fields}
        self.scratch_blueprint = {}
        for name in self.scratch_fields:
            source = getattr(base, name)
            if source.shape[0] % self.population_size:
                raise AssertionError(f"Scratch does not scale with physical batch: {name}")
            self.scratch_blueprint[name] = {
                "shape": tuple(source.shape), "dtype": source.dtype,
                "device": source.device,
                "first_dim_per_request": source.shape[0] // self.population_size,
            }
        self.metadata.update({
            "rebatching_protocol": "one_original_population_prefill_then_native_physical_cache_per_batch_size",
            "initial_population_batch_size": self.population_size,
            "prefilled_batch_scalar_on_restore": "current_physical_batch_size",
            "model_weights_loaded_once": True,
            "repeated_prefill_or_svd_per_batch": False,
        })
        # Do not retain the original working cache through the old helper.
        original.data = {}
        original.initial = None
        original.model = None
        original.base = None
        original.closed = True

    def detach_model_cache(self):
        """Join work and unbind the cache; callers must also drop their own views.

        In particular, delete the original B=population_size cache after bank
        construction before creating another physical batch, then collect it.
        This helper intentionally retains no working-cache reference.
        """
        current = getattr(self.model, "kv_cache", None)
        if hasattr(current, "synchronize_pending"):
            current.synchronize_pending()
        torch.cuda.synchronize(self.model.device)
        self.model.kv_cache = None

    @torch.inference_mode()
    def new_cache(self, batch_size):
        """Allocate an unchanged native CPU baseline with real B-sized storage.

        No prefill is performed.  Call restore(cache, indices) before creating
        policy views or decoding.  This operation is excluded from timing.
        """
        if self.closed:
            raise RuntimeError("Prefill bank is closed")
        batch_size = int(batch_size)
        if batch_size < 1 or batch_size > self.population_size:
            raise ValueError("Physical batch must be between 1 and population size")
        base = ShadowKVCache_CPU(batch_size=batch_size, **self.constructor)
        for name, saved in self.data.items():
            shape = (self.num_layers, batch_size, *saved.shape[2:])
            destination = getattr(base, name)
            if destination is None:
                destination = torch.empty(shape, dtype=saved.dtype,
                                          device=self.field_devices[name])
                setattr(base, name, destination)
            if (tuple(destination.shape) != shape or destination.dtype != saved.dtype
                    or destination.device != self.field_devices[name]):
                raise AssertionError(f"Native cache allocation differs from bank: {name}")
            self._check_layout(base, name, destination)
        if not base.v_cache_cpu.is_pinned():
            raise AssertionError("Native working CPU V cache must remain pinned")
        for name, description in self.scratch_blueprint.items():
            shape = (batch_size * description["first_dim_per_request"],
                     *description["shape"][1:])
            destination = getattr(base, name, None)
            if (destination is None or tuple(destination.shape) != shape
                    or destination.dtype != description["dtype"]
                    or destination.device != description["device"]):
                setattr(base, name, torch.zeros(shape, dtype=description["dtype"],
                                               device=description["device"]))
            else:
                destination.zero_()
        base._composition_bank_addresses = {
            name: PrefillBank._address(getattr(base, name)) for name in self.fields}
        base._composition_bank_sha256 = self.metadata["sha256"]
        return base

    def _check_layout(self, base, name, tensor):
        if not torch.is_tensor(tensor) or tensor.ndim < 3:
            raise AssertionError(f"Invalid bank field: {name}")
        if tuple(tensor.shape[:2]) != (self.num_layers, base.batch_size):
            raise AssertionError(f"Wrong physical layer/request shape: {name}")
        if (not tensor.is_contiguous() or tensor.stride(1) != tensor[0, 0].numel()
                or tensor.stride(1) <= 0):
            raise AssertionError(f"Working request slots overlap or are not contiguous: {name}")
        saved = self.data[name]
        if (tensor.device.type == "cpu"
                and tensor.untyped_storage().data_ptr() == saved.untyped_storage().data_ptr()):
            raise AssertionError(f"Working state aliases immutable bank: {name}")

    def _verify(self, base, indices):
        layers = sorted({0, self.num_layers // 2, self.num_layers - 1})
        compared_bytes = 0
        for name, saved in self.data.items():
            destination = getattr(base, name)
            self._check_layout(base, name, destination)
            if PrefillBank._address(destination) != base._composition_bank_addresses[name]:
                raise AssertionError(f"Working field address/layout changed: {name}")
            row_size = destination[0, 0].numel()
            starts = (0, max(0, row_size // 2 - 32), max(0, row_size - 64))
            positions = sorted({offset for start in starts
                for offset in range(start, min(start + 64, row_size))})
            sample = torch.tensor(positions, dtype=torch.long)
            for layer in layers:
                actual = destination[layer].reshape(base.batch_size, -1).index_select(
                    1, sample.to(destination.device)).cpu()
                # Gather only the small sentinel slice, never an entire bank.
                expected = saved[layer].reshape(self.population_size, -1).index_select(1, sample)
                if not all(torch.equal(actual[slot], expected[source])
                           for slot, source in enumerate(indices)):
                    raise AssertionError(f"Restored bank values differ: {name}, layer {layer}")
                compared_bytes += actual.numel() * actual.element_size()
        for name, value in self.scalars_saved.items():
            expected = base.batch_size if name == "prefilled_batch" else value
            if getattr(base, name) != expected:
                raise AssertionError(f"Restored cache scalar differs: {name}")
        return {"bitwise_equal": True, "full": False, "layers": layers,
            "scope": "up_to_192_sentinel_elements_per_request_per_field_per_layer",
            "all_physical_request_slots_checked": True,
            "physical_batch_size": base.batch_size, "compared_bytes": compared_bytes,
            "storage_addresses_preserved": True, "independent_request_storage": True,
            "working_cpu_v_pinned": base.v_cache_cpu.is_pinned(),
            "prefilled_batch": base.prefilled_batch}

    @torch.inference_mode()
    def restore(self, base, indices):
        if self.closed:
            raise RuntimeError("Prefill bank is closed")
        indices = [int(index) for index in indices]
        if (len(indices) != base.batch_size
                or any(index < 0 or index >= self.population_size for index in indices)):
            raise ValueError("Expected one population index for each physical request")
        if getattr(base, "_composition_bank_sha256", None) != self.metadata["sha256"]:
            raise ValueError("Working cache does not belong to this prefill bank")
        current = getattr(self.model, "kv_cache", None)
        if hasattr(current, "synchronize_pending"):
            current.synchronize_pending()
        torch.cuda.synchronize(self.model.device)
        self.model.batch_size = base.batch_size
        bind_cache_view(self.model, base)
        for name, saved in self.data.items():
            destination = getattr(base, name)
            self._check_layout(base, name, destination)
            if PrefillBank._address(destination) != base._composition_bank_addresses[name]:
                raise AssertionError(f"Cannot restore reallocated working field: {name}")
            for layer in range(self.num_layers):
                for slot, source in enumerate(indices):
                    destination[layer, slot].copy_(saved[layer, source], non_blocking=False)
        base._reset_selection_policy()
        for name, value in self.scalars_saved.items():
            setattr(base, name, base.batch_size if name == "prefilled_batch" else value)
        for name, value in self.optional_scalars.items():
            if value is None:
                if hasattr(base, name):
                    delattr(base, name)
            else:
                setattr(base, name, value)
        for name in self.scratch_fields:
            getattr(base, name).zero_()
        torch.cuda.synchronize(self.model.device)
        self.restore_count += 1
        self.metadata["last_restore"] = {
            "population_indices": indices, "count": self.restore_count,
            **self._verify(base, indices)}
        return self.initial[indices].contiguous().to(self.model.device)

    def close(self):
        if self.closed:
            return
        current = getattr(self.model, "kv_cache", None)
        if hasattr(current, "synchronize_pending"):
            current.synchronize_pending()
        torch.cuda.synchronize(self.model.device)
        self.data.clear()
        self.initial = None
        self.closed = True
