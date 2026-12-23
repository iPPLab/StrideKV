"""NVTX phase scopes and per-layer counter hooks for FreeKV/ShadowKV CUDA profiling."""

from contextlib import contextmanager, nullcontext
from functools import wraps


NVTX_PREFIX = "freekv_profile/"


class Observer:
    """Wrap native FreeKV / ShadowKV decode hooks with NVTX scopes or counter capture.

    Modes:
      - ``bare``: no hooks installed (timing pass).
      - ``trace``: emit NVTX phase ranges for Nsight Systems CUDA correlation.
      - ``counters``: record per-layer/head correction masks and recalled page counts
        during measured steps (excluded from timing passes).
    """

    def __init__(self, torch, model, mode, first_measured_step):
        self.torch = torch
        self.model = model
        self.cache = model.kv_cache
        self.state = getattr(self.cache, "state", None)
        self.mode = mode
        self.first_measured_step = first_measured_step
        self.step = 0
        self.layer = -1
        self.branch = None
        self.counters = []
        self.patches = []
        self.row = None

    @property
    def tracing(self):
        return self.mode == "trace"

    @property
    def counting(self):
        return self.mode == "counters" and self.step >= self.first_measured_step

    def range(self, name):
        return self.torch.cuda.nvtx.range(NVTX_PREFIX + name) if self.tracing else nullcontext()

    def scope(self, phase, layer=None):
        layer_index = self.layer if layer is None else layer
        return self.range(f"{phase}/{self.step}/{layer_index}")

    def patch(self, object_, name, wrapper):
        original = getattr(object_, name)
        had_instance_value = name in vars(object_)
        setattr(object_, name, wraps(original)(lambda *a, **kw: wrapper(original, *a, **kw)))
        self.patches.append((object_, name, original, had_instance_value))

    @contextmanager
    def install(self):
        try:
            self._install()
            yield self
        finally:
            for object_, name, original, had_instance_value in reversed(self.patches):
                if had_instance_value:
                    setattr(object_, name, original)
                else:
                    delattr(object_, name)
            self.patches.clear()

    def _with_scope(self, phase):
        def wrap(original, *args, **kwargs):
            with self.scope(phase):
                return original(*args, **kwargs)
        return wrap

    def _with_layer_arg(self, phase):
        def wrap(original, layer_idx, *args, **kwargs):
            with self.scope(phase, layer_idx):
                return original(layer_idx, *args, **kwargs)
        return wrap

    def _model_layer(self, original, buffer, layer_idx, *args, **kwargs):
        previous = self.layer
        self.layer = layer_idx
        try:
            with self.scope("layer", layer_idx):
                return original(buffer, layer_idx, *args, **kwargs)
        finally:
            self.layer = previous

    def _free_layer(self, original, layer_idx, *args, **kwargs):
        if not self.counting or self.state.layer2budget[layer_idx] is None:
            return original(layer_idx, *args, **kwargs)
        self.row = dict(
            step=self.step,
            layer=layer_idx,
            corrected_heads=None,
            correction_trigger=False,
            reselection=None,
            recall_spec_pages=None,
            recall_corr_pages=None,
            recall_init_pages=None,
        )
        try:
            result = original(layer_idx, *args, **kwargs)
            self.counters.append(self.row)
            return result
        finally:
            self.row = None

    def _probe(self, original, layer_idx, *args, **kwargs):
        with self.scope("probe", layer_idx):
            result = original(layer_idx, *args, **kwargs)
        if self.row is not None:
            mask = self.cache.last_correction_mask[layer_idx]
            # The native managed CUDA gate already synchronizes its compute
            # stream to read the any-trigger flag. Read the mask only here.
            if mask is not None:
                self.row["corrected_heads"] = mask.reshape(
                    self.cache.batch_size, self.cache.num_kv_heads
                ).tolist()
            self.row["correction_trigger"] = bool(self.cache.last_probe_corrected[layer_idx])
        return result

    def _select(self, original, layer_idx, *args, **kwargs):
        with self.scope("select_" + self.branch, layer_idx) if self.branch else nullcontext():
            return original(layer_idx, *args, **kwargs)

    def _estimate_current(self, original, layer_idx, *args, **kwargs):
        previous = self.branch
        self.branch = "corr" if self.cache.last_probe_corrected[layer_idx] else "init"
        try:
            if self.row is not None:
                self.row["reselection"] = self.branch
            with self.scope("current_" + self.branch, layer_idx):
                return original(layer_idx, *args, **kwargs)
        finally:
            self.branch = previous

    def _launch_next(self, original, layer_idx, *args, **kwargs):
        previous = self.branch
        self.branch = "spec"
        try:
            with self.scope("spec_submit", layer_idx):
                return original(layer_idx, *args, **kwargs)
        finally:
            self.branch = previous

    def _blocking_recall(self, original, layer_idx, *args, **kwargs):
        # Native Python joins the two completion events in this scope.
        # Nsight's cudaStreamWaitEvent API spans therefore carry the wait label.
        with self.scope("wait_" + self.branch, layer_idx) if self.branch else nullcontext():
            return original(layer_idx, *args, **kwargs)

    def _recall_dispatch(self, original, rids, *args, **kwargs):
        if self.branch is None:
            return original(rids, *args, **kwargs)
        if self.row is not None:
            # The selector ran on the per-layer selection stream on the
            # speculative branch. Pull counters from that producer stream.
            # This blocking diagnostic D2H is excluded from all timing passes.
            stream = (
                self.state.async_select_streams[self.layer]
                if self.branch == "spec"
                else self.state.compute_stream
            )
            with self.torch.cuda.stream(stream):
                counts = rids[..., 0].reshape(self.cache.batch_size, self.cache.num_kv_heads)
                self.row["recall_" + self.branch + "_pages"] = counts.to("cpu").tolist()
        with self.scope("recall_" + self.branch):
            return original(rids, *args, **kwargs)

    def _install(self):
        if self.mode == "bare":
            return
        self.patch(self.model, "layer_compute", self._model_layer)
        if self.tracing:
            self.patch(self.model, "pre_attention_compute", self._with_scope("qkv"))
            self.patch(self.model, "post_attention_compute", self._with_scope("ffn"))
        if self.state is None:
            if self.tracing:
                self.patch(self.model, "_attention", self._with_scope("attention"))
                for name, phase in (
                    ("get_retrieval_position_ids", "select_shadow"),
                    ("get_key_cache", "key_shadow"),
                    ("get_value_cache", "recall_shadow"),
                ):
                    def mark(original, *args, phase=phase, **kwargs):
                        with self.scope(phase):
                            return original(*args, **kwargs)
                    self.patch(self.cache, name, mark)
            return
        from freekv import kernels

        if self.mode == "counters":
            self.patch(self.cache, "layer_attention", self._free_layer)
        self.patch(self.cache, "_probe_query", self._probe)
        self.patch(self.state, "estimate_select_recall", self._estimate_current)
        self.patch(self.state, "launch_async_recall", self._launch_next)
        self.patch(kernels, "recall_zero_copy_async", self._recall_dispatch)
        if self.tracing:
            self.patch(self.state, "kernels_get_corr_probe", self._with_scope("gate"))
            self.patch(self.state, "estimate_scores", self._select)
            self.patch(self.state, "select_topk", self._select)
            self.patch(self.state, "recall", self._blocking_recall)
            self.patch(self.state, "wait_async_recall", self._with_layer_arg("wait_spec"))
            self.patch(self.state, "decode_sdpa", self._with_layer_arg("attention"))
