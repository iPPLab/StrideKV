"""Published temporal gates ported to the corrected ShadowKV CPU backend.

These controllers do not implement the source systems' KV representations,
selection scores or attention kernels. See docs/METHODS.md.
Decisions precede expensive selection/loading; commit_refresh must run only
after that work succeeds. Inputs use ShadowKV's [batch, query_heads, 1, dim].
"""

from numbers import Integral

import torch
import torch.nn.functional as F


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


class _TemporalController:
    policy_name = ""
    reference_granularity = ""
    batch_gate = "shared_fixed_schedule_at_equal_history_lengths"

    def __init__(self, num_layers):
        self.num_layers = _positive_integer(num_layers, "num_layers")
        self.prefill_tokens = 0
        self.reset()

    def reset(self):
        self.previous_queries = [None] * self.num_layers
        self._pending_queries = [None] * self.num_layers
        self._pending_refresh = [False] * self.num_layers
        self.last_similarities = [None] * self.num_layers
        self.checks = 0
        self.refreshes = 0
        self.committed_refreshes = 0
        self.gate_checks = 0
        self.prefill_tokens = 0

    def set_prefill_tokens(self, prefill_tokens):
        """Set the actual prompt length after reset and before first decode."""
        value = _nonnegative_integer(prefill_tokens, "prefill_tokens")
        if self.checks and value != self.prefill_tokens:
            raise ValueError("cannot change prompt length after decode started")
        self.prefill_tokens = value

    def _layer(self, layer_idx):
        idx = _nonnegative_integer(layer_idx, "layer_idx")
        if idx >= self.num_layers:
            raise ValueError("layer_idx exceeds controller layer count")
        return idx

    def _fingerprint(self, query_states):
        if not isinstance(query_states, torch.Tensor):
            raise TypeError("query_states must be a Tensor")
        if query_states.ndim != 4 or query_states.shape[-2] != 1:
            raise ValueError("temporal decode gate requires [batch, heads, 1, dim]")
        if min(query_states.shape) < 1 or not query_states.is_floating_point():
            raise ValueError("query_states must be a nonempty floating tensor")
        query = query_states.detach().float()
        if not bool(torch.isfinite(query).all().item()):
            raise ValueError("nonfinite query is a model error, not a cache hit")
        if self.reference_granularity == "mean_query_heads_per_request_per_layer":
            return query[:, :, 0, :].mean(dim=1)
        return query[:, :, 0, :].flatten(start_dim=1)

    def _record(self, layer_idx, refresh, fingerprint=None):
        # Keep the layer-call counters compatible with the single-row path.
        # A mixed decision carries only the indices that need a refresh.
        self.checks += 1
        self.refreshes += int(bool(refresh))
        if refresh:
            self._pending_refresh[layer_idx] = refresh
            self._pending_queries[layer_idx] = (
                None if fingerprint is None else fingerprint.clone()
            )
        return refresh

    def commit_refresh(self, layer_idx, query_states=None):
        """Commit only after selected keys/values have loaded successfully.

        query_states is optional: a detached pending fingerprint was captured
        by should_refresh, so buffers reused by later kernels cannot change it.
        """
        layer_idx = self._layer(layer_idx)
        refreshed = self._pending_refresh[layer_idx]
        if not refreshed:
            raise RuntimeError("cannot commit without a pending refresh decision")
        fingerprint = self._pending_queries[layer_idx]
        if query_states is not None and self.reference_granularity:
            fingerprint = self._fingerprint(query_states)
        if isinstance(refreshed, tuple):
            reference = self.previous_queries[layer_idx]
            if fingerprint.shape != reference.shape or fingerprint.device != reference.device:
                raise ValueError("query layout/device changed; reset controller for a new request")
            reference[refreshed, :] = fingerprint[refreshed, :]
        else:
            self.previous_queries[layer_idx] = (
                None if fingerprint is None else fingerprint.detach().clone()
            )
        self._pending_queries[layer_idx] = None
        self._pending_refresh[layer_idx] = False
        self.committed_refreshes += 1

    def seed_reference(self, layer_idx, query_states):
        """Seed from an actual successful refresh, never a skipped query.

        This does not mark the backend's sparse working set initialized: the
        initialized argument must still describe actual loaded KV state.
        """
        layer_idx = self._layer(layer_idx)
        if self._pending_refresh[layer_idx]:
            raise RuntimeError("commit or reset the pending refresh before seeding")
        self.previous_queries[layer_idx] = self._fingerprint(query_states).clone()

    def metadata(self):
        return {
            "policy": self.policy_name,
            "implementation_scope": "temporal_gate_on_corrected_shadowkv_cpu",
            "fidelity": "published_temporal_rule_port; original_representation_and_kernels_not_reproduced",
            "original_system_reproduction": False,
            "reference_granularity": self.reference_granularity or "none_periodic",
            "reference_update": "after_successful_selection_and_kv_loading",
            "batch_gate": self.batch_gate,
            "selector_on_reuse": "skipped",
            "history_kv_loading_on_reuse": "skipped_by_backend",
            "generated_kv": "still_appended_by_backend",
            "checks": self.checks,
            "refresh_decisions": self.refreshes,
            "committed_refreshes": self.committed_refreshes,
            "cosine_gate_checks": self.gate_checks,
        }

    def describe(self):
        return (
            f"{self.policy_name} temporal gate port | "
            f"refreshes {self.refreshes}/{self.checks} | "
            f"committed {self.committed_refreshes} | "
            f"gates {self.gate_checks}"
        )


class LServeController(_TemporalController):
    """LServe's periodic page-selection reuse, not its full sparse system."""

    policy_name = "LServe"

    def __init__(self, num_layers, interval=4, prefill_tokens=0):
        self.interval = _positive_integer(interval, "interval")
        super().__init__(num_layers)
        self.set_prefill_tokens(prefill_tokens)

    def should_refresh(self, layer_idx, decode_tokens_seen, initialized, query_states):
        layer_idx = self._layer(layer_idx)
        step = _nonnegative_integer(decode_tokens_seen, "decode_tokens_seen")
        refresh = (
            not initialized
            or self._pending_refresh[layer_idx]
            or (self.prefill_tokens + step) % self.interval == 0
        )
        return self._record(layer_idx, refresh)

    def metadata(self):
        return dict(
            super().metadata(), interval=self.interval,
            phase="absolute_history_length=prompt_tokens+zero_based_decode_step",
            prefill_tokens=self.prefill_tokens,
            equivalence="fixed_stride_same_interval_when_prompt_length_is_divisible",
        )

    def describe(self):
        return super().describe() + f" | interval {self.interval} absolute-history phase"


class _QuerySimilarityController(_TemporalController):
    strict_less = True
    batch_gate = "request_local"

    def __init__(self, num_layers, threshold):
        if isinstance(threshold, bool) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be finite and between 0 and 1")
        self.threshold = float(threshold)
        super().__init__(num_layers)

    def _is_candidate(self, step):
        return True

    def should_refresh(self, layer_idx, decode_tokens_seen, initialized, query_states):
        """Return an all/none bool or the row indices of a mixed refresh."""
        layer_idx = self._layer(layer_idx)
        step = _nonnegative_integer(decode_tokens_seen, "decode_tokens_seen")
        reference = self.previous_queries[layer_idx]
        pending = self._pending_refresh[layer_idx]
        forced = not initialized or reference is None or pending is True
        candidate = self._is_candidate(step)
        if not forced and not pending and not candidate:
            return self._record(layer_idx, False)
        fingerprint = self._fingerprint(query_states)
        if forced:
            return self._record(layer_idx, True, fingerprint)
        if fingerprint.shape != reference.shape or fingerprint.device != reference.device:
            raise ValueError("query layout/device changed; reset controller for a new request")
        if not candidate:
            return self._record(layer_idx, pending, fingerprint)
        self.gate_checks += 1
        similarity = F.cosine_similarity(fingerprint, reference, dim=-1, eps=1e-8)
        self.last_similarities[layer_idx] = similarity.detach()
        miss = similarity < self.threshold if self.strict_less else similarity <= self.threshold
        # A zero/cancelled mean query has undefined cosine; never accept it as
        # evidence for cache reuse, even at threshold zero.
        invalid = (fingerprint.norm(dim=-1) <= 1e-8) | (reference.norm(dim=-1) <= 1e-8)
        requests = (miss | invalid | ~torch.isfinite(similarity)).tolist()
        for row in pending or ():
            requests[row] = True
        rows = tuple(row for row, refresh in enumerate(requests) if refresh)
        refresh = True if len(rows) == len(requests) else (rows or False)
        return self._record(layer_idx, refresh, fingerprint)

    def metadata(self):
        return dict(
            super().metadata(), threshold=self.threshold,
            comparison="cosine < threshold" if self.strict_less else "cosine <= threshold",
            cosine_dtype="float32", zero_norm="force_refresh", nonfinite_query="error",
        )

    def describe(self):
        return super().describe() + f" | threshold {self.threshold}"


class TokenSelectController(_QuerySimilarityController):
    """Selection Cache gate with concatenated query heads, Algorithm 1."""

    policy_name = "TokenSelect"
    reference_granularity = "flattened_query_heads_per_request_per_layer"

    def __init__(self, num_layers, threshold=0.9):
        super().__init__(num_layers, threshold)

    def metadata(self):
        return dict(super().metadata(), selection_cache_enabled=True,
                    original_repository_default_query_cache=False)


class RefreshKVController(_QuerySimilarityController):
    """RefreshKV QC gate only; refresh performs ShadowKV sparse retrieval.

    Original RefreshKV refreshes *full attention*. This port does not do that
    and does not implement its token scores, fixed partial cache or eviction.
    """

    policy_name = "RefreshKV"
    reference_granularity = "mean_query_heads_per_request_per_layer"
    strict_less = False

    def __init__(self, num_layers, threshold=0.85, check_interval=5):
        self.check_interval = _positive_integer(check_interval, "check_interval")
        super().__init__(num_layers, threshold)

    def _is_candidate(self, step):
        return step % self.check_interval == 0

    def metadata(self):
        return dict(
            super().metadata(), check_interval=self.check_interval,
            original_refresh_action="full_attention_and_full_kv_scoring",
            port_refresh_action="shadowkv_landmark_selection_and_sparse_history_loading",
            original_code_available=False,
            query_representation="post_rope_backend_query; paper_rope_stage_unspecified",
            initialization="force_refresh_when_sparse_working_set_uninitialized; optional_explicit_prefill_seed",
            qc_phase="zero_based_decode_step_mod_check_interval; paper_phase_unspecified",
        )

    def describe(self):
        return super().describe() + f" | QC interval {self.check_interval}; sparse-refresh port"
