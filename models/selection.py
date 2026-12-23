"""Retrieval refresh policies for the ShadowKV-derived caches only."""

import torch

from .methods import MethodConfig, SelectionPolicy


def make_selection_controller(config, num_layers, num_kv_heads):
    """Keep the corrected baseline selector unchanged; opt in to named ports."""
    if config.selection_policy in (
        SelectionPolicy.LSERVE, SelectionPolicy.TOKENSELECT, SelectionPolicy.REFRESHKV
    ):
        from .temporal_policies import LServeController, TokenSelectController, RefreshKVController
        if config.selection_policy is SelectionPolicy.LSERVE:
            return LServeController(num_layers=num_layers, interval=config.s)
        if config.selection_policy is SelectionPolicy.TOKENSELECT:
            return TokenSelectController(num_layers=num_layers, threshold=config.corr)
        return RefreshKVController(num_layers=num_layers, threshold=config.corr, check_interval=config.s)
    return SelectionController(config, num_layers, num_kv_heads)


class SelectionController:
    def __init__(self, config: MethodConfig, num_layers: int, num_kv_heads: int):
        if config.name.startswith("FreeKV"):
            raise ValueError(
                "FreeKV uses its original cache backend and cannot use the "
                "ShadowKV selection controller"
            )
        self.config = config
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.reset()

    def should_refresh(
        self,
        layer_idx: int,
        decode_tokens_seen: int,
        initialized: bool,
        query_states: torch.Tensor,
    ) -> bool:
        policy = self.config.selection_policy
        if policy is SelectionPolicy.ALWAYS:
            refresh = True
        elif policy is SelectionPolicy.STRIDE:
            refresh = (not initialized) or (decode_tokens_seen % self.config.s == 0)
        else:
            raise RuntimeError(
                f"Policy {policy} does not belong to the ShadowKV cache backend"
            )

        self.checks += 1
        self.refreshes += int(refresh)
        return refresh

    def reset(self):
        self.previous_queries = [None for _ in range(self.num_layers)]
        self.checks = 0
        self.refreshes = 0

    def describe(self) -> str:
        policy = self.config.selection_policy
        if policy is SelectionPolicy.STRIDE:
            label = f"stride(s={self.config.s})"
        else:
            label = "always"
        return (
            f"method {self.config.name} | selection {label} | "
            f"refreshes {self.refreshes}/{self.checks}"
        )
