"""GPU-resident FreeKV reference backend.

This is a model-independent port of ``accuracy/kvc/patch/dynamic_attention.py``
from upstream FreeKV. It intentionally stores the complete KV cache on GPU,
matching the accuracy reference path rather than ShadowKV's cache format.
"""

import torch
import torch.nn.functional as F

from .config import FreeKVConfig
from .utils import quest_scores, stable_topk_indices


class FreeKVGPUCache:
    """Original FreeKV accuracy algorithm with a full GPU KV backing store."""

    def __init__(
        self,
        config,
        max_length: int,
        device: str,
        dtype: torch.dtype,
        batch_size: int,
        freekv_config: FreeKVConfig,
    ) -> None:
        self.config = freekv_config
        self.config.validate("gpu", config.num_hidden_layers)
        self.max_length = max_length
        self.device = torch.device(device)
        self.dtype = dtype
        self.batch_size = batch_size
        self.num_layers = config.num_hidden_layers
        self.num_query_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        if self.num_query_heads % self.num_kv_heads:
            raise ValueError("FreeKV requires query heads divisible by KV heads")

        self.k_cache = [None] * self.num_layers
        self.v_cache = [None] * self.num_layers
        self.min_k = [None] * self.num_layers
        self.max_k = [None] * self.num_layers
        self.q_cache = [None] * self.num_layers
        self.q_ptr = [0] * self.num_layers
        self.q_count = [0] * self.num_layers
        self.selected_pages = [None] * self.num_layers
        self.corr_checks = [0] * self.num_layers
        self.corr_triggers = [0] * self.num_layers
        self._seq_len = 0

    def clear(self) -> None:
        self.k_cache = [None] * self.num_layers
        self.v_cache = [None] * self.num_layers
        self.min_k = [None] * self.num_layers
        self.max_k = [None] * self.num_layers
        self.q_cache = [None] * self.num_layers
        self.q_ptr = [0] * self.num_layers
        self.q_count = [0] * self.num_layers
        self.selected_pages = [None] * self.num_layers
        self.corr_checks = [0] * self.num_layers
        self.corr_triggers = [0] * self.num_layers
        self._seq_len = 0

    def begin_forward(self, batch_size: int, query_length: int) -> None:
        if batch_size != self.batch_size:
            raise ValueError(
                f"FreeKV_GPU batch size changed from {self.batch_size} to {batch_size}"
            )
        if query_length < 1:
            raise ValueError("FreeKV_GPU query length must be positive")

    def end_forward(self, batch_size: int, query_length: int) -> None:
        self._seq_len += query_length

    def get_kv_len(self) -> int:
        return self._seq_len

    def H2D(self) -> None:
        return None

    def print_stats(self) -> None:
        total = self.config.sink + self.config.budget + self.config.recent
        print(
            "FreeKV_GPU: full KV on GPU, "
            f"page={self.config.page_size}, sink={self.config.sink}, "
            f"retrieved={self.config.budget}, recent={self.config.recent}, "
            f"attended={total}, corr={self.config.corr}, "
            f"spec_ret_steps={self.config.spec_ret_steps}"
        )

    def correction_stats(self) -> dict:
        checks = sum(self.corr_checks)
        triggers = sum(self.corr_triggers)
        return {
            "total_checks": checks,
            "total_triggers": triggers,
            "total_rate": triggers / checks if checks else 0.0,
            "layer_checks": list(self.corr_checks),
            "layer_triggers": list(self.corr_triggers),
        }

    def _append(self, layer_idx: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        if self.k_cache[layer_idx] is None:
            # Q, K, and V are views into one fused projection allocation during
            # prefill.  Retaining either view would pin the complete QKV tensor
            # for every layer (about 3x the actual K/V footprint at 256K).
            # Materialize the two backing caches so the much larger query
            # projection can be released before the next layer.
            self.k_cache[layer_idx] = keys.contiguous()
            self.v_cache[layer_idx] = values.contiguous()
        else:
            self.k_cache[layer_idx] = torch.cat((self.k_cache[layer_idx], keys), dim=2)
            self.v_cache[layer_idx] = torch.cat((self.v_cache[layer_idx], values), dim=2)

    def _update_digests(self, layer_idx: int) -> None:
        keys = self.k_cache[layer_idx]
        page = self.config.page_size
        num_pages = max(0, (keys.shape[2] - self.config.sink) // page)
        current = 0 if self.min_k[layer_idx] is None else self.min_k[layer_idx].shape[1]
        if num_pages <= current:
            return
        new_keys = keys[
            :, :, self.config.sink + current * page : self.config.sink + num_pages * page
        ]
        new_keys = new_keys.transpose(1, 2).reshape(
            self.batch_size,
            num_pages - current,
            page,
            self.num_kv_heads,
            self.head_dim,
        )
        minimum = new_keys.amin(dim=2)
        maximum = new_keys.amax(dim=2)
        if self.config.page_rep == "arkv":
            centers = (maximum + minimum) / 2
            distances = (
                centers[:, :, None].sub(new_keys).abs().mean(dim=2)
            )
            minimum, maximum = centers - distances, centers + distances
        if current:
            minimum = torch.cat((self.min_k[layer_idx], minimum), dim=1)
            maximum = torch.cat((self.max_k[layer_idx], maximum), dim=1)
        self.min_k[layer_idx] = minimum
        self.max_k[layer_idx] = maximum

    def _probe_query(
        self,
        layer_idx: int,
        query: torch.Tensor,
        *,
        apply_correction: bool = True,
    ) -> torch.Tensor:
        # query is [batch, query_head, 1, dim]. Upstream stores a query ring and
        # selects with the oldest entry; warm-up entries use the current query.
        current = query.transpose(1, 2)
        steps = self.config.spec_ret_steps
        if self.q_cache[layer_idx] is None:
            self.q_cache[layer_idx] = torch.empty(
                self.batch_size,
                steps,
                self.num_query_heads,
                self.head_dim,
                dtype=query.dtype,
                device=query.device,
            )
        ptr = self.q_ptr[layer_idx]
        self.q_cache[layer_idx][:, ptr].copy_(current[:, 0])
        self.q_ptr[layer_idx] = (ptr + 1) % steps
        self.q_count[layer_idx] += 1
        # Upstream advances the ring before reading it. A two-slot ring therefore
        # retrieves the previous query once warm; unavailable slots use current.
        past = (
            current
            if self.q_count[layer_idx] < steps
            else self.q_cache[layer_idx][
                :, self.q_ptr[layer_idx] : self.q_ptr[layer_idx] + 1
            ]
        )

        if (
            not apply_correction
            or self.config.corr is None
            or self.q_count[layer_idx] < steps
        ):
            return past
        similarity = F.cosine_similarity(current, past, dim=-1)
        similarity = similarity.reshape(
            self.batch_size, 1, self.num_kv_heads, -1
        )
        if self.config.corr_group == "max":
            kv_similarity = similarity.max(dim=-1).values
        else:
            kv_similarity = similarity.mean(dim=-1)
        correct = kv_similarity < self.config.corr
        self.corr_checks[layer_idx] += 1
        if not torch.any(correct):
            return past
        self.corr_triggers[layer_idx] += 1
        query_mask = correct.repeat_interleave(
            self.num_query_heads // self.num_kv_heads, dim=-1
        )
        return torch.where(query_mask.unsqueeze(-1), current, past)

    def _selected_kv(
        self, layer_idx: int, probe: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        keys = self.k_cache[layer_idx]
        values = self.v_cache[layer_idx]
        sequence_length = keys.shape[2]
        cfg = self.config
        last_page_size = (sequence_length - cfg.sink) % cfg.page_size
        num_recent_pages = cfg.recent // cfg.page_size - int(
            last_page_size > cfg.page_size // 2
        )
        recent_size = num_recent_pages * cfg.page_size + last_page_size
        selectable_pages = self.min_k[layer_idx].shape[1] - num_recent_pages
        page_budget = cfg.budget // cfg.page_size
        if selectable_pages < page_budget:
            return keys, values

        scores = quest_scores(
            probe,
            self.min_k[layer_idx][:, :selectable_pages],
            self.max_k[layer_idx][:, :selectable_pages],
            cfg.gqa_policy,
            self.num_query_heads,
            self.num_kv_heads,
        )
        selected = stable_topk_indices(scores, page_budget)
        self.selected_pages[layer_idx] = selected.detach().clone()
        tokens = cfg.sink + selected[..., None] * cfg.page_size
        tokens = tokens + torch.arange(cfg.page_size, device=keys.device).view(1, 1, 1, -1)
        tokens = tokens.reshape(self.batch_size, self.num_kv_heads, -1)
        gather = tokens[..., None].expand(-1, -1, -1, self.head_dim)
        selected_k = torch.gather(keys, dim=2, index=gather)
        selected_v = torch.gather(values, dim=2, index=gather)
        recent_k = keys[:, :, -recent_size:] if recent_size else keys[:, :, :0]
        recent_v = values[:, :, -recent_size:] if recent_size else values[:, :, :0]
        return (
            torch.cat((keys[:, :, : cfg.sink], selected_k, recent_k), dim=2),
            torch.cat((values[:, :, : cfg.sink], selected_v, recent_v), dim=2),
        )

    def layer_attention(
        self,
        layer_idx: int,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """Append post-RoPE KV and run the original FreeKV attention policy."""
        try:
            from flash_attn import flash_attn_with_kvcache
        except ImportError:
            from vllm_flash_attn import flash_attn_with_kvcache

        query_length = query.shape[2]
        self._append(layer_idx, keys, values)
        self._update_digests(layer_idx)
        cached_k = self.k_cache[layer_idx]
        cached_v = self.v_cache[layer_idx]
        compressed_decode = (
            query_length == 1
            and layer_idx >= self.config.skip_layers
            and cached_k.shape[2]
            > self.config.sink + self.config.recent + self.config.budget
        )
        probe = None
        if query_length == 1 and layer_idx >= self.config.skip_layers:
            probe = self._probe_query(
                layer_idx, query, apply_correction=compressed_decode
            )
        if compressed_decode:
            cached_k, cached_v = self._selected_kv(layer_idx, probe)
        return flash_attn_with_kvcache(
            q=query.transpose(1, 2),
            k_cache=cached_k.transpose(1, 2),
            v_cache=cached_v.transpose(1, 2),
            causal=True,
        )
