################################################################################
#
# Copyright 2024 ByteDance Ltd. and/or its affiliates. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
################################################################################

# Base LLM class

import torch
import torch.nn.functional as F
import time
import gc
from tqdm import tqdm

try:
    from flash_attn import flash_attn_with_kvcache
except ImportError:
    try:
        # The pinned vLLM wheel ships a compatible, prebuilt FlashAttention 2
        # interface. Prefer it when the standalone flash-attn package is absent so
        # CUDA kernels do not need to be rebuilt on every fresh benchmark host.
        from vllm_flash_attn import flash_attn_with_kvcache
    except ImportError:
        flash_attn_with_kvcache = None

from .tensor_op import sample_token, layer_norm, minference_prefill_kernel
from .kv_cache import KV_Cache, ShadowKVCache, ShadowKVCache_CPU
from .methods import CacheLocation, MethodConfig, SelectionPolicy
from .temporal_batch import TemporalBatchCache
from .generation import collect_generated_tokens, validate_generation_capacity


def freekv_cpu_prefill_rows(query_length: int) -> int:
    """Bound the untimed GPU working set used to stage FreeKV CPU prefill."""
    if query_length < 1:
        raise ValueError("query_length must be positive")
    return 1 if query_length >= 200 * 1024 else 4


class LLM:
    temporal_batch_mode = "independent"
    _temporal_projection_rows = 8

    def __str__(self) -> str:
        gpu_mem = f"{round(torch.cuda.memory_allocated(self.device) / 1024**3, 2)} GB / {round(torch.cuda.get_device_properties(self.device).total_memory / 1024**3, 2)} GB"
        return f"LLM: {self.model_name}, attn_mode: {self.attn_mode}, max_length: {self.max_length}, batch_size: {self.batch_size}, device: {self.device}, dtype: {self.dtype}, GPU mem: {gpu_mem}"

    def init_kv_cache(
        self,
        sparse_budget: int,
        rank: int,
        chunk_size: int,
        config,
        method_config: MethodConfig,
        freekv_config=None,
    ):
        if method_config.name == "FullAttention":
            self.kv_cache = KV_Cache(config, batch_size=self.batch_size,
                                     max_length=self.max_length, device=self.device,
                                     dtype=self.dtype, storage_device=self.device)
            self.kv_cache.cache_mode = "full_attention"
            return
        if method_config.name in ("ShadowKV_CPU_fixed", "ShadowKV_CPU_adaptive"):
            from .shadow_observations import init_observation_cache

            init_observation_cache(
                self, config, method_config, sparse_budget, rank, chunk_size
            )
            return

        if method_config.name.startswith("FreeKV"):
            from freekv.config import FreeKVConfig

            if freekv_config is None:
                if method_config.name == "FreeKV_GPU":
                    freekv_config = FreeKVConfig.gpu_defaults(
                        budget=sparse_budget, corr=method_config.corr
                    )
                else:
                    freekv_config = FreeKVConfig.cpu_defaults(
                        budget=sparse_budget, corr=method_config.corr
                    )
            if method_config.name == "FreeKV_GPU":
                from freekv.gpu_cache import FreeKVGPUCache

                cache_cls = FreeKVGPUCache
            else:
                from freekv.cpu_cache import FreeKVCPUCache

                cache_cls = FreeKVCPUCache
            self.kv_cache = cache_cls(
                config,
                max_length=self.max_length,
                device=self.device,
                dtype=self.dtype,
                batch_size=self.batch_size,
                freekv_config=freekv_config,
            )
            return

        cache_cls = (
            ShadowKVCache
            if method_config.cache_location is CacheLocation.GPU
            else ShadowKVCache_CPU
        )
        independent_temporal = (
            self.temporal_batch_mode == "independent"
            and method_config.selection_policy in (
                SelectionPolicy.LSERVE, SelectionPolicy.TOKENSELECT, SelectionPolicy.REFRESHKV
            )
        )

        def create_cache(batch_size):
            cache = cache_cls(
                config,
                max_length=self.max_length,
                device=self.device,
                dtype=self.dtype,
                batch_size=batch_size,
                sparse_budget=sparse_budget,
                rank=rank,
                chunk_size=chunk_size,
                method_config=method_config,
            )
            if independent_temporal:
                cache.key_factorization = "gpu_gram_cpu_eigh_fp64"
            return cache

        if independent_temporal and self.batch_size > 1:
            self.kv_cache = TemporalBatchCache(
                tuple(create_cache(1) for _ in range(self.batch_size))
            )
        else:
            self.kv_cache = create_cache(self.batch_size)

    def print_kv_stats(self):
        self.kv_cache.print_stats()

    def synchronize(self):
        """Drain host-submitted recall jobs before waiting for CUDA streams."""
        state = getattr(self.kv_cache, "state", None)
        if state is not None and hasattr(state, "synchronize_async_recalls"):
            state.synchronize_async_recalls()
        pending = getattr(self.kv_cache, "synchronize_pending", None)
        if pending is not None:
            pending()
        torch.cuda.synchronize(self.device)

    def get_ctx(self, input_ids: torch.LongTensor):
        input_len = input_ids.size(1)
        past_len = self.kv_cache.get_kv_len()
        position_ids = torch.arange(past_len, past_len + input_len, device=self.device, dtype=torch.long).unsqueeze(0).repeat(input_ids.size(0), 1)
        return position_ids

    @torch.inference_mode()
    def inference(self,
            input_ids: torch.LongTensor,
            position_ids: torch.LongTensor):

        cache = self.kv_cache
        if (not isinstance(cache, TemporalBatchCache)
                and getattr(cache, "key_factorization", None) == "gpu_gram_cpu_eigh_fp64"
                and not cache._is_prefill and input_ids.shape == (1, 1)):
            if position_ids.shape != input_ids.shape:
                raise ValueError("position_ids must have the same shape as input_ids")
            return self._temporal_batch_decode(input_ids, position_ids, cache)
        if isinstance(cache, TemporalBatchCache):
            if input_ids.ndim != 2 or input_ids.shape[0] != len(cache.requests):
                raise ValueError("inference requires exactly one input row per request cache")
            if position_ids.shape != input_ids.shape:
                raise ValueError("position_ids must have the same shape as input_ids")
            if not cache._is_prefill and input_ids.shape[1] == 1:
                return self._temporal_batch_decode(input_ids, position_ids, cache)
            # Match standalone prefill without gathering long prompts into GPU scratch.
            outputs = []
            try:
                for row, request in enumerate(cache.requests):
                    self.kv_cache = request
                    outputs.append(self._inference(input_ids[row:row + 1], position_ids[row:row + 1]))
            finally:
                self.kv_cache = cache
            return torch.cat(outputs, dim=0)

        stream = getattr(cache, "compute_stream", None)
        if stream is None:
            return self._inference(input_ids, position_ids)

        current_stream = torch.cuda.current_stream(self.device)
        stream.wait_stream(current_stream)
        with torch.cuda.stream(stream):
            logits = self._inference(input_ids, position_ids)
        current_stream.wait_stream(stream)
        return logits

    def _temporal_batch_decode(self, input_ids, position_ids, cache):
        """Batch dense projections with a fixed shape and keep each KV state local."""
        requests = cache.requests if isinstance(cache, TemporalBatchCache) else (cache,)
        group_size = self._temporal_projection_rows
        groups = tuple(slice(start, min(start + group_size, len(requests)))
                       for start in range(0, len(requests), group_size))

        def pad_projection_rows(rows):
            padding = group_size - rows.size(0)
            return F.pad(rows, (0, 0, 0, 0, 0, padding)) if padding else rows

        hidden_states = F.embedding(input_ids, self.embed_tokens)
        try:
            for layer_idx, buffer in enumerate(self.layers):
                projections = [
                    self.pre_attention_compute(
                        pad_projection_rows(hidden_states[group]), buffer,
                        self.num_heads, self.num_key_value_heads, self.head_dim
                    )
                    for group in groups
                ]
                query, key, value = (
                    torch.cat([rows[:group.stop - group.start] for rows, group in zip(parts, groups)])
                    for parts in zip(*projections)
                )
                query, key = self.apply_rotary_pos_emb(query, key, position_ids)

                prepared = []
                sparse_requests = []
                for row, request in enumerate(requests):
                    self.kv_cache = request
                    q, k, v = query[row:row + 1], key[row:row + 1], value[row:row + 1]
                    if request.dense_fallback:
                        k, v = request.dense_decode(k, v, layer_idx)
                    else:
                        q, k, v = self._sparse_decode_kv(q, k, v, layer_idx, wait_for_values=False)
                        sparse_requests.append(request)
                    prepared.append((q, k, v))

                self.kv_cache = cache
                if sparse_requests:
                    stream = torch.cuda.current_stream()
                    for request in sparse_requests:
                        stream.wait_stream(request.copy_stream)
                query, key, value = (torch.cat(rows, dim=0).transpose(1, 2)
                                     for rows in zip(*prepared))
                attention = self._attention(q=query, k_cache=key, v_cache=value, causal=True)
                for request in sparse_requests:
                    request.commit_sparse_refresh(layer_idx)
                attention = attention.reshape(len(requests), 1, self.hidden_size)
                hidden_states = torch.cat([
                    self.post_attention_compute(
                        pad_projection_rows(attention[group]),
                        pad_projection_rows(hidden_states[group]), buffer
                    )[:group.stop - group.start]
                    for group in groups
                ])
        finally:
            self.kv_cache = cache

        return torch.cat([
            F.linear(self._final_norm(pad_projection_rows(hidden_states[group])), self.lm_head)
            [:group.stop - group.start].float()
            for group in groups
        ])

    def _final_norm(self, hidden_states):
        """Keep the native normalization unless an architecture overrides it."""
        return layer_norm(hidden_states, w=self.norm_weight, eps=self.norm_variance_epsilon)

    def _inference(self, input_ids, position_ids):
        batch_size, query_length = input_ids.shape
        begin_forward = getattr(self.kv_cache, "begin_forward", None)
        if begin_forward is not None:
            begin_forward(batch_size, query_length)

        hidden_states = F.embedding(input_ids, self.embed_tokens)

        for idx in range(self.num_layers):
            hidden_states = self.layer_compute(self.layers[idx], idx, hidden_states, position_ids)

        hidden_states = self._final_norm(hidden_states)

        if getattr(self.kv_cache, "_is_prefill", False) or hidden_states.shape[1] > 16:
            hidden_states = hidden_states[:, -1:, :]
        logits = F.linear(hidden_states, self.lm_head).float()

        end_forward = getattr(self.kv_cache, "end_forward", None)
        if end_forward is not None:
            end_forward(batch_size, query_length)

        return logits

    @torch.inference_mode()
    def prefill(self, input_ids: torch.LongTensor):
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[-1] <= self.max_length:
            raise ValueError("prefill requires a nonempty prompt within max_length")
        self.kv_cache.clear()
        self._pending_generated_token = None
        prepare = getattr(self.kv_cache, "prepare_prompt", None)
        if prepare is not None:
            prepare(input_ids.shape[-1], getattr(self, "_generation_reserve_tokens", None))
        self.kv_cache._is_prefill = True
        try:
            logits = self.inference(input_ids=input_ids, position_ids=self.get_ctx(input_ids))
        finally:
            self.kv_cache._is_prefill = False

        assert self.kv_cache.get_kv_len() == input_ids.shape[-1], f"KV length mismatch, got {self.kv_cache.get_kv_len()}, expected {input_ids.shape[-1]}"
        return logits

    @torch.inference_mode()
    def prefill_cont(self, input_ids: torch.LongTensor):
        # Continuing a request must append to its existing cache, not rebuild
        # a new sparse history merely because the suffix contains >1 token.
        pending = getattr(self, "_pending_generated_token", None)
        if pending is not None:
            self.inference(input_ids=pending, position_ids=self.get_ctx(pending))
            self._pending_generated_token = None
        for index in range(input_ids.shape[-1]):
            token = input_ids[:, index:index + 1]
            logits = self.inference(input_ids=token, position_ids=self.get_ctx(token))
        return logits

    def encode(self, text: str, template=None, truncation=False):
        if template == 'chat':
            text = self.chat_template.format(msg=text)
            input_ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            if self.tokenizer.bos_token_id is not None:
                assert self.tokenizer.bos_token_id not in input_ids, f"bos_token_id found in input_ids"
            return input_ids
        if template == 'ctx':
            text = self.ctx_template.format(ctx=text)
        if template == 'prefix':
            text = self.prefix_template.format(ctx=text)
        input_ids = self.tokenizer(text, return_tensors="pt", truncation=truncation).input_ids.to(self.device)
        return input_ids

    def _attention(self, q, k_cache, v_cache, causal=True):
        if flash_attn_with_kvcache is None:
            raise ImportError(
                "flash_attn or vllm_flash_attn is required for CUDA FlashAttention."
            )
        return flash_attn_with_kvcache(q=q, k_cache=k_cache, v_cache=v_cache, causal=causal)

    def _sparse_decode_kv(self, query_states, key_states, value_states, layer_idx,
                          *, wait_for_values=True):
        cache = self.kv_cache
        cache.update_kv_cache(key_states, value_states, layer_idx)
        retrieved = cache.get_retrieval_position_ids(layer_idx=layer_idx, query_states=query_states)

        compute_stream = torch.cuda.current_stream()
        with torch.cuda.stream(cache.copy_stream):
            cache.copy_stream.wait_stream(compute_stream)
            value_states = cache.get_value_cache(layer_idx, retrieved)

        key_states = cache.get_key_cache(
            layer_idx=layer_idx, position_ids=retrieved, rope_func=self.apply_rotary_pos_emb_single,
            cos_sin_cache=self.cos_sin_cache
        )
        if wait_for_values:
            compute_stream.wait_stream(cache.copy_stream)
        return query_states, key_states, value_states

    def _use_post_attention_chunks(self):
        return True

    @torch.inference_mode()
    def layer_compute(self,
            buffer,
            layer_idx :int,
            hidden_states: torch.FloatTensor,
            position_ids: torch.LongTensor):

        residual = hidden_states
        bsz, q_len, _ = hidden_states.size()
        query_states, key_states, value_states = self.pre_attention_compute(
            hidden_states,
            buffer,
            self.num_heads,
            self.num_key_value_heads,
            self.head_dim
        )

        if isinstance(self.kv_cache, KV_Cache):
            query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, position_ids)
            key_states, value_states = self.kv_cache.update_kv_cache(key_states, value_states, layer_idx)

            if self.minference == True and q_len > 1:
                hidden_states = minference_prefill_kernel(query_states=query_states, key_states=key_states, value_states=value_states, minference_parttern=self.minference_parttern[layer_idx])
            else:
                hidden_states = self._attention(q=query_states.transpose(1, 2), k_cache=key_states.transpose(1, 2), v_cache=value_states.transpose(1, 2), causal=True)

        elif isinstance(self.kv_cache, (ShadowKVCache, ShadowKVCache_CPU)) and getattr(self.kv_cache, "dense_fallback", False):
            query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, position_ids)
            if self.kv_cache._is_prefill:
                self.kv_cache.dense_prefill(key_states, value_states, layer_idx)
            else:
                key_states, value_states = self.kv_cache.dense_decode(key_states, value_states, layer_idx)
            hidden_states = self._attention(
                q=query_states.transpose(1, 2), k_cache=key_states.transpose(1, 2),
                v_cache=value_states.transpose(1, 2), causal=True)

        elif hasattr(self.kv_cache, "layer_attention"):
            query_states, key_states = self.apply_rotary_pos_emb(
                query_states, key_states, position_ids
            )
            hidden_states = self.kv_cache.layer_attention(
                layer_idx, query_states, key_states, value_states
            )

        elif isinstance(self.kv_cache, ShadowKVCache) or isinstance(self.kv_cache, ShadowKVCache_CPU):

            if getattr(self.kv_cache, "_is_prefill", False):
                # svd unrope key and save
                self.kv_cache.get_svd(key_states, layer_idx=layer_idx)
                query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, position_ids)
                self.kv_cache.prefill_kv_cache(value_states, layer_idx, key_states, query_states[:, :, -1:])

                if self.minference == True:
                    hidden_states = minference_prefill_kernel(query_states=query_states, key_states=key_states, value_states=value_states, minference_parttern=self.minference_parttern[layer_idx])
                else:
                    hidden_states = self._attention(q=query_states.transpose(1, 2), k_cache=key_states.transpose(1, 2), v_cache=value_states.transpose(1, 2), causal=True)

            else: # decode
                query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, position_ids)
                query_states, key_states, value_states = self._sparse_decode_kv(
                    query_states, key_states, value_states, layer_idx
                )

                # flash attention
                hidden_states = self._attention(q=query_states.transpose(1, 2), k_cache=key_states.transpose(1, 2), v_cache=value_states.transpose(1, 2), causal=True)
                # Commit adaptive references only after selection, both cache
                # loads, and attention have been successfully submitted.
                self.kv_cache.commit_sparse_refresh(layer_idx)

        else:
            raise ValueError(f"Invalid attention mode {self.attn_mode}")

        hidden_states = hidden_states.reshape(bsz, q_len, self.hidden_size)

        if bsz*q_len > 64*1024 and self._use_post_attention_chunks(): # [bsz, seq, 128]
            output = torch.empty_like(hidden_states)
            # A full-attention 256K prefill is close to the 80 GiB device
            # limit even at B=1.  Its FFN output is not part of the timed
            # decode loop, so halve only this transient per-slice workspace.
            # Keep the established chunking for shorter and batched sparse
            # prefills, whose wall time is dominated by cache construction.
            target_tokens = (
                4 * 1024 if bsz == 1 and q_len >= 200 * 1024 else 8 * 1024
            )
            prop_iter = max(1, bsz * q_len // target_tokens)
            prefill_chunk_size = bsz * q_len // prop_iter
            prefill_iter = (q_len + prefill_chunk_size - 1) // prefill_chunk_size
            for i in range(prefill_iter):
                start = i*prefill_chunk_size
                end = (i+1)*prefill_chunk_size
                output[:, start:end] = self.post_attention_compute(hidden_states[:, start:end], residual[:, start:end], buffer)

            hidden_states = output

        else:
            hidden_states = self.post_attention_compute(hidden_states, residual, buffer)

        return hidden_states

    def decode(self, input_ids: torch.Tensor, skip_special_tokens: bool = False):
        return self.tokenizer.batch_decode(input_ids, skip_special_tokens=skip_special_tokens)

    def _generation_stop_ids(self, extra=None):
        cached = getattr(self, "_stop_token_ids", None)
        if cached is None:
            cached = set()
            for owner in (self.tokenizer, getattr(self, "config", None)):
                value = getattr(owner, "eos_token_id", None)
                if value is not None:
                    cached.update(value if isinstance(value, (list, tuple)) else [value])
            vocab = self.tokenizer.get_vocab()
            for marker in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>", "<|end|>"):
                if marker in vocab:
                    cached.add(vocab[marker])
            self._stop_token_ids = cached
        return cached | set(extra or ())

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, gen_len: int = 256,
                 temperature: float = 0.0, top_p: float = 0.9, top_k: int = 50,
                 verbose: bool = False, benchmark: bool = False, cont: bool = False,
                 *, max_new_tokens: int | None = None, return_stats: bool = False,
                 stop_token_ids=None):
        """B1 free generation with an exact output-token limit and real EOS.

        ``gen_len`` is a compatibility alias for ``max_new_tokens``. Unlike the
        historical loop, neither an extra first prediction nor a final unused
        model forward is added to that limit. Fixed-step throughput retains its
        separate ``batch_generate`` convention.
        """
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("generate requires one [1, prompt_tokens] tensor")
        limit = gen_len if max_new_tokens is None else max_new_tokens
        pending = getattr(self, "_pending_generated_token", None) if cont else None
        past = self.kv_cache.get_kv_len() + int(pending is not None) if cont else 0
        validate_generation_capacity(input_ids.shape[-1], limit, self.max_length, past)
        if cont and hasattr(self.kv_cache, "k_cache_buffer"):
            needed = self.kv_cache.sparse_end + self.kv_cache.gen_offset + int(pending is not None) + input_ids.shape[-1] + limit
            if needed > self.kv_cache.k_cache_buffer.shape[-2]:
                raise ValueError("continuation exceeds previously reserved generated-KV capacity")
        stops = self._generation_stop_ids(stop_token_ids)
        self.synchronize()
        started = time.perf_counter()
        if limit == 0:
            generated_ids, reason = [], "length"
            prefill_end = first_ready = ended = started
            initial_cache_mode = "not_executed"
        else:
            self._generation_reserve_tokens = limit
            logits = self.prefill_cont(input_ids) if cont else self.prefill(input_ids)
            self.kv_cache.H2D()
            torch.cuda.synchronize(self.device)
            prefill_end = time.perf_counter()
            initial_cache_mode = getattr(self.kv_cache, "cache_mode", self.attn_mode)
            predicted = [sample_token(logits[:, -1, :], temperature=temperature,
                                      top_p=top_p, top_k=top_k)]
            first_token = int(predicted[0].item())
            first_ready = time.perf_counter()

            def next_prediction(previous):
                token = predicted[0]
                scores = self.inference(input_ids=token, position_ids=self.get_ctx(token))
                predicted[0] = sample_token(scores[:, -1, :], temperature=temperature,
                                            top_p=top_p, top_k=top_k)
                return int(predicted[0].item())

            generated_ids, reason = collect_generated_tokens(
                first_token, next_prediction, stops.__contains__, limit)
            # Leave the final prediction unconsumed. Only an explicit future
            # continuation feeds it; EOS never launches another model forward.
            self._pending_generated_token = predicted[0]
            self.synchronize()
            ended = time.perf_counter()
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        stats = {
            "text": text, "token_ids": generated_ids, "stop_reason": reason,
            "prompt_tokens": int(input_ids.shape[-1]), "generated_tokens": len(generated_ids),
            "decode_tokens": max(0, len(generated_ids) - 1),
            "prefill_seconds": prefill_end - started,
            "ttft_seconds": first_ready - started,
            "decode_seconds": ended - first_ready,
            "e2e_seconds": ended - started,
            "cache_mode": getattr(self.kv_cache, "cache_mode", self.attn_mode),
            "initial_cache_mode": initial_cache_mode,
            "generation_capacity": getattr(self.kv_cache, "generation_capacity", None),
            "max_new_tokens": limit,
            "generation_semantics": "bounded-output-v2",
        }
        self.last_generation_stats = stats
        if verbose:
            print(text, end="", flush=True)
        if benchmark:
            print(f"\nGenerated {len(generated_ids)} tokens; E2E {stats['e2e_seconds']:.4f}s; stop={reason}")
        return stats if return_stats else [text]

    @torch.inference_mode()
    def batch_prefill(self, input_ids: torch.Tensor, benchmark: bool = False):
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[-1] <= self.max_length:
            raise ValueError("prefill requires a nonempty prompt within max_length")
        self.kv_cache.clear()
        self._pending_generated_token = None
        prepare = getattr(self.kv_cache, "prepare_prompt", None)
        if prepare is not None:
            prepare(input_ids.shape[-1], getattr(self, "_generation_reserve_tokens", None))
        self.kv_cache._is_prefill = True
        try:
            return self._batch_prefill(input_ids, benchmark)
        finally:
            self.kv_cache._is_prefill = False

    @torch.inference_mode()
    def _batch_prefill(self, input_ids: torch.Tensor, benchmark: bool = False):
        batch_size = input_ids.size(0)

        assert batch_size == self.batch_size, f"batch_size mismatch, got {batch_size}, expected {self.batch_size}"

        if input_ids.size(1) > self.max_length:
                raise ValueError(f"Input length must be less than {self.max_length}, but got {input_ids.size(1)}")

        if hasattr(self.kv_cache, "begin_chunked_prefill") and batch_size > 4:
            logits = torch.zeros(
                batch_size,
                1,
                self.vocab_size,
                device=self.device,
                dtype=torch.float32,
            )
            query_length = input_ids.shape[-1]
            self.kv_cache.begin_chunked_prefill(batch_size, query_length)
            T = freekv_cpu_prefill_rows(query_length)
            for batch_start in tqdm(
                range(0, batch_size, T),
                desc=f"Prefilling FreeKV_CPU (batch size={batch_size})",
            ):
                batch_end = min(batch_start + T, batch_size)
                self.kv_cache.set_chunked_prefill_slice(batch_start, batch_end)
                req_input_ids = input_ids[batch_start:batch_end]
                logits[batch_start:batch_end].copy_(
                    self.inference(
                        input_ids=req_input_ids,
                        position_ids=self.get_ctx(req_input_ids),
                    )
                )
            self.kv_cache.finish_chunked_prefill(query_length)
            return logits

        if isinstance(self.kv_cache, TemporalBatchCache) or hasattr(self.kv_cache, "layer_attention"):
            return self.inference(
                input_ids=input_ids, position_ids=self.get_ctx(input_ids)
            )

        logits = torch.zeros(batch_size, 1, self.vocab_size, device=self.device, dtype=torch.float32)

        if input_ids.shape[-1] > 120*1024 and input_ids.shape[-1] < 200*1024:
            T = 8
        else:
            T = 4
        # for bsz in range(0, batch_size, T):
        for bsz in tqdm(range(0, batch_size, T), desc=f"Prefilling (batch size={batch_size})"):
            req_input_ids = input_ids[bsz:bsz+T]
            logits[bsz:bsz+T].copy_(self.inference(input_ids=req_input_ids, position_ids=self.get_ctx(req_input_ids)))
        assert self.kv_cache.get_kv_len() == input_ids.shape[-1], f"KV length mismatch, got {self.kv_cache.get_kv_len()}, expected {input_ids.shape[-1]}"

        return logits


    @torch.inference_mode()
    def warmup(self):

        a = torch.randn(self.batch_size, 1024, 1024).to(self.dtype).to(self.device)
        b = torch.randn(self.batch_size, 1024, 1024).to(self.dtype).to(self.device)
        for _ in range(100):
            torch.bmm(a, b)
        del a, b

        print("Warmup done")

    @torch.inference_mode()
    def batch_generate(self, input_ids: torch.Tensor, gen_len: int = 256, temperature: float = 0.0, top_p: float = -1, top_k :int = 50, verbose: bool = False, benchmark: bool = False, cont: bool = False):
        """throughput eval usage"""
        assert type(input_ids) == torch.Tensor, f"input_ids must be a torch.Tensor, got {type(input_ids)}"

        # This API measures exactly gen_len decode steps and returns the
        # prefill prediction plus those steps. Reserve its final cache feed too.
        self._generation_reserve_tokens = gen_len + 1
        validate_generation_capacity(input_ids.shape[-1], gen_len + 1, self.max_length,
                                     self.kv_cache.get_kv_len() if cont else 0)
        # prefill
        if cont == False:
            if input_ids.size(1) > self.max_length:
                raise ValueError(f"Input length must be less than {self.max_length}, but got {input_ids.size(1)}")
            logits = self.batch_prefill(input_ids)
        else:
            logits = self.prefill_cont(input_ids)

        next_token = sample_token(logits[:, -1, :], temperature=temperature, top_p=top_p, top_k=top_k)

        n = 0
        generated_ids = []
        generated_ids.append(next_token[:, -1].tolist())

        self.kv_cache.H2D()
        self.warmup()

        if benchmark == True:
            # CUDA kernels are asynchronous. Synchronize both timing boundaries
            # so removing a host-side sync from a cache backend cannot inflate
            # the reported decode throughput.
            torch.cuda.synchronize()
            start = time.time()

        while n < gen_len:
            logits = self.inference(input_ids=next_token, position_ids=self.get_ctx(next_token))
            next_token = sample_token(logits[:, -1, :], temperature=temperature, top_p=top_p, top_k=top_k)

            n += 1
            generated_ids.append(next_token[:, -1].tolist())

        if benchmark == True:
            torch.cuda.synchronize()
            end = time.time()
            print(f"\nPrefill {input_ids.size(1)} tokens | Generate {n} tokens in {round(end - start, 2)}s | Throughput: {round(self.batch_size * n / (end - start), 2)} tokens/s, Latency: {round((end - start)*1000 / n, 2)} ms/step | cached {self.kv_cache.get_kv_len()}\n")

        # feed new token to the model
        self.inference(input_ids=next_token, position_ids=self.get_ctx(next_token))

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        generated_ids = torch.LongTensor(generated_ids).t().tolist()

        if benchmark == True:
            return self.decode(generated_ids, skip_special_tokens=True), self.batch_size * n / (end - start)

        return self.decode(generated_ids, skip_special_tokens=True)
