"""Qwen2 and Qwen2.5 adapter for the repository's corrected KV backends.

CUDA imports are deferred to ``Qwen`` construction/import, so the same weight
packing, projections and rotary tables can be checked against tiny HF models
on CPU. The CPU path is an oracle aid, not a throughput implementation.
"""

from copy import deepcopy
from types import SimpleNamespace

from .registry import resolve_model_spec

SHADOWKV_QWEN2_REVISION = "e51904cdeab7d4d34013370f09f2cf5fcd655e15"


def configure_qwen_rope(config, max_length):
    """Select the official static 4x YaRN profile only for long contexts.

    ``max_position_embeddings`` remains the original training context (32768)
    because HF's 4.43/4.46 YaRN helper uses it for the correction range. The
    actual allocated context is carried separately by ``max_length``.
    """
    if max_length < 1:
        raise ValueError("Qwen max_length must be positive")
    scaling = deepcopy(getattr(config, "rope_scaling", None))
    original = int(config.max_position_embeddings)
    if not scaling and original != 32768:
        raise ValueError("Qwen2.5 requires its original 32768-token base configuration")
    if scaling:
        rope_type = scaling.get("rope_type", scaling.get("type", "default"))
        if rope_type != "yarn":
            raise ValueError(f"Unsupported Qwen RoPE scaling: {rope_type}")
        original = int(scaling.get("original_max_position_embeddings", original))
        if scaling.get("factor") != 4.0:
            raise ValueError("Only the official Qwen2.5 static YaRN factor=4 profile is supported")
    elif max_length > original:
        if original != 32768:
            raise ValueError("Automatic long-context YaRN requires the Qwen2.5 32768-token base config")
        scaling = {"rope_type": "yarn", "factor": 4.0}
    if scaling:
        if original != 32768:
            raise ValueError("Qwen2.5 YaRN requires original_max_position_embeddings=32768")
        scaling.pop("type", None)
        scaling["rope_type"] = "yarn"
        scaling["original_max_position_embeddings"] = original
    limit = original * (4 if scaling else 1)
    if max_length > limit:
        raise ValueError(f"Qwen requested {max_length} tokens exceeds the supported {limit}-token context")
    config.max_position_embeddings = original
    config.rope_scaling = scaling
    return {"rope_type": "yarn" if scaling else "default",
            "rope_scaling": deepcopy(scaling),
            "original_max_position_embeddings": original,
            "supported_max_length": limit, "allocated_max_length": int(max_length)}


def validate_qwen_config(config, *, kernel_compatible=True):
    if config.model_type != "qwen2":
        raise ValueError("This adapter supports dense Qwen2/Qwen2.5, not Qwen3, MoE, or multimodal models")
    if getattr(config, "use_sliding_window", False):
        raise ValueError("Qwen sliding-window attention is not supported by these KV backends")
    if config.hidden_size % config.num_attention_heads:
        raise ValueError("Qwen hidden_size must be divisible by num_attention_heads")
    if config.num_attention_heads % config.num_key_value_heads:
        raise ValueError("Qwen attention heads must be divisible by KV heads")
    head_dim = config.hidden_size // config.num_attention_heads
    if kernel_compatible and head_dim != 128:
        raise ValueError("The ShadowKV reconstruction kernel requires head_dim=128")
    if getattr(config, "hidden_act", "silu") != "silu":
        raise ValueError("Only Qwen SiLU MLP is supported")
    if getattr(config, "partial_rotary_factor", 1.0) != 1.0:
        raise ValueError("Partial rotary dimensions are unsupported")


def build_qwen_rope_cache(config, length, *, device, dtype):
    """Build the half-cos/half-sin layout consumed by both existing kernels.

    Qwen in Transformers 4.43.1 ignores ``rope_scaling``. Use the HF shared
    RoPE parameter implementation explicitly, including YaRN's amplitude.
    This does not depend on the old Qwen attention's rotary module.
    """
    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    scaling = deepcopy(getattr(config, "rope_scaling", None))
    rope_type = (scaling or {}).get("rope_type", (scaling or {}).get("type", "default"))
    if rope_type not in ("default", "yarn"):
        raise ValueError(f"Unsupported Qwen RoPE scaling: {rope_type}")
    original = (scaling or {}).get("original_max_position_embeddings", config.max_position_embeddings)
    rope_config = SimpleNamespace(hidden_size=config.hidden_size,
                                  num_attention_heads=config.num_attention_heads,
                                  rope_theta=config.rope_theta,
                                  max_position_embeddings=original,
                                  rope_scaling=scaling)
    # HF static YaRN initializes FP32 frequencies on CPU before moving the
    # model to CUDA. CUDA pow differs by one ULP for some frequencies; long
    # absolute positions amplify that difference in the BF16 rotary table.
    initialization_device = torch.device("cpu" if rope_type == "yarn" else device)
    inv_freq, attention_factor = ROPE_INIT_FUNCTIONS[rope_type](rope_config, device=initialization_device)
    inv_freq = inv_freq.to(device=device)
    positions = torch.arange(length, dtype=torch.float32, device=device)
    frequencies = torch.outer(positions, inv_freq.float())
    return torch.cat((frequencies.cos() * attention_factor,
                      frequencies.sin() * attention_factor), dim=-1).to(dtype)


def rotary_from_cache(x, cache, positions):
    """CPU oracle for the production kernel's NeoX-half rotary convention."""
    import torch
    half = x.shape[-1] // 2
    selected = cache[positions]
    cos, sin = selected[..., :half], selected[..., half:]
    if positions.ndim == 2:
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    elif positions.ndim != 3:
        raise ValueError("Qwen rotary positions must be [batch, seq] or [batch, head, seq]")
    left, right = x[..., :half], x[..., half:]
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def _rms_norm(x, weight, eps):
    import torch
    fp32 = x.float()
    # Match Qwen2RMSNorm on both devices: cast normalized activations before
    # multiplying by the trained weight. A fused final cast changes BF16
    # results and did not pass the fixed-input HF logit gate.
    return weight * (fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class QwenLayer:
    """Pack weights and all three Q/K/V biases without altering HF tensors."""

    projection_tensors = ("wqkv", "bqkv", "gate_up_proj")

    def __init__(self, layer_idx):
        self.layer_idx = layer_idx

    def init_parameters(self, hf_layer):
        attn = hf_layer.self_attn
        projections = (attn.q_proj, attn.k_proj, attn.v_proj)
        if any(layer.bias is None for layer in projections):
            raise ValueError("Expected Qwen2 biases on Q, K and V projections")
        if attn.o_proj.bias is not None:
            raise ValueError("Unexpected Qwen attention output bias")
        mlp = hf_layer.mlp
        if any(layer.bias is not None for layer in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)):
            raise ValueError("Unexpected Qwen MLP bias")
        self._init_projections(projections, mlp)
        self.wo = attn.o_proj.weight.detach()
        self.down_proj = mlp.down_proj.weight.detach()
        self.input_layernorm_weight = hf_layer.input_layernorm.weight.detach()
        self.input_layernorm_variance_epsilon = hf_layer.input_layernorm.variance_epsilon
        self.post_attention_layernorm_weight = hf_layer.post_attention_layernorm.weight.detach()
        self.post_attention_layernorm_variance_epsilon = hf_layer.post_attention_layernorm.variance_epsilon

    def _init_projections(self, projections, mlp):
        import torch

        self.wqkv = torch.cat([layer.weight.detach() for layer in projections], dim=0)
        self.bqkv = torch.cat([layer.bias.detach() for layer in projections], dim=0)
        self.q_size, self.kv_size = projections[0].out_features, projections[1].out_features
        self.gate_up_proj = torch.cat((mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()), dim=0)

    def init_gpu(self, device="cuda:0"):
        for name in (*self.projection_tensors, "wo", "down_proj",
                     "input_layernorm_weight", "post_attention_layernorm_weight"):
            setattr(self, name, getattr(self, name).to(device, non_blocking=True))


class ShadowKVQwen2Layer(QwenLayer):
    """Keep ShadowKV's independent Q/K/V and gate/up checkpoint tensors."""

    projection_tensors = ("wq", "wk", "wv", "bq", "bk", "bv", "gate_proj", "up_proj")

    def _init_projections(self, projections, mlp):
        self.wq, self.wk, self.wv = (layer.weight.detach() for layer in projections)
        self.bq, self.bk, self.bv = (layer.bias.detach() for layer in projections)
        self.gate_proj = mlp.gate_proj.weight.detach()
        self.up_proj = mlp.up_proj.weight.detach()


class QwenCore:
    """Architecture hooks shared by CPU oracle checks and the GPU LLM adapter."""

    default_model = "Qwen/Qwen2.5-7B-Instruct"
    layer_type = QwenLayer

    def __init__(self, model_name=None, batch_size=1,
                 max_length=64 * 1024, device="cuda:0", dtype=None,
                 method="StrideKV", sparse_budget=2048, rank=160, chunk_size=8,
                 minference=False, s=None, corr=None, freekv_config=None, model_key=None):
        import torch
        from transformers import AutoTokenizer, Qwen2Config
        from .methods import resolve_method
        from .prompt_template import Templates, Chat_Templates, Prefix_Templates

        if model_name is None:
            model_name = self.default_model
        if minference:
            raise ValueError("Qwen MInference patterns have not been validated; use dense prefill")
        if torch.device(device).type != "cuda":
            raise ValueError("Qwen benchmark execution requires CUDA; CPU helpers are for oracle tests only")
        self.model_spec = resolve_model_spec(model_key or model_name)
        if self.model_spec.family != "qwen2":
            raise ValueError(f"Model {model_name!r} is not a registered Qwen2-family model")
        self.model_name, self.batch_size, self.max_length = model_name, batch_size, max_length
        self.device, self.dtype, self.minference = device, dtype or torch.bfloat16, False
        self.config = Qwen2Config.from_pretrained(model_name)
        validate_qwen_config(self.config)
        self.adapter_identity = configure_qwen_rope(self.config, max_length)
        self.adapter_identity.update(self._architecture_identity(), model_key=self.model_spec.key,
                                     qkv_bias=True, dense_prefill=True,
                                     attention_causality="right_aligned_cached_queries")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        import hashlib
        if not self.tokenizer.chat_template:
            raise ValueError("The Qwen tokenizer must include its official chat template")
        self.adapter_identity["chat_template_sha256"] = hashlib.sha256(
            self.tokenizer.chat_template.encode("utf-8")).hexdigest()
        self.hidden_size, self.num_heads = self.config.hidden_size, self.config.num_attention_heads
        self.num_key_value_heads = self.config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = self.config.max_position_embeddings
        self.rope_theta, self.vocab_size = self.config.rope_theta, self.config.vocab_size
        self.method_config = resolve_method(method, s=s, corr=corr)
        self.attn_mode = self.method_config.name
        template = self.model_spec.template
        self.ctx_template, self.chat_template = Templates[template], Chat_Templates[template]
        self.prefix_template = Prefix_Templates[template]
        self.init_parameters()
        self.init_kv_cache(sparse_budget, rank, chunk_size, self.config, self.method_config, freekv_config)

    def _architecture_identity(self):
        return {"adapter": "qwen2.5_corrected_kv_v1",
                "attention_backend": "torch_sdpa_hf_repeat_kv",
                "attention_memory_note": "temporary repeated K/V at query-head count; persistent KV budget unchanged"}

    def encode(self, text, template=None, truncation=False):
        # Read the pinned tokenizer's own ChatML rules rather than assuming a
        # Llama BOS/EOT convention. Raw RULER input is not wrapped a second time.
        if template in ("chat", "ctx", "prefix"):
            messages = [{"role": "user", "content": text}]
            if template == "prefix":
                messages.append({"role": "assistant", "content":
                                 "OK! I will help you with that. Please ask me anything."})
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=template != "prefix")
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False,
                              truncation=truncation).input_ids.to(self.device)

    def init_parameters(self):
        import gc
        from transformers import Qwen2ForCausalLM

        hf_model = Qwen2ForCausalLM.from_pretrained(self.model_name, config=self.config, torch_dtype=self.dtype)
        self.embed_tokens = hf_model.model.embed_tokens.weight.detach().to(self.device)
        self.lm_head = hf_model.lm_head.weight.detach().to(self.device)
        self.norm_weight = hf_model.model.norm.weight.detach().to(self.device)
        self.norm_variance_epsilon = hf_model.model.norm.variance_epsilon
        self.cos_sin_cache = build_qwen_rope_cache(self.config, self.max_length + 1024,
                                                  device=self.device, dtype=self.dtype)
        eos = hf_model.generation_config.eos_token_id
        self._stop_token_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])
        self._stop_token_ids.discard(None)
        if not self._stop_token_ids:
            raise ValueError("Qwen generation_config must define EOS ids")
        self.adapter_identity["eos_token_ids"] = sorted(self._stop_token_ids)
        self.layers = []
        for idx, hf_layer in enumerate(hf_model.model.layers):
            layer = self.layer_type(idx)
            layer.init_parameters(hf_layer)
            layer.init_gpu(self.device)
            self.layers.append(layer)
            hf_model.model.layers[idx] = None
            gc.collect()
        self.num_layers = len(self.layers)

    def pre_attention_compute(self, hidden_states, buffer, num_heads, num_key_value_heads, head_dim):
        from torch.nn import functional as F
        normalized = _rms_norm(hidden_states, buffer.input_layernorm_weight,
                               buffer.input_layernorm_variance_epsilon)
        # Keep the packed storage, but preserve HF's three independent GEMM
        # shapes and bias additions. The fused QKV shape changed K/V rounding
        # on the real BF16 Qwen weights even with identical normalized input.
        weights = buffer.wqkv.split((buffer.q_size, buffer.kv_size, buffer.kv_size), dim=0)
        biases = buffer.bqkv.split((buffer.q_size, buffer.kv_size, buffer.kv_size), dim=0)
        q, k, v = (F.linear(normalized, weight, bias) for weight, bias in zip(weights, biases))
        return q, k, v.view(v.shape[0], -1, num_key_value_heads, head_dim).transpose(1, 2)

    def _use_post_attention_chunks(self):
        # Preserve the HF linear-layer matrix shapes. The generic 128K
        # post-attention split changes BF16 rounding and failed validation.
        return False

    def _final_norm(self, hidden_states):
        return _rms_norm(hidden_states, self.norm_weight, self.norm_variance_epsilon)

    def _attention(self, q, k_cache, v_cache, causal=True):
        """Use Qwen HF SDPA for every dense/sparse path, with cached causality.

        Inputs/outputs retain the base hook's [batch, sequence, heads, dim]
        layout. HF repeats KV heads before SDPA; those temporary tensors can
        use more memory than native GQA, without changing persistent KV storage
        or retrieval. This is an implementation difference for timing reports.
        """
        import torch
        from torch.nn import functional as F

        if (q.ndim != 4 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape
                or q.shape[0] != k_cache.shape[0] or q.shape[-1] != k_cache.shape[-1]
                or not q.shape[1] or not k_cache.shape[1] or not k_cache.shape[2]
                or q.shape[2] % k_cache.shape[2] or q.shape[1] > k_cache.shape[1]):
            raise ValueError("Qwen SDPA requires compatible B/heads/dim and 0 < query length <= cached length")
        query, key, value = q.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2)
        batch, kv_heads, key_length, head_dim = key.shape
        groups = query.shape[1] // kv_heads
        if groups != 1:
            # Match transformers.models.qwen2.modeling_qwen2.repeat_kv.
            key = key[:, :, None, :, :].expand(batch, kv_heads, groups, key_length, head_dim)
            value = value[:, :, None, :, :].expand(batch, kv_heads, groups, key_length, head_dim)
            key = key.reshape(batch, kv_heads * groups, key_length, head_dim)
            value = value.reshape(batch, kv_heads * groups, key_length, head_dim)
        query_length = query.shape[2]
        mask = None
        is_causal = bool(causal and query_length > 1 and query_length == key_length)
        if causal and 1 < query_length < key_length:
            # SDPA's built-in causal mask is upper-left aligned. Cached query
            # chunks instead occupy the last Q positions of the complete K.
            key_positions = torch.arange(key_length, device=query.device)
            query_positions = torch.arange(key_length - query_length, key_length, device=query.device)
            mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        # HF's single-token decode can attend to the entire populated cache:
        # is_causal=True would incorrectly keep only its first key in SDPA.
        if query.device.type == "cuda" and mask is not None:
            query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask,
                                                dropout_p=0.0, is_causal=is_causal)
        return output.transpose(1, 2)

    def post_attention_compute(self, attn_output, residual, buffer):
        import torch
        from torch.nn import functional as F
        hidden = residual + F.linear(attn_output, buffer.wo)
        normalized = _rms_norm(hidden, buffer.post_attention_layernorm_weight,
                               buffer.post_attention_layernorm_variance_epsilon)
        # Preserve HF's independent gate/up GEMM shapes. On the real BF16
        # cached decode, the packed GEMM was the first divergent operation.
        # The weight views retain the original storage; the concatenation keeps
        # the existing native SiLU/down path (with an extra temporary peak).
        gate_weight, up_weight = buffer.gate_up_proj.chunk(2, dim=0)
        gate_up = torch.cat((F.linear(normalized, gate_weight),
                             F.linear(normalized, up_weight)), dim=-1)
        if gate_up.is_cuda:
            import vllm
            activation = torch.empty((*gate_up.shape[:-1], gate_up.shape[-1] // 2),
                                     dtype=gate_up.dtype, device=gate_up.device)
            vllm._custom_ops.silu_and_mul(activation, gate_up)
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            activation = F.silu(gate) * up
        return hidden + F.linear(activation, buffer.down_proj)

    def apply_rotary_pos_emb(self, q, k, position_ids):
        if q.is_cuda:
            import vllm
            vllm._custom_ops.rotary_embedding(position_ids, q, k, self.head_dim, self.cos_sin_cache, True)
        q = q.view(q.shape[0], -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(k.shape[0], -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        if not q.is_cuda:
            q = rotary_from_cache(q, self.cos_sin_cache, position_ids)
            k = rotary_from_cache(k, self.cos_sin_cache, position_ids)
        return q, k

    def apply_rotary_pos_emb_single(self, x, position_ids):
        if x.is_cuda:
            from .tensor_op import apply_rotary_pos_emb_cuda
            return apply_rotary_pos_emb_cuda(x, self.cos_sin_cache, position_ids)
        return rotary_from_cache(x, self.cos_sin_cache, position_ids)


class ShadowKVQwen2Core(QwenCore):
    """ShadowKV Qwen2 forward architecture with the local cache interface and YaRN."""

    default_model = "Qwen/Qwen2-7B-Instruct"
    layer_type = ShadowKVQwen2Layer

    def _architecture_identity(self):
        return {"adapter": "shadowkv_upstream_qwen2",
                "upstream_revision": SHADOWKV_QWEN2_REVISION,
                "qkv_layout": "separate_weights_and_biases",
                "mlp_activation": "separate_gate_up_pytorch_silu",
                "rms_norm": "flashinfer",
                "attention_backend": "flash_attn_with_kvcache"}

    @staticmethod
    def _layer_norm(hidden, weight, eps):
        if hidden.is_cuda:
            from .tensor_op import layer_norm
            return layer_norm(hidden, eps, weight)
        return _rms_norm(hidden, weight, eps)

    def pre_attention_compute(self, hidden_states, buffer, num_heads, num_key_value_heads, head_dim):
        from torch.nn import functional as F

        hidden = self._layer_norm(hidden_states, buffer.input_layernorm_weight,
                                  buffer.input_layernorm_variance_epsilon)
        query = F.linear(hidden, buffer.wq, buffer.bq)
        key = F.linear(hidden, buffer.wk, buffer.bk)
        value = F.linear(hidden, buffer.wv, buffer.bv)
        # The corrected cache's SVD consumes the flattened pre-RoPE key.
        return query, key, value.unflatten(-1, (num_key_value_heads, head_dim)).transpose(1, 2)

    def post_attention_compute(self, attn_output, residual, buffer):
        from torch.nn import functional as F

        hidden = residual + F.linear(attn_output, buffer.wo)
        norm = self._layer_norm(hidden, buffer.post_attention_layernorm_weight,
                                buffer.post_attention_layernorm_variance_epsilon)
        up = F.linear(norm, buffer.up_proj)
        gate = F.silu(F.linear(norm, buffer.gate_proj))
        return hidden + F.linear(gate * up, buffer.down_proj)

    def _final_norm(self, hidden_states):
        return self._layer_norm(hidden_states, self.norm_weight, self.norm_variance_epsilon)

    def _attention(self, q, k_cache, v_cache, causal=True):
        from .base import LLM
        return LLM._attention(self, q, k_cache, v_cache, causal=causal)

    def apply_rotary_pos_emb(self, q, k, position_ids):
        query = q.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        key = k.unflatten(-1, (self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        return self.apply_rotary_pos_emb_single(query, position_ids), self.apply_rotary_pos_emb_single(key, position_ids)

    def apply_rotary_pos_emb_single(self, x, position_ids):
        return rotary_from_cache(x, self.cos_sin_cache, position_ids)


def __getattr__(name):
    core = {"Qwen": QwenCore, "ShadowKVQwen2": ShadowKVQwen2Core}.get(name)
    if core is None:
        raise AttributeError(name)
    from .base import LLM
    cls = type(name, (core, LLM), {"__module__": __name__})
    globals()[name] = cls
    return cls
