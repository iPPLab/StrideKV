"""CPU tests for the Qwen2-7B-Instruct (4x YaRN) adapter and attention dispatch."""

import ast
import math
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.qwen import QwenCore, configure_qwen_rope, validate_qwen_config
from models.registry import resolve_model_spec

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

try:
    import transformers
except ImportError:  # pragma: no cover
    transformers = None

ROOT = Path(__file__).resolve().parents[1]


def _scalar_attention(q, k, v, causal):
    batch, queries, heads, width = q.shape
    keys, kv_heads = k.shape[1:3]
    result = torch.empty_like(q)
    for b in range(batch):
        for h in range(heads):
            kh = h // (heads // kv_heads)
            for i in range(queries):
                last = keys - queries + i if causal else keys - 1
                scores = [
                    sum(float(q[b, i, h, d]) * float(k[b, j, kh, d]) for d in range(width))
                    / math.sqrt(width)
                    for j in range(last + 1)
                ]
                maximum = max(scores)
                weights = [math.exp(s - maximum) for s in scores]
                total = sum(weights)
                for d in range(width):
                    result[b, i, h, d] = sum(w * float(v[b, j, kh, d]) for j, w in enumerate(weights)) / total
    return result


class QwenAdapterTest(unittest.TestCase):
    def test_qwen_registration_and_existing_models_are_distinct(self):
        for name, expected_key, expected_dir in (
            ("qwen2_7b", "qwen2_7b", "qwen2-7b"),
            ("Qwen/Qwen2-7B-Instruct", "qwen2_7b", "qwen2-7b"),
            ("/models/Qwen2-7B-Instruct", "qwen2_7b", "qwen2-7b"),
            ("qwen25_7b", "qwen25_7b", "qwen2.5-7b"),
            ("Qwen/Qwen2.5-7B-Instruct", "qwen25_7b", "qwen2.5-7b"),
        ):
            spec = resolve_model_spec(name)
            self.assertEqual((spec.key, spec.family, spec.dataset_dir), (expected_key, "qwen2", expected_dir))
        self.assertEqual(resolve_model_spec("llama31").family, "llama")
        self.assertEqual(resolve_model_spec("glm4").family, "glm")

    def test_context_profiles_fail_closed(self):
        config = SimpleNamespace(max_position_embeddings=32768, rope_scaling=None)
        self.assertEqual(configure_qwen_rope(config, 32768)["rope_type"], "default")
        identity = configure_qwen_rope(config, 61440 + 128)
        self.assertEqual(identity["rope_type"], "yarn")
        self.assertEqual(config.max_position_embeddings, 32768)
        self.assertEqual(config.rope_scaling["factor"], 4.0)
        self.assertEqual(identity["supported_max_length"], 131072)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            configure_qwen_rope(config, 131073)
        config.rope_scaling["rope_type"] = "dynamic"
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            configure_qwen_rope(config, 61440)
        with self.assertRaisesRegex(ValueError, "original 32768"):
            configure_qwen_rope(SimpleNamespace(max_position_embeddings=131072, rope_scaling=None), 61440)

    def test_production_class_lazily_binds_the_real_base_contract(self):
        import models.qwen as module
        from models import choose_model_class

        class FakeLLM:
            def generate(self):
                return "base generation"

        original = module.__dict__.pop("Qwen", None)
        try:
            with patch.dict(sys.modules, {"models.base": types.SimpleNamespace(LLM=FakeLLM)}):
                cls = choose_model_class("qwen2_7b")
                self.assertTrue(issubclass(cls, FakeLLM))
                self.assertEqual(cls.__new__(cls).generate(), "base generation")
        finally:
            module.__dict__.pop("Qwen", None)
            if original is not None:
                module.__dict__["Qwen"] = original

    def test_architecture_guards(self):
        cfg = SimpleNamespace(
            model_type="qwen2",
            hidden_size=3584,
            num_attention_heads=28,
            num_key_value_heads=4,
            hidden_act="silu",
            use_sliding_window=False,
        )
        validate_qwen_config(cfg)
        cfg.use_sliding_window = True
        with self.assertRaisesRegex(ValueError, "sliding-window"):
            validate_qwen_config(cfg)

    @unittest.skipUnless(torch is not None, "PyTorch is required for SDPA checks")
    def test_sdpa_matches_independent_right_aligned_gqa_definition(self):
        torch.manual_seed(793)
        for q_len, k_len, causal in ((4, 4, True), (1, 7, True), (3, 7, True), (2, 7, False)):
            for groups in (1, 7):
                with self.subTest(q_len=q_len, k_len=k_len, causal=causal, groups=groups):
                    q = torch.randn(2, q_len, 2 * groups, 4, dtype=torch.float64)
                    k_store = torch.randn(3, 2, 2, k_len + 5, 4, dtype=torch.float64)
                    v_store = torch.randn_like(k_store)
                    k = k_store[1, :, :, :k_len].transpose(1, 2)
                    v = v_store[1, :, :, :k_len].transpose(1, 2)
                    self.assertGreater(k.storage_offset(), 0)
                    self.assertFalse(k.is_contiguous())
                    actual = QwenCore.__new__(QwenCore)._attention(q, k, v, causal=causal)
                    expected = _scalar_attention(q, k, v, causal)
                    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
                    self.assertEqual(actual.shape, q.shape)

    @unittest.skipUnless(torch is not None, "PyTorch is required for prefill shape checks")
    def test_qwen_keeps_full_prefill_shape_while_other_models_chunk(self):
        class FullCache:
            def update_kv_cache(self, k, v, layer):
                return k, v

        tree = ast.parse((ROOT / "models/base.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LLM")
        selected = [
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name in ("_use_post_attention_chunks", "layer_compute")
        ]
        namespace = {"torch": torch, "KV_Cache": FullCache}
        exec(
            compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), "qwen_shape", "exec"),
            namespace,
        )
        base_cls = type("ActualBase", (), {n.name: namespace[n.name] for n in selected})

        def run_path(kind, length, batch=1):
            arch = type("ActualQwen", (QwenCore, base_cls), {}) if kind == "qwen" else base_cls
            model = arch.__new__(arch)
            model.num_heads = model.num_key_value_heads = 1
            model.head_dim = model.hidden_size = 2
            model.minference = False
            model.kv_cache = FullCache()
            calls = []
            hidden = torch.arange(batch * length * 2, dtype=torch.float32).reshape(batch, length, 2)
            model.pre_attention_compute = lambda x, *a: (x.unsqueeze(1), x.unsqueeze(1), x.unsqueeze(1))
            model.apply_rotary_pos_emb = lambda q, k, p: (q, k)
            model._attention = lambda **kwargs: kwargs["q"]
            model.post_attention_compute = lambda x, residual, buf: (calls.append(tuple(x.shape)) or (x + residual))
            output = model.layer_compute(None, 0, hidden, torch.arange(length).unsqueeze(0))
            self.assertTrue(torch.equal(output, hidden * 2))
            return calls

        self.assertEqual(run_path("qwen", 131056), [(1, 131056, 2)])
        self.assertEqual(run_path("other", 131056), [(1, 8737, 2)] * 15 + [(1, 1, 2)])
        self.assertEqual(run_path("qwen", 61440, batch=2), [(2, 61440, 2)])
        self.assertEqual(run_path("other", 61440, batch=2), [(2, 8192, 2)] * 7 + [(2, 4096, 2)])

    @unittest.skipUnless(
        torch is not None and transformers is not None,
        "PyTorch and transformers are required for HF Qwen2 oracle check",
    )
    def test_packed_adapter_matches_hf_logits(self):
        from models.qwen import QwenLayer, build_qwen_rope_cache

        torch.manual_seed(2903)
        config = transformers.Qwen2Config(
            vocab_size=89,
            hidden_size=112,
            intermediate_size=160,
            num_hidden_layers=2,
            num_attention_heads=7,
            num_key_value_heads=1,
            max_position_embeddings=32768,
            rope_theta=1000000.0,
            use_sliding_window=False,
            attention_dropout=0.0,
        )
        config._attn_implementation = "sdpa"
        hf = transformers.Qwen2ForCausalLM(config).eval()
        with torch.no_grad():
            for layer in hf.model.layers:
                for name in ("q_proj", "k_proj", "v_proj"):
                    getattr(layer.self_attn, name).bias.normal_(mean=0.13, std=0.05)
        adapter = QwenCore.__new__(QwenCore)
        adapter.num_heads, adapter.num_key_value_heads, adapter.head_dim = 7, 1, 16
        adapter.cos_sin_cache = build_qwen_rope_cache(config, 128, device="cpu", dtype=torch.float32)
        adapter.norm_weight = hf.model.norm.weight.detach()
        adapter.norm_variance_epsilon = hf.model.norm.variance_epsilon
        adapter.layers = []
        for idx, layer in enumerate(hf.model.layers):
            packed = QwenLayer(idx)
            packed.init_parameters(layer)
            packed.init_gpu("cpu")
            adapter.layers.append(packed)

        ids = torch.tensor([[3, 7, 11, 13, 17, 23, 29]])
        positions = torch.arange(ids.shape[1]).unsqueeze(0)
        with torch.inference_mode():
            expected = hf(input_ids=ids, position_ids=positions, use_cache=True).logits
            hidden = hf.model.embed_tokens(ids)
            for layer in adapter.layers:
                q, k, v = adapter.pre_attention_compute(hidden, layer, 7, 1, 16)
                q, k = adapter.apply_rotary_pos_emb(q, k, positions)
                out = adapter._attention(
                    q=q.transpose(1, 2), k_cache=k.transpose(1, 2), v_cache=v.transpose(1, 2), causal=True
                ).reshape(*hidden.shape)
                hidden = adapter.post_attention_compute(out, hidden, layer)
            observed = hf.lm_head(adapter._final_norm(hidden)).float()
            torch.testing.assert_close(observed, expected, atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
