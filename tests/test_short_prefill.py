import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.generation import shadow_prompt_layout

try:
    import torch
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]


def load_methods_without_cuda(path, class_name, names, extra_globals=None):
    """Load real phase dispatch methods without importing native CUDA modules."""
    tree = ast.parse((ROOT / path).read_text())
    source = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for method in methods:
        method.decorator_list = []
        method.returns = None
        for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
            argument.annotation = None
    module = ast.Module(body=methods, type_ignores=[])
    namespace = dict(extra_globals or {})
    exec(compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), namespace)
    return namespace


class ShortPrefillTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "PyTorch is needed for cache slice checks")
    def test_temporal_refresh_routes_all_native_calls_to_the_same_rows(self):
        launches = []

        def capture(name, tensor, heads):
            launches.append((name, tensor.shape[0], heads.storage_offset()))

        def score(query, landmarks, scores, norm, sums, softmax, *args):
            capture("score", landmarks, norm)
            softmax.copy_(torch.arange(3.0).expand_as(softmax))

        def reorder(position, selected, offsets, counts, *args):
            capture("reorder", position, counts)
            self.assertEqual(offsets.storage_offset(), counts.storage_offset() * 2)
            position.copy_(selected)

        def copy_values(values, cache, temp, offsets, counts, signals, *args):
            capture("values", cache, counts)
            self.assertEqual(offsets.storage_offset(), counts.storage_offset() * 2)
            self.assertEqual(signals.storage_offset(), counts.storage_offset())
            cache.fill_(7)

        def copy_keys(cache, offsets, counts, *args):
            capture("keys", cache, counts)
            self.assertEqual(offsets.storage_offset(), counts.storage_offset() * 2)

        def reconstruct(u, sv, cos, positions, output, size, cache, start, end, counts):
            capture("reconstruct", cache, counts)
            self.assertEqual(u.storage_offset(), sv.storage_offset())
            self.assertEqual(u.storage_offset(), counts.storage_offset())
            cache.fill_(8)

        methods = load_methods_without_cuda("models/kv_cache.py", "ShadowKVCache_CPU",
            ["_refresh_ranges", "get_retrieval_position_ids", "get_value_cache", "get_key_cache"],
            {"math": math, "torch": torch,
             "shadowkv": SimpleNamespace(batch_gemm_softmax=score, reorder_keys_and_compute_offsets=reorder,
                                         gather_copy_with_offsets=copy_values, gather_copy_d2d_with_offsets=copy_keys),
             "batch_gather_gemm_rotary_pos_emb_cuda": reconstruct})
        cache = SimpleNamespace(
            _needs_sparse_refresh=[False], _sparse_cache_initialized=[True], batch_size=2,
            num_layers=1, num_key_value_heads=2, num_key_value_groups=1, head_dim=2, select_sets=2,
            k_landmark=torch.zeros(1, 2, 2, 3, 2), k_landmark_idx=torch.arange(12).view(1, 2, 2, 3),
            selected_chunk_idx=torch.full((1, 2, 2, 2), -1), position_ids=torch.full((1, 2, 2, 2), -1),
            gemm_o=torch.zeros(2, 2, 1, 3), softmax_o=torch.zeros(2, 2, 1, 3),
            norm=torch.zeros(4, 1, 1), sum=torch.zeros(4, 1, 1),
            offsets=torch.zeros(8), cnts=torch.zeros(4), signals=torch.zeros(4),
            v_cache_cpu=torch.zeros(1, 2, 2, 4, 2), v_cache_buffer=torch.zeros(1, 2, 2, 4, 2),
            k_cache_buffer=torch.zeros(1, 2, 2, 4, 2), temp=torch.zeros(2, 2, 4, 2),
            output=torch.zeros(2, 2, 4, 2), U=torch.zeros(1, 2, 2), SV=torch.zeros(1, 2, 2),
            sparse_budget=2, chunk_size=1, kernel_offset=2, kernel_stride=8,
            sparse_start=1, sparse_end=3, gen_offset=1,
        )
        cache._refresh_ranges = lambda layer: methods["_refresh_ranges"](cache, layer)
        for decision, expected, expected_rows in (((1,), (1, 2), [1]), (True, (2, 0), [0, 1]), (False, None, [])):
            launches.clear()
            cache.selected_chunk_idx.fill_(-1)
            cache.position_ids.fill_(-1)
            cache.k_cache_buffer.zero_()
            cache.v_cache_buffer.zero_()
            cache._should_refresh = lambda *_: decision
            positions = methods["get_retrieval_position_ids"](cache, 0, torch.zeros(2, 2, 1, 2))
            values = methods["get_value_cache"](cache, 0, positions)
            keys = methods["get_key_cache"](cache, 0, positions, None, None)
            self.assertEqual(launches, [] if expected is None else [
                (name, *expected) for name in ("score", "reorder", "values", "keys", "reconstruct")
            ])
            for row in range(2):
                self.assertEqual(bool((positions[row] >= 0).all()), row in expected_rows)
                torch.testing.assert_close(cache.selected_chunk_idx[0, row], positions[row])
                self.assertEqual(float(values[row].max()), 7.0 if row in expected_rows else 0.0)
                self.assertEqual(float(keys[row].max()), 8.0 if row in expected_rows else 0.0)

    @unittest.skipUnless(torch is not None, "PyTorch is needed for request tensor checks")
    def test_temporal_batch_prefill_and_multi_token_decode_use_separate_single_row_states(self):
        from models.temporal_batch import TemporalBatchCache

        class Request:
            _is_prefill = False

            def clear(self):
                self.length = 0

            def prepare_prompt(self, length, reserve):
                self.prompt = (length, reserve)

            def get_kv_len(self):
                return self.length

        cache = TemporalBatchCache((Request(), Request()))
        model = SimpleNamespace(
            kv_cache=cache,
            batch_size=2,
            max_length=16,
            _generation_reserve_tokens=2,
            device="cpu",
        )
        names = {"batch_prefill", "_batch_prefill", "inference", "get_ctx"}
        methods = load_methods_without_cuda(
            "models/base.py",
            "LLM",
            names,
            {"torch": torch, "TemporalBatchCache": TemporalBatchCache},
        )
        for name in names:
            setattr(model, name, methods[name].__get__(model))
        calls = []

        def compute(tokens, positions):
            active = model.kv_cache
            self.assertEqual(tuple(tokens.shape), (1, positions.shape[1]))
            self.assertEqual(positions[0, 0].item(), active.length)
            calls.append((active, active._is_prefill, tokens.tolist()))
            active.length += tokens.shape[1]
            return tokens[:, -1:, None]

        model._inference = compute
        logits = model.batch_prefill(torch.tensor([[1, 2], [3, 4]]))
        self.assertEqual(logits.flatten().tolist(), [2, 4])
        self.assertIs(model.kv_cache, cache)
        self.assertEqual(cache.get_kv_len(), 2)

        tokens = torch.tensor([[5, 6], [7, 8]])
        logits = model.inference(tokens, model.get_ctx(tokens))
        self.assertEqual(logits.flatten().tolist(), [6, 8])
        self.assertEqual(cache.get_kv_len(), 4)
        a, b = cache.requests
        self.assertEqual(
            calls,
            [
                (a, True, [[1, 2]]),
                (b, True, [[3, 4]]),
                (a, False, [[5, 6]]),
                (b, False, [[7, 8]]),
            ],
        )
        self.assertEqual([r.prompt for r in cache.requests], [(2, 2), (2, 2)])
        logits = model.batch_prefill(torch.tensor([[9], [10]]))
        self.assertEqual(logits.flatten().tolist(), [9, 10])
        self.assertEqual(calls[-2:], [(a, True, [[9]]), (b, True, [[10]])])

    @unittest.skipUnless(torch is not None, "PyTorch is needed for batched decode checks")
    def test_temporal_decode_batches_projections_and_attention_around_row_local_kv(self):
        from models.temporal_batch import TemporalBatchCache

        policy = "gpu_gram_cpu_eigh_fp64"
        functional = torch.nn.functional
        real_linear = functional.linear
        names = ["inference", "_temporal_batch_decode"]
        methods = load_methods_without_cuda(
            "models/base.py",
            "LLM",
            names,
            {"torch": torch, "F": functional, "TemporalBatchCache": TemporalBatchCache},
        )

        def run(batch_size):
            events = []
            requests = tuple(
                SimpleNamespace(
                    row=row,
                    _is_prefill=False,
                    dense_fallback=False,
                    length=5,
                    copy_stream=row,
                    key_factorization=policy,
                    commit_sparse_refresh=lambda layer, row=row: events.append(("commit", layer, row)),
                )
                for row in range(batch_size)
            )
            cache = requests[0] if batch_size == 1 else TemporalBatchCache(requests)
            embedding = torch.arange(8, dtype=torch.float32).reshape(4, 2)
            model = SimpleNamespace(
                kv_cache=cache,
                layers=[0, 1],
                num_layers=2,
                num_heads=1,
                num_key_value_heads=1,
                head_dim=2,
                hidden_size=2,
                embed_tokens=embedding,
                lm_head=torch.eye(2),
                device="cpu",
                _temporal_projection_rows=8,
            )
            for name in names:
                setattr(model, name, methods[name].__get__(model))

            def check_padded(rows):
                self.assertEqual(tuple(rows.shape), (8, 1, 2))
                self.assertEqual(rows[batch_size:].count_nonzero().item(), 0)

            def project(hidden, layer, *dimensions):
                check_padded(hidden)
                events.append(("project", layer))
                return hidden, hidden + 100, (hidden + 200).unsqueeze(1)

            def rotate(q, k, positions):
                self.assertEqual(tuple(q.shape), (batch_size, 1, 2))
                self.assertEqual(positions.tolist(), [[5]] * batch_size)
                events.append(("rotate",))
                return (q + 5).unsqueeze(1), k.unsqueeze(1)

            def load(q, k, v, layer, *, wait_for_values):
                request = model.kv_cache
                self.assertIs(request, requests[request.row])
                self.assertEqual(tuple(q.shape), (1, 1, 1, 2))
                self.assertFalse(wait_for_values)
                events.append(("load", layer, request.row))
                request.length += int(layer == 1)
                return (
                    q,
                    (k + request.row).expand(-1, -1, 3, -1),
                    (v + 10 * request.row).expand(-1, -1, 3, -1),
                )

            def attention(q, k_cache, v_cache, causal):
                self.assertEqual(tuple(q.shape), (batch_size, 1, 1, 2))
                self.assertEqual(tuple(k_cache.shape), (batch_size, 3, 1, 2))
                self.assertEqual(v_cache.shape, k_cache.shape)
                self.assertTrue(causal)
                self.assertIs(model.kv_cache, cache)
                events.append(("attention",))
                return q + k_cache[:, -1:] + v_cache[:, -1:]

            def post(attention_output, residual, layer):
                check_padded(attention_output)
                check_padded(residual)
                events.append(("post", layer))
                return attention_output + residual

            def final_norm(hidden):
                check_padded(hidden)
                events.append(("norm",))
                return hidden

            def head(hidden, weight):
                check_padded(hidden)
                events.append(("lm_head",))
                return real_linear(hidden, weight)

            model.pre_attention_compute = project
            model.apply_rotary_pos_emb = rotate
            model._sparse_decode_kv = load
            model._attention = attention
            model.post_attention_compute = post
            model._final_norm = final_norm
            stream = SimpleNamespace(wait_stream=lambda copy: events.append(("wait", copy)))
            tokens = torch.tensor([[1], [3]])[:batch_size]
            with patch.object(torch.cuda, "current_stream", return_value=stream), patch.object(
                functional, "linear", side_effect=head
            ):
                logits = model.inference(tokens, torch.full_like(tokens, 5))
            expected = embedding[tokens]
            for _ in model.layers:
                expected = 4 * expected + torch.tensor([305, 316])[:batch_size].reshape(-1, 1, 1)
            torch.testing.assert_close(logits, expected, atol=0, rtol=0)
            self.assertIs(model.kv_cache, cache)
            self.assertEqual([request.length for request in requests], [6] * batch_size)
            self.assertEqual(
                events,
                [
                    event
                    for layer in model.layers
                    for event in (
                        ("project", layer),
                        ("rotate",),
                        *(("load", layer, row) for row in range(batch_size)),
                        *(("wait", row) for row in range(batch_size)),
                        ("attention",),
                        *(("commit", layer, row) for row in range(batch_size)),
                        ("post", layer),
                    )
                ]
                + [("norm",), ("lm_head",)],
            )
            return logits

        single = run(1)
        batched = run(2)
        torch.testing.assert_close(single, batched[:1], atol=0, rtol=0)

    def test_long_generated_kv_append_preserves_every_slot_and_checks_capacity(self):
        class Buffer:
            def __init__(self, shape):
                self.shape = tuple(shape)
                self.writes = []
            def __getitem__(self, layer):
                outer = self
                class Layer:
                    def __getitem__(self, slices):
                        start, end = slices[2].start, slices[2].stop
                        return SimpleNamespace(copy_=lambda token, **kw:
                            outer.writes.append((layer, start, end, token.marker)))
                return Layer()

        methods = load_methods_without_cuda("models/kv_cache.py", "_SelectionPolicyState",
            ["prepare_prompt", "_check_generation_append"],
            {"shadow_prompt_layout": shadow_prompt_layout,
             "torch": SimpleNamespace(zeros=lambda shape, **kw: Buffer(shape),
                                      zeros_like=lambda other: Buffer(other.shape))})
        for class_name in ("ShadowKVCache", "ShadowKVCache_CPU"):
            update = load_methods_without_cuda("models/kv_cache.py", class_name,
                                               ["update_kv_cache"])["update_kv_cache"]
            cache = SimpleNamespace(sparse_budget=2048, chunk_size=8, outlier_chunk=48,
                local_chunk=4, rank=160, dtype=None, device=None, num_layers=2,
                k_cache_buffer=Buffer((2, 1, 2, 2592, 4)), gen_offset=0,
                kv_offset=15360, max_length=15360 + 4097, decode_tokens_seen=0,
                _selector=SimpleNamespace())
            cache._check_generation_append = lambda incoming: methods["_check_generation_append"](cache, incoming)
            methods["prepare_prompt"](cache, 15360, max_new_tokens=4097)
            cache.sparse_end = 2496
            self.assertEqual(cache.generation_capacity, 4097)
            self.assertEqual(cache.k_cache_buffer.shape[-2], 6593)
            for step in range(4097):
                token = SimpleNamespace(shape=(1, 2, 1, 4), marker=step)
                for layer in range(2):
                    update(cache, token, token, layer)
                self.assertEqual(cache.kv_offset, 15360 + step + 1)
            expected = [(layer, 2496 + step, 2497 + step, step)
                        for step in range(4097) for layer in range(2)]
            self.assertEqual(cache.k_cache_buffer.writes, expected)
            self.assertEqual(cache.v_cache_buffer.writes, expected)
            with self.assertRaisesRegex(ValueError, "reserved capacity"):
                update(cache, token, token, 0)
            # A larger allocation must not allow writes beyond model positions.
            cache.k_cache_buffer.shape = (2, 1, 2, 8192, 4)
            with self.assertRaisesRegex(ValueError, "max_length"):
                update(cache, token, token, 0)

    @unittest.skipUnless(torch is not None, "PyTorch is needed for CPU page-map tensor checks")
    def test_native_freekv_short_page_maps_and_empty_digests(self):
        from freekv.kv_cache import KvCache

        class Pool:
            page_size, n_kv_heads, head_dim = 32, 2, 8
            dtype, device, layout = torch.float32, torch.device("cpu"), "NHD"
            def clear(self):
                self.next_id = 0
            def alloc_page(self):
                result = self.next_id
                self.next_id += 1
                return result

        methods = load_methods_without_cuda("freekv/infer_state.py", "InferState",
            ["_prepare_prefill", "prepare_chunked_prefill", "finish_chunked_prefill",
             "prefill_evict_extra_pages"], {"torch": torch, "KvCache": KvCache})
        for prompt in (1, 2, 31, 32, 33, 2303, 2304, 2305):
            with self.subTest(prompt=prompt):
                gpu_pool, cpu_pool = Pool(), Pool()
                state = SimpleNamespace(_pool=gpu_pool, _cpu_pools=[cpu_pool],
                    _cpu_layer_pools=[None, cpu_pool], n_layers=2,
                    layer2budget=[None, 72], layer2topk=[None, 64], n_sink_pages=4,
                    n_win_pages=4, n_groups=2, page_size=32, device=torch.device("cpu"),
                    dtype=torch.float32, n_qo_heads=4, n_kv_heads=2, head_dim=8,
                    _fp={"dtype": torch.float32}, _u8={"dtype": torch.uint8},
                    _i32={"dtype": torch.int32}, kv_indptrs_tab={None: None, 72: None},
                    prefill_handler=SimpleNamespace(begin_forward=lambda *a: None),
                    prefill_backup_stream=SimpleNamespace(synchronize=lambda: None),
                    alloc_page=gpu_pool.alloc_page)
                state._prepare_prefill = lambda b, q: methods["_prepare_prefill"](state, b, q)
                state._finish_prefill = lambda b, q: None
                methods["prepare_chunked_prefill"](state, 5, prompt)
                pages = (prompt + 31) // 32
                real_pages = min(pages, 72)
                self.assertEqual(state.kv_caches[1].gc2cc.tolist(), [list(range(real_pages))] * 5)
                self.assertEqual(state.dg_caches[1].seq_len, pages - 1)
                if prompt <= 32:
                    self.assertEqual(state.dg_last_page_len, 0)
                    self.assertEqual(state.dg_indptrs.tolist(), [0] * 6)
                methods["finish_chunked_prefill"](state, 5, prompt)
                self.assertEqual(tuple(state.kv_caches[1].gc2cc.shape), (5, 2, real_pages))
                self.assertEqual(tuple(state.kv_caches[1].cc2gp.shape), (5, 2, pages))
                # Ordinary prefill also needs valid maps when eviction is skipped.
                if pages <= 72:
                    state._prepare_prefill(5, prompt)
                    bounded = state.kv_caches[1]
                    bounded.prefill_alloc_n_tokens(prompt, state.alloc_page)
                    methods["prefill_evict_extra_pages"](state, 1, None)
                    self.assertEqual(bounded.gc2cc.tolist(), [[list(range(pages))] * 2] * 5)
                    self.assertTrue(torch.equal(bounded.cc2gp[:, 0], bounded.c2p))

    def test_full_attention_can_allocate_gpu_cache_from_the_first_request(self):
        allocations = []
        def zeros(*shape, **kwargs):
            allocations.append(kwargs["device"])
            return SimpleNamespace(shape=shape, device=kwargs["device"])
        methods = load_methods_without_cuda("models/kv_cache.py", "KV_Cache", ["__init__"],
                                           {"torch": SimpleNamespace(bfloat16="bf16", zeros=zeros)})
        config = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2,
                                 hidden_size=16, num_attention_heads=4)
        cache = SimpleNamespace()
        methods["__init__"](cache, config, max_length=16, device="cuda:1", storage_device="cuda:1")
        self.assertEqual(allocations, ["cuda:1", "cuda:1"])

    def test_two_token_batch_prefill_returns_one_logits_position(self):
        class Tensor:
            def __init__(self, shape):
                self.shape = shape
            def __getitem__(self, key):
                self_len = len(range(self.shape[1])[key[1]])
                return Tensor((self.shape[0], self_len, self.shape[2]))
            def float(self):
                return self
        functional = SimpleNamespace(embedding=lambda ids, weights: Tensor((*ids.shape, 4)),
                                      linear=lambda hidden, weights: Tensor((*hidden.shape[:2], 7)))
        methods = load_methods_without_cuda("models/base.py", "LLM", ["_inference", "_final_norm"],
                                           {"F": functional, "layer_norm": lambda hidden, **kwargs: hidden})
        model = SimpleNamespace(kv_cache=SimpleNamespace(_is_prefill=True), num_layers=0,
                                embed_tokens=None, norm_weight=None, norm_variance_epsilon=0,
                                lm_head=None)
        model._final_norm = methods["_final_norm"].__get__(model)
        result = methods["_inference"](model, Tensor((2, 2)), None)
        self.assertEqual(result.shape, (2, 1, 7))

    def test_short_history_never_requests_nonexistent_chunks(self):
        for prompt in (1, 2, 31, 32, 33, 159, 160, 512, 2048, 2463):
            with self.subTest(prompt=prompt):
                layout = shadow_prompt_layout(prompt, 2048, 8, 48)
                self.assertTrue(layout["dense_fallback"])
                self.assertEqual(layout["sparse_end"], prompt)

    def test_sparse_boundary_and_old_15k_layout_are_exact(self):
        self.assertFalse(shadow_prompt_layout(2464, 2048, 8, 48)["dense_fallback"])
        # The old 2592-slot buffer leaves 96, not 128, generated-token slots.
        layout = shadow_prompt_layout(15360, 2048, 8, 48)
        self.assertEqual(layout["sparse_end"], 2496)
        self.assertEqual(2592 - layout["sparse_end"], 96)
        self.assertEqual(layout["sparse_end"] + 4096, 6592)

    def test_inputs_on_both_sides_of_old_4096_heuristic_use_same_layout(self):
        for prompt in (3000, 4096, 4097, 61440):
            layout = shadow_prompt_layout(prompt, 2048, 8, 48)
            self.assertFalse(layout["dense_fallback"])
            self.assertGreaterEqual(layout["history_chunks"] - 48, 256)

    def test_native_freekv_explicit_one_token_prefill(self):
        methods = load_methods_without_cuda("freekv/infer_state.py", "InferState", ["begin_forward", "end_forward"])
        calls = []
        state = SimpleNamespace(
            _prepare_prefill=lambda b, q: calls.append(("prefill", b, q)),
            _prepare_decode=lambda b: calls.append(("decode", b)),
            _finish_prefill=lambda b, q: calls.append(("finish_prefill", b, q)),
            _finish_decode=lambda b: calls.append(("finish_decode", b)))
        methods["begin_forward"](state, 1, 1, is_prefill=True)
        methods["end_forward"](state, 1, 1, is_prefill=True)
        methods["begin_forward"](state, 1, 1, is_prefill=False)
        methods["end_forward"](state, 1, 1, is_prefill=False)
        self.assertEqual(calls, [("prefill", 1, 1), ("finish_prefill", 1, 1),
                                 ("decode", 1), ("finish_decode", 1)])

    def test_adapter_uses_empty_cache_state_not_query_length(self):
        methods = load_methods_without_cuda("freekv/cpu_cache.py", "FreeKVCPUCache", ["begin_forward", "end_forward"])
        calls = []
        native = SimpleNamespace(
            begin_forward=lambda b, q, **kw: calls.append(("begin", kw["is_prefill"])),
            end_forward=lambda b, q, **kw: calls.append(("end", kw["is_prefill"])))
        cache = SimpleNamespace(_chunked_prefill=False, batch_size=1, _seq_len=0,
                                max_length=8, state=native)
        for _ in range(2):
            methods["begin_forward"](cache, 1, 1)
            methods["end_forward"](cache, 1, 1)
        self.assertEqual(calls, [("begin", True), ("end", True), ("begin", False), ("end", False)])
        self.assertEqual(cache._seq_len, 2)
        with self.assertRaisesRegex(ValueError, "one token"):
            methods["begin_forward"](cache, 1, 2)

    def test_public_stride_shares_zero_based_phase_across_all_layers(self):
        methods = load_methods_without_cuda("models/kv_cache.py", "_SelectionPolicyState", ["_should_refresh"])
        for stride in (1, 2, 3):
            seen = []
            def refresh(layer, step, initialized, query):
                seen.append((layer, step))
                return not initialized or step % stride == 0
            cache = SimpleNamespace(num_layers=4, decode_tokens_seen=0,
                                    _sparse_cache_initialized=[False] * 4,
                                    _selector=SimpleNamespace(should_refresh=refresh))
            for step in range(8):
                answers = []
                for layer in range(4):
                    cache.decode_tokens_seen = step + int(layer == 3)
                    answers.append(methods["_should_refresh"](cache, layer, None))
                self.assertEqual(answers, [step % stride == 0] * 4)
                cache._sparse_cache_initialized = [True] * 4
            self.assertEqual(seen, [(layer, step) for step in range(8) for layer in range(4)])


if __name__ == "__main__":
    unittest.main()
