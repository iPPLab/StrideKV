import os
import unittest
from dataclasses import replace

import torch
import torch.nn.functional as F

from freekv.config import FreeKVConfig, GIB
from freekv.cpu_cache import FreeKVCPUCache
from freekv.gpu_cache import FreeKVGPUCache, quest_scores
from freekv.infer_state import InferState
from freekv import kernels
from freekv.utils import stable_topk_indices
from models.base import freekv_cpu_prefill_rows


class FreeKVConfigTest(unittest.TestCase):
    def test_256k_cpu_prefill_stages_one_row_at_a_time(self):
        self.assertEqual(freekv_cpu_prefill_rows(61440), 4)
        self.assertEqual(freekv_cpu_prefill_rows(124928), 4)
        self.assertEqual(freekv_cpu_prefill_rows(249856), 1)
        with self.assertRaises(ValueError):
            freekv_cpu_prefill_rows(0)

    def test_gpu_selects_2048_dynamic_tokens(self):
        config = FreeKVConfig.gpu_defaults()
        config.validate("gpu", n_layers=32)
        self.assertEqual(config.budget, 2048)
        self.assertEqual(config.attended_tokens, 2304)
        self.assertEqual(config.retrieval_pages, 64)
        self.assertEqual(config.page_size, 32)
        self.assertEqual(config.spec_ret_steps, 2)

    def test_cpu_budget_matches_gpu_retrieval_regions(self):
        config = FreeKVConfig.cpu_defaults()
        config.validate("cpu", n_layers=32)
        self.assertEqual(config.budget, 2048)
        self.assertEqual(config.sink, 128)
        self.assertEqual(config.recent, 128)
        self.assertEqual(config.attended_tokens, 2304)
        self.assertEqual(config.cpu_capacity_pages, 72)
        self.assertEqual(config.skip_layers, 1)
        self.assertEqual(config.page_rep, "quest")
        self.assertEqual(config.gqa_policy, "avgS")
        self.assertEqual(config.score_impl, "cuda")
        self.assertEqual(config.recall_impl, "zero_copy")
        self.assertEqual(config.thread_pool_size, 1)
        self.assertEqual(config.n_recall_streams, 4)
        self.assertEqual(config.spec_ret_steps, 2)
        self.assertEqual(config.gpu_pool_bytes, 6 * GIB)
        self.assertEqual(config.cpu_pool_bytes, 20 * GIB)
        self.assertEqual(config.workspace_bytes, 64 * 1024 * 1024)

    def test_cpu_rejects_empty_retrieval_budget(self):
        config = FreeKVConfig.cpu_defaults(budget=0)
        with self.assertRaisesRegex(ValueError, "at least one page"):
            config.validate("cpu", n_layers=32)

    def test_cpu_rejects_invalid_runtime_resources(self):
        config = replace(FreeKVConfig.cpu_defaults(), thread_pool_size=0)
        with self.assertRaisesRegex(ValueError, "thread_pool_size"):
            config.validate("cpu", n_layers=32)

    def test_cpu_rejects_multiple_async_submitters(self):
        config = replace(FreeKVConfig.cpu_defaults(), thread_pool_size=2)
        with self.assertRaisesRegex(ValueError, "thread_pool_size=1"):
            config.validate("cpu", n_layers=32)

    def test_cuda_scorer_requires_quest_avgs(self):
        config = replace(FreeKVConfig.cpu_defaults(), gqa_policy="avgSM")
        with self.assertRaisesRegex(ValueError, "avgS"):
            config.validate("cpu", n_layers=32)
        replace(config, score_impl="python").validate("cpu", n_layers=32)


class QuestScoreTest(unittest.TestCase):
    def test_gpu_prefill_cache_does_not_retain_fused_qkv_storage(self):
        cache = object.__new__(FreeKVGPUCache)
        cache.k_cache = [None]
        cache.v_cache = [None]
        fused = torch.arange(1 * 2 * 3 * 6, dtype=torch.float32).reshape(
            1, 2, 3, 6
        )
        keys = fused[..., :2]
        values = fused[..., 2:4]
        expected_keys = keys.clone()
        expected_values = values.clone()

        cache._append(0, keys, values)

        self.assertNotEqual(
            cache.k_cache[0].untyped_storage().data_ptr(),
            fused.untyped_storage().data_ptr(),
        )
        self.assertNotEqual(
            cache.v_cache[0].untyped_storage().data_ptr(),
            fused.untyped_storage().data_ptr(),
        )
        fused.add_(1000)
        self.assertTrue(torch.equal(cache.k_cache[0], expected_keys))
        self.assertTrue(torch.equal(cache.v_cache[0], expected_values))

    def test_stable_topk_uses_logical_index_for_ties(self):
        scores = torch.tensor([[3.0, 3.0, 1.0, 3.0, 2.0]])
        self.assertTrue(
            torch.equal(stable_topk_indices(scores, 3), torch.tensor([[0, 1, 3]]))
        )
        self.assertTrue(
            torch.equal(
                stable_topk_indices(scores, 2, largest=False),
                torch.tensor([[2, 4]]),
            )
        )

    def test_avgsm_gqa_shape_and_values(self):
        query = torch.tensor([[[[1.0, -1.0]], [[2.0, -2.0]]]])
        minimum = torch.tensor(
            [[[[1.0, 1.0], [2.0, 2.0]], [[2.0, 2.0], [3.0, 3.0]]]]
        )
        maximum = torch.tensor(
            [[[[3.0, 3.0], [4.0, 4.0]], [[4.0, 4.0], [5.0, 5.0]]]]
        )
        scores = quest_scores(
            query,
            minimum,
            maximum,
            "avgSM",
            num_query_heads=2,
            num_kv_heads=2,
        )
        self.assertEqual(tuple(scores.shape), (1, 2, 2))
        self.assertTrue(torch.allclose(scores.sum(dim=-1), torch.ones(1, 2)))

    def test_two_slot_query_ring_matches_upstream_previous_query(self):
        cache = object.__new__(FreeKVGPUCache)
        cache.config = replace(FreeKVConfig.gpu_defaults(), corr=None)
        cache.batch_size = 1
        cache.num_query_heads = 2
        cache.num_kv_heads = 1
        cache.head_dim = 1
        cache.q_cache = [None]
        cache.q_ptr = [0]
        cache.q_count = [0]
        cache.corr_checks = [0]
        cache.corr_triggers = [0]

        first = torch.tensor([[[[1.0]], [[2.0]]]])
        second = torch.tensor([[[[3.0]], [[4.0]]]])
        self.assertTrue(torch.equal(cache._probe_query(0, first), first.transpose(1, 2)))
        self.assertTrue(torch.equal(cache._probe_query(0, second), first.transpose(1, 2)))

    def test_correction_starts_when_previous_query_becomes_available(self):
        cache = object.__new__(FreeKVGPUCache)
        cache.config = FreeKVConfig.gpu_defaults(corr=0.8)
        cache.batch_size = 1
        cache.num_query_heads = 2
        cache.num_kv_heads = 1
        cache.head_dim = 2
        cache.q_cache = [None]
        cache.q_ptr = [0]
        cache.q_count = [0]
        cache.corr_checks = [0]
        cache.corr_triggers = [0]

        first = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]]]])
        second = torch.tensor([[[[0.0, 1.0]], [[0.0, 1.0]]]])
        cache._probe_query(0, first)
        probe = cache._probe_query(0, second)
        self.assertTrue(torch.equal(probe, second.transpose(1, 2)))
        self.assertEqual(cache.corr_checks, [1])
        self.assertEqual(cache.corr_triggers, [1])

    def test_cpu_uses_same_query_ring_as_gpu(self):
        config = FreeKVConfig.cpu_defaults(corr=0.8)
        caches = []
        for cache_type in (FreeKVGPUCache, FreeKVCPUCache):
            cache = object.__new__(cache_type)
            cache.config = config
            cache.batch_size = 1
            cache.num_query_heads = 2
            cache.num_kv_heads = 1
            cache.head_dim = 2
            cache.q_cache = [None]
            cache.q_ptr = [0]
            cache.q_count = [0]
            cache.corr_checks = [0]
            cache.corr_triggers = [0]
            caches.append(cache)

        queries = (
            torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]]]]),
            torch.tensor([[[[0.0, 1.0]], [[0.0, 1.0]]]]),
            torch.tensor([[[[0.0, 1.0]], [[0.0, 1.0]]]]),
        )
        gpu_probes = [caches[0]._probe_query(0, query) for query in queries]
        cpu_probes = [
            caches[1]._probe_query(0, query.transpose(1, 2)) for query in queries
        ]
        for gpu_probe, cpu_probe in zip(gpu_probes, cpu_probes):
            self.assertTrue(torch.equal(gpu_probe, cpu_probe))
        self.assertEqual(caches[0].corr_checks, caches[1].corr_checks)
        self.assertEqual(caches[0].corr_triggers, caches[1].corr_triggers)

    def test_cpu_query_ring_keeps_different_batch_rows_independent(self):
        cache = object.__new__(FreeKVCPUCache)
        cache.config = FreeKVConfig.cpu_defaults(corr=None)
        cache.batch_size = 2
        cache.num_query_heads = 2
        cache.num_kv_heads = 1
        cache.head_dim = 1
        cache.q_cache = [None]
        cache.q_ptr = [0]
        cache.q_count = [0]
        cache.corr_checks = [0]
        cache.corr_triggers = [0]

        first = torch.tensor([[[[1.0]], [[1.0]]], [[[10.0]], [[10.0]]]])
        second = torch.tensor([[[[2.0]], [[2.0]]], [[[20.0]], [[20.0]]]])
        probe = cache._probe_query(0, first.transpose(1, 2))
        self.assertTrue(torch.equal(probe, first.transpose(1, 2)))
        probe = cache._probe_query(0, second.transpose(1, 2))
        self.assertTrue(torch.equal(probe, first.transpose(1, 2)))
        self.assertTrue(torch.equal(cache.q_cache[0][0, 0], first[0, :, 0]))
        self.assertTrue(torch.equal(cache.q_cache[0][1, 0], first[1, :, 0]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_fused_correction_probe_matches_torch_reference(self):
        try:
            import freekv_cpp  # noqa: F401
        except ImportError:
            self.skipTest("freekv_cpp extension is not built")
        torch.manual_seed(7)
        current = torch.randn(
            2, 1, 32, 128, device="cuda", dtype=torch.bfloat16
        )
        previous = current.clone()
        previous[0, :, :4].neg_()
        previous[1, :, 12:20].mul_(0.25)
        threshold = 0.8
        reference_similarity = F.cosine_similarity(
            current, previous, dim=-1
        ).reshape(2, 1, 8, 4).mean(dim=-1)
        reference_mask = reference_similarity < threshold
        reference_probe = torch.where(
            reference_mask.repeat_interleave(4, dim=-1).unsqueeze(-1),
            current,
            previous,
        )
        mask = kernels.alloc_managed_bool(2, 8)
        probe = torch.empty_like(current)
        need_correction = kernels.get_corr_probe_managed_cuda(
            current, previous, 8, threshold, probe, mask
        )
        self.assertEqual(need_correction, bool(reference_mask.any().item()))
        self.assertTrue(torch.equal(mask, reference_mask[:, 0].cpu()))
        self.assertTrue(torch.equal(probe, reference_probe))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_avgs_scorer_matches_python_page_ranking(self):
        try:
            import freekv_cpp  # noqa: F401
        except ImportError:
            self.skipTest("freekv_cpp extension is not built")
        torch.manual_seed(19)
        batch, pages, page_size = 1, 3, 16
        query_heads, kv_heads, head_dim = 8, 2, 128
        seq_len = pages * page_size - 5
        query = torch.randn(
            batch, 1, query_heads, head_dim,
            device="cuda", dtype=torch.bfloat16,
        )
        digest = torch.randn(
            pages, 2, page_size, kv_heads, head_dim,
            device="cuda", dtype=torch.bfloat16,
        )
        indices = torch.arange(pages, device="cuda", dtype=torch.int32)[None]
        indptr = torch.tensor([0, pages], device="cuda", dtype=torch.int32)
        last_page = torch.tensor(
            [seq_len - (pages - 1) * page_size],
            device="cuda", dtype=torch.int32,
        )
        actual = kernels.estimate_scores(
            query, digest, indices, indptr, last_page, seq_len, "NHD", kv_heads
        )
        paged = digest[indices]
        maximum = paged[:, :, 0].reshape(batch, -1, kv_heads, head_dim)[:, :seq_len]
        minimum = paged[:, :, 1].reshape(batch, -1, kv_heads, head_dim)[:, :seq_len]
        expected = (
            torch.maximum(
                query
                * minimum.repeat_interleave(query_heads // kv_heads, dim=2),
                query
                * maximum.repeat_interleave(query_heads // kv_heads, dim=2),
            )
            .sum(dim=-1)
            .transpose(1, 2)
            .reshape(batch, kv_heads, query_heads // kv_heads, seq_len)
            .mean(dim=2)
        )
        self.assertEqual(tuple(actual.shape), tuple(expected.shape))
        self.assertTrue(
            torch.allclose(actual.float(), expected.float(), rtol=0.02, atol=0.5),
            msg=f"max_abs={float((actual.float() - expected.float()).abs().max())}",
        )
        repeated = kernels.estimate_scores(
            query, digest, indices, indptr, last_page, seq_len, "NHD", kv_heads
        )
        self.assertTrue(torch.equal(actual, repeated))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_zero_copy_recall_matches_pinned_cpu_pages(self):
        try:
            import freekv_cpp  # noqa: F401
        except ImportError:
            self.skipTest("freekv_cpp extension is not built")

        page_size, heads, head_dim = 2, 2, 4
        cpu_buffer = torch.arange(
            4 * heads * 2 * page_size * head_dim,
            dtype=torch.float32,
        ).to(torch.bfloat16).reshape(4, heads, 2, page_size, head_dim)
        cpu_buffer = cpu_buffer.pin_memory()
        cpu_c2p = torch.tensor([[3, 2, 1, 0]], dtype=torch.int32, device="cuda")
        gpu_buffer = torch.zeros(
            4, 2, page_size, heads, head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        rids = torch.tensor(
            [[[1, 2], [1, 3]]], dtype=torch.int32, device="cuda"
        )
        eids = torch.tensor(
            [[[0, 1, 3], [0, 2, 3]]], dtype=torch.int32, device="cuda"
        )
        recall_stream = torch.cuda.Stream()
        selection_ready = torch.cuda.Event()
        safe_to_overwrite = torch.cuda.Event()
        completion1 = torch.cuda.Event()
        completion2 = torch.cuda.Event()
        selection_ready.record()
        safe_to_overwrite.record()
        # PyTorch creates the underlying CUDA event lazily. Production state
        # pre-records completion events for the same reason before C++ receives
        # their raw handles.
        completion1.record()
        completion2.record()

        kernels.recall_zero_copy_async(
            rids,
            eids,
            cpu_c2p,
            cpu_buffer,
            gpu_buffer,
            heads,
            1,
            1,
            recall_stream.cuda_stream,
            selection_ready.cuda_event,
            safe_to_overwrite.cuda_event,
            completion1.cuda_event,
            completion2.cuda_event,
            torch.Tensor(),
        )
        torch.cuda.current_stream().wait_event(completion1)
        torch.cuda.current_stream().wait_event(completion2)
        torch.cuda.synchronize()

        expected_head0 = cpu_buffer[1, 0].to("cuda")
        expected_head1 = cpu_buffer[0, 1].to("cuda")
        self.assertTrue(torch.equal(gpu_buffer[1, :, :, 0], expected_head0))
        self.assertTrue(torch.equal(gpu_buffer[2, :, :, 1], expected_head1))
        self.assertEqual(int(torch.count_nonzero(gpu_buffer[:, :, :, 0])), 16)
        self.assertEqual(int(torch.count_nonzero(gpu_buffer[:, :, :, 1])), 16)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_zero_copy_recall_honors_correction_mask(self):
        try:
            import freekv_cpp  # noqa: F401
        except ImportError:
            self.skipTest("freekv_cpp extension is not built")

        page_size, heads, head_dim = 2, 2, 4
        cpu_buffer = torch.arange(
            4 * heads * 2 * page_size * head_dim,
            dtype=torch.float32,
        ).to(torch.bfloat16).reshape(4, heads, 2, page_size, head_dim)
        cpu_buffer = cpu_buffer.pin_memory()
        cpu_c2p = torch.tensor([[3, 2, 1, 0]], dtype=torch.int32, device="cuda")
        gpu_buffer = torch.zeros(
            4, 2, page_size, heads, head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        rids = torch.tensor(
            [[[1, 2], [1, 3]]], dtype=torch.int32, device="cuda"
        )
        eids = torch.tensor(
            [[[0, 1, 3], [0, 2, 3]]], dtype=torch.int32, device="cuda"
        )
        # True means this KV-head group failed the speculative-query
        # correlation check and therefore needs the current-query recall.
        correction_mask = kernels.alloc_managed_bool(1, heads)
        correction_mask[0, 0] = True
        correction_mask[0, 1] = False

        recall_stream = torch.cuda.Stream()
        selection_ready = torch.cuda.Event()
        safe_to_overwrite = torch.cuda.Event()
        completion1 = torch.cuda.Event()
        completion2 = torch.cuda.Event()
        selection_ready.record()
        safe_to_overwrite.record()
        completion1.record()
        completion2.record()
        kernels.recall_zero_copy_async(
            rids,
            eids,
            cpu_c2p,
            cpu_buffer,
            gpu_buffer,
            heads,
            1,
            1,
            recall_stream.cuda_stream,
            selection_ready.cuda_event,
            safe_to_overwrite.cuda_event,
            completion1.cuda_event,
            completion2.cuda_event,
            correction_mask,
        )
        torch.cuda.current_stream().wait_event(completion1)
        torch.cuda.current_stream().wait_event(completion2)
        torch.cuda.synchronize()

        expected_head0 = cpu_buffer[1, 0].to("cuda")
        self.assertTrue(torch.equal(gpu_buffer[1, :, :, 0], expected_head0))
        self.assertEqual(int(torch.count_nonzero(gpu_buffer[:, :, :, 1])), 0)


class DeterministicMappingTest(unittest.TestCase):
    def _state(self):
        cache = type("FakeCache", (), {})()
        cache.batch_size = 1
        cache.cc2gp = torch.tensor(
            [
                [[10, 11, 12, -1, -1, 13], [20, 21, -1, 22, -1, 23]],
            ],
            dtype=torch.int32,
        )
        cache.gc2cc = torch.tensor(
            [[[0, 1, 2, 5], [0, 1, 3, 5]]], dtype=torch.int32
        )

        state = object.__new__(InferState)
        state.n_groups = 2
        state.n_sink_pages = 1
        state.n_win_pages = 1
        state.layer2budget = [4]
        state.layer2topk = [2]
        state.kv_caches = [cache]
        state.device = torch.device("cpu")
        state.topk_iout = torch.empty((1, 8), dtype=torch.int32)
        state.topk_rids = torch.empty((1, 6), dtype=torch.int32)
        return state

    def test_select_topk_updates_bidirectional_maps_deterministically(self):
        scores = torch.tensor(
            [[[0.0, 0.5, 0.1, 0.9, 0.8], [0.0, 0.7, 0.9, 0.8, 0.5]]]
        )
        expected_eids = torch.tensor(
            [[10, 12, 11, 13], [20, 22, 21, 23]], dtype=torch.int32
        )
        expected_rids = torch.tensor(
            [[2, 3, 4], [1, 2, 0]], dtype=torch.int32
        )
        expected_reverse = torch.tensor(
            [[[0, 4, 3, 5], [0, 2, 3, 5]]], dtype=torch.int32
        )

        outputs = []
        for _ in range(2):
            state = self._state()
            eids, rids = state.select_topk(0, scores)
            outputs.append((eids.clone(), rids.clone(), state.kv_caches[0].gc2cc.clone()))
            self.assertTrue(torch.equal(eids, expected_eids))
            self.assertTrue(torch.equal(rids[:, :3], expected_rids))
            self.assertTrue(
                torch.equal(state.kv_caches[0].gc2cc, expected_reverse)
            )
        self.assertTrue(torch.equal(outputs[0][0], outputs[1][0]))
        self.assertTrue(torch.equal(outputs[0][1], outputs[1][1]))
        self.assertTrue(torch.equal(outputs[0][2], outputs[1][2]))

    def test_vectorized_selector_matches_legacy_mapping(self):
        torch.manual_seed(7)
        batch, logical_pages, budget = 4, 14, 8
        ns, nw, topk = 2, 2, 4
        scores = torch.randn(batch, logical_pages - 1)
        cc2gp = torch.full((batch, logical_pages), -1, dtype=torch.int32)
        gc2cc = torch.empty((batch, budget), dtype=torch.int32)
        for row in range(batch):
            resident_middle = torch.tensor([2, 4, 7, 9], dtype=torch.int32)
            logical = torch.cat(
                (
                    torch.arange(ns, dtype=torch.int32),
                    resident_middle,
                    torch.arange(logical_pages - nw, logical_pages, dtype=torch.int32),
                )
            )
            gc2cc[row] = logical
            cc2gp[row, logical] = torch.arange(budget, dtype=torch.int32)

        def make_state():
            cache = type("FakeCache", (), {})()
            cache.batch_size = 1
            cache.cc2gp = cc2gp.reshape(1, batch, logical_pages).clone()
            cache.gc2cc = gc2cc.reshape(1, batch, budget).clone()
            state = object.__new__(InferState)
            state.n_groups = batch
            state.n_sink_pages = ns
            state.n_win_pages = nw
            state.layer2budget = [budget]
            state.layer2topk = [topk]
            state.kv_caches = [cache]
            state.device = torch.device("cpu")
            state.topk_iout = torch.empty((1, batch * (topk + ns + nw)), dtype=torch.int32)
            state.topk_rids = torch.empty((1, batch * (topk + 1)), dtype=torch.int32)
            return state

        os.environ["FREEKV_LEGACY_SELECT"] = "1"
        legacy_state = make_state()
        legacy_eids, legacy_rids = legacy_state.select_topk(0, scores.reshape(1, batch, -1))
        del os.environ["FREEKV_LEGACY_SELECT"]
        vector_state = make_state()
        vector_eids, vector_rids = vector_state.select_topk(0, scores.reshape(1, batch, -1))

        self.assertTrue(torch.equal(vector_eids, legacy_eids))
        self.assertTrue(torch.equal(vector_rids, legacy_rids))
        self.assertTrue(torch.equal(vector_state.kv_caches[0].cc2gp, legacy_state.kv_caches[0].cc2gp))
        self.assertTrue(torch.equal(vector_state.kv_caches[0].gc2cc, legacy_state.kv_caches[0].gc2cc))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_native_bf16_selector_matches_python_reference_with_ties(self):
        torch.manual_seed(11)
        device = torch.device("cuda")
        rows, logical_pages = 8, 1920
        ns, nw, topk = 4, 4, 32
        budget = ns + topk + nw
        scores = torch.randn(
            1, rows, logical_pages - 1, device=device, dtype=torch.bfloat16
        )
        # Force more equal maxima than top-k to exercise the lower-index tie rule.
        scores[:, :, 100:140] = torch.tensor(10.0, device=device, dtype=torch.bfloat16)

        resident_middle = torch.arange(ns, ns + topk, device=device, dtype=torch.int32)
        logical = torch.cat(
            (
                torch.arange(ns, device=device, dtype=torch.int32),
                resident_middle,
                torch.arange(
                    logical_pages - nw,
                    logical_pages,
                    device=device,
                    dtype=torch.int32,
                ),
            )
        )
        gc2cc = logical.expand(rows, -1).clone()
        cc2gp = torch.full(
            (rows, logical_pages), -1, device=device, dtype=torch.int32
        )
        physical = torch.arange(budget, device=device, dtype=torch.int32).expand(
            rows, -1
        )
        cc2gp.scatter_(1, gc2cc.to(torch.long), physical)

        def make_state():
            cache = type("FakeCache", (), {})()
            cache.batch_size = 1
            cache.cc2gp = cc2gp.reshape(1, rows, logical_pages).clone()
            cache.gc2cc = gc2cc.reshape(1, rows, budget).clone()
            state = object.__new__(InferState)
            state.n_groups = rows
            state.n_sink_pages = ns
            state.n_win_pages = nw
            state.layer2budget = [budget]
            state.layer2topk = [topk]
            state.kv_caches = [cache]
            state.device = device
            state.topk_iout = torch.empty(
                (1, rows * budget), device=device, dtype=torch.int32
            )
            state.topk_rids = torch.empty(
                (1, rows * (topk + 1)), device=device, dtype=torch.int32
            )
            return state

        os.environ["FREEKV_PYTHON_SELECT"] = "1"
        try:
            reference = make_state()
            reference_eids, reference_rids = reference.select_topk(0, scores)
        finally:
            del os.environ["FREEKV_PYTHON_SELECT"]
        native = make_state()
        native_eids, native_rids = native.select_topk(0, scores)
        torch.cuda.synchronize()

        self.assertTrue(torch.equal(native_eids, reference_eids))
        self.assertTrue(torch.equal(native_rids, reference_rids))
        self.assertTrue(
            torch.equal(native.kv_caches[0].cc2gp, reference.kv_caches[0].cc2gp)
        )
        self.assertTrue(
            torch.equal(native.kv_caches[0].gc2cc, reference.kv_caches[0].gc2cc)
        )


if __name__ == "__main__":
    unittest.main()
