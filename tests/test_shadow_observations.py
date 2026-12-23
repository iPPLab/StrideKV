import unittest

import torch

from benchmarks.common import method_kwargs
from benchmarks.observation_trace import critical_path
from benchmarks.observations_run import distribution_metrics, response_prompt, valid_prediction_mask
from kernels.observation_build import stream_source, identity_copy_source
from models.methods import resolve_method
from models.shadow_observations import correction_mask, fixed_refresh, ShadowKVCPUFixed


class MatchedPolicyTests(unittest.TestCase):
    def test_fixed_boundaries_and_parameter_ownership(self):
        self.assertEqual([fixed_refresh(i, i > 0, 3) for i in range(7)],
                         [True, False, False, True, False, False, True])
        self.assertEqual(method_kwargs(resolve_method("ShadowKV_CPU_fixed", s=2)), {"s": 2})
        self.assertEqual(method_kwargs(resolve_method("ShadowKV_CPU_adaptive", corr=.6)),
                         {"corr": .6})
        with self.assertRaises(ValueError):
            resolve_method("ShadowKV_CPU_adaptive", s=2)
        with self.assertRaises(ValueError):
            resolve_method("ShadowKV_CPU_fixed", corr=.8)

    def test_every_layer_uses_the_same_step_including_last_layer(self):
        from types import SimpleNamespace
        cache = SimpleNamespace(num_layers=4, gen_offset=0,
                                _sparse_cache_initialized=[True] * 4,
                                method_config=resolve_method("ShadowKV_CPU_fixed", s=3),
                                _selector=SimpleNamespace(checks=0, refreshes=0))
        for step in range(7):
            observed = []
            for layer in range(4):
                cache.gen_offset = step + int(layer == 3)
                observed.append(ShadowKVCPUFixed._should_refresh(cache, layer, None))
            self.assertEqual(observed, [step % 3 == 0] * 4)

    def test_correction_masks_requests_and_gqa_groups_independently(self):
        previous = torch.tensor([1., 0.]).repeat(2, 4, 1, 1)
        query = previous.clone()
        query[0, 0] = torch.tensor([0., 1.])
        query[1, 2:] = torch.tensor([-1., 0.])
        kv, heads = correction_mask(query, previous, 2, .8)
        self.assertEqual(kv.tolist(), [[True, False], [False, True]])
        self.assertEqual(heads.sum().item(), 3)
        self.assertEqual(kv.any(-1).sum().item(), 2)
        self.assertFalse(correction_mask(previous, previous, 2, 1)[0].any())

    def test_stream_generation_keeps_explicit_copy_stream(self):
        source = 'f<<<a,b>>>(x); g<<<a,b,c>>>(x); h<<<a,b,c,stream>>>(x);'
        changed = stream_source("gather_copy.cu", source)
        self.assertIn('f<<<a,b,0,at::cuda::getCurrentCUDAStream()>>>', changed)
        self.assertIn('g<<<a,b,c,at::cuda::getCurrentCUDAStream()>>>', changed)
        self.assertIn('h<<<a,b,c,stream>>>', changed)

    def test_identity_fastpath_checks_full_hits_and_every_offset(self):
        from pathlib import Path
        header=(Path(__file__).resolve().parents[1]/"kernels/copy.cuh").read_text()
        changed=identity_copy_source(header)
        self.assertEqual(changed.count("if (__syncthreads_and(identity)) return;"),2)
        self.assertIn("start == 0 && end_cnt[0] == MAP_SIZE",changed)
        self.assertIn("cnt[0] == MAP_SIZE",changed)
        self.assertEqual(changed.count("identity && s_offsets[slot] == slot"),2)
        self.assertLess(changed.index("if (__syncthreads_and(identity)) return;",changed.index("void gather_copy_var_midpoint_BP")),
                        changed.index("signals += bid;"))

    def test_join_attributes_the_longer_branch_without_summing_overlap(self):
        def node(ms, parents, name):
            return dict(ms=ms, parents=parents, category=name, name=name,
                        kind="test", step=0, layer=0)
        nodes = [node(0, [], "origin"), node(2, [0], "selection"),
                 node(5, [1], "k_rebuild"), node(8, [1], "v_load"),
                 node(8, [2, 3], "wait"), node(10, [4], "attention")]
        _, totals = critical_path(nodes, 5)
        self.assertEqual(sum(totals.values()), 10)
        self.assertEqual(totals["v_load"], 6)
        self.assertNotIn("k_rebuild", totals)

    def test_distribution_identity_and_cross_entropy_definition(self):
        reference = torch.tensor([[[1., 0., -1.], [0., 1., 2.]]])
        identical = distribution_metrics(reference, reference)
        self.assertEqual(identical["top1_match"].mean().item(), 1)
        self.assertTrue(torch.equal(identical["kl_ref_candidate"], torch.zeros(1, 2)))
        changed = distribution_metrics(reference, -reference)
        self.assertTrue(torch.all(changed["kl_ref_candidate"] > 0))
        torch.testing.assert_close(changed["kl_ref_candidate"], changed["excess_cross_entropy"])

    def test_eos_mask_includes_prediction_of_eos_but_no_later_predictions(self):
        tokens = torch.tensor([[4, 5, 9, 3, 2], [9, 3, 2, 1, 0], [4, 5, 6, 7, 9]])
        self.assertEqual(valid_prediction_mask(tokens, [None, 9]).tolist(),
                         [[True, True, False, False], [False] * 4, [True] * 4])

    def test_explanatory_prompt_keeps_passage_question_and_removes_answer_prefix(self):
        boundary = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        text = ("<|start_header_id|>user<|end_header_id|>\nPassage: the key is 123.\n"
                "Question: what is the key? Only give me the answer and do not output any other words."
                + boundary + "\nThe key is")
        self.assertEqual(response_prompt(text, "original"), text)
        modified = response_prompt(text, "explanatory")
        self.assertIn("Passage: the key is 123.", modified)
        self.assertIn("Question: what is the key?", modified)
        self.assertNotIn("Only give me", modified)
        self.assertTrue(modified.endswith(boundary))
        self.assertEqual(modified.count(boundary), 1)


if __name__ == "__main__":
    unittest.main()
