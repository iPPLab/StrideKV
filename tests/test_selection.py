import unittest

import torch

from models.methods import resolve_method
from models.selection import SelectionController, make_selection_controller


class SelectionControllerTest(unittest.TestCase):
    def test_temporal_factory_references_commit_and_reset(self):
        controller = make_selection_controller(resolve_method("ShadowKV_CPU_TokenSelect"), 2, 4)
        query = torch.ones(1, 28, 1, 128)
        self.assertTrue(controller.should_refresh(0, 0, False, query))
        self.assertIsNone(controller.previous_queries[0])
        controller.commit_refresh(0)
        self.assertFalse(controller.should_refresh(0, 1, True, query))
        self.assertTrue(controller.should_refresh(1, 1, False, query))
        controller.reset()
        self.assertIsNone(controller.previous_queries[0])
        self.assertEqual(controller.committed_refreshes, 0)
    def test_shadowkv_refreshes_every_step(self):
        controller = SelectionController(resolve_method("ShadowKV_CPU"), 1, 2)
        query = torch.ones(1, 4, 1, 8)
        self.assertTrue(controller.should_refresh(0, 1, True, query))
        self.assertTrue(controller.should_refresh(0, 2, True, query))

    def test_stridekv_refreshes_on_s_boundary(self):
        controller = SelectionController(resolve_method("StrideKV", s=3), 1, 2)
        query = torch.ones(1, 4, 1, 8)
        self.assertTrue(controller.should_refresh(0, 1, False, query))
        self.assertFalse(controller.should_refresh(0, 1, True, query))
        self.assertTrue(controller.should_refresh(0, 3, True, query))

    def test_freekv_cannot_enter_shadowkv_selection_path(self):
        with self.assertRaisesRegex(ValueError, "original cache backend"):
            SelectionController(resolve_method("FreeKV_GPU", corr=0.8), 1, 2)


if __name__ == "__main__":
    unittest.main()
