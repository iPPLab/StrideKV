import unittest

import torch

from models.temporal_factorization import factorize_cpu


class TemporalFactorizationTest(unittest.TestCase):
    def test_truncated_projection_matches_cpu_svd(self):
        keys = torch.randn((2, 24, 8), generator=torch.Generator().manual_seed(5))
        left, weighted_right = factorize_cpu(keys, rank=5)
        u, singular, vh = torch.linalg.svd(keys.double(), full_matrices=False)
        expected = (u[:, :, :5] * singular[:, None, :5]) @ vh[:, :5, :]
        torch.testing.assert_close(left @ weighted_right, expected.float(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(left.transpose(-2, -1) @ left, torch.eye(5).expand(2, -1, -1),
                                   atol=1e-6, rtol=1e-6)

    def test_repeats_and_batch_composition_are_bitwise_equal(self):
        keys = torch.randn((2, 24, 8), generator=torch.Generator().manual_seed(73)).bfloat16()
        originals = factorize_cpu(keys, rank=5)
        for original, repeated, reversed_batch in zip(
            originals, factorize_cpu(keys.clone(), rank=5), factorize_cpu(keys.flip(0), rank=5)
        ):
            self.assertTrue(torch.equal(original.view(torch.int32), repeated.view(torch.int32)))
            self.assertTrue(torch.equal(original, reversed_batch.flip(0)))
        for row in range(keys.size(0)):
            standalone = factorize_cpu(keys[row:row + 1], rank=5)
            for batched_factor, standalone_factor in zip(originals, standalone):
                self.assertTrue(torch.equal(batched_factor[row:row + 1], standalone_factor))

    def test_rank_deficiency_and_zero_input(self):
        column = torch.arange(1, 13, dtype=torch.float64).view(12, 1)
        key = torch.tensor([[1., 3., 2., 2.]], dtype=torch.float64)
        matrix = column @ key
        keys = torch.stack((matrix, torch.zeros_like(matrix)))
        left, weighted_right = factorize_cpu(keys, rank=4)
        torch.testing.assert_close(left @ weighted_right, keys.float(), atol=1e-5, rtol=1e-6)
        self.assertEqual(torch.count_nonzero(left[0, :, 1:]).item(), 0)
        self.assertEqual(torch.count_nonzero(weighted_right[0, 1:]).item(), 0)
        self.assertEqual(torch.count_nonzero(left[1]).item(), 0)
        self.assertEqual(torch.count_nonzero(weighted_right[1]).item(), 0)


if __name__ == "__main__":
    unittest.main()
