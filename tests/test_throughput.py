import unittest

from benchmarks.throughput import dataset_length_for_prompt


class ThroughputDatasetLengthTest(unittest.TestCase):
    def test_profiles_use_canonical_256k_artifact_for_exact_slices(self):
        for prompt_length in (61440, 124928, 249856):
            with self.subTest(prompt_length=prompt_length):
                self.assertEqual(dataset_length_for_prompt(prompt_length), 262144)

    def test_unsupported_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            dataset_length_for_prompt(65536)


if __name__ == "__main__":
    unittest.main()
