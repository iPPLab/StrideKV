import unittest

from models.generation import collect_generated_tokens, validate_generation_capacity


class GenerationLimitTests(unittest.TestCase):
    def run_sequence(self, first, following, limit, eos=99):
        consumed = []
        iterator = iter(following)

        def step(token):
            consumed.append(token)
            return next(iterator)

        result = collect_generated_tokens(first, step, lambda token: token == eos, limit)
        return result, consumed

    def test_first_prediction_eos_performs_no_decode(self):
        result, consumed = self.run_sequence(99, [], 4096)
        self.assertEqual(result, ([99], "eos"))
        self.assertEqual(consumed, [])

    def test_limit_one_returns_first_prediction_without_extra_feed(self):
        result, consumed = self.run_sequence(7, [], 1)
        self.assertEqual(result, ([7], "length"))
        self.assertEqual(consumed, [])

    def test_eos_in_the_middle_is_not_consumed(self):
        result, consumed = self.run_sequence(7, [8, 99], 4096)
        self.assertEqual(result, ([7, 8, 99], "eos"))
        self.assertEqual(consumed, [7, 8])

    def test_exact_long_limit_has_no_off_by_one(self):
        result, consumed = self.run_sequence(0, range(1, 4096), 4096, eos=-1)
        self.assertEqual(len(result[0]), 4096)
        self.assertEqual(result[0][-1], 4095)
        self.assertEqual(len(consumed), 4095)
        self.assertEqual(result[1], "length")

    def test_eos_at_limit_is_still_eos(self):
        result, consumed = self.run_sequence(7, [99], 2)
        self.assertEqual(result, ([7, 99], "eos"))
        self.assertEqual(consumed, [7])

    def test_zero_limit_consumes_nothing(self):
        result, consumed = self.run_sequence(7, [], 0)
        self.assertEqual(result, ([], "length"))
        self.assertEqual(consumed, [])

    def test_prompt_plus_output_and_continuation_capacity(self):
        self.assertEqual(validate_generation_capacity(32, 4096, 4128), 4128)
        self.assertEqual(validate_generation_capacity(2, 3, 10, past_tokens=5), 10)
        for args in ((32, 4096, 4127), (0, 1, 10), (1, -1, 10), (1, 1.5, 10)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                validate_generation_capacity(*args)


if __name__ == "__main__":
    unittest.main()
