"""Qwen2 RULER profile formatting and throughput config tests."""

import unittest
from pathlib import Path

from data.ruler.profiles import get_ruler_profile
from models.prompt_template import Templates

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


class QwenRulerProfileTest(unittest.TestCase):
    def test_qwen_uses_own_dataset_and_unmodified_placeholders(self):
        for model_key, model_path, expected_dir, template_key in (
            ("qwen2_7b", "/models/Qwen2-7B-Instruct", "qwen2-7b", "qwen2"),
            ("qwen25_7b", "/models/Qwen2.5-7B-Instruct", "qwen2.5-7b", "qwen2.5"),
        ):
            with self.subTest(model_key=model_key):
                profile = get_ruler_profile(model_key, model_path)
                self.assertEqual(profile.output_dir, expected_dir)
                self.assertEqual(profile.tokenizer_path, model_path)
                prompt = profile.render_prompt("Find {query} in {context}. {question}")
                self.assertEqual(
                    prompt,
                    Templates[template_key].format(ctx="Find {query} in {context}. {question}"),
                )
                self.assertEqual(prompt.count("<|im_start|>system\n"), 1)
                self.assertEqual(prompt.count("<|im_start|>user\n"), 1)
                self.assertEqual(prompt.count("<|im_start|>assistant\n"), 1)
                self.assertNotIn("<|begin_of_text|>", prompt)
                self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))

    def test_reject_duplicate_chatml_wrapper(self):
        profile = get_ruler_profile("qwen2_7b")
        with self.assertRaisesRegex(ValueError, "already ChatML"):
            profile.render_prompt(profile.render_prompt("TASK {context}"))

    @unittest.skipUnless(yaml is not None, "PyYAML is required for throughput config check")
    def test_qwen_throughput_contexts_are_within_128k(self):
        settings = yaml.safe_load((Path(__file__).parents[1] / "configs/throughput.yaml").read_text())
        for key in ("qwen2_7b", "qwen25_7b"):
            self.assertEqual(set(settings[key]), {61440, 124928})
            self.assertTrue(all(value["cpu_batch_size"] == 1 for value in settings[key].values()))


if __name__ == "__main__":
    unittest.main()
