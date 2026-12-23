import unittest

from data.ruler.profiles import get_ruler_profile


class RulerProfileTest(unittest.TestCase):
    def test_profiles_have_distinct_directories_and_templates(self):
        profiles = [
            get_ruler_profile("gradient_llama3"),
            get_ruler_profile("llama31"),
            get_ruler_profile("glm4"),
        ]
        self.assertEqual({profile.output_dir for profile in profiles}, {"llama-3", "llama-3.1", "glm"})
        prompts = [profile.render_prompt("TASK {context}") for profile in profiles]
        self.assertEqual(len(set(prompts)), 3)
        self.assertTrue(all("TASK {context}" in prompt for prompt in prompts))


if __name__ == "__main__":
    unittest.main()
