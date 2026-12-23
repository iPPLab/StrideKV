import unittest

from models.registry import MODEL_SPECS, resolve_model_spec


class ModelRegistryTest(unittest.TestCase):
    def test_model_dataset_mapping(self):
        self.assertEqual(
            {key: spec.dataset_dir for key, spec in MODEL_SPECS.items()},
            {
                "gradient_llama3": "llama-3",
                "llama31": "llama-3.1",
                "glm4": "glm",
                "qwen2_7b": "qwen2-7b",
                "qwen25_7b": "qwen2.5-7b",
            },
        )

    def test_local_directory_basename_resolves(self):
        self.assertEqual(
            resolve_model_spec(
                "/models/Llama-3-8B-Instruct-Gradient-1048k"
            ).key,
            "gradient_llama3",
        )
        self.assertEqual(
            resolve_model_spec("/models/Meta-Llama-3.1-8B-Instruct").key,
            "llama31",
        )
        self.assertEqual(
            resolve_model_spec("/models/glm-4-9b-chat-1m").key,
            "glm4",
        )


if __name__ == "__main__":
    unittest.main()
