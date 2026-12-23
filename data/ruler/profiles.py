"""Model-specific RULER prompt and output profiles."""

from dataclasses import dataclass

from models.registry import ModelSpec, resolve_model_path


@dataclass(frozen=True)
class RulerProfile:
    model: ModelSpec
    tokenizer_path: str

    @property
    def output_dir(self) -> str:
        return self.model.dataset_dir

    def render_prompt(self, task_template: str) -> str:
        if self.model.family == "qwen2":
            return _qwen_prompt(self.model.template, task_template)
        renderers = {
            "gradient_llama3": _gradient_llama3_prompt,
            "llama31": _llama31_prompt,
            "glm4": _glm4_prompt,
        }
        return renderers[self.model.key](task_template)


def _gradient_llama3_prompt(task_template: str) -> str:
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>"
        "You are a helpful assistant<|eot_id|><|start_header_id|>user"
        f"<|end_header_id|>{task_template}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>"
    )


def _llama31_prompt(task_template: str) -> str:
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "You are a helpful assistant.<|eot_id|><|start_header_id|>user"
        f"<|end_header_id|>\n\n{task_template}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def _glm4_prompt(task_template: str) -> str:
    return (
        "[gMASK]sop<|system|>\nYou are a helpful assistant"
        f"<|user|>\n{task_template}<|assistant|>\n"
    )


def _qwen_prompt(template: str, task_template: str) -> str:
    # Pinned Qwen tokenizer's ordinary one-user ChatML rendering. The metadata
    # oracle checks this byte-for-byte against tokenizer.apply_chat_template.
    # Generation consumes this rendered input as raw text (template=None).
    from models.prompt_template import Templates
    if task_template.startswith("<|im_start|>"):
        raise ValueError("Qwen RULER task template is already ChatML-wrapped")
    return Templates[template].format(ctx=task_template)


def get_ruler_profile(model: str, tokenizer_path: str | None = None) -> RulerProfile:
    spec, resolved_path = resolve_model_path(model, tokenizer_path)
    return RulerProfile(spec, resolved_path)
