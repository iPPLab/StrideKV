"""Registered model configurations used by benchmark methods."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    family: str
    dataset_dir: str
    template: str
    aliases: tuple[str, ...]


MODEL_SPECS: Dict[str, ModelSpec] = {
    "qwen2_7b": ModelSpec(
        key="qwen2_7b",
        hf_id="Qwen/Qwen2-7B-Instruct",
        family="qwen2",
        dataset_dir="qwen2-7b",
        template="qwen2",
        aliases=("Qwen2-7B-Instruct",),
    ),
    "qwen25_7b": ModelSpec(
        key="qwen25_7b",
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        family="qwen2",
        dataset_dir="qwen2.5-7b",
        template="qwen2.5",
        aliases=("Qwen2.5-7B-Instruct",),
    ),
    "gradient_llama3": ModelSpec(
        key="gradient_llama3",
        hf_id="gradientai/Llama-3-8B-Instruct-Gradient-1048k",
        family="llama",
        dataset_dir="llama-3",
        template="llama-3-gradient",
        aliases=("Llama-3-8B-Instruct-Gradient-1048k",),
    ),
    "llama31": ModelSpec(
        key="llama31",
        hf_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        family="llama",
        dataset_dir="llama-3.1",
        template="llama-3.1",
        aliases=("Meta-Llama-3.1-8B-Instruct",),
    ),
    "glm4": ModelSpec(
        key="glm4",
        hf_id="THUDM/glm-4-9b-chat-1m",
        family="glm",
        dataset_dir="glm",
        template="glm-4",
        aliases=("glm-4-9b-chat-1m",),
    ),
}


def model_keys() -> Iterable[str]:
    return MODEL_SPECS.keys()


def resolve_model_spec(model: str) -> ModelSpec:
    """Resolve a registry key, Hugging Face id, or local model directory."""
    candidate = model.rstrip("/")
    basename = Path(candidate).name
    normalized = candidate.lower()
    basename_normalized = basename.lower()

    if normalized in MODEL_SPECS:
        return MODEL_SPECS[normalized]

    for spec in MODEL_SPECS.values():
        names = (spec.hf_id, *spec.aliases)
        if normalized in {name.lower() for name in names}:
            return spec
        if basename_normalized in {Path(name).name.lower() for name in names}:
            return spec

    supported = ", ".join(MODEL_SPECS)
    raise ValueError(f"Unsupported model {model!r}. Use one of: {supported}")


def resolve_model_path(model: str, model_path: str | None = None) -> tuple[ModelSpec, str]:
    spec = resolve_model_spec(model)
    candidate = model_path or (model if Path(model).exists() else spec.hf_id)
    candidate_path = Path(candidate).expanduser()
    if candidate_path.exists():
        candidate = str(candidate_path.resolve())
    return spec, candidate
