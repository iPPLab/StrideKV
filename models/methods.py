"""Public method registry and validation for StrideKV experiments."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional


class CacheLocation(str, Enum):
    GPU = "gpu"
    CPU = "cpu"


class SelectionPolicy(str, Enum):
    ALWAYS = "always"
    ADAPTIVE = "adaptive"
    STRIDE = "stride"
    LSERVE = "lserve_reuse"
    TOKENSELECT = "tokenselect_reuse"
    REFRESHKV = "refreshkv_query_gate"


@dataclass(frozen=True)
class MethodConfig:
    name: str
    cache_location: CacheLocation
    selection_policy: SelectionPolicy
    s: int = 1
    corr: float = 0.8


_METHODS: Dict[str, MethodConfig] = {
    "fullattention": MethodConfig(
        "FullAttention", CacheLocation.GPU, SelectionPolicy.ALWAYS
    ),
    "freekv_gpu": MethodConfig(
        "FreeKV_GPU", CacheLocation.GPU, SelectionPolicy.ADAPTIVE
    ),
    "freekv_cpu": MethodConfig(
        "FreeKV_CPU", CacheLocation.CPU, SelectionPolicy.ADAPTIVE
    ),
    "shadowkv_gpu": MethodConfig(
        "ShadowKV_GPU", CacheLocation.GPU, SelectionPolicy.ALWAYS
    ),
    "shadowkv_cpu": MethodConfig(
        "ShadowKV_CPU", CacheLocation.CPU, SelectionPolicy.ALWAYS
    ),
    "stridekv": MethodConfig(
        "StrideKV", CacheLocation.CPU, SelectionPolicy.STRIDE
    ),
    "shadowkv_cpu_fixed": MethodConfig(
        "ShadowKV_CPU_fixed", CacheLocation.CPU, SelectionPolicy.STRIDE
    ),
    "shadowkv_cpu_adaptive": MethodConfig(
        "ShadowKV_CPU_adaptive", CacheLocation.CPU, SelectionPolicy.ADAPTIVE
    ),
    "shadowkv_cpu_lserve": MethodConfig(
        "ShadowKV_CPU_Lserve", CacheLocation.CPU, SelectionPolicy.LSERVE, s=4
    ),
    "shadowkv_cpu_tokenselect": MethodConfig(
        "ShadowKV_CPU_TokenSelect", CacheLocation.CPU, SelectionPolicy.TOKENSELECT, corr=0.9
    ),
    "shadowkv_cpu_refreshkv": MethodConfig(
        "ShadowKV_CPU_RefreshKV", CacheLocation.CPU, SelectionPolicy.REFRESHKV, s=5, corr=0.85
    ),
}


def method_names():
    return tuple(config.name for config in _METHODS.values())


def resolve_method(
    name: str,
    *,
    s: Optional[int] = None,
    corr: Optional[float] = None,
) -> MethodConfig:
    """Resolve a public method name and reject parameters it does not own."""
    key = name.strip().lower().replace("-", "_")
    if key not in _METHODS:
        supported = ", ".join(method_names())
        raise ValueError(f"Unknown method {name!r}. Supported methods: {supported}")

    base = _METHODS[key]
    if base.selection_policy in (SelectionPolicy.STRIDE, SelectionPolicy.LSERVE, SelectionPolicy.REFRESHKV):
        stride = base.s if s is None else s
        if type(stride) is not int or stride < 1:
            raise ValueError("Fixed refresh interval s must be >= 1")
    else:
        if s is not None:
            raise ValueError(f"Parameter s is only valid for fixed policies, not {base.name}")
        stride = 1

    if base.selection_policy in (SelectionPolicy.ADAPTIVE, SelectionPolicy.TOKENSELECT, SelectionPolicy.REFRESHKV):
        threshold = base.corr if corr is None else corr
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Adaptive correction threshold corr must be in [0, 1]")
    else:
        if corr is not None:
            raise ValueError(
                f"Parameter corr is only valid for adaptive modes, not {base.name}"
            )
        threshold = base.corr

    return MethodConfig(
        name=base.name,
        cache_location=base.cache_location,
        selection_policy=base.selection_policy,
        s=stride,
        corr=threshold,
    )
