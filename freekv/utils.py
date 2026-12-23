import torch
import torch.nn.functional as F


def stable_topk_indices(
    scores: torch.Tensor, k: int, *, largest: bool = True
) -> torch.Tensor:
    """Return score-ranked indices with lower indices winning exact ties."""
    if k < 0 or k > scores.shape[-1]:
        raise ValueError(f"top-k {k} is outside score width {scores.shape[-1]}")
    return torch.argsort(
        scores.float(), dim=-1, descending=largest, stable=True
    )[..., :k]


def _repeat_kv_blh(states: torch.Tensor, repeats: int) -> torch.Tensor:
    if repeats == 1:
        return states
    batch, pages, heads, dim = states.shape
    return (
        states[:, :, :, None, :]
        .expand(batch, pages, heads, repeats, dim)
        .reshape(batch, pages, heads * repeats, dim)
    )


def quest_per_query_scores(
    query: torch.Tensor,
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    num_query_heads: int,
    num_kv_heads: int,
) -> torch.Tensor:
    """Return Quest scores as ``[batch, query_head, logical_page]``."""
    group_size = num_query_heads // num_kv_heads
    repeated_min = _repeat_kv_blh(minimum, group_size)
    repeated_max = _repeat_kv_blh(maximum, group_size)
    return torch.maximum(query * repeated_min, query * repeated_max).sum(
        dim=-1
    ).transpose(1, 2)


def quest_scores(
    query: torch.Tensor,
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    policy: str,
    num_query_heads: int,
    num_kv_heads: int,
) -> torch.Tensor:
    """Return upstream Quest page scores as ``[batch, kv_head, page]``."""
    group_size = num_query_heads // num_kv_heads
    if policy in {"maxQ", "avgQ"}:
        grouped = query.reshape(
            query.shape[0], 1, num_kv_heads, group_size, query.shape[-1]
        )
        grouped = grouped.max(dim=-2).values if policy == "maxQ" else grouped.mean(dim=-2)
        scores = torch.maximum(grouped * minimum, grouped * maximum).sum(dim=-1)
        return scores.transpose(1, 2)

    scores = quest_per_query_scores(
        query, minimum, maximum, num_query_heads, num_kv_heads
    )
    if policy.endswith("SM"):
        scores = F.softmax(scores, dim=-1)
    scores = scores.reshape(scores.shape[0], num_kv_heads, group_size, scores.shape[-1])
    if policy.startswith("max"):
        return scores.max(dim=-2).values
    return scores.mean(dim=-2)
from enum import Enum


class PosEncodingMode(Enum):
    NONE = 0
    ROPE_LLAMA = 1
    ALIBI = 2


class TensorLayout(Enum):
    NHD = 0
    HND = 1


def expand_5d(x: torch.Tensor, kv_layout: str):
    if not x.ndim in [4, 5]:
        raise ValueError("x must be 4D or 5D")
    if x.ndim == 4:
        # page_size == 1
        if kv_layout == "NHD":
            # expand to 5D on the 3nd last dimension
            return x.unsqueeze(-3)
        elif kv_layout == "HND":
            # expand to 5D on the 2nd last dimension
            return x.unsqueeze(-2)
        else:
            raise KeyError("Invalid kv_layout {}".format(kv_layout))
    return x


def check_pos_encoding_mode(pos_encoding_mode: str):
    if not hasattr(PosEncodingMode, pos_encoding_mode):
        raise KeyError("Invalid pos_encoding_mode {}".format(pos_encoding_mode))


def check_kv_layout(kv_layout: str):
    if not hasattr(TensorLayout, kv_layout):
        raise KeyError("Invalide kv_layout {}".format(kv_layout))


def is_float8(x: torch.Tensor):
    return x.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]


def all_eq(xs):
    xs = iter(xs)
    base = next(xs)
    assert all(x == base for x in xs)
    return base


def cat(*xs, dim=0, **kwargs):
    return torch.cat(xs, dim=dim, **kwargs)
