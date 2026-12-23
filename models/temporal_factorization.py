"""Request-local key factorization for the temporal ShadowKV methods."""

import torch


def factorize_cpu(keys: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the request-local FP64 decomposition entirely on CPU."""
    return _factorize(keys, rank, torch.device("cpu"))


def factorize_hybrid(keys: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Use CUDA for the FP64 Gram matrix and projection, CPU for the eigensolve."""
    if not keys.is_cuda:
        raise ValueError("hybrid factorization requires CUDA key tensors")
    return _factorize(keys, rank, keys.device)


def _factorize(keys, rank, device):
    if keys.ndim != 3 or keys.size(0) == 0 or not keys.is_floating_point():
        raise ValueError("keys must be a nonempty floating [batch, tokens, width] tensor")
    if type(rank) is not int or not 1 <= rank <= min(keys.shape[-2:]):
        raise ValueError("rank must fit the number of key tokens and key width")

    left_factors, weighted_right_factors = [], []
    for row in keys.unbind():
        row = row.to(device=device, dtype=torch.float64, memory_format=torch.contiguous_format)
        # The small right Gram matrix supplies the truncated singular basis.
        gram = (row.T @ row).cpu()
        eigenvalues, eigenvectors = torch.linalg.eigh(gram)
        eigenvalues = eigenvalues[-rank:].flip(0)
        right = eigenvectors[:, -rank:].flip(1).contiguous()

        # Anchor each vector's sign at its largest-magnitude coordinate.
        pivots = right.abs().argmax(dim=0, keepdim=True)
        right.mul_(right.gather(0, pivots).sign())

        tolerance = eigenvalues[0].clamp_min(0) * (max(row.shape) * torch.finfo(row.dtype).eps)
        nonzero = eigenvalues > tolerance
        singular = eigenvalues.clamp_min(0).sqrt().masked_fill_(~nonzero, 0.0)
        denominator = singular.masked_fill(~nonzero, 1.0).to(device)
        left = (row @ right.to(device)).div_(denominator).masked_fill_(~nonzero.to(device), 0.0)
        left_factors.append(left.float())
        weighted_right_factors.append((right.T * singular[:, None]).float())

    return torch.stack(left_factors), torch.stack(weighted_right_factors)
