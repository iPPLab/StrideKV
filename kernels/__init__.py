"""Compiled CUDA kernels. Build with `pip install -e . --no-build-isolation`."""

# Load PyTorch's shared libraries before importing the extension directly.
import torch as _torch  # noqa: F401
