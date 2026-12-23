"""FreeKV backends migrated from the upstream FreeKV repository.

The optimized CPU-offload backend imports its CUDA extension lazily so that the
reference GPU backend and repository tooling remain usable before compilation.
"""

from .config import FreeKVConfig

__all__ = ["FreeKVConfig"]
