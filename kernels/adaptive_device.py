"""GPU-only control primitives owned by ShadowKV_CPU_adaptive.

Masks and scores are allocated separately for every layer. A caller may consume
one layer's mask on its speculative stream while computing another layer's
mask. Before reusing the *same* layer, the caller must join that layer's pending
work. Cross-stream consumers must wait for the producer stream/event. These
helpers never perform host scalar reads, synchronization, or batch-wide policy
decisions.
"""

from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path


@lru_cache(maxsize=1)
def load_extension(verbose=False):
    """Load or build this isolated extension on the CUDA host."""
    source = Path(__file__).with_suffix(".cu")
    default_build = Path(__file__).resolve().parents[1] / "build" / "adaptive_device"
    build = Path(os.environ.get(
        "STRIDEKV_ADAPTIVE_DEVICE_BUILD_DIR",
        str(default_build),
    ))
    name = "shadowkv_adaptive_device"
    library = build / (name + ".so")
    manifest = build / "source_manifest.json"
    fingerprint = {
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
        "headers": {
            "map.cuh": hashlib.sha256(source.with_name("map.cuh").read_bytes()).hexdigest(),
        },
        "cuda_flags": ["-std=c++17", "-fmad=false"],
        "cxx_flags": ["-std=c++17"],
    }
    if (library.exists() and manifest.exists() and
            json.loads(manifest.read_text()) == fingerprint):
        spec = importlib.util.spec_from_file_location(name, library)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    from torch.utils.cpp_extension import load
    build.mkdir(parents=True, exist_ok=True)
    module = load(
        name=name,
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        build_directory=str(build),
        extra_cflags=fingerprint["cxx_flags"],
        extra_cuda_cflags=fingerprint["cuda_flags"],
        verbose=verbose,
    )
    manifest.write_text(json.dumps(fingerprint, indent=2) + "\n")
    return module


def blend_selected(selected, cached, mask, invert, out):
    """Write selected rows if ``mask != invert``, otherwise cached rows.

    Inputs selected/cached are int64 [B,KVH,K] and may have positive,
    non-contiguous strides. ``out`` must be contiguous and own independent
    storage. The operation is enqueued on the selected device's current stream.
    """
    if not isinstance(invert, bool):
        raise TypeError("invert must be a bool")
    load_extension().blend_selected(selected, cached, mask, invert, out)
    return out


def reorder_masked(selected, cached, metadata, positions_i32, mask, invert,
                   offsets, cnts):
    """Fuse masked selection, metadata copy, native reorder and int32 positions.

    Mutates cached int64 [B,KVH,K] in place. Active rows follow the original
    SORT_OFFSET algorithm; inactive rows preserve cached order and write
    identity offsets with cnts=K. Metadata records the blended selection before
    reordering, exactly as blend_selected + copy_ + native reorder does.

    Auxiliary outputs must be contiguous. Cached and selected may be ordinary
    positive-stride non-contiguous views; writable tensors must have separate
    storage. Valid cached/selected chunk IDs must satisfy the original native
    kernel's int32 range and uniqueness preconditions. K is a chunk count,
    limited to original-supported 128/256/512/1024, not a token budget.
    """
    if not isinstance(invert, bool):
        raise TypeError("invert must be a bool")
    load_extension().reorder_masked(
        selected, cached, metadata, positions_i32, mask, invert, offsets, cnts)
    return cached


class DeviceCorrection:
    """Asynchronous per-layer cosine masks with identical rules for every B."""

    def __init__(self, num_layers, batch, heads, kv_heads, device):
        import torch

        dimensions = (num_layers, batch, heads, kv_heads)
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
               for value in dimensions):
            raise ValueError("layer, batch and head counts must be positive integers")
        if heads % kv_heads:
            raise ValueError("query head count must be divisible by KV head count")
        requested_device = torch.device(device)
        if requested_device.type != "cuda":
            raise ValueError("DeviceCorrection requires a CUDA device")
        self.num_layers = num_layers
        self.batch = batch
        self.heads = heads
        self.kv_heads = kv_heads
        self.native = load_extension()
        self.mask = [torch.empty((batch, kv_heads), device=requested_device,
                                 dtype=torch.bool) for _ in range(num_layers)]
        self.device = self.mask[0].device
        self.query_mask = [
            torch.empty((batch, kv_heads, heads // kv_heads), device=self.device,
                        dtype=torch.bool) for _ in range(num_layers)
        ]
        self.scores = [torch.empty_like(value, dtype=torch.float32)
                       for value in self.query_mask]

    def __call__(self, layer, query, previous, corr, force=False):
        if (not isinstance(layer, int) or isinstance(layer, bool) or
                not 0 <= layer < self.num_layers):
            raise IndexError("invalid correction layer")
        if not isinstance(force, bool):
            raise TypeError("force must be a bool")
        if tuple(query.shape) != (self.batch, self.heads, 1, 128):
            raise ValueError("query shape differs from the configured [B,QH,1,128]")
        # Host-known initialization and diagnostic controls do not read any
        # device scalar. Forced/first masks are true; scores explicitly NaN.
        initialize = previous is None
        self.native.correction_check_async(
            query, query if initialize else previous,
            self.mask[layer], self.query_mask[layer], self.scores[layer],
            corr, force or initialize,
        )
        return self.mask[layer], self.query_mask[layer]

    def blend_selected(self, selected, cached, mask, invert, out):
        if not isinstance(invert, bool):
            raise TypeError("invert must be a bool")
        self.native.blend_selected(selected, cached, mask, invert, out)
        return out

    def reorder_masked(self, selected, cached, metadata, positions_i32,
                       mask, invert, offsets, cnts):
        if not isinstance(invert, bool):
            raise TypeError("invert must be a bool")
        self.native.reorder_masked(
            selected, cached, metadata, positions_i32, mask, invert, offsets, cnts)
        return cached


if __name__ == "__main__":
    print(load_extension(verbose=True).__file__)
