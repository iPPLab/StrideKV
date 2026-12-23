"""Build an isolated current-stream ShadowKV extension on the CUDA host.

Original CUDA files are NEVER edited. The generated build inputs differ only
in explicit launch-stream arguments. Keep the transformations auditable and
fail if the expected source snippets change.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("main.cu", "rope.cu", "rope_new.cu", "gather_copy.cu",
           "batch_gather_gemm.cu", "batch_gemm_softmax.cu")


def stream_source(name, source):
    if name == "main.cu":
        return source
    source = '#include <ATen/cuda/CUDAContext.h>\n' + source

    def launch(match):
        args = match.group(1).split(",")
        if len(args) == 2:
            args += ["0", "at::cuda::getCurrentCUDAStream()"]
        elif len(args) == 3:
            args += ["at::cuda::getCurrentCUDAStream()"]
        elif len(args) != 4:
            raise ValueError(f"Unrecognized CUDA launch in {name}")
        return "<<<" + ",".join(args) + ">>>"

    source = re.sub(r"<<<([^<>]+)>>>", launch, source)
    replacements = {
        "batch_gather_gemm.cu": (
            ("gemm_op.initialize(arguments, workspace.get())",
             "gemm_op.initialize(arguments, workspace.get(), at::cuda::getCurrentCUDAStream())"),
            ("status = gemm_op();", "status = gemm_op(at::cuda::getCurrentCUDAStream());"),
        ),
        "batch_gemm_softmax.cu": (
            ("CUTLASS_CHECK(batch_gemm_softmax());",
             "CUTLASS_CHECK(batch_gemm_softmax(at::cuda::getCurrentCUDAStream()));"),
        ),
    }
    for old, new in replacements.get(name, ()):
        if source.count(old) != 1:
            raise ValueError(f"Expected exactly one {old!r} in {name}")
        source = source.replace(old, new)
    return source


def identity_copy_source(source):
    """Skip a provable no-op only when every chunk offset is the identity.

The V block pair takes the same uniform branch and leaves its already-zero
signal unchanged. Partial hits and non-identity permutations retain all of the
original copying and handshakes. This transformation is opt-in and isolated.
    """
    key_needle = "#if SORT_OFFSET\n    gather_copy(d_values, d_values, s_data, s_offsets, d_buffer_offset, d_buffer_stride, d_buffer_offset, d_buffer_stride, start, end_cnt[0], start, blockIdx.x);"
    key_check = """    bool identity = start == 0 && end_cnt[0] == MAP_SIZE;
    for (int slot = threadIdx.x; slot < MAP_SIZE; slot += blockDim.x)
        identity = identity && s_offsets[slot] == slot;
    if (__syncthreads_and(identity)) return;

"""
    value_needle = "    signals += bid;"
    value_check = """    bool identity = cnt[0] == MAP_SIZE;
    for (int slot = threadIdx.x; slot < MAP_SIZE; slot += blockDim.x)
        identity = identity && s_offsets[slot] == slot;
    if (__syncthreads_and(identity)) return;

"""
    for needle,check in ((key_needle,key_check),(value_needle,value_check)):
        if source.count(needle)!=1:
            raise ValueError("Identity-copy transform no longer matches the original header")
        source=source.replace(needle,check+needle)
    return source


def load_extension(verbose=False, identity=False):
    build = Path(os.environ.get(
        "STRIDEKV_OBSERVATION_BUILD_DIR",
        str(ROOT / "build" / "shadow_observations"),
    ))
    generated = {name: stream_source(name, (ROOT / "kernels" / name).read_text())
                 for name in SOURCES}
    module_name = "shadowkv_observations"
    if identity:
        build = build.with_name(build.name+"-identity")
        module_name += "_identity"
        generated["copy.cuh"] = identity_copy_source((ROOT/"kernels/copy.cuh").read_text())
    provenance = {
        "original": {name: hashlib.sha256((ROOT / "kernels" / name).read_bytes()).hexdigest()
                     for name in SOURCES},
        "generated": {name: hashlib.sha256(value.encode()).hexdigest()
                      for name, value in generated.items()},
        "headers": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for pattern in ("*.h", "*.cuh") for path in (ROOT / "kernels").glob(pattern)},
    }
    manifest = build / "source_manifest.json"
    library = build / (module_name+".so")
    if manifest.exists() and library.exists() and json.loads(manifest.read_text()) == provenance:
        spec = importlib.util.spec_from_file_location(module_name, library)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    from torch.utils.cpp_extension import load
    build.mkdir(parents=True, exist_ok=True)
    for name, value in generated.items():
        path = build / name
        if not path.exists() or path.read_text() != value:
            path.write_text(value)
    cutlass = ROOT / "third_party" / "cutlass"
    module = load(
        name=module_name, sources=[str(build / name) for name in SOURCES],
        extra_include_paths=[str(ROOT / "kernels"), str(cutlass / "include"),
                             str(cutlass / "examples" / "common"),
                             str(cutlass / "tools" / "util" / "include")],
        extra_cflags=["-std=c++17"],
        extra_cuda_cflags=["-std=c++17", "--expt-relaxed-constexpr"],
        build_directory=str(build), verbose=verbose,
    )
    manifest.write_text(json.dumps(provenance, indent=2) + "\n")
    return module


if __name__ == "__main__":
    print(load_extension(verbose=True).__file__)
