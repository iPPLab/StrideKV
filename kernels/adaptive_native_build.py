"""Isolated adaptive refresh extension without CUTLASS cudaMalloc(0).

Only callers explicitly importing this module use it. Original ShadowKV and
observation_build outputs are untouched. Build and import only on the CUDA host.
The batched gather GEMM has zero workspace; assert that invariant instead of
allocating zero bytes. No GEMM arguments, arithmetic, selector, or map sizes
change. Current-stream and optional identity-copy transforms are reused exactly.
"""

from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from kernels.observation_build import ROOT, SOURCES, identity_copy_source, stream_source


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def no_workspace_source(source):
    """Fail closed if upstream allocation or initialization spelling changes."""
    replacements = (
        ("cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);",
         'TORCH_CHECK(workspace_size == 0, "Adaptive kBatched gather GEMM requires zero workspace");'),
        ("gemm_op.initialize(arguments, workspace.get(), at::cuda::getCurrentCUDAStream())",
         "gemm_op.initialize(arguments, nullptr, at::cuda::getCurrentCUDAStream())"),
    )
    if source.count("cutlass::gemm::GemmUniversalMode::kBatched") != 1:
        raise ValueError("Expected exactly one fixed kBatched gather GEMM mode")
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"Expected exactly one adaptive gather GEMM fragment: {old!r}")
        source = source.replace(old, new)
    if "workspace.get()" in source or "device_memory::allocation" in source:
        raise ValueError("Unexpected remaining allocation in adaptive gather GEMM")
    return source


def recipe(identity):
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    generated = {name: stream_source(name, (ROOT / "kernels" / name).read_text())
                 for name in SOURCES}
    generated["batch_gather_gemm.cu"] = no_workspace_source(generated["batch_gather_gemm.cu"])
    if identity:
        generated["copy.cuh"] = identity_copy_source((ROOT / "kernels" / "copy.cuh").read_text())
    cutlass = ROOT / "third_party" / "cutlass"
    cutlass_includes = (cutlass / "include", cutlass / "examples" / "common",
                        cutlass / "tools" / "util" / "include")
    required = (cutlass / "include/cutlass/gemm/kernel/params_universal_base.h",
                cutlass / "include/cutlass/gemm/device/gemm_universal_base.h",
                cutlass / "tools/util/include/cutlass/util/device_memory.h")
    for path in (*cutlass_includes, *required):
        if not path.exists():
            raise FileNotFoundError(f"Missing actual pinned CUTLASS build input: {path}")
    # Hash every file in each actual include tree, including transitive headers.
    # This is intentionally computed on the remote build host, not from gitlinks
    # or a presumed CUTLASS version. Symlinked header payloads are dereferenced.
    cutlass_files = sorted({path for directory in cutlass_includes
                            for path in directory.rglob("*") if path.is_file()})
    local_headers = sorted({path for pattern in ("*.h", "*.cuh", "*.hpp", "*.inl")
                            for path in (ROOT / "kernels").glob(pattern)})
    flags = {"cxx": ["-std=c++17"],
             "cuda": ["-std=c++17", "--expt-relaxed-constexpr"]}
    provenance = {
        "format_version": 1, "identity_copy": identity,
        "workspace_rule": "assert kBatched workspace_size==0, initialize(nullptr), no allocation",
        "original_sources": {name: digest(ROOT / "kernels" / name) for name in SOURCES},
        "original_headers": {str(path.relative_to(ROOT)): digest(path) for path in local_headers},
        "generated": {name: hashlib.sha256(value.encode()).hexdigest()
                      for name, value in generated.items()},
        "transformers": {"kernels/adaptive_native_build.py": digest(__file__),
                         "kernels/observation_build.py": digest(ROOT / "kernels/observation_build.py")},
        "cutlass_include_roots": [str(path.resolve()) for path in cutlass_includes],
        "actual_cutlass_headers": {str(path.relative_to(cutlass)): digest(path) for path in cutlass_files},
        "flags": flags,
        "environment": {"torch": torch.__version__, "torch_cuda": torch.version.cuda,
                        "torch_cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
                        "python": sys.version, "cuda_home": CUDA_HOME,
                        **{name: os.environ.get(name) for name in
                           ("TORCH_CUDA_ARCH_LIST", "CXX", "CC", "CUDACXX")}},
    }
    return generated, provenance, cutlass_includes


@lru_cache(maxsize=2)
def load_extension(verbose=False, identity=True):
    if not isinstance(identity, bool):
        raise TypeError("identity must be a bool")
    build = Path(os.environ.get("STRIDEKV_ADAPTIVE_NATIVE_BUILD_DIR",
                                str(ROOT / "build" / "shadow_adaptive_native")))
    module_name = "shadowkv_adaptive_native"
    if not identity:
        build = build.with_name(build.name + "-no-identity")
        module_name += "_no_identity"
    generated, provenance, cutlass_includes = recipe(identity)
    library = build / (module_name + ".so")
    manifest = build / "source_manifest.json"
    if library.exists() and manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved.get("provenance") == provenance and saved.get("binary_sha256") == digest(library):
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
    module = load(
        name=module_name, sources=[str(build / name) for name in SOURCES],
        extra_include_paths=[str(ROOT / "kernels"), *map(str, cutlass_includes)],
        extra_cflags=provenance["flags"]["cxx"],
        extra_cuda_cflags=provenance["flags"]["cuda"],
        build_directory=str(build), verbose=verbose,
    )
    actual_library = Path(module.__file__)
    payload = {"provenance": provenance, "binary_path": str(actual_library),
               "binary_sha256": digest(actual_library)}
    manifest.write_text(json.dumps(payload, indent=2) + "\n")
    return module


if __name__ == "__main__":
    print(load_extension(verbose=True).__file__)
