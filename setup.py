from pathlib import Path
import os
import subprocess

from setuptools import Extension, find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
import torch


ROOT = Path(__file__).resolve().parent
CUTLASS = ROOT / "third_party" / "cutlass"
if not (CUTLASS / "include" / "cutlass" / "cutlass.h").is_file():
    raise RuntimeError(
        "CUTLASS is missing. Run: git submodule update --init"
    )

FREEKV_DEPENDENCIES = (
    ROOT / "third_party" / "freekv_cutlass" / "include" / "cutlass" / "cutlass.h",
    ROOT / "third_party" / "flashinfer" / "include" / "flashinfer" / "utils.cuh",
    ROOT / "third_party" / "pybind11" / "include" / "pybind11" / "pybind11.h",
    ROOT / "third_party" / "raft" / "cpp" / "include" / "raft" / "core" / "device_mdspan.hpp",
)
if not all(path.is_file() for path in FREEKV_DEPENDENCIES):
    raise RuntimeError(
        "FreeKV dependencies are missing. Run: git submodule update --init"
    )

flashinfer_utils = FREEKV_DEPENDENCIES[1].read_text(encoding="utf-8")
flashinfer_handler = (
    ROOT
    / "third_party"
    / "flashinfer"
    / "include"
    / "flashinfer"
    / "attention"
    / "handler.cuh"
).read_text(encoding="utf-8")
raft_vectorized = (
    ROOT
    / "third_party"
    / "raft"
    / "cpp"
    / "include"
    / "raft"
    / "util"
    / "vectorized.cuh"
).read_text(encoding="utf-8")
raft_fetch_rapids = (
    ROOT
    / "third_party"
    / "raft"
    / "cpp"
    / "template"
    / "cmake"
    / "thirdparty"
    / "fetch_rapids.cmake"
).read_text(encoding="utf-8")
raft_get_rmm = (
    ROOT
    / "third_party"
    / "raft"
    / "cpp"
    / "cmake"
    / "thirdparty"
    / "get_rmm.cmake"
).read_text(encoding="utf-8")
raft_get_cccl = (
    ROOT
    / "third_party"
    / "raft"
    / "cpp"
    / "cmake"
    / "thirdparty"
    / "get_cccl.cmake"
).read_text(encoding="utf-8")
raft_rapids_config = (
    ROOT / "third_party" / "raft" / "rapids_config.cmake"
).read_text(encoding="utf-8")
raft_pinned_versions_path = (
    ROOT
    / "third_party"
    / "raft"
    / "cpp"
    / "cmake"
    / "thirdparty"
    / "pinned_versions.json"
)
raft_pinned_versions = (
    raft_pinned_versions_path.read_text(encoding="utf-8")
    if raft_pinned_versions_path.is_file()
    else ""
)
if (
    "group_size == 7" not in flashinfer_utils
    or "max_kv_len = 0" not in flashinfer_handler
    or "IOType<__nv_bfloat16, 8>" not in raft_vectorized
    or "69f5222465ec3c8c54f107fcf8750f040034e156" not in raft_fetch_rapids
    or "c98d14a13dfd1952e115979c095f6794" not in raft_fetch_rapids
    or "rmm_rapids_bootstrap" not in raft_get_rmm
    or "RAPIDS_VERSION_MAJOR_MINOR" not in raft_get_rmm
    or "RAFT_RAPIDS_BOOTSTRAP" not in raft_rapids_config
    or "69f5222465ec3c8c54f107fcf8750f040034e156" not in raft_rapids_config
    or "rapids_cpm_package_override" not in raft_get_cccl
    or "36f379f29660761fe033a1306ca9dab6a88cb65c" not in raft_pinned_versions
    or "e14a2291301ce9c8ef76b2b2404eb02336584724" not in raft_pinned_versions
    or "f5e54359df4c26b6230fc61d38aa294581393084" not in raft_pinned_versions
    or "7e635fca68d014934b4af8a1cf874f63989352b7" not in raft_pinned_versions
    or "fc9ebc645b63f3a6bc80aaefde5c063fb72110d6" not in raft_pinned_versions
):
    raise RuntimeError(
        "FreeKV dependency patches are missing. Run: "
        "bash scripts/prepare_freekv_dependencies.sh"
    )


class CMakeExtension(Extension):
    def __init__(self, name: str, source_dir: Path):
        super().__init__(name, sources=[])
        self.source_dir = source_dir.resolve()


class CombinedBuildExtension(BuildExtension):
    def build_extension(self, extension):
        if not isinstance(extension, CMakeExtension):
            return super().build_extension(extension)
        output_dir = Path(self.get_ext_fullpath(extension.name)).parent.resolve()
        # Keep the CMake/Ninja tree stable across editable installs.  RAFT and
        # its pinned dependencies use the CMake binary directory as their CPM
        # cache, so setuptools' disposable ``build_temp`` otherwise forces a
        # full dependency download and CUDA rebuild on every kernel edit.
        configured_build_dir = os.environ.get("STRIDEKV_CMAKE_BUILD_DIR")
        build_dir = (
            Path(configured_build_dir).expanduser().resolve()
            if configured_build_dir
            else ROOT / "build" / extension.name
        )
        build_dir.mkdir(parents=True, exist_ok=True)
        cmake_args = [
            f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={output_dir}",
            f"-DCMAKE_BUILD_TYPE={os.environ.get('CMAKE_BUILD_TYPE', 'Release')}",
            "-DBUILD_SHARED_LIBS=ON",
            "-GNinja",
        ]
        if CUDA_HOME:
            cuda_home = Path(CUDA_HOME).resolve()
            cuda_compiler = cuda_home / "bin" / "nvcc"
            cmake_args.extend(
                (
                    f"-DCUDAToolkit_ROOT={cuda_home}",
                    f"-DCUDA_TOOLKIT_ROOT_DIR={cuda_home}",
                )
            )
            if cuda_compiler.is_file():
                cmake_args.append(f"-DCMAKE_CUDA_COMPILER={cuda_compiler}")
        torch_arches = os.environ.get("TORCH_CUDA_ARCH_LIST")
        if torch_arches:
            cmake_arches = []
            for arch in torch_arches.replace(" ", ";").split(";"):
                arch = arch.strip().removesuffix("+PTX")
                if arch:
                    cmake_arches.append(arch.replace(".", ""))
            cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={';'.join(cmake_arches)}")
        # PyTorch's CUDA CMake config still requests the legacy nvToolsExt
        # library. CUDA 12 installations and pip environments commonly place
        # it in ``lib`` or ``site-packages/nvidia/nvtx/lib`` instead of a
        # linker-default ``lib64`` directory. Pass the exact library to CMake
        # so clean editable builds do not depend on a machine-local symlink.
        nvtools_override = os.environ.get("LIBNVTOOLSEXT")
        nvtools_candidates = []
        if nvtools_override:
            nvtools_candidates.append(Path(nvtools_override))
        if CUDA_HOME:
            cuda_home = Path(CUDA_HOME)
            nvtools_candidates.extend(
                (
                    cuda_home / "lib64" / "libnvToolsExt.so",
                    cuda_home / "lib64" / "libnvToolsExt.so.1",
                    cuda_home / "lib" / "libnvToolsExt.so",
                    cuda_home / "lib" / "libnvToolsExt.so.1",
                    cuda_home / "lib" / "libnvToolsExt.so.1.0.0",
                )
            )
        site_packages = Path(torch.__file__).resolve().parent.parent
        nvtools_candidates.extend(
            (
                site_packages / "nvidia" / "nvtx" / "lib" / "libnvToolsExt.so",
                site_packages / "nvidia" / "nvtx" / "lib" / "libnvToolsExt.so.1",
            )
        )
        nvtools_library = next(
            (path.resolve() for path in nvtools_candidates if path.is_file()),
            None,
        )
        if nvtools_library is not None:
            cmake_args.append(f"-DLIBNVTOOLSEXT={nvtools_library}")
        subprocess.check_call(
            ["cmake", str(extension.source_dir), *cmake_args], cwd=build_dir
        )
        build_args = ["cmake", "--build", ".", "--target", extension.name]
        if os.environ.get("MAX_JOBS"):
            build_args.extend(("--parallel", os.environ["MAX_JOBS"]))
        subprocess.check_call(build_args, cwd=build_dir)


setup(
    name="stridekv",
    version="0.1.0",
    description="StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache",
    url="https://github.com/iPPLab/StrideKV",
    license="Apache-2.0",
    python_requires=">=3.10",
    packages=find_packages(),
    package_data={"data.ruler": ["synthetic.yaml"]},
    ext_modules=[
        CUDAExtension(
            name="kernels.shadowkv",
            sources=[
                "kernels/main.cu",
                "kernels/rope.cu",
                "kernels/rope_new.cu",
                "kernels/gather_copy.cu",
                "kernels/batch_gather_gemm.cu",
                "kernels/batch_gemm_softmax.cu",
            ],
            include_dirs=[
                str(CUTLASS / "include"),
                str(CUTLASS / "examples" / "common"),
                str(CUTLASS / "tools" / "util" / "include"),
                str(ROOT / "kernels"),
            ],
            extra_compile_args={
                "cxx": ["-std=c++17"],
                "nvcc": ["-std=c++17", "--expt-relaxed-constexpr"],
            },
        ),
        CMakeExtension("freekv_cpp", ROOT / "freekv_cpp"),
    ],
    cmdclass={"build_ext": CombinedBuildExtension},
)
