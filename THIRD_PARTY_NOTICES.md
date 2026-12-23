# Third-party notices

StrideKV contains or adapts code from the following projects.

| Project | Use in this repository | License |
|---|---|---|
| [ShadowKV](https://github.com/bytedance/ShadowKV) | Model runtime, CUDA kernels, RULER evaluator, and cache implementation | Apache-2.0 |
| [FreeKV](https://github.com/sjtu-zhao-lab/FreeKV) | GPU accuracy reference, optimized CPU-offload runtime, and CUDA kernels | MIT; see `licenses/FreeKV-MIT.txt` |
| [RULER](https://github.com/NVIDIA/RULER) | Synthetic benchmark generators | Apache-2.0 |
| [LongBench v2](https://github.com/THUDM/LongBench) | Official 0-shot direct prompt template and multiple-choice answer extraction | MIT |
| [MInference](https://github.com/microsoft/MInference) | Optional prefill kernels and patterns | MIT |
| [CUTLASS](https://github.com/NVIDIA/cutlass) | CUDA template library, included as a Git submodule | BSD-3-Clause |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | FreeKV paged-attention templates | Apache-2.0 |
| [RAFT](https://github.com/rapidsai/raft) | FreeKV selection/utility templates | Apache-2.0 |
| [pybind11](https://github.com/pybind/pybind11) | FreeKV native Python bindings | BSD-3-Clause |

The original copyright and license headers are retained in adapted source files.
FreeKV's optimized runtime uses pinned FlashInfer, RAFT, pybind11, and a
separate CUTLASS 3.5 submodule; their upstream license files remain in those
submodules. The FreeKV migration is based on upstream commit
`2c8a7d25c9f3c7c15ce15b2f84cd03f477bd7469`. The LongBench v2 direct 0-shot
prompt and extraction logic are adapted from `THUDM/LongBench` commit
`2e00731f8d0bff23dc4325161044d0ed8af94c1e`.
The repository as a combined work is distributed under Apache-2.0; separately
licensed components remain subject to their respective licenses.
