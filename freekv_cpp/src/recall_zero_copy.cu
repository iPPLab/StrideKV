#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/Dispatch.h>

#include "pytorch_extension_utils.h"

template <typename scalar_t>
__global__ void recall_zero_copy_kernel(
    const int32_t* __restrict__ rids,
    const int32_t* __restrict__ eids,
    const int32_t* __restrict__ cpu_c2p,
    const scalar_t* __restrict__ cpu_buffer,
    scalar_t* __restrict__ gpu_buffer,
    const bool* __restrict__ need_recall_groups,
    int64_t batch_size,
    int64_t n_groups,
    int64_t group_size,
    int64_t n_kv_heads,
    int64_t page_size,
    int64_t head_dim,
    int64_t logical_pages,
    int64_t rids_width,
    int64_t eids_width,
    int64_t n_win_pages,
    int64_t cpu_page_stride,
    int64_t cpu_head_stride,
    int64_t gpu_page_stride) {
  const int64_t row = blockIdx.x;
  if (row >= batch_size * n_groups) return;
  // The correction mask uses the same convention as the staged recall path:
  // true means that this group must be recalled with the current query.
  if (need_recall_groups != nullptr && !need_recall_groups[row]) return;
  const int64_t batch = row / n_groups;
  const int64_t group = row % n_groups;
  const int32_t n_recall = rids[row * rids_width];
  if (n_recall <= 0) return;
  const int64_t values_per_page =
      group_size * 2 * page_size * head_dim;
  const int64_t total = static_cast<int64_t>(n_recall) * values_per_page;
  const int64_t eids_end = eids_width - n_win_pages;
  const int64_t worker =
      static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int64_t worker_stride =
      static_cast<int64_t>(gridDim.y) * blockDim.x;
  for (int64_t linear = worker; linear < total; linear += worker_stride) {
    int64_t offset = linear;
    const int64_t dim = offset % head_dim;
    offset /= head_dim;
    const int64_t token = offset % page_size;
    offset /= page_size;
    const int64_t kv = offset % 2;
    offset /= 2;
    const int64_t head_in_group = offset % group_size;
    const int64_t recall_idx = offset / group_size;
    const int32_t logical = rids[row * rids_width + 1 + recall_idx];
    const int32_t cpu_page = cpu_c2p[batch * logical_pages + logical];
    const int32_t gpu_page =
        eids[row * eids_width + eids_end - n_recall + recall_idx];
    const int64_t head = group * group_size + head_in_group;
    const int64_t src = static_cast<int64_t>(cpu_page) * cpu_page_stride +
                        head * cpu_head_stride +
                        kv * page_size * head_dim + token * head_dim + dim;
    const int64_t dst = static_cast<int64_t>(gpu_page) * gpu_page_stride +
                        kv * page_size * n_kv_heads * head_dim +
                        token * n_kv_heads * head_dim + head * head_dim + dim;
    gpu_buffer[dst] = cpu_buffer[src];
  }
}

void recall_zero_copy_async(
    const torch::Tensor &rids_gpu,
    const torch::Tensor &eids_gpu,
    const torch::Tensor &cpu_c2p_gpu,
    const torch::Tensor &cpu_buffer_pinned,
    torch::Tensor kvc_buffer_gpu,
    int64_t n_groups,
    int64_t gs,
    int64_t nw,
    uint64_t stream_handle,
    uint64_t selection_ready_event_handle,
    uint64_t safe_to_overwrite_event_handle,
    uint64_t completion_event_handle1,
    uint64_t completion_event_handle2,
    const torch::Tensor &need_recall_corr) {
  CHECK_INPUT(rids_gpu);
  CHECK_INPUT(eids_gpu);
  CHECK_INPUT(cpu_c2p_gpu);
  CHECK_INPUT(kvc_buffer_gpu);
  CHECK_CONTIGUOUS(cpu_buffer_pinned);
  TORCH_CHECK(cpu_buffer_pinned.device().is_cpu() &&
              cpu_buffer_pinned.is_pinned(),
              "zero-copy recall requires pinned CPU KV storage");
  TORCH_CHECK(rids_gpu.scalar_type() == torch::kInt32 &&
              eids_gpu.scalar_type() == torch::kInt32 &&
              cpu_c2p_gpu.scalar_type() == torch::kInt32,
              "zero-copy recall index tensors must be int32");
  TORCH_CHECK(rids_gpu.dim() == 3 && eids_gpu.dim() == 3 &&
              cpu_c2p_gpu.dim() == 2,
              "zero-copy recall index tensor dimensions are invalid");
  TORCH_CHECK(cpu_buffer_pinned.scalar_type() == kvc_buffer_gpu.scalar_type(),
              "zero-copy recall dtype mismatch");

  void* mapped_cpu_buffer = nullptr;
  cudaError_t error = cudaHostGetDevicePointer(
      &mapped_cpu_buffer, cpu_buffer_pinned.data_ptr(), 0);
  TORCH_CHECK(error == cudaSuccess,
              "cannot map pinned CPU KV storage: ", cudaGetErrorString(error));

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  cudaEvent_t selection_ready =
      reinterpret_cast<cudaEvent_t>(selection_ready_event_handle);
  cudaEvent_t safe_to_overwrite =
      reinterpret_cast<cudaEvent_t>(safe_to_overwrite_event_handle);
  cudaEvent_t completion1 =
      reinterpret_cast<cudaEvent_t>(completion_event_handle1);
  cudaEvent_t completion2 =
      reinterpret_cast<cudaEvent_t>(completion_event_handle2);
  TORCH_CHECK(cudaStreamWaitEvent(stream, selection_ready, 0) == cudaSuccess,
              "zero-copy selector dependency failed");
  TORCH_CHECK(cudaStreamWaitEvent(stream, safe_to_overwrite, 0) == cudaSuccess,
              "zero-copy attention dependency failed");

  const bool* need_recall_groups = nullptr;
  if (need_recall_corr.defined() && need_recall_corr.dim() == 2) {
    TORCH_CHECK(!need_recall_corr.is_cuda() && need_recall_corr.is_contiguous(),
                "zero-copy correction mask must be a contiguous managed CPU tensor");
    TORCH_CHECK(need_recall_corr.scalar_type() == torch::kBool,
                "zero-copy correction mask must be bool");
    TORCH_CHECK(need_recall_corr.size(0) == rids_gpu.size(0) &&
                need_recall_corr.size(1) == n_groups,
                "zero-copy correction mask shape mismatch");
    // alloc_managed_bool() returns a cudaMallocManaged allocation exposed as a
    // CPU tensor. Unified-memory pointers are already valid device pointers;
    // cudaHostGetDevicePointer is for mapped host allocations and rejects them.
    need_recall_groups = need_recall_corr.data_ptr<bool>();
  }

  const int64_t batch_size = rids_gpu.size(0);
  const int64_t page_size = kvc_buffer_gpu.size(2);
  const int64_t n_kv_heads = kvc_buffer_gpu.size(3);
  const int64_t head_dim = kvc_buffer_gpu.size(4);
  // One block per KV-head group leaves most SMs idle for a batch-one decode.
  // Split each group into independent strided blocks so mapped host reads and
  // the HND-to-NHD dispatch expose enough parallelism to the GPU.
  constexpr int64_t blocks_per_group = 8;
  const dim3 grid(batch_size * n_groups, blocks_per_group);
  const dim3 block(256);
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      kvc_buffer_gpu.scalar_type(), "recall_zero_copy", [&] {
        recall_zero_copy_kernel<scalar_t><<<grid, block, 0, stream>>>(
            rids_gpu.data_ptr<int32_t>(), eids_gpu.data_ptr<int32_t>(),
            cpu_c2p_gpu.data_ptr<int32_t>(),
            static_cast<const scalar_t*>(mapped_cpu_buffer),
            kvc_buffer_gpu.data_ptr<scalar_t>(), need_recall_groups,
            batch_size, n_groups, gs, n_kv_heads, page_size, head_dim,
            cpu_c2p_gpu.size(1), rids_gpu.size(2), eids_gpu.size(2), nw,
            cpu_buffer_pinned.stride(0), cpu_buffer_pinned.stride(1),
            kvc_buffer_gpu.stride(0));
      });
  error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess,
              "zero-copy recall kernel failed: ", cudaGetErrorString(error));
  TORCH_CHECK(cudaEventRecord(completion1, stream) == cudaSuccess &&
              cudaEventRecord(completion2, stream) == cudaSuccess,
              "zero-copy completion event record failed");
}
