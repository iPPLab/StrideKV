// Fused FP32 cosine check for the matched ShadowKV adaptive experiment.
// Isolated extension: the original ShadowKV and FreeKV kernels are untouched.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void observation_cosine_kernel(
    const at::BFloat16* query, const at::BFloat16* previous,
    bool* mask, bool* query_mask, float* scores, int* any,
    int heads, int kv_heads, int group, int64_t q_batch, int64_t q_head,
    int64_t p_batch, int64_t p_head, float corr) {
  __shared__ float norm_q[128], norm_p[128], product[128];
  __shared__ float inv_q, inv_p;
  const int batch = blockIdx.x / kv_heads;
  const int kv = blockIdx.x % kv_heads;
  const int dim = threadIdx.x;
  float total = 0.f;
  for (int g = 0; g < group; ++g) {
    const int head = kv * group + g;
    const float q = static_cast<float>(query[batch*q_batch + head*q_head + dim]);
    const float p = static_cast<float>(previous[batch*p_batch + head*p_head + dim]);
    norm_q[dim] = q*q;
    norm_p[dim] = p*p;
    __syncthreads();
    for (int width = 64; width; width >>= 1) {
      if (dim < width) {
        norm_q[dim] += norm_q[dim+width];
        norm_p[dim] += norm_p[dim+width];
      }
      __syncthreads();
    }
    if (dim == 0) {
      inv_q = 1.f / fmaxf(sqrtf(norm_q[0]), 1e-8f);
      inv_p = 1.f / fmaxf(sqrtf(norm_p[0]), 1e-8f);
    }
    __syncthreads();
    product[dim] = (q*inv_q)*(p*inv_p);
    __syncthreads();
    for (int width = 64; width; width >>= 1) {
      if (dim < width) product[dim] += product[dim+width];
      __syncthreads();
    }
    if (dim == 0) {
      const float score = product[0];
      scores[batch*heads+head] = score;
      query_mask[batch*heads+head] = score < corr;
      total += score;
    }
    __syncthreads();
  }
  if (dim == 0) {
    const bool correct = total / group < corr;
    mask[batch*kv_heads+kv] = correct;
    if (correct) atomicOr(any, 1);
  }
}

bool correction_check(torch::Tensor query, torch::Tensor previous,
    torch::Tensor mask, torch::Tensor query_mask, torch::Tensor scores,
    torch::Tensor flag_device, torch::Tensor flag_host, double corr) {
  TORCH_CHECK(query.is_cuda() && previous.is_cuda(), "queries must be CUDA tensors");
  TORCH_CHECK(query.scalar_type()==at::kBFloat16 && previous.scalar_type()==at::kBFloat16,
              "this matched experiment uses BF16 queries");
  TORCH_CHECK(query.sizes()==previous.sizes() && query.dim()==4 && query.size(2)==1 && query.size(3)==128,
              "expected matching [B,QH,1,128] queries");
  TORCH_CHECK(query.stride(3)==1 && previous.stride(3)==1, "head dimension must be contiguous");
  TORCH_CHECK(mask.is_cuda() && mask.scalar_type()==at::kBool && mask.is_contiguous() &&
              mask.dim()==2 && mask.size(0)==query.size(0), "invalid KV mask");
  const int heads=query.size(1), kv_heads=mask.size(1);
  TORCH_CHECK(kv_heads>0 && heads%kv_heads==0 && corr>=0 && corr<=1, "invalid correction parameters");
  TORCH_CHECK(query_mask.is_cuda() && query_mask.scalar_type()==at::kBool && query_mask.is_contiguous() &&
              query_mask.numel()==query.size(0)*heads, "invalid query mask");
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type()==at::kFloat && scores.is_contiguous() &&
              scores.numel()==query.size(0)*heads, "invalid score buffer");
  TORCH_CHECK(flag_device.is_cuda() && flag_device.scalar_type()==at::kInt && flag_device.numel()==1,
              "invalid device flag");
  TORCH_CHECK(!flag_host.is_cuda() && flag_host.is_pinned() && flag_host.scalar_type()==at::kInt &&
              flag_host.numel()==1, "invalid pinned host flag");
  const cudaStream_t stream=at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(flag_device.data_ptr<int>(),0,sizeof(int),stream));
  observation_cosine_kernel<<<query.size(0)*kv_heads,128,0,stream>>>(
      query.data_ptr<at::BFloat16>(),previous.data_ptr<at::BFloat16>(),
      mask.data_ptr<bool>(),query_mask.data_ptr<bool>(),scores.data_ptr<float>(),flag_device.data_ptr<int>(),
      heads,kv_heads,heads/kv_heads,query.stride(0),query.stride(1),
      previous.stride(0),previous.stride(1),static_cast<float>(corr));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(cudaMemcpyAsync(flag_host.data_ptr<int>(),flag_device.data_ptr<int>(),sizeof(int),
                                cudaMemcpyDeviceToHost,stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return *flag_host.data_ptr<int>()!=0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("correction_check",&correction_check);
}
