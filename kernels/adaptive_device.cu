// GPU-resident control primitives for ShadowKV_CPU_adaptive only.
// The cosine arithmetic follows observation_correction.cu, including epsilon,
// reduction order and strict threshold. No host decision or stream sync occurs.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

// Reuse the original mapping and SORT_OFFSET routines without modifying them.
#include "map.cuh"

namespace {

__global__ void adaptive_cosine_kernel(
    const at::BFloat16* query, const at::BFloat16* previous,
    bool* mask, bool* query_mask, float* scores,
    int heads, int kv_heads, int group, int64_t q_batch, int64_t q_head,
    int64_t p_batch, int64_t p_head, float corr, bool force) {
  __shared__ float norm_q[128], norm_p[128], product[128];
  __shared__ float inv_q, inv_p;
  const int batch = blockIdx.x / kv_heads;
  const int kv = blockIdx.x % kv_heads;
  const int dim = threadIdx.x;
  if (force) {
    if (dim == 0) {
      mask[batch*kv_heads+kv] = true;
      for (int g = 0; g < group; ++g) {
        const int head = kv * group + g;
        query_mask[batch*heads+head] = true;
        scores[batch*heads+head] = CUDART_NAN_F;
      }
    }
    return;
  }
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
    mask[batch*kv_heads+kv] = total / group < corr;
  }
}

void check_positive_strides(const torch::Tensor& tensor, const char* name) {
  for (int64_t dimension = 0; dimension < tensor.dim(); ++dimension) {
    TORCH_CHECK(tensor.stride(dimension) > 0,
                name, " must have positive strides (expanded views are unsupported)");
  }
}

void check_mask_output(const torch::Tensor& tensor, const torch::Tensor& query,
                       at::ScalarType dtype, const char* name) {
  TORCH_CHECK(tensor.is_cuda() && tensor.device() == query.device(),
              name, " must be on the query CUDA device");
  TORCH_CHECK(tensor.scalar_type() == dtype && tensor.is_contiguous(),
              name, " has invalid dtype or must be contiguous");
}

void correction_check_async(
    const torch::Tensor& query, const torch::Tensor& previous,
    torch::Tensor mask, torch::Tensor query_mask, torch::Tensor scores,
    double corr, bool force) {
  TORCH_CHECK(query.is_cuda() && previous.is_cuda() &&
              query.device() == previous.device(),
              "queries must be on the same CUDA device");
  TORCH_CHECK(query.scalar_type() == at::kBFloat16 &&
              previous.scalar_type() == at::kBFloat16,
              "adaptive cosine requires BF16 queries");
  TORCH_CHECK(query.dim() == 4 && query.sizes() == previous.sizes() &&
              query.size(0) > 0 && query.size(1) > 0 &&
              query.size(2) == 1 && query.size(3) == 128,
              "expected matching nonempty [B,QH,1,128] queries");
  TORCH_CHECK(query.stride(3) == 1 && previous.stride(3) == 1,
              "query head dimension must be contiguous");
  check_positive_strides(query, "query");
  check_positive_strides(previous, "previous");
  check_mask_output(mask, query, at::kBool, "mask");
  check_mask_output(query_mask, query, at::kBool, "query_mask");
  check_mask_output(scores, query, at::kFloat, "scores");
  TORCH_CHECK(mask.dim() == 2 && mask.size(0) == query.size(0) &&
              mask.size(1) > 0, "mask must have shape [B,KVH]");
  const int64_t heads = query.size(1), kv_heads = mask.size(1);
  TORCH_CHECK(heads % kv_heads == 0 && std::isfinite(corr) &&
              corr >= 0.0 && corr <= 1.0, "invalid correction parameters");
  TORCH_CHECK(query_mask.dim() == 3 &&
              query_mask.size(0) == query.size(0) &&
              query_mask.size(1) == kv_heads &&
              query_mask.size(2) == heads / kv_heads,
              "query_mask must have shape [B,KVH,QH/KVH]");
  TORCH_CHECK(scores.sizes() == query_mask.sizes(),
              "scores must match query_mask shape");
  TORCH_CHECK(!mask.is_alias_of(query_mask),
              "mask and query_mask must have independent storage");
  TORCH_CHECK(heads <= INT32_MAX && kv_heads <= INT32_MAX &&
              query.size(0) * kv_heads <= INT32_MAX,
              "adaptive cosine launch dimensions are too large");

  const c10::cuda::CUDAGuard device_guard(query.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  adaptive_cosine_kernel<<<query.size(0)*kv_heads,128,0,stream>>>(
      query.data_ptr<at::BFloat16>(), previous.data_ptr<at::BFloat16>(),
      mask.data_ptr<bool>(), query_mask.data_ptr<bool>(), scores.data_ptr<float>(),
      static_cast<int>(heads), static_cast<int>(kv_heads),
      static_cast<int>(heads/kv_heads), query.stride(0), query.stride(1),
      previous.stride(0), previous.stride(1), static_cast<float>(corr), force);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void blend_selected_kernel(
    const int64_t* selected, const int64_t* cached, const bool* mask,
    int64_t* output, int64_t count, int64_t heads, int64_t width,
    int64_t s_batch, int64_t s_head, int64_t s_slot,
    int64_t c_batch, int64_t c_head, int64_t c_slot, bool invert) {
  for (int64_t linear = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
       linear < count; linear += static_cast<int64_t>(gridDim.x)*blockDim.x) {
    const int64_t row = linear / width;
    const int64_t slot = linear % width;
    const int64_t batch = row / heads;
    const int64_t head = row % heads;
    const bool use_selected = mask[row] != invert;
    output[linear] = use_selected
        ? selected[batch*s_batch + head*s_head + slot*s_slot]
        : cached[batch*c_batch + head*c_head + slot*c_slot];
  }
}

void blend_selected(
    const torch::Tensor& selected, const torch::Tensor& cached,
    const torch::Tensor& mask, bool invert, torch::Tensor output) {
  TORCH_CHECK(selected.is_cuda() && cached.is_cuda() && mask.is_cuda() &&
              output.is_cuda() && selected.device() == cached.device() &&
              selected.device() == mask.device() &&
              selected.device() == output.device(),
              "blend tensors must be on the same CUDA device");
  TORCH_CHECK(selected.scalar_type() == at::kLong &&
              cached.scalar_type() == at::kLong &&
              output.scalar_type() == at::kLong,
              "selected, cached and output must be int64");
  TORCH_CHECK(selected.dim() == 3 && selected.sizes() == cached.sizes() &&
              selected.sizes() == output.sizes() && selected.size(0) > 0 &&
              selected.size(1) > 0 && selected.size(2) > 0,
              "selected, cached and output must have matching nonempty [B,KVH,K] shapes");
  TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous() &&
              mask.dim() == 2 && mask.size(0) == selected.size(0) &&
              mask.size(1) == selected.size(1),
              "blend mask must be contiguous bool [B,KVH]");
  TORCH_CHECK(output.is_contiguous(), "blend output must be contiguous");
  check_positive_strides(selected, "selected");
  check_positive_strides(cached, "cached");
  TORCH_CHECK(!output.is_alias_of(selected) && !output.is_alias_of(cached) &&
              !output.is_alias_of(mask),
              "blend output must have independent storage from its inputs");
  const c10::cuda::CUDAGuard device_guard(selected.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (selected.numel()+255)/256, 65535));
  blend_selected_kernel<<<blocks,256,0,stream>>>(
      selected.data_ptr<int64_t>(), cached.data_ptr<int64_t>(), mask.data_ptr<bool>(),
      output.data_ptr<int64_t>(), selected.numel(), selected.size(1), selected.size(2),
      selected.stride(0), selected.stride(1), selected.stride(2),
      cached.stride(0), cached.stride(1), cached.stride(2), invert);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MapSize, int LutSize>
__global__ void reorder_masked_kernel(
    const int64_t* selected, int64_t* cached, int64_t* metadata,
    int32_t* positions_i32, const bool* mask, bool invert,
    int32_t* output_offsets, int32_t* counts, int64_t heads,
    int64_t s_batch, int64_t s_head, int64_t s_slot,
    int64_t c_batch, int64_t c_head, int64_t c_slot) {
  __shared__ int map_values[LutSize];
  __shared__ int map_keys[LutSize];
  __shared__ int warp_sums[64];
  __shared__ int offsets[MapSize];
  __shared__ int reordered[MapSize];
  const int64_t row = blockIdx.x;
  const int slot = threadIdx.x;
  const int64_t batch = row / heads;
  const int64_t head = row % heads;
  const int64_t linear = row * MapSize + slot;
  const int64_t cached_address = batch*c_batch + head*c_head + slot*c_slot;

  // This predicate is uniform over the entire block. Inactive groups leave
  // the resident ordering and cache contents intact; no hash or sort runs.
  if (mask[row] == invert) {
    const int64_t position = cached[cached_address];
    metadata[linear] = position;
    positions_i32[linear] = static_cast<int32_t>(position);
    output_offsets[linear] = slot;
    if (slot == 0) counts[row] = MapSize;
    return;
  }

  // Keep precisely the original reorder_keys_and_mixed_offsets sequence:
  // build the old chunk->slot map, compact hits/misses, then SORT_OFFSET.
  const int old_key = static_cast<int>(cached[cached_address]);
  init_map<MapSize, LutSize>(old_key, map_keys, map_values);
  __syncthreads();
  const int64_t selected_position =
      selected[batch*s_batch + head*s_head + slot*s_slot];
  metadata[linear] = selected_position;
  const int new_key = static_cast<int>(selected_position);
  const int value = lookup_map<MapSize, LutSize>(new_key, map_keys, map_values);
  const bool hit = value != EMPTY_KEY;
  const int hit_count = update_keys_and_mixed_offsets<MapSize>(
      hit, new_key, value, reordered, offsets, warp_sums);
#if SORT_OFFSET
  block_sort2<MapSize>(offsets, reordered, hit_count);
#endif
  cached[cached_address] = static_cast<int64_t>(reordered[slot]);
  positions_i32[linear] = reordered[slot];
  output_offsets[linear] = offsets[slot];
  if (slot == 0) counts[row] = hit_count;
}

// Conservative sufficient check for writable strided tensors: each dimension
// occupies storage beyond the entire extent of the preceding dimensions.
// It permits transposes and ordinary gapped slices while rejecting overlap.
void check_writable_layout(const torch::Tensor& tensor) {
  check_positive_strides(tensor, "cached");
  std::array<std::pair<int64_t, int64_t>, 3> dimensions = {{
      {tensor.stride(0), tensor.size(0)},
      {tensor.stride(1), tensor.size(1)},
      {tensor.stride(2), tensor.size(2)},
  }};
  std::sort(dimensions.begin(), dimensions.end());
  int64_t extent = 1;
  for (const auto& dimension : dimensions) {
    if (dimension.second == 1) continue;
    TORCH_CHECK(dimension.first >= extent,
                "cached must have a provably non-overlapping strided layout");
    extent += (dimension.second - 1) * dimension.first;
  }
}

void reorder_masked(
    const torch::Tensor& selected, torch::Tensor cached, torch::Tensor metadata,
    torch::Tensor positions_i32, const torch::Tensor& mask, bool invert,
    torch::Tensor offsets, torch::Tensor cnts) {
  TORCH_CHECK(selected.is_cuda() && selected.scalar_type() == at::kLong &&
              selected.dim() == 3 && selected.size(0) > 0 &&
              selected.size(1) > 0 && selected.size(2) > 0,
              "selected must be nonempty CUDA int64 [B,KVH,K]");
  for (const auto& tensor : {cached, metadata, positions_i32, mask, offsets, cnts}) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == selected.device(),
                "reorder tensors must be on the same CUDA device");
  }
  TORCH_CHECK(cached.scalar_type() == at::kLong &&
              metadata.scalar_type() == at::kLong &&
              positions_i32.scalar_type() == at::kInt &&
              offsets.scalar_type() == at::kInt && cnts.scalar_type() == at::kInt,
              "invalid reorder tensor dtype");
  TORCH_CHECK(cached.sizes() == selected.sizes() &&
              metadata.sizes() == selected.sizes() &&
              positions_i32.sizes() == selected.sizes(),
              "cached, metadata and positions_i32 must match selected shape");
  TORCH_CHECK(metadata.is_contiguous() && positions_i32.is_contiguous() &&
              offsets.is_contiguous() && cnts.is_contiguous(),
              "reorder auxiliary outputs must be contiguous");
  TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous() &&
              mask.dim() == 2 && mask.size(0) == selected.size(0) &&
              mask.size(1) == selected.size(1),
              "reorder mask must be contiguous bool [B,KVH]");
  const int64_t rows = selected.size(0) * selected.size(1);
  TORCH_CHECK(offsets.numel() == selected.numel() && cnts.numel() == rows,
              "reorder offsets/counts have incorrect sizes");
  const int64_t map_size = selected.size(2);
  TORCH_CHECK(map_size == 128 || map_size == 256 ||
              map_size == 512 || map_size == 1024,
              "reorder supports the original native chunk counts 128,256,512,1024");
  TORCH_CHECK(rows <= INT32_MAX, "reorder launch dimensions are too large");
  check_positive_strides(selected, "selected");
  check_writable_layout(cached);
  const std::array<torch::Tensor, 5> writable = {{
      cached, metadata, positions_i32, offsets, cnts}};
  for (size_t index = 0; index < writable.size(); ++index) {
    TORCH_CHECK(!writable[index].is_alias_of(selected) &&
                !writable[index].is_alias_of(mask),
                "reorder outputs must have independent storage from selected/mask");
    for (size_t other = 0; other < index; ++other) {
      TORCH_CHECK(!writable[index].is_alias_of(writable[other]),
                  "reorder writable tensors must have independent storage");
    }
  }
  const c10::cuda::CUDAGuard device_guard(selected.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_ADAPTIVE_REORDER(MAP_SIZE, LUT_SIZE) \
  reorder_masked_kernel<MAP_SIZE, LUT_SIZE><<<rows, MAP_SIZE, 0, stream>>>( \
      selected.data_ptr<int64_t>(), cached.data_ptr<int64_t>(), \
      metadata.data_ptr<int64_t>(), positions_i32.data_ptr<int32_t>(), \
      mask.data_ptr<bool>(), invert, offsets.data_ptr<int32_t>(), cnts.data_ptr<int32_t>(), \
      selected.size(1), selected.stride(0), selected.stride(1), selected.stride(2), \
      cached.stride(0), cached.stride(1), cached.stride(2))
  switch (map_size) {
    case 128: LAUNCH_ADAPTIVE_REORDER(128, 1024); break;
    case 256: LAUNCH_ADAPTIVE_REORDER(256, 1024); break;
    case 512: LAUNCH_ADAPTIVE_REORDER(512, 2048); break;
    case 1024: LAUNCH_ADAPTIVE_REORDER(1024, 4096); break;
  }
#undef LAUNCH_ADAPTIVE_REORDER
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("correction_check_async", &correction_check_async);
  module.def("blend_selected", &blend_selected);
  module.def("reorder_masked", &reorder_masked);
}
