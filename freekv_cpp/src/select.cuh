#pragma once
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <raft/matrix/detail/select_k-inl.cuh>

#include "pytorch_extension_utils.h"

using namespace raft::matrix::detail::select::radix::impl;

namespace freekv_deterministic {

constexpr int kBlockThreads = 256;
constexpr int kMaxTopK = 256;

__device__ __forceinline__ uint16_t ordered_bf16_bits(c10::BFloat16 value) {
  uint16_t bits = value.x;
  // torch.argsort treats +0 and -0 as equal, with stable input order.
  if ((bits & 0x7fffU) == 0) bits = 0;
  return (bits & 0x8000U) ? static_cast<uint16_t>(~bits)
                          : static_cast<uint16_t>(bits ^ 0x8000U);
}

template <int ItemsPerThread>
__global__ void DeterministicSelectTopkBf16Kernel(
    const c10::BFloat16 *__restrict__ scores,
    int32_t *__restrict__ out_inds,
    int32_t *__restrict__ incache,
    int32_t *__restrict__ pos_ids,
    int32_t *__restrict__ recall_ids,
    int len,
    int cap,
    int topk,
    int ns,
    int nw) {
  using BlockSort = cub::BlockRadixSort<uint32_t, kBlockThreads, ItemsPerThread>;
  __shared__ typename BlockSort::TempStorage sort_storage;
  __shared__ int32_t selected[kMaxTopK];
  __shared__ int32_t missing[kMaxTopK];
  __shared__ int32_t eviction_slots[kMaxTopK];
  __shared__ uint32_t eviction_keys[kMaxTopK];

  const int row = blockIdx.x;
  const int candidate_count = len + 1 - ns - nw;
  const int row_score_offset = row * len;
  const int row_map_offset = row * (len + 1);
  const int row_slot_offset = row * cap;
  const int row_eids_offset = row * cap;
  const int row_rids_offset = row * (topk + 1);

  uint32_t keys[ItemsPerThread];
#pragma unroll
  for (int item = 0; item < ItemsPerThread; ++item) {
    const int candidate = threadIdx.x * ItemsPerThread + item;
    if (candidate < candidate_count) {
      const int logical_page = ns + candidate;
      const uint32_t score_key = ordered_bf16_bits(
          scores[row_score_offset + logical_page]);
      // Larger scores win; exact ties preserve the lower logical index.
      keys[item] = (score_key << 16) |
                   static_cast<uint32_t>(0xffffU - candidate);
    } else {
      // Every finite BF16 score has an ordered key above zero.
      keys[item] = 0;
    }
  }

  BlockSort(sort_storage).SortDescending(keys);

#pragma unroll
  for (int item = 0; item < ItemsPerThread; ++item) {
    const int rank = threadIdx.x * ItemsPerThread + item;
    if (rank < topk) {
      const int candidate = 0xffff - static_cast<int>(keys[item] & 0xffffU);
      selected[rank] = ns + candidate;
    }
  }
  __syncthreads();

  if (threadIdx.x != 0) return;

  for (int index = 0; index < cap; ++index)
    out_inds[row_eids_offset + index] = -1;
  for (int index = 0; index <= topk; ++index)
    recall_ids[row_rids_offset + index] = 0;

  for (int index = 0; index < ns; ++index) {
    out_inds[row_eids_offset + index] = incache[row_map_offset + index];
  }

  int n_resident = 0;
  int n_missing = 0;
  for (int rank = 0; rank < topk; ++rank) {
    const int logical_page = selected[rank];
    const int pool_page = incache[row_map_offset + logical_page];
    if (pool_page != -1) {
      out_inds[row_eids_offset + ns + n_resident] = pool_page;
      ++n_resident;
    } else {
      missing[n_missing++] = logical_page;
    }
  }

  // Stable ascending score order over the resident middle slots determines
  // which physical pages are reused for missing selected pages. The middle
  // region is small (normally 32 or 64 entries), so insertion sort in one
  // thread is cheaper than launching another device-wide sort.
  const int middle_count = cap - ns - nw;
  for (int index = 0; index < middle_count; ++index) {
    const int slot = ns + index;
    const int logical_page = pos_ids[row_slot_offset + slot];
    const uint32_t score_key = ordered_bf16_bits(
        scores[row_score_offset + logical_page]);
    const uint32_t key = (score_key << 16) | static_cast<uint32_t>(index);
    int insertion = index;
    while (insertion > 0 && key < eviction_keys[insertion - 1]) {
      eviction_keys[insertion] = eviction_keys[insertion - 1];
      eviction_slots[insertion] = eviction_slots[insertion - 1];
      --insertion;
    }
    eviction_keys[insertion] = key;
    eviction_slots[insertion] = slot;
  }

  recall_ids[row_rids_offset] = n_missing;
  for (int recall = 0; recall < n_missing; ++recall) {
    const int logical_page = missing[recall];
    const int slot = eviction_slots[recall];
    const int old_logical_page = pos_ids[row_slot_offset + slot];
    const int pool_page = incache[row_map_offset + old_logical_page];

    incache[row_map_offset + old_logical_page] = -1;
    incache[row_map_offset + logical_page] = pool_page;
    pos_ids[row_slot_offset + slot] = logical_page;
    out_inds[row_eids_offset + ns + n_resident + recall] = pool_page;
    recall_ids[row_rids_offset + 1 + recall] = logical_page;
  }

  for (int index = 0; index < nw; ++index) {
    const int logical_page = len + 1 - nw + index;
    out_inds[row_eids_offset + ns + topk + index] =
        incache[row_map_offset + logical_page];
  }
}

template <int ItemsPerThread>
void launch_deterministic_select_topk_bf16(
    const c10::BFloat16 *scores,
    int32_t *out_inds,
    int32_t *incache,
    int32_t *pos_ids,
    int32_t *recall_ids,
    int rows,
    int len,
    int cap,
    int topk,
    int ns,
    int nw,
    cudaStream_t stream) {
  DeterministicSelectTopkBf16Kernel<ItemsPerThread>
      <<<rows, kBlockThreads, 0, stream>>>(
          scores, out_inds, incache, pos_ids, recall_ids,
          len, cap, topk, ns, nw);
}

}  // namespace freekv_deterministic

template <typename T, typename IdxT, int BitsPerPass, int BlockSize>
__device__ inline void radix_topk_one_block_kernel_helper(
    const T *in, const IdxT *in_idx, const IdxT len, const IdxT k, T *out,
    IdxT *out_idx, const bool select_min, char *bufs, Counter<T, IdxT> &counter,
    IdxT *histogram) {

  if (threadIdx.x == 0) {
    counter.k = k;
    counter.len = len;
    counter.previous_len = len;
    counter.kth_value_bits = 0;
    counter.out_cnt = 0;
    counter.out_back_cnt = 0;
  }
  __syncthreads();

  const size_t batch_id = blockIdx.x; // size_t to avoid multiplication overflow
  const IdxT buf_len = calc_buf_len<T, IdxT, unsigned>(len);
  bufs += batch_id * buf_len * 2 * (sizeof(T) + sizeof(IdxT));

  constexpr int num_passes = calc_num_passes<T, BitsPerPass>();
  for (int pass = 0; pass < num_passes; ++pass) {
    const T *in_buf;
    const IdxT *in_idx_buf;
    T *out_buf;
    IdxT *out_idx_buf;
    set_buf_pointers(in, in_idx, bufs, buf_len, pass, in_buf, in_idx_buf,
                     out_buf, out_idx_buf);

    const IdxT current_len = counter.len;
    const IdxT current_k = counter.k;
    IdxT previous_len = counter.previous_len;
    if (previous_len > buf_len) {
      in_buf = in;
      in_idx_buf = in_idx;
      previous_len = len;
    }
    if (current_len > buf_len) {
      // so "out_buf==nullptr" denotes skipping writing buffer in current pass
      out_buf = nullptr;
      out_idx_buf = nullptr;
    }

    filter_and_histogram_for_one_block<T, IdxT, BitsPerPass>(
        in_buf, in_idx_buf, out_buf, out_idx_buf, out, out_idx, previous_len,
        &counter, histogram, select_min, pass);
    __syncthreads();

    scan<IdxT, BitsPerPass, BlockSize>(histogram);
    __syncthreads();

    choose_bucket<T, IdxT, BitsPerPass>(&counter, histogram, current_k, pass);
    if (threadIdx.x == 0) {
      counter.previous_len = current_len;
    }
    __syncthreads();

    if (counter.len == counter.k || pass == num_passes - 1) {
      last_filter<T, IdxT, BitsPerPass>(
          out_buf ? out_buf : in, out_buf ? out_idx_buf : in_idx, out, out_idx,
          out_buf ? current_len : len, k, &counter, select_min, pass);
      break;
    }
  }
}

template <typename T, typename IdxT, int BitsPerPass, int BlockSize>
RAFT_KERNEL SelectTopkKernel(const T *in,      // [bsz, len]
                             T *out,           // [bsz, k]
                             IdxT *out_idx,    // [bsz, k + ns + nw]
                             T *new_in,        // [bsz, cap]
                             int32_t *incache, // [bsz, len + 1], cc2gp
                             IdxT *pos_ids,    // [bsz, cap], gc2cc
                             IdxT *recall_ids, // [bsz, k + 1]
                             char *bufs, const IdxT len, const IdxT cap,
                             const IdxT k, const IdxT ns, const IdxT nw,
                             const bool select_min) {
  constexpr int num_buckets = calc_num_buckets<BitsPerPass>();
  __shared__ Counter<T, IdxT> counter;
  __shared__ IdxT histogram[num_buckets];

  const size_t batch_id = blockIdx.x;
  in += batch_id * len;
  out += batch_id * k;
  out_idx += batch_id * (k + ns + nw);

  new_in += batch_id * cap;
  incache += batch_id * (len + 1);
  pos_ids += batch_id * cap;
  recall_ids += batch_id * (k + 1);

  radix_topk_one_block_kernel_helper<T, IdxT, BitsPerPass, BlockSize>(
      in + ns, nullptr, (len + 1 - ns - nw), k, out, out_idx + ns, select_min,
      bufs, counter, histogram);
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 0; i < ns; ++i)
      out_idx[i] = incache[i];
    for (int i = 0; i < nw; ++i)
      out_idx[ns + k + i] = incache[(len + 1) - nw + i];
    int n_recalls = 0;
    int n_incache = 0;
    for (int i = 0; i < k; ++i) {
      auto cpu_cache_pid = out_idx[ns + i] + ns;
      auto gpu_pool_pid = incache[cpu_cache_pid];
      if (gpu_pool_pid == -1) {
        recall_ids[++n_recalls] = cpu_cache_pid;
      } else {
        out_idx[ns + n_incache++] = gpu_pool_pid;
      }
    }
    recall_ids[0] = n_recalls;
  }
  __syncthreads();
  int n_recalls = recall_ids[0];
  int n_incache = k - n_recalls;
  if (n_recalls == 0)
    return;
  // new_in[i]: score of gpu cache page i
  for (int i = threadIdx.x; i < cap; i += blockDim.x) {
    new_in[i] = in[pos_ids[i]];
  }
  __syncthreads();
  // get top-n_recalls smallest scores of gpu cache pages
  // store index in out_idx[ns+n_incache:]
  radix_topk_one_block_kernel_helper<T, IdxT, BitsPerPass, BlockSize>(
      new_in + ns, nullptr, cap - ns - nw, n_recalls, out,
      out_idx + ns + n_incache, !select_min, bufs, counter, histogram);
  __syncthreads();
  // evict n_recall pages with smallest scores (out_idx[ns+n_incache]->)
  for (int i = threadIdx.x; i < n_recalls; i += blockDim.x) {
    auto gpu_cache_pid = out_idx[ns + n_incache + i] + ns;
    auto old_cpu_cache_pid = pos_ids[gpu_cache_pid];
    auto gpu_pool_pid = incache[old_cpu_cache_pid];
    auto new_cpu_cache_pid = recall_ids[i + 1];
    pos_ids[gpu_cache_pid] = new_cpu_cache_pid;
    incache[old_cpu_cache_pid] = -1;
    incache[new_cpu_cache_pid] = gpu_pool_pid;
    out_idx[ns + n_incache + i] = gpu_pool_pid;
  }
}

template <typename T, typename IdxT, int BitsPerPass = 8, int BlockSize = 512>
void SelectTopk(const T *in,      // [bsz, len]
                T *out,           // [bsz, k]
                IdxT *out_idx,    // [bsz, k + ns + nw]
                T *new_in,        // [bsz, cap]
                int32_t *incache, // [bsz, len + 1]
                IdxT *pos_ids,    // [bsz, cap]
                IdxT *recall_ids, // [bsz, k + 1]
                char *bufs, int batch_size, IdxT len, IdxT cap, IdxT k, IdxT ns,
                IdxT nw, bool select_min = false,
                cudaStream_t stream = nullptr) {

  int dev, sm_cnt;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev);
  const size_t max_chunk_size = calc_chunk_size<T, IdxT, BlockSize>(
      batch_size, len, sm_cnt,
      SelectTopkKernel<T, IdxT, BitsPerPass, BlockSize>, true);

  for (size_t offset = 0; offset < static_cast<size_t>(batch_size);
       offset += max_chunk_size) {
    int chunk_size = std::min(max_chunk_size, batch_size - offset);
    SelectTopkKernel<T, IdxT, BitsPerPass, BlockSize>
        <<<chunk_size, BlockSize, 0, stream>>>(
            in + offset * len, out + offset * k,
            out_idx + offset * (k + ns + nw), new_in + offset * cap,
            incache + offset * (len + 1), pos_ids + offset * cap,
            recall_ids + offset * (k + 1), bufs, len, cap, k, ns, nw,
            select_min);
  }
}

template <typename T, typename IdxT, int BitsPerPass, int BlockSize>
RAFT_KERNEL PrefillSelectTopkKernel(const T *in,   // [bsz, len]
                                    T *out,        // [bsz, k]
                                    IdxT *out_idx, // [bsz, k + ns + nw = cap]
                                    int32_t *incache,  // [bsz, len + 1]
                                    int32_t *incache1, // [bsz, len + 1]
                                    IdxT *pos_ids,     // [bsz, cap]
                                    char *bufs, const IdxT len, const IdxT cap,
                                    const IdxT k, const IdxT ns, const IdxT nw,
                                    const bool select_min) {
  constexpr int num_buckets = calc_num_buckets<BitsPerPass>();
  __shared__ Counter<T, IdxT> counter;
  __shared__ IdxT histogram[num_buckets];

  const size_t batch_id = blockIdx.x;
  in += batch_id * len;
  out += batch_id * k;
  out_idx += batch_id * (k + ns + nw);

  incache += batch_id * (len + 1);
  incache1 += batch_id * (len + 1);
  pos_ids += batch_id * cap;

  radix_topk_one_block_kernel_helper<T, IdxT, BitsPerPass, BlockSize>(
      in + ns, nullptr, (len + 1 - ns - nw), k, out, out_idx + ns, select_min,
      bufs, counter, histogram);

  __syncthreads();
  for (int i = threadIdx.x; i < cap; i += blockDim.x) {
    auto cpu_cache_pid = pos_ids[i] = (i < ns) ? i
                                      : (i >= ns + k)
                                          ? ((len + 1) - nw + i - (ns + k))
                                          : (out_idx[i] + ns);
    out_idx[i] = incache[cpu_cache_pid] = incache1[cpu_cache_pid];
    incache1[cpu_cache_pid] = -1;
  }
}

template <typename T, typename IdxT, int BitsPerPass = 8, int BlockSize = 512>
void PrefillSelectTopk(const T *in,       // [bsz, len]
                       T *out,            // [bsz, k]
                       IdxT *out_idx,     // [bsz, k + ns + nw = cap]
                       int32_t *incache,  // [bsz, len + 1]
                       int32_t *incache1, // [bsz, len + 1]
                       IdxT *pos_ids,     // [bsz, cap]
                       char *bufs, int batch_size, IdxT len, IdxT cap, IdxT k,
                       IdxT ns, IdxT nw, bool select_min = false,
                       cudaStream_t stream = nullptr) {

  int dev, sm_cnt;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev);
  const size_t max_chunk_size = calc_chunk_size<T, IdxT, BlockSize>(
      batch_size, len, sm_cnt,
      PrefillSelectTopkKernel<T, IdxT, BitsPerPass, BlockSize>, true);

  for (size_t offset = 0; offset < static_cast<size_t>(batch_size);
       offset += max_chunk_size) {
    int chunk_size = std::min(max_chunk_size, batch_size - offset);
    PrefillSelectTopkKernel<T, IdxT, BitsPerPass, BlockSize>
        <<<chunk_size, BlockSize, 0, stream>>>(
            in + offset * len, out + offset * k,
            out_idx + offset * (k + ns + nw), incache + offset * (len + 1),
            incache1 + offset * (len + 1), pos_ids + offset * cap, bufs, len,
            cap, k, ns, nw, select_min);
  }
}
