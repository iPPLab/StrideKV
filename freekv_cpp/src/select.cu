#include "select.cuh"

void select_topk_deterministic_bf16(
    const torch::Tensor &scores,
    torch::Tensor out_inds,
    torch::Tensor incache,
    torch::Tensor pos_ids,
    torch::Tensor recall_ids,
    int64_t topk,
    int64_t n_sink_pages,
    int64_t n_win_pages) {
  CHECK_INPUT(scores);
  CHECK_INPUT(out_inds);
  CHECK_INPUT(incache);
  CHECK_INPUT(pos_ids);
  CHECK_INPUT(recall_ids);
  CHECK_DIM(2, scores);
  CHECK_DIM(2, out_inds);
  CHECK_DIM(2, incache);
  CHECK_DIM(2, pos_ids);
  CHECK_DIM(2, recall_ids);
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16,
              "deterministic selector requires BF16 scores");
  TORCH_CHECK(out_inds.scalar_type() == torch::kInt32 &&
              incache.scalar_type() == torch::kInt32 &&
              pos_ids.scalar_type() == torch::kInt32 &&
              recall_ids.scalar_type() == torch::kInt32,
              "deterministic selector mappings require int32 tensors");

  const int rows = scores.size(0);
  const int len = scores.size(1);
  const int cap = pos_ids.size(1);
  const int candidate_count = len + 1 - n_sink_pages - n_win_pages;
  TORCH_CHECK(rows == out_inds.size(0) && rows == incache.size(0) &&
              rows == pos_ids.size(0) && rows == recall_ids.size(0),
              "deterministic selector row mismatch");
  TORCH_CHECK(incache.size(1) == len + 1,
              "deterministic selector logical map width mismatch");
  TORCH_CHECK(out_inds.size(1) == cap &&
              cap == topk + n_sink_pages + n_win_pages,
              "deterministic selector resident capacity mismatch");
  TORCH_CHECK(recall_ids.size(1) == topk + 1,
              "deterministic selector recall width mismatch");
  TORCH_CHECK(topk > 0 && topk <= freekv_deterministic::kMaxTopK,
              "deterministic selector top-k is outside supported range");
  TORCH_CHECK(candidate_count >= topk && candidate_count <= 8192,
              "deterministic selector candidate count is outside [top-k, 8192]");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto *score_ptr = scores.data_ptr<c10::BFloat16>();
  auto *out_ptr = out_inds.data_ptr<int32_t>();
  auto *incache_ptr = incache.data_ptr<int32_t>();
  auto *pos_ptr = pos_ids.data_ptr<int32_t>();
  auto *recall_ptr = recall_ids.data_ptr<int32_t>();
  if (candidate_count <= 2048) {
    freekv_deterministic::launch_deterministic_select_topk_bf16<8>(
        score_ptr, out_ptr, incache_ptr, pos_ptr, recall_ptr,
        rows, len, cap, topk, n_sink_pages, n_win_pages, stream);
  } else if (candidate_count <= 4096) {
    freekv_deterministic::launch_deterministic_select_topk_bf16<16>(
        score_ptr, out_ptr, incache_ptr, pos_ptr, recall_ptr,
        rows, len, cap, topk, n_sink_pages, n_win_pages, stream);
  } else {
    freekv_deterministic::launch_deterministic_select_topk_bf16<32>(
        score_ptr, out_ptr, incache_ptr, pos_ptr, recall_ptr,
        rows, len, cap, topk, n_sink_pages, n_win_pages, stream);
  }
  cudaError_t error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess,
              "deterministic selector launch failed: ",
              cudaGetErrorString(error));
}

void select_topk(torch::Tensor scores,     // [bsz, len]
                 torch::Tensor out_data,   // [bsz, topk]
                 torch::Tensor out_inds,   // [bsz, topk + ns + nw]
                 torch::Tensor new_in,     // [bsz, cap]
                 torch::Tensor incache,    // [bsz, len + 1]
                 torch::Tensor pos_ids,    // [bsz, cap]
                 torch::Tensor recall_ids, // [bsz, topk + 1]
                 torch::Tensor buf, unsigned int topk,
                 unsigned int n_sink_pages, unsigned int n_win_pages) {

  CHECK_INPUT(scores);
  CHECK_INPUT(out_data);
  CHECK_INPUT(out_inds);
  CHECK_INPUT(new_in);
  CHECK_INPUT(incache);
  CHECK_INPUT(pos_ids);
  CHECK_INPUT(recall_ids);
  CHECK_INPUT(buf);

  CHECK_DIM(2, scores);
  CHECK_DIM(2, out_data);
  CHECK_DIM(2, out_inds);
  CHECK_DIM(2, new_in);
  CHECK_DIM(2, incache);
  CHECK_DIM(2, pos_ids);
  CHECK_DIM(2, recall_ids);

  int batch_size = scores.size(0);
  int len = scores.size(1);
  int cap = pos_ids.size(1);

  CHECK_GE(len, topk);
  CHECK_EQ(topk, out_data.size(1));
  CHECK_EQ(topk + n_sink_pages + n_win_pages, out_inds.size(1));
  CHECK_EQ(topk + 1, recall_ids.size(1));
  CHECK_EQ(cap, new_in.size(1));
  CHECK_EQ(len + 1, incache.size(1));
  CHECK_EQ(batch_size, out_data.size(0));
  CHECK_EQ(batch_size, out_inds.size(0));
  CHECK_EQ(batch_size, new_in.size(0));
  CHECK_EQ(batch_size, incache.size(0));
  CHECK_EQ(batch_size, pos_ids.size(0));
  CHECK_EQ(batch_size, recall_ids.size(0));

  CHECK_EQ(out_inds.scalar_type(), torch::kInt32);
  CHECK_EQ(incache.scalar_type(), torch::kInt32);
  CHECK_EQ(pos_ids.scalar_type(), torch::kInt32);
  CHECK_EQ(recall_ids.scalar_type(), torch::kInt32);

  cudaStream_t curr_stream = at::cuda::getCurrentCUDAStream();

  DISPATCH_PYTORCH_DTYPE_TO_CTYPE(scores.scalar_type(), c_type, [&] {
    SelectTopk<c_type, int32_t>(static_cast<c_type *>(scores.data_ptr()),
                                static_cast<c_type *>(out_data.data_ptr()),
                                static_cast<int32_t *>(out_inds.data_ptr()),
                                static_cast<c_type *>(new_in.data_ptr()),
                                static_cast<int32_t *>(incache.data_ptr()),
                                static_cast<int32_t *>(pos_ids.data_ptr()),
                                static_cast<int32_t *>(recall_ids.data_ptr()),
                                static_cast<char *>(buf.data_ptr()), batch_size,
                                len, cap, topk, n_sink_pages, n_win_pages,
                                /*select_min=*/false, curr_stream);
    return true;
  });
}

void prefill_select_topk(torch::Tensor scores,   // [bsz, len]
                         torch::Tensor out_data, // [bsz, topk]
                         torch::Tensor out_inds, // [bsz, topk + ns + nw = cap]
                         torch::Tensor incache,  // [bsz, len + 1]
                         torch::Tensor incache1, // [bsz, len + 1]
                         torch::Tensor pos_ids,  // [bsz, cap]
                         torch::Tensor buf, unsigned int topk,
                         unsigned int n_sink_pages, unsigned int n_win_pages) {

  CHECK_INPUT(scores);
  CHECK_INPUT(out_data);
  CHECK_INPUT(out_inds);
  CHECK_INPUT(incache);
  CHECK_INPUT(pos_ids);

  CHECK_DIM(2, scores);
  CHECK_DIM(2, out_data);
  CHECK_DIM(2, out_inds);
  CHECK_DIM(2, incache);
  CHECK_DIM(2, pos_ids);

  int batch_size = scores.size(0);
  int len = scores.size(1);
  int cap = pos_ids.size(1);

  CHECK_GE(len, topk);
  CHECK_EQ(topk, out_data.size(1));
  CHECK_EQ(topk + n_sink_pages + n_win_pages, out_inds.size(1));
  CHECK_EQ(cap, topk + n_sink_pages + n_win_pages);
  CHECK_EQ(len + 1, incache.size(1));
  CHECK_EQ(batch_size, out_data.size(0));
  CHECK_EQ(batch_size, out_inds.size(0));
  CHECK_EQ(batch_size, incache.size(0));
  CHECK_EQ(batch_size, pos_ids.size(0));

  CHECK_EQ(out_inds.scalar_type(), torch::kInt32);
  CHECK_EQ(incache.scalar_type(), torch::kInt32);
  CHECK_EQ(pos_ids.scalar_type(), torch::kInt32);

  cudaStream_t curr_stream = at::cuda::getCurrentCUDAStream();

  DISPATCH_PYTORCH_DTYPE_TO_CTYPE(scores.scalar_type(), c_type, [&] {
    PrefillSelectTopk<c_type, int32_t>(
        static_cast<c_type *>(scores.data_ptr()),
        static_cast<c_type *>(out_data.data_ptr()),
        static_cast<int32_t *>(out_inds.data_ptr()),
        static_cast<int32_t *>(incache.data_ptr()),
        static_cast<int32_t *>(incache1.data_ptr()),
        static_cast<int32_t *>(pos_ids.data_ptr()),
        static_cast<char *>(buf.data_ptr()), batch_size, len, cap, topk,
        n_sink_pages, n_win_pages, /*select_min=*/false, curr_stream);
    return true;
  });
}
