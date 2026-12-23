# Analysis and Characterization Protocols

This document summarizes the controlled experimental protocols corresponding to **Section 3** and **Appendix A** of the StrideKV paper. All measurements use `gradientai/Llama-3-8B-Instruct-Gradient-1048k` in BF16 on an NVIDIA A100 GPU with retrieval budget `2,048`, SVD rank `160`, chunk size `8`, and seed `42` unless noted otherwise.

## 1. Decode-Time Decomposition and Context-Length Scaling (Section 3.1, Figure 2)

- **Modules**: `benchmarks/paper_retrieve_cost.py`, `benchmarks/paper_length_scaling.py`, `benchmarks/observations_nsys.py`, `benchmarks/observation_trace.py`, `benchmarks/nsys_compat.py`
- **Runner**: `scripts/run_retrieve_cost.sh`
- **Protocol**:
  - Profiles unchanged per-step `ShadowKV_CPU` over 50 decoding steps following 8 warmup steps.
  - **Figure 2(a)**: Context length **60K (`61,440` tokens)**, retrieval budget `2,048`, batch sizes $B \in \{8, 16, 32\}$. Decomposes elapsed decode time along the strict dependency-critical path (Nsight Systems CUDA + NVTX timeline graph) into disjoint additive components: KV retrieval (`68.3%`, `76.1%`, `77.1%`) vs. remaining model computation and other overhead. Setting `LENGTH=15360 SOURCE_LENGTH=15104` reproduces the 15K comparison (`61.5%–75.0%`).
  - **Figure 2(b)**: Fixed batch size $B = 8$, retrieval budget `2,048`, context lengths $L \in \{10240, 15360, 30720, 61440\}$. Reports per-step profiled GPU activity (ms/step) for Selection, Loading & maintenance, Attention, and FFN.
  - Each capture pairs an uninstrumented bare run with same-prefill numerical controls and verifies native kernel launch counts.

## 2. Batch-Level Adaptive Correction Frequency (Section 3.2, Figure 1(a), Table 8)

- **Modules**: `benchmarks/batch_composition_sweep.py`, `benchmarks/batch_composition_prefill.py`, `models/shadow_observations.py`
- **Protocol**:
  - Evaluates `ShadowKV_CPU_adaptive` (the paper's `ShadowKV-Adaptive` with query-cosine threshold $\gamma = 0.8$) on 32 QA-2 explanatory requests (`prompt_length=15,360`, `source_length=15,104`, `budget=2,048`) across $B \in \{1, 2, 4, 8, 16, 32\}$.
  - **Adaptive predicate (Appendix A.1)**: For each layer $\ell$, request $i$, step $t$, and KV head $h$ with GQA query group $\mathcal{G}(h)$, correction is triggered when $\frac{1}{|\mathcal{G}(h)|}\sum_{g \in \mathcal{G}(h)} \cos(q_{i,t,\ell,g}, q_{i,t-1,\ell,g}) < \gamma$ evaluated in `float32` (step 0 always initializes).
  - **Compositions**:
    - *Distinct*: partitions the 32 base requests into $32/B$ groups.
    - *Replicated*: forms 32 groups, each containing $B$ copies of one base request.
  - Records correction masks in dedicated instrumented replays (50 post-warmup steps $\times$ 32 layers $\times$ 8 KV heads; 51,200 unique request-level sites and 409,600 unique KV-head sites) and audits zero disagreement between replicated and distinct request masks at every fixed $B$.

## 3. Controlled Matched Batch-Composition Throughput (Section 3.3, Figures 1(b) & 6, Table 10)

- **Modules**: `benchmarks/batch_composition_sweep.py`, `kernels/adaptive_device.cu`, `kernels/adaptive_refresh_graph.py`, `kernels/adaptive_selection_graph.py`
- **Runner / Summarizer / Plotter**: `scripts/run_isolated_composition.py`, `scripts/summarize_isolated_composition.py`, `scripts/plot_isolated_composition.py`
- **Protocol (Appendix A.2)**:
  - Each batch size $B \in \{1, 2, 4, 8, 16, 32\}$ runs in a separate, sequentially launched process with a fresh model load and $B=32$ prefill bank restored into independent physically $B$-sized slots.
  - Within each group, unchanged `ShadowKV_CPU`, `ShadowKV_CPU_adaptive` ($\gamma = 0.8$), and synchronized `ShadowKV_CPU_fixed` ($s = 2$) start from the identical restored state and consume the same immutable reference prefix.
  - Replicated and distinct compositions are interleaved (223 physical groups total; $B = 1$ shares records across both labels), with method order rotated across groups.
  - Each method executes one uninstrumented timing window per group: 8 warmup steps followed by 50 measured decoding steps and a final asynchronous drain.
  - Aggregate throughput is total physical generated tokens divided by total measured wall time; gains are computed relative to the matched `ShadowKV_CPU` baseline at the same batch size and composition.

## 4. Complete FreeKV 60K CUDA Profiling and Overlap Analysis (Section 3.3, Table 1)

- **Modules**: `benchmarks/freekv_overlap_profile.py`, `benchmarks/freekv_overlap_instrument.py`, `benchmarks/freekv_overlap_analyze.py`, `freekv/pinned_pool.py`
- **Protocol**:
  - Profiles the complete native CPU-offloaded `FreeKV_CPU` system (fused CUDA Quest `avgS` scorer, asynchronous `zero_copy` mapped pinned recall, managed CUDA correction gate with $\gamma = 0.8$) on Llama-3-8B-1M at 60K context (`61,440` tokens), `2,048`-token dynamic retrieval budget, and distinct-request batches $B \in \{1, 8, 16, 32\}$ (using `--cpu-pool-allocator exact` for $B \ge 16$).
  - Runs 8 warmup steps followed by 50 measured decode steps without draining pending speculative recalls before the measurement window; final pending speculative jobs are drained separately after the window.
  - Separates three execution passes on identical token traces:
    1. `bare`: uninstrumented timing (median of three runs for latency ms/step).
    2. `counters`: per-layer, per-request, and per-KV-head correction masks and recalled page counts (verifying exact agreement with native gate totals).
    3. `trace`: NVTX-scoped capture under Nsight Systems (`nsys profile --capture-range=cudaProfilerApi --export=sqlite`), analyzed by `benchmarks/freekv_overlap_analyze.py` to quantify speculative recall overlap with model computation (`71.50%` at $B=1$ down to `3.60%` at $B=32$), correction-time KV reselection (`1.62` to `107.71 ms/step`), and dependency-bound exposed waits.

## 5. Selected-Token Retention Across Decoding Steps (Section 3.4, Table 2)

- **Modules**: `benchmarks/retrieval_overlap.py`
- **Runner / Audit / Plotter**: `scripts/run_retrieval_overlap.sh`, `scripts/audit_retrieval_overlap.py`, `scripts/render_retrieval_overlap.py`
- **Protocol**:
  - Runs unchanged per-step `ShadowKV_CPU` on 32 QA-2 explanatory requests (`prompt_length=15,360`, `source_length=15,104`, `budget=2,048`, physical batch size $B = 4$).
  - After 8 initial warmup steps, records `selected_chunk_idx` across 50 anchor steps ($t = 8, \dots, 57$) and lags $\Delta \in \{1, 2, 3, 4\}$ (decoding through step 61).
  - Measures full working-set retention $\rho_{t,\Delta} = |\mathcal{A}_t \cap \mathcal{A}_{t+\Delta}| / |\mathcal{A}_t|$, where $\mathcal{A}_t$ comprises expanded dynamic chunks, resident outlier chunks, local tail tokens, and generated KV slots. Averages within each request before averaging equally across all 32 requests.

## 6. Common-Prefix and Free-Running Prediction Fidelity (Section 3.4, Tables 3 & 9, Appendix A.4)

- **Common-prefix fidelity (Table 3)**:
  - **Modules / Summarizer**: `benchmarks/paper_distribution.py`, `scripts/summarize_paper_distribution.py`
  - Uses the 32 QA-2 explanatory requests at physical batch size $B = 4$, context `15,360`, budget `2,048`, and `58` decoding steps.
  - All policies (per-step reference, fixed $s = 2$, fixed $s = 3$) start from the exact same prefill snapshot and consume the identical reference-generated token prefix while their hidden states and newly generated KV states evolve independently.
  - Excludes positions after the end-of-sequence token and computes request-balanced mean Top-1 agreement, $\mathrm{KL}(p_{\mathrm{ref}} \parallel p_{\mathrm{policy}})$ (in nats), and total variation (TV) distance.
- **Free-running greedy generation and onset of divergence (Table 9)**:
  - **Modules / Summarizer**: `benchmarks/free_running_fidelity.py`, `benchmarks/free_running_protocol.py`, `scripts/summarize_free_running_fidelity.py`
  - Starts from an exact deep copy of each physical $B=4$ prefill KV cache (verifying retired-lane invariance, first-refresh logit equality, and prefill immutability on group 0) and runs both shared-prefix replay and independent free-running greedy decoding (each policy feeding back its own predicted tokens and stopping at its own EOS, up to 58 decode steps) for `ShadowKV_CPU` ($s=1$) and `StrideKV` ($s=2$).
  - Reports shared-prefix vs. free-running token agreement and cumulative diverged requests across decode-step windows `1–10`, `11–20`, `21–40`, and `41–58`, full-sequence exact match (`21/32`), conditional divergence onset distribution, normalized edit distance, and QA-2 task accuracy (`string_match_part`).
