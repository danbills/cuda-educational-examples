// =============================================================================
// 07_batched_inference.cu — Batching, Peak TFLOPS, and MLP Inference
//
// ── What is batching? ─────────────────────────────────────────────────────────
//
// A linear (fully-connected) layer computes:
//
//     Y  =  X · W  +  b
//
//   X : [batch, in_features]    — the input activations
//   W : [in_features, out_features]  — the learned weight matrix
//   Y : [batch, out_features]   — the output activations
//
// Without batching (batch=1):
//   X is a ROW VECTOR: [1, in].  The GEMM degenerates to a matrix-vector
//   product (GEMV).  The GPU must read all of W (in×out floats) but can
//   only produce out numbers.  Arithmetic intensity = 2·in·out / (in·out·2B)
//   = 1 FLOP/byte — deeply memory-bound, Tensor Cores sit idle.
//
// With batching (batch=N):
//   X is a MATRIX: [N, in].  The GEMM is [N,in]×[in,out] → [N,out].
//   Arithmetic intensity = 2·N·in·out / ((N·in + in·out + N·out)·2B).
//   For large N and square matrices this approaches N/3 FLOP/byte.
//
// Roofline crossover for FP16 on RTX 3070 Ti:
//   Tensor Core peak  ≈  81.5 TFLOPS (dense, without sparsity)
//   Memory bandwidth  ≈   608  GB/s
//   Ridge point       ≈  81.5e12 / 608e9  ≈  134 FLOP/byte
//   For a [N,K]×[K,N] square GEMM: AI = N/3 FLOP/byte (FP16 = 2B/element)
//   → compute-bound when N/3 > 134  →  N > 402
//
//   Below batch≈400: memory-bandwidth bound (DRAM feeds at 608 GB/s)
//   Above batch≈400: compute bound   (Tensor Cores at 81.5 TFLOPS)
//
// ── Inference vs training batching ───────────────────────────────────────────
//
// Training  : large batches (256–4096) required for stable gradient estimates
//             and maximum throughput.  All intermediate activations kept in
//             memory for the backward pass.
//
// Inference : batch=1 for minimum latency (interactive applications).
//             batch=64–512 for maximum throughput (offline scoring).
//             Activations do NOT need to be kept — only two ping-pong buffers.
//
// ── This demo ─────────────────────────────────────────────────────────────────
//   A. Roofline: TFLOPS vs batch size for a single representative GEMM
//   B. Roofline: TFLOPS vs hidden size (square GEMMs)
//   C. Full MLP inference — 12-layer network, batch=4096, FP16 throughout
//      Runs 50 forward passes → total ≈ hundreds of ms
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "cuda_demo_utils.cuh"

// ─────────────────────────────────────────────────────────────────────────────
// Error checking
// ─────────────────────────────────────────────────────────────────────────────
#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t _s = (call);                                            \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "[cuBLAS] %s:%d  status=%d\n",               \
                         __FILE__, __LINE__, (int)_s);                         \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ─────────────────────────────────────────────────────────────────────────────
// Activation + bias kernels (FP16)
//
// Why FP16 for activations?
//   Keeps the data path entirely in 2-byte elements.  A [4096, 4096] FP16
//   activation buffer is 32 MiB; FP32 would be 64 MiB — bandwidth and
//   cache pressure both double for no arithmetic benefit.
//
// We perform bias add + ReLU in a single fused kernel to avoid a second
// round-trip through global memory.  This is exactly what cuDNN / cuBLASLt
// epilogue fusions do automatically for transformer blocks.
// ─────────────────────────────────────────────────────────────────────────────

// Fused ReLU + bias add: y[b,j] = max(0, y[b,j] + bias[j])
// Grid: (ceil(batch*hidden / 256),)  Block: 256 threads (1D)
__global__ void kernel_relu_bias(__half* y, const __half* bias,
                                  int batch, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * hidden) return;
    int col = idx % hidden;                          // which neuron (column)
    float v = __half2float(y[idx]) + __half2float(bias[col]);
    y[idx]  = __float2half(v > 0.0f ? v : 0.0f);   // ReLU
}

// Softmax over the last layer (numerically stable: subtract max first)
// Grid: (batch,)  Block: 1 thread per sample
// (Naïve O(N) per sample — fine for an output layer with N<=4096.)
__global__ void kernel_softmax_fp16(__half* y, int batch, int classes) {
    int b = blockIdx.x;
    if (b >= batch) return;
    __half* row = y + b * classes;

    // Find max for numerical stability (log-sum-exp trick)
    float mx = __half2float(row[0]);
    for (int j = 1; j < classes; j++) {
        float v = __half2float(row[j]);
        if (v > mx) mx = v;
    }
    // Compute sum(exp(x - max))
    float sum = 0.0f;
    for (int j = 0; j < classes; j++) {
        float e = expf(__half2float(row[j]) - mx);
        sum += e;
        row[j] = __float2half(e);          // store exp in-place temporarily
    }
    // Normalise
    float inv_sum = 1.0f / sum;
    for (int j = 0; j < classes; j++)
        row[j] = __float2half(__half2float(row[j]) * inv_sum);
}

// ─────────────────────────────────────────────────────────────────────────────
// gemm_fp16_nn — thin wrapper around cublasGemmEx for FP16 row-major
//
// Computes C = A·B  where:
//   A : [M, K] row-major FP16
//   B : [K, N] row-major FP16
//   C : [M, N] row-major FP16
//
// cuBLAS column-major trick:
//   Row-major C = A·B  ↔  col-major Cᵀ = Bᵀ·Aᵀ
//   Pass B as "A" and A as "B", swap M↔N in the leading-dimension args.
//   This is a zero-cost transpose — it only changes how cuBLAS interprets
//   the strides; no data is moved.
//
// CUBLAS_COMPUTE_32F_FAST_16F:
//   Inputs and outputs are FP16.
//   Accumulation uses FP32 arithmetic internally for stability, then rounds
//   back to FP16 when writing C.  This is the recommended mode for ML
//   inference on Ampere — same throughput as COMPUTE_16F but fewer NaN/Inf
//   surprises when activations are large.
// ─────────────────────────────────────────────────────────────────────────────
static void gemm_fp16_nn(cublasHandle_t handle,
                          const __half* A, const __half* B, __half* C,
                          int M, int K, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,                // cuBLAS: (rows of B, cols of A, inner)
        &alpha,
        B, CUDA_R_16F, N,       // cuBLAS "A" = our B, leading dim = N
        A, CUDA_R_16F, K,       // cuBLAS "B" = our A, leading dim = K
        &beta,
        C, CUDA_R_16F, N,       // C leading dim = N
        CUBLAS_COMPUTE_32F_FAST_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// ═════════════════════════════════════════════════════════════════════════════
// A.  ROOFLINE: TFLOPS vs BATCH SIZE
//
// Fixed GEMM shape: [batch, K=2048] × [K=2048, N=4096]
// This represents the first weight matrix of a 2048→4096 linear layer —
// a typical "expansion" (FFN) found in GPT-2-scale transformer blocks.
//
// We sweep batch from 1 to 16384 and measure achieved TFLOPS.
// Expected shape of the curve:
//   • batch  ≤  ~128: DRAM-bound; roughly proportional to batch (constant GB/s)
//   • batch  ≥  ~512: Tensor Core-bound; flat near peak
// ═════════════════════════════════════════════════════════════════════════════
static void roofline_batch_sweep(cublasHandle_t handle) {
    std::printf("\n[A] Roofline: TFLOPS vs batch size\n");
    std::printf("    GEMM shape: [batch, 2048] x [2048, 4096]  (FP16)\n");
    std::printf("    Ridge point: batch ≈ 402 (compute-bound above this)\n\n");
    std::printf("    %-8s  %-10s  %-12s  %-10s\n",
                "batch", "time(ms)", "TFLOPS", "% of ~81 T");

    const int K = 2048, N = 4096;

    // Allocate weight matrix B once (stays fixed across batch sweep)
    __half *d_W, *d_X, *d_Y;
    CUDA_CHECK(cudaMalloc(&d_W, (size_t)K * N * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_W, 0, (size_t)K * N * sizeof(__half)));

    size_t max_batch = 16384;
    CUDA_CHECK(cudaMalloc(&d_X, max_batch * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Y, max_batch * N * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_X, 0, max_batch * K * sizeof(__half)));

    for (int batch : {1, 8, 32, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}) {
        // Warmup
        gemm_fp16_nn(handle, d_X, d_W, d_Y, batch, K, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        float ms = time_kernel("", [&]{
            gemm_fp16_nn(handle, d_X, d_W, d_Y, batch, K, N);
        }, /*warmup=*/2, /*iters=*/20);

        double flops  = 2.0 * batch * K * N;
        double tflops = flops / (ms * 1e-3) / 1e12;
        // Peak ~81.5 TFLOPS for FP16 dense Tensor Cores on 3070 Ti
        double pct    = tflops / 81.5 * 100.0;
        std::printf("    %-8d  %-10.3f  %-12.2f  %-10.1f%%  %s\n",
                    batch, ms, tflops, pct,
                    batch < 402 ? "<-- memory bound" :
                    batch < 1024 ? "<-- transitioning" : "");
    }

    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_Y));
}

// ═════════════════════════════════════════════════════════════════════════════
// B.  ROOFLINE: TFLOPS vs HIDDEN SIZE (square GEMMs)
//
// For a fixed batch=4096, vary the hidden dimension N.
// This shows that even with a healthy batch, small hidden dims are cache-
// and bandwidth-bound.  Large N (≥ 2048) saturates the Tensor Cores.
// ═════════════════════════════════════════════════════════════════════════════
static void roofline_hidden_sweep(cublasHandle_t handle) {
    std::printf("\n[B] Roofline: TFLOPS vs hidden size  (batch=4096, square GEMM)\n");
    std::printf("    %-8s  %-10s  %-12s  %-10s\n",
                "hidden", "time(ms)", "TFLOPS", "% of ~81 T");

    const int BATCH = 4096;

    for (int N : {128, 256, 512, 1024, 2048, 4096}) {
        size_t elems = (size_t)BATCH * N;
        __half *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_B, (size_t)N * N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_C, elems * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_A, 0, elems * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_B, 0, (size_t)N * N * sizeof(__half)));

        gemm_fp16_nn(handle, d_A, d_B, d_C, BATCH, N, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        float ms = time_kernel("", [&]{
            gemm_fp16_nn(handle, d_A, d_B, d_C, BATCH, N, N);
        }, /*warmup=*/2, /*iters=*/20);

        double tflops = 2.0 * BATCH * N * N / (ms * 1e-3) / 1e12;
        std::printf("    %-8d  %-10.3f  %-12.2f  %.1f%%\n",
                    N, ms, tflops, tflops / 81.5 * 100.0);

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// C.  FULL MLP INFERENCE — 12 layers, batch=4096, FP16 throughout
//
// Architecture:
//   Input     : [batch, 2048]
//   Layer 0   : Linear(2048 → 4096)  +  ReLU
//   Layers 1–10: Linear(4096 → 4096) +  ReLU   (10 hidden layers)
//   Layer 11  : Linear(4096 → 1024)              (logits)
//   Softmax   : in-place over [batch, 1024]
//
// Parameter count:
//   W0: 2048×4096  = 8M params  = 16 MiB FP16
//   W1–W10: 4096×4096 × 10 = 160M params = 320 MiB FP16
//   W11: 4096×1024 = 4M params  = 8 MiB FP16
//   Total: ~172M parameters  ≈  344 MiB  (≈ GPT-2 small scale)
//   Bias per layer: negligible
//
// Memory for activations:
//   Two ping-pong buffers, each [batch=4096, hidden_max=4096] FP16 = 32 MiB each
//   Total activation memory: 64 MiB  (vs 1+ GiB in training which keeps all)
//
// Arithmetic (per forward pass):
//   Layer 0:   2 × 4096 × 2048 × 4096 ≈  68.7 GFLOPS
//   Layers 1–10: 2 × 4096 × 4096 × 4096 × 10 ≈  1374 GFLOPS
//   Layer 11:  2 × 4096 × 4096 × 1024 ≈  34.4 GFLOPS
//   Total: ≈ 1477 GFLOPS ≈ 1.48 TFLOPS per forward pass
//   At 47 TFLOPS achieved: ≈ 31 ms / pass  →  50 passes ≈ 1.5 seconds
//
// This demo times 50 complete forward passes and reports:
//   • Total wall time (hundreds of ms)
//   • Throughput: samples/second
//   • Achieved TFLOPS (GEMM time only)
// ═════════════════════════════════════════════════════════════════════════════

struct MLP {
    static constexpr int IN_DIM    = 2048;
    static constexpr int HIDDEN    = 4096;
    static constexpr int OUT_DIM   = 1024;
    static constexpr int NUM_LAYERS = 12;   // total linear layers

    // Weight matrices (device FP16)
    __half* W[NUM_LAYERS];
    __half* b[NUM_LAYERS];

    // Ping-pong activation buffers — only 2 needed for inference
    // (training would need to keep all layer outputs for backprop)
    __half* act[2];

    int batch;

    void allocate(int batch_size) {
        batch = batch_size;

        // Layer dimensions
        auto w_rows = [](int l) { return l == 0 ? IN_DIM  : HIDDEN; };
        auto w_cols = [](int l) { return l == NUM_LAYERS-1 ? OUT_DIM : HIDDEN; };

        for (int l = 0; l < NUM_LAYERS; l++) {
            size_t w_bytes = (size_t)w_rows(l) * w_cols(l) * sizeof(__half);
            size_t b_bytes = (size_t)w_cols(l) * sizeof(__half);
            CUDA_CHECK(cudaMalloc(&W[l], w_bytes));
            CUDA_CHECK(cudaMalloc(&b[l], b_bytes));
            // Xavier-ish init: fill with small constant (avoids random for reproducibility)
            CUDA_CHECK(cudaMemset(W[l], 0, w_bytes));
            CUDA_CHECK(cudaMemset(b[l], 0, b_bytes));
        }

        // Activation ping-pong: large enough for the widest layer
        size_t act_bytes = (size_t)batch * HIDDEN * sizeof(__half);
        CUDA_CHECK(cudaMalloc(&act[0], act_bytes));
        CUDA_CHECK(cudaMalloc(&act[1], act_bytes));
    }

    void free_all() {
        for (int l = 0; l < NUM_LAYERS; l++) {
            CUDA_CHECK(cudaFree(W[l]));
            CUDA_CHECK(cudaFree(b[l]));
        }
        CUDA_CHECK(cudaFree(act[0]));
        CUDA_CHECK(cudaFree(act[1]));
    }

    // Initialise weights with a simple pattern (all zero weights → boring but
    // numerically stable; demonstrates the pipeline, not the numerics).
    // In practice: Kaiming uniform init for ReLU networks.
    void init_weights_host() {
        auto w_rows = [](int l) { return l == 0 ? IN_DIM  : HIDDEN; };
        auto w_cols = [](int l) { return l == NUM_LAYERS-1 ? OUT_DIM : HIDDEN; };

        for (int l = 0; l < NUM_LAYERS; l++) {
            int R = w_rows(l), C = w_cols(l);
            size_t n = (size_t)R * C;
            __half* h_W = new __half[n];
            // Kaiming-ish scale: 1/sqrt(fan_in), with a simple pattern
            float scale = 1.0f / sqrtf((float)R);
            for (size_t i = 0; i < n; i++) {
                // Alternating small positive/negative to break symmetry
                h_W[i] = __float2half(scale * (((int)i % 2) ? 0.5f : -0.5f));
            }
            CUDA_CHECK(cudaMemcpy(W[l], h_W, n * sizeof(__half),
                                  cudaMemcpyHostToDevice));
            delete[] h_W;

            // Bias: small positive (0.01) so neurons are rarely dead after ReLU
            size_t nb = (size_t)C;
            __half* h_b = new __half[nb];
            for (size_t i = 0; i < nb; i++) h_b[i] = __float2half(0.01f);
            CUDA_CHECK(cudaMemcpy(b[l], h_b, nb * sizeof(__half),
                                  cudaMemcpyHostToDevice));
            delete[] h_b;
        }
    }
};

static void run_mlp_inference(cublasHandle_t handle) {
    std::printf("\n[C] Full MLP Inference\n");
    std::printf("    Architecture: %d layers  IN=%d  HIDDEN=%d  OUT=%d\n",
                MLP::NUM_LAYERS, MLP::IN_DIM, MLP::HIDDEN, MLP::OUT_DIM);

    // ── Allocate and initialise model ─────────────────────────────────────
    const int BATCH = 4096;
    MLP mlp;
    mlp.allocate(BATCH);
    mlp.init_weights_host();

    // ── Allocate input ────────────────────────────────────────────────────
    __half* d_input;
    CUDA_CHECK(cudaMalloc(&d_input, (size_t)BATCH * MLP::IN_DIM * sizeof(__half)));
    // Fill input: all 1.0 (arbitrary, we care about the pipeline, not the values)
    {
        size_t n = (size_t)BATCH * MLP::IN_DIM;
        __half* h_in = new __half[n];
        for (size_t i = 0; i < n; i++) h_in[i] = __float2half(1.0f);
        CUDA_CHECK(cudaMemcpy(d_input, h_in, n * sizeof(__half),
                              cudaMemcpyHostToDevice));
        delete[] h_in;
    }

    // Print memory usage
    size_t weight_bytes = 0;
    {
        auto wr = [](int l){ return l==0 ? MLP::IN_DIM : MLP::HIDDEN; };
        auto wc = [](int l){ return l==MLP::NUM_LAYERS-1 ? MLP::OUT_DIM : MLP::HIDDEN; };
        for (int l = 0; l < MLP::NUM_LAYERS; l++)
            weight_bytes += (size_t)wr(l) * wc(l) * sizeof(__half);
    }
    size_t act_bytes = 2 * (size_t)BATCH * MLP::HIDDEN * sizeof(__half);
    std::printf("    Batch size   : %d\n", BATCH);
    std::printf("    Weights      : %.1f MiB\n", weight_bytes / 1024.0 / 1024.0);
    std::printf("    Activations  : %.1f MiB (ping-pong, inference only)\n",
                act_bytes / 1024.0 / 1024.0);

    // ── Compute total FLOPS per forward pass ──────────────────────────────
    double total_flops = 0;
    {
        auto wr = [](int l){ return l==0 ? MLP::IN_DIM : MLP::HIDDEN; };
        auto wc = [](int l){ return l==MLP::NUM_LAYERS-1 ? MLP::OUT_DIM : MLP::HIDDEN; };
        for (int l = 0; l < MLP::NUM_LAYERS; l++)
            total_flops += 2.0 * BATCH * wr(l) * wc(l);
    }
    std::printf("    FLOPS/pass   : %.2f GFLOPS\n", total_flops / 1e9);

    // ── Forward pass lambda ───────────────────────────────────────────────
    // The forward pass:
    //   1. GEMM:  act[(l+1)%2] = act[l%2] · W[l]   (input for l=0)
    //   2. Fused bias+ReLU on act[(l+1)%2]          (skip for last layer)
    //   3. Softmax on the final output
    //
    // Note the ping-pong pattern: we alternate between act[0] and act[1]
    // so we only need 2 buffers regardless of depth.  The GEMM writes to
    // the "next" buffer while reading from the "current" buffer.
    auto forward = [&]() {
        const __half* src = d_input;
        int src_cols = MLP::IN_DIM;
        int out_buf  = 0;

        auto w_cols = [](int l){ return l==MLP::NUM_LAYERS-1 ? MLP::OUT_DIM : MLP::HIDDEN; };

        for (int l = 0; l < MLP::NUM_LAYERS; l++) {
            int dst_cols = w_cols(l);

            // GEMM: [batch, src_cols] × [src_cols, dst_cols] → [batch, dst_cols]
            gemm_fp16_nn(handle, src, mlp.W[l], mlp.act[out_buf],
                         BATCH, src_cols, dst_cols);

            if (l < MLP::NUM_LAYERS - 1) {
                // Fused bias + ReLU
                int threads = 256;
                int blocks  = ((size_t)BATCH * dst_cols + threads - 1) / threads;
                kernel_relu_bias<<<blocks, threads>>>(
                    mlp.act[out_buf], mlp.b[l], BATCH, dst_cols);
            } else {
                // Last layer: softmax (no ReLU)
                // One thread per sample: fine for OUT_DIM=1024
                kernel_softmax_fp16<<<BATCH, 1>>>(
                    mlp.act[out_buf], BATCH, MLP::OUT_DIM);
            }

            // Advance ping-pong
            src      = mlp.act[out_buf];
            src_cols = dst_cols;
            out_buf  = 1 - out_buf;
        }
    };

    // Warmup: first call triggers cuBLAS kernel selection for each layer
    // (problem sizes differ for the first and last layers, so cuBLAS runs
    // its internal heuristics three times: for 2048→4096, 4096→4096, 4096→1024)
    std::printf("    Warming up (cuBLAS kernel selection)...\n");
    for (int i = 0; i < 3; i++) forward();
    CUDA_CHECK(cudaDeviceSynchronize());

    // ── Timed run: 50 forward passes ─────────────────────────────────────
    // We want hundreds of milliseconds so profiling tools can latch on and
    // so the numbers are stable (not dominated by launch overhead variance).
    const int ITERS = 50;
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaEventRecord(ev_start, 0));
    for (int i = 0; i < ITERS; i++) forward();
    CUDA_CHECK(cudaEventRecord(ev_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev_start, ev_stop));
    float ms_per_pass = total_ms / ITERS;

    double achieved_tflops = total_flops / (ms_per_pass * 1e-3) / 1e12;
    double samples_per_sec = (double)BATCH * 1000.0 / ms_per_pass;

    std::printf("\n    Results (%d iterations):\n", ITERS);
    std::printf("    Total time          : %.1f ms\n",    total_ms);
    std::printf("    Time per pass       : %.2f ms\n",    ms_per_pass);
    std::printf("    Throughput          : %.0f samples/sec\n", samples_per_sec);
    std::printf("    Achieved TFLOPS     : %.2f  (%.1f%% of ~81 T peak)\n",
                achieved_tflops, achieved_tflops / 81.5 * 100.0);
    std::printf("    Latency @ batch=1   : see section A row batch=1\n");

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_input));
    mlp.free_all();
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────
void run_demo_07_batched_inference() {
    print_banner("Demo 07 — Batching, Roofline, and Peak-TFLOPS MLP Inference");

    std::printf(
        "\n  KEY INSIGHT:\n"
        "  A GPU has ~6000 cores.  batch=1 gives them nothing to do.\n"
        "  batch=4096 feeds all 48 SMs with enough tiles to stay compute-bound.\n"
        "  The roofline chart below shows exactly where the crossover happens.\n");

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    roofline_batch_sweep(handle);
    roofline_hidden_sweep(handle);
    run_mlp_inference(handle);

    CUBLAS_CHECK(cublasDestroy(handle));
}
