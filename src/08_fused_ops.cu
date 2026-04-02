// =============================================================================
// 08_fused_ops.cu — Operation Fusion with cuBLASLt Epilogues
//
// ── What is operation fusion? ─────────────────────────────────────────────────
//
// After a GEMM, the output tile sits in the Tensor Core accumulators (registers).
// Without fusion:
//   1. The GEMM writes that tile to global memory (DRAM round-trip: ~600 cycles)
//   2. The bias kernel READS the tile back from DRAM
//   3. Adds the bias vector
//   4. Applies ReLU
//   5. WRITES the result back to DRAM (another round-trip)
//
// With cuBLASLt epilogue fusion:
//   The bias add and ReLU happen IN the Tensor Core output path, between the
//   accumulator registers and the store to global memory.  The tile NEVER
//   touches DRAM for the intermediate step.
//
//   Cost of the epilogue: ~0 extra cycles (the store instruction already has to
//   happen; we just add a fused FMA+max along the way).
//
// Memory traffic per layer, [batch=4096, hidden=4096] FP16:
//
//   Unfused:
//     GEMM:        read A (32 MiB) + read W (32 MiB) + write C (32 MiB) = 96 MiB
//     relu_bias:   read C (32 MiB) + write C (32 MiB)                   = 64 MiB
//     TOTAL: 160 MiB per layer, 1.6 GiB for 10 hidden layers
//
//   Fused:
//     GEMM+epilogue: read A + read W + write C                          = 96 MiB
//     TOTAL: 96 MiB per layer, 960 MiB for 10 hidden layers  (-40%)
//
// At 608 GB/s bandwidth: saves (1600 - 960) MiB / 608 GB/s ≈ 1.1 ms per pass.
// Small here because batch=4096 is already compute-bound.  The savings are
// proportionally larger for small batches (memory-bound regime).
//
// ── cuBLASLt vs cuBLAS ────────────────────────────────────────────────────────
//
// cuBLAS   (libcublas.so):  the classic handle-based API — cublasSgemm,
//            cublasGemmEx.  Simple but limited: no epilogue fusion, no fine
//            control over tiling, no custom workspace.
//
// cuBLASLt (libcublasLt.so): "Lightning" API introduced in CUDA 10.1.
//   Separates the GEMM description from the execution:
//     cublasLtMatmulDesc_t    — op type, compute type, epilogue, pointers
//     cublasLtMatrixLayout_t  — shape, strides, data type for each matrix
//     cublasLtMatmulPreference_t — workspace budget, algorithmic preferences
//     cublasLtMatmulAlgoGetHeuristic — kernel selection (offline or runtime)
//     cublasLtMatmul           — execute
//
//   This is the API used internally by PyTorch (torch.nn.Linear with
//   torch.backends.cuda.matmul.allow_tf32), TensorRT, and JAX/XLA.
//
// ── Available epilogues on sm_86 ─────────────────────────────────────────────
//
//   CUBLASLT_EPILOGUE_DEFAULT       plain GEMM (same as cublasGemmEx)
//   CUBLASLT_EPILOGUE_BIAS          GEMM + bias
//   CUBLASLT_EPILOGUE_RELU          GEMM + ReLU
//   CUBLASLT_EPILOGUE_RELU_BIAS     GEMM + bias + ReLU      ← dense MLP
//   CUBLASLT_EPILOGUE_GELU          GEMM + GELU
//   CUBLASLT_EPILOGUE_GELU_BIAS     GEMM + bias + GELU      ← transformer FFN
//   CUBLASLT_EPILOGUE_DRELU         GEMM + ReLU backward (for training)
//   CUBLASLT_EPILOGUE_DGELU         GEMM + GELU backward
//
// This demo:
//   A. Memory traffic analysis — visualise what fusion saves
//   B. Single-layer microbenchmark: unfused vs RELU_BIAS fused, two batch sizes
//   C. Full 12-layer MLP inference with full fusion, comparison to demo 07
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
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
// Unfused baseline kernels (from demo 07, reproduced here for comparison)
// ─────────────────────────────────────────────────────────────────────────────

__global__ void kernel_relu_bias_fp16(__half* y, const float* bias,
                                       int batch, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * hidden) return;
    int col = idx % hidden;
    float v = __half2float(y[idx]) + bias[col];
    y[idx]  = __float2half(v > 0.0f ? v : 0.0f);
}

static void gemm_fp16_unfused(cublasHandle_t handle,
                               const __half* A, const __half* W, __half* C,
                               const float* bias,
                               int M, int K, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha,
        W, CUDA_R_16F, N,
        A, CUDA_R_16F, K,
        &beta,
        C, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F_FAST_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // Separate bias+ReLU kernel — this is the round-trip we want to eliminate
    int threads = 256;
    int blocks  = (M * N + threads - 1) / threads;
    kernel_relu_bias_fp16<<<blocks, threads>>>(C, bias, M, N);
}

// ─────────────────────────────────────────────────────────────────────────────
// gemm_fp16_relu_bias_fused — cuBLASLt epilogue fusion
//
// Performs:  C = ReLU( A·W + bias )
// where:
//   A    : [M, K]  FP16 row-major  (input activations)
//   W    : [K, N]  FP16 row-major  (weight matrix)
//   C    : [M, N]  FP16 row-major  (output activations)
//   bias : [N]     FP32            (one bias per output feature)
//
// Column-major trick (same as cuBLAS):
//   Row-major C=A·W  ↔  col-major Cᵀ=Wᵀ·Aᵀ
//   We pass W as cuBLAS-"A" and A as cuBLAS-"B", swap M↔N.
//   In cuBLASLt column-major:
//     matA layout: [N, K]  (= Wᵀ treated as column-major)
//     matB layout: [K, M]  (= Aᵀ treated as column-major)
//     matC layout: [N, M]  (= Cᵀ treated as column-major)
//   The bias applies to each "row" of C in col-major = each output feature = correct.
//
// Bias type:
//   With CUBLAS_COMPUTE_32F, the default bias data type is FP32 (the scale type).
//   We use FP32 bias here for simplicity; FP16 bias is possible by setting
//   CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE to CUDA_R_16F.
//
// Descriptor lifetime:
//   We create/destroy descriptors per call for clarity.  In production, cache
//   them by (M, K, N, epilogue) key since creation is ~1 µs overhead.
//   At 34 ms per forward pass, this overhead is negligible for our demo.
// ─────────────────────────────────────────────────────────────────────────────
static void gemm_fp16_relu_bias_fused(cublasLtHandle_t lt_handle,
                                       const __half* A, const __half* W, __half* C,
                                       const float* bias,
                                       void* workspace, size_t ws_bytes,
                                       int M, int K, int N) {
    // ── 1. Operation descriptor ───────────────────────────────────────────
    // CUBLAS_COMPUTE_32F: FP32 accumulation (numerically stable for FP16 inputs)
    // CUDA_R_32F: scale type for alpha/beta (must match compute type)
    cublasLtMatmulDesc_t op_desc;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    // ── 2. Set the epilogue ───────────────────────────────────────────────
    // CUBLASLT_EPILOGUE_RELU_BIAS:
    //   After accumulation: output = ReLU(output + bias)
    //   The bias is broadcast across the batch dimension.
    //   Order: bias add THEN ReLU (not ReLU then bias).
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_RELU_BIAS;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc,
        CUBLASLT_MATMUL_DESC_EPILOGUE,
        &epilogue, sizeof(epilogue)));

    // ── 3. Set the bias pointer ───────────────────────────────────────────
    // The pointer is stored in the descriptor (not passed at matmul time).
    // It must remain valid until cublasLtMatmul returns.
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc,
        CUBLASLT_MATMUL_DESC_BIAS_POINTER,
        &bias, sizeof(bias)));

    // ── 4. Matrix layouts ─────────────────────────────────────────────────
    // cublasLtMatrixLayoutCreate(layout, dtype, rows, cols, leading_dim)
    // We describe the matrices as cuBLASLt sees them (column-major Cᵀ=WᵀAᵀ):
    //   W layout: N rows × K cols, ld=N  (W stored row-major is Wᵀ col-major)
    //   A layout: K rows × M cols, ld=K
    //   C layout: N rows × M cols, ld=N
    cublasLtMatrixLayout_t layout_W, layout_A, layout_C;
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_W, CUDA_R_16F, N, K, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_A, CUDA_R_16F, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_C, CUDA_R_16F, N, M, N));

    // ── 5. Algorithm selection ────────────────────────────────────────────
    // cublasLtMatmulPreference limits which algorithms cuBLASLt considers.
    // Setting the workspace size allows the heuristic to choose algorithms
    // that use the workspace for better tiling (similar to how cuFFT works).
    // A 32 MiB workspace is typical for production; 0 also works (no workspace).
    cublasLtMatmulPreference_t pref;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &ws_bytes, sizeof(ws_bytes)));

    // Ask cuBLASLt for its best algorithm for this exact problem+epilogue.
    // This heuristic lookup is fast (~µs), but in production you'd cache the
    // result and call cublasLtMatmul with the cached algorithm directly.
    cublasLtMatmulHeuristicResult_t heur_result = {};
    int returned = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_handle, op_desc,
        layout_W, layout_A, layout_C, layout_C,
        pref, 1, &heur_result, &returned));
    // returned==0 means no suitable algorithm found — fallback to default
    // (can happen for unusual type combos; shouldn't here with FP16+RELU_BIAS)

    // ── 6. Execute ────────────────────────────────────────────────────────
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(lt_handle, op_desc,
        &alpha,
        W, layout_W,    // cuBLAS "A" = our weight W
        A, layout_A,    // cuBLAS "B" = our input A
        &beta,
        C, layout_C,    // in-place: C is both input for beta*C and output
        C, layout_C,
        returned > 0 ? &heur_result.algo : nullptr,
        workspace, ws_bytes,
        /*stream=*/0));

    // ── 7. Cleanup ────────────────────────────────────────────────────────
    // In production: cache these descriptors, don't create/destroy per call.
    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layout_C));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layout_A));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layout_W));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(op_desc));
}

// GELU variant — used in transformer FFN blocks (GPT-2, BERT, etc.)
// GELU(x) = x · Φ(x) where Φ is the Gaussian CDF.
// cuBLASLt uses the fast tanh approximation: GELU(x) ≈ 0.5x(1+tanh(√(2/π)(x+0.044715x³)))
static void gemm_fp16_gelu_bias_fused(cublasLtHandle_t lt_handle,
                                       const __half* A, const __half* W, __half* C,
                                       const float* bias,
                                       void* workspace, size_t ws_bytes,
                                       int M, int K, int N) {
    cublasLtMatmulDesc_t op_desc;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_GELU_BIAS;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc,
        CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc,
        CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));

    cublasLtMatrixLayout_t layout_W, layout_A, layout_C;
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_W, CUDA_R_16F, N, K, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_A, CUDA_R_16F, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_C, CUDA_R_16F, N, M, N));

    cublasLtMatmulPreference_t pref;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

    cublasLtMatmulHeuristicResult_t heur = {};
    int returned = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_handle, op_desc,
        layout_W, layout_A, layout_C, layout_C, pref, 1, &heur, &returned));

    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(lt_handle, op_desc,
        &alpha, W, layout_W, A, layout_A, &beta, C, layout_C, C, layout_C,
        returned > 0 ? &heur.algo : nullptr,
        workspace, ws_bytes, 0));

    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layout_C));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layout_A));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layout_W));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(op_desc));
}

// ═════════════════════════════════════════════════════════════════════════════
// A. Memory traffic analysis — print the numbers
// ═════════════════════════════════════════════════════════════════════════════
static void memory_traffic_analysis() {
    std::printf("\n[A] Memory Traffic Analysis (batch=4096, hidden=4096, FP16)\n");

    const long B = 4096, H = 4096;
    const long elem = B * H;
    const long bytes = elem * 2;   // FP16 = 2 bytes

    std::printf("\n  Unfused (cublasGemmEx + separate relu_bias kernel):\n");
    std::printf("    GEMM:       read A(%ld MiB) + read W(%ld MiB) + write C(%ld MiB)\n",
                bytes/1024/1024, bytes/1024/1024, bytes/1024/1024);
    std::printf("    relu_bias:  read C(%ld MiB) + write C(%ld MiB)\n",
                bytes/1024/1024, bytes/1024/1024);
    std::printf("    Per layer:  %ld MiB\n", bytes*5/1024/1024);
    std::printf("    10 layers:  %ld MiB\n", bytes*5*10/1024/1024);

    std::printf("\n  Fused (cublasLtMatmul with RELU_BIAS epilogue):\n");
    std::printf("    GEMM+epi:   read A(%ld MiB) + read W(%ld MiB) + write C(%ld MiB)\n",
                bytes/1024/1024, bytes/1024/1024, bytes/1024/1024);
    std::printf("    Per layer:  %ld MiB  (bias add + ReLU in register file)\n",
                bytes*3/1024/1024);
    std::printf("    10 layers:  %ld MiB\n", bytes*3*10/1024/1024);

    double bw = 608.0;  // GB/s
    double saved_mib = (double)(bytes * 2 * 10) / 1024.0 / 1024.0;
    std::printf("\n  Savings: %.0f MiB @ %.0f GB/s = %.2f ms per forward pass\n",
                saved_mib, bw, saved_mib / 1024.0 / bw * 1000.0);
    std::printf("  (Savings matter most in the memory-bound regime, i.e. batch≤~400)\n");
}

// ═════════════════════════════════════════════════════════════════════════════
// B. Single-layer microbenchmark — unfused vs fused, two batch sizes
// ═════════════════════════════════════════════════════════════════════════════
static void single_layer_benchmark(cublasHandle_t handle,
                                    cublasLtHandle_t lt_handle,
                                    void* workspace, size_t ws_bytes) {
    std::printf("\n[B] Single-layer microbenchmark:  [batch, 4096] x [4096, 4096]\n");
    std::printf("    %-10s  %-28s  %-10s  %-10s  %-8s\n",
                "batch", "mode", "time(ms)", "TFLOPS", "speedup");

    const int K = 4096, N = 4096;

    // FP32 bias (one per output feature)
    float* d_bias_fp32;
    CUDA_CHECK(cudaMalloc(&d_bias_fp32, N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_bias_fp32, 0, N * sizeof(float)));

    for (int M : {1, 64, 4096}) {
        __half *d_A, *d_W, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, (size_t)M * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_W, (size_t)K * N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_C, (size_t)M * N * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_A, 0, (size_t)M * K * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_W, 0, (size_t)K * N * sizeof(__half)));

        double flops = 2.0 * M * K * N;

        // Warmup both paths
        gemm_fp16_unfused(handle, d_A, d_W, d_C, d_bias_fp32, M, K, N);
        gemm_fp16_relu_bias_fused(lt_handle, d_A, d_W, d_C, d_bias_fp32,
                                   workspace, ws_bytes, M, K, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        float ms_unfused = time_kernel("", [&]{
            gemm_fp16_unfused(handle, d_A, d_W, d_C, d_bias_fp32, M, K, N);
        }, 2, 50);
        CUDA_CHECK(cudaDeviceSynchronize());

        float ms_fused = time_kernel("", [&]{
            gemm_fp16_relu_bias_fused(lt_handle, d_A, d_W, d_C, d_bias_fp32,
                                       workspace, ws_bytes, M, K, N);
        }, 2, 50);
        CUDA_CHECK(cudaDeviceSynchronize());

        float ms_gelu = time_kernel("", [&]{
            gemm_fp16_gelu_bias_fused(lt_handle, d_A, d_W, d_C, d_bias_fp32,
                                       workspace, ws_bytes, M, K, N);
        }, 2, 50);
        CUDA_CHECK(cudaDeviceSynchronize());

        double tf_un = flops / (ms_unfused * 1e-3) / 1e12;
        double tf_fu = flops / (ms_fused  * 1e-3) / 1e12;
        double tf_ge = flops / (ms_gelu   * 1e-3) / 1e12;

        std::printf("    %-10d  %-28s  %-10.3f  %-10.2f  1.00x (baseline)\n",
                    M, "cublasGemmEx + relu_bias", ms_unfused, tf_un);
        std::printf("    %-10s  %-28s  %-10.3f  %-10.2f  %.2fx\n",
                    "", "cublasLt RELU_BIAS fused", ms_fused, tf_fu,
                    ms_unfused / ms_fused);
        std::printf("    %-10s  %-28s  %-10.3f  %-10.2f  %.2fx\n",
                    "", "cublasLt GELU_BIAS fused", ms_gelu, tf_ge,
                    ms_unfused / ms_gelu);
        std::printf("\n");

        CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_C));
    }

    CUDA_CHECK(cudaFree(d_bias_fp32));
}

// ═════════════════════════════════════════════════════════════════════════════
// C. Fused MLP inference — 12 layers, batch=4096, compare to demo 07
// ═════════════════════════════════════════════════════════════════════════════

struct FusedMLP {
    static constexpr int IN_DIM    = 2048;
    static constexpr int HIDDEN    = 4096;
    static constexpr int OUT_DIM   = 1024;
    static constexpr int NUM_LAYERS = 12;

    __half* W[NUM_LAYERS];
    float*  b[NUM_LAYERS];   // FP32 bias — matches cuBLASLt COMPUTE_32F scale type
    __half* act[2];          // ping-pong activation buffers
    int batch;

    static int w_in(int l)  { return l == 0 ? IN_DIM : HIDDEN; }
    static int w_out(int l) { return l == NUM_LAYERS-1 ? OUT_DIM : HIDDEN; }

    void allocate(int batch_size) {
        batch = batch_size;
        for (int l = 0; l < NUM_LAYERS; l++) {
            CUDA_CHECK(cudaMalloc(&W[l], (size_t)w_in(l)*w_out(l)*sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&b[l], (size_t)w_out(l)*sizeof(float)));
            CUDA_CHECK(cudaMemset(W[l], 0, (size_t)w_in(l)*w_out(l)*sizeof(__half)));
            CUDA_CHECK(cudaMemset(b[l], 0, (size_t)w_out(l)*sizeof(float)));
        }
        CUDA_CHECK(cudaMalloc(&act[0], (size_t)batch*HIDDEN*sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&act[1], (size_t)batch*HIDDEN*sizeof(__half)));
    }

    void init_weights() {
        for (int l = 0; l < NUM_LAYERS; l++) {
            size_t n = (size_t)w_in(l) * w_out(l);
            __half* h = new __half[n];
            float scale = 1.0f / sqrtf((float)w_in(l));
            for (size_t i = 0; i < n; i++)
                h[i] = __float2half(scale * (((int)i % 2) ? 0.5f : -0.5f));
            CUDA_CHECK(cudaMemcpy(W[l], h, n*sizeof(__half), cudaMemcpyHostToDevice));
            delete[] h;

            std::vector<float> hb(w_out(l), 0.01f);
            CUDA_CHECK(cudaMemcpy(b[l], hb.data(), w_out(l)*sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
    }

    void free_all() {
        for (int l = 0; l < NUM_LAYERS; l++) {
            CUDA_CHECK(cudaFree(W[l]));
            CUDA_CHECK(cudaFree(b[l]));
        }
        CUDA_CHECK(cudaFree(act[0]));
        CUDA_CHECK(cudaFree(act[1]));
    }
};

// Softmax kernel (same as demo 07; final layer has no activation to fuse)
__global__ void kernel_softmax_final(__half* y, int batch, int classes) {
    int b = blockIdx.x;
    if (b >= batch) return;
    __half* row = y + b * classes;
    float mx = __half2float(row[0]);
    for (int j = 1; j < classes; j++) {
        float v = __half2float(row[j]);
        if (v > mx) mx = v;
    }
    float sum = 0.0f;
    for (int j = 0; j < classes; j++) {
        float e = expf(__half2float(row[j]) - mx);
        sum += e; row[j] = __float2half(e);
    }
    float inv = 1.0f / sum;
    for (int j = 0; j < classes; j++)
        row[j] = __float2half(__half2float(row[j]) * inv);
}

static void run_fused_mlp(cublasLtHandle_t lt_handle,
                           void* workspace, size_t ws_bytes) {
    std::printf("\n[C] Fused MLP Inference  (12 layers, batch=4096, RELU_BIAS epilogue)\n");

    const int BATCH = 4096;
    FusedMLP mlp;
    mlp.allocate(BATCH);
    mlp.init_weights();

    // Input buffer
    __half* d_input;
    CUDA_CHECK(cudaMalloc(&d_input, (size_t)BATCH * FusedMLP::IN_DIM * sizeof(__half)));
    {
        size_t n = (size_t)BATCH * FusedMLP::IN_DIM;
        __half* h = new __half[n];
        for (size_t i = 0; i < n; i++) h[i] = __float2half(1.0f);
        CUDA_CHECK(cudaMemcpy(d_input, h, n*sizeof(__half), cudaMemcpyHostToDevice));
        delete[] h;
    }

    // Compute expected FLOPS (same as demo 07)
    double total_flops = 0;
    for (int l = 0; l < FusedMLP::NUM_LAYERS; l++)
        total_flops += 2.0 * BATCH * FusedMLP::w_in(l) * FusedMLP::w_out(l);

    // Forward pass with full epilogue fusion
    // Layers 0–10: RELU_BIAS fused (bias+ReLU happen inside the GEMM store path)
    // Layer 11:    no activation (logits), then softmax
    auto forward_fused = [&]() {
        const __half* src = d_input;
        int src_cols = FusedMLP::IN_DIM;
        int out_buf  = 0;

        for (int l = 0; l < FusedMLP::NUM_LAYERS; l++) {
            int dst_cols = FusedMLP::w_out(l);

            if (l < FusedMLP::NUM_LAYERS - 1) {
                // Hidden layers: fuse GEMM + bias + ReLU in one cuBLASLt call
                gemm_fp16_relu_bias_fused(lt_handle,
                    src, mlp.W[l], mlp.act[out_buf],
                    mlp.b[l], workspace, ws_bytes,
                    BATCH, src_cols, dst_cols);
            } else {
                // Final layer: plain GEMM (no ReLU on logits)
                cublasLtMatmulDesc_t op_desc;
                CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc,
                    CUBLAS_COMPUTE_32F, CUDA_R_32F));
                // BIAS-only epilogue (no ReLU on logits)
                cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
                CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc,
                    CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
                CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc,
                    CUBLASLT_MATMUL_DESC_BIAS_POINTER, &mlp.b[l], sizeof(mlp.b[l])));

                cublasLtMatrixLayout_t lW, lA, lC;
                CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lW, CUDA_R_16F, dst_cols, src_cols, dst_cols));
                CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_16F, src_cols, BATCH, src_cols));
                CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_16F, dst_cols, BATCH, dst_cols));

                const float alpha = 1.0f, beta = 0.0f;
                CUBLAS_CHECK(cublasLtMatmul(lt_handle, op_desc,
                    &alpha, mlp.W[l], lW, src, lA,
                    &beta,  mlp.act[out_buf], lC, mlp.act[out_buf], lC,
                    nullptr, workspace, ws_bytes, 0));

                CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lC));
                CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lA));
                CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lW));
                CUBLAS_CHECK(cublasLtMatmulDescDestroy(op_desc));

                // Softmax on the logit output
                kernel_softmax_final<<<BATCH, 1>>>(mlp.act[out_buf], BATCH, dst_cols);
            }

            src      = mlp.act[out_buf];
            src_cols = dst_cols;
            out_buf  = 1 - out_buf;
        }
    };

    // Warmup
    std::printf("    Warming up...\n");
    for (int i = 0; i < 3; i++) forward_fused();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed run
    const int ITERS = 50;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, 0));
    for (int i = 0; i < ITERS; i++) forward_fused();
    CUDA_CHECK(cudaEventRecord(ev1, 0));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
    float ms_per   = total_ms / ITERS;
    double tflops  = total_flops / (ms_per * 1e-3) / 1e12;
    double sps     = (double)BATCH * 1000.0 / ms_per;

    // Demo 07 reference (from observed output)
    const float demo07_ms = 34.21f;

    std::printf("\n    Results (%d iterations):\n", ITERS);
    std::printf("    Total time (fused)    : %.1f ms\n",    total_ms);
    std::printf("    Time per pass (fused) : %.2f ms\n",    ms_per);
    std::printf("    Time per pass (demo07): %.2f ms  (unfused baseline)\n", demo07_ms);
    std::printf("    Speedup from fusion   : %.2fx\n",      demo07_ms / ms_per);
    std::printf("    Throughput            : %.0f samples/sec\n", sps);
    std::printf("    Achieved TFLOPS       : %.2f  (%.1f%% of ~81 T peak)\n",
                tflops, tflops / 81.5 * 100.0);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_input));
    mlp.free_all();
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────
void run_demo_08_fused_ops() {
    print_banner("Demo 08 — Operation Fusion with cuBLASLt Epilogues");

    // cuBLASLt uses the same underlying context as cuBLAS.
    // A single cublasLtHandle_t covers everything cuBLASLt needs.
    cublasHandle_t   handle;
    cublasLtHandle_t lt_handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasLtCreate(&lt_handle));

    // 32 MiB workspace — allows cuBLASLt's heuristic to select tiled algorithms
    // that split the GEMM across the workspace to improve SM utilisation.
    const size_t WS_BYTES = 32ULL * 1024 * 1024;
    void* d_workspace;
    CUDA_CHECK(cudaMalloc(&d_workspace, WS_BYTES));

    memory_traffic_analysis();
    single_layer_benchmark(handle, lt_handle, d_workspace, WS_BYTES);
    run_fused_mlp(lt_handle, d_workspace, WS_BYTES);

    CUDA_CHECK(cudaFree(d_workspace));
    CUBLAS_CHECK(cublasLtDestroy(lt_handle));
    CUBLAS_CHECK(cublasDestroy(handle));
}
