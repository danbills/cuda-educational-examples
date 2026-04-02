// =============================================================================
// 09_int8_fp8.cu — Quantized GEMM: INT8 (native) and FP8 (architecture survey)
//
// ── Why quantization? ────────────────────────────────────────────────────────
//
// Reducing operand precision from FP32→FP16→INT8→FP8 has two benefits:
//
//   1. Compute throughput: Tensor Cores do more operations per clock when
//      operands are smaller.  On sm_86:
//        FP32 CUDA cores :  ~22 TFLOPS
//        FP16 Tensor Cores:  ~81 TFLOPS  (3.7×)
//        INT8 Tensor Cores:  ~163 TOPS   (7.4× vs FP32, 2× vs FP16)
//        FP8 Tensor Cores :  NOT on sm_86 — requires Ada (sm_89) or Hopper (sm_90)
//
//   2. Memory bandwidth: smaller elements → more elements per cache line →
//      lower DRAM pressure.  For large weight matrices this matters even when
//      the GEMM itself is compute-bound.
//
// ── The quantization trade-off ───────────────────────────────────────────────
//
// Precision is lost when values are rounded to the quantization grid.
// The goal is to keep this loss small enough that the model's outputs
// are indistinguishable from the full-precision version.
//
// Two design choices:
//
//   Granularity:
//     Per-tensor  — one scale for the entire matrix.  Simple, fast.
//                   Works when weight distributions are uniform.
//     Per-channel — one scale per output column.  More accurate for
//                   weights where some channels have much larger magnitude.
//                   Used by most production quantization frameworks (TensorRT,
//                   bitsandbytes, GPTQ).
//     Per-group   — one scale per group of 128 weights (GPTQ, AWQ, llama.cpp).
//
//   Symmetric vs asymmetric:
//     Symmetric:  zero-point = 0.  q ∈ [-127, 127] (or [-128, 127]).
//                 Faster: no zero-point offset in dequantization.
//     Asymmetric: q ∈ [0, 255] with an explicit zero-point offset.
//                 Better range utilisation for non-zero-centred distributions
//                 (e.g. ReLU outputs, which are always ≥ 0).
//
// This demo uses symmetric per-tensor quantization for clarity.
//
// ── Numeric formats at 8 bits ─────────────────────────────────────────────────
//
//   Format    Bits  Sign  Exp  Mant  Max        Min normal  Spacing at 1.0
//   --------  ----  ----  ---  ----  ---------  ----------  --------------
//   FP32      32    1     8    23    3.4e38     1.2e-38     1.2e-7
//   FP16      16    1     5    10    65504      6.1e-5      9.8e-4
//   BF16      16    1     8    7     3.4e38     1.2e-38     7.8e-3
//   FP8 E4M3   8    1     4    3     448        0.01563     0.125   ← inference
//   FP8 E5M2   8    1     5    2     57344      1.5e-5      0.25    ← gradients
//   INT8       8    1     -    7     127        1 (int)     1/scale
//
// FP8 E4M3 vs INT8 for inference:
//   Both are 8 bits.  FP8 E4M3 has non-uniform spacing (denser near zero,
//   sparser for large values) which matches the distribution of DNN activations
//   better.  INT8 has uniform spacing (fixed scale), which is simpler and
//   better understood but can waste representational capacity.
//
// ── This demo ─────────────────────────────────────────────────────────────────
//   A. INT8 quantization primer — symmetric per-tensor, SNR measurement
//   B. INT8 SGEMM with cuBLASLt — COMPUTE_32I, full pipeline, TOPS measurement
//   C. FP8 — format comparison, software quantization, hardware requirements
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>        // __nv_fp8_e4m3, __nv_fp8_e5m2
#include <cublas_v2.h>
#include <cublasLt.h>
#include "cuda_demo_utils.cuh"

// ─────────────────────────────────────────────────────────────────────────────
// Error handling — non-fatal variant for FP8 attempts that may not be supported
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

// Returns false (instead of aborting) so callers can handle gracefully
static bool cublas_try(cublasStatus_t s, const char* tag) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    std::printf("  [%s] returned status %d (not supported on this GPU)\n", tag, (int)s);
    return false;
}

// ═════════════════════════════════════════════════════════════════════════════
// A.  INT8 QUANTIZATION — kernels and host helpers
// ═════════════════════════════════════════════════════════════════════════════

// ── A1. Find max absolute value across a FP16 array ──────────────────────────
//
// We need max|x| to compute the quantization scale.  This uses a two-phase
// approach: each block reduces its chunk via shared memory, then writes the
// block max to a global accumulator via atomicMax.
//
// atomicMax works on integers; we exploit that IEEE 754 positive floats
// compare correctly when reinterpreted as unsigned integers.  We use
// __float_as_int (which gives the signed bit pattern) but since we only
// store non-negative values (abs), the sign bit is always 0, so the integer
// comparison is correct.
__global__ void kernel_absmax(const __half* x, int* out_int, int N) {
    __shared__ float smem[256];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (idx < N) ? fabsf(__half2float(x[idx])) : 0.0f;
    smem[threadIdx.x] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x+s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(out_int, __float_as_int(smem[0]));
}

// ── A2. Quantize FP16 → INT8 ─────────────────────────────────────────────────
//
// scale_inv = 127.0f / max|x|
// q = clamp(round(x * scale_inv), -127, 127)
//
// We use -127 (not -128) as the minimum so the range is symmetric.
// -128 is avoided because its absolute value (128) exceeds 127, which would
// make per-tensor dequantization slightly asymmetric.
__global__ void kernel_quantize_fp16_to_int8(const __half* in, int8_t* out,
                                              float scale_inv, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v = __half2float(in[i]) * scale_inv;
    v = fminf(127.0f, fmaxf(-127.0f, roundf(v)));
    out[i] = static_cast<int8_t>(static_cast<int>(v));
}

// ── A3. Dequantize INT32 accumulator → FP16 ──────────────────────────────────
//
// The INT8 GEMM accumulates in INT32.  Each element of the INT32 output is:
//   C_int32[i,j] = sum_k( A_int8[i,k] * W_int8[k,j] )
//
// Quantize kernel computes q = round(x * 127/absmax) = round(x / scale)
// where scale = absmax/127 = h_scale.  So q ≈ x / scale.
// The INT32 accumulator therefore represents:
//   c_int32[i,j] = sum_k( q_A[i,k] * q_W[k,j] )
//                ≈ sum_k( (x_A[i,k]/scale_A) * (x_W[k,j]/scale_W) )
//                = C_true[i,j] / (scale_A * scale_W)
//
// Therefore: C_true ≈ c_int32 * scale_A * scale_W
//
// We fuse this multiply into a conversion to FP16 to avoid a round-trip
// through global memory for a separate dequantization step in practice.
__global__ void kernel_deq_int32_to_fp16(const int32_t* in, __half* out,
                                          float deq_scale, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = __float2half(in[i] * deq_scale);
}

// ── Host helper: quantize a FP16 device matrix to INT8 ───────────────────────
// Returns the scale factor (max|x| / 127) in *h_scale.
static void quantize_matrix(const __half* d_fp16, int8_t* d_int8,
                             float* h_scale, int N) {
    // Phase 1: find absmax
    int* d_absmax_int;
    CUDA_CHECK(cudaMalloc(&d_absmax_int, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_absmax_int, 0, sizeof(int)));

    int grid = (N + 255) / 256;
    kernel_absmax<<<grid, 256>>>(d_fp16, d_absmax_int, N);
    CUDA_CHECK_LAST();

    int h_absmax_int;
    CUDA_CHECK(cudaMemcpy(&h_absmax_int, d_absmax_int, sizeof(int), cudaMemcpyDeviceToHost));
    float absmax;
    std::memcpy(&absmax, &h_absmax_int, sizeof(float));  // reinterpret int bits as float
    *h_scale = absmax / 127.0f;

    CUDA_CHECK(cudaFree(d_absmax_int));

    if (absmax == 0.0f) {
        CUDA_CHECK(cudaMemset(d_int8, 0, (size_t)N * sizeof(int8_t)));
        return;
    }

    // Phase 2: quantize
    float scale_inv = 127.0f / absmax;
    kernel_quantize_fp16_to_int8<<<grid, 256>>>(d_fp16, d_int8, scale_inv, N);
    CUDA_CHECK_LAST();
}

// ── SNR measurement on CPU ────────────────────────────────────────────────────
static float compute_snr_db(const float* original, const float* reconstructed, int N) {
    double signal_power = 0.0, noise_power = 0.0;
    for (int i = 0; i < N; i++) {
        signal_power += (double)original[i] * original[i];
        double err = original[i] - reconstructed[i];
        noise_power += err * err;
    }
    if (noise_power < 1e-30) return 999.0f;
    return (float)(10.0 * log10(signal_power / noise_power));
}

static void demo_quantization_snr() {
    std::printf("\n[A] INT8 Quantization SNR\n");

    const int N = 4096;
    srand(42);

    // Generate uniform random floats in [-1, 1]
    std::vector<float> h_orig(N), h_recon_int8(N);
    for (int i = 0; i < N; i++)
        h_orig[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;

    float absmax = 0;
    for (int i = 0; i < N; i++) absmax = std::max(absmax, fabsf(h_orig[i]));
    float scale     = absmax / 127.0f;
    float scale_inv = 127.0f / absmax;

    for (int i = 0; i < N; i++) {
        float q = std::min(127.0f, std::max(-127.0f, roundf(h_orig[i] * scale_inv)));
        h_recon_int8[i] = (float)(int)q * scale;
    }

    float snr_int8 = compute_snr_db(h_orig.data(), h_recon_int8.data(), N);

    std::printf("  Symmetric per-tensor INT8 quantization:\n");
    std::printf("    absmax = %.6f  scale = %.6f  scale_inv = %.2f\n",
                absmax, scale, scale_inv);
    std::printf("    SNR (uniform random data, N=%d): %.1f dB\n", N, snr_int8);
    std::printf("  (Typical acceptable DNN weight quantization: > 30 dB)\n");
    std::printf("  (FP16 quantization SNR for comparison: ~70 dB)\n");

    // Show a few values
    std::printf("  Sample: orig=%.4f  q=%d  recon=%.4f  err=%.6f\n",
                h_orig[0], (int)(int8_t)(int)roundf(h_orig[0]*scale_inv),
                h_recon_int8[0], h_orig[0] - h_recon_int8[0]);
    std::printf("  Sample: orig=%.4f  q=%d  recon=%.4f  err=%.6f\n",
                h_orig[1], (int)(int8_t)(int)roundf(h_orig[1]*scale_inv),
                h_recon_int8[1], h_orig[1] - h_recon_int8[1]);
}

// ═════════════════════════════════════════════════════════════════════════════
// B.  INT8 SGEMM via cuBLASLt (COMPUTE_32I)
//
// ─── API pitfall: COMPUTE_32I requires int32_t alpha/beta ────────────────────
//
// This is the #1 mistake people make with INT8 cuBLAS.
//
// With CUBLAS_COMPUTE_32F, alpha and beta are float*.
// With CUBLAS_COMPUTE_32I, they MUST be int32_t*.
//
// Passing a float* when COMPUTE_32I is active causes:
//   • Silent wrong numerical results (the float bits are reinterpreted as int32)
//   • Or a crash if the library validates the type
//
// Always declare: int32_t alpha = 1, beta = 0; and pass &alpha, &beta.
// ═════════════════════════════════════════════════════════════════════════════

static void gemm_int8_nn(cublasLtHandle_t lt_handle,
                          const int8_t* A, const int8_t* W, int32_t* C,
                          void* workspace, size_t ws_bytes,
                          int M, int K, int N) {
    // ── Descriptor: INT8 inputs, INT32 accumulation ───────────────────────
    // CUBLAS_COMPUTE_32I: uses INT8 Tensor Cores, accumulates in 32-bit int.
    // The scale type (third arg) must also be CUDA_R_32I for COMPUTE_32I.
    cublasLtMatmulDesc_t desc;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32I, CUDA_R_32I));

    // ── Layouts (column-major Cᵀ = Wᵀ·Aᵀ trick, same as FP16 demos) ─────
    // Alignment: INT8 leading dimensions must be multiples of 4 (32-byte warp).
    // Our dims K=2048, N=4096, M=4096 are all multiples of 4. ✓
    cublasLtMatrixLayout_t layoutW, layoutA, layoutC;
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layoutW, CUDA_R_8I, N, K, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_8I, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32I, N, M, N));

    // ── Algorithm selection ───────────────────────────────────────────────
    cublasLtMatmulPreference_t pref;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

    cublasLtMatmulHeuristicResult_t heur = {};
    int returned = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_handle, desc,
        layoutW, layoutA, layoutC, layoutC,
        pref, 1, &heur, &returned));

    // ── CRITICAL: int32_t alpha/beta, NOT float ───────────────────────────
    int32_t alpha = 1, beta = 0;

    CUBLAS_CHECK(cublasLtMatmul(lt_handle, desc,
        &alpha,
        W, layoutW,
        A, layoutA,
        &beta,
        C, layoutC,
        C, layoutC,
        returned > 0 ? &heur.algo : nullptr,
        workspace, ws_bytes,
        /*stream=*/0));

    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layoutC));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layoutA));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(layoutW));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(desc));
}

static void demo_int8_gemm(cublasLtHandle_t lt_handle,
                            void* workspace, size_t ws_bytes) {
    std::printf("\n[B] INT8 SGEMM  [4096 x 2048] x [2048 x 4096]\n");
    std::printf("    CUBLAS_COMPUTE_32I:  INT8 inputs → INT32 accumulator → FP16 output\n");

    const int M = 4096, K = 2048, N = 4096;
    const size_t elems_A  = (size_t)M * K;
    const size_t elems_W  = (size_t)K * N;
    const size_t elems_C  = (size_t)M * N;

    // Allocate FP16 source matrices (the "true" weights and activations)
    __half *d_A_fp16, *d_W_fp16, *d_C_fp16_ref, *d_C_fp16_deq;
    CUDA_CHECK(cudaMalloc(&d_A_fp16,     elems_A * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_W_fp16,     elems_W * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_C_fp16_ref, elems_C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_C_fp16_deq, elems_C * sizeof(__half)));

    // Fill with small random values
    {
        srand(7);
        std::vector<__half> hA(elems_A), hW(elems_W);
        for (auto& v : hA) v = __float2half(((float)rand()/RAND_MAX)*0.2f - 0.1f);
        for (auto& v : hW) v = __float2half(((float)rand()/RAND_MAX)*0.2f - 0.1f);
        CUDA_CHECK(cudaMemcpy(d_A_fp16, hA.data(), elems_A*sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_fp16, hW.data(), elems_W*sizeof(__half), cudaMemcpyHostToDevice));
    }

    // FP16 reference GEMM (from demo 07 pattern)
    {
        cublasHandle_t h;
        CUBLAS_CHECK(cublasCreate(&h));
        const float alpha16 = 1.0f, beta16 = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
            &alpha16, d_W_fp16, CUDA_R_16F, N, d_A_fp16, CUDA_R_16F, K,
            &beta16, d_C_fp16_ref, CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUBLAS_CHECK(cublasDestroy(h));
    }

    // ── Quantize ──────────────────────────────────────────────────────────
    int8_t  *d_A_i8, *d_W_i8;
    int32_t *d_C_i32;
    CUDA_CHECK(cudaMalloc(&d_A_i8, elems_A * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_W_i8, elems_W * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_C_i32, elems_C * sizeof(int32_t)));

    float scale_A, scale_W;
    quantize_matrix(d_A_fp16, d_A_i8, &scale_A, (int)elems_A);
    quantize_matrix(d_W_fp16, d_W_i8, &scale_W, (int)elems_W);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::printf("    Quantization scales:  scale_A=%.5f  scale_W=%.5f\n",
                scale_A, scale_W);

    // ── Warmup ───────────────────────────────────────────────────────────
    gemm_int8_nn(lt_handle, d_A_i8, d_W_i8, d_C_i32, workspace, ws_bytes, M, K, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ── Time GEMM only (INT8 Tensor Core throughput) ──────────────────────
    float ms_gemm = time_kernel("INT8 GEMM only (COMPUTE_32I)", [&]{
        gemm_int8_nn(lt_handle, d_A_i8, d_W_i8, d_C_i32, workspace, ws_bytes, M, K, N);
    }, 2, 20);

    double flops  = 2.0 * M * K * N;
    double tops   = flops / (ms_gemm * 1e-3) / 1e12;
    std::printf("  → %.2f TOPS  (%.1f%% of ~163 TOPS peak)\n", tops, tops/163.0*100);

    // ── Dequantize INT32 → FP16 ───────────────────────────────────────────
    // deq_scale = scale_A * scale_W
    // Derivation: quantize kernel stores q = round(x / scale), so
    // c_int32 = sum(q_A * q_W) = sum(x_A * x_W) / (scale_A * scale_W).
    // Multiply back: c_float = c_int32 * scale_A * scale_W.
    // (The 127 factor is already absorbed into h_scale = absmax/127.)
    float deq_scale = scale_A * scale_W;
    {
        int grid = ((int)elems_C + 255) / 256;
        kernel_deq_int32_to_fp16<<<grid, 256>>>(d_C_i32, d_C_fp16_deq, deq_scale, (int)elems_C);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // ── Time full pipeline (quantize A + GEMM + dequantize) ───────────────
    // (weights are pre-quantized offline; only activation quantization is timed)
    float ms_pipe = time_kernel("INT8 full pipeline (quant+GEMM+deq)", [&]{
        quantize_matrix(d_A_fp16, d_A_i8, &scale_A, (int)elems_A);
        gemm_int8_nn(lt_handle, d_A_i8, d_W_i8, d_C_i32, workspace, ws_bytes, M, K, N);
        int grid = ((int)elems_C + 255) / 256;
        kernel_deq_int32_to_fp16<<<grid, 256>>>(d_C_i32, d_C_fp16_deq, deq_scale, (int)elems_C);
    }, 2, 10);
    std::printf("  Full pipeline: %.3f ms\n", ms_pipe);

    // ── Accuracy vs FP16 reference ─────────────────────────────────────────
    {
        std::vector<__half> h_ref(elems_C), h_deq(elems_C);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_C_fp16_ref, elems_C*sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_deq.data(), d_C_fp16_deq, elems_C*sizeof(__half), cudaMemcpyDeviceToHost));

        double max_rel = 0, sum_sq_err = 0, sum_sq_ref = 0;
        for (size_t i = 0; i < elems_C; i++) {
            float ref = __half2float(h_ref[i]);
            float got = __half2float(h_deq[i]);
            float err = fabsf(ref - got);
            double rel = (double)err / (fabsf(ref) + 1e-6f);
            if (rel > max_rel) max_rel = rel;
            sum_sq_err += (double)err * err;
            sum_sq_ref += (double)ref * ref;
        }
        double snr = 10.0 * log10(sum_sq_ref / (sum_sq_err + 1e-30));
        std::printf("  Accuracy vs FP16 ref: max_rel_err=%.3f%%  output SNR=%.1f dB\n",
                    max_rel * 100.0, snr);
        std::printf("  (Per-tensor INT8 typically achieves 35-50 dB; per-channel would be higher)\n");
    }

    CUDA_CHECK(cudaFree(d_A_fp16));
    CUDA_CHECK(cudaFree(d_W_fp16));
    CUDA_CHECK(cudaFree(d_C_fp16_ref));
    CUDA_CHECK(cudaFree(d_C_fp16_deq));
    CUDA_CHECK(cudaFree(d_A_i8));
    CUDA_CHECK(cudaFree(d_W_i8));
    CUDA_CHECK(cudaFree(d_C_i32));
}

// ═════════════════════════════════════════════════════════════════════════════
// C.  FP8 — formats, software quantization, hardware requirements
// ═════════════════════════════════════════════════════════════════════════════

// ── FP8 quantization kernels (software, using cuda_fp8.h) ────────────────────
//
// __nv_fp8_e4m3 is the C++ type for FP8 E4M3.  It is stored as uint8_t.
// __nv_fp8_storage_t is the underlying storage type (uint8_t).
//
// To convert FP16 → FP8 E4M3, we use __nv_cvt_halfraw_to_fp8():
//   __nv_fp8_storage_t __nv_cvt_halfraw_to_fp8(
//       __half_raw x,
//       __nv_saturation_t sat,       // clamp on overflow: __NV_SATFINITE
//       __nv_fp8_interpretation_t fp8_type)  // __NV_E4M3 or __NV_E5M2
//
// This conversion runs on host OR device (it's a __host__ __device__ function).
__global__ void kernel_fp16_to_fp8e4m3(const __half* in,
                                         __nv_fp8_storage_t* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        __half_raw hr;
        hr.x = __half_as_ushort(in[i]);
        out[i] = __nv_cvt_halfraw_to_fp8(hr, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void kernel_fp8e4m3_to_fp16(const __nv_fp8_storage_t* in,
                                         __half* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        __half_raw hr = __nv_cvt_fp8_to_halfraw(in[i], __NV_E4M3);
        out[i] = __ushort_as_half(hr.x);
    }
}

static void demo_fp8(cublasLtHandle_t lt_handle,
                     void* workspace, size_t ws_bytes) {
    std::printf("\n[C] FP8 — Formats, Software Quantization, Hardware Requirements\n");

    // ── C1. Format comparison table ───────────────────────────────────────
    std::printf("\n  C1. 8-bit format comparison:\n");
    std::printf("  %-10s  %4s  %4s  %4s  %4s  %-10s  %-10s  %s\n",
                "Format", "Bits", "Sign", "Exp", "Mant", "Max", "Min>0", "Use");
    std::printf("  %s\n", std::string(80, '-').c_str());
    std::printf("  %-10s  %4d  %4d  %4d  %4d  %-10s  %-10s  %s\n",
                "FP8 E4M3", 8, 1, 4, 3, "448", "0.01563", "inference (dense)");
    std::printf("  %-10s  %4d  %4d  %4d  %4d  %-10s  %-10s  %s\n",
                "FP8 E5M2", 8, 1, 5, 2, "57344", "1.5e-5", "gradients (wide range)");
    std::printf("  %-10s  %4d  %4d  %4d  %4d  %-10s  %-10s  %s\n",
                "INT8", 8, 1, 0, 7, "127", "1/scale", "inference (uniform)");
    std::printf("  %-10s  %4d  %4d  %4d  %4d  %-10s  %-10s  %s\n",
                "FP16", 16, 1, 5, 10, "65504", "6.1e-5", "training/inference");
    std::printf("\n  E4M3 note: NaN is 01111111 (no ±Inf — the max exponent encodes NaN).\n");
    std::printf("  E5M2 note: Inf = 01111100, NaN = 01111101/10/11 (matches IEEE 754).\n");

    // ── C2. Software FP8 E4M3 quantization SNR ───────────────────────────
    std::printf("\n  C2. Quantization SNR comparison on %d elements:\n", 4096);

    const int N = 4096;
    std::vector<float> h_orig(N), h_recon_int8(N), h_recon_fp8(N);
    srand(42);
    for (int i = 0; i < N; i++)
        h_orig[i] = ((float)rand()/RAND_MAX) * 2.0f - 1.0f;

    // INT8 reconstruction
    float absmax = *std::max_element(h_orig.begin(), h_orig.end(),
        [](float a, float b){ return fabsf(a) < fabsf(b); });
    absmax = fabsf(absmax);
    float scale = absmax / 127.0f, scale_inv = 127.0f / absmax;
    for (int i = 0; i < N; i++) {
        float q = std::min(127.f, std::max(-127.f, roundf(h_orig[i] * scale_inv)));
        h_recon_int8[i] = (float)(int)q * scale;
    }

    // FP8 E4M3 reconstruction via device kernels
    __half *d_in_fp16;
    __nv_fp8_storage_t* d_fp8;
    __half *d_out_fp16;
    CUDA_CHECK(cudaMalloc(&d_in_fp16,  N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_fp8,      N * sizeof(__nv_fp8_storage_t)));
    CUDA_CHECK(cudaMalloc(&d_out_fp16, N * sizeof(__half)));

    {
        std::vector<__half> hh(N);
        for (int i = 0; i < N; i++) hh[i] = __float2half(h_orig[i]);
        CUDA_CHECK(cudaMemcpy(d_in_fp16, hh.data(), N*sizeof(__half), cudaMemcpyHostToDevice));
    }

    int g = (N + 255) / 256;
    kernel_fp16_to_fp8e4m3<<<g, 256>>>(d_in_fp16, d_fp8, N);
    CUDA_CHECK_LAST();
    kernel_fp8e4m3_to_fp16<<<g, 256>>>(d_fp8, d_out_fp16, N);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    {
        std::vector<__half> hh(N);
        CUDA_CHECK(cudaMemcpy(hh.data(), d_out_fp16, N*sizeof(__half), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; i++) h_recon_fp8[i] = __half2float(hh[i]);
    }

    float snr_int8 = compute_snr_db(h_orig.data(), h_recon_int8.data(), N);
    float snr_fp8  = compute_snr_db(h_orig.data(), h_recon_fp8.data(),  N);

    std::printf("    %-12s  SNR = %5.1f dB\n", "INT8",         snr_int8);
    std::printf("    %-12s  SNR = %5.1f dB\n", "FP8 E4M3",     snr_fp8);
    std::printf("  FP8 E4M3 has non-uniform grid spacing (denser near 0),\n");
    std::printf("  matching DNN activation distributions better than INT8.\n");

    CUDA_CHECK(cudaFree(d_in_fp16));
    CUDA_CHECK(cudaFree(d_fp8));
    CUDA_CHECK(cudaFree(d_out_fp16));

    // ── C3. FP8 GEMM attempt on sm_86 ────────────────────────────────────
    std::printf("\n  C3. FP8 GEMM attempt on sm_86:\n");
    std::printf("      (CUDA_R_8F_E4M3 inputs, CUBLAS_COMPUTE_32F)\n");

    const int M = 256, K = 256, Nsmall = 256;
    __nv_fp8_storage_t *d_A_fp8, *d_W_fp8;
    float *d_C_fp32;
    CUDA_CHECK(cudaMalloc(&d_A_fp8, (size_t)M*K*sizeof(__nv_fp8_storage_t)));
    CUDA_CHECK(cudaMalloc(&d_W_fp8, (size_t)K*Nsmall*sizeof(__nv_fp8_storage_t)));
    CUDA_CHECK(cudaMalloc(&d_C_fp32, (size_t)M*Nsmall*sizeof(float)));
    CUDA_CHECK(cudaMemset(d_A_fp8, 0, (size_t)M*K*sizeof(__nv_fp8_storage_t)));
    CUDA_CHECK(cudaMemset(d_W_fp8, 0, (size_t)K*Nsmall*sizeof(__nv_fp8_storage_t)));

    cublasLtMatmulDesc_t desc_fp8;
    // FP8 GEMMs use CUBLAS_COMPUTE_32F with FP8 storage types
    cublasStatus_t s1 = cublasLtMatmulDescCreate(&desc_fp8, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    if (s1 == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayout_t lW_fp8, lA_fp8, lC_fp32;
        cublasLtMatrixLayoutCreate(&lW_fp8, CUDA_R_8F_E4M3, Nsmall, K, Nsmall);
        cublasLtMatrixLayoutCreate(&lA_fp8, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&lC_fp32, CUDA_R_32F,   Nsmall, M, Nsmall);

        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

        cublasLtMatmulHeuristicResult_t heur = {};
        int returned = 0;
        cublasLtMatmulAlgoGetHeuristic(lt_handle, desc_fp8,
            lW_fp8, lA_fp8, lC_fp32, lC_fp32,
            pref, 1, &heur, &returned);

        if (returned == 0) {
            std::printf("      cublasLtMatmulAlgoGetHeuristic: 0 algorithms returned.\n");
            std::printf("      FP8 Tensor Cores require sm_89 (Ada Lovelace, RTX 40xx)\n");
            std::printf("      or sm_90 (Hopper, H100). This GPU is sm_86 (Ampere).\n");
        } else {
            float alpha_fp8 = 1.0f, beta_fp8 = 0.0f;
            cublasStatus_t s2 = cublasLtMatmul(lt_handle, desc_fp8,
                &alpha_fp8, d_W_fp8, lW_fp8, d_A_fp8, lA_fp8,
                &beta_fp8, d_C_fp32, lC_fp32, d_C_fp32, lC_fp32,
                &heur.algo, workspace, ws_bytes, 0);
            cublas_try(s2, "cublasLtMatmul FP8 E4M3");
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(lC_fp32);
        cublasLtMatrixLayoutDestroy(lA_fp8);
        cublasLtMatrixLayoutDestroy(lW_fp8);
        cublasLtMatmulDescDestroy(desc_fp8);
    } else {
        cublas_try(s1, "cublasLtMatmulDescCreate FP8");
    }

    CUDA_CHECK(cudaFree(d_A_fp8));
    CUDA_CHECK(cudaFree(d_W_fp8));
    CUDA_CHECK(cudaFree(d_C_fp32));

    // ── C4. FP8 on Ada / Hopper — what you'd get ─────────────────────────
    std::printf("\n  C4. FP8 performance on Ada (sm_89) and Hopper (sm_90):\n");
    std::printf("      RTX 4090 (Ada sm_89):  ~660  TFLOPS FP8 dense\n");
    std::printf("      H100 SXM  (sm_90):    ~4000  TFLOPS FP8 sparse, ~2000 dense\n");
    std::printf("      vs RTX 3070 Ti (sm_86): ~163 TOPS INT8, ~81 TFLOPS FP16\n\n");
    std::printf("      On Ada/Hopper the CUBLASLT_MATMUL_DESC_A_SCALE_POINTER attribute\n");
    std::printf("      eliminates the separate dequantization kernel:\n");
    std::printf("        float* d_scale_A, *d_scale_B;  // device pointers to scalars\n");
    std::printf("        cublasLtMatmulDescSetAttribute(desc,\n");
    std::printf("            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_A, sizeof(d_scale_A));\n");
    std::printf("        cublasLtMatmulDescSetAttribute(desc,\n");
    std::printf("            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_B, sizeof(d_scale_B));\n");
    std::printf("      The output is automatically scaled inside the Tensor Core store path.\n");
    std::printf("      Combined with RELU_BIAS epilogue: FP8 GEMM + bias + ReLU → FP8 output\n");
    std::printf("      in a SINGLE kernel call with zero intermediate DRAM traffic.\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────
void run_demo_09_int8_fp8() {
    print_banner("Demo 09 — INT8 SGEMM (native) and FP8 (architecture survey)");

    cublasLtHandle_t lt_handle;
    CUBLAS_CHECK(cublasLtCreate(&lt_handle));

    const size_t WS = 32ULL * 1024 * 1024;
    void* workspace;
    CUDA_CHECK(cudaMalloc(&workspace, WS));

    demo_quantization_snr();
    demo_int8_gemm(lt_handle, workspace, WS);
    demo_fp8(lt_handle, workspace, WS);

    CUDA_CHECK(cudaFree(workspace));
    CUBLAS_CHECK(cublasLtDestroy(lt_handle));
}
