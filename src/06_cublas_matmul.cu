// =============================================================================
// 06_cublas_matmul.cu — Humongous Matrix Multiplication with cuBLAS
//
// LESSON: Writing your own GEMM kernel is a multi-week project.  NVIDIA's
// cuBLAS library ships a hand-tuned, architecture-specific implementation
// that achieves >90% of theoretical peak throughput.  For production work
// you always use cuBLAS (or cuBLASLt) rather than rolling your own.
//
// ── The GEMM operation ────────────────────────────────────────────────────────
//
//   C = α · op(A) · op(B) + β · C
//
//   A : M×K matrix    B : K×N matrix    C : M×N matrix
//   α, β : scalars    op(X) : X, Xᵀ, or conj(Xᵀ)
//
// This is the "General Matrix Multiply" (GEMM) — the single most important
// computational primitive in deep learning, scientific computing, and graphics.
// Every transformer forward/backward pass is dominated by GEMMs.
//
// ── cuBLAS API family ─────────────────────────────────────────────────────────
//
//   cublasSgemm        FP32 × FP32 → FP32   (CUDA cores; legacy API)
//   cublasDgemm        FP64 × FP64 → FP64   (CUDA cores; RTX consumer = slow)
//   cublasHgemm        FP16 × FP16 → FP16   (Tensor Cores on Volta+)
//   cublasGemmEx       Any type combo + explicit compute type; preferred API
//
// The compute type is separate from the data type:
//   CUBLAS_COMPUTE_32F               FP32 accumulation, uses CUDA cores
//   CUBLAS_COMPUTE_32F_FAST_TF32     FP32 data, TF32 Tensor Core math (Ampere+)
//   CUBLAS_COMPUTE_16F               FP16 accumulation, uses FP16 Tensor Cores
//   CUBLAS_COMPUTE_32F_FAST_16F      FP32 data, FP16 Tensor Core math
//
// ── Tensor Cores ──────────────────────────────────────────────────────────────
//
// Tensor Cores are specialised matrix-multiply-accumulate (MMA) units added
// in Volta (2017).  On Ampere (sm_86) they support:
//   • TF32 (19-bit) — automatic for FP32 inputs; ~10× over FP32 CUDA cores
//   • FP16 — ~2× over TF32; requires FP16 inputs
//   • BF16 — same throughput as FP16, larger exponent range (like FP32)
//   • INT8 / INT4 — for quantised inference
//
// Each Tensor Core performs a 4×4×4 (or 8×16×16) MMA in one instruction.
// cuBLAS automatically tiles the GEMM to use them.
//
// RTX 3070 Ti (sm_86) THEORETICAL PEAK:
//   FP32 CUDA cores  :  16.2 TFLOPS
//   TF32 Tensor Cores:  ~81.5 TFLOPS (dense, without sparsity)
//   FP16 Tensor Cores:  ~163  TFLOPS (dense)
//
// ── cuBLAS column-major convention ───────────────────────────────────────────
//
// cuBLAS follows the Fortran/BLAS convention: matrices are stored
// COLUMN-MAJOR (column-contiguous).  C and CUDA use ROW-MAJOR.
//
// The standard trick: to compute C = A·B in row-major, ask cuBLAS to compute
//   Cᵀ = Bᵀ·Aᵀ
// which in column-major is just C = A·B.  More concretely:
//   cublasSgemm(handle,
//       CUBLAS_OP_N, CUBLAS_OP_N,   // no-transpose for both
//       N, M, K,                    // dimensions of Cᵀ = B·A  (note swap M↔N)
//       &alpha,
//       d_B, N,                     // "A" for cuBLAS is our B
//       d_A, K,                     // "B" for cuBLAS is our A
//       &beta,
//       d_C, N);                    // leading dimension of C in col-major
//
// This demo uses row-major inputs with the Bᵀ·Aᵀ trick throughout.
//
// ── What "humongous" means on 8 GiB VRAM ─────────────────────────────────────
//
//   FP32 8192×8192 matrix  : 8192² × 4 B =  256 MiB
//   Three such matrices    :               768 MiB  ← fits on 8 GiB with room
//   FP32 FLOPS             : 2 × 8192³   ≈ 1.10 TFLOPs per call
//
//   FP16 16384×16384 matrix: 16384² × 2 B = 512 MiB
//   Three such matrices    :              1536 MiB  ← fits when FP32 freed first
//   FP16 FLOPS             : 2 × 16384³  ≈ 8.80 TFLOPs per call
//
// This demo:
//   A. cublasSgemm      — FP32, CUDA cores (reference, always correct)
//   B. cublasGemmEx TF32 — FP32 data, Tensor Core compute (Ampere fast path)
//   C. cublasGemmEx FP16 — maximum Tensor Core throughput
//   D. cublasGemmEx BF16 — same throughput, larger dynamic range
//   E. Correctness check — verify cuBLAS against a small CPU GEMM
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>          // __half type and conversion helpers
#include <cuda_bf16.h>          // __nv_bfloat16
#include <cublas_v2.h>          // cuBLAS v2 API (handle-based, thread-safe)
#include "cuda_demo_utils.cuh"

// ─────────────────────────────────────────────────────────────────────────────
// CUBLAS_CHECK — same pattern as CUDA_CHECK but for cublasStatus_t
// ─────────────────────────────────────────────────────────────────────────────
static const char* cublas_status_str(cublasStatus_t s) {
    switch (s) {
#define C(x) case x: return #x
        C(CUBLAS_STATUS_SUCCESS);
        C(CUBLAS_STATUS_NOT_INITIALIZED);
        C(CUBLAS_STATUS_ALLOC_FAILED);
        C(CUBLAS_STATUS_INVALID_VALUE);
        C(CUBLAS_STATUS_ARCH_MISMATCH);
        C(CUBLAS_STATUS_MAPPING_ERROR);
        C(CUBLAS_STATUS_EXECUTION_FAILED);
        C(CUBLAS_STATUS_INTERNAL_ERROR);
        C(CUBLAS_STATUS_NOT_SUPPORTED);
        C(CUBLAS_STATUS_LICENSE_ERROR);
#undef C
        default: return "CUBLAS_STATUS_UNKNOWN";
    }
}

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t _s = (call);                                            \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr,                                               \
                "[cuBLAS ERROR] %s:%d in %s\n  %s\n",                         \
                __FILE__, __LINE__, __func__, cublas_status_str(_s));          \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

// FLOP count for a square M×K×N GEMM: 2*M*K*N (one multiply + one add per MAC)
static double gemm_flops(long M, long K, long N) {
    return 2.0 * (double)M * (double)K * (double)N;
}

// Fill a device buffer with small random FP32 values (via host)
static void fill_random_fp32(float* d_ptr, size_t n) {
    float* h = new float[n];
    for (size_t i = 0; i < n; i++)
        h[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;   // uniform [-1, 1]
    CUDA_CHECK(cudaMemcpy(d_ptr, h, n * sizeof(float), cudaMemcpyHostToDevice));
    delete[] h;
}

// Convert an FP32 device buffer to FP16 in-place (via a small kernel)
__global__ void fp32_to_fp16_kernel(const float* in, __half* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

// Convert an FP32 device buffer to BF16 in-place
__global__ void fp32_to_bf16_kernel(const float* in, __nv_bfloat16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(in[i]);
}

// ═════════════════════════════════════════════════════════════════════════════
// E.  CORRECTNESS CHECK (small CPU vs cuBLAS FP32)
//
// CPU naive GEMM: O(N³).  Only feasible for small N (≤ 512).
// We verify that the cuBLAS result matches a CPU reference to within a
// small relative tolerance (accounting for floating-point non-associativity).
// ═════════════════════════════════════════════════════════════════════════════

static void cpu_sgemm(const float* A, const float* B, float* C,
                      int M, int K, int N) {
    // Row-major: A[i,k] = A[i*K+k], B[k,j] = B[k*N+j], C[i,j] = C[i*N+j]
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++)
                s += A[i*K+k] * B[k*N+j];
            C[i*N+j] = s;
        }
}

static void correctness_check(cublasHandle_t handle) {
    std::printf("\n[E] Correctness Check: cuBLAS vs CPU reference (M=K=N=256)\n");

    const int M = 256, K = 256, N = 256;
    const size_t bytes_A = (size_t)M * K * sizeof(float);
    const size_t bytes_B = (size_t)K * N * sizeof(float);
    const size_t bytes_C = (size_t)M * N * sizeof(float);

    float *h_A = new float[M*K], *h_B = new float[K*N];
    float *h_C_ref = new float[M*N], *h_C_gpu = new float[M*N];

    // Fill with reproducible values
    srand(42);
    for (int i = 0; i < M*K; i++) h_A[i] = ((float)rand()/RAND_MAX)*0.1f;
    for (int i = 0; i < K*N; i++) h_B[i] = ((float)rand()/RAND_MAX)*0.1f;

    // CPU reference
    cpu_sgemm(h_A, h_B, h_C_ref, M, K, N);

    // cuBLAS
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, bytes_C));

    const float alpha = 1.0f, beta = 0.0f;
    // Row-major C = A·B ↔ column-major Cᵀ = Bᵀ·Aᵀ
    // cuBLAS sees: C(N×M, col-maj) = B(N×K, col-maj) · A(K×M, col-maj)
    // We swap M↔N in the leading-dimension arguments:
    CUBLAS_CHECK(cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,       // cuBLAS (rows of B, cols of A, inner dim)
        &alpha,
        d_B, N,        // "A" for cuBLAS = our B, lda = N
        d_A, K,        // "B" for cuBLAS = our A, ldb = K
        &beta,
        d_C, N));      // ldc = N
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C_gpu, d_C, bytes_C, cudaMemcpyDeviceToHost));

    // Compare
    double max_rel_err = 0.0;
    for (int i = 0; i < M*N; i++) {
        double ref = h_C_ref[i], gpu = h_C_gpu[i];
        double rel = std::abs(ref - gpu) / (std::abs(ref) + 1e-9);
        if (rel > max_rel_err) max_rel_err = rel;
    }
    std::printf("  Max relative error: %.2e  %s\n", max_rel_err,
                max_rel_err < 1e-4 ? "(PASS)" : "(FAIL — investigate!)");
    std::printf("  (Some error is expected: FP32 accumulation is non-associative;\n");
    std::printf("   cuBLAS may reorder operations for performance.)\n");

    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C));
    delete[] h_A; delete[] h_B; delete[] h_C_ref; delete[] h_C_gpu;
}

// ═════════════════════════════════════════════════════════════════════════════
// A.  cublasSgemm — FP32 on CUDA cores
//
// The classic API.  On Ampere, cuBLAS 11+ automatically uses TF32 Tensor
// Cores unless you explicitly disable it (CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION).
// We keep it default here — see section B for explicit TF32 control.
// ═════════════════════════════════════════════════════════════════════════════
static void bench_sgemm_fp32(cublasHandle_t handle, int N) {
    std::printf("\n[A] cublasSgemm FP32  (%d x %d)\n", N, N);

    size_t bytes = (size_t)N * N * sizeof(float);
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    srand(1);
    fill_random_fp32(d_A, (size_t)N*N);
    fill_random_fp32(d_B, (size_t)N*N);
    CUDA_CHECK(cudaMemset(d_C, 0, bytes));

    const float alpha = 1.0f, beta = 0.0f;

    // Warmup: JIT compilation and cuBLAS kernel selection (autotuning) happen
    // on the first call for each problem size/type.  Time only the second+.
    CUBLAS_CHECK(cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
        d_B, N, d_A, N, &beta, d_C, N));
    CUDA_CHECK(cudaDeviceSynchronize());

    float ms = time_kernel("cublasSgemm FP32", [&]{
        CUBLAS_CHECK(cublasSgemm(handle,
            CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
            d_B, N, d_A, N, &beta, d_C, N));
    }, /*warmup=*/2, /*iters=*/5);

    double tflops = gemm_flops(N, N, N) / (ms * 1e-3) / 1e12;
    std::printf("  %.3f ms  →  %.2f TFLOPS\n", ms, tflops);

    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C));
}

// ═════════════════════════════════════════════════════════════════════════════
// B.  cublasGemmEx TF32 — FP32 data, Tensor Core compute
//
// CUBLAS_COMPUTE_32F_FAST_TF32:
//   Inputs and outputs are FP32 (32-bit IEEE 754).
//   Internally, operands are rounded to TF32 (19-bit: 1 sign + 8 exp + 10 mant)
//   before each Tensor Core MMA.  The accumulator is FP32.
//
//   Trade-off: up to 3 ULPs of rounding per multiplication vs pure FP32,
//   but ~5–10× throughput increase.  Perfectly fine for ML training.
//
// cublasGemmEx is the preferred modern API.  It takes explicit types for:
//   Atype, Btype, Ctype  — storage types of the matrices
//   computeType          — accumulation type (the "math mode")
//   algo                 — CUBLAS_GEMM_DEFAULT_TENSOR_OP lets cuBLAS choose
// ═════════════════════════════════════════════════════════════════════════════
static void bench_gemmex_tf32(cublasHandle_t handle, int N) {
    std::printf("\n[B] cublasGemmEx TF32  (%d x %d)\n", N, N);
    std::printf("    FP32 inputs/outputs, TF32 Tensor Core accumulation\n");

    size_t bytes = (size_t)N * N * sizeof(float);
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    srand(2);
    fill_random_fp32(d_A, (size_t)N*N);
    fill_random_fp32(d_B, (size_t)N*N);
    CUDA_CHECK(cudaMemset(d_C, 0, bytes));

    const float alpha = 1.0f, beta = 0.0f;

    // Warmup
    CUBLAS_CHECK(cublasGemmEx(handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
        &alpha,
        d_B, CUDA_R_32F, N,
        d_A, CUDA_R_32F, N,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUDA_CHECK(cudaDeviceSynchronize());

    float ms = time_kernel("cublasGemmEx TF32", [&]{
        CUBLAS_CHECK(cublasGemmEx(handle,
            CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
            &alpha,
            d_B, CUDA_R_32F, N,
            d_A, CUDA_R_32F, N,
            &beta,
            d_C, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }, /*warmup=*/2, /*iters=*/5);

    double tflops = gemm_flops(N, N, N) / (ms * 1e-3) / 1e12;
    std::printf("  %.3f ms  →  %.2f TFLOPS\n", ms, tflops);

    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C));
}

// ═════════════════════════════════════════════════════════════════════════════
// C.  cublasGemmEx FP16 — half-precision Tensor Cores (maximum throughput)
//
// FP16 (IEEE 754 binary16): 1 sign + 5 exp + 10 mant = 16 bits
//   Range: ±6.55×10⁴   Precision: ~3 decimal digits
//   Overflow risk: activations or weights > 65504 → Inf/NaN
//   Typical use: ML training/inference with loss scaling
//
// CUBLAS_COMPUTE_16F: accumulate in FP16.
// CUBLAS_COMPUTE_32F_FAST_16F: upcast accumulator to FP32 (more stable).
//
// On sm_86, each SM has 4 Tensor Core units, each doing a 16×8×16 HMMA
// in one clock cycle.  That's 2 × 16 × 8 × 16 = 4096 FP16 FMAs/cycle/SM.
// At 1830 MHz × 48 SMs: ~360 TFLOPS theoretical with sparsity off.
// Dense practical peak is roughly 163 TFLOPS for this GPU.
// ═════════════════════════════════════════════════════════════════════════════
static void bench_gemmex_fp16(cublasHandle_t handle, int N) {
    std::printf("\n[C] cublasGemmEx FP16  (%d x %d)\n", N, N);
    std::printf("    FP16 inputs, FP32 accumulation (COMPUTE_32F_FAST_16F)\n");

    // FP16 uses 2 bytes/element
    size_t elems = (size_t)N * N;
    size_t bytes_f16 = elems * sizeof(__half);
    size_t bytes_f32 = elems * sizeof(float);   // output stays FP32 for safety

    // Allocate FP32 scratch to fill with random data, then convert to FP16
    float* d_A_f32;
    CUDA_CHECK(cudaMalloc(&d_A_f32, bytes_f32));
    fill_random_fp32(d_A_f32, elems);

    __half *d_A, *d_B;
    float  *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_f16));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_f16));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_f32));
    CUDA_CHECK(cudaMemset(d_C, 0, bytes_f32));

    int grid = ((int)elems + 255) / 256;
    fp32_to_fp16_kernel<<<grid, 256>>>(d_A_f32, d_A, (int)elems);
    fp32_to_fp16_kernel<<<grid, 256>>>(d_A_f32, d_B, (int)elems);  // reuse same data
    CUDA_CHECK(cudaFree(d_A_f32));
    CUDA_CHECK(cudaDeviceSynchronize());

    const float alpha = 1.0f, beta = 0.0f;

    // Warmup
    CUBLAS_CHECK(cublasGemmEx(handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
        &alpha,
        d_B, CUDA_R_16F, N,
        d_A, CUDA_R_16F, N,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F_FAST_16F,     // FP32 accumulator (more stable than 16F)
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUDA_CHECK(cudaDeviceSynchronize());

    float ms = time_kernel("cublasGemmEx FP16→FP32", [&]{
        CUBLAS_CHECK(cublasGemmEx(handle,
            CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
            &alpha,
            d_B, CUDA_R_16F, N,
            d_A, CUDA_R_16F, N,
            &beta,
            d_C, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F_FAST_16F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }, /*warmup=*/2, /*iters=*/5);

    double tflops = gemm_flops(N, N, N) / (ms * 1e-3) / 1e12;
    std::printf("  %.3f ms  →  %.2f TFLOPS\n", ms, tflops);

    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C));
}

// ═════════════════════════════════════════════════════════════════════════════
// D.  cublasGemmEx BF16 — brain float16 (same throughput, better range)
//
// BF16 (bfloat16): 1 sign + 8 exp + 7 mant = 16 bits
//   Same exponent range as FP32 (8-bit exp) → no overflow for typical DNN values
//   Lower precision than FP16 (7 vs 10 mantissa bits) but stabler training
//   because gradients rarely overflow.
//
//   BF16 is preferred over FP16 for training large language models (GPT, BERT).
//   FP16 is preferred for inference where weights/activations are well-bounded.
//
// On sm_86: BF16 Tensor Cores have the same throughput as FP16 Tensor Cores.
// The Ampere architecture added native BF16 Tensor Core support (Volta only
// had FP16).
// ═════════════════════════════════════════════════════════════════════════════
static void bench_gemmex_bf16(cublasHandle_t handle, int N) {
    std::printf("\n[D] cublasGemmEx BF16  (%d x %d)\n", N, N);
    std::printf("    BF16 inputs (8-exp, 7-mant), FP32 accumulation\n");

    size_t elems     = (size_t)N * N;
    size_t bytes_f32 = elems * sizeof(float);
    size_t bytes_bf16 = elems * sizeof(__nv_bfloat16);

    float* d_src;
    CUDA_CHECK(cudaMalloc(&d_src, bytes_f32));
    fill_random_fp32(d_src, elems);

    __nv_bfloat16 *d_A, *d_B;
    float         *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_bf16));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_bf16));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_f32));
    CUDA_CHECK(cudaMemset(d_C, 0, bytes_f32));

    int grid = ((int)elems + 255) / 256;
    fp32_to_bf16_kernel<<<grid, 256>>>(d_src, d_A, (int)elems);
    fp32_to_bf16_kernel<<<grid, 256>>>(d_src, d_B, (int)elems);
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaDeviceSynchronize());

    const float alpha = 1.0f, beta = 0.0f;

    CUBLAS_CHECK(cublasGemmEx(handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
        &alpha,
        d_B, CUDA_R_16BF, N,
        d_A, CUDA_R_16BF, N,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F_FAST_16BF,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUDA_CHECK(cudaDeviceSynchronize());

    float ms = time_kernel("cublasGemmEx BF16→FP32", [&]{
        CUBLAS_CHECK(cublasGemmEx(handle,
            CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
            &alpha,
            d_B, CUDA_R_16BF, N,
            d_A, CUDA_R_16BF, N,
            &beta,
            d_C, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F_FAST_16BF,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }, /*warmup=*/2, /*iters=*/5);

    double tflops = gemm_flops(N, N, N) / (ms * 1e-3) / 1e12;
    std::printf("  %.3f ms  →  %.2f TFLOPS\n", ms, tflops);

    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C));
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────
void run_demo_06_cublas_matmul() {
    print_banner("Demo 06 — Humongous MatMul with cuBLAS (Tensor Cores)");

    // ── cuBLAS handle ─────────────────────────────────────────────────────
    // The handle encapsulates the cuBLAS library context: internal workspace,
    // stream association, and autotuning cache.  One handle per CPU thread is
    // the standard pattern; sharing across threads requires external locking.
    // cublasCreate is expensive (JIT compilation) — create once, reuse.
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    // Print theoretical TFLOPS for reference
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int core_khz;
    CUDA_CHECK(cudaDeviceGetAttribute(&core_khz, cudaDevAttrClockRate, 0));
    // RTX 3070 Ti: 6144 CUDA cores, 4 Tensor Core units per SM × 48 SMs
    // FP32 peak: cores × 2 FLOPs/cycle × clock
    double fp32_peak = 6144.0 * 2.0 * core_khz * 1e3 / 1e12;
    std::printf("\n  Reference: %.1f TFLOPS FP32 (CUDA cores, theoretical)\n",
                fp32_peak);
    std::printf("  TF32 Tensor Cores: ~5× FP32  FP16: ~10× FP32  (theoretical)\n");

    // ── Correctness check ─────────────────────────────────────────────────
    correctness_check(handle);

    // ── FP32 / TF32 benchmarks — 8192² matrices ───────────────────────────
    // Memory: 3 × 8192² × 4 B = 768 MiB
    const int N_fp32 = 8192;
    bench_sgemm_fp32(handle, N_fp32);
    bench_gemmex_tf32(handle, N_fp32);

    // ── FP16 / BF16 benchmarks — 12288² matrices ─────────────────────────
    // Memory: 12288² × (2+2+4) B = ~864 MiB — safe with ~2.5 GB free.
    // (Full 16384² needs ~1.5 GiB; too tight when llama-server holds ~5 GiB.)
    const int N_f16 = 12288;
    bench_gemmex_fp16(handle, N_f16);
    bench_gemmex_bf16(handle, N_f16);

    // ── Summary table ─────────────────────────────────────────────────────
    std::printf("\n  Summary:\n");
    std::printf("  %-35s  %s\n", "Mode", "Notes");
    std::printf("  %s\n", std::string(65, '-').c_str());
    std::printf("  %-35s  %s\n", "cublasSgemm (FP32)",
                "CUDA cores; may auto-promote to TF32");
    std::printf("  %-35s  %s\n", "cublasGemmEx FAST_TF32",
                "Tensor Cores; FP32 in/out; ~3 ULP rounding");
    std::printf("  %-35s  %s\n", "cublasGemmEx FP16→FP32",
                "Tensor Cores; half bandwidth; use for inference");
    std::printf("  %-35s  %s\n", "cublasGemmEx BF16→FP32",
                "Tensor Cores; same throughput as FP16; prefer for training");
    std::printf("\n  cuBLASLt (libcublasLt.so) provides even more control:\n");
    std::printf("    cublasLtMatmul() — choose tiling, epilogue fusions,\n");
    std::printf("    INT8 quantisation, and custom workspace allocation.\n");
    std::printf("    Used internally by PyTorch, TensorRT, and JAX.\n");

    CUBLAS_CHECK(cublasDestroy(handle));
}
