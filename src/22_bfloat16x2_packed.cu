// =============================================================================
// 22_bfloat16x2_packed.cu — SIMD within SIMT (Vectorized Math)
//
// TRICK: Packed 16-bit Math (`__nv_bfloat162`)
//
// Modern GPUs allow you to pack TWO 16-bit floats into a single 32-bit
// hardware register. Special instructions like `__hmul2` and `__hadd2`
// perform math on BOTH numbers in a single clock cycle.
//
// This effectively doubles your math throughput for operations that
// don't require full 32-bit precision.
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "cuda_demo_utils.cuh"

// ═════════════════════════════════════════════════════════════════════════════
// 1. "BEFORE": STANDARD BF16 MATH (One by one)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_bf16_scalar(const __nv_bfloat16* in, __nv_bfloat16* out, int N, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Scalar math: 1 instruction per 16-bit value
        out[idx] = __hmul(in[idx], __float2bfloat16(alpha));
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. "AFTER": PACKED BF16x2 MATH (Two at a time)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_bf16_packed(const __nv_bfloat162* in, __nv_bfloat162* out, int N_half, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N_half) {
        // Create a packed scalar (alpha, alpha)
        __nv_bfloat162 a2 = __floats2bfloat162_rn(alpha, alpha);
        
        // PACKED MATH: 1 instruction processes TWO values!
        out[idx] = __hmul2(in[idx], a2);
    }
}

void run_demo_22_bfloat16x2_packed() {
    print_banner("Demo 22: Packed Bfloat16x2 Math (SIMD within SIMT)");

    const int N = 1 << 26; // 64M elements
    const size_t bytes = N * sizeof(__nv_bfloat16);
    const float alpha = 1.23f;

    __nv_bfloat16 *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    std::printf("  Processing %d BF16 elements (%.2f MiB)\n\n", N, bytes / (double)(1<<20));

    // 1. Scalar Benchmark
    int block = 256;
    int grid = (N + block - 1) / block;
    time_kernel("BEFORE: Scalar BF16 Math (1 per instruction)", [&]() {
        kernel_bf16_scalar<<<grid, block>>>(d_in, d_out, N, alpha);
    }, 5, 20);

    // 2. Packed Benchmark
    // We treat the memory as a pointer to 32-bit packets (__nv_bfloat162)
    int N_half = N / 2;
    int grid_packed = (N_half + block - 1) / block;
    time_kernel("AFTER:  Packed BF16x2 Math (2 per instruction)", [&]() {
        kernel_bf16_packed<<<grid_packed, block>>>((const __nv_bfloat162*)d_in, (__nv_bfloat162*)d_out, N_half, alpha);
    }, 5, 20);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));

    std::printf("\n  Note: Packed math improves performance by reducing instruction count\n");
    std::printf("        and improving memory request alignment (vectorized loads).\n");
}
