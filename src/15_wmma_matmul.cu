// =============================================================================
// 15_wmma_matmul.cu — Warp-Level Tensor Core Matrix Multiplication
//
// TRICK: `nvcuda::wmma`
//
// While cuBLAS (Demo 06) is the industry standard, you can directly
// program the Tensor Cores in your own custom kernels using the
// WMMA (Warp Matrix Multiply-Accumulate) API.
//
// A single warp loads a 16x16 chunk of data into special "fragment"
// registers, performs a hardware-accelerated matrix multiply in a
// single instruction, and stores the result back to memory.
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include <mma.h>
#include "cuda_demo_utils.cuh"

using namespace nvcuda;

// WMMA requires specific tile sizes (16x16x16 is the standard for FP16/FP32).
const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 16;

// ═════════════════════════════════════════════════════════════════════════════
// 1. "BEFORE": STANDARD FP32 FMA KERNEL (CUDA Cores)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_fma_matmul(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += A[row * N + i] * B[i * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. "AFTER": WARP-LEVEL WMMA TENSOR CORE KERNEL
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_wmma_matmul(const __half* A, const __half* B, float* C, int N) {
    // Each warp processes a 16x16 tile of the output matrix C.
    // The grid should be divided by 16 in both dimensions.
    int warp_row = (blockIdx.y * blockDim.y + threadIdx.y) / 32;
    int warp_col = (blockIdx.x * blockDim.x + threadIdx.x);

    // Declare WMMA fragments (hardware-mapped registers)
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    // Initialize the accumulator to zero
    wmma::fill_fragment(c_frag, 0.0f);

    // Loop over the K-dimension in steps of 16
    for (int i = 0; i < N; i += WMMA_K) {
        int a_row = warp_row * WMMA_M;
        int a_col = i;
        int b_row = i;
        int b_col = warp_col * WMMA_N;

        if (a_row < N && a_col < N && b_row < N && b_col < N) {
            // Load tiles from global memory into fragments
            wmma::load_matrix_sync(a_frag, A + (a_row * N + a_col), N);
            wmma::load_matrix_sync(b_frag, B + (b_row * N + b_col), N);

            // TENSOR CORE INSTRUCTION: Perform the 16x16x16 MMA
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }

    // Store the final 16x16 result fragment back to global memory
    int c_row = warp_row * WMMA_M;
    int c_col = warp_col * WMMA_N;
    if (c_row < N && c_col < N) {
        wmma::store_matrix_sync(C + (c_row * N + c_col), c_frag, N, wmma::mem_row_major);
    }
}

void run_demo_15_wmma_matmul() {
    print_banner("Demo 15: Warp-Level WMMA (Tensor Cores)");

    const int N = 2048;
    const size_t bytes_f32 = N * N * sizeof(float);
    const size_t bytes_f16 = N * N * sizeof(__half);

    float *d_A_f32, *d_B_f32, *d_C_f32;
    __half *d_A_f16, *d_B_f16;
    
    CUDA_CHECK(cudaMalloc(&d_A_f32, bytes_f32));
    CUDA_CHECK(cudaMalloc(&d_B_f32, bytes_f32));
    CUDA_CHECK(cudaMalloc(&d_C_f32, bytes_f32));
    CUDA_CHECK(cudaMalloc(&d_A_f16, bytes_f16));
    CUDA_CHECK(cudaMalloc(&d_B_f16, bytes_f16));

    std::printf("  MatMul shape: %d x %d x %d\n", N, N, N);

    // 1. "BEFORE": FP32 CUDA Core MatMul
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    time_kernel("BEFORE: Standard FP32 CUDA Core FMA", [&]() {
        kernel_fma_matmul<<<grid, block>>>(d_A_f32, d_B_f32, d_C_f32, N);
    }, 2, 5);

    // 2. "AFTER": FP16/FP32 WMMA Tensor Core MatMul
    // For WMMA, the block size must be a multiple of the warp size (32).
    // Each warp handles a 16x16 tile.
    dim3 block_wmma(32, 4); // 4 warps per block
    dim3 grid_wmma((N + WMMA_N - 1) / WMMA_N, (N + (WMMA_M * 4) - 1) / (WMMA_M * 4));
    
    time_kernel("AFTER:  Custom WMMA Tensor Core Kernel", [&]() {
        kernel_wmma_matmul<<<grid_wmma, block_wmma>>>(d_A_f16, d_B_f16, d_C_f32, N);
    }, 2, 5);

    CUDA_CHECK(cudaFree(d_A_f32));
    CUDA_CHECK(cudaFree(d_B_f32));
    CUDA_CHECK(cudaFree(d_C_f32));
    CUDA_CHECK(cudaFree(d_A_f16));
    CUDA_CHECK(cudaFree(d_B_f16));
}
