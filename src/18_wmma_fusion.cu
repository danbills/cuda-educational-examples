// =============================================================================
// 18_wmma_fusion.cu — Fully Fused Deep Learning Layer (WMMA)
//
// TRICK: Opaque Fragment Manipulation & Shared Memory Broadcast
//
// In Deep Learning, a standard layer is: MatMul -> Add Bias -> ReLU.
// Doing this in separate kernels wastes massive amounts of memory bandwidth.
// 
// By leveraging WMMA, we can compute the MatMul in Tensor Cores, and before
// writing the result to VRAM, we can add the Bias and apply ReLU directly 
// to the hardware registers (`wmma::fragment`). This keeps the data entirely
// on-chip, perfectly maximizing bandwidth!
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include <mma.h>
#include "cuda_demo_utils.cuh"

using namespace nvcuda;

const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 16;

// ═════════════════════════════════════════════════════════════════════════════
// 1. "BEFORE": UNFUSED PIPELINE (MatMul -> VRAM -> Bias/ReLU)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_wmma_unfused(const __half* A, const __half* B, float* C, int N) {
    int tile_row = blockIdx.y * blockDim.y + threadIdx.y;
    int tile_col = blockIdx.x;

    int c_row = tile_row * WMMA_M;
    int c_col = tile_col * WMMA_N;
    if (c_row >= N || c_col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    for (int i = 0; i < N; i += WMMA_K) {
        wmma::load_matrix_sync(a_frag, A + (c_row * N + i), N);
        wmma::load_matrix_sync(b_frag, B + (i * N + c_col), N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(C + (c_row * N + c_col), c_frag, N, wmma::mem_row_major);
}

__global__ void kernel_bias_relu_epilogue(float* C, const float* bias, int N) {
    // 1D grid layout for the epilogue to match standard CUDA mapping
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * N) {
        int col = idx % N;
        float val = C[idx] + bias[col];
        C[idx] = fmaxf(val, 0.0f);
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. "AFTER": NINJA WMMA FUSION (MatMul+Bias+ReLU in 1 Pass)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_wmma_fused(const __half* A, const __half* B, float* C, const float* bias, int N) {
    int tile_row = blockIdx.y * blockDim.y + threadIdx.y;
    int tile_col = blockIdx.x;
    
    int c_row = tile_row * WMMA_M;
    int c_col = tile_col * WMMA_N;
    if (c_row >= N || c_col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

    // THE BIAS TRICK: Broadcast 1D bias into a 16x16 shared memory tile
    __shared__ float s_bias[4][16][16]; // blockDim.y == 4 warps
    
    int warp_id = threadIdx.y;
    int lane_id = threadIdx.x; // 0 to 31
    
    // 256 elements per 16x16 tile / 32 threads = 8 elements to initialize per thread
    for (int i = 0; i < 8; ++i) {
        int idx = i * 32 + lane_id;
        int r = idx / 16;
        int c = idx % 16;
        // Every row in the tile gets the same column bias
        s_bias[warp_id][r][c] = bias[c_col + c]; 
    }
    __syncwarp();

    // Load the broadcasted bias directly into the accumulator fragment!
    wmma::load_matrix_sync(c_frag, &s_bias[warp_id][0][0], 16, wmma::mem_row_major);

    // TENSOR CORE MATMUL
    for (int i = 0; i < N; i += WMMA_K) {
        wmma::load_matrix_sync(a_frag, A + (c_row * N + i), N);
        wmma::load_matrix_sync(b_frag, B + (i * N + c_col), N);
        // c_frag automatically accumulates on top of the bias we just loaded!
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // THE ACTIVATION TRICK: Apply ReLU directly to the opaque hardware registers
    for (int i = 0; i < c_frag.num_elements; ++i) {
        c_frag.x[i] = fmaxf(c_frag.x[i], 0.0f);
    }

    // Store the final fused result to VRAM once
    wmma::store_matrix_sync(C + (c_row * N + c_col), c_frag, N, wmma::mem_row_major);
}

void run_demo_18_wmma_fusion() {
    print_banner("Demo 18: Custom WMMA Epilogue Fusion (Deep Learning)");

    const int N = 4096; // 4K x 4K matrix
    const size_t bytes_f32 = N * N * sizeof(float);
    const size_t bytes_f16 = N * N * sizeof(__half);
    const size_t bias_bytes = N * sizeof(float);

    float *d_C, *d_bias;
    __half *d_A, *d_B;
    
    CUDA_CHECK(cudaMalloc(&d_A, bytes_f16));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_f16));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_f32));
    CUDA_CHECK(cudaMalloc(&d_bias, bias_bytes));

    std::printf("  Layer Shape: %d x %d x %d\n", N, N, N);
    std::printf("  Operation  : (A * B) + Bias + ReLU\n\n");

    // Configuration
    dim3 block_wmma(32, 4); // 4 warps per block
    dim3 grid_wmma((N + 15) / 16, (N + 63) / 64); // 1 tile in X, 4 tiles in Y per block

    dim3 block_epi(256);
    dim3 grid_epi((N * N + 255) / 256);

    time_kernel("BEFORE: Unfused Pipeline (MatMul -> VRAM -> Epilogue)", [&]() {
        kernel_wmma_unfused<<<grid_wmma, block_wmma>>>(d_A, d_B, d_C, N);
        kernel_bias_relu_epilogue<<<grid_epi, block_epi>>>(d_C, d_bias, N);
    }, 2, 5);

    time_kernel("AFTER:  Ninja Fused Pipeline (1-Pass Register Math)", [&]() {
        kernel_wmma_fused<<<grid_wmma, block_wmma>>>(d_A, d_B, d_C, d_bias, N);
    }, 2, 5);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_bias));
}
