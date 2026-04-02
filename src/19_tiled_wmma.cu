// =============================================================================
// 19_tiled_wmma.cu — Industrial-Grade Shared Memory Tiling
//
// THE TRICK: Shared Memory Block Tiling (The "Holy Grail" of CUDA)
//
// In previous WMMA demos, every warp fetched its own data from Global Memory.
// This redundant fetching wastes 90% of VRAM bandwidth.
//
// In this demo, we implement a "Tiled" approach:
// 1. A Thread Block (e.g., 64x64 output) fetches a chunk of Matrix A and B.
// 2. The block stores these chunks in fast Shared Memory (SRAM) ONCE.
// 3. All warps in the block perform their math using that Shared Memory.
// 4. This reduces Global Memory traffic by an order of magnitude.
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include <mma.h>
#include "cuda_demo_utils.cuh"

using namespace nvcuda;

// Tile configurations
const int M = 4096;
const int N = 4096;
const int K = 4096;

const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 16;

// Block Tiling: Each thread block computes a 64x64 chunk of the output
const int BLOCK_COL_TILES = 4; // 4 * 16 = 64
const int BLOCK_ROW_TILES = 4; // 4 * 16 = 64

// Warp Tiling: Each warp in the block computes a 32x32 chunk (2x2 WMMA tiles)
const int WARP_COL_TILES = 2;
const int WARP_ROW_TILES = 2;

// ═════════════════════════════════════════════════════════════════════════════
// TILED WMMA KERNEL
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_tiled_wmma(const __half* A, const __half* B, float* C) {
    // Shared memory for tiles of A and B
    // We fetch a 64x16 tile of A and 16x64 tile of B in each "K-step"
    __shared__ __half s_A[64][16];
    __shared__ __half s_B[16][64];

    // Identify warp and its position within the block's 64x64 output
    int warp_id = threadIdx.y; 
    int lane_id = threadIdx.x; // 0-31

    // Mapping 4 warps to 4 quadrants of the 64x64 block
    // Warp 0: (0,0), Warp 1: (0,32), Warp 2: (32,0), Warp 3: (32,32)
    int warp_row_offset = (warp_id / 2) * 32;
    int warp_col_offset = (warp_id % 2) * 32;

    // Accumulator fragments for this warp (2x2 = 4 fragments total)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[WARP_ROW_TILES][WARP_COL_TILES];
    
    for(int i=0; i<WARP_ROW_TILES; i++)
        for(int j=0; j<WARP_COL_TILES; j++)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    // Global memory offsets for this block
    int block_row = blockIdx.y * 64;
    int block_col = blockIdx.x * 64;

    // Loop over the entire K dimension in steps of 16
    for (int k_step = 0; k_step < K; k_step += 16) {
        
        // 1. COOPERATIVE LOAD: Move data from Global -> Shared Memory
        // Each warp (32 threads) loads 1/4 of the required shared memory tiles
        // Total threads in block = 128. Total elements to load = 64*16 + 16*64 = 2048.
        // Elements per thread = 16.
        int tid = warp_id * 32 + lane_id;
        
        // Load s_A (64 rows x 16 cols)
        for (int i = 0; i < 8; ++i) { // 128 threads * 8 = 1024 elements
            int element_idx = tid + i * 128;
            int r = element_idx / 16;
            int c = element_idx % 16;
            s_A[r][c] = A[(block_row + r) * K + (k_step + c)];
        }
        
        // Load s_B (16 rows x 64 cols)
        for (int i = 0; i < 8; ++i) {
            int element_idx = tid + i * 128;
            int r = element_idx / 64;
            int c = element_idx % 64;
            s_B[r][c] = B[(k_step + r) * N + (block_col + c)];
        }

        // Wait for all threads to finish loading
        __syncthreads();

        // 2. COMPUTE: Use Tensor Cores on the Shared Memory data
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;

        for (int i = 0; i < WARP_ROW_TILES; i++) {
            // Load A fragment from Shared Memory
            wmma::load_matrix_sync(a_frag, &s_A[warp_row_offset + i*16][0], 16);
            for (int j = 0; j < WARP_COL_TILES; j++) {
                // Load B fragment from Shared Memory
                wmma::load_matrix_sync(b_frag, &s_B[0][warp_col_offset + j*16], 64);
                // Multiply
                wmma::mma_sync(c_frag[i][j], a_frag, b_frag, c_frag[i][j]);
            }
        }

        // Wait for all warps to finish computing before loading the next K-tile into smem
        __syncthreads();
    }

    // 3. STORE: Write the final 32x32 results back to Global VRAM
    for (int i = 0; i < WARP_ROW_TILES; i++) {
        for (int j = 0; j < WARP_COL_TILES; j++) {
            int out_r = block_row + warp_row_offset + i*16;
            int out_c = block_col + warp_col_offset + j*16;
            wmma::store_matrix_sync(C + (out_r * N + out_c), c_frag[i][j], N, wmma::mem_row_major);
        }
    }
}

void run_demo_19_tiled_wmma() {
    print_banner("Demo 19: Tiled Shared Memory WMMA (Industrial Grade)");

    const size_t bytes_f32 = (size_t)M * N * sizeof(float);
    const size_t bytes_f16 = (size_t)M * K * sizeof(__half);

    __half *d_A, *d_B;
    float *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_f16));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_f16));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_f32));

    std::printf("  Matrix Shape: %d x %d x %d\n", M, K, N);
    std::printf("  Tiling Strategy: 64x64 Block Tiles / 32x32 Warp Tiles\n\n");

    // Block: 4 warps (32 threads per warp)
    dim3 block(32, 4);
    // Grid: Enough 64x64 blocks to cover the 4096x4096 matrix
    dim3 grid(N / 64, M / 64);

    time_kernel("AFTER:  Tiled Shared Memory WMMA", [&]() {
        kernel_tiled_wmma<<<grid, block>>>(d_A, d_B, d_C);
    }, 2, 5);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}
