// =============================================================================
// 10_dimension_penalty.cu — Suboptimal Dimensions and Performance Penalties
//
// This demo illustrates two major performance cliffs in CUDA programming
// caused by poorly chosen thread block dimensions:
//
// A. Uncoalesced Memory Accesses (Bad 2D Block Shapes)
//    When a block's fastest-varying dimension (threadIdx.x) is not a multiple
//    of 32, a single warp (32 threads) spans multiple rows of memory. This
//    forces the GPU memory controller to issue multiple distinct memory
//    transactions for a single warp instruction, drastically reducing bandwidth.
//
// B. Warp Underutilization (Idle Threads)
//    The SM scheduler always issues threads in groups of 32 (warps). If a
//    block size is not a multiple of 32, the final warp in every block will
//    have inactive lanes. Those inactive lanes still consume registers and
//    SM slots, wasting computational resources and reducing overall occupancy.
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

// ═════════════════════════════════════════════════════════════════════════════
// A. MEMORY COALESCING PENALTY (2D MATRIX COPY)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void copy_matrix_2d(const float* in, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        out[idx] = in[idx];
    }
}

static void demo_uncoalesced_memory() {
    print_banner("A. Memory Coalescing Penalty (Bad Block Shapes)");

    const int width = 8192;
    const int height = 8192;
    const size_t bytes = width * height * sizeof(float);

    std::printf("  Copying %d x %d float matrix (%.2f MiB)\n\n",
                width, height, bytes / (double)(1<<20));

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemset(d_in, 0, bytes));

    // We keep the number of threads per block identical (256 threads)
    // so occupancy remains the same. Only the *shape* changes.

    auto run_copy = [&](dim3 block, const char* label) {
        dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);

        float ms = time_kernel(label, [&]() {
            copy_matrix_2d<<<grid, block>>>(d_in, d_out, width, height);
        }, 5, 20);

        // Theoretical bandwidth calculation: 1 read + 1 write
        double bw = (2.0 * bytes) / (ms * 1e6); // GB/s
        std::printf("      -> Effective Bandwidth: %6.1f GB/s\n", bw);
    };

    // Optimal: x is a multiple of 32. 32 contiguous threads read 32 contiguous floats.
    // 1 warp = 1 128-byte memory transaction.
    run_copy(dim3(32, 8), "Optimal: dim3(32, 8)");

    // Suboptimal: x is 16. A warp (32 threads) spans 2 rows of 16 threads.
    // 1 warp = 2 distinct 64-byte memory transactions.
    run_copy(dim3(16, 16), "Suboptimal: dim3(16, 16)");

    // Terrible: x is 8. A warp spans 4 rows of 8 threads.
    // 1 warp = 4 distinct 32-byte memory transactions.
    run_copy(dim3(8, 32), "Terrible: dim3(8, 32)");

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

// ═════════════════════════════════════════════════════════════════════════════
// B. WARP UNDERUTILIZATION (IDLE THREADS)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void compute_bound_kernel(float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Artificial compute-bound loop to magnify the cost of wasted SM resources
    float val = (float)idx;
    for (int i = 0; i < 5000; ++i) {
        val = val * 1.0001f + 0.0001f;
    }
    out[idx] = val;
}

static void demo_warp_underutilization() {
    print_banner("B. Warp Underutilization (Idle Threads)");

    // Choose N such that grid overhead is negligible and SMs are fully loaded
    const int N = 10000000;
    const size_t bytes = N * sizeof(float);

    std::printf("  Running compute-bound kernel on %d elements\n\n", N);

    float *d_out;
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    auto run_compute = [&](int block_size, const char* label) {
        // Calculate waste: 
        // hardware threads allocated = ceiling(block_size / 32) * 32
        int hardware_threads = ((block_size + 31) / 32) * 32;
        int wasted = hardware_threads - block_size;
        float waste_pct = (wasted / (float)hardware_threads) * 100.0f;

        char buf[128];
        std::sprintf(buf, "%s (block size: %3d, waste: %4.1f%%)", label, block_size, waste_pct);

        int grid_size = (N + block_size - 1) / block_size;

        time_kernel(buf, [&]() {
            compute_bound_kernel<<<grid_size, block_size>>>(d_out, N);
        }, 2, 5);
    };

    // Good: exactly 8 warps. 256 hardware threads, 256 active threads.
    run_compute(256, "Good Shape");

    // Bad: requires 8 warps (256 hardware threads), but 31 are idle in every block.
    run_compute(225, "Bad Shape ");

    // Ugly: requires 2 warps (64 hardware threads), but 31 are idle in every block.
    // Almost half the computational power of the GPU is wasted.
    run_compute(33,  "Ugly Shape");

    CUDA_CHECK(cudaFree(d_out));
}

// ═════════════════════════════════════════════════════════════════════════════
// ENTRY POINT
// ═════════════════════════════════════════════════════════════════════════════
void run_demo_10_dimension_penalty() {
    print_banner("Demo 10: Dimension Penalties");
    demo_uncoalesced_memory();
    demo_warp_underutilization();
}
