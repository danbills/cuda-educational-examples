// =============================================================================
// 11_async_copy.cu — Ampere Hardware-Accelerated Asynchronous Memory Copy
//
// TRICK: `cp.async` (C++: `cuda::memcpy_async`)
//
// Traditionally, moving data from Global (VRAM) to Shared Memory (SRAM)
// requires threads to load data into a register, then store it to shared
// memory. This burns registers and stalls the thread on every cycle.
//
// Ampere's Asynchronous Copy allows the GPU to move data directly from
// Global to Shared Memory, BYPASSING the register file entirely. This leaves
// the threads free to perform compute while the hardware handles the DMA.
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cooperative_groups.h>
#include "cuda_demo_utils.cuh"

namespace cg = cooperative_groups;

// ═════════════════════════════════════════════════════════════════════════════
// 1. "BEFORE": TRADITIONAL LOAD/STORE
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_sync_copy(const float* in, float* out, int N) {
    extern __shared__ float s_mem[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx < N) {
        s_mem[tid] = in[idx];
    }
    
    __syncthreads();

    if (idx < N) {
        out[idx] = s_mem[tid] * 2.0f;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. "AFTER": ASYNCHRONOUS COPY (Ampere Hardware DMA)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_async_copy(const float* in, float* out, int N) {
    extern __shared__ float s_mem[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    #if __CUDA_ARCH__ >= 800
    // Use the modern barrier initialization
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    if (tid == 0) {
        init(&bar, blockDim.x);
    }
    __syncthreads();

    if (idx < N) {
        // Correct usage: pass the thread group, not just the index.
        // For individual threads, we use a tile of size 1.
        auto group = cg::this_thread_block();
        cuda::memcpy_async(group, &s_mem[tid], &in[idx], sizeof(float), bar);
    }
    
    bar.arrive_and_wait();

    if (idx < N) {
        out[idx] = s_mem[tid] * 2.0f;
    }
    #else
    if (tid == 0 && blockIdx.x == 0) printf("  [ERROR] Kernel requires sm_80+\n");
    #endif
}

void run_demo_11_async_copy() {
    print_banner("Demo 11: Asynchronous Memory Copy (cp.async)");

    const int N = 1 << 24; 
    const size_t bytes = N * sizeof(float);
    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemset(d_in, 0, bytes));

    std::printf("  Processing %d elements (%.2f MiB)\n\n", N, bytes / (double)(1<<20));

    time_kernel("BEFORE: Traditional Synchronous Load", [&]() {
        kernel_sync_copy<<<grid_size, block_size, block_size * sizeof(float)>>>(d_in, d_out, N);
    }, 5, 20);

    time_kernel("AFTER:  Asynchronous cp.async Load", [&]() {
        kernel_async_copy<<<grid_size, block_size, block_size * sizeof(float)>>>(d_in, d_out, N);
    }, 5, 20);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}
