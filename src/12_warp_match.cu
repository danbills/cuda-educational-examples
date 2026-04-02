// =============================================================================
// 12_warp_match.cu — Instant Intra-Warp Deduplication
//
// TRICK: `__match_any_sync`
//
// Modern GPUs (Volta+) can query the state of all threads in a warp
// in a single cycle. `__match_any_sync` asks: "Which other threads in my
// warp have the exact same value as me?"
//
// This is incredibly powerful for deduplicating work, like counting
// hash collisions or electing a leader thread for expensive operations.
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

// ═════════════════════════════════════════════════════════════════════════════
// 1. "BEFORE": SHARED MEMORY ATOMICS
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_atomic_count(const int* values, int* counts, int N) {
    extern __shared__ int s_counts[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Reset shared memory
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        s_counts[i] = 0;
    }
    __syncthreads();

    // Simulating a task: count how many threads have same value [0-31]
    int val = values[idx] % 32;
    atomicAdd(&s_counts[val], 1);
    __syncthreads();

    counts[idx] = s_counts[val];
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. "AFTER": WARP MATCH INTRINSIC (Hardware Magic)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_match_count(const int* values, int* counts, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int val = values[idx] % 32;

    // In a single cycle, get a bitmask of all threads with the same value.
    // No shared memory, no atomics, no serialization!
    unsigned int mask = __match_any_sync(0xFFFFFFFF, val);
    
    // The count is simply the number of set bits in the mask.
    counts[idx] = __popc(mask);
}

void run_demo_12_warp_match() {
    print_banner("Demo 12: Warp Match Deduplication (__match_any_sync)");

    const int N = 1 << 24;
    const size_t bytes = N * sizeof(int);
    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;

    int *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    
    // Fill with random-ish data to create collisions
    time_kernel("BEFORE: Counting via Shared Mem Atomics", [&]() {
        kernel_atomic_count<<<grid_size, block_size, 32 * sizeof(int)>>>(d_in, d_out, N);
    }, 5, 20);

    time_kernel("AFTER:  Counting via __match_any_sync", [&]() {
        kernel_match_count<<<grid_size, block_size>>>(d_in, d_out, N);
    }, 5, 20);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}
