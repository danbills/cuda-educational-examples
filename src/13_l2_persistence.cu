// =============================================================================
// 13_l2_persistence.cu — L2 Cache Residency and Persistence
//
// TRICK: `cudaStreamSetAttribute` with `cudaStreamAttributeL2AccessPolicyWindow`
//
// GPU L2 cache is usually managed by a Least Recently Used (LRU) policy.
// If you access a large dataset that exceeds the L2 size, the cache
// "thrashes" — every new line evicts an old one that you likely needed.
//
// Ampere (sm_80+) allows you to set aside a portion of the L2 cache as
// "Persistent". Data accessed through a persistent window is prioritized
// and won't be evicted by other random LRU accesses.
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include "cuda_demo_utils.cuh"

__global__ void kernel_repeated_read(const float* in, float* out, int N, int iterations) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < iterations; ++i) {
        sum += in[idx];
    }
    out[idx] = sum;
}

void run_demo_13_l2_persistence() {
    print_banner("Demo 13: L2 Cache Persistence (sm_80+)");

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    
    const size_t l2_size = prop.l2CacheSize;
    // Buffer size 1.5x L2 size to ensure thrashing in LRU
    const size_t buffer_size = (l2_size * 3) / 2; 
    const int N = buffer_size / sizeof(float);

    std::printf("  L2 Cache Size: %.2f MiB\n", l2_size / (double)(1<<20));
    std::printf("  Buffer Size  : %.2f MiB (forcing thrashing)\n\n", buffer_size / (double)(1<<20));

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, buffer_size));
    CUDA_CHECK(cudaMalloc(&d_out, buffer_size));
    CUDA_CHECK(cudaMemset(d_in, 0, buffer_size));

    const int iterations = 100; // Increased iterations to magnify L2 impact
    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;

    // 1. "BEFORE": Default LRU Policy
    time_kernel("BEFORE: Default LRU Cache Policy", [&]() {
        kernel_repeated_read<<<grid_size, block_size>>>(d_in, d_out, N, iterations);
    }, 2, 5);

    // 2. "AFTER": Persistent L2 Window
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Setup the L2 access policy
    cudaStreamAttrValue val;
    val.accessPolicyWindow.base_ptr = d_in;
    val.accessPolicyWindow.num_bytes = buffer_size;
    val.accessPolicyWindow.hitRatio = 1.0f; 
    val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;

    // Apply to the stream
    CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &val));

    time_kernel("AFTER:  Persistent L2 Cache Window", [&]() {
        kernel_repeated_read<<<grid_size, block_size, 0, stream>>>(d_in, d_out, N, iterations);
    }, 2, 5);

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}
