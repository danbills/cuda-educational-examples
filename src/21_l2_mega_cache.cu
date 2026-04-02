// =============================================================================
// 21_l2_mega_cache.cu — The 72MB "Mega-Cache" Performance Cliff
//
// TRICK: L2 Residency Maximization
//
// The RTX 3070 Ti (Ampere) has 4MB of L2 cache.
// The RTX 4090 (Ada Lovelace) has 72MB of L2 cache.
//
// When a dataset fits in L2, memory bandwidth is measured in Terabytes/sec.
// When it doesn't, we drop to VRAM speeds (~600 GB/s).
//
// This demo sweeps through dataset sizes to find the "Cliff" where 
// performance suddenly crashes.
// =============================================================================

#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

__global__ void kernel_random_access(const float* in, float* out, const int* indices, int N, int iterations) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 256) return; // Use few threads to emphasize cache hit latency

    float sum = 0.0f;
    for (int i = 0; i < iterations; ++i) {
        // Random-ish access to stress the cache
        int idx = indices[(tid + i) % N];
        sum += in[idx];
    }
    out[tid] = sum;
}

void run_test(size_t working_set_mib) {
    size_t N = (working_set_mib * 1024 * 1024) / sizeof(float);
    size_t bytes = N * sizeof(float);

    float *d_in, *d_out;
    int *d_indices;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_indices, N * sizeof(int)));

    // Initialize indices for a pseudo-random stride
    std::vector<int> h_indices(N);
    for(int i=0; i<N; ++i) h_indices[i] = (i * 13) % N;
    CUDA_CHECK(cudaMemcpy(d_indices, h_indices.data(), N * sizeof(int), cudaMemcpyHostToDevice));

    const int iterations = 100000;
    
    float ms = time_kernel(nullptr, [&]() {
        kernel_random_access<<<1, 256>>>(d_in, d_out, d_indices, (int)N, iterations);
    }, 2, 5);

    // Latency calculation: time per access
    double ns_per_access = (ms * 1e6) / (double)iterations;
    
    std::printf("  %4zu MiB Set  |  %8.3f ms  |  %6.1f ns/access  |  %s\n", 
                working_set_mib, ms, ns_per_access,
                (ns_per_access < 50.0) ? "CACHE HIT" : "VRAM TRIP");

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_indices));
}

void run_demo_21_l2_mega_cache() {
    print_banner("Demo 21: The 72MB L2 Mega-Cache Cliff");
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("  Current GPU L2 Cache: %.2f MiB\n\n", prop.l2CacheSize / (double)(1<<20));
    std::printf("  %-14s | %-12s | %-16s | %s\n", "Working Set", "Total Time", "Latency", "Status");
    std::printf("  ---------------------------------------------------------------\n");

    // Sizes to test
    std::vector<size_t> sizes = {2, 16, 64, 128};

    for (size_t size : sizes) {
        run_test(size);
    }

    std::printf("\n  Note: On the 3070 Ti, performance will drop after 4 MiB.\n");
    std::printf("        On the 4090, performance stays flat until 72 MiB!\n");
}
