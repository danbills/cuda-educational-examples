// =============================================================================
// 16_stream_overlap.cu — Overlapping Copy and Compute
//
// TRICK: `cudaStream_t` & `cudaMemcpyAsync`
//
// The GPU has independent hardware engines for computing, uploading data
// (H2D), and downloading data (D2H). A naive program waits for each step.
//
// By splitting a large task into smaller chunks and assigning them to
// different streams, you can overlap them: while Chunk 2 is computing,
// Chunk 1 is downloading, and Chunk 3 is uploading.
// =============================================================================

#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

__global__ void kernel_heavy_work(float* d_ptr, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float val = d_ptr[idx];
        // Artificial work to make the kernel execution time significant
        for (int i = 0; i < 500; ++i) {
            val = sinf(val) + cosf(val);
        }
        d_ptr[idx] = val;
    }
}

static void demo_stream_overlap() {
    print_banner("Demo 16: Stream Overlap (The Juggler)");

    const int N = 1 << 24; // 16M elements
    const size_t bytes = N * sizeof(float);
    const int num_chunks = 8;
    const int chunk_size = N / num_chunks;
    const size_t chunk_bytes = chunk_size * sizeof(float);

    float *h_in, *h_out;
    float *d_ptr;
    
    // Asynchronous overlap requires PINNED (page-locked) host memory.
    // Standard malloc() memory can be swapped to disk, so the DMA engine
    // cannot safely access it asynchronously.
    CUDA_CHECK(cudaHostAlloc(&h_in, bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_out, bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&d_ptr, bytes));

    const int block_size = 256;
    const int grid_size_chunk = (chunk_size + block_size - 1) / block_size;

    // 1. "BEFORE": Synchronous Execution
    // Entire H2D -> Entire Compute -> Entire D2H
    auto start_sync = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(d_ptr, h_in, bytes, cudaMemcpyHostToDevice));
    kernel_heavy_work<<<(N + 255) / 256, 256>>>(d_ptr, N);
    CUDA_CHECK(cudaMemcpy(h_out, d_ptr, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto stop_sync = std::chrono::high_resolution_clock::now();
    double ms_sync = std::chrono::duration<double, std::milli>(stop_sync - start_sync).count();
    std::printf("  BEFORE: Synchronous (H2D -> Kern -> D2H):    %8.3f ms\n", ms_sync);

    // 2. "AFTER": Asynchronous Pipelined Execution
    // We use multiple streams to overlap the different chunks.
    cudaStream_t streams[num_chunks];
    for (int i = 0; i < num_chunks; ++i) {
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
    }

    auto start_async = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < num_chunks; ++i) {
        int offset = i * chunk_size;
        
        // H2D for chunk i
        CUDA_CHECK(cudaMemcpyAsync(d_ptr + offset, h_in + offset, chunk_bytes, 
                                   cudaMemcpyHostToDevice, streams[i]));
        
        // Compute for chunk i
        kernel_heavy_work<<<grid_size_chunk, block_size, 0, streams[i]>>>(d_ptr + offset, chunk_size);
        
        // D2H for chunk i
        CUDA_CHECK(cudaMemcpyAsync(h_out + offset, d_ptr + offset, chunk_bytes, 
                                   cudaMemcpyDeviceToHost, streams[i]));
    }
    
    for (int i = 0; i < num_chunks; ++i) {
        CUDA_CHECK(cudaStreamSynchronize(streams[i]));
    }
    auto stop_async = std::chrono::high_resolution_clock::now();
    double ms_async = std::chrono::duration<double, std::milli>(stop_async - start_async).count();
    
    std::printf("  AFTER:  Asynchronous (Overlap %d Chunks):    %8.3f ms\n", num_chunks, ms_async);
    std::printf("      -> Speedup: %.2fx\n", ms_sync / ms_async);

    // Cleanup
    for (int i = 0; i < num_chunks; ++i) {
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }
    CUDA_CHECK(cudaFreeHost(h_in));
    CUDA_CHECK(cudaFreeHost(h_out));
    CUDA_CHECK(cudaFree(d_ptr));
}

void run_demo_16_stream_overlap() {
    demo_stream_overlap();
}
