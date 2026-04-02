// =============================================================================
// 14_cuda_graphs.cu — Eliminating CPU Launch Overhead
//
// TRICK: `cudaGraph_t` (Capture & Exec)
//
// Every kernel launch (<<<...>>>) takes ~3-5 microseconds of CPU time.
// If your GPU compute time is also ~3 microseconds, the CPU overhead
// will dominate.
//
// CUDA Graphs allow you to "capture" a sequence of operations once,
// upload them to the GPU's command processor, and launch the whole sequence
// repeatedly with a single CPU instruction.
// =============================================================================

#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

__global__ void kernel_tiny_step(float* d_ptr, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        d_ptr[idx] += 1.0f;
    }
}

static void demo_cuda_graphs() {
    print_banner("Demo 14: CUDA Graphs (Launch Overhead Elimination)");

    const int N = 1024;
    const size_t bytes = N * sizeof(float);
    const int num_steps = 100;

    float *d_ptr;
    CUDA_CHECK(cudaMalloc(&d_ptr, bytes));
    CUDA_CHECK(cudaMemset(d_ptr, 0, bytes));

    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;

    // 1. "BEFORE": Traditional CPU for-loop launch
    // The CPU must talk to the driver 100 times.
    auto start_sync = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < num_steps; ++i) {
        kernel_tiny_step<<<grid_size, block_size>>>(d_ptr, N);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto stop_sync = std::chrono::high_resolution_clock::now();
    double ms_sync = std::chrono::duration<double, std::milli>(stop_sync - start_sync).count();

    std::printf("  BEFORE: 100 Sequential Launches (CPU loop):  %8.3f ms\n", ms_sync);

    // 2. "AFTER": CUDA Graph Capture & Exec
    // We capture the sequence into a graph, instantiate it, and launch it once.
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Capture the 100 launches into a graph
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < num_steps; ++i) {
        kernel_tiny_step<<<grid_size, block_size, 0, stream>>>(d_ptr, N);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

    // Instantiate (this is where the driver prepares the GPU-side command buffer)
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0));

    auto start_graph = std::chrono::high_resolution_clock::now();
    // A single CPU instruction launches all 100 kernels!
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto stop_graph = std::chrono::high_resolution_clock::now();
    double ms_graph = std::chrono::duration<double, std::milli>(stop_graph - start_graph).count();

    std::printf("  AFTER:  Captured CUDA Graph (1 launch):      %8.3f ms\n", ms_graph);
    std::printf("      -> Speedup: %.2fx\n", ms_sync / ms_graph);

    // Cleanup
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_ptr));
}

void run_demo_14_cuda_graphs() {
    demo_cuda_graphs();
}
