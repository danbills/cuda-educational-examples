// =============================================================================
// main.cu — CUDA Architecture Educational Demo — Entry Point
//
// Runs all five demo modules in sequence.  Each module is compiled as a
// separate translation unit (OBJECT library in CMake) and contributes a
// run_demo_NN() function linked into this executable.
//
// Build:
//   mkdir build && cd build
//   cmake .. -DCMAKE_BUILD_TYPE=Release
//   cmake --build . -j$(nproc)
//   ./cuda_demo
//
// Optional analysis tools (all ship with the CUDA toolkit at /opt/cuda/bin):
//   /opt/cuda/bin/compute-sanitizer ./cuda_demo      # memory/race checker
//   /opt/cuda/bin/ncu --set full ./cuda_demo         # Nsight Compute profiler
//   /opt/cuda/bin/nsys profile --stats=true ./cuda_demo
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

// Forward declarations — each is defined in its own .cu file.
void run_demo_01_device_properties();
void run_demo_02_thread_indexing();
void run_demo_03_warps_and_sms();
void run_demo_04_memory_hierarchy();
void run_demo_05_occupancy();
void run_demo_06_cublas_matmul();
void run_demo_07_batched_inference();
void run_demo_08_fused_ops();
void run_demo_09_int8_fp8();
void run_demo_10_dimension_penalty();
void run_demo_11_async_copy();
void run_demo_12_warp_match();
void run_demo_13_l2_persistence();
void run_demo_14_cuda_graphs();
void run_demo_15_wmma_matmul();
void run_demo_16_stream_overlap();
void run_demo_17_texture_memory();
void run_demo_18_wmma_fusion();
void run_demo_19_tiled_wmma();
void run_demo_20_fp8_tensor_cores();
void run_demo_21_l2_mega_cache();
void run_demo_22_bfloat16x2_packed();

int main() {
    // ── Select GPU 0 and print a quick identity banner ────────────────────
    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::printf("\n");
    for (int i = 0; i < 72; ++i) std::putchar('=');
    std::printf("\n  CUDA Architecture Educational Demo\n");
    std::printf("  Device : %s\n", prop.name);
    std::printf("  Compute: %d.%d  |  SMs: %d  |  CUDA Runtime: %d.%d\n",
        prop.major, prop.minor, prop.multiProcessorCount,
        CUDART_VERSION / 1000, (CUDART_VERSION % 1000) / 10);
    for (int i = 0; i < 72; ++i) std::putchar('=');
    std::printf("\n");

    // ── Run all demos ─────────────────────────────────────────────────────
    run_demo_01_device_properties();
    run_demo_02_thread_indexing();
    run_demo_03_warps_and_sms();
    run_demo_04_memory_hierarchy();
    run_demo_05_occupancy();
    run_demo_06_cublas_matmul();
    run_demo_07_batched_inference();
    run_demo_08_fused_ops();
    run_demo_09_int8_fp8();
    run_demo_10_dimension_penalty();
    run_demo_11_async_copy();
    run_demo_12_warp_match();
    run_demo_13_l2_persistence();
    run_demo_14_cuda_graphs();
    run_demo_15_wmma_matmul();
    run_demo_16_stream_overlap();
    run_demo_17_texture_memory();
    run_demo_18_wmma_fusion();
    run_demo_19_tiled_wmma();
    run_demo_20_fp8_tensor_cores();
    run_demo_21_l2_mega_cache();
    run_demo_22_bfloat16x2_packed();

    // ── Architectural Survey (Hopper/Blackwell Only) ──────────────────────
    print_banner("Architectural Survey: Hopper & Blackwell Hardware Primitives");
    std::printf("  These features require sm_90 (Hopper H100) or sm_100 (Blackwell):\n\n");
    std::printf("  1. Distributed Shared Memory (DSMEM)\n");
    std::printf("     Allows blocks in a cluster to directly read/write each other's\n");
    std::printf("     shared memory via high-speed hardware fabric. No VRAM required.\n\n");
    std::printf("  2. Tensor Memory Accelerator (TMA)\n");
    std::printf("     A dedicated hardware unit for moving multidimensional data tiles\n");
    std::printf("     asynchronously between VRAM and Shared Memory. Handles boundary\n");
    std::printf("     checks and zero-padding in hardware.\n\n");

    // ── Clean shutdown ────────────────────────────────────────────────────
    // cudaDeviceReset() tears down the CUDA context: frees all device
    // memory, destroys streams/events, and flushes any pending printf output
    // from device code.  Always call it before exit in educational code so
    // leak-detection tools (valgrind, compute-sanitizer) get a clean report.
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaDeviceReset());

    std::printf("\nAll demos completed successfully.\n\n");
    return 0;
}


