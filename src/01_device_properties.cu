// =============================================================================
// 01_device_properties.cu — GPU Hardware Introspection
//
// LESSON: Every architectural limit of a CUDA GPU is queryable at runtime
// through the cudaDeviceProp struct and cudaDeviceGetAttribute().  Writing
// code that reads these values and adapts its block/grid configuration is
// the correct approach; hardcoding magic numbers leads to code that silently
// misbehaves on a different GPU.
//
// This demo:
//   1. Dumps every architecturally meaningful field of cudaDeviceProp,
//      organised into logical groups with explanatory comments.
//   2. Launches a trivial kernel that uses device-side printf to prove the
//      GPU can observe its own launch configuration at runtime.
//
// Hardware context (RTX 3070 Ti, sm_86):
//   Architecture : Ampere GA104
//   SMs          : 48
//   CUDA cores   : 48 × 128 = 6144   (4 warp schedulers × 32 cores per SM)
//   Warp size    : 32 threads
//   Max warps/SM : 48   (= 1536 max threads/SM ÷ 32)
//   Shared mem   : 48 KB/block default, 100 KB opt-in (Ampere carve-out)
//   Register file: 65536 32-bit registers per SM
//   Global mem   : 8 GiB GDDR6X, 256-bit bus
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

// ─────────────────────────────────────────────────────────────────────────────
// device_self_report_kernel
//
// A single-thread kernel that calls device-side printf.
//
// Key point: every thread can read the six built-in CUDA variables even from
// inside the kernel.  This proves the hardware makes them available as
// hardware registers, not as function arguments:
//
//   threadIdx  — thread index within its block  (x, y, z)
//   blockIdx   — block index within the grid    (x, y, z)
//   blockDim   — size of each block             (x, y, z)
//   gridDim    — size of the grid in blocks     (x, y, z)
//
// Device printf notes:
//   • Output goes to a ring buffer in device global memory (default 1 MB).
//   • The buffer is flushed to stdout during cudaDeviceSynchronize(),
//     cudaStreamSynchronize(), or cudaDeviceReset().
//   • Print order is non-deterministic across threads/blocks.
// ─────────────────────────────────────────────────────────────────────────────
__global__ void device_self_report_kernel() {
    // This kernel is launched with <<<1, 1>>> so all six dim values are
    // predictable — good for a controlled first demo.
    printf("  [device printf] threadIdx=(%u,%u,%u)  blockIdx=(%u,%u,%u)\n"
           "                  blockDim=(%u,%u,%u)   gridDim=(%u,%u,%u)\n",
           threadIdx.x, threadIdx.y, threadIdx.z,
           blockIdx.x,  blockIdx.y,  blockIdx.z,
           blockDim.x,  blockDim.y,  blockDim.z,
           gridDim.x,   gridDim.y,   gridDim.z);
}

// ─────────────────────────────────────────────────────────────────────────────
// query_device_properties — host function
//
// cudaGetDeviceProperties fills a cudaDeviceProp struct with ~80 fields.
// We print a curated subset grouped by concern.
// ─────────────────────────────────────────────────────────────────────────────
static void query_device_properties(int device) {
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, device));

    // ── Identity ──────────────────────────────────────────────────────────
    std::printf("\n[Identity]\n");
    std::printf("  %-40s  %s\n",       "Name",                p.name);
    std::printf("  %-40s  %d.%d\n",    "Compute capability",  p.major, p.minor);
    std::printf("  %-40s  %04x:%02x:%02x.%x\n", "PCI domain:bus:device.func",
                p.pciDomainID, p.pciBusID, p.pciDeviceID, 0);
    // UUID (16 bytes, shown as hex)
    std::printf("  %-40s  ", "GPU UUID");
    for (int i = 0; i < 16; ++i)
        std::printf("%02x%s", (unsigned char)p.uuid.bytes[i],
                   (i == 3||i==5||i==7||i==9) ? "-" : "");
    std::printf("\n");

    // ── Compute resources ─────────────────────────────────────────────────
    // These numbers define the hard limits within which every kernel runs.
    std::printf("\n[Compute Resources]\n");
    std::printf("  %-40s  %d\n",   "Streaming Multiprocessors (SMs)", p.multiProcessorCount);
    std::printf("  %-40s  %d\n",   "Warp size (threads per warp)",    p.warpSize);
    // maxThreadsPerMultiProcessor is the total resident threads per SM —
    // divide by warpSize to get the maximum resident warps per SM.
    std::printf("  %-40s  %d\n",   "Max threads per SM",              p.maxThreadsPerMultiProcessor);
    std::printf("  %-40s  %d\n",   "Max resident warps per SM",       p.maxThreadsPerMultiProcessor / p.warpSize);
    // maxBlocksPerMultiProcessor was added in CUDA 11.  It caps how many
    // blocks can be simultaneously resident on one SM regardless of thread
    // count — on Ampere this is 16.
    std::printf("  %-40s  %d\n",   "Max blocks per SM",               p.maxBlocksPerMultiProcessor);
    std::printf("  %-40s  %d\n",   "Max threads per block",           p.maxThreadsPerBlock);
    std::printf("  %-40s  (%d, %d, %d)\n", "Max block dims (x,y,z)",
                p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2]);
    std::printf("  %-40s  (%d, %d, %d)\n", "Max grid dims  (x,y,z)",
                p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]);

    // ── Memory ───────────────────────────────────────────────────────────
    // The GPU has several distinct memory spaces, each with different
    // capacity, bandwidth, and latency characteristics.
    std::printf("\n[Memory]\n");
    print_bytes("Global memory (VRAM)",          p.totalGlobalMem);

    // Constant memory: 64 KB of a hardware-managed read-only cache.
    // All threads can broadcast-read the same address in a single cycle.
    print_bytes("Constant memory (read-only cache)", p.totalConstMem);

    // Shared memory: on-chip SRAM, programmer-managed, acts as L1.
    // Default 48 KB/block (split 50/50 L1/shared); with opt-in Ampere
    // allows up to 100 KB by reducing L1.
    print_bytes("Shared mem per block (default)",  p.sharedMemPerBlock);
    print_bytes("Shared mem per block (opt-in max)", p.sharedMemPerBlockOptin);
    print_bytes("Shared mem per SM",               p.sharedMemPerMultiprocessor);

    // The register file is the fastest storage: zero-latency, zero-bandwidth
    // cost, fully private per thread.  65536 × 4-byte registers per SM on sm_86.
    std::printf("  %-40s  %d regs  (%zu KiB/SM)\n",
                "Registers per SM",
                p.regsPerMultiprocessor,
                (size_t)p.regsPerMultiprocessor * 4 / 1024);
    std::printf("  %-40s  %d regs max per thread\n",
                "Registers per block",
                p.regsPerBlock);

    // Memory subsystem
    std::printf("  %-40s  %d-bit\n",   "Memory bus width",   p.memoryBusWidth);
    print_bytes("L2 cache",            (size_t)p.l2CacheSize);

    // Clock rates — removed from cudaDeviceProp in CUDA 11+, now via attribute.
    // cudaDevAttrClockRate reports the core (shader) clock in kHz.
    // cudaDevAttrMemoryClockRate reports the memory interface clock in kHz.
    int core_khz = 0, mem_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&core_khz, cudaDevAttrClockRate,       device));
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_khz,  cudaDevAttrMemoryClockRate, device));
    std::printf("  %-40s  %.0f MHz\n", "Core (shader) clock", core_khz / 1e3);
    std::printf("  %-40s  %.0f MHz\n", "Memory clock",        mem_khz  / 1e3);

    // Theoretical memory bandwidth: GDDR6X is DDR (Double Data Rate), so
    // effective transfers per second = 2 × clock.  Width in bytes = bus / 8.
    //   BW = memClock_Hz × 2 × (busWidth_bits / 8)
    double bw_gbs = (double)mem_khz * 1e3 * 2.0 * (p.memoryBusWidth / 8.0) / 1e9;
    std::printf("  %-40s  %.1f GB/s  (theoretical)\n",
                "Peak memory bandwidth", bw_gbs);

    // Derived: total register file size across all SMs
    size_t reg_file_bytes = (size_t)p.regsPerMultiprocessor * 4 * p.multiProcessorCount;
    print_bytes("Total register file (all SMs)", reg_file_bytes);

    // ── Feature flags ─────────────────────────────────────────────────────
    std::printf("\n[Feature Flags]\n");
    std::printf("  %-40s  %s\n", "Unified virtual addressing",
                p.unifiedAddressing         ? "yes" : "no");
    std::printf("  %-40s  %s\n", "Concurrent kernels (MPS / streams)",
                p.concurrentKernels         ? "yes" : "no");
    std::printf("  %-40s  %s\n", "Cooperative launch (grid-sync)",
                p.cooperativeLaunch         ? "yes" : "no");
    std::printf("  %-40s  %s\n", "Managed (unified) memory",
                p.managedMemory             ? "yes" : "no");
    std::printf("  %-40s  %s\n", "ECC memory",
                p.ECCEnabled                ? "yes" : "no");
    std::printf("  %-40s  %d\n", "Async copy engines",
                p.asyncEngineCount);
    std::printf("  %-40s  %d\n", "Warp schedulers per SM",
                // Derive from known Ampere topology: 4 warp schedulers per SM.
                // Not directly in cudaDeviceProp; compute from cores/SM / 32.
                // On sm_86: 128 CUDA cores / 32 = 4.
                // We report it as "max resident warps / max blocks" heuristic.
                p.maxThreadsPerMultiProcessor / p.warpSize / p.maxBlocksPerMultiProcessor);
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────
void run_demo_01_device_properties() {
    print_banner("Demo 01 — Device Properties & Hardware Introspection");

    query_device_properties(0);

    std::printf("\n[Device Self-Report via Kernel printf]\n");
    std::printf("  Launching 1 block × 1 thread to print its own coordinates:\n");

    // Launch: grid = dim3(1,1,1), block = dim3(1,1,1)
    device_self_report_kernel<<<1, 1>>>();
    CUDA_CHECK_LAST();
    // The device printf buffer is flushed by cudaDeviceSynchronize().
    CUDA_CHECK(cudaDeviceSynchronize());
}
