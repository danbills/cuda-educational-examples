// =============================================================================
// 04_memory_hierarchy.cu — The GPU Memory Hierarchy
//
// LESSON: On modern GPUs, memory bandwidth and latency dominate performance.
// Understanding WHERE data lives and HOW it is accessed is the single most
// important skill for writing fast CUDA kernels.
//
// Memory hierarchy (fastest → slowest, smallest → largest):
//
//   ┌────────────────────────────────────────────────────────────────────────┐
//   │ Type            │ Location     │ Latency  │ Size          │ Scope      │
//   ├────────────────────────────────────────────────────────────────────────┤
//   │ Registers       │ on-chip RF   │ ~1 cycle │ 255 regs/thr  │ per-thread │
//   │ Shared memory   │ on-chip SRAM │ ~32 cyc  │ 48–100 KB/SM  │ per-block  │
//   │ L1 cache        │ on-chip SRAM │ ~32 cyc  │ shared w/ SM  │ per-SM     │
//   │ L2 cache        │ on-chip SRAM │ ~200 cyc │ 4 MB (sm_86)  │ per-GPU    │
//   │ Global memory   │ GDDR6X DRAM  │ ~600 cyc │ 8 GiB         │ per-GPU    │
//   │ Constant memory │ DRAM+cache   │ ~1 cycle │ 64 KB         │ per-GPU    │
//   │ Local memory    │ DRAM         │ ~600 cyc │ 512 KB/thread │ per-thread │
//   └────────────────────────────────────────────────────────────────────────┘
//
// This demo:
//   A. Coalesced vs strided global memory access (bandwidth measurement)
//   B. Matrix transpose: naive (strided write) vs tiled (shared memory)
//   C. Shared memory bank conflicts — stride-1 vs stride-32
//   D. Constant memory — broadcast read from all threads
//   E. Register count introspection via cudaFuncGetAttributes
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

// ═════════════════════════════════════════════════════════════════════════════
// A.  COALESCED vs STRIDED GLOBAL MEMORY ACCESS
//
// Global memory transactions happen in 128-byte cache lines (32 × 4-byte
// words).  When a warp issues a load, the hardware examines all 32 lane
// addresses simultaneously:
//
//   • If all 32 addresses fall within ONE cache line → 1 transaction (ideal)
//   • If they span K distinct cache lines → K transactions (K× slower)
//
// "Coalesced" access: lane i reads address base + i (consecutive).
//   All 32 lanes hit the same 128-byte cache line → 1 transaction / warp.
//
// "Strided" access: lane i reads address base + i*stride.
//   With stride > 1, addresses spread across multiple cache lines.
//   At stride=32, each lane hits a different cache line → 32 transactions.
// ═════════════════════════════════════════════════════════════════════════════

__global__ void kernel_coalesced(const float* __restrict__ in,
                                  float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Thread 0: in[0], thread 1: in[1], ..., thread 31: in[31]
    // All 32 addresses lie within a single 128-byte cache line → 1 transaction.
    if (idx < N) out[idx] = in[idx] * 2.0f;
}

__global__ void kernel_strided(const float* __restrict__ in,
                                float* __restrict__ out, int N, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int sid = idx * stride;
    // Thread 0: in[0], thread 1: in[stride], ..., thread 31: in[31*stride]
    // With stride=32: addresses are 128 bytes apart → 32 separate cache lines.
    if (sid < N) out[idx] = in[sid] * 2.0f;
}

static void demo_coalesced_vs_strided() {
    std::printf("\n[A] Coalesced vs Strided Global Memory Access\n");

    // 64M floats = 256 MiB — large enough that L2 is cold after each run
    const int N = 1 << 26;
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in,  (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)N * sizeof(float)));

    int block = 256;

    // Coalesced baseline
    int grid_c = (N + block - 1) / block;
    float ms_coal = time_kernel("coalesced (stride=1)", [&]{
        kernel_coalesced<<<grid_c, block>>>(d_in, d_out, N);
    });
    double bytes_coal = 2.0 * N * sizeof(float);   // 1 read + 1 write
    std::printf("  Bandwidth: %.1f GB/s\n", bytes_coal / (ms_coal * 1e-3) / 1e9);

    // Strided variants
    for (int stride : {2, 4, 8, 16, 32}) {
        int N_stride = N / stride;
        int grid_s   = (N_stride + block - 1) / block;
        char label[64];
        std::snprintf(label, sizeof(label), "strided  (stride=%2d)", stride);
        float ms_s = time_kernel(label, [&]{
            kernel_strided<<<grid_s, block>>>(d_in, d_out, N, stride);
        });
        double bytes_s = 2.0 * N_stride * sizeof(float);
        std::printf("  Bandwidth: %.1f GB/s  (%.1fx degradation vs coalesced)\n",
                    bytes_s / (ms_s * 1e-3) / 1e9,
                    ms_s / ms_coal * (double)N_stride / N);
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

// ═════════════════════════════════════════════════════════════════════════════
// B.  MATRIX TRANSPOSE: Naive vs Shared-Memory Tiled
//
// Transposing an N×N matrix is a textbook example of the memory access
// pattern problem.  A correct transpose must read row-major and write
// column-major (or vice versa) — one of the two is necessarily strided.
//
// Shared memory solves this:
//   Phase 1: read from global memory in coalesced (row-major) order into a
//            shared memory tile.
//   __syncthreads(): ensure all tiles are fully loaded before reading.
//   Phase 2: write to global memory in coalesced order by reading the tile
//            in transposed (column-major) order.  Since the tile is in
//            on-chip shared memory, strided reads from it are fast.
//
// Bank conflict note:
//   Shared memory on sm_86 has 32 banks, each 4 bytes wide.
//   Bank index of address addr = (addr / 4) % 32.
//   A 32×32 float tile has rows of 32 floats = 128 bytes.
//   Column 0 of every row maps to bank 0 → 32-way conflict when 32 threads
//   read column 0 simultaneously.
//
//   FIX: pad each row by 1 float → 33 floats per row.
//   Now bank(row i, col j) = (i*33 + j) % 32.
//   For j=0: banks are 0, 33%32=1, 66%32=2, ... → all different → no conflict.
// ═════════════════════════════════════════════════════════════════════════════

#define TILE_DIM   32   // matches warp size — each block row is one warp
#define BLOCK_ROWS  8   // 8 rows per block → 256 threads per block (32×8)

__global__ void kernel_transpose_naive(float* out, const float* in, int N) {
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // Reads: coalesced (thread x walks columns of row y)
    // Writes: strided  (writing to column x means stepping by N between stores)
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < N && (y + j) < N)
            out[x * N + (y + j)] = in[(y + j) * N + x];
    }
}

__global__ void kernel_transpose_tiled(float* out, const float* in, int N) {
    // Padding by 1 eliminates bank conflicts when reading columns from the tile.
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // Phase 1: coalesced reads from global → shared
    // threadIdx.x varies fastest (innermost loop unrolled by compiler),
    // so consecutive threads touch consecutive global addresses.
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < N && (y + j) < N)
            tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * N + x];
    }

    // Block-level barrier: every thread in the block must reach this point
    // before any thread may proceed past it.  This prevents any thread from
    // reading tile[][] before its neighbors have finished writing.
    //
    // __syncthreads() is the ONLY built-in synchronization within a block.
    // There is no grid-level equivalent — use separate kernel launches or
    // cooperative groups for that.
    __syncthreads();

    // Transposed block position for the output
    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;

    // Phase 2: coalesced writes to global (reads from shared are column-wise
    // but shared memory is fast enough that the strided reads don't hurt much,
    // especially with the bank-conflict padding).
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < N && (y + j) < N)
            out[(y + j) * N + x] = tile[threadIdx.x][threadIdx.y + j];
    }
}

static void demo_matrix_transpose() {
    std::printf("\n[B] Matrix Transpose: Naive vs Tiled (N=%d)\n", 4096);
    const int N = 4096;
    const size_t bytes = (size_t)N * N * sizeof(float);

    float *d_in, *d_naive, *d_tiled;
    CUDA_CHECK(cudaMalloc(&d_in,    bytes));
    CUDA_CHECK(cudaMalloc(&d_naive, bytes));
    CUDA_CHECK(cudaMalloc(&d_tiled, bytes));

    dim3 block(TILE_DIM, BLOCK_ROWS);
    dim3 grid(N / TILE_DIM, N / TILE_DIM);

    float ms_naive = time_kernel("naive transpose (strided writes)", [&]{
        kernel_transpose_naive<<<grid, block>>>(d_naive, d_in, N);
    });
    float ms_tiled = time_kernel("tiled transpose (shared + padding)", [&]{
        kernel_transpose_tiled<<<grid, block>>>(d_tiled, d_in, N);
    });

    // Effective bandwidth: read N² floats + write N² floats
    double bw_naive = 2.0 * bytes / (ms_naive * 1e-3) / 1e9;
    double bw_tiled = 2.0 * bytes / (ms_tiled * 1e-3) / 1e9;

    std::printf("  Naive: %.1f GB/s   Tiled: %.1f GB/s   Speedup: %.2fx\n",
                bw_naive, bw_tiled, ms_naive / ms_tiled);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_naive));
    CUDA_CHECK(cudaFree(d_tiled));
}

// ═════════════════════════════════════════════════════════════════════════════
// C.  SHARED MEMORY BANK CONFLICTS
//
// Shared memory is divided into 32 independent banks, each 4 bytes wide.
// A 32-thread warp can issue one read per bank per cycle.
//
// Bank conflict: two or more threads in a warp read DIFFERENT addresses
//   in the SAME bank.  The accesses serialize: K threads hitting the same
//   bank = K-way conflict = K× slower.
//
// Exception: if ALL threads read the EXACT SAME address, the hardware
//   broadcasts — no conflict.
//
// Bank assignment: bank = (byte_offset / 4) % 32
//   So smem[0]→bank0, smem[1]→bank1, ..., smem[31]→bank31,
//       smem[32]→bank0, smem[33]→bank1, ...
//
// Stride-1 read: thread i reads smem[i]  → bank i  → no conflict
// Stride-2 read: thread i reads smem[i*2] → bank (i*2)%32 → 2-way conflicts
// Stride-32 read: thread i reads smem[i*32] → all map to bank 0 → 32-way!
// ═════════════════════════════════════════════════════════════════════════════

__global__ void kernel_smem_stride(float* out, int stride) {
    __shared__ float smem[32 * 32];   // 32 rows × 32 cols = 4 KB

    // Initialize so the compiler can't dead-code-eliminate the load
    if (threadIdx.x == 0) {
        for (int i = 0; i < 32 * 32; i++) smem[i] = (float)i;
    }
    __syncthreads();

    // Each thread reads at stride 'stride' from shared memory.
    // Stride 1  → no conflicts
    // Stride 16 → 16-way conflict (16 threads share each bank)
    // Stride 32 → 32-way conflict (all threads hit bank 0)
    int idx = threadIdx.x * stride;
    if (idx < 32 * 32)
        out[threadIdx.x] = smem[idx];
}

static void demo_bank_conflicts() {
    std::printf("\n[C] Shared Memory Bank Conflicts\n");

    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, 32 * sizeof(float)));

    for (int stride : {1, 2, 4, 8, 16, 32}) {
        char label[64];
        std::snprintf(label, sizeof(label),
                      "shared mem stride=%2d (%d-way conflict)", stride,
                      stride == 1 ? 0 : stride);
        time_kernel(label, [&]{
            kernel_smem_stride<<<1, 32>>>(d_out, stride);
        }, /*warmup=*/5, /*iters=*/200);
    }

    std::printf("  stride=1: 0 conflicts  stride=32: 32-way serialization\n");

    CUDA_CHECK(cudaFree(d_out));
}

// ═════════════════════════════════════════════════════════════════════════════
// D.  CONSTANT MEMORY
//
// __constant__ variables live in a 64 KB hardware-managed cache.
// Key characteristics:
//   • Read-only from device code (the CPU writes via cudaMemcpyToSymbol).
//   • When ALL threads in a warp read the SAME address: hardware broadcasts
//     → single cache transaction for all 32 lanes → essentially free.
//   • When different threads read DIFFERENT addresses: up to 8-way serialize.
//   • Ideal for: filter coefficients, LUT, physical constants, config params
//     that don't vary per-thread.
//
// cudaMemcpyToSymbol: the correct, non-deprecated API.
//   Takes the symbol by reference (not a device pointer obtained by
//   cudaGetSymbolAddress) — this is the idiomatic CUDA 11+ pattern.
// ═════════════════════════════════════════════════════════════════════════════

// Declare at file scope, outside any function.
// __constant__ allocates space in the constant memory segment of the binary.
__constant__ float c_filter[16];

__global__ void kernel_constant_filter(const float* in, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    // Every thread reads c_filter[j] for the SAME j in each iteration.
    // This is a broadcast: all 32 warp lanes read the same address → 1 hit.
    // The constant cache serves all 32 lanes simultaneously.
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        sum += in[idx] * c_filter[j];
    }
    out[idx] = sum;
}

static void demo_constant_memory() {
    std::printf("\n[D] Constant Memory (broadcast read pattern)\n");

    // Upload filter coefficients to constant memory.
    // cudaMemcpyToSymbol(symbol, src, count) copies 'count' bytes from
    // host pointer 'src' into the constant symbol.  The symbol is passed
    // by reference, not as a void* — this is compile-time resolved.
    float h_filter[16];
    for (int i = 0; i < 16; i++) h_filter[i] = 1.0f / 16.0f;   // box filter
    CUDA_CHECK(cudaMemcpyToSymbol(c_filter, h_filter, sizeof(h_filter)));

    const int N = 1 << 22;
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));

    time_kernel("constant memory filter (16-tap)", [&]{
        kernel_constant_filter<<<(N+255)/256, 256>>>(d_in, d_out, N);
    });

    std::printf("  All 32 warp lanes read the SAME c_filter[j] each iteration\n");
    std::printf("  → single constant cache hit (broadcast) per iteration.\n");

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

// ═════════════════════════════════════════════════════════════════════════════
// E.  REGISTER COUNT INTROSPECTION
//
// cudaFuncGetAttributes(&attrs, &kernel) fills a cudaFuncAttributes struct
// at RUNTIME with information the compiler embedded in the PTX/cubin:
//   .numRegs         — registers per thread allocated by the compiler
//   .sharedSizeBytes — static shared memory bytes used
//   .maxDynamicSharedSizeBytes — max dynamic shared memory allowed
//   .maxThreadsPerBlock — max block size (may be limited by __launch_bounds__)
//
// Registers per thread directly impacts occupancy:
//   max_blocks_per_SM = min(
//       floor(65536 / (numRegs * blockDim)),  // register limit
//       floor(max_warps_per_SM / warps_per_block),  // warp limit
//       max_blocks_per_SM  // hardware limit (16 on sm_86)
//   )
// ═════════════════════════════════════════════════════════════════════════════

// Few registers: just one load + multiply + store
__global__ void kernel_low_regs(float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = sqrtf((float)idx);
}

// Many registers: 16 live float accumulators kept in the register file
__global__ void kernel_high_regs(float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    // 16 live variables — nvcc keeps these in registers (won't spill for 16).
    // Using volatile to prevent the compiler from folding them into constants.
    float a0=(float)(idx+1),  a1=(float)(idx+2),  a2=(float)(idx+3),  a3=(float)(idx+4),
          a4=(float)(idx+5),  a5=(float)(idx+6),  a6=(float)(idx+7),  a7=(float)(idx+8),
          a8=(float)(idx+9),  a9=(float)(idx+10), a10=(float)(idx+11),a11=(float)(idx+12),
          a12=(float)(idx+13),a13=(float)(idx+14),a14=(float)(idx+15),a15=(float)(idx+16);
    // Chain of FMAs to keep all 16 variables live simultaneously
    float r = __fmaf_rn(a0,a1, __fmaf_rn(a2,a3, __fmaf_rn(a4,a5,
              __fmaf_rn(a6,a7, __fmaf_rn(a8,a9, __fmaf_rn(a10,a11,
              __fmaf_rn(a12,a13, __fmaf_rn(a14,a15, 0.0f))))))));
    out[idx] = r;
}

static void demo_register_introspection() {
    std::printf("\n[E] Register Count Introspection\n");

    struct { const char* name; void* fn; } kernels[] = {
        { "kernel_coalesced (simple)",     (void*)kernel_coalesced },
        { "kernel_low_regs",               (void*)kernel_low_regs  },
        { "kernel_high_regs (16 livevars)",(void*)kernel_high_regs },
    };

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    for (auto& k : kernels) {
        cudaFuncAttributes attrs;
        CUDA_CHECK(cudaFuncGetAttributes(&attrs, k.fn));

        int block = 256;
        int warps_per_block = block / prop.warpSize;
        int reg_limited_blocks = (attrs.numRegs > 0)
            ? prop.regsPerMultiprocessor / (attrs.numRegs * block)
            : prop.maxBlocksPerMultiProcessor;
        int warp_limited_blocks = prop.maxThreadsPerMultiProcessor / block;
        int active_blocks = min(min(reg_limited_blocks, warp_limited_blocks),
                                prop.maxBlocksPerMultiProcessor);
        float occupancy = (float)(active_blocks * warps_per_block)
                        / (prop.maxThreadsPerMultiProcessor / prop.warpSize);

        std::printf("  %-38s  numRegs=%-3d  sharedMem=%-5zu  "
                    "→ %d blks/SM  occ=%.0f%%\n",
                    k.name, attrs.numRegs, attrs.sharedSizeBytes,
                    active_blocks, occupancy * 100.0f);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────
void run_demo_04_memory_hierarchy() {
    print_banner("Demo 04 — Memory Hierarchy: Registers, Shared, Global, Constant");

    demo_coalesced_vs_strided();
    demo_matrix_transpose();
    demo_bank_conflicts();
    demo_constant_memory();
    demo_register_introspection();
}
