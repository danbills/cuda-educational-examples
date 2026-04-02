// =============================================================================
// 05_occupancy.cu — Occupancy: Hiding Latency with Concurrent Warps
//
// LESSON: "Occupancy" is the ratio of active warps to the maximum possible
// warps per SM.  It is the primary lever for hiding memory latency.
//
// Why occupancy matters:
//   Global memory has ~600-cycle latency.  While a warp waits for data,
//   the SM's warp scheduler can switch to another ready warp at zero cost
//   (register state is already on-chip — no context switch overhead).
//   More resident warps = more chances to hide latency = better throughput.
//
// HOWEVER: 100% occupancy is not always optimal.  A kernel bound by
// arithmetic (not memory) gains nothing from more warps.  And the overhead
// of tracking many warps can increase pressure on the L1 cache for data
// touched by multiple active warps.  Occupancy is a necessary condition for
// good performance, not a sufficient one.
//
// Binding constraints on sm_86 (RTX 3070 Ti):
//   • Warp limit:     48 warps / SM    (= 1536 max threads / 32)
//   • Block limit:    16 blocks / SM
//   • Register limit: 65536 regs / SM
//   • Shared mem:     100 KB / SM (opt-in; 48 KB default)
//
// Occupancy = min(warp_limit, block_limit, reg_limit, smem_limit) × warps_per_block
//             ───────────────────────────────────────────────────────────────────
//                             max_warps_per_SM
//
// This demo:
//   A. Manual walkthrough of the occupancy calculation for two kernels
//   B. API-based occupancy query (cudaOccupancyMaxActiveBlocksPerMultiprocessor)
//   C. Auto-tuned block size (cudaOccupancyMaxPotentialBlockSize)
//   D. __launch_bounds__ — compiler hint to cap register usage
//   E. Cooperative groups — type-safe synchronization and warp collectives
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "cuda_demo_utils.cuh"

namespace cg = cooperative_groups;

// ─────────────────────────────────────────────────────────────────────────────
// Kernel variants for occupancy comparison
// ─────────────────────────────────────────────────────────────────────────────

// Low register count — minimal computation, few live variables.
// Should achieve high occupancy for most block sizes.
__global__ void kernel_light(float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = sqrtf((float)(idx + 1));
}

// Higher register count — more live variables force the compiler to allocate
// more registers per thread, reducing the number of blocks that fit per SM.
__global__ void kernel_heavy(float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float f = (float)(idx + 1);
    // 8 intermediate values that the compiler will try to keep in registers.
    float a = sqrtf(f),  b = __log2f(f+1), c = sinf(f*0.01f), d = cosf(f*0.01f),
          e = a * b,     g = c + d,        h = e - g,          k = h * 0.5f;
    out[idx] = a + b + c + d + e + g + h + k;
}

// Kernel with shared memory — shared memory usage reduces the number of
// blocks that can be simultaneously resident on an SM.
__global__ void kernel_shared_heavy(float* out, int N) {
    __shared__ float smem[512];   // 2 KiB of static shared memory per block

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    smem[tid] = (idx < N) ? (float)idx : 0.0f;
    __syncthreads();

    // Simple reduction using shared memory — not optimised, just to use it.
    if (tid == 0) {
        float s = 0;
        for (int i = 0; i < blockDim.x; i++) s += smem[i];
        out[blockIdx.x] = s;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// A.  MANUAL OCCUPANCY CALCULATION
//
// This function prints a step-by-step occupancy walkthrough for a given
// kernel, querying the necessary hardware limits from cudaDeviceProp and
// the per-kernel register/shared-mem usage from cudaFuncGetAttributes.
// ═════════════════════════════════════════════════════════════════════════════

static void manual_occupancy(const char* name, void* fn, int block_size,
                              size_t dyn_smem = 0) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    cudaFuncAttributes attrs;
    CUDA_CHECK(cudaFuncGetAttributes(&attrs, fn));

    int warps_per_block = (block_size + prop.warpSize - 1) / prop.warpSize;
    int max_warps       = prop.maxThreadsPerMultiProcessor / prop.warpSize;

    // Constraint 1: warp limit
    int warp_limited = max_warps / warps_per_block;

    // Constraint 2: block limit (hardware cap, 16 on sm_86)
    int block_limited = prop.maxBlocksPerMultiProcessor;

    // Constraint 3: register limit
    // Each thread uses attrs.numRegs 32-bit registers.
    // Total registers needed for this block = numRegs * block_size.
    // Max blocks = floor(regsPerSM / (numRegs * block_size)).
    int reg_limited = (attrs.numRegs > 0)
        ? prop.regsPerMultiprocessor / (attrs.numRegs * block_size)
        : prop.maxBlocksPerMultiProcessor;

    // Constraint 4: shared memory limit
    size_t static_smem   = attrs.sharedSizeBytes;
    size_t total_smem    = static_smem + dyn_smem;
    int smem_limited = (total_smem > 0)
        ? (int)(prop.sharedMemPerMultiprocessor / total_smem)
        : prop.maxBlocksPerMultiProcessor;

    // Binding constraint is the minimum of all limits
    int active_blocks = std::min({warp_limited, block_limited,
                                  reg_limited, smem_limited});
    int active_warps  = active_blocks * warps_per_block;
    float occ         = (float)active_warps / max_warps;

    std::printf("\n  Kernel: %s  (blockSize=%d)\n", name, block_size);
    std::printf("    numRegs/thread    = %d\n",       attrs.numRegs);
    std::printf("    static sharedMem  = %zu B\n",    static_smem);
    std::printf("    dynamic sharedMem = %zu B\n",    dyn_smem);
    std::printf("    warps/block       = %d\n",       warps_per_block);
    std::printf("    --- Constraint analysis ---\n");
    std::printf("    warp limit:   %d blocks/SM\n",   warp_limited);
    std::printf("    block limit:  %d blocks/SM\n",   block_limited);
    std::printf("    reg limit:    %d blocks/SM\n",   reg_limited);
    std::printf("    smem limit:   %d blocks/SM\n",   smem_limited);
    std::printf("    → active blocks/SM = %d\n",      active_blocks);
    std::printf("    → active warps/SM  = %d / %d\n", active_warps, max_warps);
    std::printf("    → OCCUPANCY        = %.1f%%\n",  occ * 100.0f);
}

// ═════════════════════════════════════════════════════════════════════════════
// B.  API-BASED OCCUPANCY QUERY
//
// cudaOccupancyMaxActiveBlocksPerMultiprocessor is the authoritative CUDA
// API for occupancy queries.  It accounts for all constraints including
// register usage embedded in the cubin.  More reliable than manual
// calculation because it reads the actual compiled register footprint.
// ═════════════════════════════════════════════════════════════════════════════

static void api_occupancy(const char* name, void* fn, int block_size,
                           size_t dyn_smem = 0) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    int max_active_blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_active_blocks, fn, block_size, dyn_smem));

    int max_warps   = prop.maxThreadsPerMultiProcessor / prop.warpSize;
    int warps_block = (block_size + prop.warpSize - 1) / prop.warpSize;
    float occ       = (float)(max_active_blocks * warps_block) / max_warps;

    std::printf("  %-40s  blockSize=%4d  maxBlocks/SM=%2d  occ=%.0f%%\n",
                name, block_size, max_active_blocks, occ * 100.0f);
}

// ═════════════════════════════════════════════════════════════════════════════
// C.  AUTO-TUNED BLOCK SIZE
//
// cudaOccupancyMaxPotentialBlockSize sweeps all valid block sizes and
// returns the one that maximises occupancy.  It also returns the minimum
// grid size needed to fill all SMs with that block size.
//
// This is the recommended default when you don't have a strong reason to
// pick a specific block size — let the API choose based on actual register
// usage in the compiled binary.
// ═════════════════════════════════════════════════════════════════════════════

static void autotune_block_size(const char* name, void* fn) {
    int min_grid_size = 0, opt_block_size = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
        &min_grid_size, &opt_block_size, fn,
        /*dynamicSMemSize=*/0,
        /*blockSizeLimit=*/0));
    std::printf("  %-40s  optBlock=%d  minGrid=%d\n",
                name, opt_block_size, min_grid_size);
}

// ═════════════════════════════════════════════════════════════════════════════
// D.  __launch_bounds__
//
// Syntax: __launch_bounds__(maxThreadsPerBlock, minBlocksPerSM)
//
// This is a compiler directive (not a runtime setting) that constrains how
// nvcc allocates registers:
//
//   maxThreadsPerBlock: the compiler may assume the kernel will never be
//     launched with more than this many threads per block.  This allows it
//     to make register allocation decisions knowing the maximum block size.
//
//   minBlocksPerSM (optional): the compiler TARGETS having at least this
//     many blocks resident per SM simultaneously.  To achieve this, it may
//     allocate FEWER registers per thread than it would naturally (at the
//     cost of potential spills to "local memory" — actually L2/DRAM).
//
// Effect: compare numRegs between bounded and unbounded versions of the
// same kernel.  The bounded version will have fewer (or equal) registers.
// ═════════════════════════════════════════════════════════════════════════════

// Unbounded version: compiler uses however many registers it wants
__global__ void kernel_bounds_none(float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float f = (float)(idx + 1);
    float a = sqrtf(f), b = __log2f(f+1), c = sinf(f*0.01f), d = cosf(f*0.01f),
          e = a * b,    g = c + d,        h = e - g;
    out[idx] = a + b + c + d + e + g + h;
}

// Bounded version: same body, but we tell the compiler to target
// at least 4 blocks/SM → it may use fewer registers to satisfy this.
__launch_bounds__(256, 4)
__global__ void kernel_bounds_256_4(float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float f = (float)(idx + 1);
    float a = sqrtf(f), b = __log2f(f+1), c = sinf(f*0.01f), d = cosf(f*0.01f),
          e = a * b,    g = c + d,        h = e - g;
    out[idx] = a + b + c + d + e + g + h;
}

static void demo_launch_bounds() {
    std::printf("\n[D] __launch_bounds__ — Register Budget Hints\n");

    struct { const char* name; void* fn; } kernels[] = {
        { "no __launch_bounds__",        (void*)kernel_bounds_none  },
        { "__launch_bounds__(256, 4)",   (void*)kernel_bounds_256_4 },
    };

    for (auto& k : kernels) {
        cudaFuncAttributes attrs;
        CUDA_CHECK(cudaFuncGetAttributes(&attrs, k.fn));
        std::printf("  %-38s  numRegs=%d\n", k.name, attrs.numRegs);
    }
    std::printf("  Bounded kernel should use fewer or equal registers.\n");
    std::printf("  Fewer regs → more blocks/SM → higher occupancy.\n");
    std::printf("  Trade-off: if spills occur, L2 round-trips eat the gain.\n");
}

// ═════════════════════════════════════════════════════════════════════════════
// E.  COOPERATIVE GROUPS
//
// cooperative_groups.h (CUDA 9+) provides a composable, type-safe
// abstraction over the existing __syncthreads() / warp intrinsics.
//
// Key types:
//   cg::thread_block            — the current block (same as __syncthreads scope)
//   cg::thread_block_tile<N>    — a tile of N threads within a block (N must be
//                                 a power of 2, ≤ warpSize on sm_86)
//   cg::coalesced_group         — dynamically-sized group of active threads
//
// Advantages over raw __syncthreads() + warp intrinsics:
//   • Composable: pass a group object to helper device functions.
//   • Type-safe: the tile size is a template parameter, caught at compile time.
//   • Portable: the same code works if warp size ever changes (unlikely but
//     the API is designed for it).
//   • Expressive: group.sync(), group.shfl_down(), group.ballot() are
//     semantically clear.
// ═════════════════════════════════════════════════════════════════════════════

__global__ void kernel_coop_reduce(const int* in, int* out, int N) {
    // Obtain a typed handle to the current thread block.
    // this_thread_block() is essentially free — it's a compile-time token.
    auto block = cg::this_thread_block();

    int idx = block.group_index().x * block.size() + block.thread_rank();
    int val  = (idx < N) ? in[idx] : 0;

    // Load into shared memory
    extern __shared__ int smem[];   // dynamic shared memory
    smem[block.thread_rank()] = val;

    // Synchronize via the group object.
    // For a thread_block this is equivalent to __syncthreads(), but it
    // can be called inside a helper function that receives the block as an arg.
    block.sync();

    // Partition the block into warp-sized tiles (32 threads each).
    // tiled_partition<32> is a compile-time constant — the compiler can
    // fully unroll the reduction loop and inline the shuffle operations.
    auto tile = cg::tiled_partition<32>(block);

    // Load from shared memory: each thread takes one element from its warp's
    // "lane" within the shared memory region.
    val = smem[tile.meta_group_rank() * tile.size() + tile.thread_rank()];

    // Warp-level reduction using the cooperative groups shuffle API.
    // Functionally identical to the manual __shfl_down_sync loop in demo 03,
    // but expressed through the type-safe group interface.
    for (int i = tile.size() / 2; i > 0; i >>= 1) {
        val += tile.shfl_down(val, i);
    }

    // Lane 0 of each warp writes its partial sum.
    if (tile.thread_rank() == 0) {
        atomicAdd(out, val);
    }
}

static void demo_cooperative_groups() {
    std::printf("\n[E] Cooperative Groups (type-safe synchronization)\n");

    const int N     = 1024;
    const int block = 256;
    const int grid  = (N + block - 1) / block;
    size_t smem     = block * sizeof(int);

    int h_in[N];
    long long expected = 0;
    for (int i = 0; i < N; ++i) { h_in[i] = i + 1; expected += i + 1; }

    int *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in,  N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(int)));

    kernel_coop_reduce<<<grid, block, smem>>>(d_in, d_out, N);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    int result;
    CUDA_CHECK(cudaMemcpy(&result, d_out, sizeof(int), cudaMemcpyDeviceToHost));

    std::printf("  cg::tiled_partition<32> reduction: sum(1..%d) = %d"
                "  (expected %lld)  %s\n",
                N, result, expected,
                result == (int)expected ? "✓" : "✗ WRONG");

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────
void run_demo_05_occupancy() {
    print_banner("Demo 05 — Occupancy, __launch_bounds__, Cooperative Groups");

    // ── A. Manual occupancy walkthrough ───────────────────────────────────
    std::printf("\n[A] Manual Occupancy Calculation\n");
    manual_occupancy("kernel_light",        (void*)kernel_light,       256);
    manual_occupancy("kernel_heavy",        (void*)kernel_heavy,       256);
    manual_occupancy("kernel_shared_heavy", (void*)kernel_shared_heavy, 256);

    // ── B. API-based query across block sizes ─────────────────────────────
    std::printf("\n[B] API-Based Occupancy Query\n");
    for (int bs : {32, 64, 128, 256, 512, 1024}) {
        api_occupancy("kernel_light",  (void*)kernel_light,  bs);
        api_occupancy("kernel_heavy",  (void*)kernel_heavy,  bs);
    }

    // ── C. Auto-tuned block size ──────────────────────────────────────────
    std::printf("\n[C] Auto-Tuned Block Size\n");
    autotune_block_size("kernel_light",  (void*)kernel_light);
    autotune_block_size("kernel_heavy",  (void*)kernel_heavy);
    autotune_block_size("kernel_shared_heavy", (void*)kernel_shared_heavy);

    // ── D. __launch_bounds__ ──────────────────────────────────────────────
    demo_launch_bounds();

    // ── E. Cooperative groups ─────────────────────────────────────────────
    demo_cooperative_groups();
}
