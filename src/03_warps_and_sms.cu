// =============================================================================
// 03_warps_and_sms.cu — Warps, Streaming Multiprocessors, and Warp Intrinsics
//
// LESSON: The warp is the fundamental unit of GPU execution — NOT the thread.
//
// ┌─────────────────────────────────────────────────────────────────────────┐
// │  THREAD  →  the programmer's abstraction (sequential control flow)     │
// │  WARP    →  32 threads that execute the SAME instruction simultaneously │
// │             (Single Instruction, Multiple Threads — SIMT)               │
// │  BLOCK   →  up to 1024 threads (32 warps) sharing an SM and shared mem │
// │  SM      →  Streaming Multiprocessor: runs multiple resident blocks     │
// └─────────────────────────────────────────────────────────────────────────┘
//
// The user asked about "spawns" — the correct term is WARPS.  A warp is
// born ("spawned") when the SM's warp scheduler issues a new group of 32
// threads from a block.  All 32 lanes execute in lockstep: the same PC,
// the same instruction, on different data — hence SIMT.
//
// On RTX 3070 Ti (sm_86):
//   SMs                  : 48
//   Warp schedulers / SM : 4   (issue one warp instruction per cycle each)
//   Max warps / SM       : 48  (1536 threads / 32)
//   Max blocks / SM      : 16  (Ampere limit)
//
// This demo:
//   A. SM identification — which SM does each block land on?
//   B. Warp divergence   — what happens when lanes take different branches?
//   C. Warp ballot       — collective vote across all 32 lanes
//   D. Warp shuffle      — tree reduction without shared memory
//   E. Active mask       — observing partial warps
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

// ═════════════════════════════════════════════════════════════════════════════
// A.  SM IDENTIFICATION
//
// Each block is assigned to one SM by the hardware scheduler for its entire
// lifetime.  Blocks do NOT migrate between SMs.  The SM index can be read
// using a PTX special register:
//
//   %smid   — SM identifier in range [0, numSMs)
//
// PTX is the virtual ISA that sits between CUDA C and the actual SASS machine
// code.  We access it with inline assembly using gcc-style asm constraints:
//   "=r"(var) — output: write result into a 32-bit register, store in var
//
// NOTE: __smid() was a historical nvcc intrinsic that is not declared in
// any current CUDA header.  The portable, standards-compliant way is inline
// PTX, which is always available and explicit about what it does.
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_sm_id(int* sm_ids) {
    // Only the first thread of each block records the SM ID.
    // The other 255 threads in the block see the same SM ID (blocks don't split).
    if (threadIdx.x == 0) {
        unsigned int smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        sm_ids[blockIdx.x] = (int)smid;
    }
}

static void demo_sm_identification() {
    std::printf("\n[A] SM Identification\n");

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int num_sms = prop.multiProcessorCount;

    // Launch 2× the number of SMs to guarantee multiple blocks per SM.
    // This shows the wave-based scheduling: the first wave fills all SMs,
    // the second wave reuses them as the first wave completes.
    int num_blocks = num_sms * 2;
    int *d_sm_ids, *h_sm_ids;
    CUDA_CHECK(cudaMalloc(&d_sm_ids, num_blocks * sizeof(int)));
    h_sm_ids = new int[num_blocks];

    // 1 warp per block — minimal resource use, maximizes concurrent blocks
    kernel_sm_id<<<num_blocks, 32>>>(d_sm_ids);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_sm_ids, d_sm_ids, num_blocks * sizeof(int),
                          cudaMemcpyDeviceToHost));

    // Count how many blocks landed on each SM
    int* count = new int[num_sms]();
    for (int b = 0; b < num_blocks; ++b) count[h_sm_ids[b]]++;

    std::printf("  Launched %d blocks across %d SMs:\n", num_blocks, num_sms);
    std::printf("  (SM:block_count)  ");
    for (int s = 0; s < num_sms; ++s) {
        std::printf("SM%02d:%d  ", s, count[s]);
        if ((s + 1) % 8 == 0) std::printf("\n  ");
    }
    std::printf("\n");
    std::printf("  First 8 block→SM assignments: ");
    for (int b = 0; b < 8 && b < num_blocks; ++b)
        std::printf("block%d→SM%d  ", b, h_sm_ids[b]);
    std::printf("\n");

    CUDA_CHECK(cudaFree(d_sm_ids));
    delete[] h_sm_ids;
    delete[] count;
}

// ═════════════════════════════════════════════════════════════════════════════
// B.  WARP DIVERGENCE
//
// SIMT executes all 32 lanes in lockstep.  When an if-else branches on a
// per-lane condition, the hardware must execute BOTH branches:
//
//   Pass 1: lanes where condition=true execute the "then" body;
//           lanes where condition=false are MASKED OFF (predicated out).
//   Pass 2: lanes where condition=false execute the "else" body;
//           lanes where condition=true are masked off.
//
// The warp takes max(cost_then, cost_else) + overhead.  For purely divergent
// 50/50 splits the warp is ~50% efficient.
//
// The compiler often converts simple if-else to conditional move (SELP)
// instructions which avoid the branch entirely.  Complex divergence —
// loops with varying trip counts, recursive calls, early returns — cannot
// be optimized and will serialize.
//
// Lane ID: threadIdx.x & 31  (same as threadIdx.x % 32, but cheaper)
// Warp ID: threadIdx.x >> 5  (same as threadIdx.x / 32)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_divergent(float* out, int N) {
    int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;   // lane within warp: [0, 32)

    if (idx < N) {
        float val;
        // This branch is on 'lane', which differs across warp lanes.
        // The SM executes sqrtf for even lanes (masked off for odd),
        // then fmaf for odd lanes (masked off for even).
        // Total warp cost ≈ cost(sqrtf) + cost(fmaf).
        if (lane % 2 == 0) {
            // Even lanes: moderately expensive transcendental
            val = sqrtf((float)(idx + 1)) * 3.14159265f;
        } else {
            // Odd lanes: cheap FMA
            val = __fmaf_rn((float)idx, 2.0f, 0.5f);
        }
        out[idx] = val;
    }
}

__global__ void kernel_no_divergence(float* out, int N) {
    int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;

    if (idx < N) {
        // Ternary compiles to SELP (select-predicated) — no branch divergence.
        // Both computations are performed speculatively; the correct result is
        // selected.  This is valid when both paths are side-effect-free and
        // the computations are cheap enough that speculation doesn't cost more
        // than serialized divergence.
        float a = sqrtf((float)(idx + 1)) * 3.14159265f;
        float b = __fmaf_rn((float)idx, 2.0f, 0.5f);
        out[idx] = (lane % 2 == 0) ? a : b;
    }
}

static void demo_warp_divergence(float* d_buf, int N) {
    std::printf("\n[B] Warp Divergence (N=%d floats)\n", N);

    int block = 256, grid = (N + block - 1) / block;

    float ms_div = time_kernel("divergent  (if/else on lane%2)", [&]{
        kernel_divergent<<<grid, block>>>(d_buf, N);
    });
    float ms_sel = time_kernel("no-diverge (ternary → SELP insn)", [&]{
        kernel_no_divergence<<<grid, block>>>(d_buf, N);
    });

    std::printf("  Divergent is %.2fx slower than SELP\n", ms_div / ms_sel);
    std::printf("  NOTE: the compiler may already convert simple ternaries;\n");
    std::printf("  inspect with: nvcc -ptx -arch=sm_86 03_warps_and_sms.cu\n");
}

// ═════════════════════════════════════════════════════════════════════════════
// C.  WARP BALLOT — collective predicate across all 32 lanes
//
// __ballot_sync(mask, predicate):
//   • Every active lane evaluates 'predicate' (0 or non-zero).
//   • Returns a uint32_t: bit i is 1 iff lane i's predicate was non-zero.
//   • All lanes in 'mask' receive the SAME 32-bit result (broadcast).
//   • mask = 0xFFFFFFFF means "all 32 lanes participate".
//
// This is a warp-level collective with zero extra memory — the result
// travels through the warp's own register file via hardware wiring.
//
// Use cases:
//   • Count how many threads satisfy a predicate  (use __popc on result)
//   • Find the first/last lane satisfying condition  (__ffs / __clz)
//   • Compute a prefix sum of predicates (used in stream compaction)
//
// Historical note: __ballot() (no _sync suffix) was deprecated in CUDA 9
// and removed in CUDA 13 because it lacked an explicit participation mask,
// leading to undefined behavior with warp divergence.  Always use _sync.
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_ballot(int* warp_counts, int N) {
    int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;

    // Each warp votes: is this lane's global index divisible by 3?
    unsigned int ballot = __ballot_sync(0xFFFFFFFFu, (idx < N) && (idx % 3 == 0));

    // Lane 0 of each warp records the popcount (how many lanes voted true).
    if (lane == 0) {
        int warp_global_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        if (warp_global_id * 32 < N)
            warp_counts[warp_global_id] = __popc(ballot);
    }
}

static void demo_warp_ballot(int N) {
    std::printf("\n[C] Warp Ballot  (counting idx%%3==0 per warp)\n");

    int block = 256, grid = (N + block - 1) / block;
    int num_warps = (N + 31) / 32;

    int *d_counts, *h_counts;
    CUDA_CHECK(cudaMalloc(&d_counts, num_warps * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_counts, 0, num_warps * sizeof(int)));
    h_counts = new int[num_warps];

    kernel_ballot<<<grid, block>>>(d_counts, N);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_counts, d_counts, num_warps * sizeof(int),
                          cudaMemcpyDeviceToHost));

    std::printf("  Warp 0 (idx 0–31):  ballot says %d lanes have idx%%3==0\n",
                h_counts[0]);
    std::printf("  Warp 1 (idx 32–63): ballot says %d lanes have idx%%3==0\n",
                h_counts[1]);
    std::printf("  (expected: ~10–11 per warp for a random 32-element range)\n");

    CUDA_CHECK(cudaFree(d_counts));
    delete[] h_counts;
}

// ═════════════════════════════════════════════════════════════════════════════
// D.  WARP SHUFFLE REDUCTION — sum without shared memory
//
// __shfl_down_sync(mask, val, delta):
//   Lane i receives the value that lane (i + delta) currently holds in
//   its 'val' register.  Lanes with (i + delta) >= 32 receive their own
//   value (no wrap-around).  All lanes in mask participate simultaneously.
//
// Tree reduction pattern (log2(32) = 5 steps):
//   Initial:  [a0, a1, a2, ..., a31]
//   delta=16: lane i += lane(i+16).val  → first 16 lanes hold partial sums
//   delta=8:  lane i += lane(i+8).val   → first 8 lanes hold partial sums
//   delta=4:  ...
//   delta=2:  ...
//   delta=1:  lane 0 holds the warp sum
//
// No shared memory round-trip.  Data moves through the register file via
// dedicated hardware interconnect — essentially zero latency.
// This is the fastest intra-warp reduction possible.
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_warp_reduce(const int* g_in, int* g_out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int val = (idx < N) ? g_in[idx] : 0;

    // Warp-level reduction: 5 steps, each halving the active set.
    // After the loop, lane 0 of each warp holds the sum of all 32 lanes.
    for (int delta = 16; delta > 0; delta >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, delta);
    }

    // Lane 0 of each warp writes its partial sum to global memory.
    // atomicAdd accumulates across all warps to produce the total sum.
    // In production you would use two-level reduction (warp→block→global)
    // via shared memory to reduce atomic contention, but this is cleaner
    // for demonstration.
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(g_out, val);
    }
}

static void demo_warp_reduce() {
    std::printf("\n[D] Warp Shuffle Reduction (sum of 1..N)\n");

    const int N = 1024;
    int h_in[N];
    long long expected = 0;
    for (int i = 0; i < N; ++i) { h_in[i] = i + 1; expected += i + 1; }

    int *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in,  N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(int)));

    kernel_warp_reduce<<<(N + 255) / 256, 256>>>(d_in, d_out, N);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    int result;
    CUDA_CHECK(cudaMemcpy(&result, d_out, sizeof(int), cudaMemcpyDeviceToHost));

    std::printf("  sum(1..%d) = %d  (expected %lld)  %s\n",
                N, result, expected, result == (int)expected ? "✓" : "✗ WRONG");

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

// ═════════════════════════════════════════════════════════════════════════════
// E.  ACTIVE MASK — observing partial warps
//
// __activemask() returns a 32-bit mask of which lanes in the current warp
// are currently executing.  Lanes in a partial warp (last warp of a block
// when blockDim.x is not a multiple of 32) have their bits cleared.
//
// This is subtly different from the participation mask passed to _sync
// intrinsics.  __activemask() is a snapshot of who is executing right now;
// it's the safe way to build a participation mask when you don't know
// statically which lanes are active.
//
// Launch 48 threads = 1 full warp (32) + 1 partial warp (16).
// Expected output:
//   Warp 0: activemask = 0xFFFFFFFF  (32 active lanes)
//   Warp 1: activemask = 0x0000FFFF  (16 active lanes — low 16 bits set)
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_activemask() {
    unsigned int mask = __activemask();
    int lane    = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    if (lane == 0) {
        printf("  Warp %d: activemask=0x%08X  (%d active lanes)\n",
               warp_id, mask, __popc(mask));
    }
}

static void demo_active_mask() {
    std::printf("\n[E] Active Mask — partial warp observation\n");
    std::printf("  Launching 48 threads (1 full warp + 1 partial warp of 16):\n");

    // 1 block of 48 threads → warp 0: threads 0–31, warp 1: threads 32–47
    kernel_activemask<<<1, 48>>>();
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::printf("  The hardware allocates a 32-slot warp for warp 1 but\n");
    std::printf("  masks off lanes 16–31.  They consume a warp slot but\n");
    std::printf("  produce no results — a minor inefficiency in kernels\n");
    std::printf("  whose N is not a multiple of 32.\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────
void run_demo_03_warps_and_sms() {
    print_banner("Demo 03 — Warps (\"Spawns\") and Streaming Multiprocessors");

    std::printf(
        "\n  Terminology note: the user asked about 'spawns' —\n"
        "  the correct CUDA term is WARP: a group of 32 threads\n"
        "  that execute the same instruction in lockstep (SIMT).\n"
        "  Warps are the true unit of GPU scheduling, not threads.\n");

    demo_sm_identification();

    const int N = 1 << 22;   // 4M elements for divergence timing
    float* d_buf;
    CUDA_CHECK(cudaMalloc(&d_buf, N * sizeof(float)));

    demo_warp_divergence(d_buf, N);

    CUDA_CHECK(cudaFree(d_buf));

    demo_warp_ballot(1024);
    demo_warp_reduce();
    demo_active_mask();
}
