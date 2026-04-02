// =============================================================================
// 02_thread_indexing.cu — The "idx Magic": Thread Coordinate System
//
// LESSON: CUDA's execution model is a two-level hierarchy:
//
//   GRID  → composed of BLOCKS  (up to 3D each)
//   BLOCK → composed of THREADS (up to 3D each)
//
// Every thread has six built-in read-only variables that describe its
// position in this hierarchy:
//
//   threadIdx.{x,y,z} — thread index *within* its block  [0, blockDim.{x,y,z})
//   blockIdx.{x,y,z}  — block  index *within* the grid   [0, gridDim.{x,y,z})
//   blockDim.{x,y,z}  — size of a block in each dimension
//   gridDim.{x,y,z}   — size of the grid  in each dimension (in blocks)
//
// The "idx magic" is the formula that converts these six values into a single
// flat integer offset into your data array — the globally unique thread ID.
//
// This demo shows:
//   1. 1D grid/block — the simplest, most common pattern
//   2. 2D grid/block — natural for matrices and images
//   3. 3D grid/block — used in volumetric simulation (CFD, MRI, weather)
//   4. Print-coords kernel — every thread announces its own coordinates
//   5. Block-size timing sweep — how block size affects throughput
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <string>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

// ─────────────────────────────────────────────────────────────────────────────
// Demo 1: 1D indexing
//
// The canonical one-dimensional kernel.  The flat thread ID is:
//
//   idx = blockIdx.x * blockDim.x + threadIdx.x
//
// Think of it as: skip past all previous blocks (blockIdx.x * blockDim.x)
// then add our position within this block (threadIdx.x).
//
// Launch pattern: <<<ceil(N/blockSize), blockSize>>>
//   • blockSize is typically a multiple of 32 (warp size).
//   • 256 is a common default: 8 warps per block, high enough occupancy,
//     small enough to leave room for register/shared-mem headroom.
//   • The boundary guard (idx < N) handles the case where N is not a
//     multiple of blockSize and the last block has leftover threads.
// ─────────────────────────────────────────────────────────────────────────────
__global__ void kernel_1d(int* out, int N) {
    //                  ┌─ which block am I in?
    //                  │           ┌─ how big is each block?
    //                  │           │            ┌─ where am I within the block?
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {          // boundary guard — crucial when N % blockDim.x != 0
        out[idx] = idx;     // write our own flat index as a self-identification
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 2: 2D indexing
//
// For a W×H matrix stored in row-major order (C convention), the natural
// 2D decomposition uses a 2D grid of 2D blocks:
//
//   col  = blockIdx.x * blockDim.x + threadIdx.x    ← moves along columns
//   row  = blockIdx.y * blockDim.y + threadIdx.y    ← moves along rows
//   idx  = row * W + col                            ← row-major flat offset
//
// Key insight: consecutive threads (varying threadIdx.x with fixed
// threadIdx.y) map to consecutive columns in the same row, which are
// consecutive addresses in memory.  This gives *coalesced* global memory
// access — the hardware can combine all 32 lane reads in a warp into a
// single 128-byte transaction.
//
// dim3 is a simple struct { unsigned x, y, z; }.  When you write dim3(W,H),
// z defaults to 1.  When you write just an integer, CMake's CUDA language
// promotes it to dim3(N, 1, 1).
// ─────────────────────────────────────────────────────────────────────────────
__global__ void kernel_2d(int* out, int W, int H) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < W && row < H) {       // TWO guards — both dimensions can overshoot
        int idx = row * W + col;    // row-major flattening
        out[idx] = idx;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 3: 3D indexing
//
// Volumetric grids (e.g., fluid simulation on a 3D mesh) extend the 2D
// pattern into depth:
//
//   x = blockIdx.x * blockDim.x + threadIdx.x   ← fastest varying (column)
//   y = blockIdx.y * blockDim.y + threadIdx.y   ← medium
//   z = blockIdx.z * blockDim.z + threadIdx.z   ← slowest varying (slice)
//   idx = z*(Y*X) + y*X + x                     ← ZYX row-major flattening
//
// Performance note: stepping in Z crosses Y*X elements — each Z-step is a
// giant stride in memory.  For stencil kernels (which read neighbors in all
// three directions), tiling a Z-slice in shared memory is essential to
// avoid repeatedly fetching from global memory.
// ─────────────────────────────────────────────────────────────────────────────
__global__ void kernel_3d(int* out, int X, int Y, int Z) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < X && y < Y && z < Z) {
        int idx = z * (Y * X) + y * X + x;
        out[idx] = idx;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 4: Print-coords kernel
//
// A tiny kernel where every thread announces all twelve of its coordinate
// variables.  Useful to see the full thread ID space with a real launch.
//
// Launch: <<<dim3(2,1,1), dim3(4,1,1)>>> → 2 blocks × 4 threads = 8 threads
//   blockIdx.x ∈ {0, 1}
//   threadIdx.x ∈ {0, 1, 2, 3}
//   blockDim.x = 4,  gridDim.x = 2
//
// REMINDER: device printf output order is non-deterministic.  The hardware
// writes to a ring buffer; the CPU reads it on sync.  Multiple warps write
// concurrently with no ordering guarantee.
// ─────────────────────────────────────────────────────────────────────────────
__global__ void kernel_print_coords() {
    printf("  blk(%u,%u,%u) thr(%u,%u,%u)"
           "  blkDim(%u,%u,%u) gridDim(%u,%u,%u)"
           "  flat_id=%u\n",
           blockIdx.x,  blockIdx.y,  blockIdx.z,
           threadIdx.x, threadIdx.y, threadIdx.z,
           blockDim.x,  blockDim.y,  blockDim.z,
           gridDim.x,   gridDim.y,   gridDim.z,
           blockIdx.x * blockDim.x + threadIdx.x);
}

// ─────────────────────────────────────────────────────────────────────────────
// Timing kernel: simple element-wise double (used only for benchmarking)
// ─────────────────────────────────────────────────────────────────────────────
__global__ void kernel_double(float* out, const float* in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = in[idx] * 2.0f;
}

// ─────────────────────────────────────────────────────────────────────────────
// verify_1d — CPU-side correctness check
// ─────────────────────────────────────────────────────────────────────────────
static void verify_1d(const int* h_out, int N, const char* tag) {
    for (int i = 0; i < N; ++i) {
        if (h_out[i] != i) {
            std::fprintf(stderr, "[%s] Mismatch at idx=%d: got %d\n", tag, i, h_out[i]);
            return;
        }
    }
    std::printf("  [%s] Correctness check passed (N=%d)\n", tag, N);
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────
void run_demo_02_thread_indexing() {
    print_banner("Demo 02 — Thread Indexing: The Idx Magic");

    // ── 1D ────────────────────────────────────────────────────────────────
    {
        const int N = 1 << 20;   // 1M elements
        int *d_out, *h_out;
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(int)));
        h_out = new int[N];

        int blockSize = 256;
        int gridSize  = (N + blockSize - 1) / blockSize;

        std::printf("\n[1D] N=%d  grid=(%d,1,1)  block=(%d,1,1)\n",
                    N, gridSize, blockSize);
        std::printf("  idx = blockIdx.x * %d + threadIdx.x\n", blockSize);

        kernel_1d<<<gridSize, blockSize>>>(d_out, N);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(int), cudaMemcpyDeviceToHost));
        verify_1d(h_out, N, "1D");

        CUDA_CHECK(cudaFree(d_out));
        delete[] h_out;
    }

    // ── 2D ────────────────────────────────────────────────────────────────
    {
        const int W = 1024, H = 512;
        const int N = W * H;
        int *d_out, *h_out;
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(int)));
        h_out = new int[N];

        dim3 block(16, 16);                             // 256 threads, 16×16 tile
        dim3 grid((W + block.x - 1) / block.x,
                  (H + block.y - 1) / block.y);

        std::printf("\n[2D] W=%d H=%d  grid=(%d,%d,1)  block=(%d,%d,1)\n",
                    W, H, grid.x, grid.y, block.x, block.y);
        std::printf("  col = blockIdx.x*%d + threadIdx.x\n", block.x);
        std::printf("  row = blockIdx.y*%d + threadIdx.y\n", block.y);
        std::printf("  idx = row * %d + col\n", W);

        kernel_2d<<<grid, block>>>(d_out, W, H);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(int), cudaMemcpyDeviceToHost));
        verify_1d(h_out, N, "2D flat");

        CUDA_CHECK(cudaFree(d_out));
        delete[] h_out;
    }

    // ── 3D ────────────────────────────────────────────────────────────────
    {
        const int X = 32, Y = 32, Z = 32;
        const int N = X * Y * Z;
        int *d_out, *h_out;
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(int)));
        h_out = new int[N];

        dim3 block(4, 4, 4);    // 64 threads per block in a 4×4×4 cube
        dim3 grid((X + block.x - 1) / block.x,
                  (Y + block.y - 1) / block.y,
                  (Z + block.z - 1) / block.z);

        std::printf("\n[3D] X=%d Y=%d Z=%d  grid=(%d,%d,%d)  block=(%d,%d,%d)\n",
                    X, Y, Z, grid.x, grid.y, grid.z, block.x, block.y, block.z);
        std::printf("  idx = z*(%d*%d) + y*%d + x\n", Y, X, X);

        kernel_3d<<<grid, block>>>(d_out, X, Y, Z);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(int), cudaMemcpyDeviceToHost));
        verify_1d(h_out, N, "3D flat");

        CUDA_CHECK(cudaFree(d_out));
        delete[] h_out;
    }

    // ── Print-coords ───────────────────────────────────────────────────────
    {
        std::printf("\n[Coordinate Print] 2 blocks × 4 threads = 8 threads total\n");
        std::printf("  (output order is non-deterministic — that's intentional)\n");
        kernel_print_coords<<<dim3(2,1,1), dim3(4,1,1)>>>();
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // ── Block-size timing sweep ────────────────────────────────────────────
    // The same kernel, same data, different block sizes.  Shows that block
    // size affects occupancy and therefore throughput — even for a trivially
    // simple kernel.
    {
        const int N = 1 << 20;   // 1M floats
        float *d_in, *d_out;
        CUDA_CHECK(cudaMalloc(&d_in,  N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));

        std::printf("\n[Block-size timing sweep] kernel_double over %d floats\n", N);
        std::printf("  %-50s  %8s\n", "Configuration", "Time (ms)");
        std::printf("  %s\n", std::string(60, '-').c_str());

        for (int bs : {32, 64, 128, 256, 512, 1024}) {
            int gs = (N + bs - 1) / bs;
            char label[64];
            std::snprintf(label, sizeof(label),
                          "block=%4d  grid=%6d  warps/block=%d", bs, gs, bs/32);
            time_kernel(label, [&]{
                kernel_double<<<gs, bs>>>(d_out, d_in, N);
            });
        }

        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
    }
}
