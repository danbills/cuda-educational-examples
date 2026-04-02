#pragma once
// =============================================================================
// cuda_demo_utils.cuh — Shared utilities for all CUDA educational demos
//
// Included by every .cu translation unit in this project.  Provides:
//   • CUDA_CHECK  — runtime error-checking wrapper for CUDA API calls
//   • CUDA_CHECK_LAST — check cudaGetLastError() after a kernel launch
//   • time_kernel  — RAII-free CUDA event timing helper
//   • print_banner / print_rule — visual separators for terminal output
//
// Graduate-level note on error handling philosophy:
//   The CUDA Runtime API returns cudaError_t for every call.  Ignoring these
//   return values is a common beginner mistake that leads to silent wrong
//   results.  In production code you would propagate errors; in educational
//   demos we abort loudly so the student sees exactly which call failed.
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// ─────────────────────────────────────────────────────────────────────────────
// CUBLAS_CHECK
//
// Wraps any expression that returns cublasStatus_t.
// ─────────────────────────────────────────────────────────────────────────────
inline const char* _cublasGetErrorEnum(cublasStatus_t error) {
    switch (error) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
    }
    return "<unknown>";
}

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t _status = (call);                                       \
        if (_status != CUBLAS_STATUS_SUCCESS) {                                \
            std::fprintf(stderr,                                               \
                "[CUBLAS ERROR] %s:%d in %s\n  %s\n",                          \
                __FILE__, __LINE__, __func__,                                  \
                _cublasGetErrorEnum(_status));                                 \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ─────────────────────────────────────────────────────────────────────────────
// CUDA_CHECK
//
// Wraps any expression that returns cudaError_t.  On failure prints:
//   [CUDA ERROR] <file>:<line> in <function>
//     <ErrorName>: <human-readable description>
// and calls std::abort().
//
// Usage:
//   CUDA_CHECK(cudaMalloc(&ptr, bytes));
//   CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
// ─────────────────────────────────────────────────────────────────────────────
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr,                                               \
                "[CUDA ERROR] %s:%d in %s\n  %s: %s\n",                       \
                __FILE__, __LINE__, __func__,                                  \
                cudaGetErrorName(_err), cudaGetErrorString(_err));             \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ─────────────────────────────────────────────────────────────────────────────
// CUDA_CHECK_LAST
//
// Kernel launches return void, so launch errors are "sticky" — they sit in
// a per-thread error slot until you call cudaGetLastError() or
// cudaDeviceSynchronize().  Call this immediately after <<<...>>> to catch
// invalid launch parameters (bad grid/block dims, too much shared memory, etc.)
//
// Execution errors (out-of-bounds access, illegal instruction) are only
// surfaced after cudaDeviceSynchronize(), so always pair:
//   my_kernel<<<grid,block>>>();
//   CUDA_CHECK_LAST();                  // catches launch config errors
//   CUDA_CHECK(cudaDeviceSynchronize()); // surfaces execution errors
// ─────────────────────────────────────────────────────────────────────────────
#define CUDA_CHECK_LAST()  CUDA_CHECK(cudaGetLastError())

// ─────────────────────────────────────────────────────────────────────────────
// time_kernel — measure wall time of a kernel using CUDA Events
//
// CUDA Events are hardware timestamps inserted into a GPU command stream.
// cudaEventRecord(e, stream) enqueues a timestamp marker; the GPU fills it
// in as it executes the stream in order.  cudaEventElapsedTime() computes
// the delta in milliseconds with ~0.5 µs resolution.
//
// This is far more accurate than host-side clock() because it measures GPU
// execution time, not PCIe round-trip + driver overhead.
//
// Parameters:
//   label     — printed before the result
//   fn        — a zero-argument callable that launches the kernel
//   warmup    — number of warmup iterations (not timed)
//   iters     — number of timed iterations (time is averaged)
//
// Usage:
//   time_kernel("coalesced_read", [&](){
//       coalesced_read<<<grid, block>>>(d_in, d_out, N);
//   });
// ─────────────────────────────────────────────────────────────────────────────
template<typename F>
float time_kernel(const char* label, F fn, int warmup = 2, int iters = 10) {
    // Warmup: JIT compilation and cache warm-up can inflate the first launch.
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start, /*stream=*/0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(stop, 0));

    // CPU blocks here until the stop event is stamped by the GPU.
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= iters;  // average per iteration

    std::printf("  %-50s  %8.3f ms\n", label, ms);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

// ─────────────────────────────────────────────────────────────────────────────
// Terminal formatting helpers
// ─────────────────────────────────────────────────────────────────────────────
static constexpr int BANNER_WIDTH = 72;

inline void print_rule() {
    for (int i = 0; i < BANNER_WIDTH; ++i) std::putchar('-');
    std::putchar('\n');
}

inline void print_banner(const char* title) {
    std::putchar('\n');
    print_rule();
    std::printf("  %s\n", title);
    print_rule();
}

// Human-readable byte counts
inline void print_bytes(const char* label, size_t bytes) {
    if (bytes >= (1ULL << 30))
        std::printf("  %-40s  %.2f GiB\n", label, bytes / (double)(1ULL << 30));
    else if (bytes >= (1ULL << 20))
        std::printf("  %-40s  %.2f MiB\n", label, bytes / (double)(1ULL << 20));
    else if (bytes >= (1ULL << 10))
        std::printf("  %-40s  %.2f KiB\n", label, bytes / (double)(1ULL << 10));
    else
        std::printf("  %-40s  %zu B\n",   label, bytes);
}
