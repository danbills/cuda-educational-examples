# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build

```bash
# First time (from repo root):
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)
./cuda_demo

# Incremental rebuild (from build/):
cmake --build . -j$(nproc) && ./cuda_demo
```

GPU: RTX 3070 Ti, sm_86 (Ampere). CUDA toolkit at `/opt/cuda` (not `/usr/local/cuda`).

## Analysis tools

```bash
/opt/cuda/bin/compute-sanitizer ./cuda_demo   # memory/race checker
/opt/cuda/bin/ncu --set full ./cuda_demo      # Nsight Compute profiler
/opt/cuda/bin/nsys profile --stats=true ./cuda_demo
```

## Architecture

Each demo is a self-contained `.cu` file compiled as a CMake OBJECT library with `CUDA_SEPARABLE_COMPILATION ON`. `main.cu` links all objects and calls `run_demo_NN_*()` in sequence. Adding a new demo requires:
1. Create `src/NN_name.cu` with a `void run_demo_NN_name()` entry point
2. Add `NN_name` to the `foreach` loop in `CMakeLists.txt`
3. Add `$<TARGET_OBJECTS:demo_NN_name>` to `add_executable` in `CMakeLists.txt`
4. Add forward declaration and call in `src/main.cu`

`include/cuda_demo_utils.cuh` provides shared utilities used by all demos:
- `CUDA_CHECK(call)` / `CUDA_CHECK_LAST()` — error-checking wrappers
- `time_kernel(label, fn, warmup, iters)` — CUDA event timing (returns ms)
- `print_banner(title)` / `print_rule()` — terminal formatting

## Demo modules

| File | Topic |
|------|-------|
| `01_device_properties.cu` | cudaDeviceProp, PTX inline asm (`%%smid`), theoretical bandwidth |
| `02_thread_indexing.cu` | 1D/2D/3D index math, block size sweep |
| `03_warps_and_sms.cu` | Warp divergence, `__ballot_sync`, `__shfl_down_sync` reduce, `__activemask` |
| `04_memory_hierarchy.cu` | Coalesced vs strided access, tiled transpose with `__shared__` (+1 padding), `__constant__` |
| `05_occupancy.cu` | Manual occupancy math, `cudaOccupancyMaxPotentialBlockSize`, `__launch_bounds__`, cooperative groups |
| `06_cublas_matmul.cu` | `cublasSgemm`, `cublasGemmEx` with TF32/FP16/BF16, column-major trick |
| `07_batched_inference.cu` | Roofline model, batch sweep, ping-pong activation buffers, 12-layer MLP timing |
| `08_fused_ops.cu` | cuBLASLt `CUBLASLT_EPILOGUE_RELU_BIAS` / `GELU_BIAS` fusion |
| `09_int8_fp8.cu` | Symmetric INT8 quantization, `CUBLAS_COMPUTE_32I`, FP8 architecture survey |
| `10_dimension_penalty.cu` | Memory coalescing penalty (bad 2D block shapes), warp underutilization |

## Key conventions

- **Column-major trick**: cuBLAS is column-major. Row-major `C = A·B` is computed as `C^T = W^T·A^T` by swapping A↔W and M↔N — zero-copy reinterpretation.
- **INT8 dequantization**: `deq_scale = scale_A * scale_W` where `scale = absmax/127`. The 127 factor is already inside the scale; do **not** divide by 127² again.
- **FP8 (E4M3/E5M2)**: Requires sm_89 (Ada) or sm_90 (Hopper). `cublasLtMatmulAlgoGetHeuristic` returns 0 algorithms on sm_86 — handled gracefully via `cublas_try()`.
- **cuBLASLt bias pointer**: Must be `float*` (FP32), not `__half*`, for epilogue fusion even when the GEMM uses FP16 data.
- **INT8 alignment**: Leading dimensions must be multiples of 4 on sm_86.
- **`alpha`/`beta` for INT32 GEMM**: Must be `int32_t`, not `float`.
