# GEMINI.md — CUDA Educational Demos Context

This file serves as the instructional foundation for Gemini CLI when working in this repository.

## Project Overview
This repository is a comprehensive educational suite designed to demonstrate GPU architecture concepts and CUDA optimization techniques. It covers everything from basic thread indexing to industrial-grade Tensor Core programming.

### Key Technologies
- **Language**: CUDA C++ (C++17 standard)
- **Build System**: CMake 3.25+
- **Architectures**: Ampere (`sm_86`) and Ada Lovelace (`sm_89`)
- **Libraries**: `cudart`, `cublas`, `cublasLt`

## Project Structure
- `src/`: Contains numbered demo modules (`01_...` to `22_...`). Each module implements a specific concept.
- `include/`: Shared utilities, primarily `cuda_demo_utils.cuh`, which provides error-checking macros (`CUDA_CHECK`, `CUBLAS_CHECK`) and timing helpers.
- `CMakeLists.txt`: Orchestrates the build by compiling each demo as a relocatable object library.
- `ARCHITECTURE.md`: Deep-dive documentation on SASS, PTX, Tiling, and the modern Deep Learning stack.

## Building and Running
### Build Commands
```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### Execution
```bash
./cuda_demo
```

### Analysis & Profiling
```bash
/opt/cuda/bin/compute-sanitizer ./cuda_demo      # Memory/race checking
/opt/cuda/bin/ncu --set full ./cuda_demo         # Nsight Compute (Kernel profiling)
/opt/cuda/bin/nsys profile --stats=true ./cuda_demo # Nsight Systems (Timeline analysis)
```

## Development Conventions
1. **Error Handling**: Every CUDA/cuBLAS API call MUST be wrapped in `CUDA_CHECK()` or `CUBLAS_CHECK()`.
2. **Kernel Launches**: Always use `CUDA_CHECK_LAST()` immediately after a kernel launch (`<<<...>>>`) to catch configuration errors.
3. **Timing**: Use the `time_kernel` helper from `cuda_demo_utils.cuh` for consistent benchmarking.
4. **Architecture Guards**: Features specific to the RTX 4090 (FP8, massive L2) must be guarded with architecture-specific runtime checks or `#if __CUDA_ARCH__` macros to maintain backwards compatibility with the RTX 3070 Ti.
5. **Memory Management**: Prefer Pinned Memory (`cudaHostAlloc`) for demos involving stream overlap to enable DMA engines.

## Advanced Topics Covered
- **Memory**: Coalescing, Bank Conflicts, L2 Persistence, Tiling.
- **Compute**: Warp Shuffles, WMMA (Tensor Cores), FP8, SIMD-within-SIMT.
- **System**: CUDA Graphs, Stream Overlap, CPU Launch Overhead.
