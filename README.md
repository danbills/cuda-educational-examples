# CUDA Architecture Educational Demos

A comprehensive educational suite designed to demonstrate GPU architecture concepts and CUDA optimization techniques, ranging from basic thread indexing to industrial-grade Tensor Core programming.

## Project Structure
- **[ARCHITECTURE.md](ARCHITECTURE.md)**: Deep-dive documentation on SASS, PTX, Tiling, and the modern Deep Learning stack.
- **[GEMINI.md](GEMINI.md)**: Instructional context for AI agents working in this repository.

---

## Educational Modules

| Module | Description | Source Code |
| :--- | :--- | :--- |
| **01** | **Device Properties** | [01_device_properties.cu](src/01_device_properties.cu) |
| **02** | **Thread Indexing** | [02_thread_indexing.cu](src/02_thread_indexing.cu) |
| **03** | **Warps & SMs** | [03_warps_and_sms.cu](src/03_warps_and_sms.cu) |
| **04** | **Memory Hierarchy** | [04_memory_hierarchy.cu](src/04_memory_hierarchy.cu) |
| **05** | **Occupancy & CG** | [05_occupancy.cu](src/05_occupancy.cu) |
| **06** | **cuBLAS MatMul** | [06_cublas_matmul.cu](src/06_cublas_matmul.cu) |
| **07** | **Batching & Roofline** | [07_batched_inference.cu](src/07_batched_inference.cu) |
| **08** | **cuBLASLt Fusion** | [08_fused_ops.cu](src/08_fused_ops.cu) |
| **09** | **INT8 & FP8 Survey** | [09_int8_fp8.cu](src/09_int8_fp8.cu) |
| **10** | **Dimension Penalties** | [10_dimension_penalty.cu](src/10_dimension_penalty.cu) |
| **11** | **Async Copy (`cp.async`)** | [11_async_copy.cu](src/11_async_copy.cu) |
| **12** | **Warp Match** | [12_warp_match.cu](src/12_warp_match.cu) |
| **13** | **L2 Persistence** | [13_l2_persistence.cu](src/13_l2_persistence.cu) |
| **14** | **CUDA Graphs** | [14_cuda_graphs.cu](src/14_cuda_graphs.cu) |
| **15** | **WMMA Tensor Cores** | [15_wmma_matmul.cu](src/15_wmma_matmul.cu) |
| **16** | **Stream Overlap** | [16_stream_overlap.cu](src/16_stream_overlap.cu) |
| **17** | **Texture Memory** | [17_texture_memory.cu](src/17_texture_memory.cu) |
| **18** | **WMMA Epilogue Fusion** | [18_wmma_fusion.cu](src/18_wmma_fusion.cu) |
| **19** | **Tiled Shared WMMA** | [19_tiled_wmma.cu](src/19_tiled_wmma.cu) |
| **20** | **RTX 4090 FP8** | [20_fp8_tensor_cores.cu](src/20_fp8_tensor_cores.cu) |
| **21** | **L2 Mega-Cache Cliff** | [21_l2_mega_cache.cu](src/21_l2_mega_cache.cu) |
| **22** | **Packed Bfloat16x2** | [22_bfloat16x2_packed.cu](src/22_bfloat16x2_packed.cu) |

---

## Building and Running

### Prerequisites
- **CUDA Toolkit 13.x**
- **CMake 3.25+**
- **Architecture Support**: Ampere (`sm_86`) or Ada Lovelace (`sm_89`)

### Build Instructions
```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### Run
```bash
./cuda_demo
```

## Hardware Specifics
- **RTX 3070 Ti (Ampere)**: Supports modules 01-19 and 21-22.
- **RTX 4090 (Ada Lovelace)**: Full support for all modules including **FP8 Tensor Cores** (Demo 20) and **72MB L2 Cache** (Demo 21).
