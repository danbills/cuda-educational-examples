cmake_minimum_required(VERSION 3.25)

# ─────────────────────────────────────────────────────────────────────────────
# CUDA Educational Project
#
# Requires: CUDA 13.x, CMake 3.25+, a GPU with compute capability 8.6
#           (RTX 3070 Ti / GA104 / Ampere).
#
# The CUDA toolkit lives at /opt/cuda on this machine (Arch Linux package
# manager convention) rather than the traditional /usr/local/cuda.  We
# override the compiler and root paths BEFORE the project() call so CMake's
# language detection picks them up on the first configure.
# ─────────────────────────────────────────────────────────────────────────────

set(CMAKE_CUDA_COMPILER "/opt/cuda/bin/nvcc")
set(CUDAToolkit_ROOT    "/opt/cuda")

project(cuda_education LANGUAGES CXX CUDA)

# ── Language standards ────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD          17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD          17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ── GPU architecture ──────────────────────────────────────────────────────────
# sm_86 = Ampere GA10x (RTX 3070 Ti, 3080, 3090 …).
# Producing code for both architectures allows the same binary to run
# optimally on the 3070 Ti and the 4090.
set(CMAKE_CUDA_ARCHITECTURES "86;89")

# ── Toolkit ───────────────────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)

# ── Global NVCC flags (applied to every .cu translation unit) ─────────────────
#   -lineinfo          : embed source-line info for profilers (Nsight, nvprof).
#                        No runtime performance cost; enables source correlation
#                        in compute-sanitizer and Nsight Compute.
#   --extended-lambda  : allow __device__ lambdas (used by cooperative_groups
#                        and any device-side lambda you write).
add_compile_options(
    "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>"
)

# ── Demo OBJECT libraries ─────────────────────────────────────────────────────
# Each .cu file is its own OBJECT library so it compiles independently.
# Incremental builds recompile only the file you edited.
# CUDA_SEPARABLE_COMPILATION produces relocatable device code (.rdc) which
# allows device functions and __constant__ symbols to be shared across
# translation units — the device linker merges them at final link time.

foreach(demo 01_device_properties
             02_thread_indexing
             03_warps_and_sms
             04_memory_hierarchy
             05_occupancy
             06_cublas_matmul
             07_batched_inference
             08_fused_ops
             09_int8_fp8
             10_dimension_penalty
             11_async_copy
             12_warp_match
             13_l2_persistence
             14_cuda_graphs
             15_wmma_matmul
             16_stream_overlap
             17_texture_memory
             18_wmma_fusion
             19_tiled_wmma
             20_fp8_tensor_cores
             21_l2_mega_cache
             22_bfloat16x2_packed)
    add_library(demo_${demo} OBJECT src/${demo}.cu)
    target_include_directories(demo_${demo} PUBLIC ${CMAKE_SOURCE_DIR}/include)
    set_target_properties(demo_${demo} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
endforeach()

# ── Main executable ───────────────────────────────────────────────────────────
add_executable(cuda_demo
    src/main.cu
    $<TARGET_OBJECTS:demo_01_device_properties>
    $<TARGET_OBJECTS:demo_02_thread_indexing>
    $<TARGET_OBJECTS:demo_03_warps_and_sms>
    $<TARGET_OBJECTS:demo_04_memory_hierarchy>
    $<TARGET_OBJECTS:demo_05_occupancy>
    $<TARGET_OBJECTS:demo_06_cublas_matmul>
    $<TARGET_OBJECTS:demo_07_batched_inference>
    $<TARGET_OBJECTS:demo_08_fused_ops>
    $<TARGET_OBJECTS:demo_09_int8_fp8>
    $<TARGET_OBJECTS:demo_10_dimension_penalty>
    $<TARGET_OBJECTS:demo_11_async_copy>
    $<TARGET_OBJECTS:demo_12_warp_match>
    $<TARGET_OBJECTS:demo_13_l2_persistence>
    $<TARGET_OBJECTS:demo_14_cuda_graphs>
    $<TARGET_OBJECTS:demo_15_wmma_matmul>
    $<TARGET_OBJECTS:demo_16_stream_overlap>
    $<TARGET_OBJECTS:demo_17_texture_memory>
    $<TARGET_OBJECTS:demo_18_wmma_fusion>
    $<TARGET_OBJECTS:demo_19_tiled_wmma>
    $<TARGET_OBJECTS:demo_20_fp8_tensor_cores>
    $<TARGET_OBJECTS:demo_21_l2_mega_cache>
    $<TARGET_OBJECTS:demo_22_bfloat16x2_packed>
)

target_include_directories(cuda_demo PRIVATE ${CMAKE_SOURCE_DIR}/include)
# CUDA::cublas  — cuBLAS v2 API (cublasHandle_t, cublasSgemm, cublasGemmEx …)
# CUDA::cublasLt — cuBLAS Lightning (cublasLtMatmul — Tensor Core fine control)
target_link_libraries(cuda_demo PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)

set_target_properties(cuda_demo PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    RUNTIME_OUTPUT_DIRECTORY   ${CMAKE_BINARY_DIR})
