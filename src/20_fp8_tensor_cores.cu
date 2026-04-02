// =============================================================================
// 20_fp8_tensor_cores.cu — 8-bit Floating Point Matrix Multiplication
//
// TRICK: FP8 (E4M3) Hardware Acceleration
//
// The RTX 4090 (sm_89) introduced native FP8 support.
// FP8 E4M3 (4-bit exponent, 3-bit mantissa) is used for forward-pass inference.
// It offers 2x the throughput of FP16 and significantly better accuracy
// than INT8 for neural network activations.
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include "cuda_demo_utils.cuh"

// Helper to check if FP8 is supported on the current device
bool is_fp8_supported() {
    int major, minor;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    return (major > 8 || (major == 8 && minor >= 9));
}

void run_demo_20_fp8_tensor_cores() {
    print_banner("Demo 20: FP8 Tensor Cores (RTX 4090 / Ada Exclusive)");

    if (!is_fp8_supported()) {
        std::printf("  [SKIPPED] FP8 hardware requires sm_89 (RTX 40xx) or sm_90 (Hopper).\n");
        std::printf("            Your current GPU (3070 Ti) is sm_86.\n");
        return;
    }

    const int M = 4096, N = 4096, K = 4096;
    
    cublasLtHandle_t ltHandle;
    CUBLAS_CHECK(cublasLtCreate(&ltHandle));

    // Allocate FP8 matrices
    // CUDA_R_8F_E4M3 is the standard inference format
    void *d_A, *d_B;
    float *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K));
    CUDA_CHECK(cudaMalloc(&d_B, K * N));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));

    // FP8 requires scaling factors (scalars) to maintain precision
    float *d_scale_A, *d_scale_B;
    CUDA_CHECK(cudaMalloc(&d_scale_A, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scale_B, sizeof(float)));

    // Setup descriptors
    cublasLtMatmulDesc_t operationDesc = NULL;
    cublasLtMatrixLayout_t adesc = NULL, bdesc = NULL, cdesc = NULL;
    
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&operationDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&adesc, CUDA_R_8F_E4M3, M, K, M));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&bdesc, CUDA_R_8F_E4M3, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&cdesc, CUDA_R_32F, M, N, M));

    // Set scaling pointers (Ada hardware optimization)
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_A, sizeof(d_scale_A)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_B, sizeof(d_scale_B)));

    float alpha = 1.0f, beta = 0.0f;

    time_kernel("RTX 4090 Native FP8 GEMM", [&]() {
        CUBLAS_CHECK(cublasLtMatmul(ltHandle, operationDesc,
                                    &alpha, d_A, adesc,
                                    d_B, bdesc, &beta,
                                    d_C, cdesc, d_C, cdesc,
                                    NULL, NULL, 0, 0));
    }, 5, 20);

    // Cleanup
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(adesc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(bdesc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(cdesc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(operationDesc));
    CUBLAS_CHECK(cublasLtDestroy(ltHandle));
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_scale_A));
    CUDA_CHECK(cudaFree(d_scale_B));

    std::printf("\n  Note: FP8 on Ada Lovelace offers ~2x the TFLOPS of FP16\n");
    std::printf("        by using specialized 8-bit Tensor Core units.\n");
}
