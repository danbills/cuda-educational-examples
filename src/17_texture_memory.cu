// =============================================================================
// 17_texture_memory.cu — Hardware Bilinear Interpolation
//
// TRICK: `cudaTextureObject_t`
//
// GPUs possess dedicated hardware units for texture sampling. These units
// can perform bilinear interpolation and edge clamping completely for
// "free" in silicon, without using any SM arithmetic cycles or registers.
//
// If you're upsampling an image or looking up values in a 2D table,
// this is significantly faster than manual calculation.
// =============================================================================

#include <cstdio>
#include <cuda_runtime.h>
#include "cuda_demo_utils.cuh"

// ═════════════════════════════════════════════════════════════════════════════
// 1. "BEFORE": MANUAL BILINEAR INTERPOLATION
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_manual_interp(const float* in, float* out, int in_w, int in_h, int out_w, int out_h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < out_w && y < out_h) {
        float u = (float)x / (float)out_w * (float)in_w;
        float v = (float)y / (float)out_h * (float)in_h;

        int x1 = (int)u;
        int y1 = (int)v;
        int x2 = min(x1 + 1, in_w - 1);
        int y2 = min(y1 + 1, in_h - 1);

        float dx = u - x1;
        float dy = v - y1;

        float v11 = in[y1 * in_w + x1];
        float v21 = in[y1 * in_w + x2];
        float v12 = in[y2 * in_w + x1];
        float v22 = in[y2 * in_w + x2];

        // Perform the interpolation math in software
        float val = (1.0f - dx) * (1.0f - dy) * v11 +
                    dx * (1.0f - dy) * v21 +
                    (1.0f - dx) * dy * v12 +
                    dx * dy * v22;

        out[y * out_w + x] = val;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. "AFTER": HARDWARE TEXTURE INTERPOLATION
// ═════════════════════════════════════════════════════════════════════════════
__global__ void kernel_texture_interp(cudaTextureObject_t tex, float* out, int out_w, int out_h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < out_w && y < out_h) {
        // Sample the texture using normalized coordinates (0..1)
        float u = (float)x / (float)out_w;
        float v = (float)y / (float)out_h;
        
        // The hardware unit automatically performs the interpolation!
        out[y * out_w + x] = tex2D<float>(tex, u, v);
    }
}

void run_demo_17_texture_memory() {
    print_banner("Demo 17: Texture Memory (Hardware Interpolation)");

    const int in_w = 512, in_h = 512;
    const int out_w = 2048, out_h = 2048;
    const size_t in_bytes = in_w * in_h * sizeof(float);
    const size_t out_bytes = out_w * out_h * sizeof(float);

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));

    std::printf("  Upsampling: %d x %d  ->  %d x %d\n\n", in_w, in_h, out_w, out_h);

    // 1. BEFORE: Manual Math
    dim3 block(16, 16);
    dim3 grid((out_w + 15) / 16, (out_h + 15) / 16);
    time_kernel("BEFORE: Manual Bilinear Interpolation (Soft-ALU)", [&]() {
        kernel_manual_interp<<<grid, block>>>(d_in, d_out, in_w, in_h, out_w, out_h);
    }, 2, 5);

    // 2. AFTER: Hardware Texture Object
    // Create a 2D CUDA Array for the texture
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();
    cudaArray_t cuArray;
    CUDA_CHECK(cudaMallocArray(&cuArray, &channelDesc, in_w, in_h));
    
    // Copy input data to the array
    CUDA_CHECK(cudaMemcpy2DToArray(cuArray, 0, 0, d_in, in_w * sizeof(float), in_w * sizeof(float), in_h, cudaMemcpyDeviceToDevice));

    // Setup the texture resource and parameters
    struct cudaResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = cuArray;

    struct cudaTextureDesc texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0]   = cudaAddressModeClamp;
    texDesc.addressMode[1]   = cudaAddressModeClamp;
    texDesc.filterMode       = cudaFilterModeLinear; // THE TRICK: Bilinear Filtering
    texDesc.readMode         = cudaReadModeElementType;
    texDesc.normalizedCoords = 1;

    // Create the texture object
    cudaTextureObject_t texObj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&texObj, &resDesc, &texDesc, NULL));

    time_kernel("AFTER:  Texture Hardware Interpolation", [&]() {
        kernel_texture_interp<<<grid, block>>>(texObj, d_out, out_w, out_h);
    }, 2, 5);

    // Cleanup
    CUDA_CHECK(cudaDestroyTextureObject(texObj));
    CUDA_CHECK(cudaFreeArray(cuArray));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}
