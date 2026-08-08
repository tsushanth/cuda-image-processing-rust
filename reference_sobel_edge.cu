#include "kernels.h"
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

__global__ void sobelKernel(const uint8_t* in, uint8_t* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    auto sample = [&](int sx, int sy) -> int {
        sx = min(max(sx, 0), width - 1);
        sy = min(max(sy, 0), height - 1);
        return in[sy * width + sx];
    };

    int gx = -sample(x - 1, y - 1) - 2 * sample(x - 1, y) - sample(x - 1, y + 1)
             + sample(x + 1, y - 1) + 2 * sample(x + 1, y) + sample(x + 1, y + 1);
    int gy = -sample(x - 1, y - 1) - 2 * sample(x, y - 1) - sample(x + 1, y - 1)
             + sample(x - 1, y + 1) + 2 * sample(x, y + 1) + sample(x + 1, y + 1);

    float mag = sqrtf(static_cast<float>(gx * gx + gy * gy));
    out[y * width + x] = static_cast<uint8_t>(min(mag, 255.0f));
}

void cudaSobelEdge(const uint8_t* h_gray, uint8_t* h_out, int width, int height, float* out_ms) {
    size_t bytes = static_cast<size_t>(width) * height;
    uint8_t *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_gray, bytes, cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    sobelKernel<<<grid, block>>>(d_in, d_out, width, height);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    if (out_ms) cudaEventElapsedTime(out_ms, start, stop);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_out);
}

void cpuSobelEdge(const uint8_t* gray, uint8_t* out, int width, int height) {
    auto sample = [&](int sx, int sy) -> int {
        sx = std::min(std::max(sx, 0), width - 1);
        sy = std::min(std::max(sy, 0), height - 1);
        return gray[sy * width + sx];
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int gx = -sample(x - 1, y - 1) - 2 * sample(x - 1, y) - sample(x - 1, y + 1)
                     + sample(x + 1, y - 1) + 2 * sample(x + 1, y) + sample(x + 1, y + 1);
            int gy = -sample(x - 1, y - 1) - 2 * sample(x, y - 1) - sample(x + 1, y - 1)
                     + sample(x - 1, y + 1) + 2 * sample(x, y + 1) + sample(x + 1, y + 1);
            float mag = std::sqrt(static_cast<float>(gx * gx + gy * gy));
            out[y * width + x] = static_cast<uint8_t>(std::min(mag, 255.0f));
        }
    }
}
