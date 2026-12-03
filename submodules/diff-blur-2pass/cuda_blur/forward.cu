#include "blur.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <math.h>

// horizontal pass for diff blur
__global__ void horizontalBlurCUDA(
    const int C, const int H, const int W,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> RGB,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> sigma_map,
    torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> temp_RGB,
    torch::PackedTensorAccessor<float, 2, torch::RestrictPtrTraits, size_t> temp_weight,
    torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> temp_dRGB,
    torch::PackedTensorAccessor<float, 2, torch::RestrictPtrTraits, size_t> temp_dweight)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x >= W || y >= H) return;

    float sigma = sigma_map[0][y][x];
    float sigma2 = sigma * sigma;
    float inv_sigma2 = 1.0f / (2.0f * sigma2 + 1e-6f);
    int kernel_radius = max(1, (int)(3.0f * sigma));

    float sumRGB[3] = {0.0f, 0.0f, 0.0f};
    float sumWeight = 0.0f;
    float sum_dRGB[3] = {0.0f, 0.0f, 0.0f};
    float sum_dWeight = 0.0f;

    for (int kx = -kernel_radius; kx <= kernel_radius; ++kx) {
        int xx = x + kx;
        if(xx < 0) xx = -xx;
        if(xx >= W) xx = 2 * W - xx - 2;

        float dist2 = float(kx * kx);
        float kernel_val = expf(-dist2 * inv_sigma2);
        float dkernel = (dist2 / (sigma * sigma2 + 1e-6f)) * kernel_val;

        sumWeight += kernel_val;
        sum_dWeight += dkernel;
        for (int c = 0; c < C; ++c) {
            float val = RGB[c][y][xx];
            sumRGB[c] += val * kernel_val;
            sum_dRGB[c] += val * dkernel;
        }
    }

    for (int c = 0; c < C; ++c) {
        temp_RGB[c][y][x] = sumRGB[c];
        temp_dRGB[c][y][x] = sum_dRGB[c];
    }
    temp_weight[y][x] = sumWeight;
    temp_dweight[y][x] = sum_dWeight;
}

// vertical pass for diff blur
__global__ void verticalBlurCUDA(
    const int C, const int H, const int W,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> temp_RGB,
    const torch::PackedTensorAccessor<float, 2, torch::RestrictPtrTraits, size_t> temp_weight,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> temp_dRGB,
    const torch::PackedTensorAccessor<float, 2, torch::RestrictPtrTraits, size_t> temp_dweight,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> sigma_map,
    torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> out_blur,
    torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> sum,
    torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> sum_dkernel_dsigma,
    torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> dRGB_kernel_dsigma)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x >= W || y >= H) return;

    float sigma = sigma_map[0][y][x];
    float sigma2 = sigma * sigma;
    float inv_sigma2 = 1.0f / (2.0f * sigma2 + 1e-6f);
    int kernel_radius = max(1, (int)(3.0f * sigma));

    float finalRGB[3] = {0.0f, 0.0f, 0.0f};
    float final_dRGB[3] = {0.0f, 0.0f, 0.0f};
    float finalWeight = 0.0f;
    float final_dWeight = 0.0f;

    for (int ky = -kernel_radius; ky <= kernel_radius; ++ky) {
        int yy = y + ky;
        if(yy < 0) yy = -yy;
        if(yy >= H) yy = 2 * H - yy - 2;

        float dist2 = float(ky * ky);
        float kernel_val = expf(-dist2 * inv_sigma2);
        float dkernel = (dist2 / (sigma * sigma2 + 1e-6f)) * kernel_val;

        finalWeight += temp_weight[yy][x] * kernel_val;
        final_dWeight += temp_weight[yy][x] * dkernel + temp_dweight[yy][x] * kernel_val;
        for (int c = 0; c < C; ++c) {
            finalRGB[c] += temp_RGB[c][yy][x] * kernel_val;
            final_dRGB[c] += temp_RGB[c][yy][x] * dkernel + temp_dRGB[c][yy][x] * kernel_val;
        }
    }
    
    float inv_finalWeight = 1.0f / (finalWeight + 1e-6f);
    for (int c = 0; c < C; ++c) {
        out_blur[c][y][x] = finalRGB[c] * inv_finalWeight;
        dRGB_kernel_dsigma[c][y][x] = final_dRGB[c];
    }
    sum[0][y][x] = finalWeight;
    sum_dkernel_dsigma[0][y][x] = final_dWeight;
}

std::vector<torch::Tensor> CudaBlur::Blur::forward(
    torch::Tensor RGB,
    torch::Tensor sigma_map)
{
    const int C = RGB.size(0), H = RGB.size(1), W = RGB.size(2);
    const dim3 threads(16, 16);
    const dim3 blocks((W + threads.x - 1) / threads.x, (H + threads.y - 1) / threads.y);

    auto options = RGB.options();
    torch::Tensor temp_RGB = torch::zeros({C, H, W}, options);
    torch::Tensor temp_dRGB = torch::zeros({C, H, W}, options);
    torch::Tensor temp_weight = torch::zeros({H, W}, options);
    torch::Tensor temp_dweight = torch::zeros({H, W}, options);
    torch::Tensor out_blur = torch::zeros({C, H, W}, options);
    torch::Tensor sum = torch::zeros({1, H, W}, options);
    torch::Tensor sum_dkernel_dsigma = torch::zeros({1, H, W}, options);
    torch::Tensor dRGB_kernel_dsigma = torch::zeros({C, H, W}, options);

    // horizontal pass for diff blur
    horizontalBlurCUDA<<<blocks, threads>>>(
        C, H, W,
        RGB.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        sigma_map.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        temp_RGB.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        temp_weight.packed_accessor<float, 2, torch::RestrictPtrTraits, size_t>(),
        temp_dRGB.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        temp_dweight.packed_accessor<float, 2, torch::RestrictPtrTraits, size_t>());
    // vertical pass for diff blur
    verticalBlurCUDA<<<blocks, threads>>>(
        C, H, W,
        temp_RGB.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        temp_weight.packed_accessor<float, 2, torch::RestrictPtrTraits, size_t>(),
        temp_dRGB.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        temp_dweight.packed_accessor<float, 2, torch::RestrictPtrTraits, size_t>(),
        sigma_map.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        out_blur.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        sum.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        sum_dkernel_dsigma.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        dRGB_kernel_dsigma.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>());
    
    return {out_blur, sum, sum_dkernel_dsigma, dRGB_kernel_dsigma, temp_RGB, temp_dRGB, temp_weight, temp_dweight};
}