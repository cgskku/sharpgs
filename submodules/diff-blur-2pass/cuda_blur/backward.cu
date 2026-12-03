#include "blur.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <math.h>


__global__ void verticalBackwardCUDA(
    const int C, const int H, const int W,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> out_blur,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> sum,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> sum_dkernel_dsigma,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> dRGB_kernel_dsigma,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> dL_dout_blur,
    torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> dL_dsigma_vertical)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x >= W || y >= H) return;

    float cur_sum = sum[0][y][x];
    float inv_sum2 = 1.0f / (cur_sum * cur_sum + 1e-6f);
    float dsigma = 0.0f;

    for (int c = 0; c < C; c++) {
        float pixel_out_numerator = out_blur[c][y][x] * cur_sum;
        float dout_blur_dsigma = (dRGB_kernel_dsigma[c][y][x] * cur_sum - pixel_out_numerator * sum_dkernel_dsigma[0][y][x]) * inv_sum2;
        dsigma += dL_dout_blur[c][y][x] * dout_blur_dsigma;
    }
    dL_dsigma_vertical[0][y][x] = dsigma;
}

__global__ void verticalBackwardTempGradScatterCUDA(
    const int C, const int H, const int W,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> dL_dout_blur,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> sigma_map,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> sum,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> out_blur,
    float* dL_dtemp_RGB_ptr,
    float* dL_dtemp_weight_ptr)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x >= W || y >= H) return;

    float sigma_y = sigma_map[0][y][x];
    int radius_y = max(1, (int)(3.0f * sigma_y));
    float sigma2_y = sigma_y * sigma_y;
    float inv_sigma2_y = 1.0f / (2.0f * sigma2_y + 1e-6f);
    float inv_final_weight = 1.0f / (sum[0][y][x] + 1e-6f);

    for (int ky = -radius_y; ky <= radius_y; ++ky)
    {
        int yy = y + ky;
        if (yy < 0 || yy >= H) continue;

        float dist2 = float(ky * ky);
        float kernel_val = expf(-dist2 * inv_sigma2_y);
        
        for (int c = 0; c < C; c++) {
            float grad_rgb_contrib = dL_dout_blur[c][y][x] * kernel_val * inv_final_weight;
            atomicAdd(&dL_dtemp_RGB_ptr[c * H * W + yy * W + x], grad_rgb_contrib);
        }
        float grad_weight_contrib = 0.0f;
        for (int c = 0; c < C; c++){
             grad_weight_contrib -= dL_dout_blur[c][y][x] * out_blur[c][y][x] * kernel_val * inv_final_weight;
        }
        atomicAdd(&dL_dtemp_weight_ptr[yy * W + x], grad_weight_contrib);
    }
}


__global__ void horizontalBackwardCUDA(
    const int C, const int H, const int W,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> dL_dtemp_RGB,
    const torch::PackedTensorAccessor<float, 2, torch::RestrictPtrTraits, size_t> dL_dtemp_weight,
    const torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> temp_dRGB,
    const torch::PackedTensorAccessor<float, 2, torch::RestrictPtrTraits, size_t> temp_dweight,
    torch::PackedTensorAccessor<float, 3, torch::RestrictPtrTraits, size_t> dL_dsigma_horizontal)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x >= W || y >= H) return;
    
    
    float dsigma_h = 0.0f;

    for (int c = 0; c < C; c++) {
        dsigma_h += dL_dtemp_RGB[c][y][x] * temp_dRGB[c][y][x];
    }

    dsigma_h += dL_dtemp_weight[y][x] * temp_dweight[y][x];

    dL_dsigma_horizontal[0][y][x] = dsigma_h;
}


torch::Tensor CudaBlur::Blur::backward(
    torch::Tensor dL_dout_blur,
    torch::Tensor sigma_map,
    const std::vector<torch::Tensor>& forward_tensors)
{
    const auto& out_blur           = forward_tensors[0];
    const auto& sum                = forward_tensors[1];
    const auto& sum_dkernel_dsigma = forward_tensors[2];
    const auto& dRGB_kernel_dsigma = forward_tensors[3];
    const auto& temp_RGB           = forward_tensors[4];
    const auto& temp_dRGB          = forward_tensors[5];
    const auto& temp_weight        = forward_tensors[6];
    const auto& temp_dweight       = forward_tensors[7];

    const int C = temp_RGB.size(0), H = temp_RGB.size(1), W = temp_RGB.size(2);
    const dim3 threads(16, 16);
    const dim3 blocks((W + threads.x - 1) / threads.x, (H + threads.y - 1) / threads.y);
    auto options = sigma_map.options();

    torch::Tensor dL_dsigma_vertical = torch::zeros({1, H, W}, options);
    verticalBackwardCUDA<<<blocks, threads>>>(
        C, H, W,
        out_blur.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        sum.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        sum_dkernel_dsigma.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        dRGB_kernel_dsigma.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        dL_dout_blur.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        dL_dsigma_vertical.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>());

    torch::Tensor dL_dtemp_RGB = torch::zeros({C, H, W}, options);
    torch::Tensor dL_dtemp_weight = torch::zeros({H, W}, options);

    verticalBackwardTempGradScatterCUDA<<<blocks, threads>>>(
        C, H, W,
        dL_dout_blur.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        sigma_map.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        sum.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        out_blur.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        dL_dtemp_RGB.data_ptr<float>(),
        dL_dtemp_weight.data_ptr<float>());
    
    torch::Tensor dL_dsigma_horizontal = torch::zeros({1, H, W}, options);
    horizontalBackwardCUDA<<<blocks, threads>>>(
        C, H, W,
        dL_dtemp_RGB.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        dL_dtemp_weight.packed_accessor<float, 2, torch::RestrictPtrTraits, size_t>(),
        temp_dRGB.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>(),
        temp_dweight.packed_accessor<float, 2, torch::RestrictPtrTraits, size_t>(),
        dL_dsigma_horizontal.packed_accessor<float, 3, torch::RestrictPtrTraits, size_t>());

    torch::Tensor dL_dsigma = dL_dsigma_vertical + dL_dsigma_horizontal;
    return dL_dsigma;
}