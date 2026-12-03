#include "include/utils.h"
#include "cuda_blur/blur.h"

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
ImageBlurCUDA(
    torch::Tensor RGB,
    torch::Tensor sigma_map)
{
    CHECK_INPUT(RGB);
    CHECK_INPUT(sigma_map);

    auto result_tensors = CudaBlur::Blur::forward(RGB, sigma_map);

    return std::make_tuple(
        result_tensors[0], result_tensors[1], result_tensors[2], result_tensors[3],
        result_tensors[4], result_tensors[5], result_tensors[6], result_tensors[7]
    );
}

torch::Tensor ImageBlurBackwardCUDA(
    torch::Tensor dL_dout_blur,
    torch::Tensor sigma_map,
    torch::Tensor out_blur,
    torch::Tensor sum,
    torch::Tensor sum_dkernel_dsigma,
    torch::Tensor dRGB_kernel_dsigma,
    torch::Tensor temp_RGB,
    torch::Tensor temp_dRGB,
    torch::Tensor temp_weight,
    torch::Tensor temp_dweight)
{
    CHECK_INPUT(dL_dout_blur);
    CHECK_INPUT(sigma_map);
    CHECK_INPUT(out_blur);
    CHECK_INPUT(sum);
    CHECK_INPUT(sum_dkernel_dsigma);
    CHECK_INPUT(dRGB_kernel_dsigma);
    CHECK_INPUT(temp_RGB);
    CHECK_INPUT(temp_dRGB);
    CHECK_INPUT(temp_weight);
    CHECK_INPUT(temp_dweight);

    std::vector<torch::Tensor> forward_tensors = {
        out_blur, sum, sum_dkernel_dsigma, dRGB_kernel_dsigma,
        temp_RGB, temp_dRGB, temp_weight, temp_dweight
    };

    return CudaBlur::Blur::backward(dL_dout_blur, sigma_map, forward_tensors);
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("image_blur", &ImageBlurCUDA, "Differentiable Blur Forward (CUDA)");
    m.def("image_blur_backward", &ImageBlurBackwardCUDA, "Differentiable Blur Backward (CUDA)");
}