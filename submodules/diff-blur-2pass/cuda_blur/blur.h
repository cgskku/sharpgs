#ifndef WARPER_H
#define WARPER_H

#pragma once
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cmath>
#include <torch/extension.h>

namespace CudaBlur {
    class Blur {
    public:
        static std::vector<torch::Tensor> forward(
            torch::Tensor RGB,
            torch::Tensor sigma_map);

        static torch::Tensor backward(
            torch::Tensor dL_dout_blur,
            torch::Tensor sigma_map,
            const std::vector<torch::Tensor>& forward_tensors);
    };
}

#endif 