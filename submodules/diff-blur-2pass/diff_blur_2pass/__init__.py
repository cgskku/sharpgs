from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C


def blur_image(
    RGB,
    sigma_map
):
    return _DiffrentiableImageBlur.apply(
        RGB,
        sigma_map
    )

class _DiffrentiableImageBlur(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        RGB,
        sigma_map
    ):
        
        args = (
            RGB,
            sigma_map
        )

        out_blur, sum, sum_dkernel_dsigma, dRGB_kernel_dsigma, temp_RGB, temp_dRGB, temp_weight, temp_dweight = _C.image_blur(*args)
        ctx.save_for_backward(sigma_map, out_blur, sum, sum_dkernel_dsigma, dRGB_kernel_dsigma, temp_RGB, temp_dRGB, temp_weight, temp_dweight)
        
        return out_blur

    @staticmethod
    def backward(ctx, grad_out_blur):
        sigma_map, out_blur, sum, sum_dkernel_dsigma, dRGB_kernel_dsigma, temp_RGB, temp_dRGB, temp_weight, temp_dweight = ctx.saved_tensors

        args = (
            grad_out_blur,
            sigma_map, out_blur, sum, sum_dkernel_dsigma, dRGB_kernel_dsigma, temp_RGB, temp_dRGB, temp_weight, temp_dweight
        )
        grad_sigma = _C.image_blur_backward(*args)

        grads = (None, grad_sigma)

        return grads


class ImageBlur(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, RGB, sigma_map):

        return blur_image(
            RGB,
            sigma_map
        )
        
