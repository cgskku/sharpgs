from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os
os.path.dirname(os.path.abspath(__file__))

setup(
    name="diff_blur_2pass",
    packages=['diff_blur_2pass'],
    ext_modules=[
        CUDAExtension(
            name="diff_blur_2pass._C",
            sources=[
            "cuda_blur/forward.cu",
            "cuda_blur/backward.cu",
            "diff_blur.cpp"],
            extra_compile_args={"nvcc": ["-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "../third_party/glm/")]})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
