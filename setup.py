"""Build the three small operators used at inference time."""

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="symmbreak",
    version="0.1.0",
    description="Orientation-guided non-rigid point cloud registration",
    python_requires=">=3.8",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            "symmbreak._native",
            ["symmbreak/extensions/bindings.cpp", "symmbreak/extensions/knn.cu"],
            extra_compile_args={"cxx": ["-O3", "-g0"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
