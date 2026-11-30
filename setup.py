import os
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

hip_flags = ["-O3", "-std=c++17"]
# 可通过环境变量显式指定架构，例如: HIP_RDNA_ARCH=gfx1100
arch = os.environ.get("HIP_RDNA_ARCH", "").strip()
if arch:
    for a in arch.split(";"):
        if a:
            hip_flags.append(f"--offload-arch={a}")

ext_modules = [
    CUDAExtension(
        name="hip_rdna._C",
        sources=[
            "csrc/bindings.cpp",
            "csrc/linear.hip",
        ],
        include_dirs=[os.path.abspath("csrc")],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++17"],
            "nvcc": hip_flags,  # PyTorch BuildExtension on ROCm forwards "nvcc" flags to hipcc
        },
    )
]

setup(
    name="hip-rdna",
    version="0.1.0",
    packages=find_packages(include=["hip_rdna*"]),
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
)
