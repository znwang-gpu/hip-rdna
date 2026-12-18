import os
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
from torch.utils.hipify import hipify_python

hip_flags = ["-O3", "-std=c++17"]
arch = os.environ.get("HIP_RDNA_ARCH", "").strip()
if arch:
    for a in arch.split(";"):
        if a:
            hip_flags.append(f"--offload-arch={a}")

_orig_hipify = hipify_python.hipify
hipify_python.hipify = lambda *args, **kwargs: {}
try:
    ext_modules = [
        CUDAExtension(
            name="hip_rdna._C",
            sources=[
                "csrc/bindings.cpp",
                "csrc/linear.hip",
                "csrc/w4a16.hip",
                "csrc/rmsnorm.hip",
                "csrc/swiglu.hip",
                "csrc/attention.hip",
                "csrc/gated_deltanet.hip",
                "csrc/comm_pcie.hip",
                "csrc/moe_w4a16.hip",
            ],
            include_dirs=[os.path.abspath("csrc")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": hip_flags,
            },
        )
    ]
finally:
    hipify_python.hipify = _orig_hipify

setup(
    name="hip-rdna",
    version="0.6.0",
    packages=find_packages(include=["hip_rdna*"]),
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
)
