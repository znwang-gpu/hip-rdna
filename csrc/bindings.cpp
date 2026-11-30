#include <torch/extension.h>
#include <torch/library.h>

namespace hip_rdna {

torch::Tensor linear_cuda(
    const torch::Tensor& x,
    const torch::Tensor& w,
    const c10::optional<torch::Tensor>& bias
);

}  // namespace hip_rdna

TORCH_LIBRARY(hip_rdna, m) {
    m.def("linear(Tensor x, Tensor w, Tensor? bias=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(hip_rdna, CUDA, m) {
    m.impl("linear", &hip_rdna::linear_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "hip-rdna: High-bandwidth HIP operators for AMD RDNA GPUs";
}
