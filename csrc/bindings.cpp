#include <torch/extension.h>
#include <torch/library.h>

namespace hip_rdna {

torch::Tensor linear_cuda(
    const torch::Tensor& x, const torch::Tensor& w, const c10::optional<torch::Tensor>& bias);

torch::Tensor linear_w4a16_cuda(
    const torch::Tensor& x, const torch::Tensor& qweight, const torch::Tensor& scales,
    const torch::Tensor& zeros, const c10::optional<torch::Tensor>& bias, int64_t group_size);

torch::Tensor dequantize_w4a16_cuda(
    const torch::Tensor& qweight, const torch::Tensor& scales,
    const torch::Tensor& zeros, int64_t group_size);

torch::Tensor rmsnorm_cuda(
    const torch::Tensor& x, const torch::Tensor& weight, double eps);

std::tuple<torch::Tensor, torch::Tensor> fused_add_rmsnorm_cuda(
    const torch::Tensor& x, const torch::Tensor& residual, const torch::Tensor& weight, double eps);

torch::Tensor fused_swiglu_linear_cuda(
    const torch::Tensor& x, const torch::Tensor& w_gate, const torch::Tensor& w_up);

torch::Tensor fused_swiglu_w4a16_cuda(
    const torch::Tensor& x,
    const torch::Tensor& qw_gate, const torch::Tensor& s_gate, const torch::Tensor& z_gate,
    const torch::Tensor& qw_up,   const torch::Tensor& s_up,   const torch::Tensor& z_up,
    int64_t group_size);

torch::Tensor decode_attention_gqa_cuda(
    const torch::Tensor& q, const torch::Tensor& k_cache, const torch::Tensor& v_cache,
    int64_t seq_len, double scale, const c10::optional<torch::Tensor>& seq_lens);

}  // namespace hip_rdna

TORCH_LIBRARY(hip_rdna, m) {
    m.def("linear(Tensor x, Tensor w, Tensor? bias=None) -> Tensor");
    m.def("linear_w4a16(Tensor x, Tensor qweight, Tensor scales, Tensor zeros, Tensor? bias=None, int group_size=128) -> Tensor");
    m.def("dequantize_w4a16(Tensor qweight, Tensor scales, Tensor zeros, int group_size=128) -> Tensor");
    m.def("rmsnorm(Tensor x, Tensor weight, float eps=1e-6) -> Tensor");
    m.def("fused_add_rmsnorm(Tensor x, Tensor residual, Tensor weight, float eps=1e-6) -> (Tensor, Tensor)");
    m.def("fused_swiglu_linear(Tensor x, Tensor w_gate, Tensor w_up) -> Tensor");
    m.def("fused_swiglu_w4a16(Tensor x, Tensor qw_gate, Tensor s_gate, Tensor z_gate, Tensor qw_up, Tensor s_up, Tensor z_up, int group_size=128) -> Tensor");
    m.def("decode_attention_gqa(Tensor q, Tensor k_cache, Tensor v_cache, int seq_len=0, float scale=0.0, Tensor? seq_lens=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(hip_rdna, CUDA, m) {
    m.impl("linear", &hip_rdna::linear_cuda);
    m.impl("linear_w4a16", &hip_rdna::linear_w4a16_cuda);
    m.impl("dequantize_w4a16", &hip_rdna::dequantize_w4a16_cuda);
    m.impl("rmsnorm", &hip_rdna::rmsnorm_cuda);
    m.impl("fused_add_rmsnorm", &hip_rdna::fused_add_rmsnorm_cuda);
    m.impl("fused_swiglu_linear", &hip_rdna::fused_swiglu_linear_cuda);
    m.impl("fused_swiglu_w4a16", &hip_rdna::fused_swiglu_w4a16_cuda);
    m.impl("decode_attention_gqa", &hip_rdna::decode_attention_gqa_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "hip-rdna: High-bandwidth Wave32 HIP operators for AMD RDNA GPUs";
}
