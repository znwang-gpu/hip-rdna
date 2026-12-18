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
    const torch::Tensor& x, const torch::Tensor& weight, double eps, double weight_offset);

std::tuple<torch::Tensor, torch::Tensor> fused_add_rmsnorm_cuda(
    const torch::Tensor& x, const torch::Tensor& residual, const torch::Tensor& weight,
    double eps, double weight_offset);

torch::Tensor fused_swiglu_linear_cuda(
    const torch::Tensor& x, const torch::Tensor& w_gate, const torch::Tensor& w_up);

torch::Tensor fused_swiglu_w4a16_cuda(
    const torch::Tensor& x,
    const torch::Tensor& qw_gate, const torch::Tensor& s_gate, const torch::Tensor& z_gate,
    const torch::Tensor& qw_up,   const torch::Tensor& s_up,   const torch::Tensor& z_up,
    int64_t group_size);

void kv_cache_update_at_pos_cuda(const torch::Tensor& k_new, const torch::Tensor& v_new, torch::Tensor& k_cache, torch::Tensor& v_cache, const torch::Tensor& pos_gpu);
torch::Tensor decode_attention_gqa_cuda(
    const torch::Tensor& q, const torch::Tensor& k_cache, const torch::Tensor& v_cache,
    int64_t seq_len, double scale, const c10::optional<torch::Tensor>& seq_lens);

torch::Tensor fused_moe_w4a16_cuda(
    const torch::Tensor& x,
    const torch::Tensor& w1_qw, const torch::Tensor& w1_s, const torch::Tensor& w1_z,
    const torch::Tensor& w2_qw, const torch::Tensor& w2_s, const torch::Tensor& w2_z,
    const torch::Tensor& topk_idx, const torch::Tensor& topk_w, int64_t group_size);


std::tuple<torch::Tensor, torch::Tensor> gated_delta_rule_decode_cuda(
    const torch::Tensor& query, const torch::Tensor& key, const torch::Tensor& value,
    const torch::Tensor& g, const torch::Tensor& beta, const torch::Tensor& state, bool use_l2norm);

torch::Tensor gated_delta_rule_verify_cuda(const torch::Tensor& query, const torch::Tensor& key, const torch::Tensor& value, const torch::Tensor& g, const torch::Tensor& beta, torch::Tensor& state, torch::Tensor& state_bak, bool use_l2norm);
torch::Tensor causal_conv1d_verify_cuda(const torch::Tensor& hidden_states, torch::Tensor& conv_state, torch::Tensor& conv_bak, const torch::Tensor& weight, bool use_silu);
torch::Tensor causal_conv1d_update_cuda(
    const torch::Tensor& hidden_states, torch::Tensor& conv_state, const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias, bool use_silu);

torch::Tensor rmsnorm_gated_cuda(const torch::Tensor& x, const torch::Tensor& gate, const torch::Tensor& weight, double eps, bool use_sigmoid);
torch::Tensor hc_mix_mean_cuda(const torch::Tensor& up_out, const torch::Tensor& normed, int64_t hc_count);
torch::Tensor hc_inject_add_cuda(const torch::Tensor& hyper_in, const torch::Tensor& h_out, const torch::Tensor& inj_raw, int64_t hc_count);

torch::Tensor grouped_rmsnorm_cuda(
    const torch::Tensor& x, const torch::Tensor& weight, int64_t group_size, double eps, double weight_offset);


int64_t pcie_comm_create_single_proc(int64_t max_bytes, int64_t dev0, int64_t dev1);
int64_t pcie_comm_open_shm(const std::string& shm_name, int64_t rank, int64_t max_bytes, bool create);
void pcie_comm_destroy(int64_t handle);
void pcie_allreduce_rank_cuda(int64_t handle, int64_t rank, const torch::Tensor& x, torch::Tensor& out);

}  // namespace hip_rdna

TORCH_LIBRARY(hip_rdna, m) {
    m.def("pcie_allreduce_rank(int handle, int rank, Tensor x, Tensor(a!) out) -> ()");
    m.def("gated_delta_rule_decode(Tensor query, Tensor key, Tensor value, Tensor g, Tensor beta, Tensor state, bool use_l2norm=True) -> (Tensor, Tensor)");
    m.def("gated_delta_rule_verify(Tensor query, Tensor key, Tensor value, Tensor g, Tensor beta, Tensor(a!) state, Tensor(b!) state_bak, bool use_l2norm=True) -> Tensor");
    m.def("causal_conv1d_verify(Tensor hidden_states, Tensor(a!) conv_state, Tensor(b!) conv_bak, Tensor weight, bool use_silu=True) -> Tensor");
    m.def("causal_conv1d_update(Tensor hidden_states, Tensor(a!) conv_state, Tensor weight, Tensor? bias=None, bool use_silu=True) -> Tensor");
    m.def("rmsnorm_gated(Tensor x, Tensor gate, Tensor weight, float eps=1e-6, bool use_sigmoid=False) -> Tensor");
    m.def("hc_mix_mean(Tensor up_out, Tensor normed, int hc_count=4) -> Tensor");
    m.def("hc_inject_add(Tensor hyper_in, Tensor h_out, Tensor inj_raw, int hc_count=4) -> Tensor");
    m.def("grouped_rmsnorm(Tensor x, Tensor weight, int group_size, float eps=1e-6, float weight_offset=0.0) -> Tensor");
    m.def("linear(Tensor x, Tensor w, Tensor? bias=None) -> Tensor");
    m.def("linear_w4a16(Tensor x, Tensor qweight, Tensor scales, Tensor zeros, Tensor? bias=None, int group_size=128) -> Tensor");
    m.def("dequantize_w4a16(Tensor qweight, Tensor scales, Tensor zeros, int group_size=128) -> Tensor");
    m.def("rmsnorm(Tensor x, Tensor weight, float eps=1e-6, float weight_offset=0.0) -> Tensor");
    m.def("fused_add_rmsnorm(Tensor x, Tensor residual, Tensor weight, float eps=1e-6, float weight_offset=0.0) -> (Tensor, Tensor)");
    m.def("fused_swiglu_linear(Tensor x, Tensor w_gate, Tensor w_up) -> Tensor");
    m.def("fused_swiglu_w4a16(Tensor x, Tensor qw_gate, Tensor s_gate, Tensor z_gate, Tensor qw_up, Tensor s_up, Tensor z_up, int group_size=128) -> Tensor");
    m.def("kv_cache_update_at_pos(Tensor k_new, Tensor v_new, Tensor(a!) k_cache, Tensor(b!) v_cache, Tensor pos_gpu) -> ()");
    m.def("decode_attention_gqa(Tensor q, Tensor k_cache, Tensor v_cache, int seq_len=0, float scale=0.0, Tensor? seq_lens=None) -> Tensor");
    m.def("fused_moe_w4a16(Tensor x, Tensor w1_qw, Tensor w1_s, Tensor w1_z, Tensor w2_qw, Tensor w2_s, Tensor w2_z, Tensor topk_idx, Tensor topk_w, int group_size=128) -> Tensor");
}

TORCH_LIBRARY_IMPL(hip_rdna, CUDA, m) {
    m.impl("pcie_allreduce_rank", &hip_rdna::pcie_allreduce_rank_cuda);
    m.impl("gated_delta_rule_decode", &hip_rdna::gated_delta_rule_decode_cuda);
    m.impl("gated_delta_rule_verify", &hip_rdna::gated_delta_rule_verify_cuda);
    m.impl("causal_conv1d_verify", &hip_rdna::causal_conv1d_verify_cuda);
    m.impl("causal_conv1d_update", &hip_rdna::causal_conv1d_update_cuda);
    m.impl("rmsnorm_gated", &hip_rdna::rmsnorm_gated_cuda);
    m.impl("hc_mix_mean", &hip_rdna::hc_mix_mean_cuda);
    m.impl("hc_inject_add", &hip_rdna::hc_inject_add_cuda);
    m.impl("grouped_rmsnorm", &hip_rdna::grouped_rmsnorm_cuda);
    m.impl("linear", &hip_rdna::linear_cuda);
    m.impl("linear_w4a16", &hip_rdna::linear_w4a16_cuda);
    m.impl("dequantize_w4a16", &hip_rdna::dequantize_w4a16_cuda);
    m.impl("rmsnorm", &hip_rdna::rmsnorm_cuda);
    m.impl("fused_add_rmsnorm", &hip_rdna::fused_add_rmsnorm_cuda);
    m.impl("fused_swiglu_linear", &hip_rdna::fused_swiglu_linear_cuda);
    m.impl("fused_swiglu_w4a16", &hip_rdna::fused_swiglu_w4a16_cuda);
    m.impl("kv_cache_update_at_pos", &hip_rdna::kv_cache_update_at_pos_cuda);
    m.impl("decode_attention_gqa", &hip_rdna::decode_attention_gqa_cuda);
    m.impl("fused_moe_w4a16", &hip_rdna::fused_moe_w4a16_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "hip-rdna: High-bandwidth Wave32 HIP operators for AMD RDNA GPUs";
    m.def("pcie_comm_create_single_proc", &hip_rdna::pcie_comm_create_single_proc);
    m.def("pcie_comm_open_shm", &hip_rdna::pcie_comm_open_shm);
    m.def("pcie_comm_destroy", &hip_rdna::pcie_comm_destroy);
}
