#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <cmath>

#include "common.h"

namespace hip_rdna {

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float load_any_f32(const void* ptr, int64_t idx, int dtype_tag) {
    if (dtype_tag == 0) return reinterpret_cast<const float*>(ptr)[idx];
    if (dtype_tag == 1) return load_scalar_to_f32<true>(reinterpret_cast<const uint16_t*>(ptr) + idx);
    return load_scalar_to_f32<false>(reinterpret_cast<const uint16_t*>(ptr) + idx);
}

static inline int dtype_to_tag(torch::ScalarType dt) {
    if (dt == torch::kFloat32) return 0;
    if (dt == torch::kBFloat16) return 1;
    return 2;
}

// ---------------------------------------------------------------------
// Kernel 1: Fused Recurrent Gated Delta Rule (Decode S=1, DK=128)
// ---------------------------------------------------------------------
template <bool IS_BF16, int DK>
__global__ void gated_delta_rule_decode_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ v_ptr,
    const void* __restrict__ g_ptr,
    const void* __restrict__ beta_ptr,
    float* __restrict__ state_ptr,
    uint16_t* __restrict__ out_ptr,
    int H_k, int H_v, int DV,
    int g_dtype, int beta_dtype,
    bool use_l2norm
) {
    constexpr int K_PER_T = DK / 4;
    const int col_base = blockIdx.x * 32;
    const int h_v = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int tid_col = tid & 31;
    const int tid_k = tid >> 5;
    const int col = col_base + tid_col;

    const int h_k = h_v / (H_v / H_k);

    __shared__ float sq[DK];
    __shared__ float sk[DK];
    __shared__ float smem_norm[8];
    __shared__ float smem_red[4][32];

    float qv = (tid < DK) ? load_scalar_to_f32<IS_BF16>(q_ptr + (static_cast<size_t>(b) * H_k + h_k) * DK + tid) : 0.0f;
    float kv = (tid < DK) ? load_scalar_to_f32<IS_BF16>(k_ptr + (static_cast<size_t>(b) * H_k + h_k) * DK + tid) : 0.0f;

    if (use_l2norm) {
        float q2 = qv * qv, k2 = kv * kv;
        q2 += warp_shfl_xor(q2, 16); k2 += warp_shfl_xor(k2, 16);
        q2 += warp_shfl_xor(q2, 8);  k2 += warp_shfl_xor(k2, 8);
        q2 += warp_shfl_xor(q2, 4);  k2 += warp_shfl_xor(k2, 4);
        q2 += warp_shfl_xor(q2, 2);  k2 += warp_shfl_xor(k2, 2);
        q2 += warp_shfl_xor(q2, 1);  k2 += warp_shfl_xor(k2, 1);
        if (tid_col == 0) {
            smem_norm[tid_k] = q2;
            smem_norm[4 + tid_k] = k2;
        }
        __syncthreads();
        qv *= rsqrtf(smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3] + 1e-6f);
        kv *= rsqrtf(smem_norm[4] + smem_norm[5] + smem_norm[6] + smem_norm[7] + 1e-6f);
    }
    qv *= rsqrtf(static_cast<float>(DK));
    if (tid < DK) { sq[tid] = qv; sk[tid] = kv; }
    __syncthreads();

    if (col >= DV) return;

    const int64_t bh = static_cast<int64_t>(b) * H_v + h_v;
    const float decay = __expf(load_any_f32(g_ptr, bh, g_dtype));
    const float b_val = load_any_f32(beta_ptr, bh, beta_dtype);
    const float v_col = load_scalar_to_f32<IS_BF16>(v_ptr + bh * DV + col);

    float* st_head = state_ptr + bh * DK * DV;
    const int k_start = tid_k * K_PER_T;

    float s_reg[K_PER_T];
    float kv_part = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < K_PER_T; ++r) {
        int ki = k_start + r;
        float sv = st_head[ki * DV + col] * decay;
        s_reg[r] = sv;
        kv_part = fmaf(sv, sk[ki], kv_part);
    }

    smem_red[tid_k][tid_col] = kv_part;
    __syncthreads();
    float kv_mem = smem_red[0][tid_col] + smem_red[1][tid_col] + smem_red[2][tid_col] + smem_red[3][tid_col];
    float delta = (v_col - kv_mem) * b_val;

    float o_part = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < K_PER_T; ++r) {
        int ki = k_start + r;
        float sv = fmaf(sk[ki], delta, s_reg[r]);
        st_head[ki * DV + col] = sv;
        o_part = fmaf(sv, sq[ki], o_part);
    }

    __syncthreads();
    smem_red[tid_k][tid_col] = o_part;
    __syncthreads();
    if (tid_k == 0) {
        float o_val = smem_red[0][tid_col] + smem_red[1][tid_col] + smem_red[2][tid_col] + smem_red[3][tid_col];
        out_ptr[bh * DV + col] = f32_to_scalar<IS_BF16>(o_val);
    }
}

// ---------------------------------------------------------------------
// Kernel 2: Fused Causal Conv1d Update (Decode S=1)
// ---------------------------------------------------------------------
template <bool IS_BF16>
__global__ void causal_conv1d_update_kernel(
    const uint16_t* __restrict__ x_ptr,
    uint16_t* __restrict__ state_ptr,
    const uint16_t* __restrict__ w_ptr,
    const uint16_t* __restrict__ bias_ptr,
    uint16_t* __restrict__ out_ptr,
    int D, int state_len, int W,
    int64_t x_sb, int64_t x_sd,
    int64_t st_sb, int64_t st_sd,
    bool use_silu
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= D) return;

    uint16_t* st = state_ptr + b * st_sb + c * st_sd;
    float buf[9];
    for (int i = 0; i < state_len; ++i) buf[i] = load_scalar_to_f32<IS_BF16>(st + i);
    buf[state_len] = load_scalar_to_f32<IS_BF16>(x_ptr + b * x_sb + c * x_sd);
    for (int i = 0; i < state_len; ++i) st[i] = f32_to_scalar<IS_BF16>(buf[i + 1]);

    const uint16_t* wc = w_ptr + static_cast<size_t>(c) * W;
    int start = state_len + 1 - W;
    float acc = (bias_ptr != nullptr) ? load_scalar_to_f32<IS_BF16>(bias_ptr + c) : 0.0f;
    for (int i = 0; i < W; ++i) acc = fmaf(buf[start + i], load_scalar_to_f32<IS_BF16>(wc + i), acc);
    if (use_silu) acc = fast_silu(acc);
    out_ptr[static_cast<size_t>(b) * D + c] = f32_to_scalar<IS_BF16>(acc);
}

// ---------------------------------------------------------------------
// Kernel 3: Fused RMSNormGated (支持 silu & Qwen4 sigmoid!)
// ---------------------------------------------------------------------
template <bool IS_BF16>
__global__ void rmsnorm_gated_128_kernel(
    const uint16_t* __restrict__ x_ptr,
    const uint16_t* __restrict__ gate_ptr,
    const void* __restrict__ w_ptr,
    uint16_t* __restrict__ out_ptr,
    int w_dtype,
    float eps,
    bool use_sigmoid,
    int64_t num_rows
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= num_rows) return;

    const int col_base = lane * 4;
    const uint16_t* xr = x_ptr + row * 128 + col_base;
    const uint16_t* gr = gate_ptr + row * 128 + col_base;

    float xf[4], gf[4], sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        xf[i] = load_scalar_to_f32<IS_BF16>(xr + i);
        gf[i] = load_scalar_to_f32<IS_BF16>(gr + i);
        sq = fmaf(xf[i], xf[i], sq);
    }
    sq += warp_shfl_xor(sq, 16);
    sq += warp_shfl_xor(sq, 8);
    sq += warp_shfl_xor(sq, 4);
    sq += warp_shfl_xor(sq, 2);
    sq += warp_shfl_xor(sq, 1);

    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    uint16_t* yr = out_ptr + row * 128 + col_base;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float wf = load_any_f32(w_ptr, col_base + i, w_dtype);
        float act_g = use_sigmoid ? fast_sigmoid(gf[i]) : fast_silu(gf[i]);
        // 对齐原版精度: self.weight * normed.to(input_dtype) * act(gate)
        uint16_t tmp = f32_to_scalar<IS_BF16>(xf[i] * inv_rms);
        float normed_cast = load_scalar_to_f32<IS_BF16>(&tmp);
        yr[i] = f32_to_scalar<IS_BF16>(normed_cast * wf * act_g);
    }
}

// ---------------------------------------------------------------------
// Kernel 4: Grouped RMSNorm
// ---------------------------------------------------------------------
template <bool IS_BF16, int MAX_CHUNKS>
__global__ void grouped_rmsnorm_vec_kernel(
    const u32x4* __restrict__ x_vec8,
    const u32x4* __restrict__ w_vec8,
    u32x4* __restrict__ y_vec8,
    int G_vec8, int group_size, int num_groups,
    float eps, float weight_offset
) {
    const int64_t blk = blockIdx.x;
    const int g = static_cast<int>(blk % num_groups);
    const int tid = threadIdx.x;
    const u32x4* x_grp = x_vec8 + blk * G_vec8;
    const u32x4* w_grp = w_vec8 + static_cast<size_t>(g) * G_vec8;
    u32x4* y_grp = y_vec8 + blk * G_vec8;

    u32x4 raw[MAX_CHUNKS];
    float sq_sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        int idx = tid + c * 256;
        if (idx < G_vec8) {
            u32x4 v = x_grp[idx];
            raw[c] = v;
            float xf[8];
            unpack8<IS_BF16>(v, xf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq_sum = fmaf(xf[j], xf[j], sq_sum);
        }
    }

    sq_sum += warp_shfl_xor(sq_sum, 16);
    sq_sum += warp_shfl_xor(sq_sum, 8);
    sq_sum += warp_shfl_xor(sq_sum, 4);
    sq_sum += warp_shfl_xor(sq_sum, 2);
    sq_sum += warp_shfl_xor(sq_sum, 1);  // typo guard: use sq_sum!
    __shared__ float smem[8];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = sq_sum;
    __syncthreads();
    float total = (lane < 8) ? smem[lane] : 0.0f;
    total += warp_shfl_xor(total, 4);
    total += warp_shfl_xor(total, 2);
    total += warp_shfl_xor(total, 1);
    __shared__ float s_inv;
    if (tid == 0) s_inv = rsqrtf(total / static_cast<float>(group_size) + eps);
    __syncthreads();
    float inv_rms = s_inv;

    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        int idx = tid + c * 256;
        if (idx < G_vec8) {
            float xf[8], wf[8];
            unpack8<IS_BF16>(raw[c], xf);
            unpack8<IS_BF16>(w_grp[idx], wf);
            u32x4 out_v;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint16_t b0 = f32_to_scalar<IS_BF16>((xf[2 * p + 0] * inv_rms) * (wf[2 * p + 0] + weight_offset));
                uint16_t b1 = f32_to_scalar<IS_BF16>((xf[2 * p + 1] * inv_rms) * (wf[2 * p + 1] + weight_offset));
                out_v[p] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
            }
            y_grp[idx] = out_v;
        }
    }
}

// ---------------------------------------------------------------------
// Kernel 5: Hyper-Connection 融合 (hc_mix_mean & hc_inject_add, 消灭 ~1600 次碎启动!)
// ---------------------------------------------------------------------
template <bool IS_BF16, int HC_COUNT>
__global__ void hc_mix_mean_vec_kernel(
    const u32x4* __restrict__ up_vec8,       // [M, HC * D_vec8]
    const u32x4* __restrict__ normed_vec8,   // [M, HC * D_vec8]
    u32x4* __restrict__ out_vec8,            // [M, D_vec8]
    int D_vec8
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D_vec8) return;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const size_t row_off = static_cast<size_t>(m) * HC_COUNT * D_vec8;
    #pragma unroll
    for (int c = 0; c < HC_COUNT; ++c) {
        float uf[8], nf[8];
        unpack8<IS_BF16>(up_vec8[row_off + c * D_vec8 + d], uf);
        unpack8<IS_BF16>(normed_vec8[row_off + c * D_vec8 + d], nf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] = fmaf(fast_sigmoid(uf[j]), nf[j], acc[j]);
        }
    }
    constexpr float inv_hc = 1.0f / static_cast<float>(HC_COUNT);
    u32x4 ov;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint16_t b0 = f32_to_scalar<IS_BF16>(acc[2 * p + 0] * inv_hc);
        uint16_t b1 = f32_to_scalar<IS_BF16>(acc[2 * p + 1] * inv_hc);
        ov[p] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
    }
    out_vec8[static_cast<size_t>(m) * D_vec8 + d] = ov;
}

template <bool IS_BF16, int HC_COUNT>
__global__ void hc_inject_add_vec_kernel(
    const u32x4* __restrict__ hyper_vec8,    // [M, HC * D_vec8]
    const u32x4* __restrict__ h_vec8,        // [M, D_vec8]
    const uint16_t* __restrict__ inj_raw,    // [M, HC] (block_inject_weight 原始输出, 尚未 /HC 和 2*sigmoid!)
    u32x4* __restrict__ out_vec8,            // [M, HC * D_vec8]
    int D_vec8
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D_vec8) return;

    float hf[8];
    unpack8<IS_BF16>(h_vec8[static_cast<size_t>(m) * D_vec8 + d], hf);
    const size_t row_off = static_cast<size_t>(m) * HC_COUNT * D_vec8;
    constexpr float inv_hc = 1.0f / static_cast<float>(HC_COUNT);

    #pragma unroll
    for (int c = 0; c < HC_COUNT; ++c) {
        float iw = 2.0f * fast_sigmoid(load_scalar_to_f32<IS_BF16>(inj_raw + m * HC_COUNT + c) * inv_hc);
        float hyp[8];
        unpack8<IS_BF16>(hyper_vec8[row_off + c * D_vec8 + d], hyp);
        u32x4 ov;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint16_t b0 = f32_to_scalar<IS_BF16>(fmaf(hf[2 * p + 0], iw, hyp[2 * p + 0]));
            uint16_t b1 = f32_to_scalar<IS_BF16>(fmaf(hf[2 * p + 1], iw, hyp[2 * p + 1]));
            ov[p] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
        out_vec8[row_off + c * D_vec8 + d] = ov;
    }
}

// Host Wrappers
std::tuple<torch::Tensor, torch::Tensor> gated_delta_rule_decode_cuda(
    const torch::Tensor& query, const torch::Tensor& key, const torch::Tensor& value,
    const torch::Tensor& g, const torch::Tensor& beta, const torch::Tensor& state, bool use_l2norm
) {
    const int64_t B = query.size(0), H_k = query.size(2), DK = query.size(3);
    const int64_t H_v = value.size(2), DV = value.size(3);
    TORCH_CHECK(query.size(1) == 1 && DK == 128, "Expect S=1, DK=128");
    const at::DeviceGuard dg(query.device());
    torch::Tensor q_c = query.is_contiguous() ? query : query.contiguous();
    torch::Tensor k_c = key.is_contiguous() ? key : key.contiguous();
    torch::Tensor v_c = value.is_contiguous() ? value : value.contiguous();
    torch::Tensor g_c = g.is_contiguous() ? g : g.contiguous();
    torch::Tensor b_c = beta.is_contiguous() ? beta : beta.contiguous();
    torch::Tensor st_c = (state.scalar_type() == torch::kFloat32 && state.is_contiguous())
        ? state : state.to(torch::kFloat32).contiguous();
    torch::Tensor out = torch::empty_like(v_c);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    dim3 grid((DV + 31) / 32, H_v, B);
    if (q_c.scalar_type() == torch::kBFloat16) {
        gated_delta_rule_decode_kernel<true, 128><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(q_c.data_ptr()), reinterpret_cast<const uint16_t*>(k_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(v_c.data_ptr()), g_c.data_ptr(), b_c.data_ptr(),
            st_c.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()),
            H_k, H_v, DV, dtype_to_tag(g_c.scalar_type()), dtype_to_tag(b_c.scalar_type()), use_l2norm);
    } else {
        gated_delta_rule_decode_kernel<false, 128><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(q_c.data_ptr()), reinterpret_cast<const uint16_t*>(k_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(v_c.data_ptr()), g_c.data_ptr(), b_c.data_ptr(),
            st_c.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()),
            H_k, H_v, DV, dtype_to_tag(g_c.scalar_type()), dtype_to_tag(b_c.scalar_type()), use_l2norm);
    }
    return std::make_tuple(out, st_c);
}

torch::Tensor causal_conv1d_update_cuda(
    const torch::Tensor& hidden_states, torch::Tensor& conv_state,
    const torch::Tensor& weight, const c10::optional<torch::Tensor>& bias, bool use_silu
) {
    const int64_t B = hidden_states.size(0), D = hidden_states.size(1);
    const int64_t state_len = conv_state.size(-1), W = weight.size(-1);
    const at::DeviceGuard dg(hidden_states.device());
    torch::Tensor w_c = (weight.scalar_type() == hidden_states.scalar_type())
        ? weight.contiguous() : weight.to(hidden_states.scalar_type()).contiguous();
    torch::Tensor b_c;
    const uint16_t* bp = nullptr;
    if (bias.has_value() && bias.value().defined()) {
        b_c = bias.value().to(hidden_states.scalar_type()).contiguous();
        bp = reinterpret_cast<const uint16_t*>(b_c.data_ptr());
    }
    torch::Tensor out = torch::empty({B, D, 1}, hidden_states.options());
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    dim3 grid((D + 255) / 256, B);
    if (hidden_states.scalar_type() == torch::kBFloat16) {
        causal_conv1d_update_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(hidden_states.data_ptr()),
            reinterpret_cast<uint16_t*>(conv_state.data_ptr()),
            reinterpret_cast<const uint16_t*>(w_c.data_ptr()), bp,
            reinterpret_cast<uint16_t*>(out.data_ptr()), D, state_len, W,
            hidden_states.stride(0), hidden_states.stride(1),
            conv_state.stride(0), conv_state.stride(1), use_silu);
    } else {
        causal_conv1d_update_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(hidden_states.data_ptr()),
            reinterpret_cast<uint16_t*>(conv_state.data_ptr()),
            reinterpret_cast<const uint16_t*>(w_c.data_ptr()), bp,
            reinterpret_cast<uint16_t*>(out.data_ptr()), D, state_len, W,
            hidden_states.stride(0), hidden_states.stride(1),
            conv_state.stride(0), conv_state.stride(1), use_silu);
    }
    return out;
}

torch::Tensor rmsnorm_gated_cuda(
    const torch::Tensor& x, const torch::Tensor& gate, const torch::Tensor& weight,
    double eps, bool use_sigmoid
) {
    const at::DeviceGuard dg(x.device());
    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor g_c = gate.is_contiguous() ? gate : gate.contiguous();
    torch::Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();
    torch::Tensor out = torch::empty_like(x_c);
    const int64_t num_rows = x_c.numel() / 128;
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    if (x_c.scalar_type() == torch::kBFloat16) {
        rmsnorm_gated_128_kernel<true><<<(num_rows + 3) / 4, 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()), reinterpret_cast<const uint16_t*>(g_c.data_ptr()),
            w_c.data_ptr(), reinterpret_cast<uint16_t*>(out.data_ptr()),
            dtype_to_tag(w_c.scalar_type()), eps, use_sigmoid, num_rows);
    } else {
        rmsnorm_gated_128_kernel<false><<<(num_rows + 3) / 4, 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()), reinterpret_cast<const uint16_t*>(g_c.data_ptr()),
            w_c.data_ptr(), reinterpret_cast<uint16_t*>(out.data_ptr()),
            dtype_to_tag(w_c.scalar_type()), eps, use_sigmoid, num_rows);
    }
    return out;
}

torch::Tensor grouped_rmsnorm_cuda(
    const torch::Tensor& x, const torch::Tensor& weight,
    int64_t group_size, double eps, double weight_offset
) {
    const int64_t K = x.size(-1);
    const at::DeviceGuard dg(x.device());
    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor w_c = (weight.scalar_type() == x_c.scalar_type() && weight.is_contiguous())
        ? weight : weight.to(x_c.scalar_type()).contiguous();
    torch::Tensor y = torch::empty_like(x_c);
    const int64_t M = x_c.numel() / K;
    const int num_groups = K / group_size, G_vec8 = group_size / 8;
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    const auto* xp = reinterpret_cast<const u32x4*>(x_c.data_ptr());
    const auto* wp = reinterpret_cast<const u32x4*>(w_c.data_ptr());
    auto* yp = reinterpret_cast<u32x4*>(y.data_ptr());
    if (group_size <= 4096) {
        if (x_c.scalar_type() == torch::kBFloat16)
            grouped_rmsnorm_vec_kernel<true, 2><<<M * num_groups, 256, 0, stream>>>(xp, wp, yp, G_vec8, group_size, num_groups, eps, weight_offset);
        else
            grouped_rmsnorm_vec_kernel<false, 2><<<M * num_groups, 256, 0, stream>>>(xp, wp, yp, G_vec8, group_size, num_groups, eps, weight_offset);
    } else {
        if (x_c.scalar_type() == torch::kBFloat16)
            grouped_rmsnorm_vec_kernel<true, 4><<<M * num_groups, 256, 0, stream>>>(xp, wp, yp, G_vec8, group_size, num_groups, eps, weight_offset);
        else
            grouped_rmsnorm_vec_kernel<false, 4><<<M * num_groups, 256, 0, stream>>>(xp, wp, yp, G_vec8, group_size, num_groups, eps, weight_offset);
    }
    return y;
}

torch::Tensor hc_mix_mean_cuda(const torch::Tensor& up_out, const torch::Tensor& normed, int64_t hc_count) {
    TORCH_CHECK(hc_count == 4, "hc_mix_mean currently specialized for hc_count=4");
    const at::DeviceGuard dg(up_out.device());
    torch::Tensor u_c = up_out.is_contiguous() ? up_out : up_out.contiguous();
    torch::Tensor n_c = normed.is_contiguous() ? normed : normed.contiguous();
    const int64_t H_tot = u_c.size(-1);
    const int64_t D = H_tot / 4;
    const int64_t M = u_c.numel() / H_tot;
    auto out_sz = u_c.sizes().vec();
    out_sz.back() = D;
    torch::Tensor out = torch::empty(out_sz, u_c.options());
    const int D_vec8 = D / 8;
    dim3 grid((D_vec8 + 255) / 256, M);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    if (u_c.scalar_type() == torch::kBFloat16) {
        hc_mix_mean_vec_kernel<true, 4><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const u32x4*>(u_c.data_ptr()), reinterpret_cast<const u32x4*>(n_c.data_ptr()),
            reinterpret_cast<u32x4*>(out.data_ptr()), D_vec8);
    } else {
        hc_mix_mean_vec_kernel<false, 4><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const u32x4*>(u_c.data_ptr()), reinterpret_cast<const u32x4*>(n_c.data_ptr()),
            reinterpret_cast<u32x4*>(out.data_ptr()), D_vec8);
    }
    return out;
}

torch::Tensor hc_inject_add_cuda(
    const torch::Tensor& hyper_in, const torch::Tensor& h_out, const torch::Tensor& inj_raw, int64_t hc_count
) {
    TORCH_CHECK(hc_count == 4, "hc_inject_add currently specialized for hc_count=4");
    const at::DeviceGuard dg(hyper_in.device());
    torch::Tensor hyp_c = hyper_in.is_contiguous() ? hyper_in : hyper_in.contiguous();
    torch::Tensor h_c = h_out.is_contiguous() ? h_out : h_out.contiguous();
    torch::Tensor i_c = inj_raw.is_contiguous() ? inj_raw : inj_raw.contiguous();
    torch::Tensor out = torch::empty_like(hyp_c);
    const int64_t D = h_c.size(-1);
    const int64_t M = h_c.numel() / D;
    const int D_vec8 = D / 8;
    dim3 grid((D_vec8 + 255) / 256, M);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    if (hyp_c.scalar_type() == torch::kBFloat16) {
        hc_inject_add_vec_kernel<true, 4><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const u32x4*>(hyp_c.data_ptr()), reinterpret_cast<const u32x4*>(h_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(i_c.data_ptr()), reinterpret_cast<u32x4*>(out.data_ptr()), D_vec8);
    } else {
        hc_inject_add_vec_kernel<false, 4><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const u32x4*>(hyp_c.data_ptr()), reinterpret_cast<const u32x4*>(h_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(i_c.data_ptr()), reinterpret_cast<u32x4*>(out.data_ptr()), D_vec8);
    }
    return out;
}

// ---------------------------------------------------------------------
// Kernel 6: Fused Multi-Step Gated Delta Rule Verify (M=2..4, 单遍读状态+寄存器内推进+直接写快照!)
// ---------------------------------------------------------------------
template <bool IS_BF16, int DK>
__global__ void gated_delta_rule_verify_kernel(
    const uint16_t* __restrict__ q_ptr,      // [B, S, H_k, DK]
    const uint16_t* __restrict__ k_ptr,      // [B, S, H_k, DK]
    const uint16_t* __restrict__ v_ptr,      // [B, S, H_v, DV]
    const void* __restrict__ g_ptr,          // [B, S, H_v]
    const void* __restrict__ beta_ptr,       // [B, S, H_v]
    float* __restrict__ state_ptr,           // [B, H_v, DK, DV] (in-place)
    float* __restrict__ state_bak_ptr,       // [S-1, B, H_v, DK, DV]
    uint16_t* __restrict__ out_ptr,          // [B, S, H_v, DV]
    int B, int S, int H_k, int H_v, int DV,
    int g_dtype, int beta_dtype,
    bool use_l2norm
) {
    constexpr int K_PER_T = DK / 4;
    const int col_base = blockIdx.x * 32;
    const int h_v = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int tid_col = tid & 31;
    const int tid_k = tid >> 5;
    const int col = col_base + tid_col;
    const int h_k = h_v / (H_v / H_k);

    __shared__ float sq[DK];
    __shared__ float sk[DK];
    __shared__ float smem_norm[8];
    __shared__ float smem_red[4][32];

    const int64_t bh = static_cast<int64_t>(b) * H_v + h_v;
    const int64_t head_elems = static_cast<int64_t>(DK) * DV;
    const int64_t total_state_elems = static_cast<int64_t>(B) * H_v * head_elems;
    float* st_head = state_ptr + bh * head_elems;
    const int k_start = tid_k * K_PER_T;

    // 1. 只从显存读取 1 遍 state 到寄存器 s_reg[32]!
    float s_reg[K_PER_T];
    if (col < DV) {
        #pragma unroll 4
        for (int r = 0; r < K_PER_T; ++r) {
            s_reg[r] = st_head[(k_start + r) * DV + col];
        }
    }

    // 2. 在寄存器内连续推进全部 S 步验证 token
    for (int t = 0; t < S; ++t) {
        int64_t qk_base = ((static_cast<int64_t>(b) * S + t) * H_k + h_k) * DK;
        float qv = (tid < DK) ? load_scalar_to_f32<IS_BF16>(q_ptr + qk_base + tid) : 0.0f;
        float kv = (tid < DK) ? load_scalar_to_f32<IS_BF16>(k_ptr + qk_base + tid) : 0.0f;

        if (use_l2norm) {
            float q2 = qv * qv, k2 = kv * kv;
            q2 += warp_shfl_xor(q2, 16); k2 += warp_shfl_xor(k2, 16);
            q2 += warp_shfl_xor(q2, 8);  k2 += warp_shfl_xor(k2, 8);
            q2 += warp_shfl_xor(q2, 4);  k2 += warp_shfl_xor(k2, 4);
            q2 += warp_shfl_xor(q2, 2);  k2 += warp_shfl_xor(k2, 2);
            q2 += warp_shfl_xor(q2, 1);  k2 += warp_shfl_xor(k2, 1);
            if (tid_col == 0) {
                smem_norm[tid_k] = q2;
                smem_norm[4 + tid_k] = k2;
            }
            __syncthreads();
            qv *= rsqrtf(smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3] + 1e-6f);
            kv *= rsqrtf(smem_norm[4] + smem_norm[5] + smem_norm[6] + smem_norm[7] + 1e-6f);
        }
        qv *= rsqrtf(static_cast<float>(DK));
        if (tid < DK) { sq[tid] = qv; sk[tid] = kv; }
        __syncthreads();

        int64_t btv = (static_cast<int64_t>(b) * S + t) * H_v + h_v;
        float decay = __expf(load_any_f32(g_ptr, btv, g_dtype));
        float b_val = load_any_f32(beta_ptr, btv, beta_dtype);
        float v_col = (col < DV) ? load_scalar_to_f32<IS_BF16>(v_ptr + btv * DV + col) : 0.0f;

        float kv_part = 0.0f;
        if (col < DV) {
            #pragma unroll 4
            for (int r = 0; r < K_PER_T; ++r) {
                float sv = s_reg[r] * decay;
                s_reg[r] = sv;
                kv_part = fmaf(sv, sk[k_start + r], kv_part);
            }
        }
        smem_red[tid_k][tid_col] = kv_part;
        __syncthreads();
        float kv_mem = smem_red[0][tid_col] + smem_red[1][tid_col] + smem_red[2][tid_col] + smem_red[3][tid_col];
        float delta = (v_col - kv_mem) * b_val;

        float o_part = 0.0f;
        float* dst_st = (t < S - 1) ? (state_bak_ptr + static_cast<int64_t>(t) * total_state_elems + bh * head_elems) : st_head;
        if (col < DV) {
            #pragma unroll 4
            for (int r = 0; r < K_PER_T; ++r) {
                int ki = k_start + r;
                float sv = fmaf(sk[ki], delta, s_reg[r]);
                s_reg[r] = sv;
                dst_st[ki * DV + col] = sv;
                o_part = fmaf(sv, sq[ki], o_part);
            }
        }
        __syncthreads();
        smem_red[tid_k][tid_col] = o_part;
        __syncthreads();
        if (tid_k == 0 && col < DV) {
            float o_val = smem_red[0][tid_col] + smem_red[1][tid_col] + smem_red[2][tid_col] + smem_red[3][tid_col];
            out_ptr[btv * DV + col] = f32_to_scalar<IS_BF16>(o_val);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------
// Kernel 7: Fused Multi-Step Causal Conv1d Verify (M=2..4, 单遍更新+写快照!)
// ---------------------------------------------------------------------
template <bool IS_BF16>
__global__ void causal_conv1d_verify_kernel(
    const uint16_t* __restrict__ x_ptr,       // [B, D, S]
    uint16_t* __restrict__ state_ptr,         // [B, D, state_len] (in-place)
    uint16_t* __restrict__ state_bak_ptr,     // [S-1, B, D, state_len]
    const uint16_t* __restrict__ w_ptr,       // [D, W]
    uint16_t* __restrict__ out_ptr,           // [B, D, S]
    int B, int D, int S, int state_len, int W,
    bool use_silu
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= D) return;

    const size_t st_off = (static_cast<size_t>(b) * D + c) * state_len;
    const size_t total_st = static_cast<size_t>(B) * D * state_len;
    uint16_t* st = state_ptr + st_off;
    const uint16_t* xr = x_ptr + (static_cast<size_t>(b) * D + c) * S;
    uint16_t* yr = out_ptr + (static_cast<size_t>(b) * D + c) * S;

    float buf[14];  // state_len(<=8) + S(<=6)
    for (int i = 0; i < state_len; ++i) buf[i] = load_scalar_to_f32<IS_BF16>(st + i);
    for (int t = 0; t < S; ++t) buf[state_len + t] = load_scalar_to_f32<IS_BF16>(xr + t);

    float wv[8];
    const uint16_t* wc = w_ptr + static_cast<size_t>(c) * W;
    for (int i = 0; i < W; ++i) wv[i] = load_scalar_to_f32<IS_BF16>(wc + i);

    int base_start = state_len + 1 - W;
    for (int t = 0; t < S; ++t) {
        float acc = 0.0f;
        for (int i = 0; i < W; ++i) acc = fmaf(buf[t + base_start + i], wv[i], acc);
        if (use_silu) acc = fast_silu(acc);
        yr[t] = f32_to_scalar<IS_BF16>(acc);

        uint16_t* dst = (t < S - 1) ? (state_bak_ptr + static_cast<size_t>(t) * total_st + st_off) : st;
        for (int i = 0; i < state_len; ++i) dst[i] = f32_to_scalar<IS_BF16>(buf[t + 1 + i]);
    }
}

torch::Tensor gated_delta_rule_verify_cuda(
    const torch::Tensor& query, const torch::Tensor& key, const torch::Tensor& value,
    const torch::Tensor& g, const torch::Tensor& beta,
    torch::Tensor& state, torch::Tensor& state_bak, bool use_l2norm
) {
    const int64_t B = query.size(0), S = query.size(1), H_k = query.size(2), DK = query.size(3);
    const int64_t H_v = value.size(2), DV = value.size(3);
    TORCH_CHECK(S >= 2 && S <= 8 && DK == 128, "Verify expects 2<=S<=8, DK=128");
    const at::DeviceGuard dg(query.device());
    torch::Tensor q_c = query.is_contiguous() ? query : query.contiguous();
    torch::Tensor k_c = key.is_contiguous() ? key : key.contiguous();
    torch::Tensor v_c = value.is_contiguous() ? value : value.contiguous();
    torch::Tensor g_c = g.is_contiguous() ? g : g.contiguous();
    torch::Tensor b_c = beta.is_contiguous() ? beta : beta.contiguous();
    torch::Tensor out = torch::empty_like(v_c);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    dim3 grid((DV + 31) / 32, H_v, B);
    if (q_c.scalar_type() == torch::kBFloat16) {
        gated_delta_rule_verify_kernel<true, 128><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(q_c.data_ptr()), reinterpret_cast<const uint16_t*>(k_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(v_c.data_ptr()), g_c.data_ptr(), b_c.data_ptr(),
            state.data_ptr<float>(), state_bak.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()),
            B, S, H_k, H_v, DV, dtype_to_tag(g_c.scalar_type()), dtype_to_tag(b_c.scalar_type()), use_l2norm);
    } else {
        gated_delta_rule_verify_kernel<false, 128><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(q_c.data_ptr()), reinterpret_cast<const uint16_t*>(k_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(v_c.data_ptr()), g_c.data_ptr(), b_c.data_ptr(),
            state.data_ptr<float>(), state_bak.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()),
            B, S, H_k, H_v, DV, dtype_to_tag(g_c.scalar_type()), dtype_to_tag(b_c.scalar_type()), use_l2norm);
    }
    return out;
}

torch::Tensor causal_conv1d_verify_cuda(
    const torch::Tensor& hidden_states, torch::Tensor& conv_state, torch::Tensor& conv_bak,
    const torch::Tensor& weight, bool use_silu
) {
    const int64_t B = hidden_states.size(0), D = hidden_states.size(1), S = hidden_states.size(2);
    const int64_t state_len = conv_state.size(-1), W = weight.size(-1);
    TORCH_CHECK(S >= 2 && S <= 6 && state_len <= 8, "Invalid conv1d_verify shape");
    const at::DeviceGuard dg(hidden_states.device());
    torch::Tensor x_c = hidden_states.is_contiguous() ? hidden_states : hidden_states.contiguous();
    torch::Tensor w_c = (weight.scalar_type() == x_c.scalar_type()) ? weight.contiguous() : weight.to(x_c.scalar_type()).contiguous();
    torch::Tensor out = torch::empty_like(x_c);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    dim3 grid((D + 255) / 256, B);
    if (x_c.scalar_type() == torch::kBFloat16) {
        causal_conv1d_verify_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()), reinterpret_cast<uint16_t*>(conv_state.data_ptr()),
            reinterpret_cast<uint16_t*>(conv_bak.data_ptr()), reinterpret_cast<const uint16_t*>(w_c.data_ptr()),
            reinterpret_cast<uint16_t*>(out.data_ptr()), B, D, S, state_len, W, use_silu);
    } else {
        causal_conv1d_verify_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()), reinterpret_cast<uint16_t*>(conv_state.data_ptr()),
            reinterpret_cast<uint16_t*>(conv_bak.data_ptr()), reinterpret_cast<const uint16_t*>(w_c.data_ptr()),
            reinterpret_cast<uint16_t*>(out.data_ptr()), B, D, S, state_len, W, use_silu);
    }
    return out;
}

}  // namespace hip_rdna
