#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <cmath>

#include "common.h"

namespace hip_rdna {

typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));

template <int ELEMS>
struct RawHeadVec;

template <> struct RawHeadVec<8> { using type = u32x4; };
template <> struct RawHeadVec<4> { using type = u32x2; };
template <> struct RawHeadVec<2> { using type = uint32_t; };

template <int ELEMS>
__device__ __forceinline__ typename RawHeadVec<ELEMS>::type load_raw(const uint16_t* ptr) {
    return *reinterpret_cast<const typename RawHeadVec<ELEMS>::type*>(ptr);
}

template <bool IS_BF16, int ELEMS>
__device__ __forceinline__ void unpack_raw(typename RawHeadVec<ELEMS>::type v, float out[ELEMS]) {
    if constexpr (ELEMS == 8) {
        unpack8<IS_BF16>(v, out);
    } else if constexpr (ELEMS == 4) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t u = v[i];
            if constexpr (IS_BF16) {
                out[2 * i + 0] = __uint_as_float(u << 16);
                out[2 * i + 1] = __uint_as_float(u & 0xFFFF0000u);
            } else {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
                out[2 * i + 0] = f.x; out[2 * i + 1] = f.y;
            }
        }
    } else {
        uint32_t u = v;
        if constexpr (IS_BF16) {
            out[0] = __uint_as_float(u << 16);
            out[1] = __uint_as_float(u & 0xFFFF0000u);
        } else {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
            out[0] = f.x; out[1] = f.y;
        }
    }
}

template <bool IS_BF16, int ELEMS>
__device__ __forceinline__ float dot_q_raw(const float q_reg[ELEMS], typename RawHeadVec<ELEMS>::type kr) {
    float kf[ELEMS];
    unpack_raw<IS_BF16, ELEMS>(kr, kf);
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) s = fmaf(q_reg[j], kf[j], s);
    return s;
}

template <bool IS_BF16, int ELEMS>
__device__ __forceinline__ void acc_v_raw(float o_acc[ELEMS], float w, typename RawHeadVec<ELEMS>::type vr) {
    float vf[ELEMS];
    unpack_raw<IS_BF16, ELEMS>(vr, vf);
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) o_acc[j] = fmaf(w, vf[j], o_acc[j]);
}

__device__ __forceinline__ float warp_reduce_sum32(float val) {
    val += warp_shfl_xor(val, 16);
    val += warp_shfl_xor(val, 8);
    val += warp_shfl_xor(val, 4);
    val += warp_shfl_xor(val, 2);
    val += warp_shfl_xor(val, 1);
    return val;
}

template <bool IS_BF16, int ELEMS>
__device__ __forceinline__ void store_head_elems(uint16_t* ptr, const float in[ELEMS]) {
    if constexpr (ELEMS == 8) {
        u32x4 v;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint16_t b0 = f32_to_scalar<IS_BF16>(in[2 * i + 0]);
            uint16_t b1 = f32_to_scalar<IS_BF16>(in[2 * i + 1]);
            v[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
        *reinterpret_cast<u32x4*>(ptr) = v;
    } else if constexpr (ELEMS == 4) {
        u32x2 v;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint16_t b0 = f32_to_scalar<IS_BF16>(in[2 * i + 0]);
            uint16_t b1 = f32_to_scalar<IS_BF16>(in[2 * i + 1]);
            v[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
        *reinterpret_cast<u32x2*>(ptr) = v;
    } else {
        uint16_t b0 = f32_to_scalar<IS_BF16>(in[0]);
        uint16_t b1 = f32_to_scalar<IS_BF16>(in[1]);
        *reinterpret_cast<uint32_t*>(ptr) = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
    }
}

// ---------------------------------------------------------------------
// 通用静态 KV Cache 单步写入内核 (HIP Graph 安全)
//   k_new, v_new: [B, H_kv, 1, D] -> k_cache, v_cache: [B, H_kv, S_max, D]
// ---------------------------------------------------------------------
__global__ void kv_cache_update_at_pos_kernel(
    const u32x4* __restrict__ k_new,
    const u32x4* __restrict__ v_new,
    u32x4* __restrict__ k_cache,
    u32x4* __restrict__ v_cache,
    const int64_t* __restrict__ pos_gpu,
    int H_kv, int S_max, int D_vec8
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= D_vec8) return;
    const int64_t pos = pos_gpu[0];
    if (pos < 0 || pos >= S_max) return;

    const size_t src_off = (static_cast<size_t>(b) * H_kv + h) * D_vec8 + d;
    const size_t dst_off = ((static_cast<size_t>(b) * H_kv + h) * S_max + pos) * D_vec8 + d;
    k_cache[dst_off] = k_new[src_off];
    v_cache[dst_off] = v_new[src_off];
}

void kv_cache_update_at_pos_cuda(
    const torch::Tensor& k_new,
    const torch::Tensor& v_new,
    torch::Tensor& k_cache,
    torch::Tensor& v_cache,
    const torch::Tensor& pos_gpu
) {
    const int64_t B = k_new.size(0);
    const int64_t H_kv = k_new.size(1);
    const int64_t S_max = k_cache.size(2);
    const int64_t D = k_new.size(3);
    TORCH_CHECK(D % 8 == 0 && k_new.size(2) == 1, "Invalid kv_cache_update shape");
    const at::DeviceGuard dg(k_new.device());
    torch::Tensor kc_new = k_new.is_contiguous() ? k_new : k_new.contiguous();
    torch::Tensor vc_new = v_new.is_contiguous() ? v_new : v_new.contiguous();
    const int D_vec8 = static_cast<int>(D / 8);
    dim3 grid(static_cast<unsigned int>(H_kv), static_cast<unsigned int>(B));
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    kv_cache_update_at_pos_kernel<<<grid, D_vec8, 0, stream>>>(
        reinterpret_cast<const u32x4*>(kc_new.data_ptr()),
        reinterpret_cast<const u32x4*>(vc_new.data_ptr()),
        reinterpret_cast<u32x4*>(k_cache.data_ptr()),
        reinterpret_cast<u32x4*>(v_cache.data_ptr()),
        pos_gpu.data_ptr<int64_t>(), H_kv, S_max, D_vec8
    );
}

// ---------------------------------------------------------------------
// Stage 1: Wave32 4-Token 流水预取 Split-KV GQA Decode Kernel (D = 64 / 128 / 256!)
// ---------------------------------------------------------------------
template <bool IS_BF16, int HEAD_DIM>
__global__ void gqa_decode_splitkv_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ v_ptr,
    uint16_t* __restrict__ out_ptr,
    float* __restrict__ partial_o,
    float* __restrict__ partial_lse,
    const int64_t* __restrict__ seq_lens,
    int seq_lens_len,
    int default_seq_len,
    int H_q, int G, int num_splits, float scale,
    int64_t stride_qb, int64_t stride_qh,
    int64_t stride_kb, int64_t stride_kh, int64_t stride_ks,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vs,
    int64_t stride_ob, int64_t stride_oh
) {
    constexpr int ELEMS = HEAD_DIM / 32;
    using RawT = typename RawHeadVec<ELEMS>::type;

    const int split_idx = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int b = blockIdx.z;
    const int g = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (g >= G) return;

    const int h_q = h_kv * G + g;
    const int cur_len = (seq_lens != nullptr)
        ? static_cast<int>(seq_lens[seq_lens_len == 1 ? 0 : b])
        : default_seq_len;

    const int tokens_per_split = (cur_len + num_splits - 1) / num_splits;
    const int t_start = split_idx * tokens_per_split;
    int t_end = t_start + tokens_per_split;
    if (t_end > cur_len) t_end = cur_len;

    if (t_start >= t_end) {
        if (num_splits > 1) {
            int64_t bh = static_cast<int64_t>(b) * H_q + h_q;
            float* po = partial_o + (bh * num_splits + split_idx) * HEAD_DIM + lane * ELEMS;
            #pragma unroll
            for (int j = 0; j < ELEMS; ++j) po[j] = 0.0f;
            if (lane == 0) partial_lse[bh * num_splits + split_idx] = -1e30f;
        } else {
            float z[ELEMS];
            #pragma unroll
            for (int j = 0; j < ELEMS; ++j) z[j] = 0.0f;
            store_head_elems<IS_BF16, ELEMS>(out_ptr + b * stride_ob + h_q * stride_oh + lane * ELEMS, z);
        }
        return;
    }

    float q_reg[ELEMS];
    unpack_raw<IS_BF16, ELEMS>(load_raw<ELEMS>(q_ptr + b * stride_qb + h_q * stride_qh + lane * ELEMS), q_reg);
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) q_reg[j] *= scale;

    float o_acc[ELEMS];
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) o_acc[j] = 0.0f;

    float m_max = -1e30f, l_sum = 0.0f;
    const uint16_t* k_base = k_ptr + b * stride_kb + h_kv * stride_kh + lane * ELEMS;
    const uint16_t* v_base = v_ptr + b * stride_vb + h_kv * stride_vh + lane * ELEMS;

    int t = t_start;
    #pragma unroll 1
    for (; t + 3 < t_end; t += 4) {
        RawT kr0 = load_raw<ELEMS>(k_base + (t + 0) * stride_ks);
        RawT kr1 = load_raw<ELEMS>(k_base + (t + 1) * stride_ks);
        RawT kr2 = load_raw<ELEMS>(k_base + (t + 2) * stride_ks);
        RawT kr3 = load_raw<ELEMS>(k_base + (t + 3) * stride_ks);
        RawT vr0 = load_raw<ELEMS>(v_base + (t + 0) * stride_vs);
        RawT vr1 = load_raw<ELEMS>(v_base + (t + 1) * stride_vs);
        RawT vr2 = load_raw<ELEMS>(v_base + (t + 2) * stride_vs);
        RawT vr3 = load_raw<ELEMS>(v_base + (t + 3) * stride_vs);

        float s0 = warp_reduce_sum32(dot_q_raw<IS_BF16, ELEMS>(q_reg, kr0));
        float s1 = warp_reduce_sum32(dot_q_raw<IS_BF16, ELEMS>(q_reg, kr1));
        float s2 = warp_reduce_sum32(dot_q_raw<IS_BF16, ELEMS>(q_reg, kr2));
        float s3 = warp_reduce_sum32(dot_q_raw<IS_BF16, ELEMS>(q_reg, kr3));

        float m_new = fmaxf(m_max, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float exp_old = __expf(m_max - m_new);
        float e0 = __expf(s0 - m_new), e1 = __expf(s1 - m_new);
        float e2 = __expf(s2 - m_new), e3 = __expf(s3 - m_new);

        l_sum = fmaf(l_sum, exp_old, (e0 + e1) + (e2 + e3));
        m_max = m_new;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) o_acc[j] *= exp_old;
        acc_v_raw<IS_BF16, ELEMS>(o_acc, e0, vr0);
        acc_v_raw<IS_BF16, ELEMS>(o_acc, e1, vr1);
        acc_v_raw<IS_BF16, ELEMS>(o_acc, e2, vr2);
        acc_v_raw<IS_BF16, ELEMS>(o_acc, e3, vr3);
    }
    for (; t < t_end; ++t) {
        RawT kr = load_raw<ELEMS>(k_base + t * stride_ks);
        RawT vr = load_raw<ELEMS>(v_base + t * stride_vs);
        float score = warp_reduce_sum32(dot_q_raw<IS_BF16, ELEMS>(q_reg, kr));
        float m_new = fmaxf(m_max, score);
        float exp_old = __expf(m_max - m_new), exp_cur = __expf(score - m_new);
        l_sum = fmaf(l_sum, exp_old, exp_cur);
        m_max = m_new;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) o_acc[j] *= exp_old;
        acc_v_raw<IS_BF16, ELEMS>(o_acc, exp_cur, vr);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) o_acc[j] *= inv_l;

    if (num_splits == 1) {
        store_head_elems<IS_BF16, ELEMS>(out_ptr + b * stride_ob + h_q * stride_oh + lane * ELEMS, o_acc);
    } else {
        int64_t bh = static_cast<int64_t>(b) * H_q + h_q;
        float* po = partial_o + (bh * num_splits + split_idx) * HEAD_DIM + lane * ELEMS;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) po[j] = o_acc[j];
        if (lane == 0) partial_lse[bh * num_splits + split_idx] = m_max + logf(fmaxf(l_sum, 1e-30f));
    }
}

template <bool IS_BF16, int HEAD_DIM>
__global__ void gqa_decode_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    uint16_t* __restrict__ out_ptr,
    int H_q, int num_splits,
    int64_t stride_ob, int64_t stride_oh
) {
    constexpr int ELEMS = HEAD_DIM / 32;
    const int h_q = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const int64_t bh = static_cast<int64_t>(b) * H_q + h_q;
    const float* lse_row = partial_lse + bh * num_splits;
    float max_lse = -1e30f;
    for (int s = 0; s < num_splits; ++s) max_lse = fmaxf(max_lse, lse_row[s]);

    float acc[ELEMS];
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) acc[j] = 0.0f;
    float sum_w = 0.0f;
    const float* po_base = partial_o + bh * num_splits * HEAD_DIM + lane * ELEMS;
    for (int s = 0; s < num_splits; ++s) {
        float lse_s = lse_row[s];
        if (lse_s > -1e29f) {
            float w = __expf(lse_s - max_lse);
            sum_w += w;
            const float* po = po_base + s * HEAD_DIM;
            #pragma unroll
            for (int j = 0; j < ELEMS; ++j) acc[j] = fmaf(w, po[j], acc[j]);
        }
    }
    float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) acc[j] *= inv_w;
    store_head_elems<IS_BF16, ELEMS>(out_ptr + b * stride_ob + h_q * stride_oh + lane * ELEMS, acc);
}

torch::Tensor decode_attention_gqa_cuda(
    const torch::Tensor& q, const torch::Tensor& k_cache, const torch::Tensor& v_cache,
    int64_t seq_len, double scale, const c10::optional<torch::Tensor>& seq_lens
) {
    const int64_t B = q.size(0), H_q = q.size(1), H_kv = k_cache.size(1), S_max = k_cache.size(2), D = q.size(3);
    TORCH_CHECK(D == 64 || D == 128 || D == 256, "Supported head_dim: 64, 128, or 256, got ", D);
    const int64_t G = H_q / H_kv;
    const bool is_bf16 = (q.scalar_type() == torch::kBFloat16);

    const at::DeviceGuard dg(q.device());
    torch::Tensor out = torch::empty({B, H_q, 1, D}, q.options());

    const int64_t effective_s = (seq_len > 0) ? seq_len : S_max;
    const int64_t* seq_lens_ptr = nullptr;
    int seq_lens_len = 0;
    torch::Tensor sl_i64;
    if (seq_lens.has_value() && seq_lens.value().defined()) {
        sl_i64 = (seq_lens.value().scalar_type() == torch::kInt64 && seq_lens.value().is_contiguous())
            ? seq_lens.value() : seq_lens.value().to(torch::kInt64).contiguous();
        seq_lens_ptr = sl_i64.data_ptr<int64_t>();
        seq_lens_len = static_cast<int>(sl_i64.numel());
    }

    int64_t waves_per_split = B * H_kv * G;
    int target_splits = std::max(
        static_cast<int>((1536 + waves_per_split - 1) / waves_per_split),
        static_cast<int>((256 + B * H_kv - 1) / (B * H_kv))
    );
    int min_toks = (effective_s >= 4096) ? 32 : 16;
    int max_useful = static_cast<int>(std::max<int64_t>(1, (effective_s + min_toks - 1) / min_toks));
    int num_splits = std::min(128, std::min(target_splits, max_useful));
    if (num_splits < 1) num_splits = 1;

    torch::Tensor partial_o, partial_lse;
    float *po_ptr = nullptr, *plse_ptr = nullptr;
    if (num_splits > 1) {
        partial_o = torch::empty({B, H_q, num_splits, D}, q.options().dtype(torch::kFloat32));
        partial_lse = torch::empty({B, H_q, num_splits}, q.options().dtype(torch::kFloat32));
        po_ptr = partial_o.data_ptr<float>();
        plse_ptr = partial_lse.data_ptr<float>();
    }

    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    dim3 grid1(num_splits, H_kv, B), block1(G * 32), grid2(H_q, B);
    const auto* qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    const auto* kp = reinterpret_cast<const uint16_t*>(k_cache.data_ptr());
    const auto* vp = reinterpret_cast<const uint16_t*>(v_cache.data_ptr());
    auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());

    auto run = [&](auto bf_tag, auto hd_tag) {
        constexpr bool BF = decltype(bf_tag)::value;
        constexpr int HD = decltype(hd_tag)::value;
        gqa_decode_splitkv_kernel<BF, HD><<<grid1, block1, 0, stream>>>(
            qp, kp, vp, op, po_ptr, plse_ptr, seq_lens_ptr, seq_lens_len, effective_s,
            H_q, G, num_splits, scale,
            q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), out.stride(0), out.stride(1));
        if (num_splits > 1) {
            gqa_decode_reduce_kernel<BF, HD><<<grid2, 32, 0, stream>>>(
                po_ptr, plse_ptr, op, H_q, num_splits, out.stride(0), out.stride(1));
        }
    };
    if (is_bf16) {
        if (D == 256)      run(std::true_type{}, std::integral_constant<int, 256>{});
        else if (D == 128) run(std::true_type{}, std::integral_constant<int, 128>{});
        else               run(std::true_type{}, std::integral_constant<int, 64>{});
    } else {
        if (D == 256)      run(std::false_type{}, std::integral_constant<int, 256>{});
        else if (D == 128) run(std::false_type{}, std::integral_constant<int, 128>{});
        else               run(std::false_type{}, std::integral_constant<int, 64>{});
    }
    return out;
}

}  // namespace hip_rdna
