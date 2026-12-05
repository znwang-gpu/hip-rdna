#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>

#include "common.h"

namespace hip_rdna {

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

template <bool IS_BF16>
__device__ __forceinline__ f16x2 moe_load_x_f16(uint32_t u) {
    if constexpr (IS_BF16) {
        f16x2 out = {
            static_cast<_Float16>(__uint_as_float(u << 16)),
            static_cast<_Float16>(__uint_as_float(u & 0xFFFF0000u))
        };
        return out;
    } else {
        return *reinterpret_cast<const f16x2*>(&u);
    }
}

__device__ __forceinline__ f16x2 moe_unpack_w4(uint32_t shifted_word, f16x2 neg_bias, f16x2 scale_h2) {
    uint32_t bits = (shifted_word & 0x000F000Fu) | 0x64006400u;
    f16x2 h = *reinterpret_cast<const f16x2*>(&bits);
    return (h + neg_bias) * scale_h2;
}

__device__ __forceinline__ float moe_warp_sum(float v) {
    v += warp_shfl_xor(v, 16);
    v += warp_shfl_xor(v, 8);
    v += warp_shfl_xor(v, 4);
    v += warp_shfl_xor(v, 2);
    v += warp_shfl_xor(v, 1);
    return v;
}

// ---------------------------------------------------------------------
// Stage 1: Gate+Up+SwiGLU for all (M, TOP_K) active experts in 1 kernel!
//   Grid: (cdiv(I, 4), top_k, M), Block: 128 (4 Wave32s, 1 row/wave, 0-LDS!)
//   w1_qw: [E, 2*I, K/32] (rows 0..I-1 = gate, rows I..2*I-1 = up)
// ---------------------------------------------------------------------
template <bool IS_BF16>
__global__ void moe_w4a16_gate_up_swiglu_kernel(
    const u32x4* __restrict__ x_vec8,        // [M, K/8]
    const u32x4* __restrict__ w1_qw,         // [E, 2*I, K/32]
    const uint16_t* __restrict__ w1_s,       // [E, 2*I, K/G]
    const uint16_t* __restrict__ w1_z,       // [E, 2*I, K/G]
    const int32_t* __restrict__ topk_idx,    // [M, top_k]
    uint16_t* __restrict__ mid_out,          // [M, top_k, I]
    int E,
    int I,
    int K_vec32,
    int num_g1,
    int group_shift,
    int top_k
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    const int tk = blockIdx.y;
    const int m = blockIdx.z;
    if (row >= I) return;

    const int e = topk_idx[m * top_k + tk];
    if (e < 0 || e >= E) {
        if (lane == 0) mid_out[(static_cast<size_t>(m) * top_k + tk) * I + row] = 0;
        return;
    }

    const int K_vec8 = K_vec32 * 4;
    const u32x4* xm = x_vec8 + static_cast<size_t>(m) * K_vec8;

    const size_t g_row_id = static_cast<size_t>(e) * (2 * I) + row;
    const size_t u_row_id = g_row_id + I;
    const u32x4* qwg = w1_qw + g_row_id * K_vec32;
    const u32x4* qwu = w1_qw + u_row_id * K_vec32;
    const uint16_t* sg_row = w1_s + g_row_id * num_g1;
    const uint16_t* zg_row = w1_z + g_row_id * num_g1;
    const uint16_t* su_row = w1_s + u_row_id * num_g1;
    const uint16_t* zu_row = w1_z + u_row_id * num_g1;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int k32 = lane; k32 < K_vec32; k32 += 32) {
        int g = k32 >> group_shift;
        u32x4 wvg = load_nt_u32x4(qwg + k32);
        u32x4 wvu = load_nt_u32x4(qwu + k32);

        _Float16 sgh = static_cast<_Float16>(load_scalar_to_f32<IS_BF16>(sg_row + g));
        _Float16 zgb = static_cast<_Float16>(-1024.0f - load_scalar_to_f32<IS_BF16>(zg_row + g));
        _Float16 suh = static_cast<_Float16>(load_scalar_to_f32<IS_BF16>(su_row + g));
        _Float16 zub = static_cast<_Float16>(-1024.0f - load_scalar_to_f32<IS_BF16>(zu_row + g));
        f16x2 sg_h2 = {sgh, sgh}, bg_h2 = {zgb, zgb};
        f16x2 su_h2 = {suh, suh}, bu_h2 = {zub, zub};

        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            u32x4 xv = xm[k32 * 4 + wi];
            uint32_t wg = wvg[wi];
            uint32_t wu = wvu[wi];

            f16x2 xh0 = moe_load_x_f16<IS_BF16>(xv[0]);
            f16x2 xh1 = moe_load_x_f16<IS_BF16>(xv[1]);
            f16x2 xh2 = moe_load_x_f16<IS_BF16>(xv[2]);
            f16x2 xh3 = moe_load_x_f16<IS_BF16>(xv[3]);

            acc_g = __builtin_amdgcn_fdot2(moe_unpack_w4(wg,       bg_h2, sg_h2), xh0, acc_g, false);
            acc_g = __builtin_amdgcn_fdot2(moe_unpack_w4(wg >> 4,  bg_h2, sg_h2), xh1, acc_g, false);
            acc_g = __builtin_amdgcn_fdot2(moe_unpack_w4(wg >> 8,  bg_h2, sg_h2), xh2, acc_g, false);
            acc_g = __builtin_amdgcn_fdot2(moe_unpack_w4(wg >> 12, bg_h2, sg_h2), xh3, acc_g, false);

            acc_u = __builtin_amdgcn_fdot2(moe_unpack_w4(wu,       bu_h2, su_h2), xh0, acc_u, false);
            acc_u = __builtin_amdgcn_fdot2(moe_unpack_w4(wu >> 4,  bu_h2, su_h2), xh1, acc_u, false);
            acc_u = __builtin_amdgcn_fdot2(moe_unpack_w4(wu >> 8,  bu_h2, su_h2), xh2, acc_u, false);
            acc_u = __builtin_amdgcn_fdot2(moe_unpack_w4(wu >> 12, bu_h2, su_h2), xh3, acc_u, false);
        }
    }

    float vg = moe_warp_sum(acc_g);
    float vu = moe_warp_sum(acc_u);
    if (lane == 0) {
        float out_val = (vg / (1.0f + __expf(-vg))) * vu;
        mid_out[(static_cast<size_t>(m) * top_k + tk) * I + row] = f32_to_scalar<IS_BF16>(out_val);
    }
}

// ---------------------------------------------------------------------
// Stage 2A: Qwen4 专属双专家并轨 Down + 路由加权和 (I=512 -> I_vec32=16!)
//   1 条 Wave32: lane 0..15 与 lane 16..31 并行算 2 个专家，零原子加、零 LDS!
// ---------------------------------------------------------------------
template <bool IS_BF16>
__global__ void moe_w4a16_down_dual16_kernel(
    const u32x4* __restrict__ mid_vec8,      // [M, top_k, 64]  (I=512 -> 64 u32x4)
    const u32x4* __restrict__ w2_qw,         // [E, K, 16]
    const uint16_t* __restrict__ w2_s,       // [E, K, num_g2]
    const uint16_t* __restrict__ w2_z,       // [E, K, num_g2]
    const int32_t* __restrict__ topk_idx,    // [M, top_k]
    const float* __restrict__ topk_w,        // [M, top_k]
    uint16_t* __restrict__ y_out,            // [M, K]
    int E,
    int K,
    int num_g2,
    int group_shift,
    int top_k
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + wid;
    const int m = blockIdx.y;
    if (col >= K) return;

    const int sub_lane = lane & 15;  // 0..15 覆盖完整 I=512 (16 * 32)
    const int half_id  = lane >> 4;  // 0 或 1 (两条半 Wave 并行算 2 个专家)
    const int g = sub_lane >> group_shift;

    float total = 0.0f;

    for (int tk_base = 0; tk_base < top_k; tk_base += 2) {
        int tk = tk_base + half_id;
        if (tk < top_k) {
            int e = topk_idx[m * top_k + tk];
            if (e >= 0 && e < E) {
                float rw = topk_w[m * top_k + tk];
                size_t row_id = static_cast<size_t>(e) * K + col;
                u32x4 wv = load_nt_u32x4(w2_qw + row_id * 16 + sub_lane);

                _Float16 sh = static_cast<_Float16>(load_scalar_to_f32<IS_BF16>(w2_s + row_id * num_g2 + g));
                _Float16 zb = static_cast<_Float16>(-1024.0f - load_scalar_to_f32<IS_BF16>(w2_z + row_id * num_g2 + g));
                f16x2 s_h2 = {sh, sh}, b_h2 = {zb, zb};

                const u32x4* mid_e = mid_vec8 + (static_cast<size_t>(m) * top_k + tk) * 64 + sub_lane * 4;
                float dot_e = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    u32x4 xv = mid_e[wi];
                    uint32_t w = wv[wi];
                    dot_e = __builtin_amdgcn_fdot2(moe_unpack_w4(w,       b_h2, s_h2), moe_load_x_f16<IS_BF16>(xv[0]), dot_e, false);
                    dot_e = __builtin_amdgcn_fdot2(moe_unpack_w4(w >> 4,  b_h2, s_h2), moe_load_x_f16<IS_BF16>(xv[1]), dot_e, false);
                    dot_e = __builtin_amdgcn_fdot2(moe_unpack_w4(w >> 8,  b_h2, s_h2), moe_load_x_f16<IS_BF16>(xv[2]), dot_e, false);
                    dot_e = __builtin_amdgcn_fdot2(moe_unpack_w4(w >> 12, b_h2, s_h2), moe_load_x_f16<IS_BF16>(xv[3]), dot_e, false);
                }
                total = fmaf(rw, dot_e, total);
            }
        }
    }

    // 1 次 32-lane 规约同时汇总 sub_lane 0..15 和两个半 Wave (所有 Top-K 专家)!
    float out_val = moe_warp_sum(total);
    if (lane == 0) {
        y_out[static_cast<size_t>(m) * K + col] = f32_to_scalar<IS_BF16>(out_val);
    }
}

// Stage 2B: 通用任意 I (% 32 == 0) Down + 路由加权和
template <bool IS_BF16>
__global__ void moe_w4a16_down_generic_kernel(
    const u32x4* __restrict__ mid_vec8,
    const u32x4* __restrict__ w2_qw,
    const uint16_t* __restrict__ w2_s,
    const uint16_t* __restrict__ w2_z,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    uint16_t* __restrict__ y_out,
    int E,
    int K,
    int I_vec32,
    int num_g2,
    int group_shift,
    int top_k
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + wid;
    const int m = blockIdx.y;
    if (col >= K) return;

    const int I_vec8 = I_vec32 * 4;
    float total = 0.0f;

    for (int tk = 0; tk < top_k; ++tk) {
        int e = topk_idx[m * top_k + tk];
        if (e < 0 || e >= E) continue;
        float rw = topk_w[m * top_k + tk];
        size_t row_id = static_cast<size_t>(e) * K + col;
        const u32x4* qw_row = w2_qw + row_id * I_vec32;
        const uint16_t* s_row = w2_s + row_id * num_g2;
        const uint16_t* z_row = w2_z + row_id * num_g2;
        const u32x4* mid_e = mid_vec8 + (static_cast<size_t>(m) * top_k + tk) * I_vec8;

        float dot_e = 0.0f;
        for (int k32 = lane; k32 < I_vec32; k32 += 32) {
            int g = k32 >> group_shift;
            u32x4 wv = load_nt_u32x4(qw_row + k32);
            _Float16 sh = static_cast<_Float16>(load_scalar_to_f32<IS_BF16>(s_row + g));
            _Float16 zb = static_cast<_Float16>(-1024.0f - load_scalar_to_f32<IS_BF16>(z_row + g));
            f16x2 s_h2 = {sh, sh}, b_h2 = {zb, zb};
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                u32x4 xv = mid_e[k32 * 4 + wi];
                uint32_t w = wv[wi];
                dot_e = __builtin_amdgcn_fdot2(moe_unpack_w4(w,       b_h2, s_h2), moe_load_x_f16<IS_BF16>(xv[0]), dot_e, false);
                dot_e = __builtin_amdgcn_fdot2(moe_unpack_w4(w >> 4,  b_h2, s_h2), moe_load_x_f16<IS_BF16>(xv[1]), dot_e, false);
                dot_e = __builtin_amdgcn_fdot2(moe_unpack_w4(w >> 8,  b_h2, s_h2), moe_load_x_f16<IS_BF16>(xv[2]), dot_e, false);
                dot_e = __builtin_amdgcn_fdot2(moe_unpack_w4(w >> 12, b_h2, s_h2), moe_load_x_f16<IS_BF16>(xv[3]), dot_e, false);
            }
        }
        total = fmaf(rw, dot_e, total);
    }

    float out_val = moe_warp_sum(total);
    if (lane == 0) {
        y_out[static_cast<size_t>(m) * K + col] = f32_to_scalar<IS_BF16>(out_val);
    }
}

torch::Tensor fused_moe_w4a16_cuda(
    const torch::Tensor& x,
    const torch::Tensor& w1_qw, const torch::Tensor& w1_s, const torch::Tensor& w1_z,
    const torch::Tensor& w2_qw, const torch::Tensor& w2_s, const torch::Tensor& w2_z,
    const torch::Tensor& topk_idx,
    const torch::Tensor& topk_w,
    int64_t group_size
) {
    TORCH_CHECK(x.is_cuda() && w1_qw.is_cuda() && w2_qw.is_cuda(), "Expect GPU tensors");
    const int64_t K = x.size(-1);
    const int64_t M = x.numel() / K;
    const int64_t E = w1_qw.size(0);
    const int64_t I = w1_qw.size(1) / 2;
    const int64_t top_k = topk_idx.size(-1);

    TORCH_CHECK(K % group_size == 0 && I % group_size == 0, "K and I must be divisible by group_size");
    int group_shift = (group_size == 32) ? 0 : (group_size == 64) ? 1 : (group_size == 128) ? 2 : 3;
    const bool is_bf16 = (x.scalar_type() == torch::kBFloat16);

    const at::DeviceGuard device_guard(x.device());
    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor idx_i32 = topk_idx.to(torch::kInt32).contiguous();
    torch::Tensor w_f32 = topk_w.to(torch::kFloat32).contiguous();

    torch::Tensor mid = torch::empty({M, top_k, I}, x_c.options());
    torch::Tensor y = torch::empty_like(x_c);

    if (M == 0) return y;

    const int K_vec32 = static_cast<int>(K / 32);
    const int I_vec32 = static_cast<int>(I / 32);
    const int num_g1 = static_cast<int>(w1_s.size(2));
    const int num_g2 = static_cast<int>(w2_s.size(2));

    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    dim3 grid1(static_cast<unsigned int>((I + 3) / 4), static_cast<unsigned int>(top_k), static_cast<unsigned int>(M));
    dim3 grid2(static_cast<unsigned int>((K + 3) / 4), static_cast<unsigned int>(M));

    auto run_all = [&](auto bf16_tag) {
        constexpr bool BF16 = decltype(bf16_tag)::value;
        moe_w4a16_gate_up_swiglu_kernel<BF16><<<grid1, 128, 0, stream>>>(
            reinterpret_cast<const u32x4*>(x_c.data_ptr()),
            reinterpret_cast<const u32x4*>(w1_qw.data_ptr()),
            reinterpret_cast<const uint16_t*>(w1_s.data_ptr()),
            reinterpret_cast<const uint16_t*>(w1_z.data_ptr()),
            idx_i32.data_ptr<int32_t>(),
            reinterpret_cast<uint16_t*>(mid.data_ptr()),
            static_cast<int>(E), static_cast<int>(I), K_vec32, num_g1, group_shift, static_cast<int>(top_k)
        );
        if (I_vec32 == 16) {
            moe_w4a16_down_dual16_kernel<BF16><<<grid2, 128, 0, stream>>>(
                reinterpret_cast<const u32x4*>(mid.data_ptr()),
                reinterpret_cast<const u32x4*>(w2_qw.data_ptr()),
                reinterpret_cast<const uint16_t*>(w2_s.data_ptr()),
                reinterpret_cast<const uint16_t*>(w2_z.data_ptr()),
                idx_i32.data_ptr<int32_t>(),
                w_f32.data_ptr<float>(),
                reinterpret_cast<uint16_t*>(y.data_ptr()),
                static_cast<int>(E), static_cast<int>(K), num_g2, group_shift, static_cast<int>(top_k)
            );
        } else {
            moe_w4a16_down_generic_kernel<BF16><<<grid2, 128, 0, stream>>>(
                reinterpret_cast<const u32x4*>(mid.data_ptr()),
                reinterpret_cast<const u32x4*>(w2_qw.data_ptr()),
                reinterpret_cast<const uint16_t*>(w2_s.data_ptr()),
                reinterpret_cast<const uint16_t*>(w2_z.data_ptr()),
                idx_i32.data_ptr<int32_t>(),
                w_f32.data_ptr<float>(),
                reinterpret_cast<uint16_t*>(y.data_ptr()),
                static_cast<int>(E), static_cast<int>(K), I_vec32, num_g2, group_shift, static_cast<int>(top_k)
            );
        }
    };

    if (is_bf16) run_all(std::true_type{});
    else         run_all(std::false_type{});
    return y;
}

}  // namespace hip_rdna
