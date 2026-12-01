#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>

#include "common.h"

namespace hip_rdna {

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

// 复用 w4a16.hip 的高速反量化函数（用于 Prefill M > 8）
torch::Tensor dequantize_w4a16_cuda(
    const torch::Tensor& qweight,
    const torch::Tensor& scales,
    const torch::Tensor& zeros,
    int64_t group_size
);

__device__ __forceinline__ float silu_mul(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

template <bool IS_BF16>
__device__ __forceinline__ f16x2 swiglu_load_x_f16(uint32_t u) {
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

__device__ __forceinline__ f16x2 swiglu_unpack_w4(uint32_t shifted_word, f16x2 neg_bias, f16x2 scale_h2) {
    uint32_t bits = (shifted_word & 0x000F000Fu) | 0x64006400u;
    f16x2 h = *reinterpret_cast<const f16x2*>(&bits);
    return (h + neg_bias) * scale_h2;
}

// ---------------------------------------------------------------------
// Kernel A: 16-bit Fused Gate+Up+SwiGLU (读 1 次 X 算 Gate+Up+SiLU*Mul)
// ---------------------------------------------------------------------
template <bool IS_BF16, int M_VAL, int BLOCK_THREADS>
__global__ void fused_swiglu_16bit_kernel(
    const u32x4* __restrict__ x_vec8,
    const u32x4* __restrict__ wg_vec8,
    const u32x4* __restrict__ wu_vec8,
    uint16_t* __restrict__ y_out,
    int K_vec8,
    int N
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const u32x4* wg_row = wg_vec8 + static_cast<size_t>(row) * K_vec8;
    const u32x4* wu_row = wu_vec8 + static_cast<size_t>(row) * K_vec8;

    float acc_g[M_VAL];
    float acc_u[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    #pragma unroll 4
    for (int k = tid; k < K_vec8; k += BLOCK_THREADS) {
        float wgf[8], wuf[8];
        unpack8<IS_BF16>(load_nt_u32x4(wg_row + k), wgf);
        unpack8<IS_BF16>(load_nt_u32x4(wu_row + k), wuf);

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float xf[8];
            unpack8<IS_BF16>(x_vec8[static_cast<size_t>(m) * K_vec8 + k], xf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc_g[m] = fmaf(wgf[j], xf[j], acc_g[m]);
                acc_u[m] = fmaf(wuf[j], xf[j], acc_u[m]);
            }
        }
    }

    __shared__ float smem_g[M_VAL][16];
    __shared__ float smem_u[M_VAL][16];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float vg = acc_g[m], vu = acc_u[m];
        vg += warp_shfl_xor(vg, 16); vu += warp_shfl_xor(vu, 16);
        vg += warp_shfl_xor(vg, 8);  vu += warp_shfl_xor(vu, 8);
        vg += warp_shfl_xor(vg, 4);  vu += warp_shfl_xor(vu, 4);
        vg += warp_shfl_xor(vg, 2);  vu += warp_shfl_xor(vu, 2);
        vg += warp_shfl_xor(vg, 1);  vu += warp_shfl_xor(vu, 1);
        if (lane == 0) {
            smem_g[m][wid] = vg;
            smem_u[m][wid] = vu;
        }
    }
    __syncthreads();

    for (int m = wid; m < M_VAL; m += NUM_WARPS) {
        float vg = (lane < NUM_WARPS) ? smem_g[m][lane] : 0.0f;
        float vu = (lane < NUM_WARPS) ? smem_u[m][lane] : 0.0f;
        vg += warp_shfl_xor(vg, 16); vu += warp_shfl_xor(vu, 16);
        vg += warp_shfl_xor(vg, 8);  vu += warp_shfl_xor(vu, 8);
        vg += warp_shfl_xor(vg, 4);  vu += warp_shfl_xor(vu, 4);
        vg += warp_shfl_xor(vg, 2);  vu += warp_shfl_xor(vu, 2);
        vg += warp_shfl_xor(vg, 1);  vu += warp_shfl_xor(vu, 1);
        if (lane == 0) {
            y_out[static_cast<size_t>(m) * N + row] = f32_to_scalar<IS_BF16>(silu_mul(vg, vu));
        }
    }
}

// ---------------------------------------------------------------------
// Kernel B: W4A16 Fused Gate+Up+SwiGLU (0-LDS 1-Wave-per-Row, v_dot2_f32_f16)
//   每条 Wave32 读 1 次 X，同时完成 gate[row] 和 up[row] + silu(g)*u!
// ---------------------------------------------------------------------
template <bool IS_BF16, int M_VAL, int WARPS_PER_BLK>
__global__ void fused_swiglu_w4a16_wave_kernel(
    const u32x4* __restrict__ x_vec8,
    const u32x4* __restrict__ qwg_vec32,
    const uint16_t* __restrict__ sg_ptr,
    const uint16_t* __restrict__ zg_ptr,
    const u32x4* __restrict__ qwu_vec32,
    const uint16_t* __restrict__ su_ptr,
    const uint16_t* __restrict__ zu_ptr,
    uint16_t* __restrict__ y_out,
    int K_vec32,
    int num_groups,
    int group_shift,
    int N
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLK + wid;
    if (row >= N) return;

    const int K_vec8 = K_vec32 * 4;
    const size_t w_off = static_cast<size_t>(row) * K_vec32;
    const size_t m_off = static_cast<size_t>(row) * num_groups;

    float acc_g[M_VAL];
    float acc_u[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    #pragma unroll 1
    for (int k32 = lane; k32 < K_vec32; k32 += 32) {
        int g = k32 >> group_shift;
        u32x4 wvg = load_nt_u32x4(qwg_vec32 + w_off + k32);
        u32x4 wvu = load_nt_u32x4(qwu_vec32 + w_off + k32);

        _Float16 sgh = static_cast<_Float16>(load_scalar_to_f32<IS_BF16>(sg_ptr + m_off + g));
        _Float16 zgb = static_cast<_Float16>(-1024.0f - load_scalar_to_f32<IS_BF16>(zg_ptr + m_off + g));
        _Float16 suh = static_cast<_Float16>(load_scalar_to_f32<IS_BF16>(su_ptr + m_off + g));
        _Float16 zub = static_cast<_Float16>(-1024.0f - load_scalar_to_f32<IS_BF16>(zu_ptr + m_off + g));

        f16x2 sg_h2 = {sgh, sgh}, bg_h2 = {zgb, zgb};
        f16x2 su_h2 = {suh, suh}, bu_h2 = {zub, zub};

        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t word_g = wvg[wi];
            uint32_t word_u = wvu[wi];
            f16x2 wgf[4], wuf[4];
            wgf[0] = swiglu_unpack_w4(word_g,       bg_h2, sg_h2);
            wgf[1] = swiglu_unpack_w4(word_g >> 4,  bg_h2, sg_h2);
            wgf[2] = swiglu_unpack_w4(word_g >> 8,  bg_h2, sg_h2);
            wgf[3] = swiglu_unpack_w4(word_g >> 12, bg_h2, sg_h2);

            wuf[0] = swiglu_unpack_w4(word_u,       bu_h2, su_h2);
            wuf[1] = swiglu_unpack_w4(word_u >> 4,  bu_h2, su_h2);
            wuf[2] = swiglu_unpack_w4(word_u >> 8,  bu_h2, su_h2);
            wuf[3] = swiglu_unpack_w4(word_u >> 12, bu_h2, su_h2);

            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                u32x4 xv = x_vec8[static_cast<size_t>(m) * K_vec8 + k32 * 4 + wi];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    f16x2 xh = swiglu_load_x_f16<IS_BF16>(xv[p]);
                    acc_g[m] = __builtin_amdgcn_fdot2(wgf[p], xh, acc_g[m], false);
                    acc_u[m] = __builtin_amdgcn_fdot2(wuf[p], xh, acc_u[m], false);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float vg = acc_g[m], vu = acc_u[m];
        vg += warp_shfl_xor(vg, 16); vu += warp_shfl_xor(vu, 16);
        vg += warp_shfl_xor(vg, 8);  vu += warp_shfl_xor(vu, 8);
        vg += warp_shfl_xor(vg, 4);  vu += warp_shfl_xor(vu, 4);
        vg += warp_shfl_xor(vg, 2);  vu += warp_shfl_xor(vu, 2);
        vg += warp_shfl_xor(vg, 1);  vu += warp_shfl_xor(vu, 1);
        if (lane == 0) {
            y_out[static_cast<size_t>(m) * N + row] = f32_to_scalar<IS_BF16>(silu_mul(vg, vu));
        }
    }
}

// ---------------------------------------------------------------------
// Host Entrypoints
// ---------------------------------------------------------------------
template <bool IS_BF16>
static inline void dispatch_swiglu_16bit(
    int M, const void* x, const void* wg, const void* wu, uint16_t* y,
    int K_vec8, int N, hipStream_t stream
) {
    const auto* xp = reinterpret_cast<const u32x4*>(x);
    const auto* wgp = reinterpret_cast<const u32x4*>(wg);
    const auto* wup = reinterpret_cast<const u32x4*>(wu);
    #define DS16(MV) case MV: fused_swiglu_16bit_kernel<IS_BF16, MV, 256><<<N, 256, 0, stream>>>(xp, wgp, wup, y, K_vec8, N); return;
    switch (M) { DS16(1) DS16(2) DS16(3) DS16(4) DS16(5) DS16(6) DS16(7) DS16(8) default: break; }
    #undef DS16
}

torch::Tensor fused_swiglu_linear_cuda(
    const torch::Tensor& x,
    const torch::Tensor& w_gate,
    const torch::Tensor& w_up
) {
    TORCH_CHECK(x.is_cuda() && w_gate.is_cuda() && w_up.is_cuda(), "Expect GPU tensors");
    TORCH_CHECK(w_gate.sizes() == w_up.sizes() && w_gate.dim() == 2, "w_gate and w_up shape mismatch");
    const int64_t K = x.size(-1);
    const int64_t N = w_gate.size(0);
    const int64_t M = x.numel() / K;
    const bool is_bf16 = (x.scalar_type() == torch::kBFloat16);
    const bool is_fp16 = (x.scalar_type() == torch::kHalf);

    if (!(is_bf16 || is_fp16) || M < 1 || M > 8 || (K % 8 != 0)) {
        return at::silu(at::linear(x, w_gate)) * at::linear(x, w_up);
    }

    const at::DeviceGuard device_guard(x.device());
    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor wg_c = w_gate.is_contiguous() ? w_gate : w_gate.contiguous();
    torch::Tensor wu_c = w_up.is_contiguous() ? w_up : w_up.contiguous();

    auto out_sizes = x_c.sizes().vec();
    out_sizes.back() = N;
    torch::Tensor y = torch::empty(out_sizes, x_c.options());
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    if (is_bf16) {
        dispatch_swiglu_16bit<true>(M, x_c.data_ptr(), wg_c.data_ptr(), wu_c.data_ptr(),
                                    reinterpret_cast<uint16_t*>(y.data_ptr()), K / 8, N, stream);
    } else {
        dispatch_swiglu_16bit<false>(M, x_c.data_ptr(), wg_c.data_ptr(), wu_c.data_ptr(),
                                     reinterpret_cast<uint16_t*>(y.data_ptr()), K / 8, N, stream);
    }
    return y;
}

template <bool IS_BF16>
static inline void dispatch_swiglu_w4(
    int M, const void* x,
    const void* qwg, const uint16_t* sg, const uint16_t* zg,
    const void* qwu, const uint16_t* su, const uint16_t* zu,
    uint16_t* y, int K_vec32, int num_groups, int group_shift, int N, hipStream_t stream
) {
    const auto* xp = reinterpret_cast<const u32x4*>(x);
    const auto* gp = reinterpret_cast<const u32x4*>(qwg);
    const auto* up = reinterpret_cast<const u32x4*>(qwu);
    int grid = (N + 3) / 4;
    #define DSW4(MV) case MV: \
        fused_swiglu_w4a16_wave_kernel<IS_BF16, MV, 4><<<grid, 128, 0, stream>>>( \
            xp, gp, sg, zg, up, su, zu, y, K_vec32, num_groups, group_shift, N); return;
    switch (M) { DSW4(1) DSW4(2) DSW4(3) DSW4(4) DSW4(5) DSW4(6) DSW4(7) DSW4(8) default: break; }
    #undef DSW4
}

torch::Tensor fused_swiglu_w4a16_cuda(
    const torch::Tensor& x,
    const torch::Tensor& qw_gate,
    const torch::Tensor& s_gate,
    const torch::Tensor& z_gate,
    const torch::Tensor& qw_up,
    const torch::Tensor& s_up,
    const torch::Tensor& z_up,
    int64_t group_size
) {
    const int64_t K = x.size(-1);
    const int64_t N = qw_gate.size(0);
    const int64_t M = x.numel() / K;
    const bool is_bf16 = (x.scalar_type() == torch::kBFloat16);

    if (M < 1 || M > 8) {
        torch::Tensor wg = dequantize_w4a16_cuda(qw_gate, s_gate, z_gate, group_size);
        torch::Tensor wu = dequantize_w4a16_cuda(qw_up, s_up, z_up, group_size);
        return at::silu(at::linear(x, wg)) * at::linear(x, wu);
    }

    int group_shift = (group_size == 32) ? 0 : (group_size == 64) ? 1 : (group_size == 128) ? 2 : 3;
    const at::DeviceGuard device_guard(x.device());
    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();

    auto out_sizes = x_c.sizes().vec();
    out_sizes.back() = N;
    torch::Tensor y = torch::empty(out_sizes, x_c.options());
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    const int K_vec32 = static_cast<int>(K / 32);
    const int num_groups = static_cast<int>(s_gate.size(1));
    if (is_bf16) {
        dispatch_swiglu_w4<true>(
            M, x_c.data_ptr(),
            qw_gate.data_ptr(), reinterpret_cast<const uint16_t*>(s_gate.data_ptr()), reinterpret_cast<const uint16_t*>(z_gate.data_ptr()),
            qw_up.data_ptr(),   reinterpret_cast<const uint16_t*>(s_up.data_ptr()),   reinterpret_cast<const uint16_t*>(z_up.data_ptr()),
            reinterpret_cast<uint16_t*>(y.data_ptr()), K_vec32, num_groups, group_shift, N, stream
        );
    } else {
        dispatch_swiglu_w4<false>(
            M, x_c.data_ptr(),
            qw_gate.data_ptr(), reinterpret_cast<const uint16_t*>(s_gate.data_ptr()), reinterpret_cast<const uint16_t*>(z_gate.data_ptr()),
            qw_up.data_ptr(),   reinterpret_cast<const uint16_t*>(s_up.data_ptr()),   reinterpret_cast<const uint16_t*>(z_up.data_ptr()),
            reinterpret_cast<uint16_t*>(y.data_ptr()), K_vec32, num_groups, group_shift, N, stream
        );
    }
    return y;
}

}  // namespace hip_rdna
