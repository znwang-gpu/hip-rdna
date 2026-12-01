#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>

#include "common.h"

namespace hip_rdna {

static inline int get_group_shift(int64_t group_size) {
    switch (group_size) {
        case 32:  return 0;
        case 64:  return 1;
        case 128: return 2;
        case 256: return 3;
        default:
            TORCH_CHECK(false, "hip_rdna W4A16 supports group_size in {32, 64, 128, 256}, got ", group_size);
    }
}

// ---------------------------------------------------------------------
// Kernel 1: 高速 GPU 反量化 (供 Prefill M > 8 及独立调用)
//   grid = (N, ceil(K_vec32 / 128))，N 支持任意词表大小 (>65535 无压力)
// ---------------------------------------------------------------------
template <bool IS_BF16>
__global__ void w4a16_dequant_kernel(
    const u32x4* __restrict__ qw_vec32,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ zeros,
    u32x4* __restrict__ w_out_vec8,
    int K_vec32,
    int num_groups,
    int group_shift,
    int N
) {
    const int row = blockIdx.x;
    const int k32 = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= N || k32 >= K_vec32) return;

    u32x4 wv = load_nt_u32x4(qw_vec32 + static_cast<size_t>(row) * K_vec32 + k32);
    int g = k32 >> group_shift;
    _Float16 s_h = static_cast<_Float16>(load_scalar_to_f32<IS_BF16>(scales + static_cast<size_t>(row) * num_groups + g));
    _Float16 nb  = static_cast<_Float16>(-1024.0f - load_scalar_to_f32<IS_BF16>(zeros + static_cast<size_t>(row) * num_groups + g));
    f16x2 scale_h2 = {s_h, s_h};
    f16x2 neg_bias = {nb, nb};

    u32x4* out_base = w_out_vec8 + (static_cast<size_t>(row) * K_vec32 + k32) * 4;
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t word = wv[wi];
        f16x2 p0 = unpack_pair_scaled(word,       neg_bias, scale_h2);
        f16x2 p1 = unpack_pair_scaled(word >> 4,  neg_bias, scale_h2);
        f16x2 p2 = unpack_pair_scaled(word >> 8,  neg_bias, scale_h2);
        f16x2 p3 = unpack_pair_scaled(word >> 12, neg_bias, scale_h2);
        u32x4 out_v;
        if constexpr (!IS_BF16) {
            out_v[0] = *reinterpret_cast<const uint32_t*>(&p0);
            out_v[1] = *reinterpret_cast<const uint32_t*>(&p1);
            out_v[2] = *reinterpret_cast<const uint32_t*>(&p2);
            out_v[3] = *reinterpret_cast<const uint32_t*>(&p3);
        } else {
            auto pack_bf2 = [](f16x2 p) -> uint32_t {
                uint32_t lo = float_to_bf16_rn(static_cast<float>(p[0]));
                uint32_t hi = float_to_bf16_rn(static_cast<float>(p[1]));
                return lo | (hi << 16);
            };
            out_v[0] = pack_bf2(p0);
            out_v[1] = pack_bf2(p1);
            out_v[2] = pack_bf2(p2);
            out_v[3] = pack_bf2(p3);
        }
        out_base[wi] = out_v;
    }
}

// ---------------------------------------------------------------------
// Kernel 2: 0-LDS Wave32 多行复用内核 (大 N 场景 867 GB/s!)
// ---------------------------------------------------------------------
template <bool IS_BF16, int M_VAL, int WARPS_PER_BLK, int ROWS_PER_WAVE>
__global__ void w4a16_dot2_wave_kernel(
    const u32x4* __restrict__ x_vec8,
    const u32x4* __restrict__ qw_vec32,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ zeros,
    const uint16_t* __restrict__ bias_ptr,
    uint16_t* __restrict__ y_out,
    int K_vec32,
    int num_groups,
    int group_shift,
    int N
) {
    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * WARPS_PER_BLK + wid) * ROWS_PER_WAVE;
    if (row_base >= N) return;

    const int K_vec8 = K_vec32 * 4;
    const u32x4* qw_rows[ROWS_PER_WAVE];
    const uint16_t* s_rows[ROWS_PER_WAVE];
    const uint16_t* z_rows[ROWS_PER_WAVE];

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        int r_idx = (row_base + r < N) ? (row_base + r) : (N - 1);
        qw_rows[r] = qw_vec32 + static_cast<size_t>(r_idx) * K_vec32;
        s_rows[r]  = scales   + static_cast<size_t>(r_idx) * num_groups;
        z_rows[r]  = zeros    + static_cast<size_t>(r_idx) * num_groups;
    }

    float acc[ROWS_PER_WAVE][M_VAL];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r)
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) acc[r][m] = 0.0f;

    #pragma unroll 1
    for (int k32 = lane; k32 < K_vec32; k32 += 32) {
        int g = k32 >> group_shift;
        u32x4 wv[ROWS_PER_WAVE];
        f16x2 neg_bias[ROWS_PER_WAVE];
        f16x2 scale_h2[ROWS_PER_WAVE];

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            wv[r] = load_nt_u32x4(qw_rows[r] + k32);
            _Float16 s_h = static_cast<_Float16>(load_scalar_to_f32<IS_BF16>(s_rows[r] + g));
            _Float16 nb  = static_cast<_Float16>(-1024.0f - load_scalar_to_f32<IS_BF16>(z_rows[r] + g));
            scale_h2[r] = {s_h, s_h};
            neg_bias[r] = {nb, nb};
        }

        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            f16x2 wf[ROWS_PER_WAVE][4];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                uint32_t word = wv[r][wi];
                wf[r][0] = unpack_pair_scaled(word,       neg_bias[r], scale_h2[r]);
                wf[r][1] = unpack_pair_scaled(word >> 4,  neg_bias[r], scale_h2[r]);
                wf[r][2] = unpack_pair_scaled(word >> 8,  neg_bias[r], scale_h2[r]);
                wf[r][3] = unpack_pair_scaled(word >> 12, neg_bias[r], scale_h2[r]);
            }
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                u32x4 xv = x_vec8[static_cast<size_t>(m) * K_vec8 + k32 * 4 + wi];
                f16x2 xh[4];
                #pragma unroll
                for (int p = 0; p < 4; ++p) xh[p] = load_x_pair_f16<IS_BF16>(xv[p]);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r)
                    #pragma unroll
                    for (int p = 0; p < 4; ++p)
                        acc[r][m] = __builtin_amdgcn_fdot2(wf[r][p], xh[p], acc[r][m], false);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float val = acc[r][m];
            val += warp_shfl_xor(val, 16);
            val += warp_shfl_xor(val, 8);
            val += warp_shfl_xor(val, 4);
            val += warp_shfl_xor(val, 2);
            val += warp_shfl_xor(val, 1);
            if (lane == 0 && (row_base + r) < N) {
                if (bias_ptr != nullptr) {
                    val += load_scalar_to_f32<IS_BF16>(bias_ptr + row_base + r);
                }
                y_out[static_cast<size_t>(m) * N + (row_base + r)] = f32_to_scalar<IS_BF16>(val);
            }
        }
    }
}

// ---------------------------------------------------------------------
// Kernel 3: Multi-Wave Block 多行复用内核 (中小 N / 大 K 812~860 GB/s!)
// ---------------------------------------------------------------------
template <bool IS_BF16, int M_VAL, int BLOCK_THREADS, int ROWS>
__global__ void w4a16_dot2_multiwave_kernel(
    const u32x4* __restrict__ x_vec8,
    const u32x4* __restrict__ qw_vec32,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ zeros,
    const uint16_t* __restrict__ bias_ptr,
    uint16_t* __restrict__ y_out,
    int K_vec32,
    int num_groups,
    int group_shift,
    int N
) {
    const int row_base = blockIdx.x * ROWS;
    const int tid = threadIdx.x;
    const int K_vec8 = K_vec32 * 4;

    const u32x4* qw_rows[ROWS];
    const uint16_t* s_rows[ROWS];
    const uint16_t* z_rows[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        int r_idx = (row_base + r < N) ? (row_base + r) : (N - 1);
        qw_rows[r] = qw_vec32 + static_cast<size_t>(r_idx) * K_vec32;
        s_rows[r]  = scales   + static_cast<size_t>(r_idx) * num_groups;
        z_rows[r]  = zeros    + static_cast<size_t>(r_idx) * num_groups;
    }

    float acc[ROWS][M_VAL];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) acc[r][m] = 0.0f;

    #pragma unroll 1
    for (int k32 = tid; k32 < K_vec32; k32 += BLOCK_THREADS) {
        int g = k32 >> group_shift;
        u32x4 wv[ROWS];
        f16x2 neg_bias[ROWS];
        f16x2 scale_h2[ROWS];

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            wv[r] = load_nt_u32x4(qw_rows[r] + k32);
            _Float16 s_h = static_cast<_Float16>(load_scalar_to_f32<IS_BF16>(s_rows[r] + g));
            _Float16 nb  = static_cast<_Float16>(-1024.0f - load_scalar_to_f32<IS_BF16>(z_rows[r] + g));
            scale_h2[r] = {s_h, s_h};
            neg_bias[r] = {nb, nb};
        }

        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            f16x2 wf[ROWS][4];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                uint32_t word = wv[r][wi];
                wf[r][0] = unpack_pair_scaled(word,       neg_bias[r], scale_h2[r]);
                wf[r][1] = unpack_pair_scaled(word >> 4,  neg_bias[r], scale_h2[r]);
                wf[r][2] = unpack_pair_scaled(word >> 8,  neg_bias[r], scale_h2[r]);
                wf[r][3] = unpack_pair_scaled(word >> 12, neg_bias[r], scale_h2[r]);
            }
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                u32x4 xv = x_vec8[static_cast<size_t>(m) * K_vec8 + k32 * 4 + wi];
                f16x2 xh[4];
                #pragma unroll
                for (int p = 0; p < 4; ++p) xh[p] = load_x_pair_f16<IS_BF16>(xv[p]);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r)
                    #pragma unroll
                    for (int p = 0; p < 4; ++p)
                        acc[r][m] = __builtin_amdgcn_fdot2(wf[r][p], xh[p], acc[r][m], false);
            }
        }
    }

    __shared__ float smem[ROWS][M_VAL][16];
    const int lane = tid & 31;
    const int wid = tid / 32;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;

    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float val = acc[r][m];
            val += warp_shfl_xor(val, 16);
            val += warp_shfl_xor(val, 8);
            val += warp_shfl_xor(val, 4);
            val += warp_shfl_xor(val, 2);
            val += warp_shfl_xor(val, 1);
            if (lane == 0) smem[r][m][wid] = val;
        }
    }
    __syncthreads();

    constexpr int TOTAL = ROWS * M_VAL;
    for (int idx = wid; idx < TOTAL; idx += NUM_WARPS) {
        int r = idx / M_VAL;
        int m = idx % M_VAL;
        float val = (lane < NUM_WARPS) ? smem[r][m][lane] : 0.0f;
        val += warp_shfl_xor(val, 16);
        val += warp_shfl_xor(val, 8);
        val += warp_shfl_xor(val, 4);
        val += warp_shfl_xor(val, 2);
        val += warp_shfl_xor(val, 1);
        if (lane == 0 && (row_base + r) < N) {
            if (bias_ptr != nullptr) {
                val += load_scalar_to_f32<IS_BF16>(bias_ptr + row_base + r);
            }
            y_out[static_cast<size_t>(m) * N + (row_base + r)] = f32_to_scalar<IS_BF16>(val);
        }
    }
}

// ---------------------------------------------------------------------
// Host Entry 1: dequantize_w4a16_cuda
// ---------------------------------------------------------------------
torch::Tensor dequantize_w4a16_cuda(
    const torch::Tensor& qweight,
    const torch::Tensor& scales,
    const torch::Tensor& zeros,
    int64_t group_size
) {
    TORCH_CHECK(qweight.is_cuda() && scales.is_cuda() && zeros.is_cuda(), "Expected GPU tensors");
    TORCH_CHECK(qweight.dim() == 2 && qweight.scalar_type() == torch::kInt32, "qweight must be 2D int32 [N, K/8]");
    const int64_t N = qweight.size(0);
    const int64_t K = qweight.size(1) * 8;
    const int group_shift = get_group_shift(group_size);
    TORCH_CHECK(K % group_size == 0 && K % 32 == 0, "K must be divisible by group_size and 32");
    const int64_t num_groups = K / group_size;
    TORCH_CHECK(scales.sizes() == torch::IntArrayRef({N, num_groups}) && zeros.sizes() == torch::IntArrayRef({N, num_groups}),
                "scales and zeros must have shape [N, K/group_size]");

    const bool is_bf16 = (scales.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(is_bf16 || scales.scalar_type() == torch::kHalf, "scales/zeros must be fp16 or bf16");
    TORCH_CHECK(zeros.scalar_type() == scales.scalar_type(), "zeros dtype must match scales dtype");

    const at::DeviceGuard device_guard(qweight.device());
    torch::Tensor qw_c = qweight.is_contiguous() ? qweight : qweight.contiguous();
    torch::Tensor sc_c = scales.is_contiguous() ? scales : scales.contiguous();
    torch::Tensor zr_c = zeros.is_contiguous() ? zeros : zeros.contiguous();
    torch::Tensor w_out = torch::empty({N, K}, sc_c.options());

    const int K_vec32 = static_cast<int>(K / 32);
    dim3 grid(static_cast<unsigned int>(N), static_cast<unsigned int>((K_vec32 + 127) / 128));
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    if (is_bf16) {
        w4a16_dequant_kernel<true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const u32x4*>(qw_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(sc_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(zr_c.data_ptr()),
            reinterpret_cast<u32x4*>(w_out.data_ptr()),
            K_vec32, static_cast<int>(num_groups), group_shift, static_cast<int>(N)
        );
    } else {
        w4a16_dequant_kernel<false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const u32x4*>(qw_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(sc_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(zr_c.data_ptr()),
            reinterpret_cast<u32x4*>(w_out.data_ptr()),
            K_vec32, static_cast<int>(num_groups), group_shift, static_cast<int>(N)
        );
    }
    return w_out;
}

// ---------------------------------------------------------------------
// Host Entry 2: linear_w4a16_cuda (M=1..8 走 Dot2-v2, M>8 走 Dequant+BLAS)
// ---------------------------------------------------------------------
template <bool IS_BF16, int M_VAL>
static inline void dispatch_w4_m(
    const u32x4* xp, const u32x4* wp, const uint16_t* sp, const uint16_t* zp,
    const uint16_t* bp, uint16_t* yp,
    int K_vec32, int num_groups, int group_shift, int N, hipStream_t stream
) {
    if constexpr (M_VAL <= 2) {
        if (N >= 16384) {
            int grid = (N + 3) / 4;
            w4a16_dot2_wave_kernel<IS_BF16, M_VAL, 4, 1><<<grid, 128, 0, stream>>>(
                xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N);
        } else {
            w4a16_dot2_multiwave_kernel<IS_BF16, M_VAL, 128, 1><<<N, 128, 0, stream>>>(
                xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N);
        }
    } else if constexpr (M_VAL <= 4) {
        if (N >= 16384) {
            if constexpr (IS_BF16) {
                int grid = (N + 15) / 16;
                w4a16_dot2_wave_kernel<IS_BF16, M_VAL, 4, 4><<<grid, 128, 0, stream>>>(
                    xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N);
            } else {
                int grid = (N + 7) / 8;
                w4a16_dot2_wave_kernel<IS_BF16, M_VAL, 4, 2><<<grid, 128, 0, stream>>>(
                    xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N);
            }
        } else if (IS_BF16 || K_vec32 >= 512) {
            int grid = (N + 3) / 4;
            w4a16_dot2_multiwave_kernel<IS_BF16, M_VAL, 128, 4><<<grid, 128, 0, stream>>>(
                xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N);
        } else {
            int grid = (N + 1) / 2;
            w4a16_dot2_multiwave_kernel<IS_BF16, M_VAL, 128, 2><<<grid, 128, 0, stream>>>(
                xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N);
        }
    } else {
        // M = 5..8
        if (N >= 16384) {
            if constexpr (IS_BF16) {
                int grid = (N + 15) / 16;
                w4a16_dot2_wave_kernel<IS_BF16, M_VAL, 4, 4><<<grid, 128, 0, stream>>>(
                    xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N);
            } else {
                int grid = (N + 7) / 8;
                w4a16_dot2_wave_kernel<IS_BF16, M_VAL, 4, 2><<<grid, 128, 0, stream>>>(
                    xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N);
            }
        } else {
            int grid = (N + 3) / 4;
            w4a16_dot2_multiwave_kernel<IS_BF16, M_VAL, 128, 4><<<grid, 128, 0, stream>>>(
                xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N);
        }
    }
}

template <bool IS_BF16>
static inline void dispatch_w4_all_m(
    int M, const u32x4* xp, const u32x4* wp, const uint16_t* sp, const uint16_t* zp,
    const uint16_t* bp, uint16_t* yp,
    int K_vec32, int num_groups, int group_shift, int N, hipStream_t stream
) {
    switch (M) {
        case 1: dispatch_w4_m<IS_BF16, 1>(xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N, stream); return;
        case 2: dispatch_w4_m<IS_BF16, 2>(xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N, stream); return;
        case 3: dispatch_w4_m<IS_BF16, 3>(xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N, stream); return;
        case 4: dispatch_w4_m<IS_BF16, 4>(xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N, stream); return;
        case 5: dispatch_w4_m<IS_BF16, 5>(xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N, stream); return;
        case 6: dispatch_w4_m<IS_BF16, 6>(xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N, stream); return;
        case 7: dispatch_w4_m<IS_BF16, 7>(xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N, stream); return;
        case 8: dispatch_w4_m<IS_BF16, 8>(xp, wp, sp, zp, bp, yp, K_vec32, num_groups, group_shift, N, stream); return;
        default: break;
    }
}

torch::Tensor linear_w4a16_cuda(
    const torch::Tensor& x,
    const torch::Tensor& qweight,
    const torch::Tensor& scales,
    const torch::Tensor& zeros,
    const c10::optional<torch::Tensor>& bias,
    int64_t group_size
) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda() && zeros.is_cuda(),
                "hip_rdna::linear_w4a16 expects GPU tensors");
    TORCH_CHECK(x.dim() >= 2 && qweight.dim() == 2 && qweight.scalar_type() == torch::kInt32,
                "x must be >=2D and qweight must be 2D int32 [N, K/8]");
    const int64_t K = x.size(-1);
    const int64_t N = qweight.size(0);
    TORCH_CHECK(qweight.size(1) * 8 == K, "Shape mismatch: qweight.size(1)*8 != x.size(-1)");
    const int group_shift = get_group_shift(group_size);
    TORCH_CHECK(K % group_size == 0 && K % 32 == 0, "K must be divisible by group_size and 32");

    const bool is_bf16 = (x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(is_bf16 || x.scalar_type() == torch::kHalf, "x must be fp16 or bf16");
    TORCH_CHECK(scales.scalar_type() == x.scalar_type() && zeros.scalar_type() == x.scalar_type(),
                "scales/zeros dtype must match x dtype");

    const int64_t M = x.numel() / K;
    auto out_sizes = x.sizes().vec();
    out_sizes.back() = N;
    if (M == 0) {
        return torch::empty(out_sizes, x.options());
    }

    // Prefill (M > 8): 高速 GPU 反量化 + hipBLASLt WMMA
    if (M > 8) {
        torch::Tensor w_fp = dequantize_w4a16_cuda(qweight, scales, zeros, group_size);
        return at::linear(x, w_fp, bias);
    }

    const at::DeviceGuard device_guard(x.device());
    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor qw_c = qweight.is_contiguous() ? qweight : qweight.contiguous();
    torch::Tensor sc_c = scales.is_contiguous() ? scales : scales.contiguous();
    torch::Tensor zr_c = zeros.is_contiguous() ? zeros : zeros.contiguous();

    torch::Tensor b_c;
    const uint16_t* bias_ptr = nullptr;
    if (bias.has_value() && bias.value().defined()) {
        TORCH_CHECK(bias.value().dim() == 1 && bias.value().size(0) == N, "bias must be 1D of length N");
        TORCH_CHECK(bias.value().scalar_type() == x.scalar_type(), "bias dtype mismatch");
        b_c = bias.value().is_contiguous() ? bias.value() : bias.value().contiguous();
        bias_ptr = reinterpret_cast<const uint16_t*>(b_c.data_ptr());
    }

    torch::Tensor y = torch::empty(out_sizes, x_c.options());
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    const int K_vec32 = static_cast<int>(K / 32);
    const int num_groups = static_cast<int>(K / group_size);
    const auto* xp = reinterpret_cast<const u32x4*>(x_c.data_ptr());
    const auto* wp = reinterpret_cast<const u32x4*>(qw_c.data_ptr());
    const auto* sp = reinterpret_cast<const uint16_t*>(sc_c.data_ptr());
    const auto* zp = reinterpret_cast<const uint16_t*>(zr_c.data_ptr());
    auto* yp = reinterpret_cast<uint16_t*>(y.data_ptr());

    if (is_bf16) {
        dispatch_w4_all_m<true>(static_cast<int>(M), xp, wp, sp, zp, bias_ptr, yp, K_vec32, num_groups, group_shift, static_cast<int>(N), stream);
    } else {
        dispatch_w4_all_m<false>(static_cast<int>(M), xp, wp, sp, zp, bias_ptr, yp, K_vec32, num_groups, group_shift, static_cast<int>(N), stream);
    }
    return y;
}

}  // namespace hip_rdna
