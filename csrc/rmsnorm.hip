#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>

#include "common.h"

namespace hip_rdna {

__device__ __forceinline__ float block_reduce_sum_256(float val) {
    val += warp_shfl_xor(val, 16);
    val += warp_shfl_xor(val, 8);
    val += warp_shfl_xor(val, 4);
    val += warp_shfl_xor(val, 2);
    val += warp_shfl_xor(val, 1);

    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = val;
    __syncthreads();

    float total = (lane < 8) ? smem[lane] : 0.0f;
    total += warp_shfl_xor(total, 4);
    total += warp_shfl_xor(total, 2);
    total += warp_shfl_xor(total, 1);

    __shared__ float s_out;
    if (threadIdx.x == 0) s_out = total;
    __syncthreads();
    return s_out;
}

template <bool IS_BF16, int MAX_CHUNKS>
__global__ void rmsnorm_vec_kernel(
    const u32x4* __restrict__ x_vec8,
    const u32x4* __restrict__ w_vec8,
    u32x4* __restrict__ y_vec8,
    int K_vec8,
    int K,
    float eps,
    float weight_offset
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const u32x4* x_row = x_vec8 + static_cast<size_t>(row) * K_vec8;
    u32x4* y_row = y_vec8 + static_cast<size_t>(row) * K_vec8;

    u32x4 raw[MAX_CHUNKS];
    float sq_sum = 0.0f;

    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        int idx = tid + c * 256;
        if (idx < K_vec8) {
            u32x4 v = x_row[idx];
            raw[c] = v;
            float xf[8];
            unpack8<IS_BF16>(v, xf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sq_sum = fmaf(xf[j], xf[j], sq_sum);
        }
    }

    float inv_rms = rsqrtf(block_reduce_sum_256(sq_sum) / static_cast<float>(K) + eps);

    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        int idx = tid + c * 256;
        if (idx < K_vec8) {
            float xf[8], wf[8];
            unpack8<IS_BF16>(raw[c], xf);
            unpack8<IS_BF16>(w_vec8[idx], wf);
            u32x4 out_v;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint16_t b0 = f32_to_scalar<IS_BF16>((xf[2 * p + 0] * inv_rms) * (wf[2 * p + 0] + weight_offset));
                uint16_t b1 = f32_to_scalar<IS_BF16>((xf[2 * p + 1] * inv_rms) * (wf[2 * p + 1] + weight_offset));
                out_v[p] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
            }
            y_row[idx] = out_v;
        }
    }
}

template <bool IS_BF16, int MAX_CHUNKS>
__global__ void add_rmsnorm_vec_kernel(
    const u32x4* __restrict__ x_vec8,
    const u32x4* __restrict__ res_vec8,
    const u32x4* __restrict__ w_vec8,
    u32x4* __restrict__ norm_out_vec8,
    u32x4* __restrict__ res_out_vec8,
    int K_vec8,
    int K,
    float eps,
    float weight_offset
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t off = static_cast<size_t>(row) * K_vec8;

    u32x4 sum_raw[MAX_CHUNKS];
    float sq_sum = 0.0f;

    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        int idx = tid + c * 256;
        if (idx < K_vec8) {
            float xf[8], rf[8];
            unpack8<IS_BF16>(x_vec8[off + idx], xf);
            unpack8<IS_BF16>(res_vec8[off + idx], rf);
            u32x4 sv;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float s0 = xf[2 * p + 0] + rf[2 * p + 0];
                float s1 = xf[2 * p + 1] + rf[2 * p + 1];
                sq_sum = fmaf(s0, s0, sq_sum);
                sq_sum = fmaf(s1, s1, sq_sum);
                uint16_t b0 = f32_to_scalar<IS_BF16>(s0);
                uint16_t b1 = f32_to_scalar<IS_BF16>(s1);
                sv[p] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
            }
            sum_raw[c] = sv;
            res_out_vec8[off + idx] = sv;
        }
    }

    float inv_rms = rsqrtf(block_reduce_sum_256(sq_sum) / static_cast<float>(K) + eps);

    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        int idx = tid + c * 256;
        if (idx < K_vec8) {
            float sf[8], wf[8];
            unpack8<IS_BF16>(sum_raw[c], sf);
            unpack8<IS_BF16>(w_vec8[idx], wf);
            u32x4 out_v;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint16_t b0 = f32_to_scalar<IS_BF16>((sf[2 * p + 0] * inv_rms) * (wf[2 * p + 0] + weight_offset));
                uint16_t b1 = f32_to_scalar<IS_BF16>((sf[2 * p + 1] * inv_rms) * (wf[2 * p + 1] + weight_offset));
                out_v[p] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
            }
            norm_out_vec8[off + idx] = out_v;
        }
    }
}

template <bool IS_BF16>
__global__ void rmsnorm_fallback_kernel(
    const uint16_t* __restrict__ x_ptr,
    const uint16_t* __restrict__ w_ptr,
    uint16_t* __restrict__ y_ptr,
    int K,
    float eps,
    float weight_offset
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint16_t* x_row = x_ptr + static_cast<size_t>(row) * K;
    uint16_t* y_row = y_ptr + static_cast<size_t>(row) * K;

    float sq_sum = 0.0f;
    for (int k = tid; k < K; k += 256) {
        float v = load_scalar_to_f32<IS_BF16>(x_row + k);
        sq_sum = fmaf(v, v, sq_sum);
    }
    float inv_rms = rsqrtf(block_reduce_sum_256(sq_sum) / static_cast<float>(K) + eps);
    for (int k = tid; k < K; k += 256) {
        float v = load_scalar_to_f32<IS_BF16>(x_row + k);
        float w = load_scalar_to_f32<IS_BF16>(w_ptr + k);
        y_row[k] = f32_to_scalar<IS_BF16>((v * inv_rms) * (w + weight_offset));
    }
}

torch::Tensor rmsnorm_cuda(const torch::Tensor& x, const torch::Tensor& weight, double eps, double weight_offset) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "hip_rdna::rmsnorm expects GPU tensors");
    const int64_t K = x.size(-1);
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == K, "weight must be 1D of length K");
    TORCH_CHECK(x.scalar_type() == weight.scalar_type(), "x and weight must share the same dtype");

    const bool is_bf16 = (x.scalar_type() == torch::kBFloat16);
    const bool is_fp16 = (x.scalar_type() == torch::kHalf);
    TORCH_CHECK(is_bf16 || is_fp16, "hip_rdna::rmsnorm supports FP16/BF16");

    const at::DeviceGuard device_guard(x.device());
    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();
    torch::Tensor y = torch::empty_like(x_c);

    const int64_t M = x_c.numel() / K;
    if (M == 0) return y;

    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    const bool aligned = (K % 8 == 0)
        && ((reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 15) == 0);

    float woff = static_cast<float>(weight_offset);
    if (aligned && K <= 8192) {
        const int K_vec8 = static_cast<int>(K / 8);
        const auto* xp = reinterpret_cast<const u32x4*>(x_c.data_ptr());
        const auto* wp = reinterpret_cast<const u32x4*>(w_c.data_ptr());
        auto* yp = reinterpret_cast<u32x4*>(y.data_ptr());
        if (K <= 4096) {
            if (is_bf16) rmsnorm_vec_kernel<true, 2><<<M, 256, 0, stream>>>(xp, wp, yp, K_vec8, K, static_cast<float>(eps), woff);
            else         rmsnorm_vec_kernel<false, 2><<<M, 256, 0, stream>>>(xp, wp, yp, K_vec8, K, static_cast<float>(eps), woff);
        } else {
            if (is_bf16) rmsnorm_vec_kernel<true, 4><<<M, 256, 0, stream>>>(xp, wp, yp, K_vec8, K, static_cast<float>(eps), woff);
            else         rmsnorm_vec_kernel<false, 4><<<M, 256, 0, stream>>>(xp, wp, yp, K_vec8, K, static_cast<float>(eps), woff);
        }
    } else {
        const auto* xp = reinterpret_cast<const uint16_t*>(x_c.data_ptr());
        const auto* wp = reinterpret_cast<const uint16_t*>(w_c.data_ptr());
        auto* yp = reinterpret_cast<uint16_t*>(y.data_ptr());
        if (is_bf16) rmsnorm_fallback_kernel<true><<<M, 256, 0, stream>>>(xp, wp, yp, K, static_cast<float>(eps), woff);
        else         rmsnorm_fallback_kernel<false><<<M, 256, 0, stream>>>(xp, wp, yp, K, static_cast<float>(eps), woff);
    }
    return y;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_rmsnorm_cuda(
    const torch::Tensor& x, const torch::Tensor& residual, const torch::Tensor& weight,
    double eps, double weight_offset
) {
    TORCH_CHECK(x.sizes() == residual.sizes() && x.scalar_type() == residual.scalar_type(), "x and residual mismatch");
    const int64_t K = x.size(-1);
    const bool is_bf16 = (x.scalar_type() == torch::kBFloat16);
    const bool is_fp16 = (x.scalar_type() == torch::kHalf);
    TORCH_CHECK(is_bf16 || is_fp16, "hip_rdna::fused_add_rmsnorm supports FP16/BF16");

    const at::DeviceGuard device_guard(x.device());
    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor r_c = residual.is_contiguous() ? residual : residual.contiguous();
    torch::Tensor w_c = weight.is_contiguous() ? weight : weight.contiguous();

    const bool aligned = (K % 8 == 0) && (K <= 8192)
        && ((reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(r_c.data_ptr()) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 15) == 0);

    if (!aligned) {
        torch::Tensor res_out = x_c + r_c;
        return std::make_tuple(rmsnorm_cuda(res_out, w_c, eps, weight_offset), res_out);
    }

    torch::Tensor norm_out = torch::empty_like(x_c);
    torch::Tensor res_out = torch::empty_like(x_c);
    const int64_t M = x_c.numel() / K;
    if (M == 0) return std::make_tuple(norm_out, res_out);

    const int K_vec8 = static_cast<int>(K / 8);
    float woff = static_cast<float>(weight_offset);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    const auto* xp = reinterpret_cast<const u32x4*>(x_c.data_ptr());
    const auto* rp = reinterpret_cast<const u32x4*>(r_c.data_ptr());
    const auto* wp = reinterpret_cast<const u32x4*>(w_c.data_ptr());
    auto* np = reinterpret_cast<u32x4*>(norm_out.data_ptr());
    auto* rop = reinterpret_cast<u32x4*>(res_out.data_ptr());

    if (K <= 4096) {
        if (is_bf16) add_rmsnorm_vec_kernel<true, 2><<<M, 256, 0, stream>>>(xp, rp, wp, np, rop, K_vec8, K, static_cast<float>(eps), woff);
        else         add_rmsnorm_vec_kernel<false, 2><<<M, 256, 0, stream>>>(xp, rp, wp, np, rop, K_vec8, K, static_cast<float>(eps), woff);
    } else {
        if (is_bf16) add_rmsnorm_vec_kernel<true, 4><<<M, 256, 0, stream>>>(xp, rp, wp, np, rop, K_vec8, K, static_cast<float>(eps), woff);
        else         add_rmsnorm_vec_kernel<false, 4><<<M, 256, 0, stream>>>(xp, rp, wp, np, rop, K_vec8, K, static_cast<float>(eps), woff);
    }
    return std::make_tuple(norm_out, res_out);
}

}  // namespace hip_rdna
