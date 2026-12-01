#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace hip_rdna {

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float warp_shfl_xor(float val, int offset) {
    return __shfl_xor(val, offset);
}

__device__ __forceinline__ u32x4 load_nt_u32x4(const u32x4* ptr) {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ uint16_t float_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

template <bool IS_BF16>
__device__ __forceinline__ float load_scalar_to_f32(const uint16_t* ptr) {
    uint16_t u = *ptr;
    if constexpr (IS_BF16) {
        return __uint_as_float(static_cast<uint32_t>(u) << 16);
    } else {
        __half h = *reinterpret_cast<const __half*>(&u);
        return __half2float(h);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ uint16_t f32_to_scalar(float val) {
    if constexpr (IS_BF16) {
        return float_to_bf16_rn(val);
    } else {
        __half h = __float2half(val);
        return *reinterpret_cast<const uint16_t*>(&h);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void unpack8(u32x4 v, float out[8]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = v[i];
        if constexpr (IS_BF16) {
            out[2 * i + 0] = __uint_as_float(u << 16);
            out[2 * i + 1] = __uint_as_float(u & 0xFFFF0000u);
        } else {
            __half2 h = *reinterpret_cast<const __half2*>(&u);
            float2 f = __half22float2(h);
            out[2 * i + 0] = f.x;
            out[2 * i + 1] = f.y;
        }
    }
}

template <bool IS_BF16>
__device__ __forceinline__ f16x2 load_x_pair_f16(uint32_t u) {
    if constexpr (IS_BF16) {
        float f0 = __uint_as_float(u << 16);
        float f1 = __uint_as_float(u & 0xFFFF0000u);
        f16x2 out = {static_cast<_Float16>(f0), static_cast<_Float16>(f1)};
        return out;
    } else {
        return *reinterpret_cast<const f16x2*>(&u);
    }
}

// AWQ 式交错 INT4 对 -> 精确缩放后的 f16x2: ((1024 + q) + (-1024 - z)) * s = (q - z) * s
__device__ __forceinline__ f16x2 unpack_pair_scaled(uint32_t shifted_word, f16x2 neg_bias, f16x2 scale_h2) {
    uint32_t bits = (shifted_word & 0x000F000Fu) | 0x64006400u;
    f16x2 h = *reinterpret_cast<const f16x2*>(&bits);
    return (h + neg_bias) * scale_h2;
}

}  // namespace hip_rdna
