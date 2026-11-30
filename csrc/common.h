#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace hip_rdna {

// 原生 128-bit 向量类型，支持 clang __builtin_nontemporal_load 直接生成 RDNA3/4 流式加载指令
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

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

}  // namespace hip_rdna
