#include "hip/hip_runtime.h"
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>

#include "common.h"

namespace hip_rdna {

// ---------------------------------------------------------------------
// Kernel 1: 主力高速内核 (ROWS=1/2, Non-Temporal u32x4, M=1..8)
// ---------------------------------------------------------------------
template <bool IS_BF16, int M_VAL, int ROWS, int BLOCK_THREADS>
__global__ void linear_vec_kernel(
    const u32x4* __restrict__ x_vec,
    const u32x4* __restrict__ w_vec,
    const uint16_t* __restrict__ bias_ptr,
    uint16_t* __restrict__ y_out,
    int K_vec,
    int N
) {
    const int row_base = blockIdx.x * ROWS;
    const int tid = threadIdx.x;

    const u32x4* w_rows[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        int r_idx = (row_base + r < N) ? (row_base + r) : (N - 1);
        w_rows[r] = w_vec + static_cast<size_t>(r_idx) * K_vec;
    }

    float acc[ROWS][M_VAL];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    #pragma unroll 4
    for (int k = tid; k < K_vec; k += BLOCK_THREADS) {
        float wf[ROWS][8];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            u32x4 wv = load_nt_u32x4(w_rows[r] + k);
            unpack8<IS_BF16>(wv, wf[r]);
        }
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            u32x4 xv = x_vec[static_cast<size_t>(m) * K_vec + k];
            float xf[8];
            unpack8<IS_BF16>(xv, xf);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[r][m] = fmaf(wf[r][j], xf[j], acc[r][m]);
                }
            }
        }
    }

    __shared__ float smem[ROWS][M_VAL][32];
    const int lane = tid & (warpSize - 1);
    const int wid = tid / warpSize;
    const int num_warps = BLOCK_THREADS / warpSize;

    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float val = acc[r][m];
            for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
                val += warp_shfl_xor(val, offset);
            }
            if (lane == 0) smem[r][m][wid] = val;
        }
    }
    __syncthreads();

    constexpr int TOTAL_OUT = ROWS * M_VAL;
    for (int idx = wid; idx < TOTAL_OUT; idx += num_warps) {
        int r = idx / M_VAL;
        int m = idx % M_VAL;
        float val = (lane < num_warps) ? smem[r][m][lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            val += warp_shfl_xor(val, offset);
        }
        if (lane == 0 && (row_base + r) < N) {
            if (bias_ptr != nullptr) {
                val += load_scalar_to_f32<IS_BF16>(bias_ptr + row_base + r);
            }
            y_out[static_cast<size_t>(m) * N + (row_base + r)] = f32_to_scalar<IS_BF16>(val);
        }
    }
}

// ---------------------------------------------------------------------
// Kernel 2: Split-K 内核（专攻极小 N <= 512 & 大 K >= 4096）
// ---------------------------------------------------------------------
template <bool IS_BF16, int M_VAL, int BLOCK_THREADS>
__global__ void linear_splitk_kernel(
    const u32x4* __restrict__ x_vec,
    const u32x4* __restrict__ w_vec,
    float* __restrict__ partial,
    int K_vec,
    int N,
    int split_k
) {
    const int row = blockIdx.x;
    const int pid_k = blockIdx.y;
    const int tid = threadIdx.x;

    int k_per_split = (K_vec + split_k - 1) / split_k;
    int k_start = pid_k * k_per_split;
    int k_end = k_start + k_per_split;
    if (k_end > K_vec) k_end = K_vec;

    const u32x4* w_row = w_vec + static_cast<size_t>(row) * K_vec;

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    #pragma unroll 4
    for (int k = k_start + tid; k < k_end; k += BLOCK_THREADS) {
        u32x4 wv = load_nt_u32x4(w_row + k);
        float wf[8];
        unpack8<IS_BF16>(wv, wf);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            u32x4 xv = x_vec[static_cast<size_t>(m) * K_vec + k];
            float xf[8];
            unpack8<IS_BF16>(xv, xf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[m] = fmaf(wf[j], xf[j], acc[m]);
            }
        }
    }

    __shared__ float smem[M_VAL][32];
    const int lane = tid & (warpSize - 1);
    const int wid = tid / warpSize;
    const int num_warps = BLOCK_THREADS / warpSize;

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float val = acc[m];
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            val += warp_shfl_xor(val, offset);
        }
        if (lane == 0) smem[m][wid] = val;
    }
    __syncthreads();

    for (int m = wid; m < M_VAL; m += num_warps) {
        float val = (lane < num_warps) ? smem[m][lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            val += warp_shfl_xor(val, offset);
        }
        if (lane == 0) {
            partial[(static_cast<size_t>(pid_k) * M_VAL + m) * N + row] = val;
        }
    }
}

template <bool IS_BF16>
__global__ void linear_splitk_reduce_kernel(
    const float* __restrict__ partial,
    const uint16_t* __restrict__ bias_ptr,
    uint16_t* __restrict__ y_out,
    int M,
    int N,
    int split_k
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (n >= N) return;

    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += partial[(static_cast<size_t>(s) * M + m) * N + n];
    }
    if (bias_ptr != nullptr) {
        sum += load_scalar_to_f32<IS_BF16>(bias_ptr + n);
    }
    y_out[static_cast<size_t>(m) * N + n] = f32_to_scalar<IS_BF16>(sum);
}

// ---------------------------------------------------------------------
// Kernel 3: 非 8 倍数 K / 非 16B 对齐指针安全回退内核
// ---------------------------------------------------------------------
template <bool IS_BF16>
__global__ void linear_fallback_kernel(
    const uint16_t* __restrict__ x_ptr,
    const uint16_t* __restrict__ w_ptr,
    const uint16_t* __restrict__ bias_ptr,
    uint16_t* __restrict__ y_out,
    int M, int K, int N
) {
    int row = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    const uint16_t* x_row = x_ptr + static_cast<size_t>(m) * K;
    const uint16_t* w_row = w_ptr + static_cast<size_t>(row) * K;

    float acc = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        acc = fmaf(load_scalar_to_f32<IS_BF16>(w_row + k),
                   load_scalar_to_f32<IS_BF16>(x_row + k), acc);
    }

    __shared__ float smem[32];
    int lane = tid & (warpSize - 1);
    int wid = tid / warpSize;
    int num_warps = blockDim.x / warpSize;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        acc += warp_shfl_xor(acc, offset);
    }
    if (lane == 0) smem[wid] = acc;
    __syncthreads();

    if (wid == 0) {
        float val = (lane < num_warps) ? smem[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            val += warp_shfl_xor(val, offset);
        }
        if (lane == 0) {
            if (bias_ptr != nullptr) val += load_scalar_to_f32<IS_BF16>(bias_ptr + row);
            y_out[static_cast<size_t>(m) * N + row] = f32_to_scalar<IS_BF16>(val);
        }
    }
}

// ---------------------------------------------------------------------
// RDNA 最优启发式分发 (基于 RX 7900 XTX 旋转池实测)
// ---------------------------------------------------------------------
template <bool IS_BF16, int M_VAL, int ROWS, int BLOCK_THREADS>
static inline void launch_vec(
    const void* x, const void* w, const uint16_t* bias, uint16_t* y,
    int K_vec, int N, hipStream_t stream
) {
    int grid = (N + ROWS - 1) / ROWS;
   hipLaunchKernelGGL(( linear_vec_kernel<IS_BF16, M_VAL, ROWS, BLOCK_THREADS>)
        , dim3(grid), dim3(BLOCK_THREADS), 0, stream, 
            reinterpret_cast<const u32x4*>(x),
            reinterpret_cast<const u32x4*>(w),
            bias, y, K_vec, N
        );
}

template <bool IS_BF16, int M_VAL>
static inline void dispatch_splitk_m(
    const void* x, const void* w, const uint16_t* bias, uint16_t* y,
    const torch::TensorOptions& opts, int K_vec, int N, int split_k, hipStream_t stream
) {
    auto partial = torch::empty({split_k, M_VAL, N}, opts.dtype(torch::kFloat32));
    float* p_ptr = partial.data_ptr<float>();
    dim3 grid1(N, split_k);
   hipLaunchKernelGGL(( linear_splitk_kernel<IS_BF16, M_VAL, 256>)
        , dim3(grid1), dim3(256), 0, stream, 
            reinterpret_cast<const u32x4*>(x),
            reinterpret_cast<const u32x4*>(w),
            p_ptr, K_vec, N, split_k
        );
    dim3 grid2((N + 255) / 256, M_VAL);
   hipLaunchKernelGGL(( linear_splitk_reduce_kernel<IS_BF16>)
        , dim3(grid2), dim3(256), 0, stream, p_ptr, bias, y, M_VAL, N, split_k);
}

template <bool IS_BF16, int M_VAL>
static inline void dispatch_m(
    const void* x, const void* w, const uint16_t* bias, uint16_t* y,
    const torch::TensorOptions& opts, int K_vec, int N, hipStream_t stream
) {
    if (N <= 512 && K_vec >= 512) {
        int sk = (N <= 256) ? 4 : 2;
        dispatch_splitk_m<IS_BF16, M_VAL>(x, w, bias, y, opts, K_vec, N, sk, stream);
        return;
    }

    if constexpr (M_VAL <= 4) {
        // K_vec 非 512 倍数（如 K=14336 -> K_vec=1792）时用 T=256 消除半轮尾块浪费
        if ((K_vec % 512 != 0) || (N <= 1024 && K_vec >= 1024) || (N > 4096 && K_vec > 512)) {
            launch_vec<IS_BF16, M_VAL, 1, 256>(x, w, bias, y, K_vec, N, stream);
        } else {
            launch_vec<IS_BF16, M_VAL, 1, 512>(x, w, bias, y, K_vec, N, stream);
        }
    } else {
        // M = 5..8: 小 N 用 ROWS=2 减半 X 读取/解包开销，大 N 用 ROWS=1 保持最高并发
        if (N <= 4096) {
            launch_vec<IS_BF16, M_VAL, 2, 256>(x, w, bias, y, K_vec, N, stream);
        } else {
            launch_vec<IS_BF16, M_VAL, 1, 256>(x, w, bias, y, K_vec, N, stream);
        }
    }
}

template <bool IS_BF16>
static inline void dispatch_all_m(
    int M, const void* x, const void* w, const uint16_t* bias, uint16_t* y,
    const torch::TensorOptions& opts, int K_vec, int N, hipStream_t stream
) {
    switch (M) {
        case 1: dispatch_m<IS_BF16, 1>(x, w, bias, y, opts, K_vec, N, stream); return;
        case 2: dispatch_m<IS_BF16, 2>(x, w, bias, y, opts, K_vec, N, stream); return;
        case 3: dispatch_m<IS_BF16, 3>(x, w, bias, y, opts, K_vec, N, stream); return;
        case 4: dispatch_m<IS_BF16, 4>(x, w, bias, y, opts, K_vec, N, stream); return;
        case 5: dispatch_m<IS_BF16, 5>(x, w, bias, y, opts, K_vec, N, stream); return;
        case 6: dispatch_m<IS_BF16, 6>(x, w, bias, y, opts, K_vec, N, stream); return;
        case 7: dispatch_m<IS_BF16, 7>(x, w, bias, y, opts, K_vec, N, stream); return;
        case 8: dispatch_m<IS_BF16, 8>(x, w, bias, y, opts, K_vec, N, stream); return;
        default: break;
    }
}

torch::Tensor linear_cuda(
    const torch::Tensor& x,
    const torch::Tensor& w,
    const c10::optional<torch::Tensor>& bias
) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda(), "hip_rdna::linear expects GPU tensors");
    TORCH_CHECK(x.dim() >= 2 && w.dim() == 2, "x must be >=2D and w must be 2D [N, K]");
    const int64_t K = x.size(-1);
    const int64_t N = w.size(0);
    TORCH_CHECK(w.size(1) == K, "Shape mismatch: x.size(-1) != w.size(1)");
    TORCH_CHECK(x.scalar_type() == w.scalar_type(), "x and w must share the same dtype");

    const bool is_bf16 = (x.scalar_type() == torch::kBFloat16);
    const bool is_fp16 = (x.scalar_type() == torch::kHalf);
    const int64_t M = x.numel() / K;

    // 经旋转池实测确认：M <= 8 为 hip-rdna 绝对优势区间，M > 8 无缝交回 hipBLASLt WMMA
    if (!(is_bf16 || is_fp16) || M < 1 || M > 8) {
        return at::linear(x, w, bias);
    }

    const at::DeviceGuard device_guard(x.device());

    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor w_c = w.is_contiguous() ? w : w.contiguous();
    torch::Tensor b_c;
    const uint16_t* bias_ptr = nullptr;
    if (bias.has_value() && bias.value().defined()) {
        TORCH_CHECK(bias.value().dim() == 1 && bias.value().size(0) == N, "bias must be 1D of length N");
        TORCH_CHECK(bias.value().scalar_type() == x.scalar_type(), "bias dtype mismatch");
        b_c = bias.value().is_contiguous() ? bias.value() : bias.value().contiguous();
        bias_ptr = reinterpret_cast<const uint16_t*>(b_c.data_ptr());
    }

    auto out_sizes = x_c.sizes().vec();
    out_sizes.back() = N;
    torch::Tensor y = torch::empty(out_sizes, x_c.options());
    uint16_t* y_ptr = reinterpret_cast<uint16_t*>(y.data_ptr());
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    const bool aligned = (K % 8 == 0)
        && ((reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 15) == 0);

    if (!aligned) {
        dim3 grid(static_cast<unsigned int>(N), static_cast<unsigned int>(M));
        if (is_bf16) {
           hipLaunchKernelGGL(( linear_fallback_kernel<true>), dim3(grid), dim3(256), 0, stream, 
                reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
                reinterpret_cast<const uint16_t*>(w_c.data_ptr()),
                bias_ptr, y_ptr, static_cast<int>(M), static_cast<int>(K), static_cast<int>(N)
            );
        } else {
           hipLaunchKernelGGL(( linear_fallback_kernel<false>), dim3(grid), dim3(256), 0, stream, 
                reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
                reinterpret_cast<const uint16_t*>(w_c.data_ptr()),
                bias_ptr, y_ptr, static_cast<int>(M), static_cast<int>(K), static_cast<int>(N)
            );
        }
        return y;
    }

    const int K_vec = static_cast<int>(K / 8);
    if (is_bf16) {
        dispatch_all_m<true>(
            static_cast<int>(M), x_c.data_ptr(), w_c.data_ptr(), bias_ptr, y_ptr,
            x_c.options(), K_vec, static_cast<int>(N), stream
        );
    } else {
        dispatch_all_m<false>(
            static_cast<int>(M), x_c.data_ptr(), w_c.data_ptr(), bias_ptr, y_ptr,
            x_c.options(), K_vec, static_cast<int>(N), stream
        );
    }
    return y;
}

}  // namespace hip_rdna
