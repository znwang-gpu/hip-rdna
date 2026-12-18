#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include <string>

#include "common.h"

namespace hip_rdna {

struct SharedARControl {
    alignas(64) volatile uint32_t flag_0_0;
    char pad0[60];
    alignas(64) volatile uint32_t flag_0_1;
    char pad1[60];
    alignas(64) volatile uint32_t flag_1_0;
    char pad2[60];
    alignas(64) volatile uint32_t flag_1_1;
    char pad3[60];
};

template <bool IS_BF16>
__device__ __forceinline__ u32x4 add_vec8(u32x4 a, u32x4 b) {
    u32x4 out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t ua = a[i], ub = b[i];
        float fa0, fa1, fb0, fb1;
        if constexpr (IS_BF16) {
            fa0 = __uint_as_float(ua << 16);
            fa1 = __uint_as_float(ua & 0xFFFF0000u);
            fb0 = __uint_as_float(ub << 16);
            fb1 = __uint_as_float(ub & 0xFFFF0000u);
        } else {
            float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&ua));
            float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&ub));
            fa0 = fa.x; fa1 = fa.y;
            fb0 = fb.x; fb1 = fb.y;
        }
        uint16_t h0 = f32_to_scalar<IS_BF16>(fa0 + fb0);
        uint16_t h1 = f32_to_scalar<IS_BF16>(fa1 + fb1);
        out[i] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    }
    return out;
}

template <bool IS_BF16>
__global__ void pcie_allreduce_2gpu_kernel(
    const uint16_t* __restrict__ in_ptr,
    uint16_t* __restrict__ out_ptr,
    SharedARControl* __restrict__ ctrl,
    uint16_t* __restrict__ data_base,
    uint32_t* __restrict__ dev_step_ptr,
    int n_elems,
    int max_elems_aligned,
    int my_rank
) {
    const int tid = threadIdx.x;

    // GPU 端自增步长计数器：HIP Graph 多次回放无需 CPU 更新参数！
    __shared__ uint32_t s_step;
    if (tid == 0) {
        uint32_t nxt = (*dev_step_ptr) + 1u;
        *dev_step_ptr = nxt;
        s_step = nxt;
    }
    __syncthreads();

    const uint32_t step = s_step;
    const int slot = static_cast<int>(step & 1u);
    const int peer_rank = 1 - my_rank;

    uint16_t* my_slot_u16   = data_base + static_cast<size_t>(slot * 2 + my_rank) * max_elems_aligned;
    uint16_t* peer_slot_u16 = data_base + static_cast<size_t>(slot * 2 + peer_rank) * max_elems_aligned;

    const int n_vec = n_elems >> 3;
    const int tail_start = n_vec << 3;
    const auto* in_vec = reinterpret_cast<const u32x4*>(in_ptr);
    auto* out_vec = reinterpret_cast<u32x4*>(out_ptr);
    auto* my_vec = reinterpret_cast<u32x4*>(my_slot_u16);
    const auto* peer_vec = reinterpret_cast<const u32x4*>(peer_slot_u16);

    // 1. 将本卡数据写入共享一致性锁页内存
    for (int i = tid; i < n_vec; i += blockDim.x) {
        __builtin_nontemporal_store(in_vec[i], my_vec + i);
    }
    if (tail_start + tid < n_elems) {
        my_slot_u16[tail_start + tid] = in_ptr[tail_start + tid];
    }
    __syncthreads();

    // 2. 系统级 fence + 原子置位 + 自旋等对端到达
    if (tid == 0) {
        __threadfence_system();
        volatile uint32_t* my_flag = (slot == 0)
            ? (my_rank == 0 ? &ctrl->flag_0_0 : &ctrl->flag_0_1)
            : (my_rank == 0 ? &ctrl->flag_1_0 : &ctrl->flag_1_1);
        volatile uint32_t* peer_flag = (slot == 0)
            ? (peer_rank == 0 ? &ctrl->flag_0_0 : &ctrl->flag_0_1)
            : (peer_rank == 0 ? &ctrl->flag_1_0 : &ctrl->flag_1_1);

        __hip_atomic_store(const_cast<uint32_t*>(my_flag), step, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

        uint64_t spins = 0;
        while (__hip_atomic_load(const_cast<uint32_t*>(peer_flag), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < step) {
            if (++spins > 2000000ULL) break;
        }
    }
    __syncthreads();

    // 3. 流式读回对端数据并与本卡数据相加（支持 in-place: out_ptr == in_ptr）
    for (int i = tid; i < n_vec; i += blockDim.x) {
        u32x4 lv = in_vec[i];
        u32x4 pv = __builtin_nontemporal_load(peer_vec + i);
        out_vec[i] = add_vec8<IS_BF16>(lv, pv);
    }
    if (tail_start + tid < n_elems) {
        int idx = tail_start + tid;
        float lv = load_scalar_to_f32<IS_BF16>(in_ptr + idx);
        float pv = load_scalar_to_f32<IS_BF16>(peer_slot_u16 + idx);
        out_ptr[idx] = f32_to_scalar<IS_BF16>(lv + pv);
    }
}

struct PCIeARContext {
    void* host_ptr = nullptr;
    size_t total_bytes = 0;
    int max_elems_aligned = 0;
    bool is_shm = false;
    bool owns_shm = false;
    std::string shm_name;
    int dev_ids[2] = {0, 1};
    void* dev_ptrs[2] = {nullptr, nullptr};
    uint32_t* dev_steps[2] = {nullptr, nullptr};
};

int64_t pcie_comm_create_single_proc(int64_t max_bytes, int64_t dev0, int64_t dev1) {
    int max_elems = static_cast<int>((max_bytes + 1) / 2);
    int max_elems_aligned = ((max_elems + 7) / 8) * 8;
    size_t total_bytes = sizeof(SharedARControl) + static_cast<size_t>(4) * max_elems_aligned * sizeof(uint16_t);

    auto* ctx = new PCIeARContext();
    ctx->total_bytes = total_bytes;
    ctx->max_elems_aligned = max_elems_aligned;
    ctx->dev_ids[0] = static_cast<int>(dev0);
    ctx->dev_ids[1] = static_cast<int>(dev1);

    int prev_dev = 0;
    hipGetDevice(&prev_dev);

    hipSetDevice(ctx->dev_ids[0]);
    hipError_t err = hipHostMalloc(&ctx->host_ptr, total_bytes, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable);
    TORCH_CHECK(err == hipSuccess, "hipHostMalloc failed: ", hipGetErrorString(err));
    std::memset(ctx->host_ptr, 0, total_bytes);

    for (int r = 0; r < 2; ++r) {
        hipSetDevice(ctx->dev_ids[r]);
        err = hipHostGetDevicePointer(&ctx->dev_ptrs[r], ctx->host_ptr, 0);
        TORCH_CHECK(err == hipSuccess, "hipHostGetDevicePointer failed on dev ", ctx->dev_ids[r]);
        err = hipMalloc(&ctx->dev_steps[r], sizeof(uint32_t));
        TORCH_CHECK(err == hipSuccess, "hipMalloc dev_step failed");
        hipMemset(ctx->dev_steps[r], 0, sizeof(uint32_t));
    }
    hipSetDevice(prev_dev);
    return reinterpret_cast<int64_t>(ctx);
}

int64_t pcie_comm_open_shm(const std::string& shm_name, int64_t rank, int64_t max_bytes, bool create) {
    TORCH_CHECK(rank == 0 || rank == 1, "rank must be 0 or 1");
    int max_elems = static_cast<int>((max_bytes + 1) / 2);
    int max_elems_aligned = ((max_elems + 7) / 8) * 8;
    size_t total_bytes = sizeof(SharedARControl) + static_cast<size_t>(4) * max_elems_aligned * sizeof(uint16_t);
    total_bytes = ((total_bytes + 4095) / 4096) * 4096;

    int flags = O_RDWR | (create ? O_CREAT : 0);
    int fd = shm_open(shm_name.c_str(), flags, 0666);
    TORCH_CHECK(fd >= 0, "shm_open failed for ", shm_name);
    if (create) {
        TORCH_CHECK(ftruncate(fd, total_bytes) == 0, "ftruncate failed");
    }
    void* ptr = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    TORCH_CHECK(ptr != MAP_FAILED, "mmap failed");
    if (create) {
        std::memset(ptr, 0, total_bytes);
    }

    hipError_t err = hipHostRegister(ptr, total_bytes, hipHostRegisterMapped | hipHostRegisterPortable);
    TORCH_CHECK(err == hipSuccess, "hipHostRegister failed: ", hipGetErrorString(err));

    auto* ctx = new PCIeARContext();
    ctx->host_ptr = ptr;
    ctx->total_bytes = total_bytes;
    ctx->max_elems_aligned = max_elems_aligned;
    ctx->is_shm = true;
    ctx->owns_shm = create;
    ctx->shm_name = shm_name;

    int cur_dev = 0;
    hipGetDevice(&cur_dev);
    ctx->dev_ids[rank] = cur_dev;
    err = hipHostGetDevicePointer(&ctx->dev_ptrs[rank], ptr, 0);
    TORCH_CHECK(err == hipSuccess, "hipHostGetDevicePointer failed");
    err = hipMalloc(&ctx->dev_steps[rank], sizeof(uint32_t));
    TORCH_CHECK(err == hipSuccess, "hipMalloc dev_step failed");
    hipMemset(ctx->dev_steps[rank], 0, sizeof(uint32_t));

    return reinterpret_cast<int64_t>(ctx);
}

void pcie_comm_destroy(int64_t handle) {
    auto* ctx = reinterpret_cast<PCIeARContext*>(handle);
    if (!ctx) return;
    int prev_dev = 0;
    hipGetDevice(&prev_dev);
    for (int r = 0; r < 2; ++r) {
        if (ctx->dev_steps[r]) {
            hipSetDevice(ctx->dev_ids[r]);
            hipFree(ctx->dev_steps[r]);
        }
    }
    hipSetDevice(prev_dev);
    if (ctx->host_ptr) {
        if (ctx->is_shm) {
            hipHostUnregister(ctx->host_ptr);
            munmap(ctx->host_ptr, ctx->total_bytes);
            if (ctx->owns_shm) shm_unlink(ctx->shm_name.c_str());
        } else {
            hipHostFree(ctx->host_ptr);
        }
    }
    delete ctx;
}

void pcie_allreduce_rank_cuda(int64_t handle, int64_t rank, const torch::Tensor& x, torch::Tensor& out) {
    auto* ctx = reinterpret_cast<PCIeARContext*>(handle);
    TORCH_CHECK(ctx != nullptr && (rank == 0 || rank == 1), "Invalid handle or rank");
    TORCH_CHECK(x.is_cuda() && out.is_cuda() && x.is_contiguous() && out.is_contiguous(), "Expect contiguous GPU tensors");
    TORCH_CHECK(x.numel() == out.numel() && x.scalar_type() == out.scalar_type(), "Shape/dtype mismatch");
    const int n_elems = static_cast<int>(x.numel());
    TORCH_CHECK(n_elems <= ctx->max_elems_aligned, "Tensor exceeds PCIe AllReduce buffer size");

    const at::DeviceGuard dg(x.device());
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    auto* ctrl = reinterpret_cast<SharedARControl*>(ctx->dev_ptrs[rank]);
    auto* data_base = reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(ctx->dev_ptrs[rank]) + sizeof(SharedARControl));
    const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());

    if (x.scalar_type() == torch::kBFloat16) {
        pcie_allreduce_2gpu_kernel<true><<<1, 256, 0, stream>>>(
            xp, op, ctrl, data_base, ctx->dev_steps[rank], n_elems, ctx->max_elems_aligned, static_cast<int>(rank)
        );
    } else if (x.scalar_type() == torch::kHalf) {
        pcie_allreduce_2gpu_kernel<false><<<1, 256, 0, stream>>>(
            xp, op, ctrl, data_base, ctx->dev_steps[rank], n_elems, ctx->max_elems_aligned, static_cast<int>(rank)
        );
    } else {
        TORCH_CHECK(false, "pcie_allreduce supports BF16/FP16");
    }
}

}  // namespace hip_rdna
