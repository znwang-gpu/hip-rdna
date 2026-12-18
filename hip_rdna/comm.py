from typing import Optional, Tuple
import torch

from . import _C


class PCIeAllReduce2GPU:
    """
    面向无 P2P / 跨南桥消费级双卡主板的极低延迟零拷贝小包 AllReduce (<= max_bytes)。
    - 与单卡计算算子完全解耦；单卡用户不实例化即零开销；
    - 初始化自动执行 <1ms 一致性自检；
    - GPU 端自增步长计数器，原生支持双卡 HIP Graph 无限次零开销回放；
    - 超过 max_bytes（如 Prefill 大包）或非 FP16/BF16 自动回退标准 PyTorch 规约。
    """

    def __init__(
        self,
        max_bytes: int = 65536,
        devices: Tuple[int, int] = (0, 1),
        shm_name: Optional[str] = None,
        rank: Optional[int] = None,
        create_shm: bool = False,
        run_self_test: bool = True,
    ):
        self.max_bytes = int(max_bytes)
        self.devices = devices
        self.rank = rank
        self.enabled = False
        self._handle = 0

        if shm_name is not None:
            assert rank in (0, 1), "Multi-process SHM mode requires rank in {0, 1}"
            self._handle = _C.pcie_comm_open_shm(shm_name, int(rank), self.max_bytes, bool(create_shm))
            self.enabled = True
        else:
            if torch.cuda.device_count() < 2:
                return
            self._handle = _C.pcie_comm_create_single_proc(self.max_bytes, int(devices[0]), int(devices[1]))
            self.enabled = True
            if run_self_test:
                self._self_test()

    def _self_test(self):
        try:
            d0, d1 = self.devices
            a0 = torch.randn(256, device=f"cuda:{d0}", dtype=torch.bfloat16)
            a1 = torch.randn(256, device=f"cuda:{d1}", dtype=torch.bfloat16)
            o0 = torch.empty_like(a0)
            o1 = torch.empty_like(a1)
            self.all_reduce_pair(a0, a1, o0, o1)
            torch.cuda.synchronize(d0)
            torch.cuda.synchronize(d1)
            ref = a0.cpu() + a1.cpu()
            ok = torch.allclose(o0.cpu(), ref, atol=2e-2, rtol=2e-2) and torch.allclose(o1.cpu(), ref, atol=2e-2, rtol=2e-2)
            if not ok:
                self.close()
        except Exception:
            self.close()

    def all_reduce_rank(self, rank: int, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """单卡侧调用（用于分别在 GPU0/GPU1 流上录 HIP Graph 或多进程 torchrun）"""
        target = x if out is None else out
        assert self.enabled and self._handle != 0, "PCIeAllReduce2GPU is not active"
        torch.ops.hip_rdna.pcie_allreduce_rank(self._handle, int(rank), x, target)
        return target

    def all_reduce_pair(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        out0: Optional[torch.Tensor] = None,
        out1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """单进程双卡同时规约，支持原地 (out0=None, out1=None) 与大包自动回退"""
        o0 = x0 if out0 is None else out0
        o1 = x1 if out1 is None else out1

        if (
            self.enabled
            and x0.is_contiguous()
            and x1.is_contiguous()
            and x0.dtype in (torch.bfloat16, torch.float16)
            and x0.nbytes <= self.max_bytes
        ):
            torch.ops.hip_rdna.pcie_allreduce_rank(self._handle, 0, x0, o0)
            torch.ops.hip_rdna.pcie_allreduce_rank(self._handle, 1, x1, o1)
            return o0, o1

        # 大包 Prefill 或非 FP16/BF16 自动回退标准路径
        s0 = x0 + x1.to(x0.device)
        o0.copy_(s0)
        o1.copy_(s0.to(x1.device))
        return o0, o1

    def close(self):
        if self._handle:
            _C.pcie_comm_destroy(self._handle)
            self._handle = 0
        self.enabled = False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
