from typing import Optional
import torch
import torch.nn.functional as F

# 导入 C++/HIP 扩展以触发 TORCH_LIBRARY("hip_rdna", ...) 注册
from . import _C  # noqa: F401


# 注册 FakeTensor 推导，原生兼容 torch.compile (TorchDynamo / Inductor)
if hasattr(torch.library, "register_fake"):
    @torch.library.register_fake("hip_rdna::linear")
    def _linear_fake(
        x: torch.Tensor,
        w: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return x.new_empty(*x.shape[:-1], w.shape[0])


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Drop-in replacement for torch.nn.functional.linear optimized for AMD RDNA GPUs.

    - Inference (no grad), GPU, FP16/BF16, M <= 16: dispatches to Non-Temporal Wave32 HIP kernels.
    - Training / Prefill (M > 16) / FP32 / CPU: seamlessly falls back to F.linear.
    """
    if (
        not x.is_cuda
        or x.dtype not in (torch.float16, torch.bfloat16)
        or (x.numel() // x.shape[-1]) > 8
        or (
            torch.is_grad_enabled()
            and (
                x.requires_grad
                or weight.requires_grad
                or (bias is not None and bias.requires_grad)
            )
        )
    ):
        return F.linear(x, weight, bias)

    return torch.ops.hip_rdna.linear(x, weight, bias)
