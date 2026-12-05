from typing import Optional, Tuple
import torch
import torch.nn.functional as F

from . import _C  # noqa: F401

if hasattr(torch.library, "register_fake"):
    @torch.library.register_fake("hip_rdna::linear")
    def _linear_fake(x, w, bias=None):
        return x.new_empty(*x.shape[:-1], w.shape[0])

    @torch.library.register_fake("hip_rdna::rmsnorm")
    def _rmsnorm_fake(x, weight, eps=1e-6, weight_offset=0.0):
        return torch.empty_like(x)

    @torch.library.register_fake("hip_rdna::fused_add_rmsnorm")
    def _add_rmsnorm_fake(x, residual, weight, eps=1e-6, weight_offset=0.0):
        return torch.empty_like(x), torch.empty_like(x)

    @torch.library.register_fake("hip_rdna::fused_swiglu_linear")
    def _swiglu_16_fake(x, w_gate, w_up):
        return x.new_empty(*x.shape[:-1], w_gate.shape[0])

    @torch.library.register_fake("hip_rdna::fused_swiglu_w4a16")
    def _swiglu_w4_fake(x, qw_gate, s_gate, z_gate, qw_up, s_up, z_up, group_size=128):
        return x.new_empty(*x.shape[:-1], qw_gate.shape[0])


def linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    if (
        not x.is_cuda
        or x.dtype not in (torch.float16, torch.bfloat16)
        or (x.numel() // x.shape[-1]) > 8
        or (
            torch.is_grad_enabled()
            and (x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad))
        )
    ):
        return F.linear(x, weight, bias)
    return torch.ops.hip_rdna.linear(x, weight, bias)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, weight_offset: float = 0.0) -> torch.Tensor:
    if (
        not x.is_cuda
        or x.dtype not in (torch.float16, torch.bfloat16)
        or weight.dtype != x.dtype
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    ):
        var = x.float().pow(2).mean(-1, keepdim=True)
        return ((x.float() * torch.rsqrt(var + eps)) * (weight.float() + weight_offset)).to(x.dtype)
    return torch.ops.hip_rdna.rmsnorm(x, weight, float(eps), float(weight_offset))


def fused_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, weight_offset: float = 0.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16) or weight.dtype != x.dtype:
        res_out = x + residual
        return rmsnorm(res_out, weight, eps, weight_offset), res_out
    return torch.ops.hip_rdna.fused_add_rmsnorm(x, residual, weight, float(eps), float(weight_offset))


def fused_swiglu_linear(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    if (
        not x.is_cuda
        or x.dtype not in (torch.float16, torch.bfloat16)
        or (x.numel() // x.shape[-1]) > 8
        or (torch.is_grad_enabled() and (x.requires_grad or w_gate.requires_grad or w_up.requires_grad))
    ):
        return F.silu(F.linear(x, w_gate)) * F.linear(x, w_up)
    return torch.ops.hip_rdna.fused_swiglu_linear(x, w_gate, w_up)


def fused_swiglu_w4a16(
    x: torch.Tensor,
    qw_gate: torch.Tensor, s_gate: torch.Tensor, z_gate: torch.Tensor,
    qw_up: torch.Tensor,   s_up: torch.Tensor,   z_up: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    return torch.ops.hip_rdna.fused_swiglu_w4a16(
        x, qw_gate, s_gate, z_gate, qw_up, s_up, z_up, group_size
    )
