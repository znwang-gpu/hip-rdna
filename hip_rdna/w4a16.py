from typing import Optional, Set, Tuple
import torch
import torch.nn as nn

from . import _C  # noqa: F401
from .patch import RDNALinear, patch_fused_modules

if hasattr(torch.library, "register_fake"):
    @torch.library.register_fake("hip_rdna::linear_w4a16")
    def _linear_w4a16_fake(x, qweight, scales, zeros, bias=None, group_size=128):
        return x.new_empty(*x.shape[:-1], qweight.shape[0])

    @torch.library.register_fake("hip_rdna::dequantize_w4a16")
    def _dequantize_w4a16_fake(qweight, scales, zeros, group_size=128):
        return scales.new_empty(qweight.shape[0], qweight.shape[1] * 8)


@torch.no_grad()
def quantize_weight_w4a16(
    weight: torch.Tensor,
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert weight.dim() == 2
    N, K = weight.shape
    assert K % group_size == 0 and group_size in (32, 64, 128, 256)
    dtype = weight.dtype
    w_g = weight.float().view(N, K // group_size, group_size)
    w_min = w_g.amin(dim=-1)
    w_max = w_g.amax(dim=-1)

    scales = ((w_max - w_min) / 15.0).clamp_(min=1e-6).to(dtype)
    zeros = (-w_min / scales.float()).round_().clamp_(0, 15).to(dtype)

    w_g.div_(scales.float().unsqueeze(-1)).add_(zeros.float().unsqueeze(-1)).round_().clamp_(0, 15)
    q8 = w_g.to(torch.int32).view(N, K // 8, 8)
    del w_g
    qw_ilv = (
        (q8[..., 0] << 0)  | (q8[..., 2] << 4)  | (q8[..., 4] << 8)  | (q8[..., 6] << 12) |
        (q8[..., 1] << 16) | (q8[..., 3] << 20) | (q8[..., 5] << 24) | (q8[..., 7] << 28)
    )
    return qw_ilv.contiguous(), scales.contiguous(), zeros.contiguous()

def dequantize_w4a16(qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    return torch.ops.hip_rdna.dequantize_w4a16(qweight, scales, zeros, group_size)


def linear_w4a16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
) -> torch.Tensor:
    return torch.ops.hip_rdna.linear_w4a16(x, qweight, scales, zeros, bias, group_size)


class RDNAW4A16Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, qweight: torch.Tensor,
                 scales: torch.Tensor, zeros: torch.Tensor, bias: Optional[torch.Tensor] = None,
                 group_size: int = 128):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)
        if bias is not None:
            self.register_buffer("bias", bias.detach().contiguous())
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128) -> "RDNAW4A16Linear":
        qw, sc, zr = quantize_weight_w4a16(linear.weight.data, group_size=group_size)
        return cls(linear.in_features, linear.out_features, qw, sc, zr, linear.bias, group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear_w4a16(x, self.qweight, self.scales, self.zeros, self.bias, self.group_size)


def quantize_model_w4a16(
    model: nn.Module,
    group_size: int = 128,
    skip_modules: Optional[Set[str]] = None,
    patch_skipped_16bit: bool = True,
    fuse_rmsnorm: bool = True,
    fuse_swiglu: bool = True,
    verbose: bool = True,
) -> nn.Module:
    skip = {"lm_head"} if skip_modules is None else set(skip_modules)
    n_quant, n_16 = 0, 0

    def _quant(parent: nn.Module, prefix: str = ""):
        nonlocal n_quant, n_16
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                is_skip = (full in skip or name in skip) or (child.in_features % group_size != 0)
                if is_skip:
                    if patch_skipped_16bit and type(child) is nn.Linear:
                        setattr(parent, name, RDNALinear.from_linear(child))
                        n_16 += 1
                else:
                    w4_mod = RDNAW4A16Linear.from_linear(child, group_size=group_size)
                    setattr(parent, name, w4_mod)
                    del child
                    n_quant += 1
            else:
                _quant(child, full)

    _quant(model)
    torch.cuda.empty_cache()
    if verbose:
        print(f"[hip-rdna] Quantized {n_quant} Linear layers to W4A16 (gs={group_size}); {n_16} skipped layers -> 16-bit RDNALinear.")
    if fuse_rmsnorm or fuse_swiglu:
        patch_fused_modules(model, fuse_rmsnorm=fuse_rmsnorm, fuse_swiglu=fuse_swiglu, verbose=verbose)
    return model
