from typing import Optional, Set
import torch
import torch.nn as nn

from .ops import (
    linear as rdna_linear,
    rmsnorm as rdna_rmsnorm,
    fused_swiglu_linear,
    fused_swiglu_w4a16,
)


class RDNALinear(nn.Linear):
    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "RDNALinear":
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.in_features = linear.in_features
        obj.out_features = linear.out_features
        obj.weight = linear.weight
        obj.bias = linear.bias
        return obj

    def to_linear(self) -> nn.Linear:
        obj = nn.Linear.__new__(nn.Linear)
        nn.Module.__init__(obj)
        obj.in_features = self.in_features
        obj.out_features = self.out_features
        obj.weight = self.weight
        obj.bias = self.bias
        return obj

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return rdna_linear(input, self.weight, self.bias)


def _rmsnorm_weight_offset(module: nn.Module) -> Optional[float]:
    cls_name = type(module).__name__
    if "RMSNorm" not in cls_name or "Gated" in cls_name:
        return None
    if not hasattr(module, "weight") or not isinstance(module.weight, nn.Parameter):
        return None
    if not (hasattr(module, "variance_epsilon") or hasattr(module, "eps")):
        return None
    # Qwen4MoeTextRMSNorm / Qwen3NextRMSNorm / GemmaRMSNorm 使用 (1.0 + weight)
    if any(k in cls_name for k in ("Qwen4", "Qwen3Next", "Gemma")):
        return 1.0
    return 0.0


def _is_swiglu_mlp(module: nn.Module) -> bool:
    if not (hasattr(module, "gate_proj") and hasattr(module, "up_proj") and hasattr(module, "down_proj")):
        return False
    act = getattr(module, "act_fn", None)
    if act is not None and "SiLU" not in type(act).__name__:
        return False
    gp, up = module.gate_proj, module.up_proj
    if getattr(gp, "bias", None) is not None or getattr(up, "bias", None) is not None:
        return False
    return True


def _patch_rmsnorm_inplace(module: nn.Module, offset: float) -> bool:
    if getattr(module, "_hip_rdna_orig_forward", None) is not None:
        return False
    eps = float(getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6)))
    module._hip_rdna_orig_forward = module.forward

    def _fast_rmsnorm_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        return rdna_rmsnorm(hidden_states, module.weight, eps, offset)

    module.forward = _fast_rmsnorm_forward
    return True


def _patch_swiglu_mlp_inplace(module: nn.Module) -> bool:
    if getattr(module, "_hip_rdna_orig_forward", None) is not None:
        return False
    module._hip_rdna_orig_forward = module.forward

    def _fast_mlp_forward(x: torch.Tensor) -> torch.Tensor:
        gp, up, dp = module.gate_proj, module.up_proj, module.down_proj
        if hasattr(gp, "qweight") and hasattr(up, "qweight"):
            mid = fused_swiglu_w4a16(
                x, gp.qweight, gp.scales, gp.zeros, up.qweight, up.scales, up.zeros, gp.group_size
            )
            return dp(mid)
        if hasattr(gp, "weight") and hasattr(up, "weight"):
            mid = fused_swiglu_linear(x, gp.weight, up.weight)
            return dp(mid)
        return module._hip_rdna_orig_forward(x)

    module.forward = _fast_mlp_forward
    return True


def patch_fused_modules(
    model: nn.Module,
    fuse_rmsnorm: bool = True,
    fuse_swiglu: bool = True,
    verbose: bool = True,
) -> nn.Module:
    n_rms = 0
    n_mlp = 0
    for m in model.modules():
        if fuse_rmsnorm:
            off = _rmsnorm_weight_offset(m)
            if off is not None and _patch_rmsnorm_inplace(m, off):
                n_rms += 1
        if fuse_swiglu and _is_swiglu_mlp(m):
            if _patch_swiglu_mlp_inplace(m):
                n_mlp += 1
    if verbose and (n_rms or n_mlp):
        print(f"[hip-rdna] Fused {n_rms} RMSNorm layers and {n_mlp} SwiGLU MLP blocks.")
    return model


def patch_model(
    model: nn.Module,
    skip_modules: Optional[Set[str]] = None,
    fuse_rmsnorm: bool = True,
    fuse_swiglu: bool = True,
    verbose: bool = True,
) -> nn.Module:
    skip = skip_modules or set()
    replaced = 0

    def _replace(parent: nn.Module, prefix: str = ""):
        nonlocal replaced
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if full_name in skip or name in skip:
                continue
            if type(child) is nn.Linear:
                setattr(parent, name, RDNALinear.from_linear(child))
                replaced += 1
            else:
                _replace(child, full_name)

    _replace(model)
    if verbose:
        print(f"[hip-rdna] Patched {replaced} nn.Linear modules with RDNALinear.")
    if fuse_rmsnorm or fuse_swiglu:
        patch_fused_modules(model, fuse_rmsnorm=fuse_rmsnorm, fuse_swiglu=fuse_swiglu, verbose=verbose)
    return model


def unpatch_model(model: nn.Module, verbose: bool = True) -> nn.Module:
    restored_lin = 0
    restored_fused = 0

    def _restore(parent: nn.Module):
        nonlocal restored_lin, restored_fused
        if getattr(parent, "_hip_rdna_orig_forward", None) is not None:
            parent.forward = parent._hip_rdna_orig_forward
            delattr(parent, "_hip_rdna_orig_forward")
            restored_fused += 1
        for name, child in list(parent.named_children()):
            if isinstance(child, RDNALinear):
                setattr(parent, name, child.to_linear())
                restored_lin += 1
            else:
                _restore(child)

    _restore(model)
    if verbose:
        print(f"[hip-rdna] Restored {restored_lin} Linear and {restored_fused} fused modules.")
    return model
