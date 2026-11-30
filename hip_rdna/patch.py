from typing import Optional, Set
import torch
import torch.nn as nn

from .ops import linear as rdna_linear


class RDNALinear(nn.Linear):
    """
    Zero-copy drop-in replacement for nn.Linear.
    Preserves isinstance(m, nn.Linear) == True and identical state_dict() keys.
    """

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


def patch_model(
    model: nn.Module,
    skip_modules: Optional[Set[str]] = None,
    verbose: bool = True,
) -> nn.Module:
    """
    Recursively replace nn.Linear modules in `model` with RDNALinear in-place (zero extra VRAM).
    """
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
    return model


def unpatch_model(model: nn.Module, verbose: bool = True) -> nn.Module:
    """
    Restore RDNALinear modules back to standard nn.Linear in-place.
    """
    restored = 0

    def _restore(parent: nn.Module):
        nonlocal restored
        for name, child in list(parent.named_children()):
            if isinstance(child, RDNALinear):
                setattr(parent, name, child.to_linear())
                restored += 1
            else:
                _restore(child)

    _restore(model)
    if verbose:
        print(f"[hip-rdna] Restored {restored} RDNALinear modules to nn.Linear.")
    return model
