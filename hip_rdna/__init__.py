from .ops import (
    linear,
    rmsnorm,
    fused_add_rmsnorm,
    fused_swiglu_linear,
    fused_swiglu_w4a16,
)
from .patch import RDNALinear, patch_model, patch_fused_modules, unpatch_model
from .w4a16 import (
    quantize_weight_w4a16,
    dequantize_w4a16,
    linear_w4a16,
    RDNAW4A16Linear,
    quantize_model_w4a16,
)

__all__ = [
    "linear",
    "rmsnorm",
    "fused_add_rmsnorm",
    "fused_swiglu_linear",
    "fused_swiglu_w4a16",
    "RDNALinear",
    "patch_model",
    "patch_fused_modules",
    "unpatch_model",
    "quantize_weight_w4a16",
    "dequantize_w4a16",
    "linear_w4a16",
    "RDNAW4A16Linear",
    "quantize_model_w4a16",
]

__version__ = "0.3.0"
