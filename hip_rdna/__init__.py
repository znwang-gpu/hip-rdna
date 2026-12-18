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
from .attention import decode_attention_gqa, register_hf_attention
from .loaders import (
    repack_awq_to_rdna,
    repack_gptq_to_rdna,
    load_awq_model,
    load_gptq_model,
)
from .moe import (
    fused_moe_w4a16,
    quantize_3d_experts_w4a16,
    RDNAW4A16Experts,
    load_qwen4_w4a16,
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
    "decode_attention_gqa",
    "register_hf_attention",
    "repack_awq_to_rdna",
    "repack_gptq_to_rdna",
    "load_awq_model",
    "load_gptq_model",
    "fused_moe_w4a16",
    "quantize_3d_experts_w4a16",
    "RDNAW4A16Experts",
    "load_qwen4_w4a16",
]

__version__ = "0.6.0"

from .deltanet import gated_delta_rule_decode, causal_conv1d_update, rmsnorm_gated, grouped_rmsnorm, patch_qwen4_deltanet

from .comm import PCIeAllReduce2GPU

from .tp import load_qwen4_w4a16_tp2, shard_linear_tp2

from .attention import kv_cache_update_at_pos

from .deltanet import gated_delta_rule_verify, causal_conv1d_verify, hc_mix_mean, hc_inject_add

from .mtp import Qwen4MTPHead, load_qwen4_mtp_head
