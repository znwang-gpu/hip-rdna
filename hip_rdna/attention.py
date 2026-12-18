import math
from typing import Optional
import torch
import torch.nn.functional as F

from . import _C  # noqa: F401

if hasattr(torch.library, "register_fake"):
    @torch.library.register_fake("hip_rdna::decode_attention_gqa")
    def _decode_attn_fake(q, k_cache, v_cache, seq_len=0, scale=0.0, seq_lens=None):
        return torch.empty_like(q)


def decode_attention_gqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_len: int = 0,
    scale: Optional[float] = None,
    seq_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Wave32 Split-KV GQA Decode Attention for AMD RDNA GPUs.
    Layout: q [B, H_q, 1, D], k_cache / v_cache [B, H_kv, S_max, D].
    Zero repeat_kv memory copy; HIP Graph safe when `seq_lens` GPU tensor is passed.
    """
    D = q.shape[-1]
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)

    if (
        not q.is_cuda
        or q.dtype not in (torch.float16, torch.bfloat16)
        or q.dim() != 4
        or q.shape[2] != 1
        or D not in (64, 128, 256)
        or (q.shape[1] % k_cache.shape[1] != 0)
        or (q.shape[1] // k_cache.shape[1] > 16)
    ):
        k_use = k_cache[:, :, :seq_len, :] if seq_len > 0 else k_cache
        v_use = v_cache[:, :, :seq_len, :] if seq_len > 0 else v_cache
        return F.scaled_dot_product_attention(
            q, k_use, v_use, scale=sc, enable_gqa=(q.shape[1] != k_cache.shape[1])
        )

    return torch.ops.hip_rdna.decode_attention_gqa(q, k_cache, v_cache, int(seq_len), sc, seq_lens)


def register_hf_attention(name: str = "hip_rdna") -> bool:
    """
    Register hip-rdna Split-KV GQA Decode Attention into HuggingFace `transformers`
    ALL_ATTENTION_FUNCTIONS (use via `model.set_attn_implementation("hip_rdna")`).
    Automatically falls back to PyTorch SDPA for Prefill (S_q > 1) or masked attention.
    """
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except ImportError:
        return False

    def _hip_rdna_hf_attn(
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        scaling: float,
        dropout: float = 0.0,
        **kwargs,
    ):
        # Decode (S_q == 1) 且无复杂自定义 mask 时，直走 hip-rdna 零拷贝 Wave32 Split-KV
        if (
            query.shape[2] == 1
            and attention_mask is None
            and dropout == 0.0
            and query.shape[-1] in (64, 128, 256)
            and query.is_cuda
            and query.dtype in (torch.float16, torch.bfloat16)
        ):
            out = decode_attention_gqa(query, key, value, seq_len=key.shape[2], scale=scaling)
            return out.transpose(1, 2).contiguous(), None

        # Prefill 或带显式 mask (如 StaticCache padding mask) 回退 SDPA
        enable_gqa = query.shape[1] != key.shape[1]
        if attention_mask is not None and attention_mask.ndim == 4:
            attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        is_causal = query.shape[2] > 1 and attention_mask is None
        out = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=attention_mask,
            dropout_p=dropout if module.training else 0.0,
            is_causal=is_causal,
            scale=scaling,
            enable_gqa=enable_gqa,
        )
        return out.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS[name] = _hip_rdna_hf_attn
    return True

def kv_cache_update_at_pos(k_new, v_new, k_cache, v_cache, pos_gpu):
    torch.ops.hip_rdna.kv_cache_update_at_pos(k_new, v_new, k_cache, v_cache, pos_gpu)
