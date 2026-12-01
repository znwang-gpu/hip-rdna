import glob
import json
import os
from typing import Optional, Tuple
import torch
import torch.nn as nn

from .patch import RDNALinear, patch_fused_modules
from .w4a16 import RDNAW4A16Linear

# AutoAWQ GEMM 官方解包 nibble 顺序: order_map = [0, 2, 4, 6, 1, 3, 5, 7]
_AWQ_SHIFTS = (0, 8, 16, 24, 4, 12, 20, 28)
_SEQ_SHIFTS = (0, 4, 8, 12, 16, 20, 24, 28)


@torch.no_grad()
def _pack_rdna_interleaved(q_nk: torch.Tensor) -> torch.Tensor:
    """将 [N, K] int32 (0..15) 打包为 hip-rdna 交错格式 [N, K//8] int32"""
    N, K = q_nk.shape
    q8 = q_nk.view(N, K // 8, 8)
    return (
        (q8[..., 0] << 0)  | (q8[..., 2] << 4)  | (q8[..., 4] << 8)  | (q8[..., 6] << 12) |
        (q8[..., 1] << 16) | (q8[..., 3] << 20) | (q8[..., 5] << 24) | (q8[..., 7] << 28)
    ).contiguous()


@torch.no_grad()
def repack_awq_to_rdna(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    将 AutoAWQ GEMM 权重直接重排为 hip-rdna W4A16 格式（可在 GPU 上毫秒级完成）：
      - 输入 qweight: [K, N//8] int32 (AWQ order_map=[0,2,4,6,1,3,5,7])
      - 输入 qzeros : [K//G, N//8] int32 (AWQ order_map, 不加 1)
      - 输入 scales : [K//G, N] fp16/bf16
      - 输出 (qw_rdna [N, K//8], scales_rdna [N, K//G], zeros_rdna [N, K//G])
    """
    K, N8 = qweight.shape
    N = N8 * 8
    out_dtype = dtype or scales.dtype

    shifts = torch.tensor(_AWQ_SHIFTS, device=qweight.device, dtype=torch.int32)
    # 解包 qweight: [K, N//8, 1] >> [8] -> [K, N] -> [N, K]
    q_kn = ((qweight.unsqueeze(-1) >> shifts) & 0xF).reshape(K, N)
    qw_rdna = _pack_rdna_interleaved(q_kn.transpose(0, 1).contiguous())

    # 解包 qzeros: [K//G, N//8] -> [K//G, N] -> [N, K//G] (AWQ 不加 1!)
    z_gn = ((qzeros.unsqueeze(-1) >> shifts) & 0xF).reshape(K // group_size, N)
    zeros_rdna = z_gn.transpose(0, 1).to(out_dtype).contiguous()
    scales_rdna = scales.transpose(0, 1).to(out_dtype).contiguous()
    return qw_rdna, scales_rdna, zeros_rdna


@torch.no_grad()
def repack_gptq_to_rdna(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    zero_offset: int = 1,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    将 AutoGPTQ (bits=4, desc_act=False) 权重重排为 hip-rdna W4A16 格式：
      - 输入 qweight: [K//8, N] int32 (沿 K 维连续打包)
      - 输入 qzeros : [K//G, N//8] int32 (沿 N 维连续打包; GPTQ v1 需 +1, v2 为 0)
      - 输入 scales : [K//G, N] fp16/bf16
    """
    K8, N = qweight.shape
    K = K8 * 8
    out_dtype = dtype or scales.dtype

    shifts = torch.tensor(_SEQ_SHIFTS, device=qweight.device, dtype=torch.int32)
    # qweight: [K//8, N] -> [K//8, 8, N] -> [K, N] -> [N, K]
    q_kn = ((qweight.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(K, N)
    qw_rdna = _pack_rdna_interleaved(q_kn.transpose(0, 1).contiguous())

    z_gn = (((qzeros.unsqueeze(-1) >> shifts) & 0xF) + zero_offset).reshape(K // group_size, N)
    zeros_rdna = z_gn.transpose(0, 1).to(out_dtype).contiguous()
    scales_rdna = scales.transpose(0, 1).to(out_dtype).contiguous()
    return qw_rdna, scales_rdna, zeros_rdna


def _set_module_by_name(root: nn.Module, name: str, new_mod: nn.Module):
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _get_module_by_name(root: nn.Module, name: str) -> nn.Module:
    cur = root
    for p in name.split("."):
        cur = getattr(cur, p)
    return cur


@torch.no_grad()
def load_quantized_safetensors_model(
    model_path: str,
    fmt: str = "auto",
    dtype: torch.dtype = torch.float16,
    device: str = "cuda",
    fuse_rmsnorm: bool = True,
    fuse_swiglu: bool = True,
    verbose: bool = True,
) -> nn.Module:
    """
    零第三方量化库依赖、零 16-bit 峰值内存占用：直接从本地 AWQ / GPTQ safetensors
    目录流式加载权重到 RDNA GPU，并自动启用 W4A16 + Fused RMSNorm + Fused SwiGLU！
    """
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg_path = os.path.join(model_path, "config.json")
    with open(cfg_path, "r") as f:
        raw_cfg = json.load(f)
    qcfg = raw_cfg.get("quantization_config", {})

    if fmt == "auto":
        qmethod = str(qcfg.get("quant_method", "")).lower()
        fmt = "gptq" if "gptq" in qmethod else "awq"

    group_size = int(qcfg.get("group_size", 128))
    gptq_zero_offset = 0 if str(qcfg.get("checkpoint_format", "")).lower() == "gptq_v2" else 1

    # 1. 在 meta device 上创建模型骨架（0 字节内存/显存占用）
    config = AutoConfig.from_pretrained(model_path)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)

    # 2. 索引所有 safetensors 分片中的 key -> file 映射
    st_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")

    key_to_file = {}
    for fp in st_files:
        with safe_open(fp, framework="pt", device="cpu") as f:
            for k in f.keys():
                key_to_file[k] = fp

    # 收集所有量化线性层前缀
    quant_prefixes = sorted({k[:-len(".qweight")] for k in key_to_file if k.endswith(".qweight")})
    quant_set = set(quant_prefixes)

    open_handles = {fp: safe_open(fp, framework="pt", device=device) for fp in st_files}
    try:
        # 3. 逐层在 GPU 上流式重排 AWQ/GPTQ -> RDNAW4A16Linear
        for prefix in quant_prefixes:
            qw = open_handles[key_to_file[f"{prefix}.qweight"]].get_tensor(f"{prefix}.qweight")
            qz = open_handles[key_to_file[f"{prefix}.qzeros"]].get_tensor(f"{prefix}.qzeros")
            sc = open_handles[key_to_file[f"{prefix}.scales"]].get_tensor(f"{prefix}.scales")
            b_key = f"{prefix}.bias"
            bias = open_handles[key_to_file[b_key]].get_tensor(b_key).to(dtype) if b_key in key_to_file else None

            if fmt == "awq":
                qw_r, sc_r, zr_r = repack_awq_to_rdna(qw, qz, sc, group_size=group_size, dtype=dtype)
            else:
                qw_r, sc_r, zr_r = repack_gptq_to_rdna(
                    qw, qz, sc, group_size=group_size, zero_offset=gptq_zero_offset, dtype=dtype
                )
            del qw, qz, sc

            out_f = qw_r.shape[0]
            in_f = qw_r.shape[1] * 8
            mod = RDNAW4A16Linear(in_f, out_f, qw_r, sc_r, zr_r, bias, group_size=group_size)
            _set_module_by_name(model, prefix, mod)

        # 4. 加载其余非量化权重 (embed_tokens, lm_head, norms, etc.)
        for k, fp in key_to_file.items():
            prefix = k.rsplit(".", 1)[0] if "." in k else ""
            if prefix in quant_set:
                continue
            tensor = open_handles[fp].get_tensor(k).to(dtype)
            parts = k.split(".")
            mod = _get_module_by_name(model, ".".join(parts[:-1])) if len(parts) > 1 else model
            attr = parts[-1]
            if attr in dict(mod.named_parameters(recurse=False)):
                setattr(mod, attr, nn.Parameter(tensor, requires_grad=False))
            else:
                mod.register_buffer(attr, tensor)

        # 处理 tied embeddings (若 lm_head.weight 不在权重文件中)
        if getattr(config, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
            model.tie_weights()

        # 把剩余 16-bit nn.Linear (如 lm_head) 替换为 RDNALinear
        n_lin16 = 0
        for name, child in list(model.named_modules()):
            if type(child) is nn.Linear and child.weight.device.type != "meta":
                _set_module_by_name(model, name, RDNALinear.from_linear(child))
                n_lin16 += 1
    finally:
        open_handles.clear()

    # 将剩余 meta buffer (如 RoPE inv_freq) 重新初始化到目标设备
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            parts = name.split(".")
            mod = _get_module_by_name(model, ".".join(parts[:-1]))
            if hasattr(mod, "inv_freq") and parts[-1] == "inv_freq":
                dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
                base = getattr(config, "rope_theta", 10000.0)
                inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
                mod.register_buffer("inv_freq", inv_freq, persistent=False)

    model.eval()
    if verbose:
        vram = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"[hip-rdna] Loaded {fmt.upper()} model ({len(quant_prefixes)} W4A16 + {n_lin16} 16-bit Linear) | VRAM: {vram:.2f} GiB")

    if fuse_rmsnorm or fuse_swiglu:
        patch_fused_modules(model, fuse_rmsnorm=fuse_rmsnorm, fuse_swiglu=fuse_swiglu, verbose=verbose)
    return model


def load_awq_model(model_path: str, dtype: torch.dtype = torch.float16, device: str = "cuda", **kwargs) -> nn.Module:
    return load_quantized_safetensors_model(model_path, fmt="awq", dtype=dtype, device=device, **kwargs)


def load_gptq_model(model_path: str, dtype: torch.dtype = torch.float16, device: str = "cuda", **kwargs) -> nn.Module:
    return load_quantized_safetensors_model(model_path, fmt="gptq", dtype=dtype, device=device, **kwargs)
