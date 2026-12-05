import re
import glob
import os
import time
from typing import Tuple
import torch
import torch.nn as nn

from . import _C  # noqa: F401
from .patch import RDNALinear, patch_fused_modules
from .w4a16 import quantize_weight_w4a16, RDNAW4A16Linear

if hasattr(torch.library, "register_fake"):
    @torch.library.register_fake("hip_rdna::fused_moe_w4a16")
    def _moe_w4a16_fake(x, w1_qw, w1_s, w1_z, w2_qw, w2_s, w2_z, topk_idx, topk_w, group_size=128):
        return torch.empty_like(x)


def fused_moe_w4a16(
    x: torch.Tensor,
    w1_qw: torch.Tensor, w1_s: torch.Tensor, w1_z: torch.Tensor,
    w2_qw: torch.Tensor, w2_s: torch.Tensor, w2_z: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    return torch.ops.hip_rdna.fused_moe_w4a16(
        x, w1_qw, w1_s, w1_z, w2_qw, w2_s, w2_z, topk_idx, topk_w, group_size
    )


@torch.no_grad()
def quantize_3d_experts_w4a16(weight_3d: torch.Tensor, group_size: int = 128, chunk_experts: int = 16):
    E, out_dim, in_dim = weight_3d.shape
    dev = weight_3d.device
    dtype = weight_3d.dtype
    qw = torch.empty((E, out_dim, in_dim // 8), device=dev, dtype=torch.int32)
    sc = torch.empty((E, out_dim, in_dim // group_size), device=dev, dtype=dtype)
    zr = torch.empty((E, out_dim, in_dim // group_size), device=dev, dtype=dtype)
    for start in range(0, E, chunk_experts):
        end = min(start + chunk_experts, E)
        c = end - start
        qw_c, s_c, z_c = quantize_weight_w4a16(
            weight_3d[start:end].reshape(c * out_dim, in_dim), group_size=group_size
        )
        qw[start:end] = qw_c.view(c, out_dim, in_dim // 8)
        sc[start:end] = s_c.view(c, out_dim, in_dim // group_size)
        zr[start:end] = z_c.view(c, out_dim, in_dim // group_size)
        del qw_c, s_c, z_c
    return qw, sc, zr
class RDNAW4A16Experts(nn.Module):
    """直接替换 HuggingFace Qwen4MoeTextExperts 的零同步融合 W4A16 MoE 模块"""

    def __init__(
        self,
        w1_qw: torch.Tensor, w1_s: torch.Tensor, w1_z: torch.Tensor,
        w2_qw: torch.Tensor, w2_s: torch.Tensor, w2_z: torch.Tensor,
        group_size: int = 128,
    ):
        super().__init__()
        self.num_experts = w1_qw.shape[0]
        self.group_size = group_size
        self.register_buffer("w1_qw", w1_qw)
        self.register_buffer("w1_s", w1_s)
        self.register_buffer("w1_z", w1_z)
        self.register_buffer("w2_qw", w2_qw)
        self.register_buffer("w2_s", w2_s)
        self.register_buffer("w2_z", w2_z)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        return fused_moe_w4a16(
            hidden_states,
            self.w1_qw, self.w1_s, self.w1_z,
            self.w2_qw, self.w2_s, self.w2_z,
            top_k_index, top_k_weights, self.group_size,
        )


def _set_mod(root: nn.Module, name: str, mod: nn.Module):
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


def _get_mod(root: nn.Module, name: str) -> nn.Module:
    cur = root
    for p in name.split("."):
        cur = getattr(cur, p)
    return cur


@torch.no_grad()
def load_qwen4_w4a16(
    model_path: str,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    ple_device: str = "cpu",
    quantize_non_expert_linear: bool = False,
    verbose: bool = True,
) -> nn.Module:
    """
    专为 24GB RDNA GPU + 大内存主机打造的 Qwen4-35B-A3B 流式加载器：
      - 0 字节 meta 骨架起步，逐张量从 BF16 safetensors 流式读取
      - 40 层 x 256 专家 (32.2B) 在 GPU 上逐层实时量化为 RDNAW4A16Experts (~15.9 GiB VRAM)
      - 20.5B PLE ngram_embedding 自动驻留 CPU 内存 (~41 GB RAM)，零显存占用
      - 自动启用 Fused RMSNorm (weight_offset=1.0) + Fused W4A16 Shared SwiGLU + RDNALinear
    """
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    t0 = time.perf_counter()
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, trust_remote_code=True)

    st_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors found in {model_path}")

    # 扫描所有 key，兼容纯文本 (model.layers.*) 与多模态 VL (model.language_model.layers.*) 前缀
    model_state_keys = set(model.state_dict().keys())
    key_map = {}  # target_model_key -> (file_path, orig_key)
    ple_shards = {}  # target_mod_name -> list[(shard_idx, fp, orig_k)]
    shard_re = re.compile(r"^(.*\.ngram_embedding)\.shard_(\d+)\.weight$")

    for fp in st_files:
        with safe_open(fp, framework="pt", device="cpu") as f:
            for orig_k in f.keys():
                mapped = orig_k
                if orig_k not in model_state_keys and orig_k.startswith("model.language_model."):
                    mapped = "model." + orig_k[len("model.language_model."):]
                if mapped in model_state_keys:
                    key_map[mapped] = (fp, orig_k)
                else:
                    m = shard_re.match(mapped)
                    if m and (m.group(1) + ".weight") in model_state_keys:
                        ple_shards.setdefault(m.group(1), []).append((int(m.group(2)), fp, orig_k))

    # 按 shard_0..127 顺序原地拼装 41GB PLE ngram_embedding 到 CPU RAM（零双倍峰值内存）
    for mod_name, shards in ple_shards.items():
        shards.sort(key=lambda x: x[0])
        mod = _get_mod(model, mod_name)
        total_rows, dim = mod.weight.shape
        full_emb = torch.empty((total_rows, dim), device=ple_device, dtype=dtype)
        row_cur = 0
        cur_fp, cur_handle = None, None
        for _, fp, orig_k in shards:
            if fp != cur_fp:
                cur_handle = safe_open(fp, framework="pt", device="cpu")
                cur_fp = fp
            t = cur_handle.get_tensor(orig_k)
            n_rows = t.shape[0]
            full_emb[row_cur:row_cur + n_rows].copy_(t.to(dtype=dtype))
            row_cur += n_rows
            del t
        del cur_handle
        assert row_cur == total_rows, f"PLE shard rows mismatch: {row_cur} vs {total_rows}"
        setattr(mod, "weight", nn.Parameter(full_emb, requires_grad=False))
        if verbose:
            print(f"  -> 已拼装 {len(shards)} 个 PLE N-gram 分片 {tuple(full_emb.shape)} ({full_emb.nbytes/(1024**3):.2f} GiB) 到 {ple_device.upper()}")

    if verbose:
        print(f"[hip-rdna] 扫描完成: {len(st_files)} 个 safetensors 分片, 匹配 {len(key_map)} 个参数张量")

    # 1. 逐层流式量化 3D MoE Experts (gate_up_proj + down_proj)
    expert_prefixes = sorted({
        k[:-len(".gate_up_proj")] for k in key_map if k.endswith(".experts.gate_up_proj")
    })
    handled_keys = set()

    for idx, prefix in enumerate(expert_prefixes):
        k1 = f"{prefix}.gate_up_proj"
        k2 = f"{prefix}.down_proj"
        fp1, ok1 = key_map[k1]
        fp2, ok2 = key_map[k2]

        with safe_open(fp1, framework="pt", device=device) as f:
            w1 = f.get_tensor(ok1).to(dtype)
        w1_qw, w1_s, w1_z = quantize_3d_experts_w4a16(w1, group_size=group_size)
        del w1

        with safe_open(fp2, framework="pt", device=device) as f:
            w2 = f.get_tensor(ok2).to(dtype)
        w2_qw, w2_s, w2_z = quantize_3d_experts_w4a16(w2, group_size=group_size)
        del w2

        _set_mod(model, prefix, RDNAW4A16Experts(w1_qw, w1_s, w1_z, w2_qw, w2_s, w2_z, group_size))
        handled_keys.add(k1)
        handled_keys.add(k2)
        if verbose and ((idx + 1) % 10 == 0 or idx + 1 == len(expert_prefixes)):
            vram = torch.cuda.memory_allocated() / (1024 ** 3)
            print(f"  -> 已流式量化 MoE 专家层 {idx + 1}/{len(expert_prefixes)} | VRAM: {vram:.2f} GiB")

    # 2. 按文件分片加载其余参数 (PLE 驻留 CPU RAM，其余进 GPU；可选将常规大 Linear 也量化为 W4A16)
    file_to_keys = {}
    for target_k, (fp, orig_k) in key_map.items():
        if target_k in handled_keys:
            continue
        file_to_keys.setdefault(fp, []).append((target_k, orig_k))

    n_w4_lin, n_16_lin = 0, 0
    for fp, pairs in file_to_keys.items():
        with safe_open(fp, framework="pt", device="cpu") as f:
            for target_k, orig_k in pairs:
                is_ple = "ngram_embedding" in target_k
                t_cpu = f.get_tensor(orig_k)
                if is_ple:
                    # 41GB N-gram 查表留在 CPU RAM!
                    tensor = t_cpu.to(dtype=dtype) if ple_device == "cpu" else t_cpu.to(device=ple_device, dtype=dtype)
                    parts = target_k.split(".")
                    mod = _get_mod(model, ".".join(parts[:-1]))
                    setattr(mod, parts[-1], nn.Parameter(tensor, requires_grad=False))
                    if verbose:
                        print(f"  -> 已将 PLE N-gram 查表 {tuple(tensor.shape)} ({tensor.nbytes/(1024**3):.2f} GiB) 驻留到 {ple_device.upper()}")
                    continue

                # 其余常规权重上 GPU
                parts = target_k.split(".")
                mod_name = ".".join(parts[:-1])
                attr = parts[-1]
                mod = _get_mod(model, mod_name) if mod_name else model

                # 保留非浮点或 1D 参数原始精度，浮点参数转目标 dtype
                target_dt = dtype if t_cpu.is_floating_point() else t_cpu.dtype
                # GatedDeltaNet A_log / dt_bias 保持 fp32 精度（避免数值漂移）
                if attr in ("A_log", "dt_bias") or "norm" in mod_name:
                    tensor = t_cpu.to(device=device, dtype=t_cpu.dtype if t_cpu.dtype == torch.float32 else target_dt)
                else:
                    tensor = t_cpu.to(device=device, dtype=target_dt)

                # 对较大常规 nn.Linear（排除 lm_head、router gate 和极小投影）按需量化为 W4A16
                if (
                    quantize_non_expert_linear
                    and attr == "weight"
                    and type(mod) is nn.Linear
                    and mod_name != "lm_head"
                    and mod.bias is None
                    and mod.in_features % group_size == 0
                    and mod.out_features >= 256
                ):
                    qw, sc, zr = quantize_weight_w4a16(tensor.to(dtype), group_size=group_size)
                    del tensor
                    _set_mod(model, mod_name, RDNAW4A16Linear(mod.in_features, mod.out_features, qw, sc, zr, None, group_size))
                    n_w4_lin += 1
                else:
                    if attr in dict(mod.named_parameters(recurse=False)):
                        setattr(mod, attr, nn.Parameter(tensor, requires_grad=False))
                    else:
                        mod.register_buffer(attr, tensor)

    # 处理 tied embeddings（若适用）
    if getattr(config, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()

    # 替换剩余 16-bit nn.Linear (如 lm_head、小投影) 为 RDNALinear
    for name, child in list(model.named_modules()):
        if type(child) is nn.Linear and child.weight.device.type == "cuda":
            _set_mod(model, name, RDNALinear.from_linear(child))
            n_16_lin += 1

    # 重新初始化仍在 meta device 上的非持久化 buffer (如 RoPE inv_freq、ngram hash 参数)
    with torch.device("cpu"):
        ref_cfg_model = None
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            if ref_cfg_model is None:
                # 仅在需要时用小配置或手动重建非持久化 buffer
                parts = name.split(".")
                mod = _get_mod(model, ".".join(parts[:-1]))
                if hasattr(mod, "inv_freq") and parts[-1] == "inv_freq":
                    text_cfg = getattr(config, "text_config", config)
                    dim = getattr(text_cfg, "head_dim", text_cfg.hidden_size // text_cfg.num_attention_heads)
                    partial = getattr(text_cfg, "partial_rotary_factor", 1.0)
                    rot_dim = int(dim * partial)
                    rope_params = getattr(text_cfg, "rope_parameters", None) or {}
                    base = rope_params.get("rope_theta", getattr(text_cfg, "rope_theta", 1000000.0))
                    inv_freq = 1.0 / (base ** (torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32) / rot_dim))
                    mod.register_buffer("inv_freq", inv_freq, persistent=False)

    # 检查并补齐可能残留的 meta buffer（如 ngram_embedding 的 multipliers / offsets）
    still_meta = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if still_meta:
        # 仅实例化 PLE 模块来拿到确定性计算的 hash buffers（极快且不分配大表）
        text_cfg = getattr(config, "text_config", config)
        for n in still_meta:
            parts = n.split(".")
            mod = _get_mod(model, ".".join(parts[:-1]))
            cls = type(mod)
            # 对小型无大权重的子模块，在 CPU 重建其非持久化 buffer
            if "NGramEmbedding" in cls.__name__:
                # 重新触发 __init__ 里的确定性 buffer 计算（不触碰已加载的 ngram_embedding.weight）
                saved_emb = mod.ngram_embedding
                tmp = cls.__new__(cls)
                nn.Module.__init__(tmp)
                # 跳过创建 1.6 亿大 Embedding，直接复算 hash buffers
                if hasattr(cls, "_init_hash_buffers"):
                    tmp._init_hash_buffers(text_cfg)
                for bn, bv in tmp.named_buffers():
                    if bv.device.type != "meta":
                        mod.register_buffer(bn, bv.to(device), persistent=False)
                mod.ngram_embedding = saved_emb

    # 把剩余仍为 meta 的非持久化 buffer 统一告警提示
    rem_meta = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if rem_meta and verbose:
        print(f"  [Warning] 仍有未初始化的 meta buffer: {rem_meta}")

    torch.cuda.empty_cache()
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        re_mod = model.model.rotary_emb
        if hasattr(re_mod, "original_inv_freq") and re_mod.original_inv_freq.device.type == "meta":
            re_mod.register_buffer("original_inv_freq", re_mod.inv_freq.clone(), persistent=False)
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        re_cls = type(model.model.rotary_emb)
        text_cfg = getattr(config, "text_config", config)
        with torch.device(device):
            model.model.rotary_emb = re_cls(text_cfg)
    model.eval()
    patch_fused_modules(model, fuse_rmsnorm=False, fuse_swiglu=True, verbose=verbose)

    if verbose:
        dt = time.perf_counter() - t0
        vram = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"[hip-rdna] Qwen4-35B-A3B 加载完成! 耗时 {dt:.1f}s | {len(expert_prefixes)} MoE层 + {n_w4_lin} W4A16 + {n_16_lin} 16-bit Linear | VRAM: {vram:.2f} GiB")
    return model
