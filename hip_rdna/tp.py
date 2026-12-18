import glob
import os
import re
import time
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .comm import PCIeAllReduce2GPU
from .deltanet import (
    causal_conv1d_update,
    gated_delta_rule_decode,
    grouped_rmsnorm,
    hc_inject_add,
    hc_mix_mean,
    rmsnorm_gated,
)
from .moe import RDNAW4A16Experts, quantize_3d_experts_w4a16
from .ops import linear as rdna_linear, fused_swiglu_linear, fused_swiglu_w4a16
from .patch import RDNALinear
from .w4a16 import RDNAW4A16Linear, quantize_weight_w4a16


def _get_mod(root: nn.Module, name: str) -> nn.Module:
    cur = root
    for p in name.split("."):
        cur = getattr(cur, p)
    return cur


def _set_mod(root: nn.Module, name: str, new_mod: nn.Module):
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def shard_linear_tp2(
    w_cpu: torch.Tensor,
    mode: str,
    rank: int,
    device: str,
    dtype: torch.dtype,
    quantize_w4: bool = False,
    group_size: int = 128,
) -> nn.Module:
    """
    通用 TP=2 Linear 切分：
      - mode == 'col'  : 按 out_features (dim=0) 对半切分
      - mode == 'row'  : 按 in_features  (dim=1) 对半切分
      - mode == 'qkv'  : Qwen4 GatedDeltaNet [Q(2048), K(2048), V(4096)] 按头分组切半
      - mode == 'rep'  : 复制到两张卡
    """
    out_f, in_f = w_cpu.shape
    if mode == "col":
        half = out_f // 2
        w_part = w_cpu[rank * half : (rank + 1) * half].to(device=device, dtype=dtype).contiguous()
    elif mode == "row":
        half = in_f // 2
        w_part = w_cpu[:, rank * half : (rank + 1) * half].to(device=device, dtype=dtype).contiguous()
    elif mode == "qkv":
        # [Q(2048), K(2048), V(4096)] -> 每卡 [Q(1024), K(1024), V(2048)]
        kd = out_f // 4      # 2048
        vd = out_f // 2      # 4096
        q_p = w_cpu[rank * (kd // 2) : (rank + 1) * (kd // 2)]
        k_p = w_cpu[kd + rank * (kd // 2) : kd + (rank + 1) * (kd // 2)]
        v_p = w_cpu[2 * kd + rank * (vd // 2) : 2 * kd + (rank + 1) * (vd // 2)]
        w_part = torch.cat([q_p, k_p, v_p], dim=0).to(device=device, dtype=dtype).contiguous()
    else:
        w_part = w_cpu.to(device=device, dtype=dtype).contiguous()

    lo, li = w_part.shape
    if quantize_w4 and (li % group_size == 0) and (lo >= 256):
        qw, sc, zr = quantize_weight_w4a16(w_part, group_size=group_size)
        del w_part
        return RDNAW4A16Linear(li, lo, qw, sc, zr, None, group_size)

    lin = nn.Linear.__new__(RDNALinear)
    nn.Module.__init__(lin)
    lin.in_features = li
    lin.out_features = lo
    lin.weight = nn.Parameter(w_part, requires_grad=False)
    lin.bias = None
    return lin


def _shard_conv1d_qkv(w_cpu: torch.Tensor, rank: int, device: str, dtype: torch.dtype) -> nn.Conv1d:
    # [8192, 1, 4] -> [Q(2048), K(2048), V(4096)] 每卡 [4096, 1, 4]
    C = w_cpu.shape[0]
    kd, vd = C // 4, C // 2
    q_p = w_cpu[rank * (kd // 2) : (rank + 1) * (kd // 2)]
    k_p = w_cpu[kd + rank * (kd // 2) : kd + (rank + 1) * (kd // 2)]
    v_p = w_cpu[2 * kd + rank * (vd // 2) : 2 * kd + (rank + 1) * (vd // 2)]
    w_part = torch.cat([q_p, k_p, v_p], dim=0).to(device=device, dtype=dtype).contiguous()
    c_new = w_part.shape[0]
    k_sz = w_part.shape[-1]
    conv = nn.Conv1d(c_new, c_new, kernel_size=k_sz, groups=c_new, padding=k_sz - 1, bias=False, device="meta")
    conv.weight = nn.Parameter(w_part, requires_grad=False)
    return conv


@torch.no_grad()
def load_qwen4_w4a16_tp2(
    model_path: str,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    quant_attn: bool = False,
    verbose: bool = True,
) -> Tuple[nn.Module, nn.Module]:
    """
    流式将 Qwen4-35B-A3B 按 TP=2 直接加载到 (cuda:0, cuda:1) 两张卡：
      - 128 分片 38.15 GiB PLE N-gram 查表在 CPU RAM 只存 1 份，两卡共享！
      - 40 层 x 256 专家按专家内部 I=512 -> 每卡 256 切半，100% 绝对负载均衡！
      - 30 层 GatedDeltaNet / 10 层 QSA / 40 层 SharedExpert / lm_head 全部精确 50/50 切半！
      - 每卡显存仅 ~10-11 GiB！
    """
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    t0 = time.perf_counter()
    assert torch.cuda.device_count() >= 2, "TP=2 requires at least 2 GPUs"

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    with torch.device("meta"):
        models = [
            AutoModelForCausalLM.from_config(config, dtype=dtype, trust_remote_code=True),
            AutoModelForCausalLM.from_config(config, dtype=dtype, trust_remote_code=True),
        ]

    st_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    model_state_keys = set(models[0].state_dict().keys())
    key_map = {}
    ple_shards = {}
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

    # 1. 拼装 38.15 GiB PLE 到 CPU RAM（仅 1 份，双卡共享引用！）
    for mod_name, shards in ple_shards.items():
        shards.sort(key=lambda x: x[0])
        mod0 = _get_mod(models[0], mod_name)
        total_rows, dim = mod0.weight.shape
        full_emb = torch.empty((total_rows, dim), device="cpu", dtype=dtype)
        row_cur, cur_fp, cur_h = 0, None, None
        for _, fp, orig_k in shards:
            if fp != cur_fp:
                cur_h = safe_open(fp, framework="pt", device="cpu")
                cur_fp = fp
            t = cur_h.get_tensor(orig_k)
            full_emb[row_cur : row_cur + t.shape[0]].copy_(t.to(dtype=dtype))
            row_cur += t.shape[0]
            del t
        del cur_h
        shared_param = nn.Parameter(full_emb, requires_grad=False)
        for r in (0, 1):
            setattr(_get_mod(models[r], mod_name), "weight", shared_param)
        if verbose:
            print(f"  -> [TP=2] 已拼装共享 PLE ({full_emb.nbytes/(1024**3):.2f} GiB) 到 CPU RAM")

    # 2. 流式 TP=2 切分并量化全部 40 层 MoE 专家 (I=512 -> 每卡 256!)
    expert_prefixes = sorted({k[:-len(".gate_up_proj")] for k in key_map if k.endswith(".experts.gate_up_proj")})
    handled_keys = set()

    for idx, prefix in enumerate(expert_prefixes):
        k1, k2 = f"{prefix}.gate_up_proj", f"{prefix}.down_proj"
        fp1, ok1 = key_map[k1]
        fp2, ok2 = key_map[k2]
        with safe_open(fp1, framework="pt", device="cpu") as f:
            w1_cpu = f.get_tensor(ok1).to(dtype)  # [256, 1024, 2048]
        with safe_open(fp2, framework="pt", device="cpu") as f:
            w2_cpu = f.get_tensor(ok2).to(dtype)  # [256, 2048, 512]

        I = w1_cpu.shape[1] // 2  # 512
        Ih = I // 2               # 256
        for r in (0, 1):
            dev = f"cuda:{r}"
            g_part = w1_cpu[:, r * Ih : (r + 1) * Ih, :]
            u_part = w1_cpu[:, I + r * Ih : I + (r + 1) * Ih, :]
            w1_r = torch.cat([g_part, u_part], dim=1).to(dev)
            w2_r = w2_cpu[:, :, r * Ih : (r + 1) * Ih].contiguous().to(dev)
            w1_qw, w1_s, w1_z = quantize_3d_experts_w4a16(w1_r, group_size=group_size)
            w2_qw, w2_s, w2_z = quantize_3d_experts_w4a16(w2_r, group_size=group_size)
            del w1_r, w2_r
            _set_mod(models[r], prefix, RDNAW4A16Experts(w1_qw, w1_s, w1_z, w2_qw, w2_s, w2_z, group_size))

        del w1_cpu, w2_cpu
        handled_keys.add(k1)
        handled_keys.add(k2)
        if verbose and ((idx + 1) % 10 == 0 or idx + 1 == len(expert_prefixes)):
            v0 = torch.cuda.memory_allocated(0) / (1024 ** 3)
            v1 = torch.cuda.memory_allocated(1) / (1024 ** 3)
            print(f"  -> [TP=2] 已切分量化 MoE {idx+1}/{len(expert_prefixes)} | GPU0: {v0:.2f} GiB | GPU1: {v1:.2f} GiB")

    # 3. 切分/复制其余所有参数
    file_to_keys = {}
    for tk, (fp, ok) in key_map.items():
        if tk not in handled_keys:
            file_to_keys.setdefault(fp, []).append((tk, ok))

    safe_w4_set = {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

    for fp, pairs in file_to_keys.items():
        with safe_open(fp, framework="pt", device="cpu") as f:
            for tk, ok in pairs:
                t_cpu = f.get_tensor(ok)
                parts = tk.split(".")
                mod_name = ".".join(parts[:-1])
                attr = parts[-1]
                leaf = parts[-2] if len(parts) >= 2 else ""

                # A. GatedDeltaNet conv1d 按 Q/K/V 头分组切半
                if leaf == "conv1d" and "linear_attn" in mod_name and attr == "weight":
                    for r in (0, 1):
                        _set_mod(models[r], mod_name, _shard_conv1d_qkv(t_cpu, r, f"cuda:{r}", dtype))
                    continue

                # B. GatedDeltaNet A_log / dt_bias 按 V-head 切半 (保留 FP32!)
                if attr in ("A_log", "dt_bias") and "linear_attn" in mod_name:
                    half = t_cpu.shape[0] // 2
                    for r in (0, 1):
                        tp = t_cpu[r * half : (r + 1) * half].to(device=f"cuda:{r}", dtype=torch.float32).contiguous()
                        setattr(_get_mod(models[r], mod_name), attr, nn.Parameter(tp, requires_grad=False))
                    continue

                # C. nn.Linear 切分规则
                mod0 = _get_mod(models[0], mod_name) if mod_name else models[0]
                if attr == "weight" and type(mod0) is nn.Linear:
                    is_hc_or_ple = any(k in mod_name for k in ("hyper_connection", "ple", "indexer"))
                    if leaf == "in_proj_qkv":
                        mode = "qkv"
                    elif leaf in ("in_proj_z", "in_proj_a", "in_proj_b", "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj") or mod_name == "lm_head":
                        mode = "col"
                    elif leaf in ("out_proj", "o_proj", "down_proj"):
                        mode = "row"
                    else:
                        mode = "rep"

                    do_w4 = quant_attn and (not is_hc_or_ple) and (mod_name != "lm_head") and (leaf in safe_w4_set)
                    for r in (0, 1):
                        new_lin = shard_linear_tp2(t_cpu, mode, r, f"cuda:{r}", dtype, quantize_w4=do_w4, group_size=group_size)
                        _set_mod(models[r], mod_name, new_lin)
                    continue

                # D. 其余普通参数/Buffer (norms, embed_tokens, router.weight, PLE buffers) 复制到两张卡
                for r in (0, 1):
                    dev = f"cuda:{r}"
                    m_r = _get_mod(models[r], mod_name) if mod_name else models[r]
                    tgt_dt = dtype if t_cpu.is_floating_point() else t_cpu.dtype
                    if "norm" in mod_name and t_cpu.dtype == torch.float32:
                        tgt_dt = torch.float32
                    tensor = t_cpu.to(device=dev, dtype=tgt_dt).contiguous()
                    if attr in dict(m_r.named_parameters(recurse=False)):
                        setattr(m_r, attr, nn.Parameter(tensor, requires_grad=False))
                    else:
                        m_r.register_buffer(attr, tensor)

    # 4. 更新两张卡上的 GatedDeltaNet 局部头数 & 重建 Partial RoPE & 挂载融合算子
    text_cfg = getattr(config, "text_config", config)
    for r in (0, 1):
        dev = f"cuda:{r}"
        m_r = models[r]
        re_cls = type(m_r.model.rotary_emb)
        with torch.device(dev):
            m_r.model.rotary_emb = re_cls(text_cfg)

        for lyr in m_r.model.layers:
            if lyr.layer_type == "linear_attention":
                la = lyr.linear_attn
                la.num_k_heads //= 2
                la.num_v_heads //= 2
                la.key_dim //= 2
                la.value_dim //= 2
                la.conv_dim //= 2
            else:
                sa = lyr.self_attn
                sa.num_key_value_groups = (sa.q_proj.out_features // (2 * sa.head_dim)) // (sa.k_proj.out_features // sa.head_dim)

        # 挂载融合 SwiGLU (SharedExpert), RMSNormGated, GroupedRMSNorm, TopKRouter, HyperConn
        _patch_tp2_local_ops(m_r)
        m_r.eval()

    torch.cuda.empty_cache()
    if verbose:
        v0 = torch.cuda.memory_allocated(0) / (1024 ** 3)
        v1 = torch.cuda.memory_allocated(1) / (1024 ** 3)
        print(f"[hip-rdna TP=2] Qwen4-35B-A3B 双卡加载完成! 耗时 {time.perf_counter()-t0:.1f}s | GPU0: {v0:.2f} GiB | GPU1: {v1:.2f} GiB")
    return models[0], models[1]


def _patch_tp2_local_ops(model: nn.Module):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    if not getattr(q4m, "_hip_rdna_conv_patched", False):
        orig_c = q4m.causal_conv1d_update
        def _fc(hs, cs, w, bias=None, activation=None):
            if hs.is_cuda and hs.shape[-1] == 1 and hs.dtype in (torch.bfloat16, torch.float16) and cs.dtype == hs.dtype and activation in (None, "silu") and cs.shape[-1] <= 8:
                return causal_conv1d_update(hs, cs, w, bias, activation)
            return orig_c(hs, cs, w, bias, activation)
        q4m.causal_conv1d_update = _fc
        q4m._hip_rdna_conv_patched = True

    if not getattr(q4m, "_hip_rdna_delta_patched", False):
        orig_d = q4m.torch_recurrent_gated_delta_rule
        def _fd(q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
            if q.is_cuda and q.shape[1] == 1 and q.shape[-1] == 128 and initial_state is not None and q.dtype in (torch.bfloat16, torch.float16):
                out, st = gated_delta_rule_decode(q, k, v, g, beta, initial_state, use_l2norm=use_qk_l2norm_in_kernel)
                return out, (st if output_final_state else None)
            return orig_d(q, k, v, g, beta, initial_state=initial_state, output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
        q4m.torch_recurrent_gated_delta_rule = _fd
        q4m._hip_rdna_delta_patched = True

    for m in model.modules():
        cls = type(m).__name__
        if cls == "Qwen4MoeTextRMSNormGated" and getattr(m, "activation", "silu") in ("silu", "sigmoid"):
            eps = float(getattr(m, "variance_epsilon", 1e-6))
            use_sig = (getattr(m, "activation", "silu") == "sigmoid")
            m.forward = (lambda mod, e, us: lambda x, g: rmsnorm_gated(x, g, mod.weight, e, us))(m, eps, use_sig)
        elif cls == "Qwen4MoeTextRMSNorm":
            gs = getattr(m, "group_size", None)
            eps = float(getattr(m, "eps", 1e-6))
            eff_gs = gs if gs is not None else m.weight.shape[0]
            if eff_gs % 8 == 0 and eff_gs <= 8192:
                m.forward = (lambda mod, gsize, e: lambda x: grouped_rmsnorm(x, mod.weight, gsize, e, 1.0))(m, eff_gs, eps)
        elif cls == "Qwen4MoeTextTopKRouter":
            def _mk_r(mod):
                def _rf(hs):
                    h2 = hs.reshape(-1, mod.hidden_dim)
                    logits = rdna_linear(h2, mod.weight)
                    probs = F.softmax(logits, dtype=torch.float32, dim=-1)
                    tv, ti = torch.topk(probs, mod.top_k, dim=-1)
                    if mod.norm_topk_prob:
                        tv = tv / tv.sum(dim=-1, keepdim=True)
                    return logits, tv.to(logits.dtype), ti
                return _rf
            m.forward = _mk_r(m)
        elif cls == "Qwen4MoeTextMLP" and hasattr(m, "gate_proj") and hasattr(m, "up_proj"):
            def _mk_mlp(mod):
                def _mf(x):
                    gp, up, dp = mod.gate_proj, mod.up_proj, mod.down_proj
                    if hasattr(gp, "qweight"):
                        return dp(fused_swiglu_w4a16(x, gp.qweight, gp.scales, gp.zeros, up.qweight, up.scales, up.zeros, gp.group_size))
                    return dp(fused_swiglu_linear(x, gp.weight, up.weight))
                return _mf
            m.forward = _mk_mlp(m)
        elif cls == "Qwen4MoeTextGatedResidual" and getattr(m, "hc_count", 0) == 4:
            def _mk_hc(mod):
                def _hcf(hyper_input):
                    normed = mod.hc_norm(hyper_input)
                    down = F.silu(mod.input_mix_weight_down(normed) * 0.25)
                    mixed = hc_mix_mean(mod.input_mix_weight_up(down), normed, 4)
                    if mod.block_inject_weight is None:
                        return mixed
                    return mixed, hyper_input, mod.block_inject_weight(normed)
                return _hcf
            m.forward = _mk_hc(m)
