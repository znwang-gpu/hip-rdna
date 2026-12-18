import copy
import glob
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import decode_attention_gqa, kv_cache_update_at_pos
from .deltanet import grouped_rmsnorm, hc_inject_add, hc_mix_mean
from .moe import RDNAW4A16Experts, quantize_3d_experts_w4a16
from .ops import linear as rdna_linear, fused_swiglu_linear, fused_swiglu_w4a16
from .patch import RDNALinear
from .w4a16 import RDNAW4A16Linear, quantize_weight_w4a16


class Qwen4MTPHead(nn.Module):
    """
    原生 Qwen4-35B-A3B 1-Layer MTP 草稿头 (完全驻留 GPU0，仅占 ~0.75 GiB 显存)：
      e = fc_embedding(offset_rmsnorm(embed(x_{t+1}), pre_fc_norm_embedding))
      h = offset_rmsnorm(R_t, pre_fc_norm_hidden)  # 全局 8192 RMSNorm (非分组!)
      R' = (fc_hidden(h.view(..., 4, 2048)) + e.unsqueeze(-2)).flatten(-2)
      R_out = mtp_qsa_layer(R')
      logits = w4_lm_head(mtp_hc_mixer(R_out))
    """

    def __init__(self, base_config, embed_tokens: nn.Embedding, lm_head_w_cpu: torch.Tensor,
                 mtp_weights: dict, max_seq_len: int = 4096, group_size: int = 128,
                 dtype: torch.dtype = torch.bfloat16, device: str = "cuda:0"):
        super().__init__()
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextDecoderLayer,
            Qwen4MoeTextGatedResidual,
            Qwen4MoeTextRotaryEmbedding,
        )

        self.device = device
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.embed_tokens = embed_tokens  # 共享主模型 GPU0 embed_tokens

        text_cfg = copy.deepcopy(getattr(base_config, "text_config", base_config))
        text_cfg.num_hidden_layers = 1
        text_cfg.layer_types = ["full_attention"]
        text_cfg.ple_layer_ids = []
        self.eps = float(getattr(text_cfg, "rms_norm_eps", 1e-6))

        # 1. 输入融合权重
        self.pre_fc_norm_emb_w = mtp_weights["mtp.pre_fc_norm_embedding.weight"].to(device=device, dtype=dtype).contiguous()
        self.pre_fc_norm_hid_w = mtp_weights["mtp.pre_fc_norm_hidden.weight"].to(device=device, dtype=dtype).contiguous()
        self.fc_embedding_w = mtp_weights["mtp.fc_embedding.weight"].to(device=device, dtype=dtype).contiguous()
        self.fc_hidden_w = mtp_weights["mtp.fc_hidden.weight"].to(device=device, dtype=dtype).contiguous()

        # 2. 构造单层 QSA + MoE DecoderLayer + Mixer
        with torch.device("meta"):
            self.layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=0)
            self.hc_mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)

        with torch.device(device):
            self.rotary_emb = Qwen4MoeTextRotaryEmbedding(text_cfg)

        # 加载 mtp.layers.0.* 和 mtp.hyper_connection_mixer.*
        def _set_by_path(root, path, val, is_param=True):
            parts = path.split(".")
            cur = root
            for p in parts[:-1]:
                cur = getattr(cur, p)
            if is_param:
                setattr(cur, parts[-1], nn.Parameter(val, requires_grad=False))
            else:
                setattr(cur, parts[-1], val)

        # 2a. 量化 256 个 MTP MoE 专家为 W4A16 (~0.40 GiB)
        w1 = mtp_weights["mtp.layers.0.mlp.experts.gate_up_proj"].to(device=device, dtype=dtype)
        w2 = mtp_weights["mtp.layers.0.mlp.experts.down_proj"].to(device=device, dtype=dtype)
        w1_qw, w1_s, w1_z = quantize_3d_experts_w4a16(w1, group_size=group_size)
        w2_qw, w2_s, w2_z = quantize_3d_experts_w4a16(w2, group_size=group_size)
        del w1, w2
        self.layer.mlp.experts = RDNAW4A16Experts(w1_qw, w1_s, w1_z, w2_qw, w2_s, w2_z, group_size)

        # 2b. 加载其余 MTP 权重 (将 q_proj/o_proj/shared_expert 量化为 W4A16 提速)
        safe_w4 = {"q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
        for k, t_cpu in mtp_weights.items():
            if k in ("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
                     "mtp.fc_embedding.weight", "mtp.fc_hidden.weight",
                     "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"):
                continue
            if k.startswith("mtp.layers.0."):
                root, rel = self.layer, k[len("mtp.layers.0."):]
            elif k.startswith("mtp.hyper_connection_mixer."):
                root, rel = self.hc_mixer, k[len("mtp.hyper_connection_mixer."):]
            else:
                continue

            parts = rel.split(".")
            mod_path = ".".join(parts[:-1])
            leaf = parts[-2] if len(parts) >= 2 else ""
            t_gpu = t_cpu.to(device=device, dtype=dtype).contiguous()

            is_hc_or_idx = any(x in mod_path for x in ("hyper_connection", "indexer"))
            if parts[-1] == "weight" and not is_hc_or_idx and leaf in safe_w4 and t_gpu.shape[1] % group_size == 0 and t_gpu.shape[0] >= 512:
                qw, sc, zr = quantize_weight_w4a16(t_gpu, group_size=group_size)
                w4_lin = RDNAW4A16Linear(t_gpu.shape[1], t_gpu.shape[0], qw, sc, zr, None, group_size)
                _set_by_path(root, mod_path, w4_lin, is_param=False)
            elif parts[-1] == "weight":
                parent = root
                for p in parts[:-2]:
                    parent = getattr(parent, p)
                mod = getattr(parent, parts[-2])
                if type(mod) is nn.Linear:
                    lin = nn.Linear.__new__(RDNALinear)
                    nn.Module.__init__(lin)
                    lin.in_features, lin.out_features = t_gpu.shape[1], t_gpu.shape[0]
                    lin.weight = nn.Parameter(t_gpu, requires_grad=False)
                    lin.bias = None
                    setattr(parent, parts[-2], lin)
                else:
                    _set_by_path(root, rel, t_gpu, is_param=True)
            else:
                _set_by_path(root, rel, t_gpu, is_param=True)

        # 3. 给 MTP 配一个超快 W4A16 lm_head (仅 0.27 GiB, 0.30 ms/token!)
        qw_lm, s_lm, z_lm = quantize_weight_w4a16(lm_head_w_cpu.to(device=device, dtype=dtype), group_size=group_size)
        self.lm_head_w4 = RDNAW4A16Linear(lm_head_w_cpu.shape[1], lm_head_w_cpu.shape[0], qw_lm, s_lm, z_lm, None, group_size)

        # 4. 挂载融合 Norm / SwiGLU / Router / HyperConn
        self._patch_ops()

        # 5. 预分配 MTP 静态 KV Cache [1, 2, max_seq_len, 256] 和 RoPE 表
        sa = self.layer.self_attn
        n_kv = sa.k_proj.out_features // sa.head_dim
        self.k_cache = torch.zeros((1, n_kv, max_seq_len, sa.head_dim), device=device, dtype=dtype)
        self.v_cache = torch.zeros((1, n_kv, max_seq_len, sa.head_dim), device=device, dtype=dtype)
        self.pos_gpu = torch.zeros(1, device=device, dtype=torch.int64)
        self.seqlen_gpu = torch.zeros(1, device=device, dtype=torch.int64)

        pos_all = torch.arange(max_seq_len, device=device, dtype=torch.long).unsqueeze(0)
        dummy = torch.empty((1, max_seq_len, 1), device=device, dtype=dtype)
        c_all, s_all = self.rotary_emb(dummy, pos_all)
        self.cos_tbl = c_all.squeeze(0).contiguous()
        self.sin_tbl = s_all.squeeze(0).contiguous()
        self.eval()

    def _patch_ops(self):
        for m in (self.layer, self.hc_mixer):
            for sub in m.modules():
                cls = type(sub).__name__
                if cls == "Qwen4MoeTextRMSNorm":
                    gs = getattr(sub, "group_size", None)
                    eps = float(getattr(sub, "eps", 1e-6))
                    eff_gs = gs if gs is not None else sub.weight.shape[0]
                    sub.forward = (lambda mod, gsize, e: lambda x: grouped_rmsnorm(x, mod.weight, gsize, e, 1.0))(sub, eff_gs, eps)
                elif cls == "Qwen4MoeTextTopKRouter":
                    def _mkr(mod):
                        def _rf(hs):
                            h2 = hs.reshape(-1, mod.hidden_dim)
                            logits = rdna_linear(h2, mod.weight)
                            probs = F.softmax(logits, dtype=torch.float32, dim=-1)
                            tv, ti = torch.topk(probs, mod.top_k, dim=-1)
                            if mod.norm_topk_prob:
                                tv = tv / tv.sum(dim=-1, keepdim=True)
                            return logits, tv.to(logits.dtype), ti
                        return _rf
                    sub.forward = _mkr(sub)
                elif cls == "Qwen4MoeTextMLP" and hasattr(sub, "gate_proj") and hasattr(sub, "up_proj"):
                    def _mkm(mod):
                        def _mf(x):
                            gp, up, dp = mod.gate_proj, mod.up_proj, mod.down_proj
                            if hasattr(gp, "qweight"):
                                return dp(fused_swiglu_w4a16(x, gp.qweight, gp.scales, gp.zeros, up.qweight, up.scales, up.zeros, gp.group_size))
                            return dp(fused_swiglu_linear(x, gp.weight, up.weight))
                        return _mf
                    sub.forward = _mkm(sub)
                elif cls == "Qwen4MoeTextGatedResidual" and getattr(sub, "hc_count", 0) == 4:
                    def _mkh(mod):
                        def _hcf(hyper_input):
                            normed = mod.hc_norm(hyper_input)
                            down = F.silu(mod.input_mix_weight_down(normed) * 0.25)
                            mixed = hc_mix_mean(mod.input_mix_weight_up(down), normed, 4)
                            if mod.block_inject_weight is None:
                                return mixed
                            return mixed, hyper_input, mod.block_inject_weight(normed)
                        return _hcf
                    sub.forward = _mkh(sub)

    def _fuse_inputs(self, R_in: torch.Tensor, next_tok_ids: torch.Tensor) -> torch.Tensor:
        # R_in: [1, S, 8192], next_tok_ids: [1, S]
        emb = self.embed_tokens(next_tok_ids)
        e_norm = grouped_rmsnorm(emb, self.pre_fc_norm_emb_w, 2048, self.eps, 1.0)
        e_proj = rdna_linear(e_norm, self.fc_embedding_w)  # [1, S, 2048]

        # 官方规范: pre_fc_norm_hidden 是对 8192 全维做一次全局 RMSNorm (非分组!)
        h_norm = grouped_rmsnorm(R_in, self.pre_fc_norm_hid_w, 8192, self.eps, 1.0)
        h_proj = rdna_linear(h_norm.view(R_in.shape[0], R_in.shape[1], 4, 2048), self.fc_hidden_w)
        return (h_proj + e_proj.unsqueeze(-2)).flatten(-2)

    def _run_layer(self, R_prime: torch.Tensor, start_pos: int, is_decode_1: bool,
                   cos_in=None, sin_in=None) -> torch.Tensor:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb
        S = R_prime.shape[1]
        if cos_in is None:
            cos_in = self.cos_tbl[start_pos : start_pos + S].unsqueeze(0)
            sin_in = self.sin_tbl[start_pos : start_pos + S].unsqueeze(0)

        sa = self.layer.self_attn
        h, hyp, inj_raw = self.layer.attn_hyper_connection(R_prime)
        inp_shape = h.shape[:-1]
        h_shape = (*inp_shape, -1, sa.head_dim)
        q_st, gate = torch.chunk(sa.q_proj(h).view(*inp_shape, -1, sa.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*inp_shape, -1)
        q_st = sa.q_norm(q_st.view(h_shape)).transpose(1, 2)
        k_st = sa.k_norm(sa.k_proj(h).view(h_shape)).transpose(1, 2)
        v_st = sa.v_proj(h).view(h_shape).transpose(1, 2)
        q_st, k_st = apply_rotary_pos_emb(q_st, k_st, cos_in, sin_in)

        if is_decode_1:
            kv_cache_update_at_pos(k_st, v_st, self.k_cache, self.v_cache, self.pos_gpu)
            attn_out = decode_attention_gqa(
                q_st, self.k_cache, self.v_cache,
                seq_len=self.max_seq_len, scale=sa.scaling, seq_lens=self.seqlen_gpu
            )
        else:
            self.k_cache[:, :, start_pos : start_pos + S, :].copy_(k_st)
            self.v_cache[:, :, start_pos : start_pos + S, :].copy_(v_st)
            k_all = self.k_cache[:, :, : start_pos + S, :]
            v_all = self.v_cache[:, :, : start_pos + S, :]
            # S 个新查询对 [0..start_pos+S-1] 做因果 SDPA
            if start_pos == 0:
                attn_out = F.scaled_dot_product_attention(q_st, k_all, v_all, is_causal=True, scale=sa.scaling, enable_gqa=True)
            else:
                q_pos = torch.arange(start_pos, start_pos + S, device=self.device).unsqueeze(1)
                k_pos = torch.arange(0, start_pos + S, device=self.device).unsqueeze(0)
                mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                attn_out = F.scaled_dot_product_attention(q_st, k_all, v_all, attn_mask=mask, scale=sa.scaling, enable_gqa=True)

        attn_out = attn_out.transpose(1, 2).reshape(*inp_shape, -1).contiguous()
        a_out = sa.o_proj(attn_out * torch.sigmoid(gate))
        h_mid = hc_inject_add(hyp, a_out, inj_raw, 4)

        h2, hyp2, inj_raw2 = self.layer.mlp_hyper_connection(h_mid)
        m_out = self.layer.mlp(h2)
        return hc_inject_add(hyp2, m_out, inj_raw2, 4)

    @torch.no_grad()
    def prefill(self, R_seq: torch.Tensor, next_tok_ids: torch.Tensor):
        """R_seq: [1, L, 8192] (pos 0..L-1), next_tok_ids: [1, L] (tokens 1..L) -> 返回 R_mtp_last & 预测的 draft_1"""
        R_prime = self._fuse_inputs(R_seq, next_tok_ids)
        R_out = self._run_layer(R_prime, start_pos=0, is_decode_1=False)
        R_last = R_out[:, -1:, :]
        logits = self.lm_head_w4(self.hc_mixer(R_last))
        draft_tok = logits[:, -1, :].argmax(dim=-1)
        return R_last, draft_tok

    @torch.no_grad()
    def step_1(self, R_in: torch.Tensor, next_tok_id: torch.Tensor, pos_int: int):
        """单步推进 MTP (1 个 token)，返回 (R_out, next_draft_tok)"""
        self.pos_gpu.fill_(pos_int)
        self.seqlen_gpu.fill_(pos_int + 1)
        cos_in = self.cos_tbl[pos_int : pos_int + 1].unsqueeze(0)
        sin_in = self.sin_tbl[pos_int : pos_int + 1].unsqueeze(0)
        R_prime = self._fuse_inputs(R_in, next_tok_id)
        R_out = self._run_layer(R_prime, start_pos=pos_int, is_decode_1=True, cos_in=cos_in, sin_in=sin_in)
        logits = self.lm_head_w4(self.hc_mixer(R_out))
        return R_out, logits[:, -1, :].argmax(dim=-1)


    @torch.no_grad()
    def update_and_draft(self, R_seq: torch.Tensor, tok_ids: torch.Tensor, start_pos: int):
        """批量写入 n_acc+1 个已验证 token 到 MTP KV Cache，仅对最后一个位置算 1 次 W4 lm_head!"""
        S = R_seq.shape[1]
        if S == 1:
            return self.step_1(R_seq, tok_ids, start_pos)
        R_prime = self._fuse_inputs(R_seq, tok_ids)
        R_out = self._run_layer(R_prime, start_pos=start_pos, is_decode_1=False)
        R_last = R_out[:, -1:, :]
        logits = self.lm_head_w4(self.hc_mixer(R_last))
        return R_last, logits[:, -1, :].argmax(dim=-1)

def load_qwen4_mtp_head(model_path: str, base_config, embed_tokens: nn.Embedding,
                        max_seq_len: int = 4096, group_size: int = 128,
                        dtype: torch.dtype = torch.bfloat16, device: str = "cuda:0") -> Qwen4MTPHead:
    from safetensors import safe_open
    t0 = time.perf_counter()
    st_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    mtp_w = {}
    lm_head_cpu = None
    for fp in st_files:
        with safe_open(fp, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("mtp."):
                    mtp_w[k] = f.get_tensor(k)
                elif k == "lm_head.weight":
                    lm_head_cpu = f.get_tensor(k)
    assert len(mtp_w) >= 30 and lm_head_cpu is not None, f"Missing MTP ({len(mtp_w)}) or lm_head weights"
    head = Qwen4MTPHead(base_config, embed_tokens, lm_head_cpu, mtp_w,
                        max_seq_len=max_seq_len, group_size=group_size, dtype=dtype, device=device)
    del mtp_w, lm_head_cpu
    torch.cuda.empty_cache()
    print(f"[hip-rdna MTP] 原生 Qwen4 MTP 草稿头加载完成 ({time.perf_counter()-t0:.1f}s) | GPU0 VRAM: {torch.cuda.memory_allocated(0)/(1024**3):.2f} GiB")
    return head
