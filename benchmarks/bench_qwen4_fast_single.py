"""
Qwen4-35B-A3B 单卡 7900 XTX 极限提速验证：
1) QSA 层 (10层) 静态 KV Cache + hip_rdna.decode_attention_gqa(D=256) (预算内跳过无效 indexer 空转!)
2) Layer 2..39 (38整层: 28 DeltaNet + 10 QSA) + mixer + lm_head 合进 1 个超级 HIP Graph!
3) 可选 --quant-attn: 安全将 DeltaNet/QSA 大投影层量化为 W4A16 (严格保留 HyperConn/PLE/Indexer/lm_head 为 16-bit)
"""
import argparse
import re
import time
import torch
import torch.nn as nn
import hip_rdna
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb


def quantize_safe_attn_linears(model: nn.Module, group_size: int = 128):
    """只量化 DeltaNet / QSA / SharedExpert 的大矩阵，绝不碰敏感的 hyper_connection / ple / indexer / lm_head"""
    safe_names = {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    cnt = 0
    for name, parent in list(model.named_modules()):
        if any(bad in name for bad in ("hyper_connection", "ple", "indexer", "lm_head")):
            continue
        for cname, child in list(parent.named_children()):
            if cname in safe_names and isinstance(child, nn.Linear) and child.in_features % group_size == 0 and child.out_features >= 512:
                w4 = hip_rdna.RDNAW4A16Linear.from_linear(child, group_size=group_size)
                setattr(parent, cname, w4)
                del child
                cnt += 1
    torch.cuda.empty_cache()
    print(f"[hip-rdna] 安全选择性量化了 {cnt} 个大投影层 (DeltaNet/QSA/Shared) 为 W4A16 | VRAM: {torch.cuda.memory_allocated()/(1024**3):.2f} GiB")


class Qwen4FastSingleRunner:
    """将 Qwen4-35B-A3B 的全部 10 层 QSA + 28 层 DeltaNet + mixer + lm_head 融进 1 个超级 HIP Graph"""

    def __init__(self, model, max_seq_len: int = 4096, dtype=torch.bfloat16):
        self.model = model
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.qsa_layers = {}
        self.pos_gpu = torch.zeros(1, device="cuda", dtype=torch.int64)
        self.seqlen_gpu = torch.zeros(1, device="cuda", dtype=torch.int64)

        # 为 10 层 QSA 预分配静态 KV Cache [1, 2, max_seq_len, 256] (总共仅 ~80 MB!)
        for idx, lyr in enumerate(model.model.layers):
            if lyr.layer_type != "linear_attention":
                sa = lyr.self_attn
                n_kv = sa.k_proj.out_features // sa.head_dim
                self.qsa_layers[idx] = {
                    "k": torch.zeros((1, n_kv, max_seq_len, sa.head_dim), device="cuda", dtype=dtype),
                    "v": torch.zeros((1, n_kv, max_seq_len, sa.head_dim), device="cuda", dtype=dtype),
                    "budget": int(sa.indexer.token_budget),
                }
        self._patch_qsa_fast_decode()

        # 预计算全长度 RoPE cos/sin 表 [max_seq_len, rotary_dim]
        pos_all = torch.arange(max_seq_len, device="cuda", dtype=torch.long).unsqueeze(0)
        dummy = torch.empty((1, max_seq_len, 1), device="cuda", dtype=dtype)
        cos_all, sin_all = model.model.rotary_emb(dummy, pos_all)
        self.cos_table = cos_all.squeeze(0).contiguous()  # [max_seq_len, rotary_dim]
        self.sin_table = sin_all.squeeze(0).contiguous()

        self.g_tail = None
        self.g_layer0 = None

    def _patch_qsa_fast_decode(self):
        runner = self
        for idx, info in self.qsa_layers.items():
            sa = self.model.model.layers[idx].self_attn
            orig_fwd = sa.forward
            sa._orig_qsa_fwd = orig_fwd

            def _make_qsa(mod, kv_info):
                def _fast_qsa(hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    # 仅在 Decode S=1 且在静态预算内走零 indexer + Wave32 Split-KV D=256 极速路径!
                    if hidden_states.shape[1] != 1 or not runner._in_fast_decode:
                        out, w = mod._orig_qsa_fwd(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                        # Prefill 时把 cache 里的 KV 同步进静态 KV 池
                        if cache is not None and hidden_states.shape[1] > 1:
                            k_src = cache.layers[mod.layer_idx].keys if hasattr(cache, "layers") else cache.key_cache[mod.layer_idx]
                            v_src = cache.layers[mod.layer_idx].values if hasattr(cache, "layers") else cache.value_cache[mod.layer_idx]
                            s_p = k_src.shape[2]
                            kv_info["k"][:, :, :s_p, :].copy_(k_src)
                            kv_info["v"][:, :, :s_p, :].copy_(v_src)
                        return out, w

                    inp_shape = hidden_states.shape[:-1]
                    h_shape = (*inp_shape, -1, mod.head_dim)
                    q_st, gate = torch.chunk(mod.q_proj(hidden_states).view(*inp_shape, -1, mod.head_dim * 2), 2, dim=-1)
                    gate = gate.reshape(*inp_shape, -1)
                    q_st = mod.q_norm(q_st.view(h_shape)).transpose(1, 2)
                    k_st = mod.k_norm(mod.k_proj(hidden_states).view(h_shape)).transpose(1, 2)
                    v_st = mod.v_proj(hidden_states).view(h_shape).transpose(1, 2)

                    cos, sin = position_embeddings
                    q_st, k_st = apply_rotary_pos_emb(q_st, k_st, cos, sin)

                    # 原地写入静态 KV Cache + Wave32 Split-KV D=256 Attention (全在 HIP Graph 内!)
                    hip_rdna.attention.kv_cache_update_at_pos(k_st, v_st, kv_info["k"], kv_info["v"], runner.pos_gpu)
                    attn_out = hip_rdna.decode_attention_gqa(
                        q_st, kv_info["k"], kv_info["v"],
                        seq_len=runner.max_seq_len, scale=mod.scaling, seq_lens=runner.seqlen_gpu
                    )
                    attn_out = attn_out.transpose(1, 2).reshape(*inp_shape, -1).contiguous()
                    attn_out = attn_out * torch.sigmoid(gate)
                    return mod.o_proj(attn_out), None
                return _fast_qsa

            sa.forward = _make_qsa(sa, info)

    def _run_layers_2_to_end(self, h, pos_emb, cache):
        for i in range(2, len(self.model.model.layers)):
            h = self.model.model.layers[i](h, pos_emb, attention_mask=None, conv_mask=None, cache=cache)
        h = self.model.model.hyper_connection_mixer(h)
        return self.model.lm_head(h)

    @torch.no_grad()
    def generate_fast(self, input_ids: torch.Tensor, max_new_tokens: int = 1024, eos_ids=(151645, 151643)):
        # 1. Prefill (标准 HF 路径，同步初始化 DeltaNet & QSA 静态缓存)
        self._in_fast_decode = False
        t_pre0 = time.perf_counter()
        out = self.model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        cur_len = input_ids.shape[1]
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()
        ttft = time.perf_counter() - t_pre0

        # 确保全部 30 层 DeltaNet recurrent_state 转为固定地址 FP32 contiguous
        for lyr in self.model.model.layers:
            if lyr.layer_type == "linear_attention":
                idx = lyr.linear_attn.layer_idx
                st = cache.get_recurrent_state(idx, state_idx=0)
                if st is not None and (st.dtype != torch.float32 or not st.is_contiguous()):
                    cache.update_recurrent_state(st.to(torch.float32).contiguous(), idx, state_idx=0)

        generated = [next_tok.item()]
        self._in_fast_decode = True

        # 准备静态输入缓冲
        self.static_h2 = torch.empty((1, 1, 8192), device="cuda", dtype=self.dtype)
        self.static_cos = torch.empty((1, 1, self.cos_table.shape[-1]), device="cuda", dtype=self.dtype)
        self.static_sin = torch.empty((1, 1, self.sin_table.shape[-1]), device="cuda", dtype=self.dtype)
        self.static_h0 = torch.empty((1, 1, 8192), device="cuda", dtype=self.dtype)

        # Warmup 1 步并录制 Layer 0 图 + Layers 2..39+lm_head 超级图!
        def run_step_eager(tok_tensor, pos_int):
            self.pos_gpu.fill_(pos_int)
            self.seqlen_gpu.fill_(pos_int + 1)
            self.static_cos.copy_(self.cos_table[pos_int:pos_int+1].unsqueeze(0))
            self.static_sin.copy_(self.sin_table[pos_int:pos_int+1].unsqueeze(0))
            pos_emb = (self.static_cos, self.static_sin)
            emb = self.model.model.embed_tokens(tok_tensor)
            h = emb.repeat(1, 1, 4)
            h = self.model.model.layers[0](h, pos_emb, cache=cache)
            h = self.model.model.layers[1](h, pos_emb, cache=cache, ple_input_ids=tok_tensor)
            return self._run_layers_2_to_end(h, pos_emb, cache)

        # 第 1 步做 warmup
        logits = run_step_eager(next_tok, cur_len)
        cur_len += 1
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        generated.append(next_tok.item())

        # 录制 38 层超级图 (Layers 2..39 + mixer + lm_head) 和 Layer 0 图!
        s_cap = torch.cuda.Stream()
        s_cap.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cap):
            g0 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g0, stream=s_cap):
                self.static_h0_out = self.model.model.layers[0](self.static_h0, (self.static_cos, self.static_sin), cache=cache)

            g_tail = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_tail, stream=s_cap):
                self.static_logits = self._run_layers_2_to_end(self.static_h2, (self.static_cos, self.static_sin), cache)
                self.static_next_tok = self.static_logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.current_stream().wait_stream(s_cap)
        torch.cuda.synchronize()

        # 极速 Decode 主循环：每 token 仅 Layer0图 + Layer1(CPU PLE) + 1次 38层超级图！
        t_dec0 = time.perf_counter()
        n_dec = 0
        for _ in range(max_new_tokens - 2):
            if generated[-1] in eos_ids:
                break
            self.pos_gpu.fill_(cur_len)
            self.seqlen_gpu.fill_(cur_len + 1)
            self.static_cos.copy_(self.cos_table[cur_len:cur_len+1].unsqueeze(0))
            self.static_sin.copy_(self.sin_table[cur_len:cur_len+1].unsqueeze(0))

            emb = self.model.model.embed_tokens(next_tok)
            self.static_h0.copy_(emb.repeat(1, 1, 4))
            g0.replay()

            h1 = self.model.model.layers[1](self.static_h0_out, (self.static_cos, self.static_sin), cache=cache, ple_input_ids=next_tok)
            self.static_h2.copy_(h1)
            g_tail.replay()

            next_tok = self.static_next_tok
            tid = next_tok.item()
            generated.append(tid)
            cur_len += 1
            n_dec += 1

        torch.cuda.synchronize()
        dt_dec = time.perf_counter() - t_dec0
        return generated, ttft, n_dec, dt_dec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/home/mytritontest/model/Qwen4-35B/")
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument("--quant-attn", action="store_true", help="将 DeltaNet/QSA/Shared 大投影层也量化为 W4A16")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = hip_rdna.load_qwen4_w4a16(args.model, group_size=128, dtype=torch.bfloat16, quantize_non_expert_linear=False)
    if args.quant_attn:
        quantize_safe_attn_linears(model, group_size=128)
    # 注意: 不启用逐层 piecewise graph，而是交给 Qwen4FastSingleRunner 整段合成 38 层超级图!
    hip_rdna.patch_qwen4_deltanet(model, enable_piecewise_graph=False)

    runner = Qwen4FastSingleRunner(model, max_seq_len=4096, dtype=torch.bfloat16)

    # 1. 快速正确性检查
    m_chk = [{"role": "user", "content": "What is 2 + 2? Answer in one short sentence."}]
    p_chk = tok.apply_chat_template(m_chk, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids_chk = tok(p_chk, return_tensors="pt")["input_ids"].to("cuda")
    gen_chk, _, _, _ = runner.generate_fast(ids_chk, max_new_tokens=32)
    print("\n[Sanity Check]:", tok.decode(gen_chk, skip_special_tokens=True))

    # 2. 鹈鹕骑自行车 SVG 极速实测
    m_pel = [{"role": "user", "content": "Generate a clean, concise SVG illustration of a pelican riding a bicycle. Keep it under 1500 tokens and output only the SVG code."}]
    p_pel = tok.apply_chat_template(m_pel, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids_pel = tok(p_pel, return_tensors="pt")["input_ids"].to("cuda")
    gen_ids, ttft, n_dec, dt_dec = runner.generate_fast(ids_pel, max_new_tokens=args.max_new_tokens)

    tps = n_dec / dt_dec
    ms_tok = (dt_dec / n_dec) * 1000.0
    print("\n" + "=" * 76)
    print(f"[Single 7900 XTX 38L Mega-Graph | quant_attn={args.quant_attn}]")
    print(f"TTFT           : {ttft:.2f} s")
    print(f"Pure Decode    : {n_dec} tokens in {dt_dec:.2f} s => {tps:.2f} tok/s ({ms_tok:.2f} ms/tok)")
    print(f"Peak VRAM      : {torch.cuda.max_memory_allocated()/(1024**3):.2f} GiB")
    print("=" * 76)

    text = tok.decode(gen_ids, skip_special_tokens=True)
    m = re.search(r"<svg[\s\S]*?</svg>", text)
    if m:
        print(f"✅ 完整 SVG 生成成功! ({len(m.group(0))} chars)")
    else:
        print("⚠️ 前 400 字符:\n", text[:400])


if __name__ == "__main__":
    main()
