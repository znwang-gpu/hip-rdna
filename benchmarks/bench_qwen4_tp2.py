"""
双 RX 7900 XTX (GPU1 挂南桥 PCIe 3.0 x4!) TP=2 跑 Qwen4-35B-A3B 极速实测！
- 双卡各自录制 38 层超级 HIP Graph (内嵌 76 次 10us 南桥零拷贝 AllReduce + 本地 argmax)
- 全程单进程零多线程、零 248K logits 跨卡传输、显存每卡仅 ~10-11 GiB!
"""
import argparse
import re
import time
import torch
import torch.nn.functional as F
import hip_rdna
from hip_rdna.deltanet import hc_inject_add
from transformers import AutoTokenizer
from transformers import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

_cands = [v for k, v in vars(q4m).items() if "Cache" in k and isinstance(v, type) and k != "Cache"]
Qwen4MoeDynamicCache = _cands[0] if _cands else DynamicCache
print(f"[hip-rdna TP=2] Using cache class: {Qwen4MoeDynamicCache.__name__}")


class Qwen4TP2Runner:
    def __init__(self, m0, m1, comm: hip_rdna.PCIeAllReduce2GPU, max_seq_len: int = 4096, dtype=torch.bfloat16):
        self.models = [m0, m1]
        self.comm = comm
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.vocab_half = m0.lm_head.out_features

        self.pos_gpu = [torch.zeros(1, device=f"cuda:{r}", dtype=torch.int64) for r in (0, 1)]
        self.seqlen_gpu = [torch.zeros(1, device=f"cuda:{r}", dtype=torch.int64) for r in (0, 1)]
        self.qsa_kv = [{}, {}]
        self.cos_tbl, self.sin_tbl = [], []

        for r in (0, 1):
            dev = f"cuda:{r}"
            mr = self.models[r]
            for idx, lyr in enumerate(mr.model.layers):
                if lyr.layer_type != "linear_attention":
                    sa = lyr.self_attn
                    n_kv = sa.k_proj.out_features // sa.head_dim  # 1 head per GPU!
                    self.qsa_kv[r][idx] = {
                        "k": torch.zeros((1, n_kv, max_seq_len, sa.head_dim), device=dev, dtype=dtype),
                        "v": torch.zeros((1, n_kv, max_seq_len, sa.head_dim), device=dev, dtype=dtype),
                    }
            pos_all = torch.arange(max_seq_len, device=dev, dtype=torch.long).unsqueeze(0)
            dummy = torch.empty((1, max_seq_len, 1), device=dev, dtype=dtype)
            c_all, s_all = mr.model.rotary_emb(dummy, pos_all)
            self.cos_tbl.append(c_all.squeeze(0).contiguous())
            self.sin_tbl.append(s_all.squeeze(0).contiguous())

    def _attn_local(self, r: int, idx: int, h, pos_emb, cache, is_decode: bool):
        lyr = self.models[r].model.layers[idx]
        if lyr.layer_type == "linear_attention":
            return lyr.linear_attn(h, cache=cache, attention_mask=None)
        sa = lyr.self_attn
        kv = self.qsa_kv[r][idx]
        if not is_decode:
            # Prefill: 标准 QSA (预算内全量因果 SDPA，同步写入静态 KV 池)
            inp_shape = h.shape[:-1]
            h_shape = (*inp_shape, -1, sa.head_dim)
            q_st, gate = torch.chunk(sa.q_proj(h).view(*inp_shape, -1, sa.head_dim * 2), 2, dim=-1)
            gate = gate.reshape(*inp_shape, -1)
            q_st = sa.q_norm(q_st.view(h_shape)).transpose(1, 2)
            k_st = sa.k_norm(sa.k_proj(h).view(h_shape)).transpose(1, 2)
            v_st = sa.v_proj(h).view(h_shape).transpose(1, 2)
            q_st, k_st = apply_rotary_pos_emb(q_st, k_st, pos_emb[0], pos_emb[1])
            s_p = k_st.shape[2]
            kv["k"][:, :, :s_p, :].copy_(k_st)
            kv["v"][:, :, :s_p, :].copy_(v_st)
            attn_out = F.scaled_dot_product_attention(q_st, k_st, v_st, is_causal=True, scale=sa.scaling, enable_gqa=True)
            attn_out = attn_out.transpose(1, 2).reshape(*inp_shape, -1).contiguous()
            return sa.o_proj(attn_out * torch.sigmoid(gate))

        # Decode (全在 HIP Graph 内!)
        inp_shape = h.shape[:-1]
        h_shape = (*inp_shape, -1, sa.head_dim)
        q_st, gate = torch.chunk(sa.q_proj(h).view(*inp_shape, -1, sa.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*inp_shape, -1)
        q_st = sa.q_norm(q_st.view(h_shape)).transpose(1, 2)
        k_st = sa.k_norm(sa.k_proj(h).view(h_shape)).transpose(1, 2)
        v_st = sa.v_proj(h).view(h_shape).transpose(1, 2)
        q_st, k_st = apply_rotary_pos_emb(q_st, k_st, pos_emb[0], pos_emb[1])
        hip_rdna.attention.kv_cache_update_at_pos(k_st, v_st, kv["k"], kv["v"], self.pos_gpu[r])
        attn_out = hip_rdna.decode_attention_gqa(
            q_st, kv["k"], kv["v"], seq_len=self.max_seq_len, scale=sa.scaling, seq_lens=self.seqlen_gpu[r]
        )
        attn_out = attn_out.transpose(1, 2).reshape(*inp_shape, -1).contiguous()
        return sa.o_proj(attn_out * torch.sigmoid(gate))

    def _prefill_tp2(self, input_ids_0: torch.Tensor):
        """单线程逐层同步 Prefill（零多线程竞态，自动用大包回退规约）"""
        S = input_ids_0.shape[1]
        ids = [input_ids_0, input_ids_0.to("cuda:1")]
        caches = [
            Qwen4MoeDynamicCache(config=self.models[0].config),
            Qwen4MoeDynamicCache(config=self.models[1].config),
        ]
        pos_embs = [
            (self.cos_tbl[r][:S].unsqueeze(0), self.sin_tbl[r][:S].unsqueeze(0))
            for r in (0, 1)
        ]
        hs = [self.models[r].model.embed_tokens(ids[r]).repeat(1, 1, 4) for r in (0, 1)]

        for idx in range(len(self.models[0].model.layers)):
            # 1. Layer 1 PLE (仅在 GPU0 上查 CPU PLE，再拷小激活给 GPU1，省掉重复查表)
            if self.models[0].model.layers[idx].ple is not None:
                ple_out0 = self.models[0].model.layers[idx].ple(hs[0], ids[0], caches[0])
                hs[0] = hs[0] + ple_out0
                # 同步 Layer 1 的 ple conv_state 到 cache1 无需重复查表，直接把 ple_out0 传给 GPU1!
                hs[1] = hs[1] + ple_out0.to("cuda:1")

            # 2. Attn / GatedDeltaNet + AllReduce
            hyps, injs, attn_outs = [], [], []
            for r in (0, 1):
                lyr = self.models[r].model.layers[idx]
                h_in, hyp, inj_raw = lyr.attn_hyper_connection(hs[r])
                hyps.append(hyp); injs.append(inj_raw)
                attn_outs.append(self._attn_local(r, idx, h_in, pos_embs[r], caches[r], is_decode=False))
            self.comm.all_reduce_pair(attn_outs[0], attn_outs[1])
            for r in (0, 1):
                hs[r] = hc_inject_add(hyps[r], attn_outs[r], injs[r], 4)

            # 3. Sparse MoE + SharedExpert + AllReduce
            hyps, injs, mlp_outs = [], [], []
            for r in (0, 1):
                lyr = self.models[r].model.layers[idx]
                h_in, hyp, inj_raw = lyr.mlp_hyper_connection(hs[r])
                hyps.append(hyp); injs.append(inj_raw)
                mlp_outs.append(lyr.mlp(h_in))
            self.comm.all_reduce_pair(mlp_outs[0], mlp_outs[1])
            for r in (0, 1):
                hs[r] = hc_inject_add(hyps[r], mlp_outs[r], injs[r], 4)

        # Mixer + TP=2 Column-Parallel lm_head + Local Argmax
        best_v, best_i = [], []
        for r in (0, 1):
            m_out = self.models[r].model.hyper_connection_mixer(hs[r][:, -1:, :])
            logits_r = self.models[r].lm_head(m_out)
            v, i = logits_r[:, -1, :].max(dim=-1)
            best_v.append(v.item()); best_i.append(i.item())

        # 将全部 30 层 DeltaNet recurrent_state 原地转为 FP32 contiguous，准备录双卡 HIP Graph
        for r in (0, 1):
            for lyr in self.models[r].model.layers:
                if lyr.layer_type == "linear_attention":
                    li = lyr.linear_attn.layer_idx
                    st = caches[r].get_recurrent_state(li, state_idx=0)
                    if st is not None and (st.dtype != torch.float32 or not st.is_contiguous()):
                        caches[r].update_recurrent_state(st.to(torch.float32).contiguous(), li, state_idx=0)

        next_id = best_i[0] if best_v[0] >= best_v[1] else (best_i[1] + self.vocab_half)
        return next_id, caches

    def _record_rank_tail_graph(self, r: int, start_layer: int, end_layer: int, static_h, static_cos, static_sin, cache, do_lm_head: bool):
        """单卡侧录制连续层的 HIP Graph (内嵌 comm.all_reduce_rank)"""
        mr = self.models[r]
        pos_emb = (static_cos, static_sin)
        h = static_h
        for idx in range(start_layer, end_layer):
            lyr = mr.model.layers[idx]
            h_in, hyp, inj_raw = lyr.attn_hyper_connection(h)
            a_out = self._attn_local(r, idx, h_in, pos_emb, cache, is_decode=True)
            self.comm.all_reduce_rank(r, a_out, a_out)
            h = hc_inject_add(hyp, a_out, inj_raw, 4)

            h_in, hyp, inj_raw = lyr.mlp_hyper_connection(h)
            m_out = lyr.mlp(h_in)
            self.comm.all_reduce_rank(r, m_out, m_out)
            h = hc_inject_add(hyp, m_out, inj_raw, 4)

        if not do_lm_head:
            return h, None, None
        h_mix = mr.model.hyper_connection_mixer(h)
        logits_r = mr.lm_head(h_mix)
        max_v, max_i = logits_r[:, -1, :].max(dim=-1)
        return h, max_v, max_i

    @torch.no_grad()
    def generate_tp2(self, input_ids: torch.Tensor, max_new_tokens: int = 1536, eos_id: int = 151645):
        t_pre0 = time.perf_counter()
        cur_len = input_ids.shape[1]
        next_id, caches = self._prefill_tp2(input_ids)
        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        ttft = time.perf_counter() - t_pre0
        generated = [next_id]

        # 准备双卡静态输入输出缓冲
        st_h0 = [torch.empty((1, 1, 8192), device=f"cuda:{r}", dtype=self.dtype) for r in (0, 1)]
        st_h1 = [torch.empty((1, 1, 8192), device=f"cuda:{r}", dtype=self.dtype) for r in (0, 1)]
        st_cos = [torch.empty((1, 1, self.cos_tbl[r].shape[-1]), device=f"cuda:{r}", dtype=self.dtype) for r in (0, 1)]
        st_sin = [torch.empty((1, 1, self.sin_tbl[r].shape[-1]), device=f"cuda:{r}", dtype=self.dtype) for r in (0, 1)]

        # 分别在 GPU0 和 GPU1 上录制:
        #   - g_l0[r]  : Layer 0 (含 2 次 AllReduce)
        #   - g_l1_to_end[r]: Layer 1 后半(PLE之后) + Layers 2..39 (共 39 整层 + 78 次 10us AllReduce + lm_head + argmax!)
        streams = [torch.cuda.Stream(device=0), torch.cuda.Stream(device=1)]
        g_l0 = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        g_rest = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        out_l0 = [None, None]
        out_max_v = [None, None]
        out_max_i = [None, None]

        for r in (0, 1):
            with torch.cuda.device(r):
                with torch.cuda.graph(g_l0[r], stream=streams[r]):
                    out_l0[r], _, _ = self._record_rank_tail_graph(r, 0, 1, st_h0[r], st_cos[r], st_sin[r], caches[r], False)
                with torch.cuda.graph(g_rest[r], stream=streams[r]):
                    _, out_max_v[r], out_max_i[r] = self._record_rank_tail_graph(r, 1, 40, st_h1[r], st_cos[r], st_sin[r], caches[r], True)

        torch.cuda.synchronize(0); torch.cuda.synchronize(1)

        # 极速双卡 Decode 主循环!
        t_dec0 = time.perf_counter()
        n_dec = 0
        tok_buf = [torch.empty((1, 1), device=f"cuda:{r}", dtype=torch.long) for r in (0, 1)]
        for _ in range(max_new_tokens - 1):
            if generated[-1] == eos_id:
                break
            for r in (0, 1):
                self.pos_gpu[r].fill_(cur_len)
                self.seqlen_gpu[r].fill_(cur_len + 1)
                st_cos[r].copy_(self.cos_tbl[r][cur_len : cur_len + 1].unsqueeze(0))
                st_sin[r].copy_(self.sin_tbl[r][cur_len : cur_len + 1].unsqueeze(0))
                tok_buf[r].fill_(next_id)
                emb = self.models[r].model.embed_tokens(tok_buf[r])
                st_h0[r].copy_(emb.repeat(1, 1, 4))

            # 1. 并行跑 Layer 0 (双卡硬件同步!)
            with torch.cuda.device(0): g_l0[0].replay()
            with torch.cuda.device(1): g_l0[1].replay()

            # 2. Layer 1 CPU PLE 查表 (仅 GPU0 查一次 4KB，再发给 GPU1)
            with torch.cuda.device(0):
                ple_out0 = self.models[0].model.layers[1].ple(out_l0[0], tok_buf[0], caches[0])
                st_h1[0].copy_(out_l0[0] + ple_out0)
            with torch.cuda.device(1):
                st_h1[1].copy_(out_l0[1] + ple_out0.to("cuda:1"))

            # 3. 并行跑剩余全部 39 层 (78 次 10us 南桥 AllReduce + lm_head + argmax!)
            with torch.cuda.device(0): g_rest[0].replay()
            with torch.cuda.device(1): g_rest[1].replay()

            v0, i0 = out_max_v[0].item(), out_max_i[0].item()
            v1, i1 = out_max_v[1].item(), out_max_i[1].item()
            next_id = i0 if v0 >= v1 else (i1 + self.vocab_half)
            generated.append(next_id)
            cur_len += 1
            n_dec += 1

        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        dt_dec = time.perf_counter() - t_dec0
        return generated, ttft, n_dec, dt_dec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/home/mytritontest/model/Qwen4-35B/")
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument("--quant-attn", action="store_true", help="将 DeltaNet/QSA/Shared 大投影层也量化为 W4A16")
    args = p.parse_args()

    comm = hip_rdna.PCIeAllReduce2GPU(max_bytes=65536)
    assert comm.enabled, "PCIeAllReduce2GPU self-test failed!"

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    eos_id = tok.eos_token_id
    m0, m1 = hip_rdna.load_qwen4_w4a16_tp2(args.model, group_size=128, dtype=torch.bfloat16, quant_attn=args.quant_attn)
    runner = Qwen4TP2Runner(m0, m1, comm, max_seq_len=4096, dtype=torch.bfloat16)

    try:
        # 1. Sanity Check
        m_chk = [{"role": "user", "content": "What is 2 + 2? Answer in one short sentence."}]
        p_chk = tok.apply_chat_template(m_chk, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids_chk = tok(p_chk, return_tensors="pt")["input_ids"].to("cuda:0")
        gen_chk, _, _, _ = runner.generate_tp2(ids_chk, max_new_tokens=32, eos_id=eos_id)
        print("\n[TP=2 Sanity Check]:", tok.decode(gen_chk, skip_special_tokens=True))

        # 2. 鹈鹕骑自行车 SVG 双卡 TP=2 极速实测!
        m_pel = [{"role": "user", "content": "Generate a clean, concise SVG illustration of a pelican riding a bicycle. Keep it under 1500 tokens and output only the SVG code."}]
        p_pel = tok.apply_chat_template(m_pel, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids_pel = tok(p_pel, return_tensors="pt")["input_ids"].to("cuda:0")
        gen_ids, ttft, n_dec, dt_dec = runner.generate_tp2(ids_pel, max_new_tokens=args.max_new_tokens, eos_id=eos_id)

        tps = n_dec / dt_dec
        ms_tok = (dt_dec / n_dec) * 1000.0
        v0 = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        v1 = torch.cuda.max_memory_allocated(1) / (1024 ** 3)
        print("\n" + "=" * 82)
        print(f"[Dual 7900 XTX TP=2 (Southbridge PCIe 3.0 x4!) | quant_attn={args.quant_attn}]")
        print(f"TTFT           : {ttft:.2f} s")
        print(f"Pure Decode    : {n_dec} tokens in {dt_dec:.2f} s => {tps:.2f} tok/s ({ms_tok:.2f} ms/tok)")
        print(f"Peak VRAM      : GPU0={v0:.2f} GiB | GPU1={v1:.2f} GiB")
        print("=" * 82)

        text = tok.decode(gen_ids, skip_special_tokens=True)
        m = re.search(r"<svg[\s\S]*?</svg>", text)
        if m:
            with open("pelican_qwen4_tp2.svg", "w") as f:
                f.write(m.group(0))
            print(f"✅ TP=2 完整 SVG 生成成功 -> pelican_qwen4_tp2.svg ({len(m.group(0))} chars)")
        else:
            print("⚠️ 前 400 字符:\n", text[:400])
    finally:
        comm.close()


if __name__ == "__main__":
    main()
