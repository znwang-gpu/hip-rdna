"""
双 RX 7900 XTX (含南桥 PCIe 3.0 x4 副卡) TP=2 + 原生 Qwen4 MTP 投机解码 (极速融合版)!
- 单遍融合 gated_delta_rule_verify + causal_conv1d_verify (砍掉 240 次启动 + 180MB 冗余状态流量)
- MTP S=1..M_ver 全套 HIP Graph 录制 (消灭 80% 步数上的 Eager Python)
- 零拷贝 PCIe 广播 ple_cat (替代 300us .to("cuda:1"))
"""
import argparse
import re
import time
import torch
import torch.nn.functional as F
import hip_rdna
from hip_rdna.deltanet import hc_inject_add
from hip_rdna.mtp import load_qwen4_mtp_head
from transformers import AutoTokenizer, DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb


class Qwen4TP2MTPRunner:
    def __init__(self, m0, m1, mtp_head, comm: hip_rdna.PCIeAllReduce2GPU,
                 draft_k: int = 2, max_seq_len: int = 4096, dtype=torch.bfloat16):
        self.models = [m0, m1]
        self.mtp = mtp_head
        self.comm = comm
        self.draft_k = draft_k
        self.M_ver = draft_k + 1
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.vocab_half = m0.lm_head.out_features

        self.pos_steps = [[torch.zeros(1, device=f"cuda:{r}", dtype=torch.int64) for _ in range(self.M_ver)] for r in (0, 1)]
        self.seqlen_steps = [[torch.zeros(1, device=f"cuda:{r}", dtype=torch.int64) for _ in range(self.M_ver)] for r in (0, 1)]
        self.qsa_kv = [{}, {}]
        self.cos_tbl, self.sin_tbl = [], []
        self.gdn_layer_ids = []

        for r in (0, 1):
            dev = f"cuda:{r}"
            mr = self.models[r]
            for idx, lyr in enumerate(mr.model.layers):
                if lyr.layer_type != "linear_attention":
                    sa = lyr.self_attn
                    n_kv = sa.k_proj.out_features // sa.head_dim
                    self.qsa_kv[r][idx] = {
                        "k": torch.zeros((1, n_kv, max_seq_len, sa.head_dim), device=dev, dtype=dtype),
                        "v": torch.zeros((1, n_kv, max_seq_len, sa.head_dim), device=dev, dtype=dtype),
                    }
                elif r == 0:
                    self.gdn_layer_ids.append(idx)
            pos_all = torch.arange(max_seq_len, device=dev, dtype=torch.long).unsqueeze(0)
            dummy = torch.empty((1, max_seq_len, 1), device=dev, dtype=dtype)
            c_all, s_all = mr.model.rotary_emb(dummy, pos_all)
            self.cos_tbl.append(c_all.squeeze(0).contiguous())
            self.sin_tbl.append(s_all.squeeze(0).contiguous())

        # 连续 5D/4D 快照张量 [draft_k, 1, ...] 直接喂给单遍 verify 内核!
        self.rec_bak = [{}, {}]
        self.conv_bak = [{}, {}]
        for r in (0, 1):
            dev = f"cuda:{r}"
            for idx in self.gdn_layer_ids:
                la = self.models[r].model.layers[idx].linear_attn
                self.rec_bak[r][idx] = torch.empty((draft_k, 1, la.num_v_heads, la.head_k_dim, la.head_v_dim), device=dev, dtype=torch.float32)
                self.conv_bak[r][idx] = torch.empty((draft_k, 1, la.conv_dim, la.conv_kernel_size), device=dev, dtype=dtype)

        # 为 MTP 的所有可能接受长度 S in 1..M_ver 分别录制 HIP Graph (彻底消灭 Eager Python!)
        self.mtp_stream = torch.cuda.Stream(device=0)
        self.mtp_graphs = {}
        self.mtp_pos_arr = [torch.zeros(1, device="cuda:0", dtype=torch.int64) for _ in range(self.M_ver)]
        self.mtp_seq_arr = [torch.zeros(1, device="cuda:0", dtype=torch.int64) for _ in range(self.M_ver)]
        for S in range(1, self.M_ver + 1):
            st_R = torch.empty((1, S, 8192), device="cuda:0", dtype=dtype)
            st_tok = torch.empty((1, S), device="cuda:0", dtype=torch.long)
            st_cos = torch.empty((1, S, self.mtp.cos_tbl.shape[-1]), device="cuda:0", dtype=dtype)
            st_sin = torch.empty((1, S, self.mtp.sin_tbl.shape[-1]), device="cuda:0", dtype=dtype)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.device(0):
                with torch.cuda.graph(g, stream=self.mtp_stream):
                    R_out = self._record_mtp_s(S, st_R, st_tok, st_cos, st_sin)
                    R_last = R_out[:, -1:, :]
                    logits_m = self.mtp.lm_head_w4(self.mtp.hc_mixer(R_last))
                    out_tok = logits_m[:, -1, :].argmax(dim=-1)
            self.mtp_graphs[S] = (g, st_R, st_tok, st_cos, st_sin, R_last, out_tok)
        torch.cuda.synchronize(0)

    def _record_mtp_s(self, S: int, st_R, st_tok, st_cos, st_sin):
        R_prime = self.mtp._fuse_inputs(st_R, st_tok)
        sa = self.mtp.layer.self_attn
        h, hyp, inj_raw = self.mtp.layer.attn_hyper_connection(R_prime)
        inp_shape = h.shape[:-1]
        h_shape = (*inp_shape, -1, sa.head_dim)
        q_st, gate = torch.chunk(sa.q_proj(h).view(*inp_shape, -1, sa.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*inp_shape, -1)
        q_st = sa.q_norm(q_st.view(h_shape)).transpose(1, 2)
        k_st = sa.k_norm(sa.k_proj(h).view(h_shape)).transpose(1, 2)
        v_st = sa.v_proj(h).view(h_shape).transpose(1, 2)
        q_st, k_st = apply_rotary_pos_emb(q_st, k_st, st_cos, st_sin)

        a_outs = []
        for t in range(S):
            hip_rdna.attention.kv_cache_update_at_pos(
                k_st[:, :, t : t + 1, :], v_st[:, :, t : t + 1, :],
                self.mtp.k_cache, self.mtp.v_cache, self.mtp_pos_arr[t]
            )
            ao = hip_rdna.decode_attention_gqa(
                q_st[:, :, t : t + 1, :].contiguous(), self.mtp.k_cache, self.mtp.v_cache,
                seq_len=self.max_seq_len, scale=sa.scaling, seq_lens=self.mtp_seq_arr[t]
            )
            a_outs.append(ao)
        attn_out = (a_outs[0] if S == 1 else torch.cat(a_outs, dim=2)).transpose(1, 2).reshape(*inp_shape, -1).contiguous()
        a_out = sa.o_proj(attn_out * torch.sigmoid(gate))
        h_mid = hc_inject_add(hyp, a_out, inj_raw, 4)

        h2, hyp2, inj_raw2 = self.mtp.layer.mlp_hyper_connection(h_mid)
        m_out = self.mtp.layer.mlp(h2)
        return hc_inject_add(hyp2, m_out, inj_raw2, 4)

    def _mtp_run_graphed(self, R_seq: torch.Tensor, tok_ids_list: list, start_pos: int):
        S = len(tok_ids_list)
        g, st_R, st_tok, st_cos, st_sin, R_last, out_tok = self.mtp_graphs[S]
        for t in range(S):
            self.mtp_pos_arr[t].fill_(start_pos + t)
            self.mtp_seq_arr[t].fill_(start_pos + t + 1)
        st_cos.copy_(self.mtp.cos_tbl[start_pos : start_pos + S].unsqueeze(0))
        st_sin.copy_(self.mtp.sin_tbl[start_pos : start_pos + S].unsqueeze(0))
        st_R.copy_(R_seq)
        st_tok.copy_(torch.tensor([tok_ids_list], dtype=torch.long))
        with torch.cuda.device(0):
            g.replay()
        return R_last, out_tok.item()

    def _attn_verify_local(self, r: int, idx: int, h: torch.Tensor, pos_emb, cache):
        lyr = self.models[r].model.layers[idx]
        M = h.shape[1]

        if lyr.layer_type == "linear_attention":
            la = lyr.linear_attn
            mixed_qkv = la.in_proj_qkv(h).transpose(1, 2).contiguous()  # [1, C_local, M]
            z = la.in_proj_z(h).reshape(1, M, -1, la.head_v_dim)
            b = la.in_proj_b(h)
            a = la.in_proj_a(h)
            beta = b.sigmoid()
            g = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)

            conv_st = cache.get_conv_state(idx, state_idx=0)
            rec_st = cache.get_recurrent_state(idx, state_idx=0)
            conv_w = la.conv1d.weight.squeeze(1)

            # 单遍融合 M 步卷积 + 快照!
            qkv_out = torch.ops.hip_rdna.causal_conv1d_verify(
                mixed_qkv, conv_st, self.conv_bak[r][idx], conv_w, True
            ).transpose(1, 2).contiguous()
            q, k, v = torch.split(qkv_out, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
            q = q.reshape(1, M, la.num_k_heads, la.head_k_dim)
            k = k.reshape(1, M, la.num_k_heads, la.head_k_dim)
            v = v.reshape(1, M, la.num_v_heads, la.head_v_dim)

            # 单遍融合 M 步 GatedDeltaRule + 寄存器直接写快照!
            core_out = torch.ops.hip_rdna.gated_delta_rule_verify(
                q, k, v, g, beta, rec_st, self.rec_bak[r][idx], True
            )
            core_out = la.norm(core_out, z).reshape(1, M, -1).contiguous()
            return la.out_proj(core_out)

        sa = lyr.self_attn
        kv = self.qsa_kv[r][idx]
        inp_shape = h.shape[:-1]
        h_shape = (*inp_shape, -1, sa.head_dim)
        q_st, gate = torch.chunk(sa.q_proj(h).view(*inp_shape, -1, sa.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*inp_shape, -1)
        q_st = sa.q_norm(q_st.view(h_shape)).transpose(1, 2)
        k_st = sa.k_norm(sa.k_proj(h).view(h_shape)).transpose(1, 2)
        v_st = sa.v_proj(h).view(h_shape).transpose(1, 2)
        q_st, k_st = apply_rotary_pos_emb(q_st, k_st, pos_emb[0], pos_emb[1])

        a_outs = []
        for t in range(M):
            hip_rdna.attention.kv_cache_update_at_pos(
                k_st[:, :, t : t + 1, :], v_st[:, :, t : t + 1, :], kv["k"], kv["v"], self.pos_steps[r][t]
            )
            ao_t = hip_rdna.decode_attention_gqa(
                q_st[:, :, t : t + 1, :].contiguous(), kv["k"], kv["v"],
                seq_len=self.max_seq_len, scale=sa.scaling, seq_lens=self.seqlen_steps[r][t]
            )
            a_outs.append(ao_t)
        attn_out = torch.cat(a_outs, dim=2).transpose(1, 2).reshape(*inp_shape, -1).contiguous()
        return sa.o_proj(attn_out * torch.sigmoid(gate))

    def _prefill_tp2(self, input_ids_0: torch.Tensor):
        S = input_ids_0.shape[1]
        ids = [input_ids_0, input_ids_0.to("cuda:1")]
        caches = [DynamicCache(config=self.models[0].config), DynamicCache(config=self.models[1].config)]
        pos_embs = [(self.cos_tbl[r][:S].unsqueeze(0), self.sin_tbl[r][:S].unsqueeze(0)) for r in (0, 1)]
        hs = [self.models[r].model.embed_tokens(ids[r]).repeat(1, 1, 4) for r in (0, 1)]

        for idx in range(len(self.models[0].model.layers)):
            if self.models[0].model.layers[idx].ple is not None:
                ple_out0 = self.models[0].model.layers[idx].ple(hs[0], ids[0], caches[0])
                hs[0] = hs[0] + ple_out0
                hs[1] = hs[1] + ple_out0.to("cuda:1")

            hyps, injs, a_outs = [], [], []
            for r in (0, 1):
                lyr = self.models[r].model.layers[idx]
                h_in, hyp, inj_raw = lyr.attn_hyper_connection(hs[r])
                hyps.append(hyp); injs.append(inj_raw)
                if lyr.layer_type == "linear_attention":
                    a_outs.append(lyr.linear_attn(h_in, cache=caches[r], attention_mask=None))
                else:
                    sa = lyr.self_attn
                    kv = self.qsa_kv[r][idx]
                    inp_s = h_in.shape[:-1]; h_s = (*inp_s, -1, sa.head_dim)
                    q_st, gate = torch.chunk(sa.q_proj(h_in).view(*inp_s, -1, sa.head_dim * 2), 2, dim=-1)
                    gate = gate.reshape(*inp_s, -1)
                    q_st = sa.q_norm(q_st.view(h_s)).transpose(1, 2)
                    k_st = sa.k_norm(sa.k_proj(h_in).view(h_s)).transpose(1, 2)
                    v_st = sa.v_proj(h_in).view(h_s).transpose(1, 2)
                    q_st, k_st = apply_rotary_pos_emb(q_st, k_st, pos_embs[r][0], pos_embs[r][1])
                    kv["k"][:, :, :S, :].copy_(k_st); kv["v"][:, :, :S, :].copy_(v_st)
                    ao = F.scaled_dot_product_attention(q_st, k_st, v_st, is_causal=True, scale=sa.scaling, enable_gqa=True)
                    a_outs.append(sa.o_proj(ao.transpose(1, 2).reshape(*inp_s, -1).contiguous() * torch.sigmoid(gate)))
            self.comm.all_reduce_pair(a_outs[0], a_outs[1])
            for r in (0, 1):
                hs[r] = hc_inject_add(hyps[r], a_outs[r], injs[r], 4)

            hyps, injs, m_outs = [], [], []
            for r in (0, 1):
                lyr = self.models[r].model.layers[idx]
                h_in, hyp, inj_raw = lyr.mlp_hyper_connection(hs[r])
                hyps.append(hyp); injs.append(inj_raw)
                m_outs.append(lyr.mlp(h_in))
            self.comm.all_reduce_pair(m_outs[0], m_outs[1])
            for r in (0, 1):
                hs[r] = hc_inject_add(hyps[r], m_outs[r], injs[r], 4)

        R_all_0 = hs[0]
        best_v, best_i = [], []
        for r in (0, 1):
            m_out = self.models[r].model.hyper_connection_mixer(hs[r][:, -1:, :])
            logits_r = self.models[r].lm_head(m_out)
            v, i = logits_r[:, -1, :].max(dim=-1)
            best_v.append(v.item()); best_i.append(i.item())

        for r in (0, 1):
            for idx in self.gdn_layer_ids:
                st = caches[r].get_recurrent_state(idx, state_idx=0)
                if st is not None and (st.dtype != torch.float32 or not st.is_contiguous()):
                    caches[r].update_recurrent_state(st.to(torch.float32).contiguous(), idx, state_idx=0)

        next_id = best_i[0] if best_v[0] >= best_v[1] else (best_i[1] + self.vocab_half)
        return next_id, R_all_0, caches

    def _record_verify_segment(self, r: int, start_l: int, end_l: int, static_h, static_cos, static_sin, cache, do_head: bool):
        mr = self.models[r]
        pos_emb = (static_cos, static_sin)
        h = static_h
        for idx in range(start_l, end_l):
            lyr = mr.model.layers[idx]
            h_in, hyp, inj_raw = lyr.attn_hyper_connection(h)
            a_out = self._attn_verify_local(r, idx, h_in, pos_emb, cache)
            self.comm.all_reduce_rank(r, a_out, a_out)
            h = hc_inject_add(hyp, a_out, inj_raw, 4)

            h_in, hyp, inj_raw = lyr.mlp_hyper_connection(h)
            m_out = lyr.mlp(h_in)
            self.comm.all_reduce_rank(r, m_out, m_out)
            h = hc_inject_add(hyp, m_out, inj_raw, 4)

        if not do_head:
            return h, None, None
        h_mix = mr.model.hyper_connection_mixer(h)
        logits_r = mr.lm_head(h_mix)
        max_v, max_i = logits_r[0].max(dim=-1)
        return h, max_v, max_i

    @torch.no_grad()
    def generate_tp2_mtp(self, input_ids: torch.Tensor, max_new_tokens: int = 1536, eos_id: int = 151645):
        t_pre0 = time.perf_counter()
        L = input_ids.shape[1]
        first_tok, R_prefill, caches = self._prefill_tp2(input_ids)

        next_tok_t = torch.tensor([[first_tok]], device="cuda:0", dtype=torch.long)
        shifted_ids = torch.cat([input_ids[:, 1:], next_tok_t], dim=1)
        mtp_R_last, draft_1_t = self.mtp.prefill(R_prefill, shifted_ids)
        draft_1 = draft_1_t.item()

        ple_conv_bak = torch.empty_like(caches[0].get_conv_state(1, state_idx=2))
        ple_conv_c1_bak = torch.empty_like(caches[0].get_conv_state(1, state_idx=1)) if caches[0].get_conv_state(1, state_idx=1) is not None else None

        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        ttft = time.perf_counter() - t_pre0

        M = self.M_ver
        st_h0 = [torch.empty((1, M, 8192), device=f"cuda:{r}", dtype=self.dtype) for r in (0, 1)]
        st_h1 = [torch.empty((1, M, 8192), device=f"cuda:{r}", dtype=self.dtype) for r in (0, 1)]
        st_cos = [torch.empty((1, M, self.cos_tbl[r].shape[-1]), device=f"cuda:{r}", dtype=self.dtype) for r in (0, 1)]
        st_sin = [torch.empty((1, M, self.sin_tbl[r].shape[-1]), device=f"cuda:{r}", dtype=self.dtype) for r in (0, 1)]
        # 用于零拷贝广播 ple_cat ([1, M, 8192] <= 64KB!)
        zero_ple1 = torch.zeros((1, M, 8192), device="cuda:1", dtype=self.dtype)
        ple_out1 = torch.empty((1, M, 8192), device="cuda:1", dtype=self.dtype)

        streams = [torch.cuda.Stream(device=0), torch.cuda.Stream(device=1)]
        g_l0 = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        g_rest = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        out_l0, out_R_final, out_max_v, out_max_i = [None, None], [None, None], [None, None], [None, None]

        for r in (0, 1):
            with torch.cuda.device(r):
                with torch.cuda.graph(g_l0[r], stream=streams[r]):
                    out_l0[r], _, _ = self._record_verify_segment(r, 0, 1, st_h0[r], st_cos[r], st_sin[r], caches[r], False)
                with torch.cuda.graph(g_rest[r], stream=streams[r]):
                    out_R_final[r], out_max_v[r], out_max_i[r] = self._record_verify_segment(r, 1, 40, st_h1[r], st_cos[r], st_sin[r], caches[r], True)

        g_rollback = [[torch.cuda.CUDAGraph() for _ in range(self.draft_k)] for _ in (0, 1)]
        for r in (0, 1):
            for s in range(self.draft_k):
                with torch.cuda.device(r):
                    with torch.cuda.graph(g_rollback[r][s], stream=streams[r]):
                        for idx in self.gdn_layer_ids:
                            caches[r].get_recurrent_state(idx, state_idx=0).copy_(self.rec_bak[r][idx][s])
                            caches[r].get_conv_state(idx, state_idx=0).copy_(self.conv_bak[r][idx][s])

        torch.cuda.synchronize(0); torch.cuda.synchronize(1)

        generated = [first_tok]
        cur_len = L
        cur_tok = first_tok
        total_drafts = total_accepted = verify_steps = n_dec = 0
        tok_ver_buf = [torch.empty((1, M), device=f"cuda:{r}", dtype=torch.long) for r in (0, 1)]

        t_dec0 = time.perf_counter()
        while n_dec < max_new_tokens - 1:
            if generated[-1] == eos_id:
                break

            # 1. MTP 续猜剩余 K-1 个草稿 (全走 HIP Graph!)
            drafts = [draft_1]
            cur_mtp_R = mtp_R_last
            for dk in range(1, self.draft_k):
                cur_mtp_R, next_d = self._mtp_run_graphed(cur_mtp_R, [drafts[-1]], cur_len - 1 + dk)
                drafts.append(next_d)

            ver_tokens = [cur_tok] + drafts
            ver_t_cpu = torch.tensor([ver_tokens], dtype=torch.long)
            for r in (0, 1):
                for t in range(M):
                    self.pos_steps[r][t].fill_(cur_len + t)
                    self.seqlen_steps[r][t].fill_(cur_len + t + 1)
                st_cos[r].copy_(self.cos_tbl[r][cur_len : cur_len + M].unsqueeze(0))
                st_sin[r].copy_(self.sin_tbl[r][cur_len : cur_len + M].unsqueeze(0))
                tok_ver_buf[r].copy_(ver_t_cpu, non_blocking=True)
                emb = self.models[r].model.embed_tokens(tok_ver_buf[r])
                st_h0[r].copy_(emb.repeat(1, 1, 4))

            with torch.cuda.device(0): g_l0[0].replay()
            with torch.cuda.device(1): g_l0[1].replay()

            # 2. Layer 1 PLE 单次批量前向 + 零拷贝 PCIe 广播给 GPU1 (25us 替代 300us .to!)
            with torch.cuda.device(0):
                ple_conv_bak.copy_(caches[0].get_conv_state(1, state_idx=2))
                if ple_conv_c1_bak is not None:
                    ple_conv_c1_bak.copy_(caches[0].get_conv_state(1, state_idx=1))
                ple_cat = self.models[0].model.layers[1].ple(out_l0[0], tok_ver_buf[0], caches[0]).contiguous()
            self.comm.all_reduce_pair(ple_cat, zero_ple1, ple_cat, ple_out1)
            with torch.cuda.device(0):
                st_h1[0].copy_(out_l0[0] + ple_cat)
                g_rest[0].replay()
            with torch.cuda.device(1):
                st_h1[1].copy_(out_l0[1] + ple_out1)
                g_rest[1].replay()

            v0, i0 = out_max_v[0].tolist(), out_max_i[0].tolist()
            v1, i1 = out_max_v[1].tolist(), out_max_i[1].tolist()
            target_preds = [i0[t] if v0[t] >= v1[t] else (i1[t] + self.vocab_half) for t in range(M)]

            n_acc = 0
            for t in range(self.draft_k):
                if drafts[t] == target_preds[t]:
                    n_acc += 1
                else:
                    break

            total_drafts += self.draft_k
            total_accepted += n_acc
            verify_steps += 1

            emitted = drafts[:n_acc] + [target_preds[n_acc]]
            for tid in emitted:
                generated.append(tid)
                n_dec += 1
                if tid == eos_id or n_dec >= max_new_tokens - 1:
                    break

            if n_acc < self.draft_k:
                with torch.cuda.device(0):
                    g_rollback[0][n_acc].replay()
                    caches[0].get_conv_state(1, state_idx=2).copy_(ple_conv_bak)
                    if ple_conv_c1_bak is not None:
                        caches[0].get_conv_state(1, state_idx=1).copy_(ple_conv_c1_bak)
                    _ = self.models[0].model.layers[1].ple(
                        out_l0[0][:, : n_acc + 1, :], tok_ver_buf[0][:, : n_acc + 1], caches[0]
                    )
                with torch.cuda.device(1):
                    g_rollback[1][n_acc].replay()

            # 3. 全部 S = n_acc + 1 均走预录制 MTP HIP Graph (零 Eager Python!)
            mtp_R_last, draft_1 = self._mtp_run_graphed(
                out_R_final[0][:, : n_acc + 1, :], emitted[: n_acc + 1], cur_len
            )
            cur_len += (n_acc + 1)
            cur_tok = emitted[-1]

        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        dt_dec = time.perf_counter() - t_dec0
        return generated, ttft, n_dec, dt_dec, (total_accepted / max(1, total_drafts)) * 100.0, n_dec / max(1, verify_steps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/home/mytritontest/model/Qwen4-35B/")
    p.add_argument("--draft-k", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument("--quant-attn", action="store_true")
    args = p.parse_args()

    # max_bytes=65536 覆盖 M=4 * 8192 * 2B = 64KB 的 ple_cat 零拷贝广播!
    comm = hip_rdna.PCIeAllReduce2GPU(max_bytes=65536)
    assert comm.enabled

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    eos_id = tok.eos_token_id
    m0, m1 = hip_rdna.load_qwen4_w4a16_tp2(args.model, group_size=128, dtype=torch.bfloat16, quant_attn=args.quant_attn)
    mtp_head = load_qwen4_mtp_head(args.model, m0.config, m0.model.embed_tokens, max_seq_len=4096, group_size=128, dtype=torch.bfloat16, device="cuda:0")
    runner = Qwen4TP2MTPRunner(m0, m1, mtp_head, comm, draft_k=args.draft_k, max_seq_len=4096, dtype=torch.bfloat16)

    try:
        m_chk = [{"role": "user", "content": "What is 2 + 2? Answer in one short sentence."}]
        p_chk = tok.apply_chat_template(m_chk, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids_chk = tok(p_chk, return_tensors="pt")["input_ids"].to("cuda:0")
        gen_chk, _, _, _, ar_c, _ = runner.generate_tp2_mtp(ids_chk, max_new_tokens=32, eos_id=eos_id)
        print(f"\n[TP=2 + MTP-Fused(K={args.draft_k}) Sanity | Acc={ar_c:.1f}%]:", tok.decode(gen_chk, skip_special_tokens=True))

        m_pel = [{"role": "user", "content": "Generate a clean, concise SVG illustration of a pelican riding a bicycle. Keep it under 1500 tokens and output only the SVG code."}]
        p_pel = tok.apply_chat_template(m_pel, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids_pel = tok(p_pel, return_tensors="pt")["input_ids"].to("cuda:0")
        gen_ids, ttft, n_dec, dt_dec, acc_rate, avg_tps_step = runner.generate_tp2_mtp(ids_pel, max_new_tokens=args.max_new_tokens, eos_id=eos_id)

        tps = n_dec / dt_dec
        v0 = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        v1 = torch.cuda.max_memory_allocated(1) / (1024 ** 3)
        print("\n" + "=" * 86)
        print(f"[Dual 7900 XTX TP=2 + Fused Verify MTP (K={args.draft_k}, M={args.draft_k+1}) | quant_attn={args.quant_attn}]")
        print(f"TTFT             : {ttft:.2f} s")
        print(f"MTP Accept Rate  : {acc_rate:.1f}% (平均每步产出 {avg_tps_step:.2f} 个无损 tokens!)")
        print(f"Pure Decode      : {n_dec} tokens in {dt_dec:.2f} s => {tps:.2f} tok/s ({1000/tps:.2f} ms/tok)")
        print(f"Peak VRAM        : GPU0={v0:.2f} GiB | GPU1={v1:.2f} GiB")
        print("=" * 86)

        text = tok.decode(gen_ids, skip_special_tokens=True)
        m = re.search(r"<svg[\s\S]*?</svg>", text)
        if m:
            with open("pelican_qwen4_tp2_mtp.svg", "w") as f:
                f.write(m.group(0))
            print(f"✅ 完整 SVG 生成成功 -> pelican_qwen4_tp2_mtp.svg ({len(m.group(0))} chars)")
    finally:
        comm.close()


if __name__ == "__main__":
    main()
