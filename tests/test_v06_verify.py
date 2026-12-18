import math
import pytest
import torch
import torch.nn.functional as F
import hip_rdna


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("S_kv", [1, 37, 256, 2048])
def test_decode_attention_d256_and_kv_update_graph(dtype, S_kv):
    B, H_q, H_kv, D, S_max = 1, 16, 2, 256, max(256, S_kv + 4)
    k_cache = torch.zeros((B, H_kv, S_max, D), device="cuda", dtype=dtype)
    v_cache = torch.zeros((B, H_kv, S_max, D), device="cuda", dtype=dtype)
    k_init = torch.randn((B, H_kv, S_kv - 1, D), device="cuda", dtype=dtype) * 0.2
    v_init = torch.randn((B, H_kv, S_kv - 1, D), device="cuda", dtype=dtype) * 0.2
    if S_kv > 1:
        k_cache[:, :, : S_kv - 1, :].copy_(k_init)
        v_cache[:, :, : S_kv - 1, :].copy_(v_init)

    q = torch.randn((B, H_q, 1, D), device="cuda", dtype=dtype) * 0.2
    k_new = torch.randn((B, H_kv, 1, D), device="cuda", dtype=dtype) * 0.2
    v_new = torch.randn((B, H_kv, 1, D), device="cuda", dtype=dtype) * 0.2
    pos_gpu = torch.tensor([S_kv - 1], device="cuda", dtype=torch.int64)
    seq_gpu = torch.tensor([S_kv], device="cuda", dtype=torch.int64)
    scale = 1.0 / math.sqrt(D)

    hip_rdna.kv_cache_update_at_pos(k_new, v_new, k_cache, v_cache, pos_gpu)
    out = hip_rdna.decode_attention_gqa(q, k_cache, v_cache, seq_len=S_max, scale=scale, seq_lens=seq_gpu)
    ref = F.scaled_dot_product_attention(
        q, k_cache[:, :, :S_kv, :], v_cache[:, :, :S_kv, :], scale=scale, enable_gqa=True
    )
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("S", [2, 3, 4])
def test_gated_delta_rule_verify_exact(dtype, S):
    B, H_k, H_v, D = 1, 8, 16, 128
    q = torch.randn((B, S, H_k, D), device="cuda", dtype=dtype) * 0.2
    k = torch.randn((B, S, H_k, D), device="cuda", dtype=dtype) * 0.2
    v = torch.randn((B, S, H_v, D), device="cuda", dtype=dtype) * 0.2
    g = -torch.rand((B, S, H_v), device="cuda", dtype=torch.float32) * 0.5
    beta = torch.rand((B, S, H_v), device="cuda", dtype=dtype) * 0.5
    st_ref = torch.randn((B, H_v, D, D), device="cuda", dtype=torch.float32) * 0.1
    st_ver = st_ref.clone()
    st_bak = torch.empty((S - 1, B, H_v, D, D), device="cuda", dtype=torch.float32)

    outs_ref, baks_ref = [], []
    for t in range(S):
        o, _ = hip_rdna.gated_delta_rule_decode(
            q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1],
            g[:, t : t + 1], beta[:, t : t + 1], st_ref, True
        )
        outs_ref.append(o)
        if t < S - 1:
            baks_ref.append(st_ref.clone())
    o_ref = torch.cat(outs_ref, dim=1)
    o_ver = hip_rdna.gated_delta_rule_verify(q, k, v, g, beta, st_ver, st_bak, True)

    assert torch.allclose(o_ver, o_ref, atol=2e-3, rtol=2e-3)
    assert torch.allclose(st_ver, st_ref, atol=1e-4, rtol=1e-4)
    for t in range(S - 1):
        assert torch.allclose(st_bak[t], baks_ref[t], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("S", [2, 3, 4])
def test_causal_conv1d_verify_exact(dtype, S):
    B, D, W = 1, 4096, 4
    x = torch.randn((B, D, S), device="cuda", dtype=dtype) * 0.2
    w = torch.randn((D, W), device="cuda", dtype=dtype) * 0.2
    st_ref = torch.randn((B, D, W), device="cuda", dtype=dtype) * 0.2
    st_ver = st_ref.clone()
    st_bak = torch.empty((S - 1, B, D, W), device="cuda", dtype=dtype)

    outs_ref, baks_ref = [], []
    for t in range(S):
        o = hip_rdna.causal_conv1d_update(x[:, :, t : t + 1].contiguous(), st_ref, w, None, "silu")
        outs_ref.append(o)
        if t < S - 1:
            baks_ref.append(st_ref.clone())
    o_ref = torch.cat(outs_ref, dim=-1)
    o_ver = hip_rdna.causal_conv1d_verify(x, st_ver, st_bak, w, True)

    assert torch.allclose(o_ver, o_ref, atol=5e-3, rtol=5e-3)
    assert torch.allclose(st_ver, st_ref, atol=1e-3, rtol=1e-3)
    for t in range(S - 1):
        assert torch.allclose(st_bak[t], baks_ref[t], atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_sigmoid", [False, True])
def test_rmsnorm_gated_and_grouped_and_hyperconn(dtype, use_sigmoid):
    # 1. RMSNormGated (128)
    x = torch.randn((1, 3, 16, 128), device="cuda", dtype=dtype) * 0.5
    gate = torch.randn_like(x) * 0.5
    w = torch.randn((128,), device="cuda", dtype=dtype) * 0.5
    out = hip_rdna.rmsnorm_gated(x, gate, w, 1e-6, use_sigmoid)
    var = x.float().pow(2).mean(-1, keepdim=True)
    normed = (x.float() * torch.rsqrt(var + 1e-6)).to(dtype).float()
    act_g = torch.sigmoid(gate.float()) if use_sigmoid else F.silu(gate.float())
    ref = (normed * w.float() * act_g).to(dtype)
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)

    # 2. Grouped RMSNorm (8192, group_size=2048, offset=1.0)
    xg = torch.randn((1, 3, 8192), device="cuda", dtype=dtype) * 0.5
    wg = torch.randn((8192,), device="cuda", dtype=dtype) * 0.1
    og = hip_rdna.grouped_rmsnorm(xg, wg, 2048, 1e-6, 1.0)
    xr = xg.float().view(1, 3, 4, 2048)
    rg = ((xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + 1e-6)).view(1, 3, 8192) * (1.0 + wg.float())).to(dtype)
    assert torch.allclose(og, rg, atol=2e-2, rtol=2e-2)

    # 3. Hyper-Connection hc_mix_mean & hc_inject_add
    up = torch.randn((1, 3, 8192), device="cuda", dtype=dtype) * 0.5
    norm_in = torch.randn((1, 3, 8192), device="cuda", dtype=dtype) * 0.5
    om = hip_rdna.hc_mix_mean(up, norm_in, 4)
    rm = (torch.sigmoid(up.float().view(1, 3, 4, 2048)) * norm_in.float().view(1, 3, 4, 2048)).mean(dim=2).to(dtype)
    assert torch.allclose(om, rm, atol=2e-2, rtol=2e-2)

    h_out = torch.randn((1, 3, 2048), device="cuda", dtype=dtype) * 0.5
    inj_raw = torch.randn((1, 3, 4), device="cuda", dtype=dtype) * 0.5
    oi = hip_rdna.hc_inject_add(norm_in, h_out, inj_raw, 4)
    iw = 2.0 * torch.sigmoid(inj_raw.float() / 4.0)
    ri = (norm_in.float().view(1, 3, 4, 2048) + h_out.float().unsqueeze(2) * iw.unsqueeze(-1)).view(1, 3, 8192).to(dtype)
    assert torch.allclose(oi, ri, atol=2e-2, rtol=2e-2)
