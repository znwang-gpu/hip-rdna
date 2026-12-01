import math
import pytest
import torch
import torch.nn.functional as F

import hip_rdna


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("H_q,H_kv,D", [
    (28, 4, 128),   # Qwen2.5-7B (奇数 G=7!)
    (40, 8, 128),   # Qwen2.5-32B (奇数 G=5!)
    (32, 8, 128),   # Llama-3-8B (G=4)
    (32, 32, 64),   # MHA D=64 (G=1)
])
@pytest.mark.parametrize("S_kv", [1, 33, 256, 2048, 8192])
def test_decode_attention_gqa_accuracy(dtype, H_q, H_kv, D, S_kv):
    B = 2
    q = torch.randn((B, H_q, 1, D), device="cuda", dtype=dtype) * 0.2
    k = torch.randn((B, H_kv, S_kv, D), device="cuda", dtype=dtype) * 0.2
    v = torch.randn((B, H_kv, S_kv, D), device="cuda", dtype=dtype) * 0.2
    scale = 1.0 / math.sqrt(D)

    out = hip_rdna.decode_attention_gqa(q, k, v, seq_len=S_kv, scale=scale)
    ref = F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=(H_q != H_kv))
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)


def test_decode_attention_static_cache_and_hip_graph():
    B, H_q, H_kv, S_max, D = 1, 28, 4, 4096, 128
    dtype = torch.bfloat16
    q = torch.randn((B, H_q, 1, D), device="cuda", dtype=dtype) * 0.2
    k_cache = torch.randn((B, H_kv, S_max, D), device="cuda", dtype=dtype) * 0.2
    v_cache = torch.randn((B, H_kv, S_max, D), device="cuda", dtype=dtype) * 0.2
    seq_lens = torch.tensor([512], device="cuda", dtype=torch.int64)
    scale = 1.0 / math.sqrt(D)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            out_g = hip_rdna.decode_attention_gqa(q, k_cache, v_cache, seq_len=S_max, scale=scale, seq_lens=seq_lens)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = hip_rdna.decode_attention_gqa(q, k_cache, v_cache, seq_len=S_max, scale=scale, seq_lens=seq_lens)

    # 动态修改 GPU 上的 seq_lens 到 1537 后回放，不重录 HIP Graph!
    seq_lens.fill_(1537)
    g.replay()
    torch.cuda.synchronize()

    ref = F.scaled_dot_product_attention(
        q, k_cache[:, :, :1537, :], v_cache[:, :, :1537, :], scale=scale, enable_gqa=True
    )
    assert torch.allclose(out_g, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_repack_awq_exact(dtype):
    K, N, G = 4096, 1024, 128
    # 模拟官方 AutoAWQ GEMM 打包格式: qweight [K, N//8], qzeros [K//G, N//8], order_map=[0,2,4,6,1,3,5,7]
    q_kn = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int32)
    z_gn = torch.randint(0, 16, (K // G, N), device="cuda", dtype=torch.int32)
    s_gn = (torch.rand((K // G, N), device="cuda", dtype=dtype) * 0.02 + 1e-4)

    order_map = [0, 2, 4, 6, 1, 3, 5, 7]
    awq_qw = torch.zeros((K, N // 8), device="cuda", dtype=torch.int32)
    awq_qz = torch.zeros((K // G, N // 8), device="cuda", dtype=torch.int32)
    q_kn8 = q_kn.view(K, N // 8, 8)
    z_gn8 = z_gn.view(K // G, N // 8, 8)
    for j, slot in enumerate(order_map):
        awq_qw |= (q_kn8[..., j] << (4 * slot))
        awq_qz |= (z_gn8[..., j] << (4 * slot))

    # 官方 AWQ 参考反量化: (q - z) * s
    w_ref_kn = ((q_kn.view(K // G, G, N).float() - z_gn.unsqueeze(1).float()) * s_gn.unsqueeze(1).float()).view(K, N).to(dtype)

    qw_r, sc_r, zr_r = hip_rdna.repack_awq_to_rdna(awq_qw, awq_qz, s_gn, group_size=G, dtype=dtype)
    x = torch.randn((4, K), device="cuda", dtype=dtype) * 0.02
    out = hip_rdna.linear_w4a16(x, qw_r, sc_r, zr_r, None, G)
    ref = x @ w_ref_kn
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("zero_offset", [1, 0])  # GPTQ v1 (+1) 和 v2 (+0)
def test_repack_gptq_exact(zero_offset):
    K, N, G = 4096, 1024, 128
    dtype = torch.float16
    q_kn = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int32)
    z_stored = torch.randint(0, 16 - zero_offset, (K // G, N), device="cuda", dtype=torch.int32)
    z_true = z_stored + zero_offset
    s_gn = (torch.rand((K // G, N), device="cuda", dtype=dtype) * 0.02 + 1e-4)

    gptq_qw = torch.zeros((K // 8, N), device="cuda", dtype=torch.int32)
    gptq_qz = torch.zeros((K // G, N // 8), device="cuda", dtype=torch.int32)
    q_k8n = q_kn.view(K // 8, 8, N)
    z_gn8 = z_stored.view(K // G, N // 8, 8)
    for i in range(8):
        gptq_qw |= (q_k8n[:, i, :] << (4 * i))
        gptq_qz |= (z_gn8[..., i] << (4 * i))

    w_ref_kn = ((q_kn.view(K // G, G, N).float() - z_true.unsqueeze(1).float()) * s_gn.unsqueeze(1).float()).view(K, N).to(dtype)

    qw_r, sc_r, zr_r = hip_rdna.repack_gptq_to_rdna(gptq_qw, gptq_qz, s_gn, group_size=G, zero_offset=zero_offset, dtype=dtype)
    x = torch.randn((4, K), device="cuda", dtype=dtype) * 0.02
    out = hip_rdna.linear_w4a16(x, qw_r, sc_r, zr_r, None, G)
    ref = x @ w_ref_kn
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)
