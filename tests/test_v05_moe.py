import pytest
import torch
import torch.nn.functional as F

import hip_rdna


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rmsnorm_unit_offset(dtype):
    x = torch.randn((4, 8192), device="cuda", dtype=dtype)
    w = torch.randn((8192,), device="cuda", dtype=dtype) * 0.1
    out = hip_rdna.rmsnorm(x, w, eps=1e-6, weight_offset=1.0)
    var = x.float().pow(2).mean(-1, keepdim=True)
    ref = ((x.float() * torch.rsqrt(var + 1e-6)) * (1.0 + w.float())).to(dtype)
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M", [1, 4, 16])
@pytest.mark.parametrize("I", [512, 1024])  # 512 测 Qwen4 专属 dual16 路径, 1024 测通用路径
def test_fused_moe_w4a16_accuracy(dtype, M, I):
    E, K, TOP_K, G = 32, 2048, 8, 128
    x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.05
    w1_fp = torch.randn((E, 2 * I, K), device="cuda", dtype=dtype) * 0.02
    w2_fp = torch.randn((E, K, I), device="cuda", dtype=dtype) * 0.02

    w1_qw, w1_s, w1_z = hip_rdna.quantize_3d_experts_w4a16(w1_fp, G)
    w2_qw, w2_s, w2_z = hip_rdna.quantize_3d_experts_w4a16(w2_fp, G)

    # 反量化参考权重，与 HF Qwen4MoeTextExperts 逐专家参考实现对比
    w1_d = hip_rdna.dequantize_w4a16(w1_qw.view(-1, K // 8), w1_s.view(-1, K // G), w1_z.view(-1, K // G), G).view(E, 2 * I, K)
    w2_d = hip_rdna.dequantize_w4a16(w2_qw.view(-1, I // 8), w2_s.view(-1, I // G), w2_z.view(-1, I // G), G).view(E, K, I)

    logits = torch.randn((M, E), device="cuda", dtype=torch.float32)
    topk_w, topk_idx = torch.topk(torch.softmax(logits, dim=-1), k=TOP_K, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

    out = hip_rdna.fused_moe_w4a16(x, w1_qw, w1_s, w1_z, w2_qw, w2_s, w2_z, topk_idx, topk_w, G)

    ref = torch.zeros_like(x)
    for m in range(M):
        for tk in range(TOP_K):
            e = int(topk_idx[m, tk].item())
            rw = topk_w[m, tk].item()
            g, u = F.linear(x[m:m+1], w1_d[e]).chunk(2, dim=-1)
            h = F.silu(g) * u
            ref[m:m+1] += (F.linear(h, w2_d[e]) * rw).to(dtype)

    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)
