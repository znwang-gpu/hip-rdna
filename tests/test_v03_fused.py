import pytest
import torch
import torch.nn.functional as F

import hip_rdna


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K", [3584, 4096, 5120, 8192, 4099])
@pytest.mark.parametrize("M", [1, 4, 16])
def test_rmsnorm_accuracy(dtype, K, M):
    x = torch.randn((M, K), device="cuda", dtype=dtype)
    w = torch.randn((K,), device="cuda", dtype=dtype)
    eps = 1e-6

    out = hip_rdna.rmsnorm(x, w, eps)
    var = x.float().pow(2).mean(-1, keepdim=True)
    ref = (x.float() * torch.rsqrt(var + eps)).to(dtype) * w
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_add_rmsnorm(dtype):
    x = torch.randn((2, 1, 3584), device="cuda", dtype=dtype)
    res = torch.randn_like(x)
    w = torch.randn((3584,), device="cuda", dtype=dtype)
    norm_out, res_out = hip_rdna.fused_add_rmsnorm(x, res, w, 1e-6)
    ref_res = x + res
    ref_norm = hip_rdna.rmsnorm(ref_res, w, 1e-6)
    assert torch.allclose(res_out, ref_res, atol=1e-2, rtol=1e-2)
    assert torch.allclose(norm_out, ref_norm, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
def test_fused_swiglu_16bit(dtype, M):
    K, N = 3584, 4096
    x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02
    wg = torch.randn((N, K), device="cuda", dtype=dtype) * 0.02
    wu = torch.randn((N, K), device="cuda", dtype=dtype) * 0.02
    out = hip_rdna.fused_swiglu_linear(x, wg, wu)
    ref = F.silu(F.linear(x, wg)) * F.linear(x, wu)
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
def test_fused_swiglu_w4a16(dtype, M):
    K, N = 3584, 4096
    x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02
    wg = torch.randn((N, K), device="cuda", dtype=dtype) * 0.02
    wu = torch.randn((N, K), device="cuda", dtype=dtype) * 0.02
    qwg, sg, zg = hip_rdna.quantize_weight_w4a16(wg, 128)
    qwu, su, zu = hip_rdna.quantize_weight_w4a16(wu, 128)

    out = hip_rdna.fused_swiglu_w4a16(x, qwg, sg, zg, qwu, su, zu, 128)
    wg_d = hip_rdna.dequantize_w4a16(qwg, sg, zg, 128)
    wu_d = hip_rdna.dequantize_w4a16(qwu, su, zu, 128)
    ref = F.silu(F.linear(x, wg_d)) * F.linear(x, wu_d)
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)
