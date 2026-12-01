import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import hip_rdna


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_w4a16_dequantize_exact(dtype, group_size):
    N, K = 512, 1024
    w = torch.randn((N, K), device="cuda", dtype=dtype) * 0.02
    qw, sc, zr = hip_rdna.quantize_weight_w4a16(w, group_size=group_size)
    w_deq = hip_rdna.dequantize_w4a16(qw, sc, zr, group_size=group_size)

    # 独立 PyTorch 参考反量化
    w_g = w.float().view(N, K // group_size, group_size)
    q = ((w_g / sc.float().unsqueeze(-1)) + zr.float().unsqueeze(-1)).round().clamp(0, 15)
    w_ref = ((q - zr.float().unsqueeze(-1)) * sc.float().unsqueeze(-1)).view(N, K).to(dtype)

    assert w_deq.shape == w_ref.shape and w_deq.dtype == dtype
    assert torch.allclose(w_deq, w_ref, atol=1e-3, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 7, 8, 9, 16, 32])
@pytest.mark.parametrize("use_bias", [False, True])
def test_w4a16_linear_batch_sizes(dtype, M, use_bias):
    K, N = 4096, 4096
    x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02
    w = torch.randn((N, K), device="cuda", dtype=dtype) * 0.02
    b = torch.randn((N,), device="cuda", dtype=dtype) * 0.05 if use_bias else None

    qw, sc, zr = hip_rdna.quantize_weight_w4a16(w, group_size=128)
    w_ref = hip_rdna.dequantize_w4a16(qw, sc, zr, group_size=128)

    out = hip_rdna.linear_w4a16(x, qw, sc, zr, b, group_size=128)
    ref = F.linear(x, w_ref, b)
    assert out.shape == ref.shape and out.dtype == dtype
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("K,N", [
    (3584, 512),    # Qwen2.5-7B GQA KV
    (3584, 18944),  # Qwen2.5-7B FFN Gate/Up (N >= 16384 -> Wave 0-LDS path!)
    (18944, 3584),  # Qwen2.5-7B FFN Down
    (5120, 1027),   # 奇数 N 边界保护
])
def test_w4a16_qwen_and_odd_n_shapes(dtype, K, N):
    w = torch.randn((N, K), device="cuda", dtype=dtype) * 0.02
    qw, sc, zr = hip_rdna.quantize_weight_w4a16(w, group_size=128)
    w_ref = hip_rdna.dequantize_w4a16(qw, sc, zr, group_size=128)
    b = torch.randn((N,), device="cuda", dtype=dtype) * 0.05

    for M in (1, 4, 8, 16):
        x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02
        out = hip_rdna.linear_w4a16(x, qw, sc, zr, b, group_size=128)
        ref = F.linear(x, w_ref, b)
        assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)


def test_w4a16_3d_input_and_quantize_model():
    class MiniLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(3584, 1024, bias=True)
            self.act = nn.SiLU()
            self.fc2 = nn.Linear(1024, 3584, bias=False)
            self.lm_head = nn.Linear(3584, 512, bias=False)

        def forward(self, x):
            return self.lm_head(self.fc2(self.act(self.fc1(x))))

    model = MiniLM().to(device="cuda", dtype=torch.float16).eval()
    x = torch.randn((2, 1, 3584), device="cuda", dtype=torch.float16) * 0.02

    hip_rdna.quantize_model_w4a16(model, group_size=128, verbose=False)
    assert isinstance(model.fc1, hip_rdna.RDNAW4A16Linear)
    assert isinstance(model.fc2, hip_rdna.RDNAW4A16Linear)
    assert isinstance(model.lm_head, hip_rdna.RDNALinear)

    with torch.no_grad():
        y_decode = model(x)
        y_prefill = model(torch.randn((1, 24, 3584), device="cuda", dtype=torch.float16) * 0.02)
    assert y_decode.shape == (2, 1, 512)
    assert y_prefill.shape == (1, 24, 512)
    assert not torch.isnan(y_decode).any() and not torch.isnan(y_prefill).any()


def test_w4a16_hip_graph():
    x_static = torch.randn((1, 4096), device="cuda", dtype=torch.float16) * 0.02
    w = torch.randn((4096, 4096), device="cuda", dtype=torch.float16) * 0.02
    b = torch.randn((4096,), device="cuda", dtype=torch.float16) * 0.05
    qw, sc, zr = hip_rdna.quantize_weight_w4a16(w, group_size=128)
    w_ref = hip_rdna.dequantize_w4a16(qw, sc, zr, group_size=128)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            y_static = hip_rdna.linear_w4a16(x_static, qw, sc, zr, b, 128)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_static = hip_rdna.linear_w4a16(x_static, qw, sc, zr, b, 128)

    x_new = torch.randn_like(x_static) * 0.02
    x_static.copy_(x_new)
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(y_static, F.linear(x_new, w_ref, b), atol=2e-2, rtol=2e-2)
