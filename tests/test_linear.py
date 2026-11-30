import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import hip_rdna


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 32])
@pytest.mark.parametrize("use_bias", [False, True])
def test_linear_accuracy_batch_sizes(dtype, M, use_bias):
    K, N = 4096, 4096
    x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02
    w = torch.randn((N, K), device="cuda", dtype=dtype) * 0.02
    b = torch.randn((N,), device="cuda", dtype=dtype) * 0.05 if use_bias else None

    out = hip_rdna.linear(x, w, b)
    ref = F.linear(x, w, b)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K,N", [
    (4096, 64),     # 极小 N (MoE Router -> Split-K)
    (4096, 256),    # Split-K (SK=4)
    (4096, 512),    # Split-K (SK=2)
    (4096, 1024),   # GQA KV
    (14336, 4096),  # FFN Down
    (4099, 1027),   # 非对齐 K, N (fallback)
])
def test_linear_edge_shapes(dtype, K, N):
    for M in (1, 4, 8):
        x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02
        w = torch.randn((N, K), device="cuda", dtype=dtype) * 0.02
        b = torch.randn((N,), device="cuda", dtype=dtype) * 0.05
        out = hip_rdna.linear(x, w, b)
        ref = F.linear(x, w, b)
        assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)


def test_3d_and_noncontiguous_input():
    x = torch.randn((2, 3, 4096), device="cuda", dtype=torch.bfloat16).transpose(0, 1)  # [3, 2, 4096], non-contig
    assert not x.is_contiguous()
    w = torch.randn((1024, 4096), device="cuda", dtype=torch.bfloat16) * 0.02
    b = torch.randn((1024,), device="cuda", dtype=torch.bfloat16) * 0.05

    out = hip_rdna.linear(x, w, b)
    ref = F.linear(x, w, b)
    assert out.shape == (3, 2, 1024)
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)


def test_patch_and_unpatch_model():
    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(4096, 1024, bias=True)
            self.act = nn.SiLU()
            self.fc2 = nn.Linear(1024, 4096, bias=False)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    model = TinyMLP().to(device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn((2, 1, 4096), device="cuda", dtype=torch.bfloat16) * 0.02
    orig_keys = list(model.state_dict().keys())
    orig_w_ptr = model.fc1.weight.data_ptr()

    with torch.no_grad():
        ref = model(x)

    hip_rdna.patch_model(model, verbose=False)
    assert isinstance(model.fc1, nn.Linear)
    assert isinstance(model.fc1, hip_rdna.RDNALinear)
    assert model.fc1.weight.data_ptr() == orig_w_ptr  # 零额外显存拷贝
    assert list(model.state_dict().keys()) == orig_keys

    with torch.no_grad():
        out = model(x)
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)

    hip_rdna.unpatch_model(model, verbose=False)
    assert type(model.fc1) is nn.Linear


def test_hip_graph_capture_and_replay():
    x_static = torch.randn((1, 4096), device="cuda", dtype=torch.bfloat16) * 0.02
    w = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16) * 0.02
    b = torch.randn((4096,), device="cuda", dtype=torch.bfloat16) * 0.05

    # Warmup
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            y_static = hip_rdna.linear(x_static, w, b)
    torch.cuda.current_stream().wait_stream(s)

    # Capture HIP Graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_static = hip_rdna.linear(x_static, w, b)

    # Replay with new input data
    x_new = torch.randn_like(x_static) * 0.02
    x_static.copy_(x_new)
    g.replay()
    torch.cuda.synchronize()

    ref = F.linear(x_new, w, b)
    assert torch.allclose(y_static, ref, atol=1e-2, rtol=1e-2)


def test_autograd_fallback():
    x = torch.randn((2, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn((256, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = hip_rdna.linear(x, w)
    y.sum().backward()
    assert x.grad is not None and w.grad is not None
