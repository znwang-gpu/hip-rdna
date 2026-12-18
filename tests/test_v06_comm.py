import pytest
import torch
import hip_rdna


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires 2 GPUs")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n_elems", [2048, 8192, 2051])  # 含非 8 倍数尾块 2051
@pytest.mark.parametrize("inplace", [False, True])
def test_pcie_allreduce_accuracy(dtype, n_elems, inplace):
    comm = hip_rdna.PCIeAllReduce2GPU(max_bytes=65536)
    assert comm.enabled
    try:
        for _ in range(10):
            x0 = torch.randn(n_elems, device="cuda:0", dtype=dtype)
            x1 = torch.randn(n_elems, device="cuda:1", dtype=dtype)
            ref = x0.cpu() + x1.cpu()
            if inplace:
                o0, o1 = comm.all_reduce_pair(x0, x1)
            else:
                o0, o1 = comm.all_reduce_pair(x0, x1, torch.empty_like(x0), torch.empty_like(x1))
            torch.cuda.synchronize(0); torch.cuda.synchronize(1)
            assert torch.allclose(o0.cpu(), ref, atol=2e-2, rtol=2e-2)
            assert torch.allclose(o1.cpu(), ref, atol=2e-2, rtol=2e-2)
    finally:
        comm.close()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires 2 GPUs")
def test_pcie_allreduce_dual_hip_graph_replay():
    comm = hip_rdna.PCIeAllReduce2GPU(max_bytes=65536)
    assert comm.enabled
    try:
        x0 = torch.randn(2048, device="cuda:0", dtype=torch.bfloat16)
        x1 = torch.randn(2048, device="cuda:1", dtype=torch.bfloat16)
        y0 = torch.empty_like(x0)
        y1 = torch.empty_like(x1)

        s0 = torch.cuda.Stream(device=0)
        s1 = torch.cuda.Stream(device=1)

        # 分别录制 GPU0 与 GPU1 的 HIP Graph（包含连续 4 次 AllReduce）
        g0 = torch.cuda.CUDAGraph()
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.device(0):
            with torch.cuda.graph(g0, stream=s0):
                comm.all_reduce_rank(0, x0, y0)
                comm.all_reduce_rank(0, y0, y0)
        with torch.cuda.device(1):
            with torch.cuda.graph(g1, stream=s1):
                comm.all_reduce_rank(1, x1, y1)
                comm.all_reduce_rank(1, y1, y1)

        # 连续 50 次更改输入并回放双卡图（验证自增 dev_step 零死锁、零脏缓存！）
        for _ in range(50):
            nx0 = torch.randn_like(x0) * 0.25
            nx1 = torch.randn_like(x1) * 0.25
            x0.copy_(nx0)
            x1.copy_(nx1)
            torch.cuda.synchronize(0); torch.cuda.synchronize(1)
            with torch.cuda.device(0):
                g0.replay()
            with torch.cuda.device(1):
                g1.replay()
            torch.cuda.synchronize(0); torch.cuda.synchronize(1)
            # 2 次 AllReduce: (nx0 + nx1) * 2
            ref = (nx0.cpu() + nx1.cpu()) * 2.0
            assert torch.allclose(y0.cpu(), ref, atol=3e-2, rtol=3e-2)
            assert torch.allclose(y1.cpu(), ref, atol=3e-2, rtol=3e-2)
    finally:
        comm.close()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires 2 GPUs")
def test_pcie_allreduce_large_fallback():
    comm = hip_rdna.PCIeAllReduce2GPU(max_bytes=4096)
    try:
        x0 = torch.randn(8192, device="cuda:0", dtype=torch.bfloat16)  # 16 KB > 4 KB -> fallback
        x1 = torch.randn(8192, device="cuda:1", dtype=torch.bfloat16)
        ref = x0.cpu() + x1.cpu()
        o0, o1 = comm.all_reduce_pair(x0, x1)
        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        assert torch.allclose(o0.cpu(), ref, atol=2e-2, rtol=2e-2)
        assert torch.allclose(o1.cpu(), ref, atol=2e-2, rtol=2e-2)
    finally:
        comm.close()
