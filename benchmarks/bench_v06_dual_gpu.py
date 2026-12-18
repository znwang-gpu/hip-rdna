"""
双 RX 7900 XTX (含南桥 PCIe 3.0 x4 副卡) TP=2 聚合带宽实测:
对比单卡 7900 XTX vs 双卡 TP=2 (含 10us 南桥 Custom AllReduce，全 HIP Graph 录制！)
覆盖 32B / 70B 稠密 W4A16 FFN (Row-Parallel + AllReduce) 和 16-bit FFN！
"""
import statistics
import time
import torch
import hip_rdna

SHAPES = [
    ("32B FFN Down (W4A16)",  27648,  5120, True),
    ("70B FFN Down (W4A16)",  28672,  8192, True),
    ("32B FFN Down (BF16)",   27648,  5120, False),
    ("14B FFN Down (BF16)",   13824,  5120, False),
]


def main():
    assert torch.cuda.device_count() >= 2
    comm = hip_rdna.PCIeAllReduce2GPU(max_bytes=65536)
    assert comm.enabled, "PCIe AllReduce self-test failed"

    dtype = torch.float16
    print("=" * 108)
    print("Dual RX 7900 XTX (GPU1 on Southbridge PCIe 3.0 x4!) TP=2 + Zero-Copy Custom AllReduce (HIP Graph)")
    print("=" * 108)
    print(f"{'Shape (K x N)':<30} | {'M':>2} | {'1x 7900 XTX':>16} | {'2x 7900 XTX TP=2':>18} | {'TP=2 Speedup':>12}")
    print("-" * 108)

    try:
        for label, K, N, is_w4 in SHAPES:
            for M in (1, 4):
                # --- 单卡基线 (GPU0, 构造 4 份旋转池防止 96MB IC 缓存作弊) ---
                w_bytes = (N * K // 2 + 2 * N * (K // 128) * 2) if is_w4 else (N * K * 2)
                copies = max(4, (384 * 1024 * 1024 + w_bytes - 1) // w_bytes)

                x_1g = torch.randn((M, K), device="cuda:0", dtype=dtype) * 0.02
                if is_w4:
                    w_tmp = torch.randn((N, K), device="cuda:0", dtype=dtype) * 0.02
                    qw, sc, zr = hip_rdna.quantize_weight_w4a16(w_tmp, 128)
                    del w_tmp
                    pool_1g = [(qw.clone(), sc.clone(), zr.clone()) for _ in range(copies)]
                    del qw, sc, zr
                else:
                    w_tmp = torch.randn((N, K), device="cuda:0", dtype=dtype) * 0.02
                    pool_1g = [w_tmp.clone() for _ in range(copies)]
                    del w_tmp

                s0 = torch.cuda.Stream(device=0)
                g_1g = torch.cuda.CUDAGraph()
                with torch.cuda.device(0):
                    with torch.cuda.graph(g_1g, stream=s0):
                        for item in pool_1g:
                            if is_w4:
                                y_1g = hip_rdna.linear_w4a16(x_1g, item[0], item[1], item[2], None, 128)
                            else:
                                y_1g = hip_rdna.linear(x_1g, item)
                for _ in range(5):
                    g_1g.replay()
                torch.cuda.synchronize(0)
                t_1g_list = []
                for _ in range(30):
                    t0 = time.perf_counter()
                    g_1g.replay()
                    torch.cuda.synchronize(0)
                    t_1g_list.append((time.perf_counter() - t0) * 1e6 / copies)
                us_1g = statistics.median(t_1g_list)
                bw_1g = (w_bytes + (M * K + M * N) * 2) / (us_1g * 1e-6) / 1e9
                del pool_1g, g_1g, x_1g
                torch.cuda.empty_cache()

                # --- 双卡 TP=2 (Row-Parallel: 每卡 K/2 + 每次后跟 1 次南桥零拷贝 AllReduce!) ---
                Kh = K // 2
                x0 = torch.randn((M, Kh), device="cuda:0", dtype=dtype) * 0.02
                x1 = torch.randn((M, Kh), device="cuda:1", dtype=dtype) * 0.02
                if is_w4:
                    wt0 = torch.randn((N, Kh), device="cuda:0", dtype=dtype) * 0.02
                    qw0, sc0, zr0 = hip_rdna.quantize_weight_w4a16(wt0, 128); del wt0
                    pool0 = [(qw0.clone(), sc0.clone(), zr0.clone()) for _ in range(copies)]; del qw0, sc0, zr0
                    wt1 = torch.randn((N, Kh), device="cuda:1", dtype=dtype) * 0.02
                    qw1, sc1, zr1 = hip_rdna.quantize_weight_w4a16(wt1, 128); del wt1
                    pool1 = [(qw1.clone(), sc1.clone(), zr1.clone()) for _ in range(copies)]; del qw1, sc1, zr1
                else:
                    wt0 = torch.randn((N, Kh), device="cuda:0", dtype=dtype) * 0.02
                    pool0 = [wt0.clone() for _ in range(copies)]; del wt0
                    wt1 = torch.randn((N, Kh), device="cuda:1", dtype=dtype) * 0.02
                    pool1 = [wt1.clone() for _ in range(copies)]; del wt1

                s0 = torch.cuda.Stream(device=0)
                s1 = torch.cuda.Stream(device=1)
                g0 = torch.cuda.CUDAGraph()
                g1 = torch.cuda.CUDAGraph()
                with torch.cuda.device(0):
                    with torch.cuda.graph(g0, stream=s0):
                        for item in pool0:
                            y0 = hip_rdna.linear_w4a16(x0, item[0], item[1], item[2], None, 128) if is_w4 else hip_rdna.linear(x0, item)
                            comm.all_reduce_rank(0, y0, y0)
                with torch.cuda.device(1):
                    with torch.cuda.graph(g1, stream=s1):
                        for item in pool1:
                            y1 = hip_rdna.linear_w4a16(x1, item[0], item[1], item[2], None, 128) if is_w4 else hip_rdna.linear(x1, item)
                            comm.all_reduce_rank(1, y1, y1)

                for _ in range(5):
                    with torch.cuda.device(0): g0.replay()
                    with torch.cuda.device(1): g1.replay()
                torch.cuda.synchronize(0); torch.cuda.synchronize(1)

                t_2g_list = []
                for _ in range(30):
                    t0 = time.perf_counter()
                    with torch.cuda.device(0): g0.replay()
                    with torch.cuda.device(1): g1.replay()
                    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                    t_2g_list.append((time.perf_counter() - t0) * 1e6 / copies)
                us_2g = statistics.median(t_2g_list)
                bw_2g = (w_bytes + (M * K + M * N) * 2) / (us_2g * 1e-6) / 1e9

                print(
                    f"{f'{label} ({K}x{N})':<30} | {M:2d} | "
                    f"{us_1g:6.1f}us {bw_1g:6.0f}G | "
                    f"{us_2g:6.1f}us {bw_2g:7.0f}G | "
                    f"{us_1g/us_2g:11.2f}x"
                )
                del pool0, pool1, g0, g1, x0, x1
                torch.cuda.empty_cache()
    finally:
        comm.close()
    print("=" * 108)


if __name__ == "__main__":
    main()
