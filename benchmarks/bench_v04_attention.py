"""
hip-rdna v0.4 Wave32 Split-KV GQA Decode Attention 基准测试
对比 PyTorch SDPA (HF repeat_kv 方式 & 原生 enable_gqa=True) vs hip_rdna.decode_attention_gqa
"""
import argparse
import math
import statistics
import torch
import torch.nn.functional as F

import hip_rdna

CONFIGS = [
    ("Qwen2.5-7B  (28/4, G=7)", 1, 28, 4, 128),
    ("Llama-3-8B  (32/8, G=4)", 1, 32, 8, 128),
    ("Qwen2.5-32B (40/8, G=5)", 1, 40, 8, 128),
]

SEQ_LENS = [512, 2048, 4096, 8192, 16384, 32768]


def bench_ms(fn, warmup=15, iters=60):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ed = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            st[i].record(); fn(); ed[i].record()
        torch.cuda.synchronize()
    return statistics.median([a.elapsed_time(b) for a, b in zip(st, ed)])


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    B, H_kv, S, D = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, n_rep, S, D).reshape(B, H_kv * n_rep, S, D)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="bf16", choices=["fp16", "bf16"])
    args = p.parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    print("=" * 110)
    print(f"hip-rdna v0.4 Split-KV GQA Decode Attention Benchmark | {torch.cuda.get_device_name(0)} | dtype={args.dtype}")
    print("=" * 110)

    for label, B, H_q, H_kv, D in CONFIGS:
        G = H_q // H_kv
        scale = 1.0 / math.sqrt(D)
        print(f"\n>>> {label} | B={B}, H_q={H_q}, H_kv={H_kv}, D={D}")
        print("-" * 110)
        print(f"{'SeqLen':>8} | {'KV MB':>6} | {'SDPA (repeat_kv)':>17} | {'SDPA (gqa=True)':>16} | {'hip-rdna SplitKV':>17} | {'vs gqa':>7} | {'vs rep':>7}")
        print("-" * 110)

        for S in SEQ_LENS:
            q = torch.randn((B, H_q, 1, D), device="cuda", dtype=dtype) * 0.2
            k = torch.randn((B, H_kv, S, D), device="cuda", dtype=dtype) * 0.2
            v = torch.randn((B, H_kv, S, D), device="cuda", dtype=dtype) * 0.2
            kv_bytes = 2 * B * H_kv * S * D * 2
            kv_mb = kv_bytes / (1024 ** 2)

            # 精度检查
            out = hip_rdna.decode_attention_gqa(q, k, v, seq_len=S, scale=scale)
            ref = F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=True)
            assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)

            ms_rep = bench_ms(lambda: F.scaled_dot_product_attention(q, repeat_kv(k, G), repeat_kv(v, G), scale=scale))
            ms_gqa = bench_ms(lambda: F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=True))
            ms_rd  = bench_ms(lambda: hip_rdna.decode_attention_gqa(q, k, v, seq_len=S, scale=scale))

            bw_rep = kv_bytes / (ms_rep * 1e-3) / 1e9
            bw_gqa = kv_bytes / (ms_gqa * 1e-3) / 1e9
            bw_rd  = kv_bytes / (ms_rd  * 1e-3) / 1e9

            print(
                f"{S:8d} | {kv_mb:6.1f} | "
                f"{ms_rep*1000:7.1f}us {bw_rep:5.0f}G | "
                f"{ms_gqa*1000:6.1f}us {bw_gqa:5.0f}G | "
                f"{ms_rd*1000:7.1f}us {bw_rd:5.0f}G | "
                f"{ms_gqa/ms_rd:6.2f}x | {ms_rep/ms_rd:6.2f}x"
            )
            del q, k, v
            torch.cuda.empty_cache()

    print("=" * 110)


if __name__ == "__main__":
    main()
