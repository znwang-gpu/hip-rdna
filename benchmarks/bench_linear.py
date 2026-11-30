"""
hip-rdna 严谨单算子基准测试 (Rotating Cold-Read Weight Pool >= 512 MB)

方法论说明：
- 不使用 flush_buf.zero_()（避免向 Infinity Cache/L2 写入脏缓存行导致普通缓存读触发写回竞争）；
- 为每个 Shape 分配总大小 >= 512 MB 的多份只读权重轮换读取（> 5x RX 7900 XTX 96 MB Infinity Cache），
  精确模拟真实多层大模型 Decode 阶段的冷权重访存行为。

用法:
  python3 benchmarks/bench_linear.py --dtype bf16 --markdown
  python3 benchmarks/bench_linear.py --dtype fp16 --markdown
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import torch
import torch.nn.functional as F

JSON_START = "__BENCH_JSON_START__"
JSON_END = "__BENCH_JSON_END__"

SHAPES = [
    ("GQA KV (8B)",       4096,  1024),
    ("GQA KV (70B)",      8192,  1024),
    ("Attn QKV/O",        4096,  4096),
    ("FFN Gate/Up (8B)",  4096, 14336),
    ("FFN Gate/Up (14B)", 5120, 13824),
    ("FFN Down",         14336,  4096),
]

BATCH_SIZES = [1, 2, 4, 8, 16]


def get_dtype(dtype_str: str) -> torch.dtype:
    return torch.float16 if dtype_str == "fp16" else torch.bfloat16


def build_weight_pool(K: int, N: int, dtype: torch.dtype, pool_mb: int):
    elem_size = torch.tensor([], dtype=dtype).element_size()
    w_bytes = K * N * elem_size
    num_copies = max(4, (pool_mb * 1024 * 1024 + w_bytes - 1) // w_bytes)
    pool = [torch.randn((N, K), device="cuda", dtype=dtype) * 0.02 for _ in range(num_copies)]
    return pool


def bench_rotating_ms(fn, w_pool, warmup: int = 20, iters: int = 80) -> float:
    n = len(w_pool)
    warm = max(warmup, n * 2)
    with torch.no_grad():
        for i in range(warm):
            fn(w_pool[i % n])
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            w = w_pool[i % n]
            starts[i].record()
            fn(w)
            ends[i].record()
        torch.cuda.synchronize()

    return statistics.median([s.elapsed_time(e) for s, e in zip(starts, ends)])


def calc_bytes(M: int, K: int, N: int, elem_size: int) -> int:
    return (M * K + K * N + M * N) * elem_size


def bytes_to_gbps(num_bytes: int, time_ms: float) -> float:
    return num_bytes / (time_ms * 1e-3) / 1e9


def run_worker(backend: str, dtype_str: str, pool_mb: int, warmup: int, iters: int):
    dtype = get_dtype(dtype_str)
    if backend == "hip_rdna":
        import hip_rdna
        op_fn = lambda x, w: hip_rdna.linear(x, w)
    else:
        op_fn = lambda x, w: F.linear(x, w)

    results = {}
    for _, K, N in SHAPES:
        w_pool = build_weight_pool(K, N, dtype, pool_mb)
        for M in BATCH_SIZES:
            x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02
            if backend == "hip_rdna":
                out = op_fn(x, w_pool[0])
                ref = F.linear(x, w_pool[0])
                assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2), f"Mismatch on M={M}, K={K}, N={N}"
            ms = bench_rotating_ms(lambda w, x=x: op_fn(x, w), w_pool, warmup, iters)
            results[f"{M}x{K}x{N}"] = ms
            del x
        del w_pool
        torch.cuda.empty_cache()

    print(f"{JSON_START}{json.dumps(results)}{JSON_END}", flush=True)


def invoke_worker(backend: str, prefer_hipblaslt: int, args) -> dict:
    env = os.environ.copy()
    env["TORCH_BLAS_PREFER_HIPBLASLT"] = str(prefer_hipblaslt)
    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--worker", backend,
        "--dtype", args.dtype,
        "--pool-mb", str(args.pool_mb),
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[Error] worker={backend} 失败:\n{proc.stderr}")
        sys.exit(1)
    out = proc.stdout
    return json.loads(out[out.find(JSON_START) + len(JSON_START):out.find(JSON_END)])


def main():
    parser = argparse.ArgumentParser(description="hip-rdna Rotating-Pool Linear Benchmark")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16"])
    parser.add_argument("--pool-mb", type=int, default=512, help="只读旋转权重池最小总容量 (MB)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--markdown", action="store_true", help="输出可直接贴入 README.md 的 Markdown 表格")
    parser.add_argument("--worker", type=str, default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.worker, args.dtype, args.pool_mb, args.warmup, args.iters)
        return

    dtype = get_dtype(args.dtype)
    elem_size = torch.tensor([], dtype=dtype).element_size()
    props = torch.cuda.get_device_properties(0)

    print("=" * 114)
    print(f"hip-rdna Clean Rotating-Pool Benchmark (Pool >= {args.pool_mb} MB, Zero Dirty Cache Writeback)")
    print(f"GPU: {props.name} (WGPs: {props.multi_processor_count}) | PyTorch: {torch.__version__} | HIP: {getattr(torch.version, 'hip', 'N/A')} | dtype={args.dtype}")
    print("=" * 114)

    print("\n[1/3] 测量 PyTorch rocBLAS   (TORCH_BLAS_PREFER_HIPBLASLT=0)...")
    rb_res = invoke_worker("rocblas", 0, args)
    print("[2/3] 测量 PyTorch hipBLASLt (TORCH_BLAS_PREFER_HIPBLASLT=1)...")
    hl_res = invoke_worker("hipblaslt", 1, args)
    print("[3/3] 测量 hip-rdna          (hip_rdna.linear, 含精度校验)...")
    rd_res = invoke_worker("hip_rdna", 1, args)

    print("\n" + "=" * 114)
    print(
        f"{'Shape (K x N)':<28} | {'M':>2} | "
        f"{'rocBLAS':>14} | {'hipBLASLt':>14} | {'hip-rdna':>14} | "
        f"{'vs rocB':>7} | {'vs hipLt':>8}"
    )
    print("=" * 114)

    md_rows_m1 = []
    md_rows_m8 = []

    for label, K, N in SHAPES:
        print(f"\n>>> {label} (K={K}, N={N}, Weight={K*N*elem_size/(1024**2):.1f} MB)")
        print("-" * 114)
        for M in BATCH_SIZES:
            key = f"{M}x{K}x{N}"
            tb = calc_bytes(M, K, N, elem_size)
            rb_ms, hl_ms, rd_ms = rb_res[key], hl_res[key], rd_res[key]
            rb_g = bytes_to_gbps(tb, rb_ms)
            hl_g = bytes_to_gbps(tb, hl_ms)
            rd_g = bytes_to_gbps(tb, rd_ms)
            sp_rb = rb_ms / rd_ms
            sp_hl = hl_ms / rd_ms

            print(
                f"{f'{label} ({K}x{N})':<28} | {M:2d} | "
                f"{rb_ms*1000:5.1f}us {rb_g:5.0f}G | "
                f"{hl_ms*1000:5.1f}us {hl_g:5.0f}G | "
                f"{rd_ms*1000:5.1f}us {rd_g:5.0f}G | "
                f"{sp_rb:6.2f}x | {sp_hl:7.2f}x"
            )
            if M == 1:
                md_rows_m1.append((label, K, N, rb_ms*1000, rb_g, hl_ms*1000, hl_g, rd_ms*1000, rd_g, min(rb_ms, hl_ms)/rd_ms))
            elif M == 8:
                md_rows_m8.append((label, K, N, rb_ms*1000, rb_g, hl_ms*1000, hl_g, rd_ms*1000, rd_g, min(rb_ms, hl_ms)/rd_ms))

    print("=" * 114)

    if args.markdown:
        for title, rows in [(f"M = 1 ({args.dtype.upper()})", md_rows_m1), (f"M = 8 ({args.dtype.upper()})", md_rows_m8)]:
            print(f"\n### {title}\n")
            print("| Shape (`K × N`) | rocBLAS | hipBLASLt | **hip-rdna** | Speedup vs Best BLAS |")
            print("| :--- | :---: | :---: | :---: | :---: |")
            for label, K, N, rb_u, rb_g, hl_u, hl_g, rd_u, rd_g, sp in rows:
                print(
                    f"| {label} (`{K}×{N}`) | {rb_u:.1f} us ({rb_g:.0f} GB/s) | "
                    f"{hl_u:.1f} us ({hl_g:.0f} GB/s) | **{rd_u:.1f} us ({rd_g:.0f} GB/s)** | **{sp:.2f}x** |"
                )


if __name__ == "__main__":
    main()
