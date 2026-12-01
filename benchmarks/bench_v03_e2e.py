"""
hip-rdna v0.3 端到端全融合对比测试 (Linear + W4A16 + Fused RMSNorm + Fused SwiGLU)

1) 真实 Qwen2.5-7B (StaticCache + HIP Graph & 真实 generate 对比):
   python3 benchmarks/bench_v03_e2e.py --model /home/mytritontest/model/Qwen2.5-7B/ --dtype bf16

2) 合成 64 层 Qwen2.5-32B 4-bit (含 Fused RMSNorm + Fused SwiGLU, HIP Graph):
   python3 benchmarks/bench_v03_e2e.py --synthetic-32b --dtype fp16 --batch-size 1
"""
import argparse
import statistics
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

import hip_rdna


def bench_hf_decode_graph(model, dtype, tag: str) -> float:
    from transformers import StaticCache
    cache = StaticCache(config=model.config, max_batch_size=1, max_cache_len=256, device="cuda", dtype=dtype)
    input_ids = torch.tensor([[100]], device="cuda")
    cache_pos = torch.tensor([32], device="cuda")

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(3):
            out = model(input_ids=input_ids, past_key_values=cache, cache_position=cache_pos, use_cache=True)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        out = model(input_ids=input_ids, past_key_values=cache, cache_position=cache_pos, use_cache=True)

    st = [torch.cuda.Event(enable_timing=True) for _ in range(40)]
    ed = [torch.cuda.Event(enable_timing=True) for _ in range(40)]
    for i in range(40):
        st[i].record(); g.replay(); ed[i].record()
    torch.cuda.synchronize()
    ms = statistics.median([a.elapsed_time(b) for a, b in zip(st, ed)])
    vram = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[{tag:<30}] VRAM: {vram:5.2f} GiB | {ms:6.2f} ms/tok => {1000.0/ms:6.1f} tok/s")
    return ms


def run_hf_bench(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    print(f"加载模型: {args.model} ({args.dtype})...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="cuda").eval()

    print("\n=== 1. HIP Graph 纯 Decode 吞吐对决 (消除 Python CPU 调度瓶颈) ===")
    ms_pt = bench_hf_decode_graph(model, dtype, "PyTorch Default (16-bit)")

    hip_rdna.patch_model(model, fuse_rmsnorm=False, fuse_swiglu=False, verbose=False)
    ms_v1 = bench_hf_decode_graph(model, dtype, "hip-rdna v0.1 (16-bit Lin)")

    hip_rdna.patch_fused_modules(model, fuse_rmsnorm=True, fuse_swiglu=True, verbose=True)
    ms_v3_16 = bench_hf_decode_graph(model, dtype, "hip-rdna v0.3 (16-bit Fused)")

    hip_rdna.unpatch_model(model, verbose=False)
    hip_rdna.quantize_model_w4a16(model, group_size=128, fuse_rmsnorm=False, fuse_swiglu=False, verbose=False)
    ms_v2 = bench_hf_decode_graph(model, dtype, "hip-rdna v0.2 (W4A16 Lin)")

    hip_rdna.patch_fused_modules(model, fuse_rmsnorm=True, fuse_swiglu=True, verbose=True)
    ms_v3_w4 = bench_hf_decode_graph(model, dtype, "hip-rdna v0.3 (W4A16 Fused)")

    print("\n" + "=" * 86)
    print(f"16-bit 加速: v0.1={ms_pt/ms_v1:.2f}x -> v0.3 Fused={ms_pt/ms_v3_16:.2f}x")
    print(f"W4A16  加速: v0.2={ms_pt/ms_v2:.2f}x -> v0.3 Fused={ms_pt/ms_v3_w4:.2f}x (v0.3 vs v0.2 = {ms_v2/ms_v3_w4:.2f}x)")
    print("=" * 86)

    # 抽查真实文本生成质量
    inputs = tok("Explain why fused SwiGLU and RMSNorm speed up LLM decoding:", return_tensors="pt").to("cuda")
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    gen_txt = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\n[v0.3 W4A16 Eager generate]: 96 toks in {dt:.2f}s ({96/dt:.1f} tok/s)")
    print(f"[生成文本抽查]: {gen_txt[:220]}")


class Qwen32BFusedW4Block(nn.Module):
    def __init__(self, hidden=5120, kv=1024, inter=27648, dtype=torch.float16):
        super().__init__()
        self.norm1_w = nn.Parameter(torch.ones(hidden, device="cuda", dtype=dtype))
        self.norm2_w = nn.Parameter(torch.ones(hidden, device="cuda", dtype=dtype))
        def mk(in_f, out_f):
            w = torch.randn((out_f, in_f), device="cuda", dtype=dtype) * 0.02
            qw, s, z = hip_rdna.quantize_weight_w4a16(w, 128)
            del w
            return hip_rdna.RDNAW4A16Linear(in_f, out_f, qw, s, z, None, 128)
        self.q = mk(hidden, hidden)
        self.k = mk(hidden, kv)
        self.v = mk(hidden, kv)
        self.o = mk(hidden, hidden)
        self.gate = mk(hidden, inter)
        self.up = mk(hidden, inter)
        self.down = mk(inter, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = hip_rdna.rmsnorm(x, self.norm1_w, 1e-6)
        q = self.q(h); _ = self.k(h); _ = self.v(h)
        h2, x = hip_rdna.fused_add_rmsnorm(self.o(q), x, self.norm2_w, 1e-6)
        mid = hip_rdna.fused_swiglu_w4a16(
            h2, self.gate.qweight, self.gate.scales, self.gate.zeros,
            self.up.qweight, self.up.scales, self.up.zeros, 128
        )
        return x + self.down(mid)


def run_synthetic_32b(args):
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    print(f"构建 64 层 Qwen2.5-32B v0.3 全融合 W4A16 模型 ({args.dtype}, batch={args.batch_size})...")
    blocks = nn.Sequential(*[Qwen32BFusedW4Block(dtype=dtype) for _ in range(64)]).eval()
    torch.cuda.empty_cache()
    total_bytes = sum(b.numel() * b.element_size() for b in blocks.buffers()) + sum(p.numel() * p.element_size() for p in blocks.parameters())
    print(f"32B 4-bit 权重显存: {total_bytes / (1024**3):.2f} GiB | VRAM: {torch.cuda.memory_allocated() / (1024**3):.2f} GiB")

    x = torch.randn((args.batch_size, 1, 5120), device="cuda", dtype=dtype) * 0.02
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(5):
            y = blocks(x)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        y = blocks(x)

    st = [torch.cuda.Event(enable_timing=True) for _ in range(40)]
    ed = [torch.cuda.Event(enable_timing=True) for _ in range(40)]
    for i in range(40):
        st[i].record(); g.replay(); ed[i].record()
    torch.cuda.synchronize()
    ms = statistics.median([a.elapsed_time(b) for a, b in zip(st, ed)])
    tok_s = args.batch_size * 1000.0 / ms
    bw = total_bytes / (ms * 1e-3) / 1e9
    print(f"\n=> Qwen2.5-32B v0.3 全融合 W4A16 (HIP Graph, Batch={args.batch_size}): {ms:.2f} ms/step | {tok_s:.1f} tok/s | {bw:.1f} GB/s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="bf16", choices=["fp16", "bf16"])
    p.add_argument("--model", default="")
    p.add_argument("--synthetic-32b", action="store_true")
    p.add_argument("--batch-size", type=int, default=1)
    args = p.parse_args()
    if args.synthetic_32b:
        run_synthetic_32b(args)
    elif args.model:
        run_hf_bench(args)
    else:
        print("请指定 --model <路径> 或 --synthetic-32b")


if __name__ == "__main__":
    main()
