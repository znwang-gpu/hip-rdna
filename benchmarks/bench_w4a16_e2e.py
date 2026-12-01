"""
hip-rdna v0.2 W4A16 端到端实测脚本

1) 测真实本地 HuggingFace 模型（三档同台：PyTorch 16-bit vs hip-rdna 16-bit vs hip-rdna W4A16 4-bit）：
   python3 benchmarks/bench_w4a16_e2e.py --model /home/mytritontest/model/Qwen2.5-7B/ --dtype fp16 --max-new-tokens 128
   python3 benchmarks/bench_w4a16_e2e.py --model /home/mytritontest/model/Qwen2.5-7B/ --dtype bf16 --max-new-tokens 128

2) 零下载直接测 64 层 Qwen2.5-32B 规模 4-bit 模型 (~16 GiB，24GB 7900 XTX 单卡直跑!)：
   python3 benchmarks/bench_w4a16_e2e.py --synthetic-32b --dtype fp16 --batch-size 1
   python3 benchmarks/bench_w4a16_e2e.py --synthetic-32b --dtype fp16 --batch-size 4
"""
import argparse
import statistics
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

import hip_rdna


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


def make_w4_linear(in_f: int, out_f: int, dtype: torch.dtype, group_size: int = 128) -> hip_rdna.RDNAW4A16Linear:
    # 逐层直接生成 4-bit 权重，避免先分配 64GB FP16 OOM
    w = torch.randn((out_f, in_f), device="cuda", dtype=dtype) * 0.02
    qw, sc, zr = hip_rdna.quantize_weight_w4a16(w, group_size=group_size)
    del w
    return hip_rdna.RDNAW4A16Linear(in_f, out_f, qw, sc, zr, None, group_size)


class Qwen32BW4Block(nn.Module):
    """Qwen2.5-32B 真实单层维度: hidden=5120, kv=1024, inter=27648"""
    def __init__(self, dtype: torch.dtype, group_size: int = 128):
        super().__init__()
        self.norm1 = RMSNorm(5120).to(device="cuda", dtype=dtype)
        self.q_proj = make_w4_linear(5120, 5120, dtype, group_size)
        self.k_proj = make_w4_linear(5120, 1024, dtype, group_size)
        self.v_proj = make_w4_linear(5120, 1024, dtype, group_size)
        self.o_proj = make_w4_linear(5120, 5120, dtype, group_size)
        self.norm2 = RMSNorm(5120).to(device="cuda", dtype=dtype)
        self.gate_proj = make_w4_linear(5120, 27648, dtype, group_size)
        self.up_proj = make_w4_linear(5120, 27648, dtype, group_size)
        self.down_proj = make_w4_linear(27648, 5120, dtype, group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q = self.q_proj(h)
        _ = self.k_proj(h)
        _ = self.v_proj(h)
        x = x + self.o_proj(q)
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


def run_synthetic_32b(args):
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    print(f"逐层构建 {args.num_layers} 层 Qwen2.5-32B W4A16 模型 ({args.dtype}, batch={args.batch_size})...")
    blocks = []
    for _ in range(args.num_layers):
        blocks.append(Qwen32BW4Block(dtype, group_size=128))
    model = nn.Sequential(*blocks).eval()
    torch.cuda.empty_cache()

    total_bytes = sum(b.numel() * b.element_size() for b in model.buffers()) + sum(p.numel() * p.element_size() for p in model.parameters())
    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"32B 4-bit 权重显存: {total_bytes / (1024**3):.2f} GiB | 当前已占 VRAM: {vram_gb:.2f} GiB")

    x = torch.randn((args.batch_size, 1, 5120), device="cuda", dtype=dtype) * 0.02

    # Eager
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)
        torch.cuda.synchronize()
        st = [torch.cuda.Event(enable_timing=True) for _ in range(25)]
        ed = [torch.cuda.Event(enable_timing=True) for _ in range(25)]
        for i in range(25):
            st[i].record(); _ = model(x); ed[i].record()
        torch.cuda.synchronize()
    eager_ms = statistics.median([s.elapsed_time(e) for s, e in zip(st, ed)])

    # HIP Graph
    x_s = x.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(5):
            y_s = model(x_s)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        y_s = model(x_s)
    st = [torch.cuda.Event(enable_timing=True) for _ in range(40)]
    ed = [torch.cuda.Event(enable_timing=True) for _ in range(40)]
    for i in range(40):
        st[i].record(); g.replay(); ed[i].record()
    torch.cuda.synchronize()
    graph_ms = statistics.median([a.elapsed_time(b) for a, b in zip(st, ed)])

    print("\n" + "=" * 86)
    print(f"Qwen2.5-32B ({args.num_layers}L W4A16, {args.dtype.upper()}, Batch={args.batch_size})")
    print("-" * 86)
    for tag, ms in [("hip-rdna W4A16 (Eager)", eager_ms), ("hip-rdna W4A16 (HIP Graph)", graph_ms)]:
        tok_s = (args.batch_size * 1000.0) / ms
        bw = (total_bytes / (ms * 1e-3)) / 1e9
        print(f"{tag:<30} | {ms:7.2f} ms/step | {tok_s:6.1f} tok/s | {bw:6.1f} GB/s")
    print("=" * 86)


def run_hf_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    print(f"加载真实 HuggingFace 模型: {args.model} ({args.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="cuda").eval()
    prompt = "Explain why non-temporal memory loads improve LLM decoding bandwidth on AMD RDNA3 GPUs:"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    def measure(tag):
        vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=16, do_sample=False)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        gen_toks = out.shape[1] - inputs["input_ids"].shape[1]
        tps = gen_toks / dt
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"[{tag:<20}] VRAM: {vram_gb:5.2f} GiB | {gen_toks} toks in {dt:5.2f}s => {tps:6.2f} tok/s")
        return tps, text

    # 1. PyTorch 默认 16-bit
    tps_pt, txt_pt = measure("PyTorch 16-bit")

    # 2. hip-rdna v0.1 16-bit
    hip_rdna.patch_model(model, verbose=True)
    tps_v1, _ = measure("hip-rdna 16-bit")

    # 3. hip-rdna v0.2 W4A16 (先还原再在线 4-bit 量化)
    hip_rdna.unpatch_model(model, verbose=False)
    t_q0 = time.perf_counter()
    hip_rdna.quantize_model_w4a16(model, group_size=128, verbose=True)
    print(f"  -> 在线量化耗时: {time.perf_counter() - t_q0:.2f}s")
    tps_w4, txt_w4 = measure("hip-rdna W4A16")

    print("\n" + "=" * 80)
    print(f"汇总加速比: hip-rdna 16-bit = {tps_v1/tps_pt:.2f}x | hip-rdna W4A16 = {tps_w4/tps_pt:.2f}x (vs PyTorch 16-bit)")
    print("=" * 80)
    print("\n[W4A16 生成文本抽查（前 240 字符）]:")
    print(txt_w4[:240].replace("\n", " "))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--model", type=str, default="", help="本地/HF 模型路径")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--synthetic-32b", action="store_true", help="零下载跑 64 层 Qwen2.5-32B 4-bit 端到端")
    parser.add_argument("--num-layers", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    if args.synthetic_32b:
        run_synthetic_32b(args)
    elif args.model:
        run_hf_model(args)
    else:
        print("请指定 --model <路径> 或 --synthetic-32b")


if __name__ == "__main__":
    main()
