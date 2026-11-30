"""
端到端大模型 Decode (M=1 / M=4) 吞吐对比：PyTorch 默认 vs hip-rdna (含 Eager & HIP Graph)

1) 零下载直接跑 Llama-3-8B 规模 (32 层, ~14GB BF16 权重) 真实线性层+MLP 栈:
   python3 benchmarks/bench_e2e_decoder.py --dtype bf16 --batch-size 1

2) 也可以直接传本地或 HuggingFace 模型路径测试真实文本生成:
   python3 benchmarks/bench_e2e_decoder.py --model /path/to/Qwen2.5-7B-Instruct --max-new-tokens 128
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


class LlamaLikeBlock(nn.Module):
    """Llama-3-8B 真实维度 Decoder Block (不含长上下文 KV Attention，专注测量全模型主干吞吐)"""
    def __init__(self, hidden: int = 4096, kv_dim: int = 1024, inter: int = 14336):
        super().__init__()
        self.norm1 = RMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_dim, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

        self.norm2 = RMSNorm(hidden)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q = self.q_proj(h)
        _ = self.k_proj(h)
        _ = self.v_proj(h)
        x = x + self.o_proj(q)

        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


def bench_eager(model: nn.Module, x: torch.Tensor, warmup: int = 5, iters: int = 30) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            _ = model(x)
            ends[i].record()
        torch.cuda.synchronize()
    return statistics.median([s.elapsed_time(e) for s, e in zip(starts, ends)])


def bench_hip_graph(model: nn.Module, x: torch.Tensor, warmup: int = 5, iters: int = 50) -> float:
    x_static = x.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(warmup):
            y_static = model(x_static)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        y_static = model(x_static)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        g.replay()
        ends[i].record()
    torch.cuda.synchronize()
    return statistics.median([s.elapsed_time(e) for s, e in zip(starts, ends)])


def run_synthetic_8b(args):
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    print(f"构建 {args.num_layers} 层 Llama-3-8B 架构模型 ({args.dtype}, batch={args.batch_size})...")
    model = nn.Sequential(
        *[LlamaLikeBlock(4096, 1024, 14336) for _ in range(args.num_layers)]
    ).to(device="cuda", dtype=dtype).eval()

    total_params = sum(p.numel() for p in model.parameters())
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"模型参数量: {total_params / 1e9:.2f}B | 权重显存: {total_bytes / (1024**3):.2f} GiB")

    x = torch.randn((args.batch_size, 1, 4096), device="cuda", dtype=dtype) * 0.02

    # 1. PyTorch 默认
    pt_eager_ms = bench_eager(model, x)
    pt_graph_ms = bench_hip_graph(model, x)

    # 2. hip-rdna
    hip_rdna.patch_model(model, verbose=True)
    rdna_eager_ms = bench_eager(model, x)
    rdna_graph_ms = bench_hip_graph(model, x)

    def fmt(name, ms, base_ms):
        tok_s = (args.batch_size * 1000.0) / ms
        bw = (total_bytes / (ms * 1e-3)) / 1e9
        return f"{name:<32} | {ms:7.2f} ms/step | {tok_s:6.1f} tok/s | {bw:6.1f} GB/s | {base_ms/ms:5.2f}x"

    print("\n" + "=" * 92)
    print(f"{'Mode':<32} | {'Latency':>15} | {'Throughput':>12} | {'Eff. BW':>11} | {'Speedup'}")
    print("-" * 92)
    print(fmt("PyTorch Default (Eager)", pt_eager_ms, pt_eager_ms))
    print(fmt("PyTorch Default (HIP Graph)", pt_graph_ms, pt_eager_ms))
    print(fmt("hip-rdna (Eager)", rdna_eager_ms, pt_eager_ms))
    print(fmt("hip-rdna (HIP Graph)", rdna_graph_ms, pt_eager_ms))
    print("=" * 92)
    print(f"=> HIP Graph 下端到端加速比: {pt_graph_ms / rdna_graph_ms:.2f}x (Eager: {pt_eager_ms / rdna_eager_ms:.2f}x)")


def run_hf_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    print(f"加载 HuggingFace 模型: {args.model} ({args.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="cuda").eval()
    inputs = tokenizer("Explain how AMD RDNA3 Infinity Cache works in detail:", return_tensors="pt").to("cuda")

    def measure(tag):
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=16, do_sample=False)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        gen_toks = out.shape[1] - inputs["input_ids"].shape[1]
        print(f"[{tag:<16}] 生成 {gen_toks} tokens 耗时 {dt:.2f}s => {gen_toks / dt:.2f} tok/s")
        return gen_toks / dt

    tps_base = measure("PyTorch Default")
    hip_rdna.patch_model(model, verbose=True)
    tps_rdna = measure("hip-rdna")
    print(f"=> 真实模型端到端加速比: {tps_rdna / tps_base:.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16"])
    parser.add_argument("--num-layers", type=int, default=32, help="合成 8B 模型层数 (32 层 ≈ 14GB 权重)")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--model", type=str, default="", help="可选：真实 HF/本地模型路径")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    if args.model:
        run_hf_model(args)
    else:
        run_synthetic_8b(args)


if __name__ == "__main__":
    main()
