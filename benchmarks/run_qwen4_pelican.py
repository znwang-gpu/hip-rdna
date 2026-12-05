"""
Qwen4-35B-A3B (56B total: 35B MoE + 38.15 GiB PLE) on a single 24 GB AMD RX 7900 XTX.

1) 单层 256-Expert Top-8 W4A16 MoE 算子对比:
   python3 benchmarks/run_qwen4_pelican.py --bench-moe

2) 完整端到端加载 + Turbo 加速 + 鹈鹕骑自行车 SVG 生成:
   python3 benchmarks/run_qwen4_pelican.py --model /path/to/Qwen4-35B/ --max-new-tokens 3072
"""
import argparse
import re
import statistics
import time
import torch
import torch.nn.functional as F

import hip_rdna


def bench_moe_op():
    dtype = torch.bfloat16
    E, K, I, top_k = 256, 2048, 512, 8
    w1 = torch.randn((E, 2 * I, K), device="cuda", dtype=dtype) * 0.02
    w2 = torch.randn((E, K, I), device="cuda", dtype=dtype) * 0.02
    w1_qw, w1_s, w1_z = hip_rdna.quantize_3d_experts_w4a16(w1, 128)
    w2_qw, w2_s, w2_z = hip_rdna.quantize_3d_experts_w4a16(w2, 128)

    def hf_ref_loop(x, topk_i, topk_w):
        out = torch.zeros_like(x)
        mask = F.one_hot(topk_i, num_classes=E + 1).permute(2, 1, 0)
        hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hits:
            ei = e[0]
            if ei == E:
                continue
            pos, tok = torch.where(mask[ei])
            g, u = F.linear(x[tok], w1[ei]).chunk(2, dim=-1)
            h = F.linear(F.silu(g) * u, w2[ei]) * topk_w[tok, pos, None]
            out.index_add_(0, tok, h.to(out.dtype))
        return out

    def bench_us(fn, warmup=10, iters=50):
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            st = [torch.cuda.Event(True) for _ in range(iters)]
            ed = [torch.cuda.Event(True) for _ in range(iters)]
            for i in range(iters):
                st[i].record(); fn(); ed[i].record()
            torch.cuda.synchronize()
        return statistics.median([a.elapsed_time(b) * 1000.0 for a, b in zip(st, ed)])

    print("=" * 96)
    print(f"Qwen4-35B-A3B 单层路由专家 MoE (E={E}, Top-{top_k}, K={K}, I={I}, BF16) 算子对比")
    print("=" * 96)
    for M in (1, 4, 8):
        x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02
        topk_i = torch.randint(0, E, (M, top_k), device="cuda", dtype=torch.int64)
        topk_w = F.softmax(torch.randn((M, top_k), device="cuda", dtype=torch.float32), dim=-1).to(dtype)

        t_ref = bench_us(lambda: hf_ref_loop(x, topk_i, topk_w), 5, 20)
        t_hip = bench_us(lambda: hip_rdna.fused_moe_w4a16(x, w1_qw, w1_s, w1_z, w2_qw, w2_s, w2_z, topk_i, topk_w, 128))
        # 每 token 读取 top_k 个专家的 4-bit 权重 + scales/zeros
        active_bytes = M * top_k * (3 * K * I * 0.5 + 3 * K * I / 128 * 4)
        gbps = active_bytes / (t_hip * 1e-6) / 1e9
        print(f"M={M:2d} | HF BF16 Loop: {t_ref:7.1f} us | hip-rdna W4A16 MoE: {t_hip:5.1f} us ({gbps:5.0f} GB/s) | Speedup: {t_ref/t_hip:6.2f}x | 40L 合计: {t_hip*40/1000:.2f} ms")


def run_pelican(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = hip_rdna.load_qwen4_w4a16(
        args.model,
        group_size=128,
        dtype=torch.bfloat16,
        quantize_non_expert_linear=False,
    )
    if not args.no_turbo:
        hip_rdna.patch_qwen4_deltanet(model, enable_piecewise_graph=not args.no_graph)

    prompt_text = (
        "Generate a clean, detailed SVG illustration of a pelican riding a bicycle. Output only the SVG code."
        if args.detailed
        else "Generate a clean, concise SVG illustration of a pelican riding a bicycle. Keep it under 1500 tokens and output only the SVG code."
    )
    messages = [{"role": "user", "content": prompt_text}]
    try:
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=args.thinking
        )
    except TypeError:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if not args.thinking:
            prompt += "<think>\n</think>\n"

    inputs = tok(prompt, return_tensors="pt").to("cuda")
    print(f"\n[Prompt tokens]: {inputs['input_ids'].shape[1]} | 开始生成鹈鹕骑自行车 SVG...")

    with torch.no_grad():
        # Warmup 3 tokens（触发状态对齐 + 29 层分段 HIP Graph 自动录制）
        _ = model.generate(**inputs, max_new_tokens=3, do_sample=False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    text = tok.decode(gen_ids, skip_special_tokens=True)
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print("\n" + "=" * 72)
    print(f"Total Generated: {len(gen_ids)} tokens in {dt:.2f} s")
    print(f"Avg Throughput : {len(gen_ids) / dt:.2f} tok/s")
    print(f"Peak VRAM      : {peak_vram:.2f} GiB")
    print("=" * 72)

    m = re.search(r"<svg[\s\S]*?</svg>", text)
    if m:
        with open(args.out_svg, "w") as f:
            f.write(m.group(0))
        print(f"✅ 完整 SVG 已保存到 {args.out_svg} ({len(m.group(0))} chars)")
    else:
        print("⚠️ 未检测到完整 </svg> 闭合标签，输出末尾:\n", text[-500:])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench-moe", action="store_true", help="运行单层 Qwen4 MoE W4A16 算子基准")
    p.add_argument("--model", type=str, default="", help="Qwen4-35B-A3B 本地模型目录")
    p.add_argument("--max-new-tokens", type=int, default=3072)
    p.add_argument("--thinking", action="store_true", help="启用 <think> 思考模式")
    p.add_argument("--detailed", action="store_true", help="生成含背景的更详细 SVG（建议配合 --max-new-tokens 4096）")
    p.add_argument("--no-turbo", action="store_true", help="关闭 GatedDeltaNet + HyperConn 融合")
    p.add_argument("--no-graph", action="store_true", help="关闭 29 层分段 HIP Graph")
    p.add_argument("--out-svg", type=str, default="pelican_qwen4.svg")
    args = p.parse_args()

    if args.bench_moe:
        bench_moe_op()
    elif args.model:
        run_pelican(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
