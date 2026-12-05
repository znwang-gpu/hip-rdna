# hip-rdna

High-bandwidth Wave32 HIP operators specifically engineered for consumer & workstation **AMD RDNA GPUs** (RDNA3 `gfx1100`, RDNA3.5 `gfx1151`, RDNA4 `gfx1201`).

Official ROCm operator libraries (`AITER`, Composable Kernel, `hipBLASLt` tuning tables) are heavily optimized for datacenter CDNA GPUs (MI300X/MI350X), leaving consumer RDNA GPUs severely under-utilized during memory-bound LLM decoding (`M = 1..8`, long-context GQA Attention, W4A16 quantization, Sparse MoE, and GatedDeltaNet). **`hip-rdna`** unlocks near-metal GDDR6 bandwidth with lightweight, zero-dependency Wave32 HIP kernels and drop-in PyTorch / HuggingFace integration.

![hip-rdna Benchmarks on RX 7900 XTX](assets/hip_rdna_v04_highlights.png)

---

## Highlights (AMD Radeon RX 7900 XTX, 960 GB/s GDDR6)

- **Brand-New `Qwen4-35B-A3B` (56B Total: 35B MoE + 38.15 GiB PLE) on a Single 24 GB GPU in Pure PyTorch `transformers`**:
  - Streams official BF16 safetensors directly into **21.20 GiB VRAM** (**21.41 GiB** peak) in **39.0s** — quantizes all `40 × 256` experts on GPU to W4A16 while keeping the 128-shard 38.15 GiB PLE N-gram table in host RAM.
  - **End-to-end `model.generate()`**: **`31.76 tok/s`** (**3.17x** faster than eager W4A16 baseline `10.01 tok/s`) with **zero `flash-linear-attention` or `causal-conv1d` dependencies** on ROCm.
  - **Fused Top-8 W4A16 MoE**: **60.6x** (`M=1`, all 40 layers in **1.99 ms**) to **153.2x** (`M=8`, **807 GB/s**) faster than HuggingFace's BF16 expert loop.
  - **Wave32 GatedDeltaNet Decode**: `DeltaRule` **15.9x** (`450.5 → 28.3 us`, 30 layers in **0.85 ms**, bit-exact `max_err = 0.0`) and `Conv1dUpdate` **6.7x** (`180.7 → 26.8 us`, 30 layers in **0.80 ms**).
- **Real HuggingFace `Qwen2.5-7B` (BF16 → W4A16, `StaticCache + HIP Graph`)**:
  - **16-bit Fused**: `31.9 → 52.8 tok/s` (**1.66x**, lossless 16-bit)
  - **W4A16 Fused**: `31.9 → 109.5 tok/s` (**3.44x** speedup, VRAM `14.27 → 5.47 GiB`, quantized on GPU in `0.85s`)
  - **Pure Eager `model.generate()`** (no HIP Graph): `31.0 → 67.5 tok/s` (**2.18x**)
- **64-Layer `Qwen2.5-32B` 4-Bit Backbone (15.44 GiB VRAM, fits on a single 24 GB GPU)**:
  - **Batch = 1**: **`48.5 tok/s`** (**`804.9 GB/s`** full-model end-to-end effective bandwidth — **83.8%** of 960 GB/s theoretical GDDR6 peak)
  - **Batch = 4**: **`166.5 tok/s`** (`690.2 GB/s`)
- **Wave32 Split-KV GQA Decode Attention (`16K–32K` Context)**:
  - Up to **28.5x faster** than HuggingFace `repeat_kv` SDPA and **18.9x faster** than PyTorch native `enable_gqa=True` SDPA.
  - Sustains **729–757 GB/s** on pure GDDR6 (32K, 128 MB KV > 96 MB Infinity Cache) and **878–953 GB/s** at 16K (64 MB KV).
- **Zero-Dependency Streaming AWQ & GPTQ Loader**:
  - Directly loads HuggingFace AWQ (`GEMM`) and GPTQ (`v1` & `v2`) safetensors shards straight into GPU `RDNAW4A16Linear` with **zero 16-bit peak RAM/VRAM overhead** — no `autoawq`, `auto-gptq`, or `accelerate` required.
- **Single-Operator Peak Bandwidth**:
  - **FP16/BF16 `nn.Linear`**: up to **881 GB/s** (**91.8%** of 960 GB/s peak)
  - **W4A16 (`INT4`, `group_size=128`)**: up to **867 GB/s** (`M=1`) and **797 GB/s** (`M=4`) on 32B FFN (`5120×27648`)

---

## Under the Hood

Why does `hip-rdna` achieve **805 GB/s full-model end-to-end bandwidth** (and up to **881 GB/s** single-kernel) where official ROCm libraries stall?

- **Non-Temporal Streaming Loads (`u32x4`) & Infinity Cache Protection**: RX 7900 XTX features a massive 96 MB Infinity Cache (L3). Streaming >100 MB LLM weights with normal loads thrashes L2/L3 and evicts hot activation vectors (`x`). Using `__builtin_nontemporal_load` on 128-bit weight streams alone unlocks **+28.5% pure-read GDDR6 bandwidth** (`708 -> 910 GB/s`) while keeping activations resident in L1/L2.
  *(Note: While benchmarking Triton on RDNA3, we found that Triton's AMD LLVM lowering silently drops `eviction_policy` on all AMD targets — filed upstream as [triton-lang/triton#12966](https://github.com/triton-lang/triton/issues/12966) with a fix PR in progress.)*
- **Native Wave32 `v_dot2_f32_f16` W4A16 & `O(1)` Scalar Accumulation**: Instead of padding skinny `M = 1..8` decode GEMVs to WMMA tile sizes or inflating VGPR pressure with vector accumulators, `w4a16.hip` unpacks 4-bit weights in-register directly into RDNA3 packed FP16 dot-product instructions (`v_dot2_f32_f16`) with scalar accumulation, sustaining high WGP occupancy to hide GDDR6 latency.
- **Direct GPU-Indexed Top-K W4A16 MoE (`moe_w4a16.hip`)**: Eliminates HuggingFace's per-expert Python loop and `.nonzero()` CPU syncs. Launches all Top-8 active experts in a single GPU-indexed Wave32 pass with fused Gate/Up/SwiGLU + weighted accumulation, running all 40 layers of `Qwen4-35B-A3B` routed experts in **1.99 ms** (`M=1`) and reaching **807 GB/s** (`M=8`).
- **Single-Kernel Wave32 GatedDeltaNet + Hyper-Connections + Piecewise HIP Graphs (`gated_deltanet.hip`, `deltanet.py`)**: Replaces PyTorch's 25-kernel recurrent DeltaNet fallback (~420 MB/tok state thrashing across 30 layers) with a single in-place Wave32 kernel (`28.3 us`, 32 VGPRs/thread, coalesced across `D_v`), fuses `causal_conv1d_update`, `RMSNormGated(sigmoid/silu)`, `GroupedRMSNorm(group_size=2048, offset=1.0)`, and 4-stream `Hyper-Connections` (`hc_mix_mean` / `hc_inject_add`), and automatically captures the 29 static `GatedDeltaNet` decoder layers into shared-pool **Piecewise HIP Graphs** to eliminate >3,000 Python `hipLaunchKernel` calls/tok inside standard `model.generate()`.
- **4-Token Pipelined, Zero-LDS Wave32 Split-KV GQA Attention**: Eliminates HuggingFace's `repeat_kv` memory amplification and PyTorch SDPA's poor CU utilization at `M = 1`. Dynamically splits long KV sequences across all 48 WGPs / 96 CUs, overlaps 4-token KV prefetches with register-only Wave32 shuffle online softmax, and reads `seq_lens` directly from GPU memory for zero-sync **HIP Graph** capture.
- **Zero-Concat Fused MLP & Single-Pass Norms**: `swiglu.hip` fuses Gate + Up projections and SiLU gating without concatenating weight tensors, paired with single-pass vectorized `RMSNorm` / `AddRMSNorm` (`rmsnorm.hip`).

---

## Quick Start

### Install

```bash
# Fast build for a single RDNA3 GPU (e.g. RX 7900 XTX):
PYTORCH_ROCM_ARCH=gfx1100 pip install -e . --no-build-isolation
pytest -v
```

> By default `setup.py` compiles natively with `hipcc` (bypassing redundant `hipify`). Override targets via `PYTORCH_ROCM_ARCH=gfx1100` or `HIP_RDNA_ARCH=gfx1100;gfx1151;gfx1201`.

### 1. Lossless 16-Bit Acceleration (`nn.Linear` + Fused `RMSNorm` + Fused `SwiGLU`)

```python
import torch
import hip_rdna
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B", dtype=torch.bfloat16, device_map="cuda"
).eval()

hip_rdna.patch_model(model)
```

### 2. Online W4A16 (INT4) Quantization + Full Fusion

```python
hip_rdna.quantize_model_w4a16(model, group_size=128)
```

### 3. Run `Qwen4-35B-A3B` (56B Total) on a Single 24 GB GPU (+ Turbo Piecewise HIP Graph)

```python
import torch
import hip_rdna

# Streams official BF16 safetensors -> W4A16 MoE on GPU (21.2 GiB) + 38 GiB PLE in host RAM
model = hip_rdna.load_qwen4_w4a16("/path/to/Qwen4-35B/", group_size=128, dtype=torch.bfloat16)

# Enables Wave32 GatedDeltaNet + GroupedRMSNorm + Hyper-Connections + 29/40 Piecewise HIP Graphs
hip_rdna.patch_qwen4_deltanet(model, enable_piecewise_graph=True)
```

Or run the Pelican-on-a-Bicycle SVG end-to-end script directly:

```bash
python3 benchmarks/run_qwen4_pelican.py --model /path/to/Qwen4-35B/ --max-new-tokens 3072
```

### 4. Direct Streaming Load of AWQ / GPTQ Checkpoints (e.g., 32B AWQ on 24 GB GPU)

```python
import torch
import hip_rdna

# No autoawq / auto-gptq / accelerate needed!
model = hip_rdna.load_awq_model("/path/to/Qwen2.5-32B-Instruct-AWQ", dtype=torch.float16)
# Or for GPTQ:
# model = hip_rdna.load_gptq_model("/path/to/model-gptq", dtype=torch.float16)
```

### 5. Wave32 Split-KV GQA Decode Attention

```python
out = hip_rdna.decode_attention_gqa(q, k_cache, v_cache, seq_len=cur_len, seq_lens=seq_lens_gpu)

# Or register directly into HuggingFace transformers:
hip_rdna.register_hf_attention()
model.set_attn_implementation("hip_rdna")
```

---

## Benchmarks

**Test Environment:**
- **GPU**: AMD Radeon RX 7900 XTX (`gfx1100`, 48 WGPs / 96 CUs, 96 MB Infinity Cache, 960 GB/s theoretical GDDR6)
- **Host**: 128 GB DDR4 RAM
- **Software**: PyTorch `2.11.0a0`, ROCm/HIP `7.13`, `transformers` `5.27.0.dev0`

### 1. Real `Qwen4-35B-A3B` (56B Total / 35B MoE) End-to-End & Kernel Breakdown

Measured via `benchmarks/run_qwen4_pelican.py` on a single 24 GB RX 7900 XTX (`model.generate()`, greedy decoding, BF16 official weights streamed to W4A16 MoE + 38.15 GiB PLE in CPU RAM):

#### End-to-End `model.generate()` Progression

| Configuration | Peak VRAM | Throughput (`model.generate()`) | Speedup vs Eager W4 |
| :--- | :---: | :---: | :---: |
| `hip-rdna` W4A16 MoE + `RDNALinear` + `SwiGLU` (HF DeltaNet fallback) | 21.42 GiB | 10.01 tok/s | 1.00x |
| + Wave32 `GatedDeltaNet` (`DeltaRule` + `Conv1d`) + 124 `GroupedRMSNorm` | 21.41 GiB | 14.03 tok/s | 1.40x |
| **`+ Turbo` (30 `GatedNorm` + 81 `HyperConn` + 40 `Router` + 29/40 Piecewise HIP Graphs)** | **21.41 GiB** | **31.76 tok/s** | **3.17x** |

#### Single-Layer Qwen4 Operator Speedups (`BF16`)

| Operator | PyTorch / HF Reference | **hip-rdna Wave32 HIP** | Speedup | Full-Model Cost |
| :--- | :---: | :---: | :---: | :---: |
| W4A16 Top-8 MoE (`E=256, K=2048, I=512`, `M=1`) | 3011.6 us (BF16 loop) | **49.7 us (269 GB/s)** | **60.63x** | 40L = **1.99 ms** |
| W4A16 Top-8 MoE (`E=256, K=2048, I=512`, `M=4`) | 10922.8 us (BF16 loop) | **73.8 us (725 GB/s)** | **148.01x** | 40L = **2.95 ms** |
| W4A16 Top-8 MoE (`E=256, K=2048, I=512`, `M=8`) | 20318.3 us (BF16 loop) | **132.6 us (807 GB/s)** | **153.23x** | 40L = **5.30 ms** |
| `GatedDeltaRule` Decode (`H_k=16, H_v=32, D=128`) | 450.5 us | **28.3 us** (`max_err=0.0`) | **15.9x** | 30L = **0.85 ms** |
| `CausalConv1dUpdate` (`D=8192, W=4`) | 180.7 us | **26.8 us** (`state_err=0.0`) | **6.7x** | 30L = **0.80 ms** |

<details>
<summary><b>Pelican Riding a Bicycle SVG generated live by Qwen4-35B-A3B via hip-rdna v0.5 Turbo (31.76 tok/s)</b></summary>

![Qwen4-35B-A3B Pelican on a Bicycle SVG](assets/pelican_qwen4.svg)

</details>

### 2. Real HuggingFace `Qwen2.5-7B` (BF16) End-to-End Decode

Measured via `benchmarks/bench_v03_e2e.py --model Qwen2.5-7B --dtype bf16` using HuggingFace `StaticCache` + HIP Graph:

| Mode | VRAM | Latency | Throughput | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch Default (16-bit) | 14.27 GiB | 31.40 ms/tok | 31.9 tok/s | 1.00x |
| `hip-rdna` 16-bit Linear | 14.30 GiB | 20.70 ms/tok | 48.3 tok/s | 1.52x |
| **`hip-rdna` 16-bit Fused (+57 RMSNorm + 28 SwiGLU)** | 14.33 GiB | **18.94 ms/tok** | **52.8 tok/s** | **1.66x** |
| `hip-rdna` W4A16 Linear | 5.44 GiB | 10.68 ms/tok | 93.6 tok/s | 2.94x |
| **`hip-rdna` W4A16 Fused (+57 RMSNorm + 28 SwiGLU)** | **5.47 GiB** | **9.13 ms/tok** | **109.5 tok/s** | **3.44x** |

> Pure Eager HuggingFace `model.generate()` (without HIP Graph): `30.97 tok/s` (PyTorch BF16) → `45.73 tok/s` (`hip-rdna` 16-bit, **1.48x**) → **`67.5 tok/s`** (`hip-rdna` W4A16 Fused, **2.18x**).

### 3. Full 64-Layer `Qwen2.5-32B` W4A16 Backbone (15.44 GiB VRAM, FP16, HIP Graph)

Measured via `benchmarks/bench_v03_e2e.py --synthetic-32b --dtype fp16`:

| Mode | Batch=1 Latency | Batch=1 Throughput | Batch=1 Eff. BW | Batch=4 Throughput | Batch=4 Eff. BW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hip-rdna` W4A16 Linear only | 24.58 ms | 40.7 tok/s | 674.5 GB/s | 141.6 tok/s | 586.7 GB/s |
| **`hip-rdna` W4A16 Full Fused** | **20.60 ms** | **48.5 tok/s** | **804.9 GB/s** | **166.5 tok/s** | **690.2 GB/s** |

### 4. Wave32 Split-KV GQA Decode Attention (`benchmarks/bench_v04_attention.py`)

4-token pipelined KV prefetch + zero-LDS Wave32 online softmax + dynamic Split-KV (`B=1, D=128`):

#### BF16

| Model (`H_q/H_kv`) | SeqLen | KV Size | SDPA (`repeat_kv`) | SDPA (`gqa=True`) | **hip-rdna SplitKV** | vs `gqa=True` | vs `repeat_kv` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-7B (`28/4`) | 4096 | 8 MB | 417.4 us (20G) | 280.3 us (30G) | **38.2 us (220 GB/s)** | **7.35x** | **10.94x** |
| Qwen2.5-7B (`28/4`) | 16384 | 32 MB | 1645.0 us (20G) | 1098.5 us (31G) | **75.2 us (446 GB/s)** | **14.62x** | **21.89x** |
| Qwen2.5-7B (`28/4`) | 32768 | 64 MB | 3258.7 us (21G) | 2171.5 us (31G) | **132.8 us (505 GB/s)** | **16.36x** | **24.55x** |
| Llama-3-8B (`32/8`) | 16384 | 64 MB | 1712.0 us (39G) | 1104.4 us (61G) | **76.5 us (878 GB/s)** | **14.44x** | **22.39x** |
| Llama-3-8B (`32/8`) | 32768 | 128 MB* | 3450.5 us (39G) | 2361.6 us (57G) | **179.0 us (750 GB/s)** | **13.20x** | **19.28x** |
| Qwen2.5-32B (`40/8`) | 16384 | 64 MB | 1913.7 us (35G) | 1105.3 us (61G) | **97.0 us (692 GB/s)** | **11.39x** | **19.72x** |
| Qwen2.5-32B (`40/8`) | 32768 | 128 MB* | 3840.0 us (35G) | 2354.5 us (57G) | **184.2 us (729 GB/s)** | **12.78x** | **20.85x** |

#### FP16 Highlights (32K / 16K)

- **Qwen2.5-7B (`28/4`) @ 32K**: `3257.1 us` (`repeat_kv`) / `2163.0 us` (`gqa=True`) → **`114.3 us (587 GB/s)`** (**`28.49x`** / **`18.92x`**)
- **Llama-3-8B (`32/8`) @ 16K**: `1708.8 us` / `1100.6 us` → **`70.5 us (953 GB/s)`** (**`24.25x`** / **`15.62x`**)
- **Llama-3-8B (`32/8`) @ 32K (128 MB\*)**: `3463.1 us` / `2343.2 us` → **`177.3 us (757 GB/s)`** (**`19.54x`** / **`13.22x`**)

*\*Note: 128 MB KV exceeds RX 7900 XTX's 96 MB Infinity Cache, reflecting sustained pure GDDR6 bandwidth (729–757 GB/s); 64 MB KV at 16K benefits from Infinity Cache (up to 953 GB/s).*

### 5. Single-Operator W4A16 (`INT4`, `group_size=128`) Bandwidth (>= 384 MB Rotating Pool)

| Shape (`K × N`) | INT4 Size | FP16 `M=1` | FP16 `M=4` | FP16 `M=8` | BF16 `M=1` | BF16 `M=4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Attn QKV/O 8B (`4096×4096`) | 8.5 MB | **17.0 us (526 GB/s)** | 21.4 us (420 GB/s) | 33.1 us (273 GB/s) | 17.4 us (512 GB/s) | 28.0 us (321 GB/s) |
| FFN Gate/Up 8B (`4096×14336`) | 29.8 MB | **38.5 us (812 GB/s)** | 49.4 us (634 GB/s) | 97.7 us (322 GB/s) | 39.6 us (789 GB/s) | 78.0 us (402 GB/s) |
| FFN Down 8B (`14336×4096`) | 29.8 MB | **39.2 us (798 GB/s)** | 48.4 us (648 GB/s) | 78.5 us (401 GB/s) | 40.1 us (780 GB/s) | 60.0 us (522 GB/s) |
| FFN Gate/Up 32B (`5120×27648`) | 71.7 MB | **86.8 us (867 GB/s)** | **94.6 us (797 GB/s)** | 154.2 us (491 GB/s) | **87.6 us (859 GB/s)** | 119.1 us (634 GB/s) |
| FFN Down 32B (`27648×5120`) | 71.7 MB | **87.5 us (860 GB/s)** | **99.5 us (758 GB/s)** | 172.1 us (440 GB/s) | **88.3 us (852 GB/s)** | 122.7 us (615 GB/s) |

### 6. Single-Operator 16-Bit `nn.Linear` Bandwidth (>= 512 MB Rotating Pool, BF16 `M=1`)

| Shape (`K × N`) | rocBLAS | hipBLASLt | **hip-rdna** | Speedup vs Best BLAS |
| :--- | :---: | :---: | :---: | :---: |
| GQA KV (8B) (`4096×1024`) | 38.6 us (218 GB/s) | 45.9 us (183 GB/s) | **22.5 us (374 GB/s)** | **1.72x** |
| GQA KV (70B) (`8192×1024`) | 59.7 us (281 GB/s) | 49.2 us (341 GB/s) | **29.1 us (578 GB/s)** | **1.69x** |
| Attn QKV/O (`4096×4096`) | 68.9 us (487 GB/s) | 59.4 us (565 GB/s) | **43.2 us (777 GB/s)** | **1.38x** |
| FFN Gate/Up (8B) (`4096×14336`) | 234.2 us (502 GB/s) | 221.9 us (530 GB/s) | **135.4 us (868 GB/s)** | **1.64x** |
| FFN Gate/Up (14B) (`5120×13824`) | 281.4 us (503 GB/s) | 282.9 us (501 GB/s) | **160.7 us (881 GB/s)** | **1.75x** |
| FFN Down (`14336×4096`) | 183.9 us (639 GB/s) | 169.2 us (694 GB/s) | **155.8 us (754 GB/s)** | **1.09x** |

---

## Project Structure

```text
hip-rdna/
├── assets/
│   ├── hip_rdna_v04_highlights.png  # RX 7900 XTX benchmark overview chart
│   └── pelican_qwen4.svg            # Live Qwen4-35B-A3B generated SVG (31.76 tok/s)
├── csrc/
│   ├── common.h                     # Wave32 shuffle, Non-Temporal u32x4, fast BF16/FP16 unpack
│   ├── linear.hip                   # 16-bit Skinny Linear (M=1..8, Bias, Split-K, non-aligned fallback)
│   ├── w4a16.hip                    # W4A16 Dot2-v2 Decode + fast GPU dequantize Prefill fallback
│   ├── rmsnorm.hip                  # Single-pass vectorized RMSNorm & Fused Add+RMSNorm
│   ├── swiglu.hip                   # Zero-concat Fused Gate+Up+SwiGLU (16-bit & W4A16)
│   ├── attention.hip                # 4-token pipelined Wave32 Split-KV GQA Decode Attention
│   ├── moe_w4a16.hip                # GPU-indexed Top-K W4A16 MoE (Gate/Up/SwiGLU + Down + Reduce)
│   ├── gated_deltanet.hip           # GatedDeltaRule, CausalConv1dUpdate, GatedNorm, GroupedRMSNorm, HyperConn
│   └── bindings.cpp                 # TORCH_LIBRARY("hip_rdna", ...) registration
├── hip_rdna/
│   ├── ops.py                       # Linear, RMSNorm, AddRMSNorm, Fused SwiGLU + FakeTensor
│   ├── patch.py                     # Zero-copy RDNALinear, RMSNorm & SwiGLU MLP auto-patcher
│   ├── w4a16.py                     # GPU W4A16 quantizer, RDNAW4A16Linear, quantize_model_w4a16()
│   ├── attention.py                 # decode_attention_gqa() & HuggingFace register_hf_attention()
│   ├── loaders.py                   # Zero-dependency streaming AWQ & GPTQ safetensors loaders
│   ├── moe.py                       # RDNAW4A16Experts & streaming Qwen4-35B-A3B W4A16+CPU-PLE loader
│   └── deltanet.py                  # Qwen4 GatedDeltaNet + HyperConn + 29-layer Piecewise HIP Graph patcher
├── tests/
│   ├── test_linear.py               # 16-bit Linear, edge shapes, patch_model, HIP Graph tests
│   ├── test_w4a16.py                # W4A16 Decode/Prefill, quantization, HIP Graph tests
│   ├── test_v03_fused.py            # RMSNorm, AddRMSNorm, Fused SwiGLU (16-bit & W4A16) tests
│   ├── test_v04.py                  # Split-KV GQA Attention (HIP Graph) & AWQ/GPTQ repack tests
│   └── test_v05_moe.py              # W4A16 MoE & Qwen4 operator accuracy tests
└── benchmarks/
    ├── bench_linear.py              # Clean >=512 MB rotating-pool 16-bit Linear benchmark
    ├── bench_e2e_decoder.py         # 32-layer 8B 16-bit backbone & HF generate() benchmark
    ├── bench_v03_e2e.py             # Full Qwen2.5-7B (HIP Graph) & 64-layer 32B 4-bit benchmark
    ├── bench_v04_attention.py       # 512..32K Split-KV GQA Attention vs PyTorch SDPA benchmark
    └── run_qwen4_pelican.py         # Qwen4-35B-A3B MoE bench + live Pelican SVG e2e script
```

## Roadmap

- [x] **v0.1**: 16-bit Skinny Linear (`M = 1..8`, FP16/BF16, Bias, Split-K, `patch_model`, HIP Graph & `torch.compile`)
- [x] **v0.2**: W4A16 (`INT4`) Non-Temporal `v_dot2_f32_f16` GEMV + fast Prefill dequantizer + `quantize_model_w4a16()`
- [x] **v0.3**: Single-pass `Fused RMSNorm` / `AddRMSNorm` + Zero-concat `Fused Gate+Up+SwiGLU` (16-bit & W4A16) + HF auto-patching
- [x] **v0.4**: Wave32 Split-KV GQA Decode Attention (up to 28.5x vs SDPA) + Zero-dependency streaming AWQ & GPTQ loader
- [x] **v0.5**: Fused Top-K W4A16 MoE (up to 153x vs HF loop) + Wave32 GatedDeltaNet + Grouped RMSNorm + Hyper-Connections + Piecewise HIP Graphs (`Qwen4-35B-A3B` at **31.76 tok/s** on a single 24 GB GPU)
- [ ] **v0.6**: Paged KV Cache Decode Attention, Fused QKV/RoPE, and vLLM / SGLang custom backend plugin
- [ ] **v0.7**: Multi-GPU PCIe Custom AllReduce (dual RX 7900 XTX TP=2)

**Community Benchmarks Wanted** for `gfx1151` (Strix Halo) & `gfx1201` (RX 9070 XT)!

## License

MIT
