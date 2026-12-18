# hip-rdna

High-bandwidth Wave32 HIP operators specifically engineered for consumer & workstation **AMD RDNA GPUs** (RDNA3 `gfx1100`, RDNA3.5 `gfx1151`, RDNA4 `gfx1201`).

Official ROCm operator libraries (`AITER`, Composable Kernel, `hipBLASLt` tuning tables) are heavily optimized for datacenter CDNA GPUs (MI300X/MI350X), leaving consumer RDNA GPUs severely under-utilized during memory-bound LLM decoding (`M = 1..8`, long-context GQA Attention, W4A16 quantization, Sparse MoE, GatedDeltaNet, and consumer multi-GPU PCIe communication). **`hip-rdna`** unlocks near-metal GDDR6 bandwidth with lightweight, zero-dependency Wave32 HIP kernels and drop-in PyTorch / HuggingFace integration.

![hip-rdna Benchmarks on RX 7900 XTX](assets/hip_rdna_v04_highlights.png)

---

## Highlights (AMD Radeon RX 7900 XTX, 960 GB/s GDDR6)

- **Consumer Dual-GPU Zero-Copy Southbridge PCIe AllReduce (`hip_rdna.comm`, No P2P / PCIe 3.0 x4)**:
  - Cuts 4 KB Decode AllReduce across a `3.3 GB/s` non-P2P Southbridge PCIe Gen3 x4 link from **`295.1 us → 10.0 us` (`29.4x` faster)** — all 80 AllReduces across 40 layers take just **`0.80 ms/tok`**.
  - GPU-side self-incrementing step counters enable **zero-CPU dual-GPU HIP Graph replay**; supports both single-process (`hipHostMallocCoherent`) and multi-process POSIX SHM (`torchrun`), with built-in startup self-test and automatic fallback for large Prefill tensors.
  - Sustains **`1,575 GB/s` (`1.78x`)** on 32B BF16 FFN and **`1,312 GB/s` (`1.74x`)** on 70B W4A16 FFN across dual RX 7900 XTXs (with GPU 1 on the Southbridge!).
- **`Qwen4-35B-A3B` (56B Total: 35B MoE + 38.15 GiB PLE) in Pure PyTorch (`10.01 → 121.41 tok/s`, `12.13x`)**:
  - **Single 24 GB RX 7900 XTX**: streams official BF16 safetensors into **19.3 GiB VRAM** (+ 38.15 GiB PLE in host RAM) and reaches **`67.57 tok/s`** (`14.80 ms/tok`) via W4A16 MoE + Wave32 GatedDeltaNet + `D=256` Static-KV QSA + 38-layer Mega-HIP-Graph.
  - **Dual RX 7900 XTX TP=2 + Native 1-Layer MTP (`K=2`, 77.3% accept rate, O(1) state rollback)**: reaches **`121.41 tok/s`** (`8.24 ms/tok`, **100% bit-identical greedy output**), with zero `llama.cpp`, zero GGUF, zero `flash-linear-attention`, and zero `causal-conv1d`.
  - **Fused Top-8 W4A16 MoE**: **60.6x** (`M=1`, 40 layers in **1.99 ms**) to **153.2x** (`M=8`, **807 GB/s**) faster than HuggingFace's BF16 loop.
  - **Wave32 GatedDeltaNet**: `DeltaRule` **15.9x** (`450.5 → 28.3 us`, `max_err=0.0`), `Conv1dUpdate` **6.7x** (`180.7 → 26.8 us`), plus fused single-pass multi-step `gated_delta_rule_verify` & `causal_conv1d_verify` for speculative decoding.
- **Real HuggingFace `Qwen2.5-7B` (BF16 → W4A16, `StaticCache + HIP Graph`)**:
  - **16-bit Fused**: `31.9 → 52.8 tok/s` (**1.66x**, lossless 16-bit)
  - **W4A16 Fused**: `31.9 → 109.5 tok/s` (**3.44x** speedup, VRAM `14.27 → 5.47 GiB`, quantized on GPU in `0.85s`)
  - **Pure Eager `model.generate()`** (no HIP Graph): `31.0 → 67.5 tok/s` (**2.18x**)
- **64-Layer `Qwen2.5-32B` 4-Bit Backbone (15.44 GiB VRAM, fits on a single 24 GB GPU)**:
  - **Batch = 1**: **`48.5 tok/s`** (**`804.9 GB/s`** full-model end-to-end effective bandwidth — **83.8%** of 960 GB/s theoretical peak) | **Batch = 4**: **`166.5 tok/s`** (`690.2 GB/s`)
- **Wave32 Split-KV GQA Decode Attention (`D = 64 / 128 / 256`, `16K–32K` Context)**:
  - Up to **28.5x faster** than HuggingFace `repeat_kv` SDPA and **18.9x faster** than PyTorch native `enable_gqa=True` SDPA (**729–757 GB/s** on 128 MB pure GDDR6 at 32K; **878–953 GB/s** at 16K).
- **Zero-Dependency Streaming AWQ & GPTQ Loader**:
  - Directly loads HuggingFace AWQ (`GEMM`) and GPTQ (`v1` & `v2`) safetensors shards straight into GPU `RDNAW4A16Linear` with **zero 16-bit peak RAM/VRAM overhead** — no `autoawq`, `auto-gptq`, or `accelerate` required.

---

## Under the Hood

Why does `hip-rdna` achieve **805 GB/s full-model end-to-end bandwidth** (and up to **881 GB/s** single-kernel / **1,575 GB/s** dual-GPU TP=2) where official ROCm libraries stall?

- **Non-Temporal Streaming Loads (`u32x4`) & Infinity Cache Protection**: RX 7900 XTX features a 96 MB Infinity Cache (L3). Streaming >100 MB LLM weights with normal loads thrashes L2/L3 and evicts hot activation vectors (`x`). Using `__builtin_nontemporal_load` on 128-bit weight streams alone unlocks **+28.5% pure-read GDDR6 bandwidth** (`708 → 910 GB/s`) while keeping activations resident in L0/L1.
  *(Note: While benchmarking Triton on RDNA3, we found that Triton's AMD LLVM lowering silently drops `eviction_policy` on all AMD targets — filed upstream as [triton-lang/triton#12966](https://github.com/triton-lang/triton/issues/12966) with a fix PR in progress.)*
- **Native Wave32 `v_dot2_f32_f16` W4A16 & `O(1)` Scalar Accumulation**: `w4a16.hip` unpacks AWQ-interleaved 4-bit weights in-register directly into RDNA3 packed FP16 dot-product instructions (`v_dot2_f32_f16`) with scalar accumulation, sustaining high WGP occupancy across `M = 1..8`.
- **Zero-Copy Coherent Pinned-Memory Spin-Wait AllReduce (`comm_pcie.hip`)**: On consumer motherboards (`P2P = False`, secondary GPU on chipset PCIe x4), PyTorch/ROCm's staging copy bounce incurs ~295 us latency for 4 KB. `comm_pcie.hip` maps one `hipHostMallocCoherent` ping-pong buffer into both GPUs' virtual address spaces with system-scope atomics (`__hip_atomic_store/load(..., __HIP_MEMORY_SCOPE_SYSTEM)`) and GPU-side self-incrementing step counters — dropping 4 KB latency to **10.0 us** inside HIP Graphs while staying 100% decoupled from single-GPU compute kernels.
- **Direct GPU-Indexed Top-K W4A16 MoE (`moe_w4a16.hip`) & Single-Pass GatedDeltaNet (`gated_deltanet.hip`)**: Eliminates HuggingFace's per-expert Python loops and 25-kernel recurrent DeltaNet state thrashing. Includes fused multi-step `gated_delta_rule_verify` and `causal_conv1d_verify` kernels that read the recurrent state **once** across `M = 2..4` speculative tokens and emit O(1) rollback snapshots directly from registers.
- **4-Token Pipelined, Zero-LDS Wave32 Split-KV GQA Attention (`attention.hip`)**: Supports `D = 64, 128, 256` with `kv_cache_update_at_pos` and GPU `seq_lens` for zero-sync **HIP Graph** capture.

---

## Quick Start

### Install

```bash
# Fast build for RX 7900 XTX (gfx1100):
PYTORCH_ROCM_ARCH=gfx1100 pip install -e . --no-build-isolation
pytest -v
```

> `setup.py` compiles natively with `hipcc` (bypassing redundant `hipify`). Override targets via `PYTORCH_ROCM_ARCH` or `HIP_RDNA_ARCH=gfx1100;gfx1151;gfx1201`.

### 1. Lossless 16-Bit & Online W4A16 Acceleration (1 Line)

```python
import torch, hip_rdna
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B", dtype=torch.bfloat16, device_map="cuda"
).eval()

hip_rdna.patch_model(model)                       # 16-bit: Linear + RMSNorm + SwiGLU
# or:
hip_rdna.quantize_model_w4a16(model, group_size=128)  # 4-bit W4A16 in <1s on GPU
```

### 2. Run `Qwen4-35B-A3B` (56B Total) on Single or Dual 24 GB RDNA3 GPUs

```bash
# Single 24 GB RX 7900 XTX (67.57 tok/s, 19.3 GiB VRAM + 38 GiB PLE in host RAM):
python3 benchmarks/bench_qwen4_fast_single.py --model /path/to/Qwen4-35B/ --quant-attn

# Dual RX 7900 XTX TP=2 + Native MTP (121.41 tok/s lossless, even with GPU1 on Southbridge PCIe 3.0 x4!):
python3 benchmarks/bench_qwen4_tp2_mtp.py --model /path/to/Qwen4-35B/ --draft-k 2 --quant-attn
```

### 3. Decoupled Multi-GPU PCIe AllReduce (`hip_rdna.comm`)

```python
import hip_rdna

comm = hip_rdna.PCIeAllReduce2GPU(max_bytes=65536)  # built-in <1ms self-test; auto-fallback for >64KB
out0, out1 = comm.all_reduce_pair(x0, x1)           # 10.0 us for 4 KB across Southbridge PCIe 3.0 x4
# Inside dual HIP Graphs (zero CPU sync, self-incrementing GPU step counter):
# comm.all_reduce_rank(0, x0, x0) / comm.all_reduce_rank(1, x1, x1)
```

### 4. Direct Streaming AWQ / GPTQ Load & Split-KV GQA Attention

```python
model = hip_rdna.load_awq_model("/path/to/Qwen2.5-32B-Instruct-AWQ", dtype=torch.float16)
# or: model = hip_rdna.load_gptq_model("/path/to/model-gptq", dtype=torch.float16)

hip_rdna.register_hf_attention()
model.set_attn_implementation("hip_rdna")
```

---

## Benchmarks

**Test Environment:**
- **GPUs**: 2× AMD Radeon RX 7900 XTX (`gfx1100`, 48 WGPs / 96 CUs, 96 MB Infinity Cache, 960 GB/s GDDR6 each)
  - **GPU 0**: CPU PCIe slot (~14.0 GB/s H2D/D2H) | **GPU 1**: Chipset/Southbridge PCIe 3.0 x4 (~3.3 GB/s H2D/D2H, **`P2P = False`**)
- **Host / Software**: 128 GB DDR4 RAM, PyTorch `2.11.0a0`, ROCm/HIP `7.13`, `transformers` `5.27.0.dev0`

### 1. `Qwen4-35B-A3B` (56B Total / 35B MoE) Optimization Ladder (`10.01 → 121.41 tok/s`)

Verified end-to-end on the exact same Pelican-on-a-Bicycle SVG prompt (greedy decoding; `M=1` TP=2 and `K=2/K=3` MTP produce **bit-identical** 1281 tokens / 2615-char SVG):

| Stage / Configuration | GPUs | Peak VRAM | Throughput | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| 1. W4A16 MoE only (HF Eager `model.generate`) | 1× 7900 XTX | 21.42 GiB | 10.01 tok/s | 1.00x |
| 2. + Wave32 GatedDeltaNet + 124 `GroupedRMSNorm` | 1× 7900 XTX | 21.41 GiB | 14.03 tok/s | 1.40x |
| 3. + `HyperConn` + 29L Piecewise HIP Graph (`model.generate`) | 1× 7900 XTX | 21.41 GiB | 31.76 tok/s | 3.17x |
| 4. + `D=256` Static-KV QSA + 38L Mega-HIP-Graph | 1× 7900 XTX | 21.48 GiB | 61.30 tok/s | 6.12x |
| 5. + Selective W4A16 (`--quant-attn`, 230 projections) | 1× 7900 XTX | 22.00 GiB | **67.57 tok/s** | **6.75x** |
| 6. Dual-GPU TP=2 + `10.0 us` Southbridge AllReduce (`M=1`) | 2× 7900 XTX | 10.7 / 10.7 GiB | **76.34 tok/s** | **7.63x** |
| 7. Dual-GPU TP=2 + Native MTP (`K=2, M=3`, O(1) rollback) | 2× 7900 XTX | 15.7 / 10.8 GiB | 111.47 tok/s | 11.14x |
| **8. + Fused Multi-Step DeltaNet Verify + Graphed MTP + Zero-Copy PLE** | **2× 7900 XTX** | **15.7 / 10.8 GiB** | **`121.41 tok/s`** (`8.24 ms/tok`) | **`12.13x`** |

#### Single-Layer Qwen4 Operator Speedups (`BF16`)

| Operator | PyTorch / HF Reference | **hip-rdna Wave32 HIP** | Speedup | Full-Model Cost |
| :--- | :---: | :---: | :---: | :---: |
| W4A16 Top-8 MoE (`E=256, K=2048, I=512`, `M=1`) | 3011.6 us (BF16 loop) | **49.7 us (269 GB/s)** | **60.63x** | 40L = **1.99 ms** |
| W4A16 Top-8 MoE (`E=256, K=2048, I=512`, `M=4`) | 10922.8 us (BF16 loop) | **73.8 us (725 GB/s)** | **148.01x** | 40L = **2.95 ms** |
| W4A16 Top-8 MoE (`E=256, K=2048, I=512`, `M=8`) | 20318.3 us (BF16 loop) | **132.6 us (807 GB/s)** | **153.23x** | 40L = **5.30 ms** |
| `GatedDeltaRule` Decode (`H_k=16, H_v=32, D=128`) | 450.5 us | **28.3 us** (`max_err=0.0`) | **15.9x** | 30L = **0.85 ms** |
| `CausalConv1dUpdate` (`D=8192, W=4`) | 180.7 us | **26.8 us** (`state_err=0.0`) | **6.7x** | 30L = **0.80 ms** |

<details>
<summary><b>Pelican Riding a Bicycle SVG generated live by Qwen4-35B-A3B via hip-rdna v0.6 (121.41 tok/s lossless)</b></summary>

![Qwen4-35B-A3B Pelican on a Bicycle SVG](assets/pelican_qwen4.svg)

</details>

### 2. Dual RX 7900 XTX TP=2 Aggregate Bandwidth (Southbridge PCIe 3.0 x4, `P2P = False`)

Measured via `benchmarks/bench_v06_dual_gpu.py` (≥384 MB rotating weight pool, full HIP Graph including per-layer Southbridge `PCIeAllReduce2GPU`):

| Shape (`K × N`) | `1× 7900 XTX` | **`2× 7900 XTX TP=2` (+ AllReduce)** | TP=2 Scaling |
| :--- | :---: | :---: | :---: |
| 4 KB AllReduce Latency (`M=1`, `hidden=2048`) | 295.1 us (PyTorch bounce) | **10.0 us** (`0.80 ms` for 80 calls) | **29.4x** |
| 16 KB AllReduce Latency (`M=4` MTP) | 300.9 us (PyTorch bounce) | **18.8 us** (`1.50 ms` for 80 calls) | **15.7x** |
| **32B FFN Down (BF16, `27648×5120`, `M=1`)** | 320.1 us (885 GB/s) | **179.8 us (`1,575 GB/s`)** | **1.78x** |
| **70B FFN Down (W4A16, `28672×8192`, `M=1`)** | 165.1 us (756 GB/s) | **95.2 us (`1,312 GB/s`)** | **1.74x** |
| 14B FFN Down (BF16, `13824×5120`, `M=1`) | 162.1 us (874 GB/s) | **103.8 us (`1,364 GB/s`)** | **1.56x** |
| 32B FFN Down (W4A16, `27648×5120`, `M=1`) | 87.1 us (864 GB/s) | **68.0 us (`1,107 GB/s`)** | **1.28x** |

### 3. Real HuggingFace `Qwen2.5-7B` (BF16) End-to-End Decode (`StaticCache + HIP Graph`)

| Mode | VRAM | Latency | Throughput | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch Default (16-bit) | 14.27 GiB | 31.40 ms/tok | 31.9 tok/s | 1.00x |
| `hip-rdna` 16-bit Fused (+57 RMSNorm + 28 SwiGLU) | 14.33 GiB | 18.94 ms/tok | **52.8 tok/s** | **1.66x** |
| **`hip-rdna` W4A16 Fused (+57 RMSNorm + 28 SwiGLU)** | **5.47 GiB** | **9.13 ms/tok** | **109.5 tok/s** | **3.44x** |

> Pure Eager `model.generate()`: `30.97 tok/s` → `45.73 tok/s` (16-bit, **1.48x**) → **`67.5 tok/s`** (W4A16 Fused, **2.18x**).

### 4. Full 64-Layer `Qwen2.5-32B` W4A16 Backbone (15.44 GiB VRAM, FP16, HIP Graph)

| Mode | Batch=1 Latency | Batch=1 Throughput | Batch=1 Eff. BW | Batch=4 Throughput |
| :--- | :---: | :---: | :---: | :---: |
| `hip-rdna` W4A16 Linear only | 24.58 ms | 40.7 tok/s | 674.5 GB/s | 141.6 tok/s |
| **`hip-rdna` W4A16 Full Fused** | **20.60 ms** | **48.5 tok/s** | **804.9 GB/s** | **166.5 tok/s** |

### 5. Wave32 Split-KV GQA Decode Attention (`benchmarks/bench_v04_attention.py`)

| Model (`H_q/H_kv`, `D=128`) | SeqLen | KV Size | SDPA (`repeat_kv`) | SDPA (`gqa=True`) | **hip-rdna SplitKV** | vs `gqa=True` | vs `repeat_kv` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-7B (`28/4`, FP16) | 32768 | 64 MB | 3257.1 us (21G) | 2163.0 us (31G) | **114.3 us (587 GB/s)** | **18.92x** | **28.49x** |
| Llama-3-8B (`32/8`, FP16) | 16384 | 64 MB | 1708.8 us (39G) | 1100.6 us (61G) | **70.5 us (953 GB/s)** | **15.62x** | **24.25x** |
| Llama-3-8B (`32/8`, FP16) | 32768 | 128 MB* | 3463.1 us (39G) | 2343.2 us (57G) | **177.3 us (757 GB/s)** | **13.22x** | **19.54x** |
| Qwen2.5-32B (`40/8`, BF16) | 32768 | 128 MB* | 3840.0 us (35G) | 2354.5 us (57G) | **184.2 us (729 GB/s)** | **12.78x** | **20.85x** |

*\*128 MB KV exceeds RX 7900 XTX's 96 MB Infinity Cache (sustained pure GDDR6 bandwidth).*

### 6. Single-Operator 16-Bit & W4A16 Bandwidth (Clean Rotating Pool)

- **16-bit BF16 `nn.Linear` (`M=1`, ≥512 MB pool)**: up to **`881 GB/s`** (`5120×13824`, **1.75x** vs `rocBLAS`/`hipBLASLt`), **`868 GB/s`** (`4096×14336`, **1.64x** vs `hipBLASLt`), **`374–578 GB/s`** on GQA KV (`1.69x–1.72x`).
- **W4A16 `INT4` (`group_size=128`, ≥384 MB pool)**: **`867 GB/s`** (`M=1`) and **`797 GB/s`** (`M=4`) on 32B FFN (`5120×27648`); **`860 GB/s`** (`M=1`) and **`758 GB/s`** (`M=4`) on 32B FFN Down (`27648×5120`).

---

## Project Structure

```text
hip-rdna/
├── assets/
│   ├── hip_rdna_v04_highlights.png  # RX 7900 XTX benchmark overview chart
│   └── pelican_qwen4.svg            # Live Qwen4-35B-A3B generated SVG (121.41 tok/s lossless)
├── csrc/
│   ├── common.h                     # Wave32 shuffle, Non-Temporal u32x4, fast BF16/FP16 unpack
│   ├── linear.hip                   # 16-bit Skinny Linear (M=1..8, Bias, Split-K, fallback)
│   ├── w4a16.hip                    # W4A16 Dot2-v2 Decode + fast GPU dequantize Prefill
│   ├── rmsnorm.hip                  # Single-pass vectorized RMSNorm & Fused Add+RMSNorm
│   ├── swiglu.hip                   # Zero-concat Fused Gate+Up+SwiGLU (16-bit & W4A16)
│   ├── attention.hip                # 4-token pipelined Split-KV GQA Attention (D=64/128/256) + kv_cache_update
│   ├── moe_w4a16.hip                # GPU-indexed Top-K W4A16 MoE (Gate/Up/SwiGLU + Down + Reduce)
│   ├── gated_deltanet.hip           # DeltaRule/Conv1d (decode & multi-step verify), Gated/GroupedNorm, HyperConn
│   ├── comm_pcie.hip                # Zero-copy coherent pinned-memory 2-GPU AllReduce (HIP Graph + POSIX SHM)
│   └── bindings.cpp                 # TORCH_LIBRARY("hip_rdna", ...) registration
├── hip_rdna/
│   ├── ops.py, patch.py, w4a16.py   # Core 16-bit / W4A16 ops & zero-copy HF auto-patcher
│   ├── attention.py, loaders.py     # Split-KV GQA + zero-dep streaming AWQ/GPTQ loaders
│   ├── moe.py, deltanet.py          # W4A16 Experts, Qwen4 streaming loader, GatedDeltaNet patcher
│   ├── comm.py, tp.py, mtp.py       # Decoupled PCIe AllReduce, TP=2 sharding, Native Qwen4 MTP head
├── tests/                           # Full pytest suite (Linear, W4A16, Fused, Attention, MoE, Comm, Verify)
└── benchmarks/                      # Clean rotating-pool, Qwen2.5-7B/32B, Dual-GPU TP=2 & Qwen4+MTP scripts
```

## Roadmap

- [x] **v0.1**: 16-bit Skinny Linear (`M = 1..8`, FP16/BF16, Bias, Split-K, `patch_model`, HIP Graph & `torch.compile`)
- [x] **v0.2**: W4A16 (`INT4`) Non-Temporal `v_dot2_f32_f16` GEMV + fast Prefill dequantizer + `quantize_model_w4a16()`
- [x] **v0.3**: Single-pass `Fused RMSNorm` / `AddRMSNorm` + Zero-concat `Fused Gate+Up+SwiGLU` (16-bit & W4A16)
- [x] **v0.4**: Wave32 Split-KV GQA Decode Attention (up to 28.5x vs SDPA) + Zero-dependency streaming AWQ & GPTQ loader
- [x] **v0.5**: Fused Top-K W4A16 MoE (up to 153x) + Wave32 GatedDeltaNet (15.9x) + Grouped RMSNorm + Hyper-Connections
- [x] **v0.6**: Zero-Copy Consumer PCIe AllReduce (`10.0 us` over Southbridge PCIe 3.0 x4, `1,575 GB/s` dual-GPU TP=2) + `D=256` Static-KV QSA + Multi-Step DeltaNet Verify + Native Qwen4 MTP (**121.41 tok/s** lossless on Dual RX 7900 XTX)
- [ ] **v0.7**: W8A16 (INT8) MoE/Linear (full lossless 8-bit `Qwen4-35B-A3B` in 48 GB VRAM) & vLLM / SGLang custom backend plugin

**Community Benchmarks Wanted** for `gfx1151` (Strix Halo) & `gfx1201` (RX 9070 XT)!

## License

MIT
