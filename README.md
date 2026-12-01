# hip-rdna

High-bandwidth Wave32 HIP operators specifically engineered for consumer & workstation **AMD RDNA GPUs** (RDNA3 `gfx1100`, RDNA3.5 `gfx1151`, RDNA4 `gfx1201`).

Official ROCm operator libraries (`AITER`, Composable Kernel, `hipBLASLt` tuning tables) are heavily optimized for datacenter CDNA GPUs (MI300X/MI350X), leaving consumer RDNA GPUs severely under-utilized during memory-bound LLM decoding (`M = 1..8`). **`hip-rdna`** unlocks near-metal GDDR6 memory bandwidth with lightweight Wave32 HIP kernels and one-line drop-in PyTorch / HuggingFace integration.

---

## Highlights (AMD Radeon RX 7900 XTX, 960 GB/s GDDR6)

- **Real HuggingFace `Qwen2.5-7B` (BF16 → W4A16, `StaticCache + HIP Graph`)**:
  - **16-bit Fused (`v0.3`)**: `31.9 → 52.8 tok/s` (**1.66x**, lossless 16-bit)
  - **W4A16 Fused (`v0.3`)**: `31.9 → 109.5 tok/s` (**3.44x** speedup, VRAM `14.27 → 5.47 GiB`, quantized on GPU in `0.85s`)
  - **Pure Eager `model.generate()`** (no HIP Graph): `31.0 → 67.5 tok/s` (**2.18x**)
- **64-Layer `Qwen2.5-32B` 4-bit Backbone (15.44 GiB VRAM, fits on a single 24 GB GPU)**:
  - **Batch = 1**: **`48.5 tok/s`** (**`804.9 GB/s`** full-model end-to-end effective bandwidth — **83.8%** of 960 GB/s theoretical GDDR6 peak)
  - **Batch = 4**: **`166.5 tok/s`** (`690.2 GB/s`)
- **Single-Operator Peak Bandwidth**:
  - **FP16/BF16 `nn.Linear`**: up to **881 GB/s** (**91.8%** of theoretical peak)
  - **W4A16 (`INT4`, `group_size=128`)**: up to **867 GB/s** at `M=1` and **797 GB/s** at `M=4` on 32B FFN matrices (`5120×27648`)
- **Zero-Copy Drop-In Integration**:
  - Automatically patches `nn.Linear`, `*RMSNorm` (Qwen2/Llama/Mistral), and `*MLP` (SwiGLU) with zero weight concatenation and identical `state_dict()` compatibility.
  - Native `TORCH_LIBRARY` + `register_fake` registration — compatible with **HIP Graph** and **`torch.compile`**.

---

## Quick Start

### Install

```bash
pip install -e . --no-build-isolation
pytest -v
```

> By default `setup.py` builds for your detected ROCm GPU. Override target architectures via `HIP_RDNA_ARCH=gfx1100` (or `gfx1100;gfx1151;gfx1201`).

### 1. One-Line Lossless 16-Bit Acceleration (FP16 / BF16)

```python
import torch
import hip_rdna
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B", dtype=torch.bfloat16, device_map="cuda"
).eval()

# Patches nn.Linear + Fused RMSNorm + Fused SwiGLU MLP in-place (zero extra VRAM)
hip_rdna.patch_model(model)
```

### 2. One-Line Online W4A16 (INT4) Quantization + Full Fusion

```python
import torch
import hip_rdna
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B", dtype=torch.bfloat16, device_map="cuda"
).eval()

# Quantizes to W4A16 on GPU in <1s, keeps lm_head in 16-bit RDNALinear,
# and fuses RMSNorm + W4A16 Gate/Up/SwiGLU automatically
hip_rdna.quantize_model_w4a16(model, group_size=128)
```

### 3. Direct Operator APIs

```python
y = hip_rdna.linear(x, weight, bias)
y = hip_rdna.linear_w4a16(x, qweight, scales, zeros, bias, group_size=128)
y = hip_rdna.rmsnorm(x, weight, eps=1e-6)
y, res_out = hip_rdna.fused_add_rmsnorm(x, residual, weight, eps=1e-6)
y = hip_rdna.fused_swiglu_linear(x, w_gate, w_up)
y = hip_rdna.fused_swiglu_w4a16(x, qwg, sg, zg, qwu, su, zu, group_size=128)
```

---

## Benchmarks

**Test Environment:**
- **GPU**: AMD Radeon RX 7900 XTX (`gfx1100`, 48 WGPs / 96 CUs, 96 MB Infinity Cache, 960 GB/s theoretical GDDR6)
- **Software**: PyTorch `2.11.0a0`, ROCm/HIP `7.13`

### 1. Real HuggingFace `Qwen2.5-7B` (BF16) End-to-End Decode

Measured via `benchmarks/bench_v03_e2e.py --model Qwen2.5-7B --dtype bf16` using HuggingFace `StaticCache` + HIP Graph (eliminates Python CPU scheduling overhead):

| Version / Mode | VRAM | Latency | Throughput | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch Default (16-bit) | 14.27 GiB | 31.40 ms/tok | 31.9 tok/s | 1.00x |
| `hip-rdna` v0.1 (16-bit Linear) | 14.30 GiB | 20.70 ms/tok | 48.3 tok/s | 1.52x |
| **`hip-rdna` v0.3 (16-bit Fused: Linear + 57 RMSNorm + 28 SwiGLU)** | 14.33 GiB | **18.94 ms/tok** | **52.8 tok/s** | **1.66x** |
| `hip-rdna` v0.2 (W4A16 Linear) | 5.44 GiB | 10.68 ms/tok | 93.6 tok/s | 2.94x |
| **`hip-rdna` v0.3 (W4A16 Fused: W4A16 + 57 RMSNorm + 28 SwiGLU)** | **5.47 GiB** | **9.13 ms/tok** | **109.5 tok/s** | **3.44x** |

> In pure Eager HuggingFace `model.generate()` (without HIP Graph): `30.97 tok/s` (PyTorch BF16) → `45.73 tok/s` (`hip-rdna` 16-bit, **1.48x**) → **`67.5 tok/s`** (`hip-rdna` v0.3 W4A16 Fused, **2.18x**).

### 2. Full 64-Layer `Qwen2.5-32B` W4A16 Backbone (15.44 GiB VRAM, FP16, HIP Graph)

Measured via `benchmarks/bench_v03_e2e.py --synthetic-32b --dtype fp16` (448 W4A16 Linear projections, 128 RMSNorms, 64 SwiGLUs, 128 Residual Adds):

| Version | Batch=1 Latency | Batch=1 Throughput | Batch=1 Eff. BW | Batch=4 Throughput | Batch=4 Eff. BW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hip-rdna` v0.2 (W4A16 Linear only) | 24.58 ms | 40.7 tok/s | 674.5 GB/s | 141.6 tok/s | 586.7 GB/s |
| **`hip-rdna` v0.3 (Full Fused)** | **20.60 ms** | **48.5 tok/s** | **804.9 GB/s** | **166.5 tok/s** | **690.2 GB/s** |

### 3. Single-Operator W4A16 (`INT4`, `group_size=128`) Bandwidth (Clean >= 384 MB Rotating Pool)

Using RDNA3 hardware `v_dot2_f32_f16` (`Dot2-v2`) with AWQ-style interleaved packing and non-temporal 128-bit streaming loads:

| Shape (`K × N`) | INT4 Size | FP16 `M=1` | FP16 `M=4` | FP16 `M=8` | BF16 `M=1` | BF16 `M=4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Attn QKV/O 8B (`4096×4096`) | 8.5 MB | **17.0 us (526 GB/s)** | 21.4 us (420 GB/s) | 33.1 us (273 GB/s) | 17.4 us (512 GB/s) | 28.0 us (321 GB/s) |
| FFN Gate/Up 8B (`4096×14336`) | 29.8 MB | **38.5 us (812 GB/s)** | 49.4 us (634 GB/s) | 97.7 us (322 GB/s) | 39.6 us (789 GB/s) | 78.0 us (402 GB/s) |
| FFN Down 8B (`14336×4096`) | 29.8 MB | **39.2 us (798 GB/s)** | 48.4 us (648 GB/s) | 78.5 us (401 GB/s) | 40.1 us (780 GB/s) | 60.0 us (522 GB/s) |
| FFN Gate/Up 32B (`5120×27648`) | 71.7 MB | **86.8 us (867 GB/s)** | **94.6 us (797 GB/s)** | 154.2 us (491 GB/s) | **87.6 us (859 GB/s)** | 119.1 us (634 GB/s) |
| FFN Down 32B (`27648×5120`) | 71.7 MB | **87.5 us (860 GB/s)** | **99.5 us (758 GB/s)** | 172.1 us (440 GB/s) | **88.3 us (852 GB/s)** | 122.7 us (615 GB/s) |

### 4. Single-Operator 16-Bit `nn.Linear` Bandwidth (Clean >= 512 MB Rotating Pool)

**Methodology**: Each shape allocates a **>= 512 MB rotating read-only pool** of independent weight matrices (> 5x RX 7900 XTX's 96 MB Infinity Cache), guaranteeing 100% cold GDDR6 reads with zero dirty-cache-line writeback bias.

#### BF16, `M = 1`

| Shape (`K × N`) | rocBLAS | hipBLASLt | **hip-rdna** | Speedup vs Best BLAS |
| :--- | :---: | :---: | :---: | :---: |
| GQA KV (8B) (`4096×1024`) | 38.6 us (218 GB/s) | 45.9 us (183 GB/s) | **22.5 us (374 GB/s)** | **1.72x** |
| GQA KV (70B) (`8192×1024`) | 59.7 us (281 GB/s) | 49.2 us (341 GB/s) | **29.1 us (578 GB/s)** | **1.69x** |
| Attn QKV/O (`4096×4096`) | 68.9 us (487 GB/s) | 59.4 us (565 GB/s) | **43.2 us (777 GB/s)** | **1.38x** |
| FFN Gate/Up (8B) (`4096×14336`) | 234.2 us (502 GB/s) | 221.9 us (530 GB/s) | **135.4 us (868 GB/s)** | **1.64x** |
| FFN Gate/Up (14B) (`5120×13824`) | 281.4 us (503 GB/s) | 282.9 us (501 GB/s) | **160.7 us (881 GB/s)** | **1.75x** |
| FFN Down (`14336×4096`) | 183.9 us (639 GB/s) | 169.2 us (694 GB/s) | **155.8 us (754 GB/s)** | **1.09x** |

---

## Architecture Deep Dive

1. **RDNA3 Non-Temporal 128-Bit Streaming Loads (`__builtin_nontemporal_load`)**:
   On RX 7900 XTX, switching pure 128-bit (`u32x4`) reads from normal cached loads to non-temporal loads jumps measured pure-read bandwidth from **708 GB/s → 910.4 GB/s (+28.6%)**. Streaming single-use weights through non-temporal loads keeps RDNA3's L0 (32 KB) and L1 (256 KB) completely clean so input activations `X` stay hot at ~100% cache hit rate.
2. **Hardware `v_dot2_f32_f16` + 0-LDS Wave32 W4A16 Engine**:
   AWQ-style interleaved INT4 weights are unpacked in 2 bit-ops + fused `(h + (-1024 - z)) * scale` directly into `f16x2` pairs and fed into RDNA3's dual-rate `__builtin_amdgcn_fdot2`. For large `N`, each Wave32 owns independent output row(s) with zero LDS and zero `__syncthreads()`; for `M = 4..8`, multi-row `X` reuse + low-VGPR inner loops cut L2 activation traffic by 2x–4x.
3. **Zero-Copy Operator Fusion (`RMSNorm` + `Gate/Up/SwiGLU`)**:
   - Single-pass register-cached `RMSNorm` (`K <= 8192`) replaces 6–8 unfused PyTorch kernels per layer with 1 Wave32 kernel.
   - `fused_swiglu_linear` / `fused_swiglu_w4a16` compute `silu(x @ W_gate.T) * (x @ W_up.T)` in a single kernel without concatenating weights, reading `X` once and eliminating intermediate `[M, inter]` global memory round-trips.

---

## Project Structure

```text
hip-rdna/
├── csrc/
│   ├── common.h                 # Wave32 shuffle, Non-Temporal u32x4, fast BF16/FP16 unpack
│   ├── linear.hip               # 16-bit Skinny Linear (M=1..8, Bias, Split-K, non-aligned fallback)
│   ├── w4a16.hip                # W4A16 Dot2-v2 Decode + fast GPU dequantize Prefill fallback
│   ├── rmsnorm.hip              # Single-pass vectorized RMSNorm & Fused Add+RMSNorm
│   ├── swiglu.hip               # Zero-concat Fused Gate+Up+SwiGLU (16-bit & W4A16)
│   └── bindings.cpp             # TORCH_LIBRARY("hip_rdna", ...) registration
├── hip_rdna/
│   ├── ops.py                   # Python wrappers + torch.compile FakeTensor registrations
│   ├── patch.py                 # Zero-copy RDNALinear, RMSNorm & SwiGLU MLP auto-patcher
│   └── w4a16.py                 # GPU W4A16 quantizer, RDNAW4A16Linear, quantize_model_w4a16()
├── tests/
│   ├── test_linear.py           # 16-bit Linear, edge shapes, patch_model, HIP Graph tests
│   ├── test_w4a16.py            # W4A16 Decode/Prefill, quantization, HIP Graph tests
│   └── test_v03_fused.py        # RMSNorm, AddRMSNorm, Fused SwiGLU (16-bit & W4A16) tests
└── benchmarks/
    ├── bench_linear.py          # Clean >=512 MB rotating-pool 16-bit Linear benchmark
    ├── bench_e2e_decoder.py     # 32-layer 8B 16-bit backbone & HF generate() benchmark
    └── bench_v03_e2e.py         # Full v0.1 -> v0.2 -> v0.3 HF Qwen2.5-7B & 32B 4-bit benchmark
```

## Roadmap

- [x] **v0.1**: 16-bit Skinny Linear (`M = 1..8`, FP16/BF16, Bias, Split-K, `patch_model`, HIP Graph & `torch.compile`)
- [x] **v0.2**: W4A16 (`INT4`) Non-Temporal `v_dot2_f32_f16` GEMV + fast Prefill dequantizer + `quantize_model_w4a16()`
- [x] **v0.3**: Single-pass `Fused RMSNorm` / `AddRMSNorm` + Zero-concat `Fused Gate+Up+SwiGLU` (16-bit & W4A16) + HF auto-patching
- [ ] **v0.4**: Direct AWQ / GPTQ / AutoAWQ checkpoint loader & Wave32 Split-KV Decode Attention (GQA)

## License

MIT
