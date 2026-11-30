# hip-rdna

High-bandwidth HIP operators specifically engineered for consumer & workstation **AMD RDNA GPUs** (RDNA3 `gfx1100`, RDNA3.5 `gfx1151`, RDNA4 `gfx1201`).

Official ROCm operator libraries (`AITER`, Composable Kernel, `hipBLASLt` tuning tables) are heavily optimized for datacenter CDNA GPUs (MI300X/MI350X), leaving consumer RDNA GPUs significantly under-utilized during memory-bound LLM Decode (`M = 1..8`). **`hip-rdna`** fills this gap with lightweight, Wave32-native HIP kernels and a one-line drop-in PyTorch patcher.

---

## Highlights (AMD Radeon RX 7900 XTX, 960 GB/s GDDR6)

- **Up to 881 GB/s** effective memory bandwidth on BF16/FP16 `nn.Linear` Decode (**91.8% of theoretical 960 GB/s GDDR6 peak**).
- **1.47x real end-to-end speedup** on HuggingFace **`Qwen2.5-7B` (BF16)** `model.generate()` (**31.14 → 45.82 tok/s**, pure Eager, 1 line of code).
- **1.70x end-to-end speedup** on a full 32-layer Llama-3-8B BF16 Transformer backbone with HIP Graph (**33.5 → 56.8 tok/s**, **793.3 GB/s** full-model effective bandwidth; Batch=4: **130.0 → 214.8 tok/s**).
- **Zero-copy drop-in replacement**: preserves `isinstance(m, nn.Linear) == True`, identical `state_dict()` keys, zero extra VRAM, automatic fallback to `F.linear` (`hipBLASLt` WMMA) for Prefill (`M > 8`) and training (`requires_grad=True`).
- Native `TORCH_LIBRARY` registration — compatible with **HIP Graph** and **`torch.compile`**.

---

## Quick Start

### Install

```bash
pip install -e . --no-build-isolation
pytest -v
```

> By default `setup.py` compiles for your detected ROCm GPU. You can override targets with `HIP_RDNA_ARCH=gfx1100` (or `gfx1100;gfx1151;gfx1201`).

### One-Line Drop-In Acceleration

```python
import torch
import hip_rdna
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B", dtype=torch.bfloat16, device_map="cuda"
).eval()

# Zero-copy in-place patch of all nn.Linear modules
hip_rdna.patch_model(model)

# Run model.generate() as usual!
```

Or call the operator directly:

```python
y = hip_rdna.linear(x, weight, bias)  # drop-in replacement for F.linear
```

---

## Benchmarks

**Test Environment:**
- **GPU**: AMD Radeon RX 7900 XTX (`gfx1100`, 48 WGPs / 96 CUs, 96 MB Infinity Cache, 960 GB/s theoretical GDDR6)
- **Software**: PyTorch `2.11.0a0`, ROCm/HIP `7.13`

### 1. Real End-to-End LLM Inference (`Qwen2.5-7B`, BF16)

Measured via `benchmarks/bench_e2e_decoder.py --model Qwen2.5-7B --dtype bf16 --max-new-tokens 128` (HuggingFace `transformers` eager `model.generate()`, greedy decoding, 197 patched `nn.Linear` layers):

| Mode | 128 Tokens Time | Throughput | Speedup |
| :--- | :---: | :---: | :---: |
| PyTorch Default (Eager) | 4.11 s | 31.14 tok/s | 1.00x |
| **`hip-rdna` (1-line `patch_model`)** | **2.79 s** | **45.82 tok/s** | **1.47x** |

### 2. Full 32-Layer Llama-3-8B Backbone (6.98B Params, 13.00 GiB BF16)

Measured via `benchmarks/bench_e2e_decoder.py` (includes all 224 `nn.Linear` layers, 64 RMSNorms, 32 SwiGLUs, and 64 residual adds):

| Mode | Batch=1 Latency | Batch=1 Throughput | Batch=1 Eff. BW | Batch=4 Throughput | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch Default (Eager) | 29.84 ms | 33.5 tok/s | 467.7 GB/s | 130.0 tok/s | 1.00x |
| PyTorch Default (HIP Graph) | 29.21 ms | 34.2 tok/s | 478.0 GB/s | 132.9 tok/s | 1.02x |
| **`hip-rdna` (Eager)** | **18.36 ms** | **54.5 tok/s** | **760.5 GB/s** | **204.4 tok/s** | **1.63x** |
| **`hip-rdna` (HIP Graph)** | **17.60 ms** | **56.8 tok/s** | **793.3 GB/s** | **214.8 tok/s** | **1.70x** |

### 3. Single-Operator `nn.Linear` Bandwidth (Clean Rotating Weight Pool)

**Methodology**: Each shape allocates a **>= 512 MB rotating read-only pool** of independent weight matrices (> 5x RX 7900 XTX's 96 MB Infinity Cache). Unlike `flush_buf.zero_()`, a read-only rotating pool avoids artificial dirty-cache-line writeback contention against cached BLAS loads while guaranteeing 100% cold GDDR6 reads per iteration.

Reproduce:

```bash
python3 benchmarks/bench_linear.py --dtype bf16 --markdown
python3 benchmarks/bench_linear.py --dtype fp16 --markdown
```

#### BF16, `M = 1` (Single-Stream Decode)

| Shape (`K × N`) | rocBLAS | hipBLASLt | **hip-rdna** | Speedup vs Best BLAS |
| :--- | :---: | :---: | :---: | :---: |
| GQA KV (8B) (`4096×1024`) | 38.6 us (218 GB/s) | 45.9 us (183 GB/s) | **22.5 us (374 GB/s)** | **1.72x** |
| GQA KV (70B) (`8192×1024`) | 59.7 us (281 GB/s) | 49.2 us (341 GB/s) | **29.1 us (578 GB/s)** | **1.69x** |
| Attn QKV/O (`4096×4096`) | 68.9 us (487 GB/s) | 59.4 us (565 GB/s) | **43.2 us (777 GB/s)** | **1.38x** |
| FFN Gate/Up (8B) (`4096×14336`) | 234.2 us (502 GB/s) | 221.9 us (530 GB/s) | **135.4 us (868 GB/s)** | **1.64x** |
| FFN Gate/Up (14B) (`5120×13824`) | 281.4 us (503 GB/s) | 282.9 us (501 GB/s) | **160.7 us (881 GB/s)** | **1.75x** |
| FFN Down (`14336×4096`) | 183.9 us (639 GB/s) | 169.2 us (694 GB/s) | **155.8 us (754 GB/s)** | **1.09x** |

#### BF16, `M = 4` (Small-Batch / Speculative Decoding)

| Shape (`K × N`) | rocBLAS | hipBLASLt | **hip-rdna** | Speedup vs Best BLAS |
| :--- | :---: | :---: | :---: | :---: |
| GQA KV (8B) (`4096×1024`) | 36.8 us (229 GB/s) | 47.7 us (177 GB/s) | **23.0 us (366 GB/s)** | **1.60x** |
| GQA KV (70B) (`8192×1024`) | 60.1 us (281 GB/s) | 47.8 us (353 GB/s) | **29.0 us (582 GB/s)** | **1.65x** |
| Attn QKV/O (`4096×4096`) | 71.3 us (472 GB/s) | 56.3 us (597 GB/s) | **43.5 us (773 GB/s)** | **1.30x** |
| FFN Gate/Up (8B) (`4096×14336`) | 234.0 us (503 GB/s) | 153.8 us (764 GB/s) | **136.6 us (861 GB/s)** | **1.13x** |
| FFN Gate/Up (14B) (`5120×13824`) | 284.9 us (497 GB/s) | 179.5 us (790 GB/s) | **162.0 us (875 GB/s)** | **1.11x** |
| FFN Down (`14336×4096`) | 184.2 us (638 GB/s) | 146.2 us (804 GB/s) | **140.3 us (838 GB/s)** | **1.04x** |

#### BF16, `M = 8` (Batched Decode)

| Shape (`K × N`) | rocBLAS | hipBLASLt | **hip-rdna** | Speedup vs Best BLAS |
| :--- | :---: | :---: | :---: | :---: |
| GQA KV (8B) (`4096×1024`) | 36.7 us (231 GB/s) | 48.8 us (174 GB/s) | **20.4 us (416 GB/s)** | **1.80x** |
| GQA KV (70B) (`8192×1024`) | 60.1 us (282 GB/s) | 48.5 us (349 GB/s) | **36.1 us (469 GB/s)** | **1.34x** |
| Attn QKV/O (`4096×4096`) | 78.0 us (432 GB/s) | 56.4 us (597 GB/s) | **47.3 us (712 GB/s)** | **1.19x** |
| FFN Gate/Up (8B) (`4096×14336`) | 237.3 us (496 GB/s) | 155.6 us (756 GB/s) | **147.5 us (798 GB/s)** | **1.06x** |
| FFN Gate/Up (14B) (`5120×13824`) | 290.0 us (489 GB/s) | 181.9 us (780 GB/s) | **166.5 us (852 GB/s)** | **1.09x** |
| FFN Down (`14336×4096`) | 183.9 us (640 GB/s) | 147.4 us (799 GB/s) | **152.1 us (774 GB/s)** | 0.97x |

#### FP16, `M = 1`

| Shape (`K × N`) | rocBLAS | hipBLASLt | **hip-rdna** | Speedup vs Best BLAS |
| :--- | :---: | :---: | :---: | :---: |
| GQA KV (8B) (`4096×1024`) | 49.2 us (171 GB/s) | 47.7 us (176 GB/s) | **22.3 us (377 GB/s)** | **2.14x** |
| GQA KV (70B) (`8192×1024`) | 55.5 us (303 GB/s) | 49.9 us (337 GB/s) | **28.1 us (597 GB/s)** | **1.77x** |
| Attn QKV/O (`4096×4096`) | 47.2 us (712 GB/s) | 58.8 us (571 GB/s) | **43.0 us (781 GB/s)** | **1.10x** |
| FFN Gate/Up (8B) (`4096×14336`) | 235.1 us (500 GB/s) | 152.8 us (769 GB/s) | **135.3 us (868 GB/s)** | **1.13x** |
| FFN Gate/Up (14B) (`5120×13824`) | 281.2 us (503 GB/s) | 179.0 us (791 GB/s) | **160.9 us (880 GB/s)** | **1.11x** |
| FFN Down (`14336×4096`) | 187.4 us (627 GB/s) | 168.1 us (699 GB/s) | **152.0 us (773 GB/s)** | **1.11x** |

---

## Why Is It Faster?

1. **RDNA3 Non-Temporal 128-bit Streaming Loads (`__builtin_nontemporal_load`)**:
   On RX 7900 XTX, switching pure 128-bit (`u32x4`) reads from normal cached loads to non-temporal loads jumps measured pure-read bandwidth from **708 GB/s → 910.4 GB/s (+28.6%)**. In GEMV, streaming 112–135 MB of single-use weights through non-temporal loads keeps L0 (32 KB) and L1 (256 KB) completely clean so the small input activation vector `X` (8–28 KB) stays locked at ~100% cache hit rate.
2. **Row-Major Coalescing + Low VGPR Pressure**:
   PyTorch `nn.Linear` stores weights as `[N, K]` row-major. Each workgroup reads contiguous 128-bit chunks along `K`, accumulates into minimal FP32 scalar registers (`acc[ROWS][M]`), and performs a single Wave32 `__shfl_xor` + warp-parallel LDS reduction at the end of the `K`-loop.
3. **Empirically Grounded Dispatch**:
   - `M = 1..8`: `hip-rdna` Wave32 Non-Temporal kernels (`ROWS=1` for `M <= 4`, `ROWS=2` for small-`N` `M = 5..8`, automatic Split-K for tiny `N <= 512`).
   - `M > 8`: seamless fallback to `at::linear` (`hipBLASLt` WMMA tensor cores).

---

## Project Structure

```text
hip-rdna/
├── csrc/
│   ├── common.h                 # Wave32 shuffle, Non-Temporal u32x4, fast BF16/FP16 unpack
│   ├── linear.hip               # Skinny Linear (M=1..8, Bias, Split-K, non-aligned fallback)
│   └── bindings.cpp             # TORCH_LIBRARY("hip_rdna", ...) registration
├── hip_rdna/
│   ├── ops.py                   # Python wrapper + torch.compile FakeTensor registration
│   └── patch.py                 # Zero-copy RDNALinear & patch_model() / unpatch_model()
├── tests/
│   └── test_linear.py           # 64 pytest cases (accuracy, edge shapes, HIP Graph, autograd)
└── benchmarks/
    ├── bench_linear.py          # Clean >=512 MB rotating weight-pool benchmark
    └── bench_e2e_decoder.py     # Full 32-layer 8B backbone & real HuggingFace generate() bench
```

## Roadmap

- [x] **v0.1**: Skinny Linear (`M = 1..8`, FP16/BF16, Bias, Split-K, non-aligned fallback, `patch_model`, HIP Graph & `torch.compile` support)
- [ ] **v0.2**: Fused `RMSNorm (+ Residual Add)` and Fused `Gate + Up + SwiGLU` MLP kernels + HF `Qwen2` / `Llama` auto-patching
- [ ] **v0.3**: W4A16 (INT4 / GPTQ / AWQ) Non-Temporal GEMV for running 14B/32B models at full GDDR6 bandwidth on 24 GB RDNA GPUs
- [ ] **v0.4**: Wave32 Split-KV Decode Attention (GQA)

## License

MIT
