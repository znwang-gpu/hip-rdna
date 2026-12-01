import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 统一现代工程配色（GitHub 明/暗双模式都极其清晰）
BG_COLOR = "#FFFFFF"
PANEL_BG = "#F8FAFC"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"

C_BASE_1 = "#CBD5E1"   # 最弱基线 (浅灰)
C_BASE_2 = "#94A3B8"   # 次优基线 (中灰)
C_MID    = "#0284C7"   # hip-rdna 16-bit / 中间态 (科技蓝)
C_HERO   = "#E11D48"   # hip-rdna 最终态 (AMD 猩红)
C_PEAK   = "#D97706"   # 硬件峰值参考线 (琥珀金)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
})


def style_axis(ax):
    ax.set_facecolor(PANEL_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.5)


def make_hero_chart(out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=220)
    fig.patch.set_facecolor(BG_COLOR)

    fig.suptitle(
        "hip-rdna v0.4  |  AMD Radeon RX 7900 XTX (RDNA3 gfx1100, 960 GB/s GDDR6)",
        fontsize=15,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.97,
    )

    # =========================================================================
    # Panel 1: Real HF Qwen2.5-7B End-to-End Decode (tok/s)
    # =========================================================================
    ax1 = axes[0]
    style_axis(ax1)
    labels_1 = ["PyTorch\nBF16", "hip-rdna\n16-bit Fused", "hip-rdna\nW4A16 Lin", "hip-rdna\nW4A16 Fused"]
    vals_1 = [31.9, 52.8, 93.6, 109.5]
    tags_1 = ["1.00x", "1.66x", "2.94x", "3.44x"]
    colors_1 = [C_BASE_2, C_MID, "#FB7185", C_HERO]

    x1 = np.arange(len(labels_1))
    bars1 = ax1.bar(x1, vals_1, width=0.56, color=colors_1, edgecolor="none", zorder=3)
    ax1.set_title("1. Real HF Qwen2.5-7B Decode\n(StaticCache + HIP Graph)", fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=12)
    ax1.set_ylabel("Throughput (tok/s)", fontsize=10, fontweight="bold", color=TEXT_DARK)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_1, fontsize=8.8, color=TEXT_DARK)
    ax1.set_ylim(0, 132)

    for bar, val, tag in zip(bars1, vals_1, tags_1):
        is_hero = (val == max(vals_1))
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.5,
            f"{val:.1f}\n({tag})",
            ha="center",
            va="bottom",
            fontsize=9.2 if is_hero else 8.5,
            fontweight="bold" if is_hero else "semibold",
            color=C_HERO if is_hero else TEXT_DARK,
        )

    # =========================================================================
    # Panel 2: 32K Long-Context GQA Decode Attention (GB/s + Speedup)
    # =========================================================================
    ax2 = axes[1]
    style_axis(ax2)
    models_2 = ["Qwen2.5-7B\n(FP16, 64MB)", "Llama-3-8B\n(FP16, 128MB*)", "Qwen2.5-32B\n(BF16, 128MB*)"]
    sdpa_rep = [20.6, 38.8, 35.0]
    sdpa_gqa = [31.0, 57.3, 57.0]
    hip_attn = [587.0, 757.0, 729.0]
    speedups = ["28.5x", "19.5x", "20.9x"]

    x2 = np.arange(len(models_2))
    w = 0.25
    ax2.bar(x2 - w, sdpa_rep, width=w, color=C_BASE_1, label="SDPA (repeat_kv)", zorder=3)
    ax2.bar(x2,     sdpa_gqa, width=w, color=C_BASE_2, label="SDPA (gqa=True)", zorder=3)
    bars2 = ax2.bar(x2 + w, hip_attn, width=w, color=C_HERO, label="hip-rdna SplitKV", zorder=3)

    ax2.set_title("2. 32K GQA Decode Attention\n(Effective Bandwidth & Speedup)", fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=12)
    ax2.set_ylabel("Effective Bandwidth (GB/s)", fontsize=10, fontweight="bold", color=TEXT_DARK)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models_2, fontsize=8.8, color=TEXT_DARK)
    ax2.set_ylim(0, 930)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR, fontsize=8.2)

    for bar, val, sp in zip(bars2, hip_attn, speedups):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 18,
            f"{int(val)} GB/s\n({sp})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=C_HERO,
        )

    # =========================================================================
    # Panel 3: Near-Metal GDDR6 Bandwidth Utilization (% of 960 GB/s Peak)
    # =========================================================================
    ax3 = axes[2]
    style_axis(ax3)
    labels_3 = [
        "16-bit FFN\n(14B, M=1)",
        "W4A16 FFN\n(32B, M=1)",
        "64L 32B E2E\n(48.5 tok/s)",
        "32K GQA Attn\n(128MB KV*)",
    ]
    vals_3 = [881.0, 867.0, 804.9, 757.0]
    pcts_3 = [v / 960.0 * 100.0 for v in vals_3]
    colors_3 = [C_HERO, C_HERO, "#BE123C", C_MID]

    x3 = np.arange(len(labels_3))
    bars3 = ax3.bar(x3, vals_3, width=0.54, color=colors_3, zorder=3)
    ax3.axhline(960, color=C_PEAK, linestyle="--", linewidth=1.6, zorder=4)
    ax3.text(
        len(labels_3) - 0.52,
        975,
        "960 GB/s GDDR6 Theoretical Peak",
        ha="right",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color=C_PEAK,
    )

    ax3.set_title("3. Near-Metal GDDR6 Utilization\n(Full-Model E2E & Single Kernels)", fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=12)
    ax3.set_ylabel("Effective Bandwidth (GB/s)", fontsize=10, fontweight="bold", color=TEXT_DARK)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(labels_3, fontsize=8.8, color=TEXT_DARK)
    ax3.set_ylim(0, 1080)

    for bar, val, pct in zip(bars3, vals_3, pcts_3):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            val + 16,
            f"{val:.0f}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=TEXT_DARK,
        )

    fig.text(
        0.5,
        0.015,
        "*128 MB KV exceeds RX 7900 XTX's 96 MB Infinity Cache (pure sustained GDDR6 bandwidth). Environment: PyTorch 2.11, ROCm/HIP 7.13.",
        ha="center",
        fontsize=8.5,
        color=TEXT_MUTED,
        style="italic",
    )

    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.91])
    fig.savefig(out_path, dpi=220, facecolor=BG_COLOR)
    plt.close(fig)
    print(f"Saved README hero chart -> {out_path}")


def make_social_preview(out_path: str):
    """生成严格 1280x640 (2:1) 的 GitHub Social Preview 封面图"""
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor("#0F172A")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0F172A")
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 640)
    ax.axis("off")

    # 顶部猩红装饰条
    ax.add_patch(patches.Rectangle((0, 628), 1280, 12, facecolor=C_HERO, edgecolor="none"))

    # 主标题与副标题
    ax.text(72, 540, "hip-rdna", fontsize=56, fontweight="bold", color="#F8FAFC")
    ax.text(
        460,
        552,
        "v0.4",
        fontsize=22,
        fontweight="bold",
        color="#FDA4AF",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#881337", edgecolor="#E11D48", lw=1.5),
    )
    ax.text(
        72,
        472,
        "Near-Metal Wave32 HIP Kernels for Consumer AMD RDNA GPUs (gfx1100 / gfx1151 / gfx1201)",
        fontsize=17,
        color="#CBD5E1",
    )

    # 4 张核心数据卡片
    cards = [
        ("3.44x", "Qwen2.5-7B Decode", "31.9 -> 109.5 tok/s\nW4A16 Fused + HIP Graph"),
        ("805 GB/s", "64-Layer 32B E2E", "48.5 tok/s (B=1) | 166.5 (B=4)\n83.8% of 960 GB/s Peak"),
        ("28.5x", "32K GQA Attention", "757 GB/s Pure GDDR6\nZero-LDS Wave32 Split-KV"),
        ("0 Deps", "Streaming AWQ/GPTQ", "Direct Safetensors -> GPU\nNo AutoAWQ / Accelerate"),
    ]

    card_w, card_h, gap = 266, 275, 24
    start_x, start_y = 72, 130
    for i, (big, title, desc) in enumerate(cards):
        cx = start_x + i * (card_w + gap)
        rect = patches.FancyBboxPatch(
            (cx, start_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.02,rounding_size=18",
            facecolor="#1E293B",
            edgecolor="#334155" if i < 3 else "#0284C7",
            linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(cx + 22, start_y + 190, big, fontsize=34, fontweight="bold", color="#FB7185" if i < 3 else "#38BDF8")
        ax.text(cx + 22, start_y + 135, title, fontsize=15, fontweight="bold", color="#F8FAFC")
        ax.text(cx + 22, start_y + 52, desc, fontsize=12, color="#94A3B8", linespacing=1.55)

    # 底部标语
    ax.text(
        72,
        55,
        "Drop-in PyTorch & HuggingFace Acceleration  •  RX 7900 XTX Verified  •  MIT License",
        fontsize=14,
        color="#64748B",
    )

    fig.savefig(out_path, dpi=100, facecolor="#0F172A")
    plt.close(fig)
    print(f"Saved GitHub Social Preview (1280x640) -> {out_path}")


if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    make_hero_chart("assets/hip_rdna_v04_highlights.png")
    make_social_preview("assets/social_preview.png")
