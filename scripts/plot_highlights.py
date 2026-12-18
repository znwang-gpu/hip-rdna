import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Modern engineering palette (high contrast in both GitHub light & dark mode)
BG_COLOR   = "#FFFFFF"
PANEL_BG   = "#F8FAFC"
TEXT_DARK  = "#0F172A"
TEXT_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"

C_BASE     = "#94A3B8"   # Baseline (slate gray)
C_MID      = "#0284C7"   # Single-GPU / intermediate (tech blue)
C_MID_LT   = "#38BDF8"   # Lighter blue
C_HERO     = "#E11D48"   # Peak / Flagship (AMD crimson)
C_HERO_DK  = "#9F1239"   # Deep crimson (dual-GPU peak)
C_PEAK     = "#D97706"   # Hardware ceiling line (amber)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})


def style_axis(ax, grid_axis="y"):
    ax.set_facecolor(PANEL_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis == "y":
        ax.yaxis.grid(True, linestyle="--", alpha=0.7, color=GRID_COLOR, zorder=0)
    else:
        ax.xaxis.grid(True, linestyle="--", alpha=0.7, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.2)


def make_hero_chart(out_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 9.6), dpi=220)
    fig.patch.set_facecolor(BG_COLOR)

    fig.suptitle(
        "hip-rdna  |  Wave32 HIP Operators & Southbridge PCIe Comm on RX 7900 XTX (RDNA3 gfx1100)",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.972,
    )

    # =========================================================================
    # Panel 1 (Top-Left): Real End-to-End Decode Throughput (Pure PyTorch)
    # =========================================================================
    ax1 = axes[0, 0]
    style_axis(ax1, "y")

    x1 = np.array([0.0, 1.0, 2.0, 3.35, 4.35, 5.35])
    vals_1 = [10.01, 67.57, 121.41, 31.9, 52.8, 109.5]
    tags_1 = ["1.00x", "6.75x", "12.13x", "1.00x", "1.66x", "3.44x"]
    labels_1 = [
        "HF PyTorch\nBF16",
        "1x 7900 XTX\nW4A16+Graph",
        "2x TP=2\n+Native MTP",
        "PyTorch\nBF16",
        "16-bit\nFused",
        "W4A16\nFused",
    ]
    colors_1 = [C_BASE, C_MID, C_HERO, C_BASE, C_MID, C_HERO]

    bars1 = ax1.bar(x1, vals_1, width=0.62, color=colors_1, zorder=3)
    ax1.axvline(2.675, color="#CBD5E1", linestyle=":", linewidth=1.3, zorder=2)

    ax1.set_title(
        "1. End-to-End LLM Decode in Pure PyTorch (No GGUF / llama.cpp)",
        fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=10,
    )
    ax1.set_ylabel("Throughput (tok/s)", fontsize=10, fontweight="bold", color=TEXT_DARK)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_1, fontsize=8.4, color=TEXT_DARK)
    ax1.set_ylim(0, 162)

    ax1.text(
        1.0, 150, "Qwen4-35B-A3B (56B Total, Bit-Identical)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.9),
    )
    ax1.text(
        4.35, 150, "Qwen2.5-7B (Dense, StaticCache)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.9),
    )

    for i, (bar, val, tag) in enumerate(zip(bars1, vals_1, tags_1)):
        is_hero = i in (2, 5)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.8,
            f"{val:.1f}\n({tag})",
            ha="center", va="bottom",
            fontsize=9.0 if is_hero else 8.4,
            fontweight="bold" if is_hero else "semibold",
            color=C_HERO if is_hero else TEXT_DARK,
        )

    # =========================================================================
    # Panel 2 (Top-Right): Dual-GPU Southbridge PCIe 3.0 x4 AllReduce Latency
    # =========================================================================
    ax2 = axes[0, 1]
    style_axis(ax2, "y")

    x2 = np.array([0.0, 1.0])
    vals_2 = [295.1, 10.0]
    labels_2 = [
        "PyTorch / ROCm Staging Copy\n(Non-P2P Southbridge PCIe 3.0 x4)",
        "hip_rdna.comm\n(Zero-Copy Coherent Spin-Wait)",
    ]
    ax2.bar(x2, vals_2, width=0.46, color=[C_BASE, C_HERO], zorder=3)

    ax2.set_title(
        "2. Consumer Dual-GPU AllReduce Latency (4 KB, No P2P / 3.3 GB/s Link)",
        fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=10,
    )
    ax2.set_ylabel("Latency (us)  [Lower is Better]", fontsize=10, fontweight="bold", color=TEXT_DARK)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_2, fontsize=8.8, color=TEXT_DARK)
    ax2.set_xlim(-0.55, 1.65)
    ax2.set_ylim(0, 355)

    ax2.text(
        0.0, 295.1 + 7, "295.1 us",
        ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=TEXT_DARK,
    )
    ax2.text(
        1.0, 10.0 + 7, "10.0 us\n(29.4x faster)",
        ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=C_HERO,
    )

    ax2.annotate(
        "",
        xy=(0.94, 72), xytext=(0.27, 205),
        arrowprops=dict(
            arrowstyle="->,head_width=0.35,head_length=0.45",
            color=C_HERO, lw=2.2, connectionstyle="arc3,rad=-0.12",
        ),
        zorder=4,
    )
    ax2.text(
        0.44, 0.90,
        "29.4x Lower Latency\n"
        "- 80 AllReduces (40L) = 0.80 ms/tok\n"
        "- Zero-CPU Dual HIP Graph Replay\n"
        "- Single-proc & POSIX SHM (torchrun)",
        transform=ax2.transAxes,
        ha="left", va="top",
        fontsize=8.6, color=TEXT_DARK, linespacing=1.55,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#FFF1F2", edgecolor=C_HERO, lw=1.3),
        zorder=5,
    )

    # =========================================================================
    # Panel 3 (Bottom-Left): Core Wave32 Operator Speedups (Log Scale)
    # =========================================================================
    ax3 = axes[1, 0]
    style_axis(ax3, "x")

    ops_3 = [
        "GatedDeltaNet Conv1d\n(180.7 -> 26.8 us)",
        "GatedDeltaRule Wave32\n(450.5 -> 28.3 us, err=0)",
        "32K GQA Attention\n(vs PyTorch gqa=True)",
        "32K GQA Attention\n(vs HF repeat_kv)",
        "Top-8 W4A16 MoE (M=1)\n(40 layers in 1.99 ms)",
        "Top-8 W4A16 MoE (M=8)\n(807 GB/s effective)",
    ]
    speedups_3 = [6.7, 15.9, 18.9, 28.5, 60.6, 153.2]
    colors_3 = [C_MID_LT, C_MID, C_MID, "#FB7185", C_HERO, C_HERO_DK]

    y3 = np.arange(len(ops_3))
    bars3 = ax3.barh(y3, speedups_3, height=0.60, color=colors_3, zorder=3)
    ax3.set_xscale("log")
    ax3.set_xlim(1, 380)
    ax3.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax3.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v)}x"))

    ax3.set_title(
        "3. Wave32 Kernel Speedups vs PyTorch / HF Baselines (Log Scale)",
        fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=10,
    )
    ax3.set_xlabel("Speedup over PyTorch / HuggingFace Baseline", fontsize=10, fontweight="bold", color=TEXT_DARK)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(ops_3, fontsize=8.5, color=TEXT_DARK)

    for i, (bar, val) in enumerate(zip(bars3, speedups_3)):
        is_top = i >= 3
        ax3.text(
            val * 1.12,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}x",
            ha="left", va="center",
            fontsize=9.4 if is_top else 8.8,
            fontweight="bold",
            color=C_HERO if is_top else TEXT_DARK,
        )

    # =========================================================================
    # Panel 4 (Bottom-Right): Single-GPU & Dual-GPU Effective GDDR6 Bandwidth
    # =========================================================================
    ax4 = axes[1, 1]
    style_axis(ax4, "y")

    ax4.axvspan(2.62, 4.85, color="#FFF1F2", alpha=0.6, zorder=0)
    ax4.axvline(2.62, color="#FDA4AF", linestyle=":", linewidth=1.3, zorder=2)

    x4 = np.array([0.0, 1.0, 2.0, 3.25, 4.25])
    vals_4 = [757.0, 804.9, 881.0, 1312.0, 1575.0]
    sub_4 = ["78.9%", "83.8%", "91.8%", "1.74x TP=2", "1.78x TP=2"]
    labels_4 = [
        "32K GQA\n(128MB*)",
        "64L 32B E2E\n(48.5 tok/s)",
        "16-bit FFN\n(14B, M=1)",
        "70B W4A16\nFFN (TP=2)",
        "32B BF16\nFFN (TP=2)",
    ]
    colors_4 = [C_MID, C_MID, "#E11D48", C_HERO, C_HERO_DK]

    bars4 = ax4.bar(x4, vals_4, width=0.60, color=colors_4, zorder=3)
    ax4.axhline(960, color=C_PEAK, linestyle="--", linewidth=1.6, zorder=4)
    ax4.text(
        -0.42, 1005,
        "1x RX 7900 XTX Peak (960 GB/s)",
        ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=C_PEAK,
    )

    ax4.text(
        1.0, 2030, "Single RX 7900 XTX",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.9),
    )
    ax4.text(
        3.75, 2030, "Dual-GPU TP=2 (Southbridge)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_HERO_DK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#FDA4AF", lw=0.9),
    )

    ax4.set_title(
        "4. Sustained GDDR6 Bandwidth: Single-GPU & Dual-GPU TP=2",
        fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=10,
    )
    ax4.set_ylabel("Effective Bandwidth (GB/s)", fontsize=10, fontweight="bold", color=TEXT_DARK)
    ax4.set_xticks(x4)
    ax4.set_xticklabels(labels_4, fontsize=8.5, color=TEXT_DARK)
    ax4.set_xlim(-0.52, 4.80)
    ax4.set_ylim(0, 2200)

    for i, (bar, val, sub) in enumerate(zip(bars4, vals_4, sub_4)):
        cx = bar.get_x() + bar.get_width() / 2
        if i < 3:
            # Place single-GPU labels cleanly inside top of bar so 960 GB/s line stays spotless
            ax4.text(
                cx, val - 55,
                f"{val:,.0f}\n({sub})",
                ha="center", va="top",
                fontsize=8.8, fontweight="bold", color="#FFFFFF",
                zorder=5,
            )
        else:
            ax4.text(
                cx, val + 35,
                f"{val:,.0f}\n({sub})",
                ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color=C_HERO_DK,
                zorder=5,
            )

    fig.text(
        0.5, 0.012,
        "*128 MB KV exceeds RX 7900 XTX's 96 MB Infinity Cache (pure GDDR6). Dual-GPU tests run with GPU 1 on non-P2P Southbridge PCIe 3.0 x4. ROCm 7.13 / PyTorch 2.11.",
        ha="center", fontsize=8.5, color=TEXT_MUTED, style="italic",
    )

    plt.tight_layout(rect=[0.0, 0.035, 1.0, 0.935], h_pad=2.4, w_pad=2.2)
    fig.savefig(out_path, dpi=220, facecolor=BG_COLOR)
    plt.close(fig)
    print(f"Saved README hero chart -> {out_path}")


def make_social_preview(out_path: str):
    """Generate 1280x640 (2:1) GitHub Social Preview banner (pure ASCII, zero font fallback issues)"""
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor("#0F172A")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0F172A")
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 640)
    ax.axis("off")

    # Top crimson accent strip
    ax.add_patch(patches.Rectangle((0, 628), 1280, 12, facecolor=C_HERO, edgecolor="none"))

    # Title & badge (generous spacing, zero overlap)
    ax.text(56, 536, "hip-rdna", fontsize=52, fontweight="bold", color="#F8FAFC")
    ax.text(
        445, 549, "Wave32 HIP + PCIe Comm",
        fontsize=16.5, fontweight="bold", color="#FDA4AF",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#881337", edgecolor="#E11D48", lw=1.5),
    )
    ax.text(
        56, 470,
        "Near-Metal Wave32 Kernels & Dual-GPU Southbridge AllReduce for Consumer AMD RDNA GPUs",
        fontsize=16.0, color="#CBD5E1",
    )

    # 4 flagship metric cards (symmetrical 56px margins, generous inner width)
    cards = [
        ("121.4 t/s", "Qwen4-35B-A3B (12.1x)", "Pure PyTorch | 2x TP=2 + MTP\n67.6 t/s Single GPU | Bit-Exact"),
        ("10.0 us",   "Southbridge AllReduce", "295.1 -> 10.0 us (29.4x, No P2P)\n1,575 GB/s Dual-GPU TP=2"),
        ("153.2x",    "MoE | GQA | DeltaNet",  "Top-8 W4A16 MoE (61x-153x)\n32K GQA 28.5x | DeltaRule 15.9x"),
        ("109.5 t/s", "Dense 7B & 32B E2E",    "Qwen2.5-7B 3.44x (5.5 GiB)\n64L 32B 805 GB/s | AWQ/GPTQ"),
    ]

    card_w, card_h, gap = 277, 275, 20
    start_x, start_y = 56, 130
    for i, (big, title, desc) in enumerate(cards):
        cx = start_x + i * (card_w + gap)
        rect = patches.FancyBboxPatch(
            (cx, start_y), card_w, card_h,
            boxstyle="round,pad=0.02,rounding_size=18",
            facecolor="#1E293B",
            edgecolor="#E11D48" if i < 2 else "#334155",
            linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(cx + 18, start_y + 190, big, fontsize=29, fontweight="bold", color="#FB7185" if i < 2 else "#38BDF8")
        ax.text(cx + 18, start_y + 135, title, fontsize=12.6, fontweight="bold", color="#F8FAFC")
        ax.text(cx + 18, start_y + 52, desc, fontsize=10.5, color="#94A3B8", linespacing=1.6)

    # Bottom footer (pure ASCII separators)
    ax.text(
        56, 52,
        "RX 7900 XTX (gfx1100) Verified  |  RDNA3.5 (gfx1151) & RDNA4 (gfx1201) Ready  |  Zero-Dep PyTorch / HF  |  MIT",
        fontsize=12.8, color="#64748B",
    )

    fig.savefig(out_path, dpi=100, facecolor="#0F172A")
    plt.close(fig)
    print(f"Saved GitHub Social Preview (1280x640) -> {out_path}")


if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    make_hero_chart("assets/hip_rdna_highlights.png")
    make_social_preview("assets/social_preview.png")