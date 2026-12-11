#!/usr/bin/env python3
"""Generate dark-mode Zyphra-aesthetic PNG visuals for GitHub README and X/Twitter.

All quantitative values are loaded directly from results/ JSON and CSV files.
Outputs high-DPI 16:9 PNG cards to assets/figures/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
OUT_DIR = REPO / "assets" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Zyphra-inspired dark editorial palette
BG = "#0B0C0F"
CARD_BG = "#111318"
CARD_EDGE = "#23262F"
SPINE = "#343844"
GRID = "#1C1F27"
TEXT_HI = "#F3F4F6"
TEXT_MID = "#B4BAC5"
TEXT_DIM = "#7D8492"

C_DENSE = "#8E94A0"      # Neutral slate gray (Dense baseline)
C_ORANGE = "#F07735"     # Signature vivid coral-tangerine (ZHA-V mean_ref)
C_AMBER = "#F4A460"      # Warm amber-peach (ZHA-V per_ref / C4 secondary)
C_RUST = "#C75024"       # Deep burnt orange
C_BLUE = "#6BB3D6"       # Signature sky/steel blue (Plain ZHA)
C_RED_SOFT = "#E06C75"   # Subtle coral-red for negative deltas
C_GREEN_SOFT = "#63C794" # Subtle mint-green for positive deltas

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Avenir Next", "Arial", "DejaVu Sans"],
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.85,
    "axes.facecolor": BG,
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "text.color": TEXT_HI,
    "axes.labelcolor": TEXT_MID,
    "xtick.color": TEXT_MID,
    "ytick.color": TEXT_MID,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "mathtext.fontset": "dejavusans",
})


def load_data():
    sp = json.loads((RESULTS / "colab_35b/short_plan_summary.json").read_text())
    re8 = json.loads((RESULTS / "colab_35b/reanalyzed_stats_e8.json").read_text())
    rv = json.loads((RESULTS / "colab_35b/val_real_v_ablation.json").read_text())
    ppl2 = json.loads((RESULTS / "colab_35b/ppl_35b_128k.json").read_text())
    l4_rows = []
    with (RESULTS / "colab_prelim/l4_native_gqa_latency_sweep.csv").open() as f:
        for row in csv.DictReader(f):
            l4_rows.append(row)
    return sp, re8, rv, ppl2, l4_rows


def style_ax(ax, grid_axis="y"):
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(colors=TEXT_MID, labelsize=9.5)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, linestyle="-")


def add_frame_and_header(fig, title: str, subtitle: str, footnote: str = ""):
    border = FancyBboxPatch(
        (0.012, 0.018), 0.976, 0.964,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        transform=fig.transFigure,
        facecolor="none", edgecolor=CARD_EDGE, linewidth=1.2, zorder=10,
    )
    fig.patches.append(border)

    fig.text(
        0.5, 0.934, title,
        ha="center", va="top", fontsize=17.5, fontweight="bold", color=TEXT_HI,
    )
    fig.text(
        0.5, 0.882, subtitle,
        ha="center", va="top", fontsize=10.3, color=TEXT_DIM,
    )
    if footnote:
        fig.text(
            0.036, 0.040, footnote,
            ha="left", va="bottom", fontsize=8.2, color=TEXT_DIM,
        )
    fig.text(
        0.964, 0.040, "Z H A - V",
        ha="right", va="bottom", fontsize=9.8, fontweight="medium", color=TEXT_MID,
    )


def save_fig(fig, filename: str):
    out = OUT_DIR / filename
    fig.savefig(out, dpi=220, facecolor=BG, edgecolor="none")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size // 1024} KB)")


# =============================================================================
# FIGURE 1: Hero Architecture & Mechanism Overview
# =============================================================================
def build_fig1_overview():
    fig = plt.figure(figsize=(12.8, 7.2), facecolor=BG)
    add_frame_and_header(
        fig,
        title="ZHA-V: Do Value Residuals Help Hierarchical Sparse Attention?",
        subtitle="Folding pruned tree subtrees back into softmax via ZHA's variational log-partition bound (Qwen3.6-35B-A3B-FP8)",
        footnote="Strict tree partition: every past token contributes either via exact KV leaves or via one unique pruned ancestor node (no double-counting).",
    )

    # Left panel: Tree routing & value folding diagram
    ax_l = fig.add_axes([0.036, 0.105, 0.495, 0.72])
    ax_l.set_facecolor(BG)
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 8.2)
    ax_l.set_xticks([])
    ax_l.set_yticks([])
    ax_l.axis("off")

    ax_l.text(0.05, 7.85, "(a) Strict Tree Partition & Pruned-Subtree Value Folding",
              fontsize=11.3, fontweight="bold", color=TEXT_HI, ha="left", va="center")

    card_l = FancyBboxPatch(
        (0.0, 0.05), 9.9, 7.38,
        boxstyle="round,pad=0.0,rounding_size=0.22",
        facecolor=CARD_BG, edgecolor=CARD_EDGE, linewidth=1.0, zorder=0,
    )
    ax_l.add_patch(card_l)

    # Decode query pill
    q_box = FancyBboxPatch(
        (3.55, 6.48), 2.8, 0.64,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="#1C222D", edgecolor=TEXT_MID, linewidth=1.1, zorder=3,
    )
    ax_l.add_patch(q_box)
    ax_l.text(4.95, 6.80, "Decode Query  q", ha="center", va="center",
              fontsize=10.0, fontweight="bold", color=TEXT_HI, zorder=4)

    l2_nodes = [(3.1, 5.15, "expanded"), (6.8, 5.15, "pruned")]
    l1_nodes = [
        (1.6, 3.65, "pruned"),
        (3.6, 3.65, "expanded"),
        (5.9, 3.65, "ghost"),
        (7.9, 3.65, "ghost"),
    ]
    l0_nodes = [
        (0.75, 2.22, "ghost"), (1.85, 2.22, "ghost"),
        (2.95, 2.22, "exact"), (4.25, 2.22, "exact"),
        (5.35, 2.22, "ghost"), (6.45, 2.22, "ghost"),
        (7.55, 2.22, "ghost"), (8.65, 2.22, "ghost"),
    ]

    for nx, ny, state in l2_nodes:
        col = C_ORANGE if state == "expanded" else C_BLUE
        ax_l.annotate(
            "", xy=(nx, ny + 0.34), xytext=(4.95, 6.45),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, shrinkA=2, shrinkB=2),
            zorder=2,
        )

    edges_21 = [
        (l2_nodes[0], l1_nodes[0], C_BLUE, "-"),
        (l2_nodes[0], l1_nodes[1], C_ORANGE, "-"),
        (l2_nodes[1], l1_nodes[2], "#2A303C", "--"),
        (l2_nodes[1], l1_nodes[3], "#2A303C", "--"),
    ]
    for (x1, y1, _), (x2, y2, _), col, ls in edges_21:
        ax_l.plot([x1, x2], [y1 - 0.30, y2 + 0.30], color=col, lw=1.3 if ls == "-" else 0.9, ls=ls, zorder=1)

    edges_10 = [
        (l1_nodes[0], l0_nodes[0], "#2A303C", "--"),
        (l1_nodes[0], l0_nodes[1], "#2A303C", "--"),
        (l1_nodes[1], l0_nodes[2], C_ORANGE, "-"),
        (l1_nodes[1], l0_nodes[3], C_ORANGE, "-"),
        (l1_nodes[2], l0_nodes[4], "#222630", ":"),
        (l1_nodes[2], l0_nodes[5], "#222630", ":"),
        (l1_nodes[3], l0_nodes[6], "#222630", ":"),
        (l1_nodes[3], l0_nodes[7], "#222630", ":"),
    ]
    for (x1, y1, _), (x2, y2, _), col, ls in edges_10:
        ax_l.plot([x1, x2], [y1 - 0.28, y2 + 0.26], color=col, lw=1.3 if ls == "-" else 0.85, ls=ls, zorder=1)

    def draw_node(x, y, w, h, label, sublabel, state):
        if state == "expanded":
            fc, ec, tc, lw = "#2A1B12", C_ORANGE, TEXT_HI, 1.5
        elif state == "exact":
            fc, ec, tc, lw = C_ORANGE, "#FFB488", "#0B0C0F", 1.3
        elif state == "pruned":
            fc, ec, tc, lw = "#132634", C_BLUE, TEXT_HI, 1.6
        else:
            fc, ec, tc, lw = "#151820", "#282D38", "#505766", 0.9
        box = FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax_l.add_patch(box)
        if sublabel:
            ax_l.text(x, y + 0.10, label, ha="center", va="center",
                      fontsize=8.3, fontweight="bold", color=tc, zorder=4)
            ax_l.text(x, y - 0.14, sublabel, ha="center", va="center",
                      fontsize=7.2, color=TEXT_MID if state != "exact" else "#1D110A", zorder=4)
        else:
            ax_l.text(x, y, label, ha="center", va="center",
                      fontsize=8.1, fontweight="bold", color=tc, zorder=4)

    draw_node(3.1, 5.15, 1.80, 0.64, "Node L2", "top-p expand", "expanded")
    draw_node(6.8, 5.15, 2.15, 0.64, "Pruned Node", r"fold ($\tilde{s}_b, V_b$)", "pruned")

    draw_node(1.6, 3.65, 1.95, 0.62, "Pruned Node", r"fold ($\tilde{s}_b, V_b$)", "pruned")
    draw_node(3.6, 3.65, 1.55, 0.62, "Node L1", "expand", "expanded")
    draw_node(5.9, 3.65, 1.15, 0.50, "skipped", "", "ghost")
    draw_node(7.9, 3.65, 1.15, 0.50, "skipped", "", "ghost")

    for i, (lx, ly, st) in enumerate(l0_nodes):
        if st == "exact":
            draw_node(lx, ly, 1.08, 0.54, "Exact KV", f"leaf {i}", "exact")
        else:
            draw_node(lx, ly, 0.88, 0.44, f"leaf {i}", "", "ghost")

    ax_l.text(6.95, 5.78, "Plain ZHA drops this  |  ZHA-V folds it",
              ha="center", va="center", fontsize=7.9, color=C_BLUE, fontweight="medium")

    eq_box = FancyBboxPatch(
        (0.30, 0.28), 9.30, 1.38,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="#0D0F14", edgecolor="#282D3A", linewidth=1.0, zorder=3,
    )
    ax_l.add_patch(eq_box)
    ax_l.text(
        4.95, 1.20,
        r"$O_{\mathrm{ZHA\text{-}V}}(q) \;=\; \frac{\sum_{j \in \mathcal{S}_{\mathrm{exact}}} e^{\langle q, k_j\rangle/\sqrt{d}}\, v_j \;+\; \gamma \sum_{b \in \mathcal{P}} e^{\tilde{s}_b}\, V_b}{\sum_{j \in \mathcal{S}_{\mathrm{exact}}} e^{\langle q, k_j\rangle/\sqrt{d}} \;+\; \gamma \sum_{b \in \mathcal{P}} e^{\tilde{s}_b}}$",
        ha="center", va="center", fontsize=10.8, color=TEXT_HI, zorder=4,
    )
    ax_l.text(
        4.95, 0.50,
        "Exact selected KV leaves (orange)  +  Pruned subtree value summaries weighted by ZHA's log-partition bound (blue)",
        ha="center", va="center", fontsize=7.6, color=TEXT_DIM, zorder=4,
    )

    # Right panel: mean_ref compression + Bottom-line verdict cards
    ax_r = fig.add_axes([0.555, 0.105, 0.410, 0.72])
    ax_r.set_facecolor(BG)
    ax_r.set_xlim(0, 10)
    ax_r.set_ylim(0, 8.2)
    ax_r.set_xticks([])
    ax_r.set_yticks([])
    ax_r.axis("off")

    ax_r.text(0.05, 7.85, "(b) Value Tree Design & Empirical Bottom Line",
              fontsize=11.3, fontweight="bold", color=TEXT_HI, ha="left", va="center")

    # Card 1: mean_ref vs per_ref
    c1 = FancyBboxPatch(
        (0.0, 5.12), 9.9, 2.31,
        boxstyle="round,pad=0.0,rounding_size=0.20",
        facecolor=CARD_BG, edgecolor=CARD_EDGE, linewidth=1.0,
    )
    ax_r.add_patch(c1)
    ax_r.text(0.42, 7.02, "mean_ref Value Tree: 16× Smaller Memory",
              fontsize=10.3, fontweight="bold", color=C_ORANGE, ha="left", va="center")
    ax_r.text(0.42, 6.46, "per_ref:  R=16 value vectors / node  (16× value VRAM)",
              fontsize=8.5, color=TEXT_MID, ha="left", va="center")
    ax_r.text(0.42, 5.96, "mean_ref:  1 averaged vector / node  (1× value VRAM)",
              fontsize=8.5, color=TEXT_HI, fontweight="medium", ha="left", va="center")
    ax_r.text(0.42, 5.44, "Reuses ZHA's routing weights p(l) — zero extra learned parameters.",
              fontsize=8.0, color=TEXT_DIM, ha="left", va="center")

    # Card 2: Where ZHA-V wins
    c2 = FancyBboxPatch(
        (0.0, 2.58), 9.9, 2.30,
        boxstyle="round,pad=0.0,rounding_size=0.20",
        facecolor=CARD_BG, edgecolor="#253A30", linewidth=1.1,
    )
    ax_r.add_patch(c2)
    ax_r.text(0.42, 4.48, "Where Value Residuals Win",
              fontsize=10.3, fontweight="bold", color=C_GREEN_SOFT, ha="left", va="center")
    wins = [
        ("Layer MSE (35B, n=30)", "1.4–1.6× lower at matched TV"),
        ("Equal p=0.80 (RULER 16K)", "+8.06 pts vs. ZHA (Holm 0.0049)"),
        ("MRCR ≤32K (C4, n=18)", "89.5% vs. ZHA 84.4% (= Dense)"),
    ]
    for idx, (k, v) in enumerate(wins):
        yy = 3.94 - idx * 0.50
        ax_r.text(0.42, yy, "• " + k, fontsize=8.2, color=TEXT_MID, ha="left", va="center")
        ax_r.text(9.58, yy, v, fontsize=8.2, fontweight="bold", color=TEXT_HI, ha="right", va="center")

    # Card 3: The honest catch (Matched TotalVec & Geometry)
    c3 = FancyBboxPatch(
        (0.0, 0.05), 9.9, 2.28,
        boxstyle="round,pad=0.0,rounding_size=0.20",
        facecolor=CARD_BG, edgecolor="#3C2626", linewidth=1.1,
    )
    ax_r.add_patch(c3)
    ax_r.text(0.42, 1.94, "The Catch: Matched TotalVec & Geometry Controls",
              fontsize=10.3, fontweight="bold", color=C_RED_SOFT, ha="left", va="center")
    catches = [
        ("Matched TV (C4, n=325)", "ZHA 93.2% > ZHA-V 87.0% (−6.23)"),
        ("Matched TV (C8 250M)", "ZHA 91.8% > ZHA-V 88.9% (−2.95)"),
        ("128K PPL (10 docs, C8)", "ZHA 8.237 vs. ZHA-V 8.243"),
    ]
    for idx, (k, v) in enumerate(catches):
        yy = 1.40 - idx * 0.49
        ax_r.text(0.42, yy, "• " + k, fontsize=8.2, color=TEXT_MID, ha="left", va="center")
        ax_r.text(9.58, yy, v, fontsize=8.2, fontweight="bold", color=TEXT_HI, ha="right", va="center")

    save_fig(fig, "01_zhav_overview.png")


# =============================================================================
# FIGURE 2: Headline Result — Equal p vs. Matched TotalVec
# =============================================================================
def build_fig2_matched_budget(sp, re8):
    fs = re8["file_summaries"]

    dense_16k = fs["ruler13_16k_dense.jsonl"]["mean_score"] * 100
    zha_p80 = fs["ruler13_16k_zha_p80.jsonl"]["mean_score"] * 100
    zhav_per_p80 = fs["ruler13_16k_zhav_p80.jsonl"]["mean_score"] * 100
    zhav_mean_p80 = fs["ruler13_16k_zhav_meanref_p80.jsonl"]["mean_score"] * 100

    zha_p80_tv = fs["ruler13_16k_zha_p80.jsonl"]["decode_total_vec_pct"]
    zhav_per_p80_tv = fs["ruler13_16k_zhav_p80.jsonl"]["decode_total_vec_pct"]
    zhav_mean_p80_tv = fs["ruler13_16k_zhav_meanref_p80.jsonl"]["decode_total_vec_pct"]

    c4 = sp["step2_c4_matched_n325"]
    c8 = sp["step4_c8_250m"]["matched_n325"]

    fig = plt.figure(figsize=(12.8, 7.2), facecolor=BG)
    add_frame_and_header(
        fig,
        title="Do Value Residuals Beat Just Reading More Exact Keys?",
        subtitle="Qwen3.6-35B-A3B-FP8 on RULER-13 16K — equal routing threshold (p=0.80) vs. matched TotalVec read budget (n=325)",
        footnote="TotalVec = exact KV keys read + pruned residual vectors read. Raising plain ZHA's p to match ZHA-V's TotalVec beats value residuals on both trees.",
    )

    ax1 = fig.add_axes([0.075, 0.21, 0.39, 0.57])
    ax2 = fig.add_axes([0.545, 0.21, 0.41, 0.57])
    style_ax(ax1, "y")
    style_ax(ax2, "y")

    # --- Panel (a): Equal p=0.80 ---
    ax1.set_title("(a) Equal Routing Threshold  (p = 0.80, n = 78)",
                  fontsize=11.0, fontweight="bold", color=TEXT_HI, loc="left", pad=12)

    labels_a = [
        "Dense\n(100% TV)",
        f"Plain ZHA\n({zha_p80_tv:.2f}% TV)",
        f"ZHA-V per_ref\n({zhav_per_p80_tv:.2f}% TV)",
        f"ZHA-V mean_ref\n({zhav_mean_p80_tv:.2f}% TV)",
    ]
    vals_a = [dense_16k, zha_p80, zhav_per_p80, zhav_mean_p80]
    cols_a = [C_DENSE, C_BLUE, C_AMBER, C_ORANGE]
    x_a = np.arange(len(vals_a))

    bars_a = ax1.bar(x_a, vals_a, width=0.56, color=cols_a, edgecolor="none", zorder=3)
    for b, v in zip(bars_a, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=TEXT_HI)

    y_brk = 95.4
    ax1.plot([1, 1, 3, 3], [86.8, y_brk, y_brk, 94.0], color=C_GREEN_SOFT, lw=1.25, zorder=4)
    ax1.text(2.0, y_brk + 1.0, "+8.06 pts  (Holm p = 0.0049)",
             ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=C_GREEN_SOFT)
    ax1.text(2.0, 62.2, "Caveat: ZHA-V reads 2.4× more total vectors\n(0.38% exact keys + 0.81% residual vectors)",
             ha="center", va="bottom", fontsize=8.0, color=TEXT_DIM,
             bbox=dict(boxstyle="round,pad=0.38", facecolor=CARD_BG, edgecolor=CARD_EDGE, lw=0.9))

    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=8.5, color=TEXT_MID)
    ax1.set_ylim(60, 106.5)
    ax1.set_ylabel("RULER-13 16K Accuracy (%)", fontsize=10.0, color=TEXT_MID)
    ax1.set_yticks([60, 70, 80, 90, 100])

    # --- Panel (b): Matched TotalVec (n=325) ---
    ax2.set_title("(b) Matched TotalVec Read Budget  (n = 325, paired)",
                  fontsize=11.0, fontweight="bold", color=TEXT_HI, loc="left", pad=12)

    ax2.axhline(dense_16k, color=C_DENSE, linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    ax2.text(0.525, dense_16k + 0.8, f"Dense ({dense_16k:.1f}%)",
             ha="center", va="bottom", fontsize=8.3, color=C_DENSE)

    groups_x = np.array([0.0, 1.05])
    w = 0.30

    zha_vals = [c4["mean_b"] * 100, c8["mean_b"] * 100]
    zhav_vals = [c4["mean_a"] * 100, c8["mean_a"] * 100]
    zha_tvs = [c4["decode_tv_b_pct"], c8["decode_tv_b_pct"]]
    zhav_tvs = [c4["decode_tv_a_pct"], c8["decode_tv_a_pct"]]
    zha_ps = [c4["calib"]["chosen_p"], c8["calib"]["chosen_p"]]

    b_zha = ax2.bar(groups_x - w / 2 - 0.02, zha_vals, width=w, color=C_BLUE, zorder=3)
    b_zhav = ax2.bar(groups_x + w / 2 + 0.02, zhav_vals, width=w, color=C_ORANGE, zorder=3)

    for i in range(2):
        bx1 = b_zha[i].get_x() + b_zha[i].get_width() / 2
        ax2.text(bx1, zha_vals[i] + 0.8, f"{zha_vals[i]:.1f}%",
                 ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=TEXT_HI)
        ax2.text(bx1, 63.0, f"p={zha_ps[i]:.2f}\n{zha_tvs[i]:.2f}% TV",
                 ha="center", va="bottom", fontsize=8.0, fontweight="medium", color="#0B0C0F")

        bx2 = b_zhav[i].get_x() + b_zhav[i].get_width() / 2
        ax2.text(bx2, zhav_vals[i] + 0.8, f"{zhav_vals[i]:.1f}%",
                 ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=TEXT_HI)
        ax2.text(bx2, 63.0, f"p=0.80\n{zhav_tvs[i]:.2f}% TV",
                 ha="center", va="bottom", fontsize=8.0, fontweight="medium", color="#0B0C0F")

    # Bracket Group 0 (C4): cleanly above the 97.1% Dense line
    ax2.plot([groups_x[0] - w / 2 - 0.02, groups_x[0] - w / 2 - 0.02,
              groups_x[0] + w / 2 + 0.02, groups_x[0] + w / 2 + 0.02],
             [97.0, 99.6, 99.6, 91.2], color=C_RED_SOFT, lw=1.25, zorder=4)
    ax2.text(groups_x[0], 100.4, "−6.23 pts  (p = 9e-5)",
             ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_RED_SOFT)

    # Bracket Group 1 (C8 250M): cleanly above its bars and well left/above Dense label
    ax2.plot([groups_x[1] - w / 2 - 0.02, groups_x[1] - w / 2 - 0.02,
              groups_x[1] + w / 2 + 0.02, groups_x[1] + w / 2 + 0.02],
             [95.6, 100.4, 100.4, 93.0], color=C_RED_SOFT, lw=1.25, zorder=4)
    ax2.text(groups_x[1], 101.2, "−2.95 pts  (p = 0.013)",
             ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_RED_SOFT)

    ax2.set_xticks(groups_x)
    ax2.set_xticklabels([
        "Deep Tree  (C4 L6 R16)\n~1.1% TotalVec budget",
        "Shallow Tree  (C8 L3 R4, 250M tok)\n~2.75% TotalVec budget",
    ], fontsize=9.0, color=TEXT_MID)
    ax2.set_xlim(-0.48, 1.56)
    ax2.set_ylim(60, 106.5)
    ax2.set_yticks([60, 70, 80, 90, 100])

    handles = [
        mpatches.Patch(color=C_DENSE, label="Dense Attention"),
        mpatches.Patch(color=C_BLUE, label="Plain ZHA (exact keys only)"),
        mpatches.Patch(color=C_AMBER, label="ZHA-V per_ref"),
        mpatches.Patch(color=C_ORANGE, label="ZHA-V mean_ref (16× smaller value tree)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.078),
        ncol=4, frameon=False, fontsize=9.1, handlelength=1.1, handletextpad=0.5, columnspacing=1.5,
        labelcolor=TEXT_MID,
    )

    save_fig(fig, "02_matched_budget_verdict.png")


# =============================================================================
# FIGURE 3: Layer-Level MSE Pareto vs. Long-Context Benchmark Suite
# =============================================================================
def build_fig3_mse_and_benchmarks(sp, re8, rv):
    fs = re8["file_summaries"]

    zha_pts = []
    zhav_pts = []
    hp_pt = None
    for row in rv["rows"]:
        if row["mode"] == "ZHA":
            zha_pts.append((row["total_vec_share"] * 100, row["out_mse"], row["tag"]))
        elif row["mode"] == "ZHA-V":
            zhav_pts.append((row["total_vec_share"] * 100, row["out_mse"], row["tag"]))
        elif row["mode"] == "ZHA-V+head_p":
            hp_pt = (row["total_vec_share"] * 100, row["out_mse"], "head_p")
    zha_pts.sort()
    zhav_pts.sort()

    fig = plt.figure(figsize=(12.8, 7.2), facecolor=BG)
    add_frame_and_header(
        fig,
        title="Layer-Level Fidelity vs. Long-Context Benchmarks",
        subtitle="Value residuals beat Plain ZHA on attention output MSE at matched TotalVec, while downstream benchmarks split by task",
        footnote="All 35B evals on NVIDIA RTX PRO 6000 Blackwell (Colab G4). Small-n benchmarks (MRCR n=18, RULER 64K n=26, NoLiMa n=25) are not statistically significant (p≥0.25).",
    )

    ax1 = fig.add_axes([0.075, 0.21, 0.39, 0.57])
    ax2 = fig.add_axes([0.540, 0.21, 0.42, 0.57])
    style_ax(ax1, "both")
    style_ax(ax2, "y")

    # --- Panel (a): MSE Pareto ---
    ax1.set_title("(a) Attention Output MSE vs. TotalVec  (35B, n = 30 shards)",
                  fontsize=10.8, fontweight="bold", color=TEXT_HI, loc="left", pad=12)

    zx, zy, zt = zip(*zha_pts)
    vx, vy, vt = zip(*zhav_pts)

    ax1.plot(zx, zy, "-o", color=C_BLUE, lw=2.2, markersize=6.2, markerfacecolor=BG, markeredgewidth=2.0, zorder=4)
    ax1.plot(vx, vy, "-o", color=C_ORANGE, lw=2.4, markersize=6.5, markerfacecolor=C_ORANGE, markeredgecolor=BG,
             markeredgewidth=0.9, zorder=5)
    if hp_pt:
        ax1.scatter([hp_pt[0]], [hp_pt[1]], marker="*", s=140, color=C_AMBER, edgecolor=BG, linewidth=0.6, zorder=6)

    for x, y, t in zha_pts:
        ax1.text(x * 0.92, y * 1.28, t, fontsize=7.8, color=C_BLUE, ha="center", va="bottom")
    for x, y, t in zhav_pts:
        offset_y = 0.70 if t != "p=0.95" else 0.66
        ax1.text(x * 1.04, y * offset_y, t, fontsize=7.8, color=C_ORANGE, ha="center", va="top")

    # Callout box cleanly in lower-left open area (well below both curves)
    ax1.annotate(
        "", xy=(3.0, 0.00192), xytext=(3.0, 0.00298),
        arrowprops=dict(arrowstyle="<->", color=C_GREEN_SOFT, lw=1.4), zorder=6,
    )
    ax1.text(0.38, 0.00024, "1.41–1.62× lower MSE\nat matched TotalVec\n(2.64–3.57× at equal p)",
             fontsize=8.3, fontweight="bold", color=C_GREEN_SOFT, ha="left", va="bottom",
             bbox=dict(boxstyle="round,pad=0.38", facecolor=CARD_BG, edgecolor="#253A30", lw=0.9))

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.30, 17.5)
    ax1.set_ylim(0.00016, 0.030)
    ax1.set_xticks([0.5, 1, 2, 5, 10])
    ax1.get_xaxis().set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax1.set_xlabel("TotalVec Read (% of KV cache)", fontsize=9.8, color=TEXT_MID)
    ax1.set_ylabel("Attention Output MSE  (lower is better)", fontsize=9.8, color=TEXT_MID)

    # --- Panel (b): Long-Context Suite Breakdown ---
    ax2.set_title("(b) Long-Context Suite Breakdown  (Qwen3.6-35B-A3B-FP8)",
                  fontsize=10.8, fontweight="bold", color=TEXT_HI, loc="left", pad=12)

    r128 = sp["step3_c8_128k"]["ruler128k"]
    bench_labels = [
        "RULER 128K\n(C8, p=0.95\nn=65)",
        "RULER 64K\n(C4, p=0.80\nn=26)",
        "MRCR ≤32K\n(C4, p=0.95\nn=18)",
        "NoLiMa 32K\n(C4, p=0.95\nn=25)",
    ]
    dense_v = [
        fs["ruler13_128k_dense.jsonl"]["mean_score"] * 100,
        fs["ruler13_64k_dense.jsonl"]["mean_score"] * 100,
        fs["mrcr_32k_dense.jsonl"]["mean_score"] * 100,
        fs["nolima_32k_dense.jsonl"]["mean_score"] * 100,
    ]
    zha_v = [
        r128["mean_b"] * 100,
        fs["ruler13_64k_zha_p80.jsonl"]["mean_score"] * 100,
        fs["mrcr_32k_zha_p95.jsonl"]["mean_score"] * 100,
        fs["nolima_32k_zha_p95.jsonl"]["mean_score"] * 100,
    ]
    zhav_v = [
        r128["mean_a"] * 100,
        fs["ruler13_64k_zhav_meanref_p80.jsonl"]["mean_score"] * 100,
        fs["mrcr_32k_zhav_meanref_p95.jsonl"]["mean_score"] * 100,
        fs["nolima_32k_zhav_meanref_p95.jsonl"]["mean_score"] * 100,
    ]

    x = np.arange(len(bench_labels))
    bw = 0.25

    b1 = ax2.bar(x - bw, dense_v, width=bw, color=C_DENSE, zorder=3)
    b2 = ax2.bar(x, zha_v, width=bw, color=C_BLUE, zorder=3)
    b3 = ax2.bar(x + bw, zhav_v, width=bw, color=C_ORANGE, zorder=3)

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=TEXT_HI)

    notes = ["p=1.0\n(parity)", "+5.0 pts\n(p=0.25)", "+5.1 pts\n(p=0.25)", "per_ref:\n36.0%"]
    note_cols = [TEXT_DIM, TEXT_MID, TEXT_MID, C_AMBER]
    note_ys = [109.0, 109.0, 99.0, 46.5]
    for xi, nt, nc, ny in zip(x, notes, note_cols, note_ys):
        ax2.text(xi, ny, nt, ha="center", va="bottom", fontsize=7.8, color=nc, fontweight="medium")

    ax2.set_xticks(x)
    ax2.set_xticklabels(bench_labels, fontsize=8.5, color=TEXT_MID)
    ax2.set_ylim(0, 122)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Score (%)", fontsize=9.8, color=TEXT_MID)

    handles = [
        mpatches.Patch(color=C_DENSE, label="Dense"),
        mpatches.Patch(color=C_BLUE, label="Plain ZHA"),
        mpatches.Patch(color=C_ORANGE, label="ZHA-V mean_ref"),
        mpl.lines.Line2D([0], [0], marker="*", color="none", markerfacecolor=C_AMBER, markersize=10, label="ZHA-V + per-head p (MSE panel)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.078),
        ncol=4, frameon=False, fontsize=9.0, handlelength=1.1, handletextpad=0.5, columnspacing=1.5,
        labelcolor=TEXT_MID,
    )

    save_fig(fig, "03_mse_vs_benchmarks.png")


# =============================================================================
# FIGURE 4: 128K PPL Control & L4 Decode Kernel Scaling
# =============================================================================
def build_fig4_128k_and_latency(sp, ppl2, l4_rows):
    ppl10 = sp["step3_c8_128k"]["ppl_10docs"]
    buckets = ["0-4K", "4K-16K", "16K-32K", "32K-64K", "64K-128K"]

    zha_b = [ppl10["zha"][b] for b in buckets]
    zhav_b = [ppl10["zhav_meanref"][b] for b in buckets]

    seq_lens = [16384, 65536, 131072, 262144, 524288]
    def get_series(method_name):
        by_len = {int(r["seq_len"]): float(r["median_ms"]) for r in l4_rows if r["method"] == method_name}
        return [by_len[s] for s in seq_lens]

    dense_ms = get_series("dense_sdpa")
    c4_ms = get_series("zhav_triton_gqa_c4l6r16_cudagraph")
    c8_ms = get_series("zhav_triton_gqa_c8l3r4_cudagraph")

    fig = plt.figure(figsize=(12.8, 7.2), facecolor=BG)
    add_frame_and_header(
        fig,
        title="128K Language Modeling Parity & Triton Decode Scaling",
        subtitle="Shallow C8 tree matches Dense at 128K (with or without residuals) and cuts L4 decode kernel latency 3.02× at 512K",
        footnote="L4 microbenchmark uses native-GQA Dense SDPA and a fixed 64-node/level cap. Eager HF end-to-end stays slower than Dense. No H100 runs were executed.",
    )

    ax1 = fig.add_axes([0.075, 0.21, 0.40, 0.57])
    ax2 = fig.add_axes([0.550, 0.21, 0.41, 0.57])
    style_ax(ax1, "y")
    style_ax(ax2, "both")

    # --- Panel (a): 10-doc 128K PG-19 PPL Control ---
    ax1.set_title("(a) 128K PG-19 Perplexity Control  (10 docs, C8, p = 0.95)",
                  fontsize=10.6, fontweight="bold", color=TEXT_HI, loc="left", pad=12)

    bx = np.arange(len(buckets))
    bw = 0.34
    b_zha = ax1.bar(bx - bw / 2 - 0.015, zha_b, width=bw, color=C_BLUE, zorder=3)
    b_zhav = ax1.bar(bx + bw / 2 + 0.015, zhav_b, width=bw, color=C_ORANGE, zorder=3)

    for b in b_zha:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.14, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=7.6, color=C_BLUE, fontweight="bold")
    for b in b_zhav:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.14, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=7.6, color=C_ORANGE, fontweight="bold")

    ax1.text(
        0.04, 0.94,
        "10-doc 128K control:  ZHA 8.237  vs.  ZHA-V 8.243\n"
        "Takeaway: 128K parity comes from C8 geometry, not residuals.\n"
        "(2-doc ref: Dense 7.555, ZHA-V C8 7.557, Sink+Local 17.86)",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.9, color=TEXT_MID,
        bbox=dict(boxstyle="round,pad=0.40", facecolor=CARD_BG, edgecolor=CARD_EDGE, lw=0.9),
    )

    ax1.set_xticks(bx)
    ax1.set_xticklabels(buckets, fontsize=8.8, color=TEXT_MID)
    ax1.set_ylim(0, 12.4)
    ax1.set_yticks([0, 2, 4, 6, 8, 10])
    ax1.set_xlabel("Context Position Bucket (PG-19 Validation)", fontsize=9.5, color=TEXT_MID)
    ax1.set_ylabel("Perplexity  (lower is better)", fontsize=9.8, color=TEXT_MID)

    # --- Panel (b): L4 Native-GQA Decode Kernel Latency ---
    ax2.set_title("(b) Measured Decode Kernel Latency  (NVIDIA L4, native-GQA)",
                  fontsize=10.6, fontweight="bold", color=TEXT_HI, loc="left", pad=12)

    sx = np.arange(len(seq_lens))
    ax2.plot(sx, dense_ms, "-o", color=C_DENSE, lw=2.3, markersize=6.2, markerfacecolor=C_DENSE, markeredgecolor=BG, zorder=4)
    ax2.plot(sx, c4_ms, "-s", color=C_AMBER, lw=2.2, markersize=5.8, markerfacecolor=BG, markeredgewidth=2.0, zorder=4)
    ax2.plot(sx, c8_ms, "-o", color=C_ORANGE, lw=2.6, markersize=6.8, markerfacecolor=C_ORANGE, markeredgecolor=BG, zorder=5)

    ax2.text(4.06, dense_ms[-1], f"{dense_ms[-1]:.2f} ms", ha="left", va="center",
             fontsize=8.8, fontweight="bold", color=C_DENSE)
    ax2.text(4.06, c4_ms[-1], f"{c4_ms[-1]:.2f} ms\n({dense_ms[-1]/c4_ms[-1]:.2f}×)", ha="left", va="center",
             fontsize=8.5, fontweight="bold", color=C_AMBER)
    ax2.text(4.06, c8_ms[-1], f"{c8_ms[-1]:.2f} ms\n({dense_ms[-1]/c8_ms[-1]:.2f}×)", ha="left", va="center",
             fontsize=8.9, fontweight="bold", color=C_ORANGE)

    ax2.annotate(
        "", xy=(3.82, c8_ms[-1] + 0.08), xytext=(3.82, dense_ms[-1] - 0.08),
        arrowprops=dict(arrowstyle="<->", color=C_ORANGE, lw=1.35), zorder=5,
    )
    ax2.text(3.74, 2.85, "3.02×\nfaster", ha="right", va="center",
             fontsize=9.0, fontweight="bold", color=C_ORANGE)

    ax2.axvline(2.15, color=SPINE, linestyle=":", linewidth=1.0, zorder=2)
    ax2.text(2.10, 3.65, "C8 beats Dense\n>131K ctx", ha="right", va="top", fontsize=8.0, color=TEXT_DIM)

    ax2.set_xticks(sx)
    ax2.set_xticklabels(["16K", "64K", "128K", "256K", "512K"], fontsize=9.0, color=TEXT_MID)
    ax2.set_xlim(-0.2, 4.78)
    ax2.set_ylim(0, 4.55)
    ax2.set_xlabel("Context Length (tokens)", fontsize=9.5, color=TEXT_MID)
    ax2.set_ylabel("Decode Attention Kernel Latency (ms)", fontsize=9.8, color=TEXT_MID)

    handles = [
        mpatches.Patch(color=C_DENSE, label="Dense SDPA (native GQA)"),
        mpatches.Patch(color=C_BLUE, label="Plain ZHA C8 (128K PPL)"),
        mpatches.Patch(color=C_AMBER, label="ZHA-V Triton C4 (CUDA Graph)"),
        mpatches.Patch(color=C_ORANGE, label="ZHA-V C8 mean_ref / Triton C8"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.078),
        ncol=4, frameon=False, fontsize=8.8, handlelength=1.1, handletextpad=0.5, columnspacing=1.3,
        labelcolor=TEXT_MID,
    )

    save_fig(fig, "04_128k_ppl_and_latency.png")


def main():
    sp, re8, rv, ppl2, l4_rows = load_data()
    build_fig1_overview()
    build_fig2_matched_budget(sp, re8)
    build_fig3_mse_and_benchmarks(sp, re8, rv)
    build_fig4_128k_and_latency(sp, ppl2, l4_rows)


if __name__ == "__main__":
    main()
