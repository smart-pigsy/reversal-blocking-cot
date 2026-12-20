"""Generate Figure for Section 3.1: varloop L18 Core-Coda boundary swaps
and L17 -> L23 probe emergence across 10 representative operators.

All metrics are loaded directly from verified primary JSON files.
"""
from __future__ import annotations

from paths import SUMMARY, OUTPUT
import paper_palette as pal
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = OUTPUT
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": pal.INK, "axes.labelcolor": pal.INK, "axes.edgecolor": pal.SLATE,
    "xtick.color": pal.SLATE, "ytick.color": pal.SLATE,
    # The manuscript includes this one at 0.92 of the 6.5-inch column.
    "font.size": 8.8,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 200,
    "savefig.bbox": None,
})

C_BLUE = pal.E
C_TEAL = pal.MID
C_RED = pal.A
C_ORANGE = pal.GOLD_EDGE
C_GRAY = pal.SLATE


def load_data():
    # E04 varloop p10 swaps & L17 -> L23 RBF probe skills
    e04 = json.load(open(SUMMARY / "atlas.json"))
    by_op = {c["op"]: c for c in e04["cells"] if c["cohort"] == "varloop_p10"}

    # Ordered top-to-bottom in three groups: E, Subtype-A, Subtype-B
    varloop_spec = [
        ("lookup_dict", "lookup_dict", "E"),
        ("fsm_2d", "fsm_2d", "E"),
        ("mod_only_m7", "mod_only_m7", "A-prompt"),
        ("mul_1digit", "mul_1digit", "A-prompt"),
        ("floordiv_2", "floordiv_2", "A-prompt"),
        ("add_2d_carry", "add_2d_carry*", "A-pack"),
        ("sub_2digit", "sub_2digit", "A-pack"),
        ("mod_add_m23", "mod_add_m23", "A-pack"),
        ("bitwise_xor_4b", "bitwise_xor_4b", "A-pack"),
        ("caesar_shift", "caesar_shift†", "A-pack"),
    ]

    v_rows = []
    for op, label, grp in varloop_spec:
        c = by_op[op]
        sw = c["swaps"]
        pr = c["probe"]
        v_rows.append({
            "op": op,
            "label": label,
            "group": grp,
            "last2": sw["swap_last2_both_correct"] * 100.0,
            "prompt": sw["swap_prompt_only_both_correct"] * 100.0,
            "l17": pr["core_exit_skill"],
            "l23": pr["coda_final_skill"],
        })

    return v_rows


def plot_fig():
    v_rows = load_data()

    width, height = 468, 342  # PDF points
    fig = plt.figure(figsize=(width / 72, height / 72))
    grid = fig.add_gridspec(
        1, 2, left=88 / width, right=461 / width, bottom=53 / height, top=1 - 23 / height,
        width_ratios=[207, 150], wspace=16 / (357 / 2),
    )

    # Vertical positions with dedicated group-header whitespace bands
    # Top-to-bottom: 2 E, 3 Subtype-A, 5 Subtype-B
    ys = []
    cur = 0.0
    prev_g = None
    for r in reversed(v_rows):
        if prev_g is not None and r["group"] != prev_g:
            cur += 1.30
        ys.append(cur)
        cur += 1.0
        prev_g = r["group"]
    ys = np.array(list(reversed(ys)))

    y_min = -1.06
    y_max = ys[0] + 1.30
    sep1 = ys[1] - 0.64
    sep2 = ys[4] - 0.64

    # --- Panel (a): varloop L18 boundary swaps ---
    ax_a = fig.add_subplot(grid[0])
    label_bg = dict(facecolor="white", edgecolor="none", pad=0.5)
    for r, y in zip(v_rows, ys):
        for key, dy, color, alpha in [
            ("last2", 0.22, C_BLUE, 0.92), ("prompt", -0.22, C_RED, 0.88),
        ]:
            rate = r[key]
            ax_a.barh(y + dy, rate, height=0.33, color=color, alpha=alpha, zorder=3)
            if rate >= 10:
                ax_a.text(
                    rate + 1.3, y + dy, f"{rate:.0f}%", va="center", ha="left",
                    fontsize=7.9, color=color, bbox=label_bg,
                    fontweight="bold" if rate >= 60 else "normal",
                )

    # Group separators & dedicated whitespace-band group headers (zero overlap)
    for sy in (sep1, sep2):
        ax_a.axhline(sy, color=pal.GRAY, linestyle="--", linewidth=0.8, zorder=1)

    for row, title, color in [
        (0, "E (Core-resolved)", C_BLUE),
        (2, "A · Subtype-A (Coda rereads prompt)", C_RED),
        (5, "A · Subtype-B (Core packs + Coda settles)", pal.GOLD_EDGE),
    ]:
        ax_a.text(1.8, ys[row] + 0.58, title, va="bottom", ha="left", fontsize=8.5,
                  fontweight="bold", color=color, bbox=label_bg)

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([r["label"] for r in v_rows], fontsize=8.8, family="monospace")
    ax_a.set_xlim(0, 113)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_ylim(y_min, y_max)
    ax_a.set_xlabel("Donor-following rate at L18 (%)")
    pal.panel_title(fig, 88, 10, "(a) varloop L18 Core–Coda Swaps", 10.5)
    ax_a.grid(axis="x", color=pal.GRID, linewidth=0.65, alpha=0.75, zorder=0)

    b_last2 = mpl.patches.Patch(color=C_BLUE, label="Swap Last-2 Answer Slots")
    b_prompt = mpl.patches.Patch(color=C_RED, label="Swap Prompt Prefix")
    ax_a.legend(
        handles=[b_last2, b_prompt],
        loc="upper center", bbox_to_anchor=(0.41, -0.136), borderaxespad=0,
        ncol=2, frameon=False, columnspacing=1.4, handlelength=1.4, handletextpad=0.5,
    )

    # --- Panel (b): varloop L17 (Core exit) -> L23 (Coda exit) probe emergence ---
    ax_b = fig.add_subplot(grid[1])
    for sy in (sep1, sep2):
        ax_b.axhline(sy, color=pal.GRAY, linestyle="--", linewidth=0.8, zorder=1)
    ax_b.axvline(0.0, color=pal.LINE, linewidth=0.8, zorder=1)

    for r, y in zip(v_rows, ys):
        l17, l23 = r["l17"], r["l23"]
        is_jump = r["group"] != "E" and (l23 - l17) > 0.15
        line_color = C_TEAL if is_jump else pal.GRAY
        ax_b.plot([l17, l23], [y, y], color=line_color, linewidth=1.8, zorder=2)
        # At identical scores show the Core ring around the Coda dot.
        ring_size = 67 if l17 == l23 else 23
        ax_b.scatter(
            [l17], [y], color="white", edgecolors=C_GRAY,
            linewidths=1.2, s=ring_size, zorder=3,
        )
        ax_b.scatter(
            [l23], [y], color=C_TEAL if r["group"] != "E" else C_BLUE,
            edgecolors="white", linewidths=0.45, s=25, zorder=4,
        )
        if r["op"] == "caesar_shift":
            ax_b.text(
                0.33, y - 0.58, "ring ±1: 85%",
                ha="center", va="center", fontsize=7.9,
                color=C_ORANGE, fontweight="bold", bbox=label_bg,
            )

    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([])
    ax_b.set_xlim(-0.11, 1.08)
    ax_b.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_xticklabels(["0.0", "0.25", "0.5", "0.75", "1.0"])
    ax_b.set_ylim(y_min, y_max)
    ax_b.set_xlabel("RBF probe skill")
    pal.panel_title(fig, 311, 10, "(b) L17 → L23 Emergence", 10.2)
    ax_b.grid(axis="x", color=pal.GRID, linewidth=0.65, alpha=0.75, zorder=0)

    h17 = ax_b.scatter(
        [], [], color="white", edgecolors=C_GRAY,
        linewidths=1.2, s=23, label="L17 (Core exit)",
    )
    h23 = ax_b.scatter(
        [], [], color=C_TEAL, edgecolors="white",
        linewidths=0.45, s=25, label="L23 (Coda exit)",
    )
    ax_b.legend(
        handles=[h17, h23],
        loc="upper center", bbox_to_anchor=(0.48, -0.136), borderaxespad=0,
        ncol=2, frameon=False, columnspacing=0.9, handlelength=1.0, handletextpad=0.35,
    )

    pdf = OUT_DIR / "fig_sec3_1_localization.pdf"
    pal.save_vectors(fig, pdf)
    pal.preview(pdf)
    plt.close(fig)
    print(f"Saved {pdf}")


if __name__ == "__main__":
    plot_fig()
