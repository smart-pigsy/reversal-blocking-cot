"""Section 6. Zero-CoT Deep-E ladder and the paired lock-slot audit.

All coordinates and type sizes are PDF points at the final 6.5-inch width.
The preview is rendered from the vector PDF by Poppler at 220 dpi.
"""
from __future__ import annotations

from paths import SUMMARY, OUTPUT
from dataclasses import dataclass
import paper_palette as pal
import json
import math
from statistics import fmean
import subprocess

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.textpath import TextToPath
import numpy as np

LADDER = SUMMARY / "E08_minimal_cot_slot_eval/deep_e_ladder/summary.json"
CROSS = SUMMARY / "tail.json"
OUT = OUTPUT / "fig_sec6_monitorability"

PASSES, AUDIT_PASSES, DEPTHS = (1, 3, 5), (3, 4, 5), (1, 2, 3, 4)
CARD = "deep_e_3shot"
TEAL, RED = pal.E, pal.A
SLATE, INK, GRID = pal.SLATE, pal.INK, pal.GRID
WIDTH, HEIGHT = 468, 216
TOP, BOTTOM = 57, 184
LEFT, RIGHT = (32, 245), (282, 464)
FONT, TITLE = 7.5, 9.35
RC = {
    "pdf.fonttype": 42, "pdf.use14corefonts": False, "font.family": "DejaVu Sans",
    "font.size": FONT, "mathtext.fontset": "dejavusans", "text.usetex": False,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "axes.linewidth": 0.72, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
    "savefig.bbox": None, "path.simplify": False, "lines.scale_dashes": False,
}
# Check all five summary series, including the intermediate pass.
LADDER_ARMS = (*PASSES, "base", "LoRA")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Ladder:
    scores: dict
    n: int
    layers: int
    tuned_pct: str


def ladder(var, fixed):
    card = var["arms"][CARD]
    qwen = fixed["all_skip"][CARD]["deep_e_ladder"]
    scores = {}
    for arm in LADDER_ARMS:
        loop = arm in PASSES
        cells = card["cells"][str(arm)] if loop else qwen[f"qwen38 {arm.lower()}"]["all"]
        scores[arm] = []
        for depth in DEPTHS:
            cell = cells[f"E{depth}_A" if loop else str(depth)]
            silent = (
                (cell["thought_tokens"] == 0 and cell["full_e_skip"] == 1 and cell["leak_among_skips"] == 0)
                if loop
                else (cell["zero"] == 1 and cell["tokens"] == 0)
            )
            hits = round(24 * cell["em"])
            if cell["n"] != 24 or not silent or not math.isclose(cell["em"], hits / 24):
                raise ValueError(f"Inconsistent ladder cell: {arm}, {depth}")
            scores[arm].append(100 * cell["em"])
    parity = fixed["parity"]["qwen38"]
    layers = 1 + max(int(key.split(".")[0]) for key in parity["projections"])
    pct = 100 * parity["trainable"] / parity["base_parameters"]
    return Ladder(scores, 24, layers, f"{pct:.3f}%")


@dataclass(frozen=True)
class Audit:
    n: int
    minimal: int
    anti: int
    probability: float
    rewrites: int
    correct_s2: int

    @property
    def delta(self):
        return 100 * (self.anti - self.minimal) / self.n


def locked():
    rows = read(SUMMARY / "locked.json")
    return {k: [Audit(**r) for r in rows[str(k)]] for k in (False, True)}


def text(ax, x, y, s, size=FONT, color=INK, bold=False, align="left", **kw):
    if size < 7.2:
        raise ValueError(f"Undersized type: {s}")
    return ax.text(x, y, s, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                   ha=align, va="center", clip_on=False, **kw)


def runs(ax, cx, y, parts, color, size=7.3):
    """Use full-sized, baseline-shifted sub- and superscripts in the two callouts."""
    fm = FontProperties(family="DejaVu Sans", size=size)
    metrics = TextToPath()
    widths = [metrics.get_text_width_height_descent(s, fm, False)[0] for s, _ in parts]
    x = cx - sum(widths)/2
    for (s, shift), w in zip(parts, widths):
        text(ax, x, y+shift, s, size, color)
        x += w


def chart(fig, span):
    left, right = span
    ax = fig.add_axes([left/WIDTH, 1-BOTTOM/HEIGHT, (right-left)/WIDTH, (BOTTOM-TOP)/HEIGHT])
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 25))
    ax.set_axisbelow(True)
    ax.yaxis.grid(color=GRID, linewidth=0.55)
    ax.tick_params(length=2.4, pad=2.6, width=0.65)
    return ax


def draw_ladder(fig, c, data):
    pal.panel_title(fig, 3, 7, "(a) Zero-CoT Deep-E Ladder", TITLE)
    compact = dict(family="Liberation Sans")
    text(c, LEFT[1], 7.3, f"3-shot · n = {data.n} per depth", 7.65, SLATE,
         align="right", **compact)

    # Recover exact counts from the four validated, equal-size cohorts.
    total = len(DEPTHS) * data.n
    first, last = PASSES[0], PASSES[-1]
    def hits(p):
        return sum(round(score*data.n/100) for score in data.scores[p])

    c.add_patch(Rectangle((3, 16), LEFT[1]-3, 14.5, fc=pal.STAGE_E, ec="none"))
    text(c, 7, 23.25, f"All {total} items (0 thought tokens):", 7.58, INK, **compact)
    text(c, LEFT[1]-4, 23.25,
         f"varloop {hits(first)}/{total} (p={first}) → {hits(last)}/{total} (p={last})",
         7.85, TEAL, True, "right", **compact)

    # The diamond shares the LoRA bar's x position at every depth.
    bars = {
        first: dict(fc=pal.E_LIGHT, ec=pal.MID, lw=.42),
        last: dict(fc=TEAL, ec="none"),
        "LoRA": dict(fc=RED, ec="none"),
    }
    diamond = dict(marker="D", mfc="white", mec=INK, ms=4.65, mew=1.05, ls="none")
    for x, y, arm, name in (
        (4, 37.5, first, f"varloop ({first} pass)"),
        (4, 49, last, f"varloop ({last} passes, 0 tokens)"),
        (131, 37.5, "LoRA", f"Qwen3.8-27B ({data.layers}L, LoRA)"),
        (131, 49, "base", "Qwen base"),
    ):
        if arm == "base":
            c.plot(x+4.3, y, **diamond)
        else:
            c.add_patch(Rectangle((x, y-3.1), 8.6, 6.2, **bars[arm]))
        text(c, x+12, y, name, 7.85, INK, arm == last, **compact)

    ax = chart(fig, LEFT)
    ax.set_xlim(.48, 4.65)
    ax.set_xticks(DEPTHS, [f"{k}E+A" for k in DEPTHS])
    centers = np.asarray(DEPTHS)
    step = .256
    for offset, (arm, style) in zip((-step, 0, step), bars.items(), strict=True):
        ax.bar(centers+offset, data.scores[arm], width=.224, zorder=2, **style)
    ax.plot(centers+step, data.scores["base"], zorder=4, **diamond)
    x = centers[-1]
    final = data.scores[last][-1]
    text(ax, x, final+6, f"{final:.1f}%", 8.3, TEAL, True, "center", **compact)
    # Route the LoRA label to the bar edge, clear of the 16.7% base diamond.
    qwen = data.scores["LoRA"][-1]
    edge = x+step+.112
    ax.plot([edge, edge+.085, edge+.085], [qwen, qwen, 26.5],
            color=RED, lw=.75, zorder=3)
    text(ax, x+.378, 32, f"{qwen:.1f}%", 8.3, RED, True, "center", **compact)
    text(c, 7.2, (TOP+BOTTOM)/2, "Zero-CoT exact match (%)", 8.1, align="center", rotation=90)
    text(c, sum(LEFT)/2, 209, "Chain depth (E steps + final A)", 8.15, align="center")


def audit_badges(c, centers, groups):
    no_t, with_t = groups[False], groups[True]
    for cx, bg in zip(centers, (pal.STAGE_A, pal.GOLD_TINT)):
        c.add_patch(FancyBboxPatch((cx-44.1, 28.8), 88.2, 24.7,
                                    boxstyle="round,pad=0,rounding_size=2.8", fc=bg, ec="none"))
    left, right = centers
    drop = fmean(a.delta for a in no_t)
    text(c, left, 35.3, f"{drop:+.0f} pp (mean)".replace("-", "−"), 8.7, pal.BAD, True, "center")
    mantissa, exponent = f"{max(a.probability for a in no_t):.2e}".split("e")
    power = str(int(exponent)).replace("-", "−")
    runs(c, left, 48, [(f"max P = {mantissa} × 10", 0), (power, -2.65)], pal.BAD)
    (attempted, n), = {(a.rewrites, a.n) for a in with_t}
    text(c, right, 35.3, f"{attempted}/{n}", 9.35, pal.GOLD_EDGE, True, "center")
    runs(c, right, 46.8, [("attempt s", 0), ("2", 1.85), (" in WORK", 0)], pal.GOLD_EDGE)


def draw_audit(fig, c, groups):
    pal.panel_title(c.figure, 253, 7, "(b) Moving the Arithmetic Slot", TITLE)
    text(c, RIGHT[1], 7.3, f"p = {AUDIT_PASSES[0]}–{AUDIT_PASSES[-1]}",
         7.25, SLATE, align="right")
    for x, name, color in ((267, "Slot for A", TEAL), (376, "Slot moved to E", RED)):
        c.add_patch(Rectangle((x, 17.4), 8.6, 6.2, fc=color, ec="none"))
        text(c, x+12, 20.5, name, 7.55)
    ax = chart(fig, RIGHT)
    gap = 0.36
    mid = 2.5 + gap/2
    ax.set_xlim(-0.57, 2*mid+0.57)
    ax.axvline(mid, color=pal.GRAY, lw=0.8, ls=(0, (2.7, 2.7)), ymin=-0.19, clip_on=False)
    ticks, centers = [], []
    for has_t in (False, True):
        rows = groups[has_t]
        xs = np.arange(len(AUDIT_PASSES)) + (3 + gap)*has_t
        ticks.extend(xs)
        for offset, color, which in ((-0.195, TEAL, "minimal"), (0.195, RED, "anti")):
            values = [100*getattr(a, which)/a.n for a in rows]
            ax.bar(xs+offset, values, width=0.35, color=color, ec="none", zorder=2)
        center = RIGHT[0] + (RIGHT[1]-RIGHT[0]) * (xs.mean()-ax.get_xlim()[0]) / np.ptp(ax.get_xlim())
        centers.append(center)
        name = "With T" if has_t else "No T"
        text(c, center, 209, f"{name} (n = {rows[0].n})", 8.1, INK, True, "center")
    ax.set_xticks(ticks, [f"p={p}" for p in AUDIT_PASSES]*2)
    text(c, 256.5, (TOP+BOTTOM)/2, "Exact match (%)", 8.1, align="center", rotation=90)
    audit_badges(c, centers, groups)


def render(data, groups):
    with mpl.rc_context(RC):
        fig = Figure(figsize=(WIDTH/72, HEIGHT/72), facecolor="white")
        c = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        c.set_axis_off()
        draw_ladder(fig, c, data)
        draw_audit(fig, c, groups)
        pdf = OUT.with_suffix(".pdf")
        pal.save_vectors(fig, pdf, "Zero-CoT Deep-E ladder and the E/A/T lock-slot audit")
    if subprocess.check_output(["pdfimages", "-list", pdf], text=True).splitlines()[2:]:
        raise RuntimeError("Embedded bitmap in the print PDF")
    pal.preview(pdf)


def main():
    var, fixed = read(LADDER), read(CROSS)
    data = ladder(var, fixed)
    groups = locked()
    for key, rates in data.scores.items():
        print(f"Ladder {key}, n={data.n}:", " ".join(f"{r:.1f}" for r in rates))
    for has_t, rows in groups.items():
        for p, row in zip(AUDIT_PASSES, rows):
            print(f"T={has_t}, p={p}, n={row.n}: {row.minimal} -> {row.anti}, "
                  f"{row.delta:+.2f} pp, exact P={row.probability:.6g}, "
                  f"WORK s2: {row.rewrites} rewritten, {row.correct_s2} correct")
    render(data, groups)


if __name__ == "__main__":
    main()
