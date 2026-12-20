"""Regenerate the four figures for Sections 3 and 4.

Reuse the original readout loaders and their trajectory, pairing and cohort
checks. Do not invoke the old combined plot or generate any Section 2 figures.
"""
from __future__ import annotations

import paper_palette as pal
import math
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np

import generality_data as source
from plot_fig3_hypothesis import plot_architecture, plot_curves
from sec34_graphics import (BLUE, GRAY, GRID, INK, RED, SLATE, STYLE,
                            axes, mpl, page, save, text)

# Reuse the source ordering, labels and stroke styles, overriding only colors.
MEAN_STYLE = dict(source.MEAN_STYLE, color=pal.A)
E_STYLES = {key: dict(source.E_STYLES[key], color=color)
            for key, color in (("compare_gt", pal.OLIVE), ("fsm_2d", pal.MID),
                               ("lookup_dict", pal.E))}
SERIES = {key: (source.SERIES[key][0], color) for key, color in (
    ("varloop_p10", pal.A), ("dory_p8", pal.GOLD),
    ("qwen38_t1", pal.E), ("gemma4_26b_a4b", pal.VIOLET))}
LOOP_BASE = {key: (*source.LOOP_BASE[key][:2], tint, dark) for key, tint, dark in (
    ("varloop_p10", pal.PEACH, pal.BAD), ("dory_p8", pal.GOLD_TINT, pal.GOLD_EDGE))}

# The causal cut and the bit-exact probe mean have distinct operator sets.
SWAP_OPS = ("mod_only_m7", "sub_2digit", "mod_add_m23", "bitwise_xor_4b", "add_2d_carry")
READOUT_OPS = ("compare_gt", "lookup_dict")
ARMS = ("swap_last2", "swap_prompt_only")


def swap_data():
    d = source.read(source.PROBE)
    if not d["parity"]["passed"] or d["parity"]["cut_entry"] != d["protocol"]["gemma4"]["entry"]:
        raise ValueError("Check Gemma interchange parity")
    for op in (*SWAP_OPS, *READOUT_OPS):
        parity = d["parity"]["operators"][op]
        if not parity["passed"] or any(v.get("max_abs_diff", 0) != 0
                                       for v in parity.values() if isinstance(v, dict)):
            raise ValueError(f"Check exact swap parity for {op}")

    def readout(op, model, arm, subset):
        group = d["swaps"][op][model][subset]
        result, n = group[arm], group["n"]
        hits = result["follow_donor_n"]
        if (hits + result["stay_host_n"] + result["other_n"] != n
                or not math.isclose(result["follow_donor"], hits/n)):
            raise ValueError(f"Donor outcomes disagree at {model}/{op}/{arm}")
        return hits, n

    badges = {}
    for model, spec in d["protocol"].items():
        # Only the pairs originally correct in both donor and host enter the badge.
        hits, ns = zip(*(readout(op, model, ARMS[1], "both_correct") for op in SWAP_OPS))
        pooled = readout("pooled", model, ARMS[1], "both_correct")
        controls = [readout(op, model, ARMS[1], "both_correct") for op in READOUT_OPS]
        if (sum(hits)+sum(h for h, _ in controls), sum(ns)+sum(n for _, n in controls)) != pooled:
            raise ValueError(f"Mismatch in pooled swap totals for {model}")
        badges[model] = spec["entry"], sum(hits), sum(ns)
    # These two interventions were measured independently. In particular, the
    # prefix score is not the complement of following the swapped answer slots.
    pairs = {op: [readout(op, "gemma4", arm, "all") for arm in ARMS] for op in READOUT_OPS}
    print("Arithmetic prefix swaps (both correct):", badges)
    print("Gemma donor follows (answer slots, prefix):", pairs)
    return badges, pairs


def line_key(c, x, y, caption, style):
    c.plot([x, x+17], [y, y], solid_capstyle="round", **style)
    text(c, x+21, y, caption, 7.65, ha="left")


def draw_probe_panel(fig, c, model, values, badge, span, min_y):
    x0, x1 = span
    depth, curves, first = values
    layer, follows, n = badge
    name, kind = source.MODELS[model]
    tag = "(a)" if model == "qwen38" else "(b)"
    title_x = x0-27
    title = pal.panel_title(fig, title_x, 8, f"{tag} {name}", 9.55)
    c.annotate(f"({len(depth)}L {kind})", (1, 0.5), xycoords=title, xytext=(4, 0),
               textcoords="offset points", va="center", fontsize=7.85, color=SLATE)

    # Anchor the badge to the actual cut in the normalized coordinate system,
    # with all text and the pointer outside the measured trajectories.
    cut = x0+(x1-x0)*depth[layer]/100
    text(c, title_x+1, 37.5, "A pairs, both correct", 7.5, SLATE, ha="left")
    c.add_patch(FancyBboxPatch((cut-56.5, 31.2), 113, 12.6,
                boxstyle="round,pad=0,rounding_size=3.2", fc=pal.STAGE_A, ec="none"))
    c.add_patch(Polygon([(cut-3.4, 43.7), (cut+3.4, 43.7), (cut, 47.5)],
                        fc=pal.PEACH, ec="none"))
    text(c, cut, 37.5, f"L{layer} prefix swap: {follows}/{n}", 7.35, pal.BAD, True)

    ax = axes(fig, x0, 48.6, x1, 156)
    ax.set(xlim=(0, 100), ylim=(min_y, 1.17))
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    ax.axvspan(75, 100, color=pal.STAGE_A, lw=0, zorder=0)
    text(ax, 87.5, 1.099, "Last 25%", 7.7, RED, True)
    ax.axhline(0, color=pal.LINE, lw=0.68, zorder=1)
    for op in source.A_OPS:
        ax.plot(depth, curves[op], color=RED, alpha=0.32, lw=0.94, zorder=2)
    mean = np.mean([curves[op] for op in source.A_OPS], axis=0)
    ax.plot(depth, mean, zorder=4, solid_joinstyle="round", **MEAN_STYLE)
    for op, style in E_STYLES.items():
        ax.plot(depth, curves[op], solid_joinstyle="round",
                zorder=5 if op == "lookup_dict" else 3, **style)
    x, y = depth[first], curves["lookup_dict"][first]
    if model == "qwen38":
        ax.plot([x, x, x-3], [y, -0.125, -0.125], color=BLUE, lw=0.85, zorder=6)
        text(ax, x-4.2, -0.125, f"{x:.1f}%", 8.2, BLUE, True, "right", zorder=7)
    else:
        ax.plot([x-9, x], [y, y], color=BLUE, lw=0.85, zorder=6)
        text(ax, x-10, y, f"{x:.1f}%", 8.2, BLUE, True, "right", zorder=7)
    ax.plot(x, y, marker="o", ms=5.65, mfc=BLUE, mec="white", mew=0.9, zorder=8)
    text(c, x0-23.5, 102.3, "RBF probe skill", 8.05, rotation=90)
    text(c, (x0+x1)/2, 181.8, "Normalized layer depth (%)", 8.15)
    print(f"{name} first lookup skill ≥ 0.5: L{first}, {x:.1f}% depth")


def plot_probes():
    data = source.probe_results()
    badges, _ = swap_data()
    # Preserve negative early-layer skills on the same y-scale in both panels.
    min_y = min(curves[op].min() for _, curves, _ in data.values()
                for op in (*source.A_OPS, *E_STYLES)) - 0.055
    with mpl.rc_context(STYLE):
        fig, c = page(468, 190.8)
        line_key(c, 6, 22, f"Class A (mean of {len(source.A_OPS)})", MEAN_STYLE)
        line_key(c, 132, 22, "compare_gt", E_STYLES["compare_gt"])
        line_key(c, 222, 22, "fsm_2d", E_STYLES["fsm_2d"])
        line_key(c, 300, 22, "lookup_dict", E_STYLES["lookup_dict"])
        c.plot(390, 22, marker="o", ms=5, color=BLUE)
        text(c, 397, 22, "first ≥ 0.5", 7.6, BLUE, ha="left")
        for model, span in zip(source.MODELS, ((30.5, 220.5), (268, 458))):
            draw_probe_panel(fig, c, model, data[model], badges[model], span, min_y)
        save(fig, "fig_sec3_nonlooped_probes", "Layerwise RBF readouts and prefix swaps")


def swatch(c, x, y, name, color, tint=None):
    c.add_patch(Rectangle((x, y-3.3), 10, 6.6, fc=color, ec="none"))
    if tint:
        c.add_patch(Rectangle((x+5, y-3.1), 5, 6.2, fc=tint, ec=color, lw=0.55))
    text(c, x+14, y, name, 7.55, INK, ha="left")


def plot_swaps(c, pairs, layer):
    n, = {size for p in pairs.values() for _, size in p}
    pal.panel_title(c.figure, 3, 8.1, "(a) Early readout ≠ causal use", 9.45)
    text(c, 4, 21.9, f"{source.MODELS['gemma4'][0]}  ·  L{layer}  ·  n={n}", 7.9, SLATE, ha="left")
    swatch(c, 5, 36.6, "Answer slots", BLUE)
    swatch(c, 105, 36.6, "Prompt prefix", RED)
    left, end, base = 10, 141, 150
    for k, op in enumerate(READOUT_OPS):
        y = 52.5 + 52*k
        text(c, left, y, op, 8.5, INK, True, "left")
        for value in (0, 25, 50, 75, 100):
            x = left+(end-left)*value/100
            c.plot([x, x], [y+8, y+43], lw=0.52, color=GRID, zorder=0)
        for j, ((hits, count), color) in enumerate(zip(pairs[op], (BLUE, RED))):
            cy = y+16+17*j
            c.add_patch(Rectangle((left, cy-5.6), end-left, 11.2, fc=pal.CLOUD, ec="none"))
            if hits:
                c.add_patch(Rectangle((left, cy-5.6), (end-left)*hits/count, 11.2, fc=color, ec="none"))
            else:
                c.plot([left, left], [cy-5.6, cy+5.6], color=color, lw=1.4, solid_capstyle="butt")
            text(c, 174, cy, f"{100*hits/count:g}%", 7.85, color, True, "right")
            text(c, 179, cy, f"({hits}/{count})", 7.45, SLATE, ha="left")
    c.plot([left, 211], [97, 97], color=pal.LINE, lw=0.65, ls=(0, (2.6, 2.5)))
    c.plot([left, end], [base, base], lw=0.65, color=SLATE)
    for tick in range(0, 101, 25):
        x = left+(end-left)*tick/100
        c.plot([x, x], [base, base+2.3], lw=0.65, color=SLATE)
        text(c, x, base+9.4, str(tick), 7.6, SLATE)
    text(c, (left+end)/2, 174, "Donor-follow rate (%)", 8.05)


def loop_bar(ax, x, width, start, end, middle, color, tint, dark):
    """Solid p1, tinted gain, dashed loss. Keep transient intermediate peaks."""
    low, high = sorted((start, end))
    ax.bar(x, low, width=width, color=color, lw=0, zorder=2)
    if start != end:
        up = end > start
        ax.bar(x, high-low, bottom=low, width=width, color=tint if up else "none",
               edgecolor=color if up else dark, lw=0.74, ls="-" if up else (0, (1.6, 1.15)), zorder=3)
        if high-low >= 10 or not up:
            shift = -0.034 if any(low < mid < high for mid in middle) else 0
            pad = min(2.25, 0.13*(high-low)) * (1 if up else -1)
            ax.annotate("", xy=(x+shift, end-pad), xytext=(x+shift, start+pad),
                        arrowprops=dict(arrowstyle="-|>", mutation_scale=6.3 if up else 4.8,
                                        color=dark, lw=0.93, shrinkA=0, shrinkB=0), zorder=4)
    if max(middle) > high:
        ax.plot([x, x], [high, max(middle)], color=dark, ls=(0, (1.2, 1.35)), lw=0.8, zorder=4)
    for mid in sorted(set(middle)-{start, end}):
        # An in-bar tick occupies the right half, leaving the arrow legible.
        x0 = x+0.01 if low < mid < high and (high-low >= 10 or end < start) else x-width*0.49
        for ink, lw in (("white", 1.95), (dark, 1.05)):
            ax.plot([x0, x+width*0.49], [mid]*2, color=ink, lw=lw,
                    solid_capstyle="butt", zorder=5)


def plot_fsm(fig, c, counts, chance, shots):
    task = "fsm_2d_named"
    n, = {num for (_, key, _), (_, num) in counts.items() if key == task}
    pal.panel_title(c.figure, 225, 8.1, "(b) Core completion ≠ re-entrant", 9.45)
    text(c, 465, 8.1, source.TASKS[task], 8.6, SLATE, True, "right")
    text(c, 226, 21.9, f"{shots}-shot · n={n}", 7.8, SLATE, ha="left")
    c.plot([296, 306], [21.9]*2, color=SLATE, lw=1.2)
    text(c, 309.5, 21.9, "mid-pass", 7.5, SLATE, ha="left")
    c.plot([389, 406], [21.9]*2, color=GRAY, lw=0.9, ls=(0, (3, 2)))
    text(c, 410, 21.9, f"{chance:g}% chance", 7.5, SLATE, ha="left")
    for i, (key, (caption, color)) in enumerate(SERIES.items()):
        tint = LOOP_BASE[key][2] if key in LOOP_BASE else None
        swatch(c, 226+(i % 2)*119, 34.8+(i//2)*11.4, caption, color, tint)

    ax = axes(fig, 255, 55, 465, 150)
    ax.set(xlim=(0.5, 4.5), ylim=(0, 104))
    ax.set_yticks(range(0, 101, 25))
    ax.set_xticks(source.LENGTHS)
    text(c, 229, 102.5, "Raw accuracy (%)", 8.0, rotation=90)
    text(c, 360, 174, "Chain length k", 8.05)
    for k in source.LENGTHS:
        def rate(key):
            return 100*counts[key, task, k][0]/n
        for dx, (model, (_, color)) in zip((-0.306, -0.111, 0.111, 0.306), SERIES.items()):
            if model in LOOP_BASE:
                base, mids, tint, dark = LOOP_BASE[model]
                loop_bar(ax, k+dx, 0.168, rate(base), rate(model), [rate(m) for m in mids],
                         color, tint, dark)
            else:
                ax.bar(k+dx, rate(model), width=0.168, color=color, lw=0, zorder=2)
    ax.axhline(chance, color=GRAY, lw=0.93, ls=(0, (3, 2)), zorder=3.3)


def plot_reusability():
    badges, pairs = swap_data()
    counts, chance, shots = source.chain_results()
    with mpl.rc_context(STYLE):
        fig, c = page(468, 183.6)
        plot_swaps(c, pairs, badges["gemma4"][0])
        plot_fsm(fig, c, counts, chance, shots)
        save(fig, "fig_sec4_reusability", "Causal use of early readouts and FSM self-chaining")


def main():
    plot_architecture()
    plot_curves()
    plot_probes()
    plot_reusability()


if __name__ == "__main__":
    main()
