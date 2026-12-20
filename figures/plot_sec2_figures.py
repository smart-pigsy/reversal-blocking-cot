"""Build all three vector figures and 220 dpi previews for Section 2.

The matched trajectories come from E03. The independent cross-model trials
are kept in a separate renderer with its own data source and scoring checks.
"""
from __future__ import annotations

from paths import SUMMARY
from dataclasses import dataclass
import paper_palette as pal
import json
import math

import numpy as np

from sec2_graphics import (GRAY, GRID, INK, NAVY, RED, SLATE, STYLE,
                           TEAL, box, gradient, label, mpl, page, rule, save)
from plot_sec2_33model_wall import plot_wall

HEIGHT = 2.55 * 72
E02 = SUMMARY / "E02_nhop_pointer_chase/loop_lens_45deg_summary.json"
DORY = SUMMARY / "dory.json"
E03 = SUMMARY / "E03_eat_order_and_ladder/summary.json"
FC_COLORS = mpl.colors.LinearSegmentedColormap.from_list(
    "lookup", [(0, pal.CLOUD), (.25, pal.ICE), (.54, pal.E_LIGHT),
               (.69, pal.MID), (.8, pal.E), (1, pal.E_DARK)], N=512)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_fig1_data():
    """Final Coda readouts at every pass on the 50-row, query-first task."""
    e02 = read(E02)
    if e02["provenance"]["smoke"]:
        raise ValueError("Need the full E02 run")
    varloop = np.full((6, 10), np.nan)
    qwen = np.full((6, 1), np.nan)
    dory = np.full((6, 8), np.nan)
    for s in e02["strata"]:
        if s["arm"] != "question_first":
            continue
        h = s["hop"] - 1
        if s["cohort"] == "varloop_p10" and s["kind"] == "coda_exit" and 1 <= s["t"] <= 10:
            dest, col = varloop, s["t"]-1
        elif s["cohort"] == "qwen38_t1" and s["kind"] == "terminal":
            dest, col = qwen, 0
        else:
            continue
        cell = s["FC"]
        if (not np.isnan(dest[h, col]) or cell["n"] != s["n"]
                or not math.isclose(cell["mean"], cell["successes"]/cell["n"])):
            raise ValueError(f"Duplicate or inconsistent E02 FC readout at {h+1} hops")
        dest[h, col] = 100 * cell["mean"]

    sweep = read(DORY)["lookup"]
    for i, j in np.ndindex(dory.shape):
        sample = sweep[str(j+1)][str(i+1)]
        cell = sample["FC"]
        if cell["n"] != sample["n"] or not math.isclose(cell["rate"], cell["count"]/cell["n"]):
            raise ValueError(f"Check Dory FC readout at pass {j+1}, hop {i+1}")
        dory[i, j] = 100 * cell["rate"]
    if any(not ((a >= 0) & (a <= 100)).all() for a in (varloop, qwen, dory)):
        raise ValueError("Missing or invalid lookup scores")
    return varloop, qwen, dory


def lookup_grid(ax, scores, left, width, *, fixed=False):
    """Use every FC observation for color. Only label the terminal readouts."""
    top, dy = 21.5, 21.25
    rows, cols = scores.shape
    final = 21.5
    dx = (width-final)/(cols-1) if cols > 1 else final
    norm = mpl.colors.Normalize(vmin=15, vmax=100)
    for (i, j), pct in np.ndenumerate(scores):
        x, y = left + dx*j, top + dy*i
        w = final if j == cols-1 else dx
        box(ax, x+0.48, y+0.48, w-0.96, dy-0.96, FC_COLORS(norm(pct)))
        if j == cols-1:
            label(ax, x+w/2, y+dy/2, f"{pct:.0f}", 7.85,
                  "white" if pct >= 70 else INK, True, "center")
    if fixed:
        label(ax, left+dx/2, 158.5, "Qwen", 7.6, INK, True, "center")
        label(ax, left+dx/2, 173, "64L", 7.7, SLATE, ha="center")
        return
    for i in range(rows):
        label(ax, left-8, top+dy*(i+0.5), str(i+1), 8, SLATE, ha="center")
    label(ax, left-21, top+rows*dy/2, "Lookup hops", 8.3, ha="center", rotation=90)
    for j in range(cols):
        w = final if j == cols-1 else dx
        label(ax, left+dx*j+w/2, 158.5, str(j+1), 7.8, SLATE, ha="center")
    label(ax, left+width/2, 173, "Core pass p", 8.3, ha="center")


def plot_fig1():
    varloop, qwen, dory = load_fig1_data()
    with mpl.rc_context(STYLE):
        fig, ax = page(HEIGHT)
        pal.panel_title(ax.figure, 3, 8.4, "(a) varloop (12L Core) vs. Qwen3.8-27B", 9.45)
        pal.panel_title(ax.figure, 251, 8.4, "(b) Dory-4B (40 sublayers)", 9.45)
        lookup_grid(ax, varloop, 28, 186)
        lookup_grid(ax, qwen, 220.5, 21.5, fixed=True)
        lookup_grid(ax, dory, 276, 148.8)
        label(ax, 465, 8.4, "Accuracy (%)", 7.85, SLATE, True, "right")
        gradient(ax, 435, 22, 8.5, 126.5, FC_COLORS, vertical=True)
        for tick in range(20, 101, 20):
            y = 22 + (100-tick)/85*126.5
            rule(ax, 443.5, y, 446, y, GRAY, 0.6)
            label(ax, 448, y, str(tick), 7.6, SLATE)
        save(fig, "fig1_loop_scaling", "Lookup accuracy across Core passes")


PASSES = (1, 3, 5, 10)
V4, V6 = "V4_py_m23", "V6_py"
CONTROLS = ("inkling_mini_p3", "qwen38_t1")


@dataclass(frozen=True)
class Reversal:
    curves: dict
    pairs: list
    n: int
    chance: float
    cosine: list
    drift: list
    probes: int


def load_fig2_data():
    """Match the two orders within each E03 trajectory set, using Raw throughout."""
    e03 = read(E03)
    cohorts = [f"varloop_p{p}" for p in PASSES]
    origins = [e03["origins"]["eval/"+m] for m in [*cohorts, *CONTROLS]]
    if any(o["smoke"] for o in origins) or len({o["dataset_sha256"] for o in origins}) != 1:
        raise ValueError("The paired runs must share the frozen E03 data")
    sizes, floors = set(), set()

    def score(model, variant, arm):
        key = f"order/{variant}/{arm}"
        r, sample = e03["behavior"][model][key], e03["dataset_cells"][key]
        if r["n"] != sample["effective_n"] or r["thinking_leaked"]:
            raise ValueError(f"Check {model}/{key} trial count or output")
        sizes.add(r["n"])
        if arm == "A_to_L":
            floors.add(sample["t2_random_chance"])
        return 100 * r["Raw"]

    def orders(model, variant):
        forward, reverse = [score(model, variant, arm) for arm in ("L_to_A", "A_to_L")]
        contrast, = (r for r in e03["order_contrasts"][model] if r["variant"] == variant
                     and r["left"] == "L_to_A" and r["right"] == "A_to_L")
        sizes.add(contrast["n"])
        delta = (contrast["left_only"]-contrast["right_only"]) / contrast["n"]
        if not (math.isclose(contrast["raw_difference"], delta)
                and math.isclose(forward-reverse, 100*delta)):
            raise ValueError(f"Paired Raw difference mismatch for {model}/{variant}")
        return forward, reverse

    curves = {}
    for variant, name in ((V4, "V4"), (V6, "V6")):
        fwd, rev = zip(*(orders(m, variant) for m in cohorts))
        curves[name+"_L_to_A"], curves[name+"_A_to_L"] = fwd, rev
    for arm in ("L_to_L", "A_to_A"):
        curves["V4_"+arm] = [score(m, V4, arm) for m in cohorts]
    pairs = [orders(m, V4) for m in CONTROLS]
    n, = sizes
    chance, = floors
    fp = e03["fixedpoint"]["A_to_L"]
    raw = fp["statistics"]["digit_slot"]["raw"]
    series = []
    for metric in ("adjacent_cosine", "relative_l2_drift"):
        steps = raw[metric]
        if len(steps) != PASSES[-1]-1 or any(r["n"] != fp["n"] for r in steps):
            raise ValueError(f"Check the adjacent-pass sample for {metric}")
        series.append([r["mean"] for r in steps])
    return Reversal(curves, pairs, n, 100*chance, *series, fp["n"])


FORWARD, REVERSE = "V4_L_to_A", "V4_A_to_L"
EASY, HARD = "V4_L_to_L", "V4_A_to_A"
FIG2_HEIGHT = 203
# Circles carry the mod-23 comparison in both the sweep and the paired strip.
ORDER_STYLES = {
    "V6_L_to_A": dict(color=TEAL, marker="^", ms=5.1, lw=1.5, mew=0),
    FORWARD: dict(color=NAVY, marker="o", ms=5.3, lw=1.85, mew=0),
    "V6_A_to_L": dict(color=pal.BAD, marker="^", ms=4.9, lw=1.4, mew=1.05, mfc="white"),
    REVERSE: dict(color=RED, marker="o", ms=4.6, lw=1.75, mew=1.25, mfc="white"),
}


def draw_orders(ax, data):
    pal.panel_title(ax.figure, 3, 8, "(a) Matched-trajectory reversal", 9.45)
    label(ax, 278, 8, f"n={data.n}", 7.75, SLATE, ha="right")
    left, split, right, base = 31, 193, 280, 174
    xs = 38 + 9*(np.asarray(PASSES)-1)
    end = xs[-1]

    def y(v):
        return 170 - 1.34*np.asarray(v)

    def note(x, cy, value, size=8.35, color=INK, bold=True, ha="left"):
        label(ax, x, cy, value, size, color, bold, ha, family="Liberation Sans", zorder=6)

    box(ax, split, 17, right-split, base-17, pal.CLOUD, zorder=0)
    for tick in range(0, 101, 25):
        rule(ax, left, y(tick), end, y(tick), GRID, .5)
        rule(ax, left-2, y(tick), left, y(tick), SLATE)
        label(ax, left-4.5, y(tick), str(tick), 7.6, SLATE, ha="right")
    label(ax, 6.5, 103, "Raw accuracy (%)", 8.2, INK, ha="center", rotation=90)
    rule(ax, left, 31, left, base, SLATE, .65)
    rule(ax, left, base, end+5, base, SLATE, .65)
    chance = dict(color=pal.GRAY, lw=.75, ls=(0, (1.5, 1.6)))
    ax.plot([left, end], [y(data.chance)]*2, **chance)
    ax.plot([left, left+11], [23, 23], **chance)
    note(left+14, 23, f"Chance {data.chance:g}%", 7.6, SLATE, False)

    # The lookup control coincides with no-mod at p=3,5,10. A thin outer
    # square keeps the measured ties visible without displacing either series.
    for key, marker, size in ((EASY, "s", 7.3), (HARD, "D", 3.2)):
        ax.plot(xs, y(data.curves[key]), color=pal.LINE, lw=.85, ls=(0, (2.4, 2)),
                marker=marker, ms=size, mew=.75, mec=pal.GRAY, mfc="white", zorder=2)
    note(end, 23, "E→E", 7.5, SLATE, False, "right")
    note(end+7, y(data.curves[HARD][-1]), "A→A", 7.5, SLATE, False)

    for key, style in ORDER_STYLES.items():
        values = data.curves[key]
        ax.plot(xs, y(values), **style, solid_capstyle="round", zorder=4)
        variant = "No-mod" if key.startswith("V6") else "Mod-23"
        note(end+7, y(values[-1]), f"{variant} · {values[-1]:g}%", 8.35, style["color"])
    note(end+7, 23, "Lookup → Add", 8.4, NAVY)
    note(end+7, y(data.curves["V6_A_to_L"][-1])-13, "Add → Lookup", 8.4, RED)

    # Only the two mod-23 endpoints define this drop. Leave clearance for
    # the intermediate no-mod triangle on the same pass.
    high, low = (data.curves[k][-1] for k in (FORWARD, REVERSE))
    middle = y((high+low)/2)
    gap = y(data.curves["V6_A_to_L"][-1])
    for start, stop, head in ((y(high)+4.5, gap-4.5, "<-"), (gap+4.5, y(low)-4.5, "->")):
        ax.annotate("", xy=(end, stop), xytext=(end, start), zorder=3,
                    arrowprops=dict(arrowstyle=head, color=pal.GOLD_EDGE, lw=.88,
                                    shrinkA=0, shrinkB=0, mutation_scale=7))
    label(ax, end, middle, f"{low-high:+.1f} pp".replace("-", "−"), 8.6,
          pal.GOLD_EDGE, True, "center", zorder=6,
          bbox=dict(boxstyle="round,pad=.27,rounding_size=.15", fc=pal.GOLD_TINT, ec="none"))
    for x, p in zip(xs, PASSES):
        rule(ax, x, base, x, base+2.3, SLATE)
        label(ax, x, 183.5, str(p), 7.75, SLATE, ha="center")
    label(ax, (left+end)/2, 196, "varloop Core passes", 8.05, INK, ha="center")

    # Same accuracy scale, separate categorical axis for the fixed comparisons.
    note((split+right)/2, 24, "Mod-23 paired", 8.1, SLATE, True, "center")
    for x, pair, name, spec in zip((214, 260), data.pairs, ("Inkling 2 Mini", "Qwen3.8"),
                                   ("(p=3)", "(27B)"), strict=True):
        top, bottom = y(pair)
        rule(ax, x, top, x, bottom, pal.GRAY, 1.25)
        ax.plot(x, (top+bottom)/2, marker="v", ms=4, color=pal.GRAY)
        for v, key, shift in zip(pair, (FORWARD, REVERSE), (-8.5, 8.5)):
            ax.plot(x, y(v), **ORDER_STYLES[key])
            note(x, y(v)+shift, f"{v:g}", 8.7, ORDER_STYLES[key]["color"], True, "center")
        note(x, 183.5, name, 7.45, INK, False, "center")
        note(x, 196, spec, 7.6, SLATE, False, "center")


def draw_stagnation(ax, data):
    pal.panel_title(ax.figure, 290, 8, "(b) Core stagnation at L17", 9.45)
    label(ax, 465, 8, f"n={data.probes}", 7.75, SLATE, ha="right")
    rule(ax, 285, 2, 285, 200, pal.LINE, .5)
    left, right = 316, 464
    xs = np.linspace(left+6, right-11, len(data.cosine))

    def series(top, base, limits, ticks, values, color, marker, cosine=False):
        def y(v):
            return base - (base-top)*(np.asarray(v)-limits[0])/(limits[1]-limits[0])

        if cosine:
            # The 3→4 observation precedes the plateau. Do not snap it to 0.99.
            box(ax, xs[2], top, xs[-1]-xs[2], base-top, pal.STAGE_A, zorder=0)
        for tick in ticks:
            if cosine and tick == .99:
                ax.plot([left, right], [y(tick)]*2, lw=.85, ls=(0, (2.5, 2)), color=pal.GRAY)
            elif cosine and tick == .97:
                rule(ax, left, y(tick), xs[2], y(tick), GRID, .5)
            else:
                rule(ax, left, y(tick), right, y(tick), GRID, .5)
            rule(ax, left-2, y(tick), left, y(tick), SLATE)
            label(ax, left-4, y(tick), f"{tick:.2f}", 7.4, SLATE, ha="right")
        rule(ax, left, top, left, base, SLATE, .65)
        rule(ax, left, base, right, base, SLATE, .65)
        ax.plot(xs, y(values), color=color, lw=1.65, marker=marker, ms=4.6,
                mec="white", mew=.5, zorder=4, solid_capstyle="round")

    label(ax, left, 23, "Cosine similarity", 8.4, RED, True)
    label(ax, right, 23, "Arithmetic first", 7.3, SLATE, ha="right", family="Liberation Sans")
    series(32, 92, (.945, 1.002), (.95, .97, .99, 1), data.cosine, RED, "o", cosine=True)
    center = (xs[2]+xs[-1])/2
    label(ax, center, 65, "Stalls after pass 4", 8.8, pal.BAD, True, "center")
    label(ax, center, 78, "(cos > 0.99)", 8.1, pal.BAD, ha="center")
    label(ax, left, 105, "Relative update ‖Δh‖/‖h‖", 8.4, NAVY, True)
    series(115, 174, (.08, .33), (.1, .2, .3), data.drift, NAVY, "s")
    label(ax, xs[-1], 154, f"{data.drift[-1]:.2f}", 7.8, NAVY, True, "center")
    for i, x in enumerate(xs):
        rule(ax, x, 174, x, 176.3, SLATE)
        if i % 2 == 0:
            label(ax, x, 183.5, f"{i+1}→{i+2}", 7.4, SLATE, ha="center")
    label(ax, (left+right)/2, 196, "Adjacent Core passes", 8.05, INK, ha="center")


def plot_fig2():
    data = load_fig2_data()
    with mpl.rc_context(STYLE):
        fig, ax = page(FIG2_HEIGHT)
        draw_orders(ax, data)
        draw_stagnation(ax, data)
        save(fig, "fig2_reversal_blocking", "Paired reversal and Core stagnation")


if __name__ == "__main__":
    plot_fig1()
    plot_fig2()
    plot_wall()
