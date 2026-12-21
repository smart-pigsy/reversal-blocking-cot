"""Experimental hygiene, at final print size.

The four frozen paper summaries are the only data inputs. Geometry and
font sizes are in PDF points. The PNG is a Poppler render of that same page.
"""
from __future__ import annotations

from paths import SUMMARY, OUTPUT
from dataclasses import dataclass
import paper_palette as pal
import json
import math

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

DATA = SUMMARY
E02 = DATA / "E02_nhop_pointer_chase"
OUT = OUTPUT / "fig_appendix_hygiene"

TEAL, VIOLET, BRICK, OCHRE = pal.E, pal.VIOLET, pal.A, pal.GOLD
INK, SLATE, GRAY, GRID = pal.INK, pal.SLATE, pal.SLATE, pal.GRID
WIDTH, HEIGHT = 468, 348
FONT, TITLE = 7.5, 9.35
STYLE = {
    "font.family": "DejaVu Sans", "font.size": FONT, "pdf.fonttype": 42,
    "pdf.use14corefonts": False, "text.usetex": False, "savefig.bbox": None,
    "lines.scale_dashes": False, "path.simplify": False,
}

VAR, MINI, QWEN, ASTRA = "varloop_p10", "inkling_mini_p3", "qwen38_t1", "gpt-6-astra"
LAST, FIRST = "question_last", "question_first"
# Protocol names and the number of choices are supplied by the experimental
# design. Counts, rates, sample sizes and paired changes come from the JSON.
N_CHOICES = 5
COLLISIONS = (
    ("Unique + tag", (
        ("intra_suffix", "unique", "tag"),
        ("intra_prefix", "tag", "unique"),
        ("clean", "unique", "unique"),
    )),
    ("One shared end", (("cross_suffix", "unique", "shared"), ("cross_prefix", "shared", "unique"))),
    ("Numeric", (("intra_prefix_cross_num", "tag", "01–50"),)),
    ("No unique token", (
        ("intra_prefix_cross_suffix", "tag", "shared"),
        ("cross_prefix_intra_suffix", "shared", "tag"),
        ("exact_shared", "shared", "—"),
    )),
)
METRICS = (
    ("LOO", "loo_acc", VIOLET), ("FC", "forced_choice_acc", TEAL),
    ("Raw", "raw_top1_acc", BRICK), ("Refusal", "vocab_refusal_rate", OCHRE),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def one(records, **fields):
    rows = [r for r in records if all(r[k] == v for k, v in fields.items())]
    if len(rows) != 1:
        raise ValueError(f"Expected one record matching {fields}, got {len(rows)}")
    return rows[0]


def shared(values):
    value, = set(values)
    return value


def checked_pct(rate, count, n):
    if not 0 <= count <= n or not math.isclose(rate, count / n):
        raise ValueError(f"Inconsistent rate {rate} for {count}/{n}")
    return 100 * rate


@dataclass(frozen=True)
class Pair:
    name: str
    left: float
    right: float

    @property
    def delta(self):
        return self.right - self.left


def check_pair(pair, test, n, *, first_on_left=False):
    gain = test["right_only"] - test["left_only"]
    if first_on_left:
        gain = -gain
    if (test["n"] != n or not math.isclose(pair.delta, 100 * test["delta"])
            or not math.isclose(pair.delta, 100 * gain / n)):
        raise ValueError(f"Inconsistent paired difference for {pair.name}")


def query_groups(typed, clean):
    """Use Raw on typed_3hop and terminal Raw_top1 on the canonical big50."""
    if ("typed_3hop" not in typed["valid_panels"] or clean["provenance"]["smoke"]
            or "loop_lens_45deg_summary.json" not in typed["note"]):
        raise ValueError("Check canonical E02 panel selection")
    models = {
        VAR: f"varloop (p{typed['origins'][VAR]['passes']})",
        MINI: f"Inkling 2 Mini (p{typed['origins'][MINI]['passes']})",
        QWEN: "Qwen3.8-27B",
    }
    short, cells = [], []
    for cohort, label in models.items():
        key = dict(cohort=cohort, panel="typed_3hop", hop=3)
        values = []
        for arm in (LAST, FIRST):
            r = one(typed["cells"], **key, arm=arm)
            cells.append(r)
            raw = r["wilson95"]["Raw"]
            if r["n"] != raw["n"] or r["Raw"] != r["Raw_top1"]:
                raise ValueError(f"Check Raw readout in {cohort}, {arm}")
            values.append(checked_pct(r["Raw"], raw["correct"], r["n"]))
        pair = Pair(label, *values)
        test = one(typed["paired"], **key, left=LAST, right=FIRST, metric="Raw")
        check_pair(pair, test, cells[-1]["n"])
        short.append(pair)

    window = shared(int(r["attention"].split("-")[1]) for r in cells
                    if r["attention"].startswith("SWA-"))
    if any(r["swa_overflow_n"] or r["max_prompt_tokens"] > window
           or r["explicit_refusal_rate"] for r in cells):
        raise ValueError("Check typed_3hop overflow or refusals")
    refusal = shared(r["refusal_rate"] for r in cells)
    n = shared(r["n"] for r in cells)
    hops = shared(r["hop"] for r in cells)
    detail = f"{hops}-hop  ·  24 rows  ·  n={n}  ·  {refusal:.0%} refusal"
    print("E02 typed_3hop max prompt per cohort:",
          [max(r["max_prompt_tokens"] for r in cells if r["cohort"] == name) for name in models])

    long, sizes = [], []
    for cohort, name in ((VAR, "varloop"), (QWEN, "Qwen3.8")):
        for hop in (4, 5):
            key = dict(cohort=cohort, hop=hop, layer=None,
                       kind="coda_exit" if cohort == VAR else "terminal",
                       t=typed["origins"][VAR]["passes"] if cohort == VAR else None)
            left, right = (dict(key, arm=arm) for arm in (LAST, FIRST))
            values = []
            for query in (left, right):
                r = one(clean["strata"], **query)
                raw = r["Raw_top1"]
                sizes.extend([r["n"], raw["n"]])
                values.append(checked_pct(raw["mean"], raw["successes"], raw["n"]))
            pair = Pair(f"{name} {hop}-hop", *values)
            # E02 loop-lens publishes First minus Last in the opposite key order.
            test = one(clean["paired_tests"], left=right, right=left, metric="Raw_top1")
            check_pair(pair, test, sizes[-1], first_on_left=True)
            long.append(pair)
    return ((f"Within {window:,} tokens", detail, short),
            ("Clean 50-row tables", f"n={shared(sizes)}", long))


def coda_switch(summary):
    key = dict(module="e1", model_tag="TML-d24-varloop-research-p10",
               order=FIRST, dataset="rows20", hop=4, kind="coda_layer")
    layers = summary["chain_a"]["coda_layers"]
    rows = [one(layers, **key, **{"pass": 10}, layer=i) for i in (22, 23)]
    n = shared(r["n"] for r in rows)
    if any(r["over_1024_n"] or r["loo_applied_n"] != n or r["template_format"] for r in rows):
        raise ValueError("Check E09 window, LOO denominator and prompt format")
    print("E09 Query-First max prompt:", shared(r["max_prompt_tokens"] for r in rows))
    pairs = []
    for label, metric, color in METRICS:
        values = [checked_pct(r[metric], round(n * r[metric]), n) for r in rows]
        pairs.append((Pair(label, *values), color))
    r = rows[0]
    note = f"varloop p{r['pass']} · 20 rows · {r['hop']}-hop · 0-shot · n={n}"
    return note, [r["layer"] for r in rows], pairs


@dataclass(frozen=True)
class Series:
    name: str
    color: str
    hop: int
    n: int
    scores: dict[str, float]


def collision_series(summary):
    """Keep the Astra open-ended arm separate from the multiple-choice rerun."""
    arms = {code for _, group in COLLISIONS for code, _, _ in group}
    p = summary["open"]["provenance"][VAR]["plan"]["passes"]
    series = []
    for model, name, color, kind, hop in (
        (VAR, f"varloop (p{p})", TEAL, "coda_exit", 5),
        (QWEN, "Qwen3.8-27B", VIOLET, "terminal", 5),
        (ASTRA, "GPT-6 Astra", OCHRE, "entity_response", 12),
    ):
        source, metric = ("astra_open_ended", "raw_correct") if model == ASTRA else ("open", "FC")
        key = dict(cohort=model, order=FIRST, hop=hop, kind=kind,
                   layer=None, t=p if model == VAR else None)
        scores, sizes = {}, []
        for r in summary[source]["stats"]:
            s = r["stratum"]
            if not all(s[k] == v for k, v in key.items()):
                continue
            code = s["arm"].partition("_")[2]
            if code in scores:
                raise ValueError(f"Duplicate {model} {code}")
            cell = r[metric]
            if model == ASTRA and (r["is_clean_nocot"]["correct"] != r["n"]
                                   or r["clean_correct"]["correct"] != cell["correct"]):
                raise ValueError(f"Check open-ended Astra scoring for {code}")
            sizes.extend([r["n"], cell["n"]])
            scores[code] = checked_pct(cell["rate"], cell["correct"], cell["n"])
        expected = arms if model == ASTRA else arms - {"exact_shared"}
        if scores.keys() != expected:
            raise ValueError(f"Check measured arms for {model}: {scores.keys() ^ expected}")
        series.append(Series(name, color, hop, shared(sizes), scores))
    return series


def text(ax, x, y, value, size=FONT, color=INK, bold=False, align="left", **kwargs):
    if size < 7.2:
        raise ValueError(f"Undersized label: {value}")
    return ax.text(x, y, value, fontsize=size, ha=align, va="center",
                   fontweight="bold" if bold else "normal", color=color,
                   clip_on=False, zorder=6, **kwargs)


def rule(ax, x1, y1, x2, y2, color=GRID, width=0.55, dash=None, z=1):
    ax.plot([x1, x2], [y1, y2], color=color, lw=width, zorder=z,
            linestyle=(0, dash) if dash else "-", solid_capstyle="round",
            dash_capstyle="butt", clip_on=False)


def point(ax, x, y, color, hollow=False, size=5.4):
    ax.plot(x, y, marker="o", ms=size, mec=color if hollow else "white",
            mfc="white" if hollow else color, mew=1.15 if hollow else 0.65,
            zorder=5, clip_on=False)


def number(v):
    return f"{v:.1f}".removesuffix(".0")


def signed(v):
    return ("+" if v >= 0 else "−") + number(abs(v))


def draw_query(ax, groups):
    pal.panel_title(ax.figure, 3, 7, "(a) Query Position & Blind Prefill", TITLE)
    text(ax, 4, 20.5, "Raw accuracy (%)", 7.6, SLATE)
    for x, caption, color in ((86, "Query-Last", BRICK), (151, "Query-First", TEAL)):
        point(ax, x, 20.5, color, hollow=(color == BRICK), size=5.15)
        text(ax, x+6, 20.5, caption, 7.55, SLATE)
    text(ax, 249, 20.5, "Δ (pp)", 7.45, SLATE, True, "right")

    def x(pct):
        return 95 + pct * 1.04

    for tick in range(0, 101, 25):
        for top, bottom in ((42, 85), (106, 167)):
            rule(ax, x(tick), top, x(tick), bottom, pal.GRID, 0.52)
        rule(ax, x(tick), 167, x(tick), 169.5, SLATE, 0.65)
        text(ax, x(tick), 175.5, str(tick), 7.4, SLATE, align="center")
    rule(ax, x(0), 167, x(100), 167, SLATE, 0.65)
    rule(ax, 4, 89, 249, 89, pal.LINE, 0.65, (2.6, 2.2))
    for (heading, info, pairs), top in zip(groups, (34, 98)):
        text(ax, 4, top, heading, 7.55, INK, True)
        text(ax, 95, top, info, 7.3, SLATE)
        for i, pair in enumerate(pairs):
            y = top + (i+1)*15
            a, b = x(pair.left), x(pair.right)
            text(ax, 4, y, pair.name, 7.45)
            rule(ax, a, y, b, y, pal.LINE, 1.65, z=3)
            point(ax, a, y, BRICK, hollow=True, size=4.8)
            point(ax, b, y, TEAL, size=6.25)
            for px, value, ha in ((a-5, pair.left, "right"), (b+5, pair.right, "left")):
                text(ax, px, y, number(value), 7.35, SLATE, align=ha,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.45))
            # Call out the within-window hybrid-attention control.
            if pair.name == "Qwen3.8-27B":
                ax.add_patch(Rectangle((221.8, y-5.65), 29.8, 11.3, facecolor=pal.STAGE_E,
                                       linewidth=0, zorder=2))
            text(ax, 249, y, signed(pair.delta), 7.75, TEAL, True, "right")


def draw_switch(ax, data):
    note, layers, pairs = data
    pal.panel_title(ax.figure, 265, 7, "(b) Final-Layer Coda Refusal Switch", TITLE)
    text(ax, 266, 20.5, note, 7.5, SLATE)
    x1, x2 = 329.5, 409
    text(ax, 266, 34, "Query-First", 7.5, INK, True)
    text(ax, 464, 34, "Δ (pp)", 7.45, SLATE, True, "right")
    for x, layer in zip((x1, x2), layers):
        text(ax, x, 34, f"L{layer}", 8, INK, True, "center")
        rule(ax, x, 44, x, 167, pal.LINE, 0.95)
    ax.annotate("", xy=(x2-14, 34), xytext=(x1+14, 34),
                arrowprops=dict(arrowstyle="-|>", color=pal.GRAY, lw=0.85,
                                shrinkA=0, shrinkB=0, mutation_scale=7))

    for pair, color in pairs:
        y1, y2 = 167 - 1.23*pair.left, 167 - 1.23*pair.right
        refusal = pair.name == "Refusal"
        # Keep the dashed and solid trajectories legible at their crossings.
        if refusal:
            rule(ax, x1, y1, x2, y2, "white", 3.6, z=3)
        rule(ax, x1, y1, x2, y2, color, 2.1 if refusal else 1.95,
             (4, 2.4) if refusal else None, z=4 if refusal else 2)
        point(ax, x1, y1, color, size=6.2)
        point(ax, x2, y2, color, size=6.2)
        # Fan out only the direct labels. Keep the L23 markers at true values.
        dy = {"LOO": -2.8, "FC": 2.8}.get(pair.name, 0)
        label_color = pal.GOLD_EDGE if refusal else color
        text(ax, 266, y1, pair.name, 7.75, label_color, True)
        text(ax, x1-6, y1, f"{number(pair.left)}%", 7.75, INK, align="right")
        text(ax, x2+6, y2+dy, f"{number(pair.right)}%", 7.75, INK)
        text(ax, 464, y2+dy, signed(pair.delta), 8.05, label_color, True, "right")


def draw_collisions(ax, series):
    pal.panel_title(ax.figure, 3, 192, "(c) Cross-Table Prefix/Suffix Collision Law", 9.17)
    chance = 100 / N_CHOICES
    chance_key = f"{N_CHOICES}-way chance ({number(chance)}%)"
    dash, gray = (3.4, 2.4), pal.GRAY
    rule(ax, 362, 192, 381, 192, gray, 0.9, dash)
    text(ax, 464, 192, chance_key, 7.55, SLATE, align="right")

    hop = shared(s.hop for s in series[:2])
    n = shared(s.n for s in series[:2])
    for s, x in zip(series, (15, 92, 274)):
        ax.add_patch(Rectangle((x, 203.7), 8, 6.2, color=s.color, linewidth=0))
        text(ax, x+11.5, 206.8, s.name, 7.55, INK, True)
    text(ax, 168, 206.8, f"{hop}-hop {N_CHOICES}-way FC (n={n})", 7.4, SLATE)
    rule(ax, 263, 202.5, 263, 211.2, pal.LINE, 0.75)
    astra = series[-1]
    text(ax, 343, 206.8, f"{astra.hop}-hop open-ended EM (n={astra.n})", 7.4, SLATE)

    left, right, top, bottom = 31, 465, 232.5, 318
    stride = (right - left) / sum(len(cols) for _, cols in COLLISIONS)

    def y(pct):
        return bottom - (bottom - top) * pct / 100

    text(ax, 6.6, (top+bottom)/2, "Accuracy (%)", 7.75, INK, align="center", rotation=90)
    for tick in range(0, 101, 20):
        text(ax, left-4.5, y(tick), str(tick), 7.45, SLATE, align="right")
        rule(ax, left-2.3, y(tick), left, y(tick), SLATE, 0.65)
        if tick and tick != chance:
            rule(ax, left, y(tick), right, y(tick))
    rule(ax, left, y(chance), right, y(chance), gray, 0.75, dash)
    rule(ax, left, top, left, bottom, SLATE, 0.65)
    rule(ax, left, bottom, right, bottom, SLATE, 0.65)

    x = left
    spacing, width = 11.65, 10.35
    text(ax, left - 4.5, 327, "Prefix", 7.35, SLATE, True, "right")
    text(ax, left - 4.5, 339, "Suffix", 7.35, SLATE, True, "right")
    for heading, columns in COLLISIONS:
        if x > left:
            rule(ax, x, 217, x, 344, pal.LINE, 0.65, (2.5, 2.5))
        text(ax, x + stride*len(columns)/2, 221.6, heading, 7.95, INK, True, "center")
        for code, pre, post in columns:
            cx = x + stride/2
            text(ax, cx, 327, pre, 7.45, INK, False, "center")
            text(ax, cx, 339, post, 7.45, SLATE, align="center")
            for s, dx in zip(series, (-spacing, 0, spacing)):
                if code not in s.scores:
                    continue
                score = s.scores[code]
                pos = cx+dx
                if score:
                    ax.add_patch(Rectangle((pos-width/2, y(score)), width, bottom-y(score),
                                           facecolor=s.color, linewidth=0, zorder=3))
                else:
                    rule(ax, pos-width/2, bottom, pos+width/2, bottom, s.color, 1.7, z=4)
                    text(ax, pos, bottom-7.7, f"{number(score)}%", 8.4, BRICK, True, "center")
            if code not in series[0].scores:
                text(ax, cx-spacing/2, bottom-7.7, "n/a", 7.45, GRAY, align="center")
            x += stride


def main():
    groups = query_groups(read(E02 / "rows20_typed3hop_clean_summary.json"),
                          read(E02 / "loop_lens_45deg_summary.json"))
    switch = coda_switch(read(DATA / "E09_coda_refusal_switch/summary.json"))
    series = collision_series(read(DATA / "prefix_suffix_2x2/summary.json"))
    for heading, detail, pairs in groups:
        print(heading, detail)
        for pair in pairs:
            print(f"  {pair.name}: {pair.left:.1f}% -> {pair.right:.1f}% ({signed(pair.delta)} pp)")
    print(switch[0], switch[1])
    for pair, _ in switch[2]:
        print(f"  {pair.name}: {pair.left:.1f}% -> {pair.right:.1f}% ({signed(pair.delta)} pp)")
    print("Query-first prefix/suffix results", *(f"{s.name} (n={s.n})" for s in series))
    for _, columns in COLLISIONS:
        for code, pre, post in columns:
            label = f"{pre}/{post}"
            print(f"  {label:14}", *(f"{s.scores[code]:5.1f}%" if code in s.scores
                                            else "  n/a " for s in series))

    with mpl.rc_context(STYLE):
        fig = Figure(figsize=(WIDTH/72, HEIGHT/72), facecolor="white")
        canvas = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        canvas.set_axis_off()
        draw_query(canvas, groups)
        draw_switch(canvas, switch)
        draw_collisions(canvas, series)
        pal.save_vectors(fig, OUT.with_suffix(".pdf"), "Experimental Hygiene")
    pal.preview(OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
