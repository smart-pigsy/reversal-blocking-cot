"""Reversal matrix at final print size, using the continuous 20–100 pp ramp."""
from __future__ import annotations

from paths import SUMMARY
from collections import Counter
from itertools import groupby
import json
import math

from paper_palette import (E as TEAL, INK, SLATE, MID as SOLVED, GRID as HARD,
                           CLOUD, GRAY, BAD as ALERT, LINE, STAGE_E, PREVIEW, preview, save_vectors)
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image

from sec2_graphics import (OUT, STYLE, WIDTH,
                           box, check_pdf, gradient, label, mpl, page, rule)

SOURCE = SUMMARY / "cross_model_reversal_31.json"
STEM = "fig_sec2_33model_wall"
HEIGHT, TOP, ROW, GROUP_GAP = 370, 55.7, 9, 2
LEFT, MODEL, SIZE, GRID, RIGHT = 3, 64, 171.5, 176, 465
BAND_GAP = 2.5
BANDS = {
    "everyday": ("Everyday", (20, 20, 20, 20, 28)),
    "modular": ("Bitwise & Mod", (28, 28, 27)),
    "hard_mod": ("Hard modular", (28, 33, 32)),
}
GROUPS = {"looped": "Looped", "open_common": "Open",
          "flagship": "Flagships", "frontier": "Frontier"}
SKIP_EASY = SKIP_HARD = CLOUD
SKIP_EASY_HATCH = SKIP_HARD_HATCH = GRAY
SIZE_INK, BRACKET = SLATE, TEAL
LOW, HIGH = 20, 100
# One continuous warm terracotta ramp matching the original 20–100 pp semantics:
# 20–39 pp partial drops stay warm cream-apricot (distinct from cool-grey hard cells),
# with a clear step into full terracotta blocking at 40 pp.
RAMP = LinearSegmentedColormap.from_list("reversal_blocking_terracotta", [
    ((v-LOW)/(HIGH-LOW), c) for v, c in (
        (20, "#FCE8C8"), (35, "#F5C7A4"), (40, "#E2895D"),
        (60, "#CA5E34"), (80, "#B04222"), (100, "#8D2A14"))
], N=1024)


def drop_color(pp):
    return RAMP(max(0.0, min(1.0, (pp-LOW)/(HIGH-LOW))))


def legend_color(fraction):
    return RAMP(fraction)


def size_b(s):
    """Convert public scale labels to billions for checking the supplied order."""
    return float(s[:-1]) * {"T": 1000, "B": 1}[s[-1]]


def groups(items, key):
    return [(name, list(chunk)) for name, chunk in groupby(items, key=lambda i: i[key])]


def check_cell(cell):
    """Recompute status from arm rates, allowing unrun reverse arms on hard tasks."""
    def rate(arm):
        n, acc = cell[arm+"_n"], cell[arm+"_acc"]
        if n <= 0 or not 0 <= acc <= 1:
            raise ValueError(f"Invalid {arm} measurement")
        # The JSON stores four decimal places for rates and two for pp.
        exact = round(acc*n) / n
        if not math.isclose(exact, acc, abs_tol=0.000051):
            raise ValueError(f"Invalid {arm} rate for sample size {n}")
        return exact

    gap = None
    if cell["status"] in ("skipped_easy", "skipped_hard"):
        if any(k.endswith("_acc") for k in cell):
            raise ValueError("Unmeasured cell contains a recorded accuracy")
        status = cell["status"]
    else:
        single = rate("single")
        if single < 0.8:
            status = "hard"
        else:
            forward = rate("fwd")
            if forward < 0.8:
                status = "hard"
            else:
                reverse = rate("rev")
                gap = round(100*(forward-reverse), 2)
                status = "pass" if reverse >= 0.8 else "rb" if gap >= 40 else "partial"
    if status != cell["status"] or gap != cell["gap_pp"]:
        raise ValueError(f"Expected {status}, {gap} pp, got {cell}")


def load_wall():
    raw = json.loads(SOURCE.read_text(encoding="utf-8"))
    models, ops, summary = raw["models"], raw["operators"], raw["summary"]
    op_ids = [op["op_id"] for op in ops]
    row_groups = groups(models, "group")
    bands = groups(ops, "band")
    if ([g for g, _ in row_groups] != list(GROUPS)
            or [len(m) for _, m in row_groups] != [4, 17, 6, 4]
            or [b for b, _ in bands] != list(BANDS)
            or len(set(op_ids)) != len(ops) or len(ops) != 11
            or len({m["id"] for m in models}) != len(models)):
        raise ValueError("Unexpected matrix structure or duplicate labels")
    sizes = [size_b(m["size"]) for m in models if m["group"] == "open_common"]
    if sizes != sorted(sizes):
        raise ValueError("Open weights must be in the supplied increasing size order")
    totals = Counter()
    for model in models:
        cells = model["cells"]
        if cells.keys() != set(op_ids):
            raise ValueError(f"Missing or extra operations for {model['label']}")
        for cell in cells.values():
            check_cell(cell)
        counts = Counter(c["status"] for c in cells.values())
        if counts["rb"] != model["rb_hits"] or not counts["rb"]:
            raise ValueError(f"Check reversal hits for {model['label']}")
        totals.update(counts)
    looped = sum(m["arch"] == "looped" for m in models)
    if (len(models) != summary["models_with_rb"] or len(models) != summary["total_models"]
            or {m["family"] for m in models} != set(summary["families"])
            or looped != summary["looped_models"] or len(models)-looped != summary["non_looped_models"]):
        raise ValueError("Matrix does not match the model summary")
    print(f"{len(models)} models × {len(ops)} operators:", dict(totals))
    for group, members in row_groups:
        print(group, len(members), "models,", len({m["family"] for m in members}), "families")
    return raw, row_groups, bands


def cell_style(cell):
    status = cell["status"]
    if status in ("partial", "rb"):
        return drop_color(cell["gap_pp"]), None
    if status == "pass":
        return SOLVED, None
    if status == "hard":
        return HARD, None
    if status == "skipped_easy":
        return SKIP_EASY, SKIP_EASY_HATCH
    if status == "skipped_hard":
        return SKIP_HARD, SKIP_HARD_HATCH
    raise ValueError(f"Unknown cell status: {status}")


def swatch(ax, x, y, w, h, color, hatch_color=None):
    box(ax, x, y, w, h, color)
    if hatch_color is not None:
        # Clean crisp vector diagonal hatch lines clipped inside the cell
        step = 3.6
        t = -h + step * 0.5
        while t < w:
            x0, y0 = x + max(0.0, t), y + h - max(0.0, -t)
            x1, y1 = x + min(w, t + h), y + h - min(h, w - t)
            if x1 > x0 + 0.2 and y0 > y1 + 0.2:
                ax.plot([x0, x1], [y0, y1], color=hatch_color, lw=0.45,
                        solid_capstyle="butt", zorder=3)
            t += step


def header(ax, raw, bands):
    summary = raw["summary"]
    score = f"{summary['models_with_rb']}/{summary['total_models']}"
    sizes = [m["size"] for m in raw["models"] if m["size"] != "Closed"]
    note = (f"{len(summary['families'])} families · {summary['looped_models']} looped · "
            f"{min(sizes, key=size_b)} to {max(sizes, key=size_b)} & closed frontier")
    label(ax, 13, 10.4, score, 14.7, ALERT, True)
    label(ax, 66, 11, "models hit Reversal Blocking along a shared difficulty diagonal",
          10.9, INK, True)
    label(ax, WIDTH/2, 24.2, note, 8.2, SLATE, ha="center")
    label(ax, 6, 49.6, "Group", 7.65, TEAL, True)
    label(ax, MODEL, 49.6, "Model", 7.65, TEAL, True)
    label(ax, SIZE, 49.6, "Size", 7.65, TEAL, True, "right")
    columns = []
    x = GRID
    for band, ops in bands:
        name, widths = BANDS[band]
        end = x+sum(widths)
        label(ax, (x+end)/2, 36.5, f"{name} ({len(ops)})", 8.35, TEAL, True, "center")
        ax.plot([x+0.4, x+0.4, end-0.4, end-0.4], [44.8, 42.5, 42.5, 44.8],
                lw=0.65, color=BRACKET, solid_capstyle="butt")
        for op, width in zip(ops, widths, strict=True):
            label(ax, x+width/2, 49.6, op["short"], 7.35, SLATE, ha="center")
            columns.append((op["op_id"], x, width))
            x += width
        x += BAND_GAP
    if x-BAND_GAP != RIGHT:
        raise ValueError("Matrix width and column positions disagree")
    return columns


def group_label(ax, group, members, y, h):
    looped = group == "looped"
    if looped:
        box(ax, LEFT, y+0.3, GRID-LEFT-1.4, h-0.6, STAGE_E)
    box(ax, LEFT, y+0.3, 1.55, h-0.6, TEAL if looped else SLATE)
    sizes = [m["size"] for m in members if m["size"] != "Closed"]
    caption = [f"{GROUPS[group]} ({len(members)})"]
    if sizes:
        joiner = " → " if group == "open_common" else "–"
        caption.append(min(sizes, key=size_b)+joiner+max(sizes, key=size_b))
    if len(sizes) < len(members):
        caption.append("& Closed" if sizes else "Closed")
    for i, line in enumerate(caption):
        cy = y+h/2 + (i-(len(caption)-1)/2)*10.2
        color = TEAL if looped or i == 0 else SIZE_INK
        label(ax, 7, cy, line, 7.3, color, i == 0)


def draw_matrix(ax, row_groups, columns):
    checks = []
    y = TOP
    for k, (group, members) in enumerate(row_groups):
        if k:
            rule(ax, LEFT, y+GROUP_GAP/2, RIGHT, y+GROUP_GAP/2, SLATE, 0.5)
            y += GROUP_GAP
        group_label(ax, group, members, y, len(members)*ROW)
        for m in members:
            label(ax, MODEL, y+ROW/2, m["label"], 7.35, TEAL if group == "looped" else INK)
            label(ax, SIZE, y+ROW/2, m["size"], 7.35, SIZE_INK, ha="right")
            for op, x, width in columns:
                color, hatch = cell_style(m["cells"][op])
                swatch(ax, x+0.36, y+0.31, width-0.72, ROW-0.62, color, hatch)
                if hatch is None:
                    checks.append((x+width/2, y+ROW/2, color))
            y += ROW
    return checks


def legend(ax):
    rule(ax, LEFT, 344, RIGHT, 344, LINE)
    y = 356.7
    swatch(ax, 3, y-4.3, 11.5, 8.6, SOLVED)
    label(ax, 17.5, y, "Solved both orders (≥80%)", 7.35, SLATE)
    label(ax, 198, 350, "Reversal drop (L→op minus op→L, pp)", 7.35, SLATE, ha="center")
    gradient(ax, 134, 355.6, 128, 4.6, legend_color)
    for v in range(LOW, HIGH+1, 20):
        label(ax, 134+128*(v-LOW)/(HIGH-LOW), 365.2, str(v), 7.2, SLATE, ha="center")
    swatch(ax, 274, y-4.3, 11.5, 8.6, HARD)
    label(ax, 288.5, y-4.6, "Too hard alone (<80%)", 7.35, SLATE)
    label(ax, 288.5, y+4.8, "Single op or L→op", 7.2, SIZE_INK)
    swatch(ax, 384, y-4.3, 11.5, 8.6, SKIP_HARD, SKIP_HARD_HATCH)
    label(ax, 398.5, y-4.6, "Not run (3%)", 7.35, SLATE)
    label(ax, 398.5, y+4.8, "≤3% on ab%733", 7.2, SIZE_INK)


def plot_wall():
    raw, row_groups, bands = load_wall()
    PREVIEW.mkdir(exist_ok=True)
    pdf, png = OUT / (STEM+".pdf"), PREVIEW / (STEM+".png")
    with mpl.rc_context(STYLE):
        fig, ax = page(HEIGHT)
        columns = header(ax, raw, bands)
        checks = draw_matrix(ax, row_groups, columns)
        legend(ax)
        save_vectors(fig, pdf, "Reversal Blocking across a shared difficulty diagonal")
    preview(pdf)
    check_pdf(pdf, HEIGHT)
    with Image.open(png) as im:
        for x, y, color in checks:
            actual = im.getpixel((int(x*220/72), int(y*220/72)))[:3]
            if any(abs(a-255*b) > 2 for a, b in zip(actual, to_rgb(color))):
                raise ValueError(f"Wrong rendered color at {x}, {y}")
        print(f"{png.name}: {im.width} x {im.height} px, {len(checks)} cells checked")


if __name__ == "__main__":
    plot_wall()
