"""Section 2 print layout, vector export, and PDF checks. All lengths are pt."""
from __future__ import annotations

import re
import subprocess

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from paper_palette import INK, SLATE, GRID, E as NAVY, MID as TEAL, A as RED, GOLD as OCHRE
from paper_palette import PREVIEW, preview, save_vectors, check

from paths import OUTPUT as OUT
WIDTH, MIN_FONT = 468, 7.2
GRAY = SLATE
STYLE = {
    "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
    "pdf.use14corefonts": False, "font.size": 7.8, "text.usetex": False,
    "text.color": INK, "axes.edgecolor": SLATE, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "xtick.color": SLATE,
    "ytick.color": SLATE, "savefig.bbox": None, "lines.scale_dashes": False,
    "path.simplify": False, "hatch.linewidth": 0.45,
}


def page(height):
    fig = Figure(figsize=(WIDTH/72, height/72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, text, size=7.8, color=INK, bold=False, ha="left", **kw):
    if size < MIN_FONT:
        raise ValueError(f"Type too small: {text}")
    return ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color,
                   fontweight="bold" if bold else "normal", clip_on=False, **kw)


def box(ax, x, y, w, h, color, **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, linewidth=0, **kw))


def rule(ax, x1, y1, x2, y2, color=GRID, width=0.6):
    ax.plot([x1, x2], [y1, y2], lw=width, color=color, solid_capstyle="butt")


def gradient(ax, x, y, w, h, cmap, vertical=False):
    """Overlapping vector strips avoid hairline seams in PDF viewers."""
    steps = 192
    for i in range(steps):
        start, end = i/steps, min(1, (i+1.4)/steps)
        c = cmap(i/(steps-1))
        if vertical:
            box(ax, x, y+h*(1-end), w, h*(end-start), c)
        else:
            box(ax, x+w*start, y, w*(end-start), h, c)


def check_pdf(pdf, height):
    """Retain the section-specific benchmark-label check."""
    smallest = check(pdf, WIDTH, height, MIN_FONT)
    text = subprocess.check_output(["pdftotext", pdf, "-"], text=True)
    if re.search(r"\bF[1-5]\b", text, re.I):
        raise ValueError("Unexpected external benchmark label")
    print(f"{pdf.name}: {WIDTH:g} x {height:g} pt, min {smallest:g} pt, embedded TrueType, "
          "0 images, no clipped or overlapping words")


def save(fig, stem, title):
    OUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{stem}.pdf"
    save_vectors(fig, pdf, title)
    preview(pdf)
    check_pdf(pdf, fig.get_figheight()*72)
    png = PREVIEW / f"{stem}.png"
    with Image.open(png) as image:
        print(f"  {png.name}: {image.width} x {image.height} px at 220 dpi")
