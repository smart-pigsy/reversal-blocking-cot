"""Shared print layout for the teaser and Sections 3–4."""
from __future__ import annotations


import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from PIL import Image

from paper_palette import INK, SLATE, GRID, E as BLUE, MID as TEAL, A as RED, GOLD as ORANGE
from paper_palette import PREVIEW, preview, save_vectors, check

from paths import OUTPUT as OUT
GRAY = SLATE
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7.8, "pdf.fonttype": 42,
    "pdf.use14corefonts": False, "svg.fonttype": "none", "svg.hashsalt": "paper1-sec34",
    "text.usetex": False, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": SLATE, "axes.linewidth": 0.65, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.labelsize": 7.6, "ytick.labelsize": 7.6,
    "xtick.color": SLATE, "ytick.color": SLATE, "lines.scale_dashes": False,
    "savefig.bbox": None, "path.simplify": False,
}


def page(width, height):
    """Canvas coordinates increase downwards in physical PDF points."""
    fig = Figure(figsize=(width/72, height/72), facecolor="white")
    c = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    c.set_axis_off()
    return fig, c


def axes(fig, left, top, right, bottom):
    width, height = fig.get_size_inches()*72
    ax = fig.add_axes([left/width, 1-bottom/height, (right-left)/width, (bottom-top)/height])
    ax.tick_params(length=2.3, pad=2.6, width=0.65)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.5)
    return ax


def text(ax, x, y, value, size=7.8, color=INK, bold=False, ha="center", **kw):
    if size < 7.2:
        raise ValueError(f"Undersized type: {value}")
    return ax.text(x, y, value, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                   ha=ha, va="center", clip_on=False, **kw)


def save(fig, stem, title, *, svg_edit=None, minimum=7.2):
    PREVIEW.mkdir(exist_ok=True)
    pdf = OUT / (stem+".pdf")
    save_vectors(fig, pdf, title)
    if svg_edit:
        svg_edit(pdf.with_suffix(".svg"))
    png = PREVIEW / (stem+".png")
    width, height = fig.get_size_inches()*72
    smallest = preview(pdf, width, height, minimum)
    with Image.open(png) as im:
        print(f"{stem}: {width:g} × {height:g} pt, min {smallest:g} pt, embedded TrueType, "
              f"no images, text OK, {im.width} × {im.height} px")
