"""Paper 1 palette, shared headings, vector export and print checks."""
from itertools import combinations
import re
import subprocess
from xml.etree import ElementTree
import zlib

from paths import OUTPUT as PREVIEW
E, MID, ICE, STAGE_E = "#1F6F78", "#2C8B94", "#CBE6E8", "#EAF5F6"
A, BAD, PEACH, STAGE_A = "#C85A32", "#A6341B", "#F6D6C7", "#FDF0EA"
GOLD, SUN, GOLD_EDGE, GOLD_TINT = "#E6B83A", "#F2C94C", "#8F6A14", "#FFF5D6"
VIOLET, OLIVE = "#5B5F97", "#6B8E4E"
INK, SLATE, GRAY = "#1E293B", "#5A6577", "#94A3B8"
GRID, CLOUD, LINE, WHITE = "#E2E8F0", "#F1F5F9", "#CBD5E1", "#FFFFFF"
E_LIGHT, E_DARK = "#A6D2D6", "#134C53"


def check(pdf, width=None, height=None, minimum=7.2):
    """Audit native Matplotlib and Cairo pages with Poppler and their text operators."""
    pg, = ElementTree.fromstring(subprocess.check_output(
        ["pdftotext", "-bbox", pdf, "-"])).findall(".//{*}page")
    w, h = float(pg.get("width")), float(pg.get("height"))
    if width is None:
        width = 280.8 if pdf.stem == "fig_sec3_ek_curves" else 468
    if abs(w-width) > 0.001 or (height is not None and abs(h-height) > 0.001):
        raise ValueError(f"Wrong print size in {pdf}")
    if subprocess.check_output(["pdfimages", "-list", pdf]).splitlines()[2:]:
        raise ValueError(f"Embedded bitmap in {pdf}")
    fonts = subprocess.check_output(["pdffonts", pdf], text=True).splitlines()[2:]
    if not fonts or any("TrueType" not in f or f.split()[-5] != "yes"
                        for f in fonts):
        raise ValueError(f"Check font embedding: {fonts}")
    sizes = []
    for stream in re.findall(rb"\nstream\r?\n(.*?)\nendstream", pdf.read_bytes(), re.S):
        try:
            data = zlib.decompress(stream)
        except zlib.error:
            data = stream
        # Matplotlib sets Tf in points. Cairo uses unit Tf and scales Tm.
        if b"BT" not in data:
            continue
        sizes.extend(map(float, re.findall(rb"/F\d+ ([\d.]+) Tf", data)))
        if re.search(rb"/f-\d+-\d+ 1 Tf", data):
            sizes.extend(map(float, re.findall(
                rb"([\d.]+) 0 0 -[\d.]+ [-\d.]+ [-\d.]+ Tm", data)))
    if not sizes or min(sizes) < minimum:
        raise ValueError(f"Check actual text sizes: {sorted(set(sizes))}")
    words = [(word.text, *(float(word.get(k)) for k in ("xMin", "yMin", "xMax", "yMax")))
             for word in pg.findall(".//{*}word")]
    for word, l, t, r, b in words:
        if not (0 <= l < r <= w and 0 <= t < b <= h):
            raise ValueError(f"Clipped text: {word}")
    overlap = [(a, b) for (a, l, t, r, d), (b, x, y, v, u) in combinations(words, 2)
               if min(r, v)-max(l, x) > 0 and min(d, u)-max(t, y) > 0]
    if overlap:
        raise ValueError(f"Check text overlap in {pdf.name}: {overlap}")
    return min(sizes)


def preview(pdf, width=None, height=None, minimum=7.2):
    """Render the print page with Poppler, leaving legacy figure PNGs alone."""
    smallest = check(pdf, width, height, minimum)
    PREVIEW.mkdir(exist_ok=True)
    subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile", pdf,
                    PREVIEW / pdf.stem], check=True)
    return smallest


def save_vectors(fig, pdf, title=None):
    """Keep PDF and editable SVG on the same native page."""
    import matplotlib as mpl
    fig.savefig(pdf, metadata={"Title": title or pdf.stem, "CreationDate": None})
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": pdf.stem}):
        fig.savefig(pdf.with_suffix(".svg"), metadata={"Title": title or pdf.stem, "Date": None})


def panel_title(fig, x, y, title, size):
    """Compact version of the teaser tag. Coordinates are top-left page points."""
    from matplotlib.patches import Rectangle
    tag, heading = title.split(" ", 1)
    w, h = fig.get_size_inches()*72
    fig.add_artist(Rectangle((x/w, 1-(y+6)/h), 17.5/w, 12/h, transform=fig.transFigure,
                             fc=E, ec="none", zorder=8))
    fig.text((x+8.75)/w, 1-y/h, tag, fontsize=8.3, weight="bold", color=WHITE,
             va="center", ha="center", zorder=9)
    return fig.text((x+21)/w, 1-y/h, heading, fontsize=size, weight="bold", color=INK,
                    va="center", ha="left", zorder=9)
