"""Common drawing primitives. All dimensions, including type, are in points.
The page origin is at top left. Each panel uses the same coordinates as the page.
"""

import base64
import io
import logging
import math
import re
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from fontTools import subset
from fontTools.ttLib import TTFont
from matplotlib import font_manager as fm
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from matplotlib.textpath import TextToPath

FONTS = Path(__file__).resolve().parent / "fonts"
FACES = {
    w: FONTS / f"SourceSans3-{name}.ttf"
    for w, name in [(400, "Regular"), (600, "Semibold"), (700, "Bold")]
}
for fp in FACES.values():
    fm.fontManager.addfont(fp)
mpl.rcParams.update(
    {
        "font.family": ["Source Sans 3"],
        "font.size": 8.6,
        "font.sans-serif": ["Source Sans 3", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "reversal-print-v4",
        "text.usetex": False,
        "text.parse_math": False,
        "path.simplify": False,
        "lines.scale_dashes": False,
        "savefig.bbox": None,
        "text.hinting": "none",
        "savefig.facecolor": "white",
        "axes.unicode_minus": True,
    }
)
# Manuscript palette.
E, EM, ICE, ET = "#1F6F78", "#2C8B94", "#CBE6E8", "#EAF5F6"
A, AD, AL, AT = "#C85A32", "#A6341B", "#F6D6C7", "#FDF0EA"
G, SUN, GD, GT = "#E6B83A", "#F2C94C", "#8F6A14", "#FFF5D6"
V, O = "#5B5F97", "#6B8E4E"
K, S, M = "#1E293B", "#5A6577", "#94A3B8"
GRID, P, L, W = "#E2E8F0", "#F1F5F9", "#CBD5E1", "#FFFFFF"
EL, ED = "#A6D2D6", "#134C53"
DASH = (2.6, 2.1)
TICKS = (0, 25, 50, 75, 100)


def mix(c1, c2, t):
    return tuple((1 - t) * a + t * b for a, b in zip(to_rgb(c1), to_rgb(c2)))


def cmap(*stops):
    return LinearSegmentedColormap.from_list("values", stops, N=1024)


def contrast(c):
    rgb = np.array(to_rgb(c))
    y = np.dot(
        np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4), [0.2126, 0.7152, 0.0722]
    )
    return W if y < 0.21 else K


def scale(x0, x1, a=0, b=100):
    return lambda v: x0 + (x1 - x0) * (np.asarray(v) - a) / (b - a)


def txtwidth(s, size, weight=400):
    return TextToPath().get_text_width_height_descent(
        str(s), fm.FontProperties(fname=FACES[weight], size=size, weight=weight), False
    )[0]


def svg_source(svg):
    # Standalone SVG needs no external document type declaration.
    return re.sub(r"<!DOCTYPE[^>]+>\s*", "", svg.read_text(encoding="utf8"))


def embed_fonts(svg, letters):
    """A subset of the OFL fonts travels with every editable SVG."""
    logging.getLogger("fontTools.subset").setLevel(logging.ERROR)
    css = []
    for weight, chars in letters.items():
        if not chars:
            continue
        f = TTFont(FACES[weight], recalcTimestamp=False)
        options = subset.Options()
        options.layout_features = ["kern", "mark", "mkmk"]
        st = subset.Subsetter(options=options)
        st.populate(text="".join(sorted(chars)) + " 0123456789")
        st.subset(f)
        buf = io.BytesIO()
        f.save(buf)
        font = base64.b64encode(buf.getvalue()).decode()
        css.append(
            f"""@font-face {{font-family:'Source Sans 3';font-style:normal;font-weight:{weight};src:url(data:font/ttf;base64,{font}) format('truetype')}}"""
        )
    if "∈" in letters[400]:
        # Only this glyph is outside the primary font.
        f = TTFont(Path(mpl.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf", recalcTimestamp=False)
        st = subset.Subsetter()
        st.populate(text="∈")
        st.subset(f)
        buf = io.BytesIO()
        f.save(buf)
        enc = base64.b64encode(buf.getvalue()).decode()
        css.append(
            f"""@font-face {{font-family:'DejaVu Sans';font-weight:400;src:url(data:font/ttf;base64,{enc}) format('truetype')}}"""
        )
    s = svg_source(svg).replace("<text ", '<text xml:space="preserve" ')
    s = s.replace("'Source Sans 3'; text-anchor:", "'Source Sans 3', Arial, sans-serif; text-anchor:")
    s = s.replace("'DejaVu Sans'; text-anchor:", "'DejaVu Sans', Arial, sans-serif; text-anchor:")
    s = s.replace("<defs>", '<defs>\n<style type="text/css">' + "".join(css) + "</style>", 1)
    svg.write_text(s, encoding="utf8")


class Page:
    def __init__(self, h, w=468):
        self.w, self.h = w, h
        self.fig = Figure(figsize=(w / 72, h / 72), dpi=300, facecolor=W)
        FigureCanvasAgg(self.fig)
        self.panels = {}
        self.letters = {i: set() for i in FACES}
        self.ax = self.paper = self._axis(0, 0, w, h)

    def _axis(self, x, y, r, b):
        a = self.fig.add_axes(
            (x / self.w, 1 - b / self.h, (r - x) / self.w, (b - y) / self.h),
            xlim=(x, r),
            ylim=(b, y),
            frameon=False,
        )
        a.set_axis_off()
        return a

    def panel(self, name, x, y, r, b):
        self.ax = self.panels[name] = self._axis(x, y, r, b)
        self.ax.set_gid("panel-" + name)

    def page(self):
        self.ax = self.paper

    def t(self, x, y, s, sz=8.6, c=K, b=400, ha="center", rot=0, z=10, bg=None):
        s = str(s)
        self.letters[b].update(s)
        single = not rot and "\n" not in s
        face = (Path(mpl.get_data_path()) / "fonts/ttf/DejaVuSans.ttf" if s == "∈" else FACES[b])
        return self.ax.text(
            x,
            y + 0.317 * sz * single,
            s,
            fontsize=sz,
            color=c,
            weight=b,
            va="baseline" if single else "center",
            fontproperties=fm.FontProperties(fname=face),
            ha=ha,
            rotation=rot,
            rotation_mode="anchor",
            linespacing=1.07,
            zorder=z,
            clip_on=False,
            bbox=dict(facecolor=bg, edgecolor="none", pad=0.65) if bg else None,
        )

    def left(self, x, y, s, sz=8.6, c=K, b=400, **opts):
        return self.t(x, y, s, sz, c, b, "left", **opts)

    def right(self, x, y, s, sz=8.6, c=K, b=400, **opts):
        return self.t(x, y, s, sz, c, b, "right", **opts)

    def head(self, x, y, tag, title, sz=9.5):
        self.left(x, y, f"({tag})", sz, K, 700)
        self.left(x + 15, y, title, sz, K, 600)

    def box(self, x, y, w, h, fill, ec="none", lw=0.65, r=0, ds=None, z=2):
        opts = dict(
            facecolor=fill,
            edgecolor=ec,
            linewidth=lw,
            clip_on=False,
            zorder=z,
            linestyle=(0, ds) if ds else "-",
        )
        obj = (
            FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **opts)
            if r
            else Rectangle((x, y), w, h, **opts)
        )
        self.ax.add_patch(obj)
        return obj

    def circle(self, x, y, r, fc, ec="none", lw=0.8, z=5):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z, clip_on=False))

    def path(self, xy, c=S, lw=0.75, ds=None, z=3):
        xs, ys = zip(*xy)
        self.ax.plot(
            xs,
            ys,
            color=c,
            lw=lw,
            ls=(0, ds) if ds else "-",
            clip_on=False,
            zorder=z,
            solid_capstyle="round",
            solid_joinstyle="round",
        )

    def line(self, x, y, u, v, c=L, lw=0.6, ds=None, z=2):
        self.path([(x, y), (u, v)], c, lw, ds, z)

    def rule(self, x, r, y, c=L, lw=0.6, **opts):
        self.line(x, y, r, y, c, lw, **opts)

    def arrow(self, x, y, u, v, c=S, lw=0.95, head=3.4, ds=None, z=4):
        angle = math.atan2(v - y, u - x)
        a, b = head * math.cos(angle), head * math.sin(angle)
        self.line(x, y, u - 0.78 * a, v - 0.78 * b, c, lw, ds, z)
        self.ax.add_patch(
            Polygon(
                [(u, v), (u - a - 0.51 * b, v - b + 0.51 * a), (u - a + 0.51 * b, v - b - 0.51 * a)],
                closed=True,
                fc=c,
                lw=0,
                zorder=z,
                clip_on=False,
            )
        )

    def mark(self, x, y, kind="o", c=E, ms=5.2, ec=W, lw=0.7, z=6):
        self.ax.plot(x, y, marker=kind, ls="none", ms=ms, mfc=c, mec=ec, mew=lw, zorder=z, clip_on=False)

    def curve(self, x, y, c, lw=1.6, kind=None, ms=5, open_=False, ds=None, z=4):
        self.path(list(zip(x, y)), c, lw, ds, z)
        if kind:
            self.mark(x, y, kind, W if open_ else c, ms, c if open_ else W, 1 if open_ else 0.62, z + 1)

    def key(self, x, y, c, label, sz=8.25, kind=None, open_=False, b=400):
        if kind:
            self.mark(x + 4.2, y, kind, W if open_ else c, 5.2, c if open_ else W, 1)
        else:
            self.box(x, y - 2.7, 8.4, 5.4, c)
        self.left(x + 12, y, label, sz, K, b)

    def ramp(self, x, y, w, h, fn, vert=False):
        n = 160
        for i in range(n):
            a, u = i / n, min(1, (i + 1.35) / n)
            if vert:
                self.box(x, y + h * (1 - u), w, h * (u - a), fn(i / (n - 1)))
            else:
                self.box(x + w * a, y, w * (u - a), h, fn(i / (n - 1)))

    def ygrid(self, x, r, Y, ticks=TICKS, fmt=str, size=8):
        for v in ticks:
            self.rule(x, r, Y(v), L if v == 0 else GRID, 0.6 if v == 0 else 0.48, z=1.4)
            self.right(x - 4, Y(v), fmt(v), size, S)

    def xgrid(self, X, top, bot, ticks=TICKS, fmt=str, size=8):
        for v in ticks:
            self.line(X(v), top, X(v), bot, L if v == 0 else GRID, 0.55, z=1.4)
            self.t(X(v), bot + 8, fmt(v), size, S)

    def check_alignment(self, rows, cols):
        """All panels in a row share vertical bounds, and conversely for columns."""
        for groups, dims in ((rows, (1, 3)), (cols, (0, 2))):
            for group in groups:
                bounds = [self.panels[k].get_position().extents[list(dims)] for k in group]
                if not np.allclose(bounds, bounds[0], rtol=0, atol=1e-9):
                    raise ValueError(f"Misaligned panels {group}")

    def save(self, stem, out, *, extras=False, dpi=600):
        """Export vector PDFs directly. Optional editable and outlined SVGs share the canvas."""
        self.fig.canvas.draw()
        self.fig.savefig(out / (stem + ".pdf"), metadata={"CreationDate": None})
        if extras:
            for folder in ("SVG", "PNG", "SVG_outlined"):
                (out / folder).mkdir(exist_ok=True)
            svg = out / "SVG" / (stem + ".svg")
            self.fig.savefig(svg, metadata={"Date": None})
            embed_fonts(svg, self.letters)
            with mpl.rc_context({"svg.fonttype": "path"}):
                outline = out / "SVG_outlined" / (stem + ".svg")
                self.fig.savefig(outline, metadata={"Date": None})
                outline.write_text(svg_source(outline), encoding="utf8")
            self.fig.savefig(out / "PNG" / (stem + ".png"), dpi=dpi)
        self.fig.clear()

    def stroke(self, points, c=S, lw=1.1, ds=None, z=4):
        """Cubic Bezier used for conceptual links only, never for observations."""
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path as MPath

        obj = PathPatch(
            MPath(points, [MPath.MOVETO] + [MPath.CURVE4] * (len(points) - 1)),
            facecolor="none",
            edgecolor=c,
            lw=lw,
            capstyle="round",
            joinstyle="round",
            linestyle=(0, ds) if ds else "-",
            zorder=z,
            clip_on=False,
        )
        self.ax.add_patch(obj)

    def label(self, x, y, s, c=S, ha="left"):
        self.t(x, y, s, 7.25, c, 600, ha)

    def symbols(self, x, y, items, size=7.75, gap=14):
        for label, c, m in items:
            if m == "line":
                self.rule(x, x + 11, y, c, 1.5)
            elif m == "dash":
                self.rule(x, x + 11, y, c, 1.15, ds=DASH)
            elif m == "bar":
                self.box(x, y - 2.5, 10, 5, c)
            else:
                self.mark(
                    x + 4,
                    y,
                    m[-1],
                    W if m.startswith("open") else c,
                    4.75,
                    c if m.startswith("open") else W,
                    0.9 if m.startswith("open") else 0.45,
                )
            x += 14 if m in ("line", "dash", "bar") else 10
            self.left(x, y, label, size, K)
            x += txtwidth(label, size) + gap
        return x - gap

    def dots(self, x, y, count, n, ncol, col, pitch=3.8, r=1.3):
        for j in range(n):
            self.circle(x + (j % ncol) * pitch, y + (j // ncol) * pitch, r, col if j < count else GRID)

    def cross(self, x, y, c=A, r=3, lw=1.4):
        for sign in (-1, 1):
            self.line(x - r, y - sign * r, x + r, y + sign * r, c, lw, z=7)

    def label_line(self, x, r, y, label, c=K, sz=8):
        self.t((x + r) / 2, y, label, sz, c, 600)
        gap = txtwidth(label, sz, 600) * 0.5 + 4
        if gap < (r - x) / 2 - 2:
            self.rule(x, (x + r) / 2 - gap, y, L, 0.6)
            self.rule((x + r) / 2 + gap, r, y, L, 0.6)

    def axis(
        self,
        x,
        r,
        t,
        b,
        xspan,
        yspan,
        xt,
        yt,
        xf=None,
        yf=None,
        fs=8.1,
        grid=True,
        showx=True,
        showy=True,
    ):
        X, Y = scale(x, r, *xspan), scale(b, t, *yspan)
        self.line(x, t, x, b, K, 0.54, z=2)
        self.rule(x, r, b, K, 0.54, z=2)
        for v in xt:
            self.line(X(v), b, X(v), b + 2.3, K, 0.5)
            if showx:
                self.t(X(v), b + 8, (xf or str)(v), fs, K)
        for v in yt:
            if grid and Y(v) < b - 1:
                self.rule(x, r, Y(v), GRID, 0.42, z=1)
            self.rule(x - 2.3, x, Y(v), K, 0.5)
            if showy:
                self.right(x - 4.25, Y(v), (yf or str)(v), fs, K)
        return X, Y

    def legend(self, x, y, items, sz=8.4, space=12):
        for label, c, mark, dash in items:
            if dash != False:
                self.rule(x, x + 14, y, c, 1.12, ds=dash)
            if mark:
                hollow = mark.startswith("open")
                self.mark(
                    x + 7,
                    y,
                    mark[-1],
                    W if hollow else c,
                    4.35,
                    c if hollow else W,
                    0.87 if hollow else 0.4,
                )
            self.left(x + 17, y, label, sz, K)
            x += 17 + txtwidth(label, sz) + space
        return x - space

    def vertical(self, x, y, s, sz=8.6):
        self.t(x, y, s, sz, K, 400, rot=90)


def num(v, d=1):
    return f"{v:.{d}f}".removesuffix(".0").replace("-", "−")
