"""Full-width architecture comparison and the standalone untuned varloop curves.

Use the same Bézier paths in the editable SVG and the print PDF. All drawing
coordinates are physical points, with the upper-left corner as origin.
"""
from __future__ import annotations

from paths import SUMMARY
import json
import math
from xml.etree import ElementTree as ET

from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as VectorPath
from matplotlib.transforms import Affine2D
import numpy as np

import paper_palette as pal
from sec34_graphics import (BLUE, GRAY, INK, ORANGE, RED, SLATE, STYLE, TEAL,
                            axes, mpl, page, save, text)

SOURCE = SUMMARY / "varloop.json"
PASSES = (1, 3, 5, 10)
HOPS = (1, 2, 3, 4)
PRELUDE, CORE, CODA = 6, 12, 6

FORWARD_COLORS = {1: pal.E_DARK, 2: pal.E, 3: pal.MID, 4: pal.E_LIGHT}
WHITE = pal.WHITE
DARK_BLUE, DARK_RED = pal.E, pal.BAD
SOFT_DEPTH = [(0, pal.CLOUD), (0.56, pal.STAGE_E), (0.66, pal.STAGE_E),
              (0.76, pal.WHITE), (0.86, pal.STAGE_A), (1, pal.STAGE_A)]
Curves = dict[str, dict[int, list[float]]]


def load_curves() -> tuple[Curves, int]:
    """Use Raw as reported for every pass, direction and hop count. No pooling."""
    behavior = json.loads(SOURCE.read_text(encoding="utf-8"))["behavior"]
    sizes = set()
    curves = {order: {k: [] for k in HOPS} for order in ("EA", "AE")}
    for p in PASSES:
        cells = behavior[f"varloop_p{p}"]["cells"]
        for k in HOPS:
            for order, series in curves.items():
                row = cells[f"add_2d_carry/k{k}"][order]
                sizes.add(row["n"])
                raw = row["Raw"]
                if not (row["n"] == 100 and 0 <= raw <= 1 and
                        math.isclose(raw, row["hits"] / row["n"], abs_tol=1e-12)):
                    raise ValueError(f"Inconsistent Raw or denominator at p={p}, k={k}, {order}")
                series[k].append(raw * 100)
    n, = sizes
    return curves, n


def path(ax, d, color, lw=1, fill="none", dash=None, origin=(0, 0), scale=1, z=4):
    """Keep the hand-drawn SVG arcs and quadratic curves as vector paths."""
    pen = RecordingPen()
    parse_path(d, pen)
    codes, vertices = [], []
    kind = {"moveTo": VectorPath.MOVETO, "lineTo": VectorPath.LINETO,
            "curveTo": VectorPath.CURVE4, "qCurveTo": VectorPath.CURVE3}
    for command, points in pen.value:
        if command == "closePath":
            codes.append(VectorPath.CLOSEPOLY)
            vertices.append((0, 0))
        elif command != "endPath":
            codes.extend([kind[command]] * len(points))
            vertices.extend(points)
    transform = Affine2D().scale(scale).translate(*origin) + ax.transData
    ax.add_patch(PathPatch(VectorPath(vertices, codes), transform=transform,
                           facecolor=fill, edgecolor=color, linewidth=lw*scale,
                           linestyle=(0, dash) if dash else "-", joinstyle="round",
                           capstyle="round", zorder=z))


def dot(ax, x, y, r, fill, edge="none", lw=0.8, z=4):
    ax.add_patch(Circle((x, y), r, fc=fill, ec=edge, lw=lw, zorder=z))


def pill(ax, x, y, w, h, fill, radius=3, edge="none", lw=0.55, z=1):
    patch = FancyBboxPatch((x, y), w, h, f"round,pad=0,rounding_size={radius}",
                           ec=edge, fc=fill, lw=lw, zorder=z)
    ax.add_patch(patch)
    return patch


def txt(ax, x, y, s, size=7.8, color=INK, bold=False, ha="center"):
    return text(ax, x, y, s, size, color, bold, ha, zorder=7)


def tip(ax, x, y, color, angle=0, length=4):
    transform = Affine2D().rotate_deg(angle).translate(x, y)+ax.transData
    ax.add_patch(Polygon([(0, 0), (-length, -length*0.51), (-length, length*0.51)],
                         facecolor=color, edgecolor="none", transform=transform, zorder=5))


def arrow(ax, a, b, y, color, dashed=False):
    path(ax, f"M{a} {y} H{b-2.8}", color, 1.12, dash=(2.2, 2.2) if dashed else None)
    tip(ax, b, y, color)


def face(ax, x, y, mood):
    """Original strained and stranded faces plus a raised-brow question face."""
    scale = 0.399
    ink = DARK_RED if mood == "shock" else DARK_BLUE
    def stroke(d, width=2.4, color=ink, fill="none"):
        path(ax, d, color, width, fill, origin=(x, y), scale=scale, z=5)

    if mood == "shock":
        dot(ax, x, y, 25*scale, pal.STAGE_A, pal.BAD, 2.4*scale)
        stroke("M-16,-11 Q-10,-11 -5,-16 M5,-16 Q10,-11 16,-11", 2.3)
        for cx in (-9.5, 9.5):
            dot(ax, x+cx*scale, y-3*scale, 5.7*scale, WHITE, ink, 1.9*scale, 5)
            dot(ax, x+(cx-0.7)*scale, y-3*scale, 1.9*scale, ink, z=6)
        ax.add_patch(Ellipse((x, y+11.5*scale), 10.8*scale, 14.2*scale, fc=ink, zorder=5))
        stroke("M23,-24 Q27,-20 28,-13 M30,-25 Q33,-22 34,-17", 2.4, RED)
        return
    dot(ax, x, y, 25*scale, WHITE, BLUE, 2.4*scale)
    if mood == "strain":
        stroke("M-15,-9 Q-10,-9 -6,-14 M5,-14 Q9,-9 14,-9", 2.3)
        stroke("M-14,-5 L-5,-1 L-14,3 M13,-5 L4,-1 L13,3", 2.9)
        stroke("M-11,12 Q-8,6 -4,10 T3,10 Q6,6 10,12", 2.6)
        stroke("M23,-30 C21,-25 16,-21.5 16,-16.5 A7,7 0 0 0 30,-16.5 "
               "C30,-21.5 25,-25 23,-30 Z", 1.8, WHITE, pal.MID)
        stroke("M19.6,-16.5 Q19.5,-14 22,-13.5", 1.6, WHITE)
    else:
        stroke("M-16,-9 Q-10,-9 -5,-13 M4,-14 Q9,-18 15,-14")
        stroke("M-9,12 Q-3,6 5,10 L10,9", 2.6)
        for cx in (-9, 9):
            dot(ax, x+cx*scale, y-1, 1.13, ink, z=5)
        dot(ax, x+10.7, y-9.8, 5.45, WHITE, pal.E_LIGHT, 0.65, 5)
        txt(ax, x+10.7, y-9.8, "?", 8.35, BLUE, True)


def bulb(ax, x, y):
    """Light bulb with a plus-shaped filament and a short socket."""
    gold = pal.GOLD_EDGE
    def stroke(d, col=gold, lw=0.93, fill="none"):
        path(ax, d, col, lw, fill, origin=(x, y), z=5)

    stroke("M-3,5 C-3.4,2 -7.1,1.3 -7.1,-3 A7.1,7.1 0 0 1 7.1,-3 "
           "C7.1,1.3 3.4,2 3,5 Z", fill=pal.GOLD_TINT)
    stroke("M-3,7 H3 M-1.6,9 H1.6", SLATE, 1.4)
    stroke("M-3.2,-3 H3.2 M0,-6.2 V0.2", INK, 1.4)
    stroke("M0,-12.3 V-15 M-6.6,-9.7 L-8.7,-11.8 M6.6,-9.7 L8.7,-11.8 "
           "M-9.6,-3.5 H-12.1 M9.6,-3.5 H12.1", ORANGE, 1.03)


def checkmark(ax, x, y):
    dot(ax, x, y, 9.6, WHITE, BLUE, .8)
    path(ax, "M-5,0 L-1.4,3.8 L5.5,-3.8", BLUE, 1.65, origin=(x, y), z=5)


def plus(ax, x, y):
    dot(ax, x, y, 8.3, pal.PEACH, RED, .8)
    path(ax, "M-3.8,0 H3.8 M0,-3.8 V3.8", DARK_RED, 1.4, origin=(x, y), z=5)


def core_icon(ax, x, y):
    path(ax, "M-5,-1 A5.2,5.2 0 0 1 3.5,-3.8 M5,1 A5.2,5.2 0 0 1 -3.5,3.8",
         BLUE, 1, origin=(x, y))
    tip(ax, x+5.3, y-1.3, BLUE, 58, 3.2)
    tip(ax, x-5.3, y+1.3, BLUE, 238, 3.2)


def bracket(ax, left, right, y, name, color, size, gap, loop=False):
    mid = (left+right)/2
    path(ax, f"M{left} {y+4} v-4 H{mid-gap} M{mid+gap} {y} H{right} v4", color, .6)
    if loop:
        core_icon(ax, mid-gap+10, y)
    txt(ax, mid+8 if loop else mid, y, name, size, color, True)


def depth_strip(ax, offset, looped):
    y, h = offset+36, 105
    if not looped:
        bracket(ax, 54, 275, y-8, "Early and middle layers", BLUE, 8.8, 54)
        bracket(ax, 281, 384, y-8, "Late layers (~last 25%)", DARK_RED, 8, 46)
        ramp = LinearSegmentedColormap.from_list("late", SOFT_DEPTH, N=512)
        clip = pill(ax, 54, y, 330, h, WHITE, 0, z=0)
        clip.set_gid("soft-depth")
        for i in range(256):
            width = 330/256
            bar = Rectangle((54+width*i, y), width+.25, h, lw=0, fc=ramp(i/255), zorder=1)
            bar.set_gid(f"depth-strip-{i}")
            bar.set_clip_path(clip)
            ax.add_patch(bar)
        path(ax, f"M54 {y+42} H384", pal.LINE, .5, z=2)
        return

    for a, b, bg in [(54, 120, pal.CLOUD), (123, 275, pal.STAGE_E), (281, 384, pal.STAGE_A)]:
        pill(ax, a, y, b-a, h, bg, 0)
        path(ax, f"M{a} {y+42} H{b}", pal.LINE, .5, z=2)
    bracket(ax, 54, 120, y-8, f"Prelude ({PRELUDE}L)", SLATE, 8.1, 27)
    bracket(ax, 123, 275, y-8, f"Core ({CORE}L × p)", BLUE, 8.8, 41, loop=True)
    bracket(ax, 281, 384, y-8, f"Coda ({CODA}L, outside loop)", DARK_RED, 7.8, 47)
    for ya, yb in [(36, 51), (58, 96), (104, 114), (129, 141)]:
        path(ax, f"M278 {offset+ya} V{offset+yb}", RED, 1, z=3)


def forward(ax, offset, looped):
    y = offset+54.5
    if looped:
        for x, name in [(141, "1"), (177, "2"), (247, "k")]:
            dot(ax, x, y, 8.5, BLUE)
            txt(ax, x, y, name, 8.75, WHITE, True)
        for x in (207, 212, 217):
            dot(ax, x, y, 1.12, BLUE)
        for a, b in ((152, 166), (188, 203), (221, 236)):
            arrow(ax, a, b, y, BLUE)
        path(ax, "M247 11 V12 Q247 17 242 17 H146 Q141 17 141 12",
             BLUE, 1.05, origin=(0, y))
        tip(ax, 141, y+10, BLUE, -90, 3.9)
    else:
        dot(ax, 141, y, 8.5, BLUE)
        txt(ax, 141, y, "E", 8.7, WHITE, True)
        txt(ax, 171, y, "Lookup", 8, DARK_BLUE, True)
        arrow(ax, 192, 234, y, BLUE)
        dot(ax, 247, y, 9.6, pal.GOLD, pal.GOLD_EDGE, .8)
        txt(ax, 247, y, "17", 9.3, INK, True)
    arrow(ax, 261, 298, y, TEAL)
    plus(ax, 309, y)
    if looped:
        txt(ax, 348.5, y, "Exact sum", 8.15, DARK_RED, True)
    else:
        txt(ax, 330, y, "Add", 7.9, DARK_RED, True)
        arrow(ax, 342, 354, y, TEAL)
        txt(ax, 367, y, "0", 10, RED, True)
    arrow(ax, 377, 413, y, TEAL)
    checkmark(ax, 427, y)
    if looped:
        txt(ax, 427, y+14.5, "Only E count", 7.25, TEAL, True)
        txt(ax, 427, y+23.2, "scales with passes", 7.25, TEAL, True)
    else:
        txt(ax, 427, y+17, "Direct answer", 7.25, TEAL, True)


def reversed_path(ax, offset, looped):
    y = offset+100
    for x in (141, 177):
        dot(ax, x, y, 8.5, WHITE, pal.GRAY, 0.85)
        txt(ax, x, y, "+?", 8, SLATE, True)
    arrow(ax, 152, 166, y, GRAY, looped)
    arrow(ax, 188, 203, y, GRAY, looped)
    for x in (207, 212, 217):
        dot(ax, x, y, 1.07, GRAY)
    if looped:
        path(ax, "M212,-4 V-8 Q212,-15 205,-15 H147 Q141,-15 141,-12",
             GRAY, 0.96, dash=(2.1, 2.3), origin=(0, y))
        tip(ax, 141, y-9.3, GRAY, 90, 3.65)
    arrow(ax, 221, 234, y, GRAY, looped)
    face(ax, 247, y, "strain" if looped else "question")
    arrow(ax, 262, 294, y, RED)
    bulb(ax, 311, y+1)
    if looped:
        pill(ax, 352-22, y-7.6, 44, 15.2, pal.GOLD_TINT, 1.5, pal.GOLD_EDGE, .7)
        txt(ax, 352, y, "Exact key", 8.15, INK, True)
    else:
        dot(ax, 352, y, 10, pal.GOLD, pal.GOLD_EDGE, .8)
        txt(ax, 352, y, "17!", 10.35, INK, True)
    arrow(ax, 377, 413, y, RED)
    face(ax, 427, y, "shock")
    txt(ax, 427, y+18.7, "Exited loop" if looped else "Too late for E!", 8.2, pal.BAD, True)

    # Dashed attempted return ends at the grey, never-executed lookup.
    tip(ax, 285, y+21, pal.BAD, 180, 4.2)
    path(ax, "M352,12 V15 Q352,21 346,21 H288", pal.BAD, 1.13, dash=(3.1, 2.7), origin=(0, y))
    path(ax, "M271,21 H150", pal.GRAY, 1, dash=(3.1, 2.7), origin=(0, y))
    dot(ax, 141, y+21, 6.55, WHITE, pal.GRAY, 0.8)
    txt(ax, 141, y+21, "E", 7.65, GRAY, True)
    path(ax, "M-4.1,-4.1 L4.1,4.1 M-4.1,4.1 L4.1,-4.1", pal.BAD, 1.75, origin=(278, y+21))
    note = "No return to Core in this pass" if looped else "No backward edge in this pass"
    txt(ax, 207.5, y+33.3, note, 7.75, pal.BAD, True)


def architecture():
    fig, ax = page(468, 294)
    for looped, offset, title, subtitle in [
        (False, 0, "(a) Standard Non-Looped Transformer", "(soft late boundary)"),
        (True, 148.5, "(b) Block-Looped Transformer", "(hard Core–Coda wall)"),
    ]:
        tag, heading = title.split(" ", 1)
        pill(ax, 4, offset+2, 20, 14, pal.E, 1)
        txt(ax, 14, offset+9, tag, 9.5, WHITE, True)
        txt(ax, 29, offset+9, heading, 11.25, INK, True, "left")
        txt(ax, 465, offset+8.4, subtitle, 8.5, SLATE, False, "right")
        depth_strip(ax, offset, looped)
        orders = [
            (54.5, "Forward", "Eᵏ → A" if looped else "E → A", TEAL),
            (100, "Reversed", "A → Eᵏ" if looped else "A → E", RED),
        ]
        for dy, title, order, color in orders:
            y = offset+dy
            txt(ax, 25, y-5, title, 7.95, color, True)
            txt(ax, 25, y+5.5, order, 7.7, color)
            arrow(ax, 49, 67, y, color)
            pill(ax, 69, y-7.2, 36, 14.4, WHITE, 1.5, pal.LINE, 0.65, z=3)
            txt(ax, 87, y, "Input", 7.55, SLATE)
            arrow(ax, 108, 130, y, color)
        forward(ax, offset, looped)
        reversed_path(ax, offset, looped)
    path(ax, "M4 144.5 H464", pal.LINE, .55)
    return fig


def editable_gradient(svg):
    """Use one native SVG gradient in place of the PDF's vector strips."""
    ns = "{http://www.w3.org/2000/svg}"
    ET.register_namespace("", ns[1:-1])
    tree = ET.parse(svg)
    axes_group = tree.find(".//"+ns+"g[@id='axes_1']")
    defs = tree.find(ns+"defs")
    ramp = ET.SubElement(defs, ns+"linearGradient", id="late-layers", x2="100%", y2="0%")
    for pos, color in SOFT_DEPTH:
        ET.SubElement(ramp, ns+"stop", {"offset": f"{100*pos:g}%", "stop-color": color})
    for elem in list(axes_group):
        if elem.get("id", "").startswith("depth-strip-"):
            axes_group.remove(elem)
    depth = axes_group.find(ns+"g[@id='soft-depth']/"+ns+"path")
    depth.set("style", "fill: url(#late-layers)")
    tree.write(svg, encoding="utf-8", xml_declaration=True)


def plot_architecture():
    with mpl.rc_context({**STYLE, "font.family": ["Liberation Sans", "DejaVu Sans"]}):
        save(architecture(), "fig3_hypothesis_arch", "Soft and hard boundaries for serial computation",
             svg_edit=editable_gradient)


def plot_curves():
    curves, n = load_curves()
    with mpl.rc_context(STYLE):
        fig, c = page(280.8, 183.6)
        text(c, 3, 8, "Loop Depth in Untuned varloop", 9.65, INK, True, "left")
        text(c, 277, 8, f"0-shot · n={n}", 7.65, SLATE, ha="right")
        # A low-profile triangle and diamond stay distinct where the k=3
        # and k=4 forward readouts differ by just four percentage points.
        triangle = VectorPath([(0, 0.47), (0.5, -0.30), (-0.5, -0.30), (0, 0.47)])
        diamond = VectorPath([(0, 0.345), (0.5, 0), (0, -0.345), (-0.5, 0), (0, 0.345)])
        shapes = ("s", "o", triangle, diamond)
        colors = [FORWARD_COLORS[k] for k in HOPS]
        shifts = (-11.1, -5.55, 5.55, 11.1)
        for rev, y, name in ((False, 21.5, "Eᵏ → A"), (True, 33.2, "A → Eᵏ")):
            text(c, 5, y, name, 8.65, RED if rev else BLUE, True, "left")
            for j, k in enumerate(HOPS):
                x = 58.5 + 58*j
                color = RED if rev else colors[j]
                c.plot([x-9, x, x+9], [y]*3, color=color, lw=1 if rev else 1.65, markevery=[1],
                       ls=(0, (2.8, 1.9)) if rev else "-", marker=shapes[j],
                       ms=4.65 if rev else 5.65, mfc=WHITE if rev else color,
                       mec=color if rev else WHITE, mew=0.8 if rev else 0.6)
                if not rev:
                    text(c, x+14.5, 27.2, f"k = {k}", 8.05, INK, ha="left")

        ax = axes(fig, 31, 42.5, 277, 146)
        ax.set(xlim=(0.24, 10.93), ylim=(-6, 105))
        ax.set_yticks(range(0, 101, 25))
        ax.set_xticks(PASSES, [f"{p} ({PRELUDE+p*CORE+CODA}L)" for p in PASSES])
        text(c, 6.5, 94.5, "Raw accuracy (%)", 8.15, rotation=90)
        text(c, 154, 174.8, "Core passes p (effective layers)", 8.1)
        low = min(map(min, curves["AE"].values()))
        high = max(map(max, curves["AE"].values()))
        ax.axhspan(low, high, color=pal.STAGE_A, lw=0, zorder=0)
        # All trajectories use the measured coordinates. Offset the hollow
        # symbols in points and connect them to the actual p values at ties.
        for j, k in enumerate(HOPS):
            vals = curves["AE"][k]
            ax.plot(PASSES, vals, color=RED, lw=0.83, ls=(0, (2.9, 1.95)), zorder=2)
            transform = ax.transData + mpl.transforms.ScaledTranslation(
                shifts[j]/72, 0, fig.dpi_scale_trans)
            for p, v in zip(PASSES, vals):
                ax.annotate("", xy=(p, v), xytext=(shifts[j], 0), textcoords="offset points",
                            arrowprops=dict(arrowstyle="-", color=RED, lw=0.58, shrinkA=0, shrinkB=0))
            ax.plot(PASSES, vals, marker=shapes[j], ms=4.1, mfc=WHITE, mec=RED, mew=0.77,
                    ls="none", transform=transform, zorder=4)
            ax.plot(PASSES, curves["EA"][k], color=colors[j], marker=shapes[j],
                    ms=(5.3, 6.3, 4.75, 4.8)[j], mec=WHITE, mew=0.54,
                    lw=(1.58, 2.1, 1.3, 1.3)[j], zorder=5)

        focus = curves["EA"][2]
        peak = int(np.argmax(focus))
        for i in dict.fromkeys([peak, len(PASSES)-1]):
            ax.annotate(f"{focus[i]:g}%", xy=(PASSES[i], focus[i]), xytext=(0, 4.6),
                        textcoords="offset points", ha="center", va="bottom",
                        color=BLUE, fontsize=8.3, fontweight="bold")
        text(ax, 7.6, 35.5, f"A → Eᵏ   {low:g}–{high:g}%", 8.15, RED, True)
        save(fig, "fig_sec3_ek_curves", "Loop depth in untuned varloop", minimum=7.5)


def main():
    plot_architecture()
    plot_curves()


if __name__ == "__main__":
    main()
