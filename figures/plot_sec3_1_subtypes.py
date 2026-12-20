"""Paper 1 §3.1. Two Core–Coda pathways and a boundary case.

Uses paper_svg.py in this directory. All objects, including the glyphs for the
three circuits and the answer slots, are editable SVG elements.
"""
from __future__ import annotations

from paths import OUTPUT
from xml.etree import ElementTree as ET

import paper_palette as pal
from paper_svg import (
    BLUE, COMPACT, GRAY, INK, RED, SLATE, UNITS_PER_IN, WHITE, box, dot,
    export_figure, group, label, line, loop_icon, node, right_arrow, tip,
)


OUT = OUTPUT
STEM = OUT / "fig_sec3_1_subtypes"
# Preserve the native icon coordinates while printing at 468 points.
W, H = 1360, 414
SCALE = 6.5 * UNITS_PER_IN / W
TITLE_SIZE, BODY_SIZE = 27.5, 22.5
CARD_WIDTH, GAP, MARGIN = 436, 18, 8
ORANGE, OCHRE = pal.GOLD, pal.GOLD_EDGE
MUTED = pal.GRAY
# Supplied Caesar ring diagnostic (also annotated on the original §3.1 plot).
# This is within-one accuracy, a separate measure from the E04 RBF skill.
RING_WITHIN_ONE = 85
PROMPT, CORE, SLOT, CODA = 55, 151, 253, 371
TRACK = 239


def card(name, index, section, title, examples, color):
    g = ET.Element("g", id=name)
    box(g, 9, 6, 57, 40, BLUE, 2)
    label(g, 37.5, 35, f"({index})", TITLE_SIZE, WHITE, bold=True, family=COMPACT)
    label(g, 78, 35, section, TITLE_SIZE, color, bold=True, anchor="start", family=COMPACT)
    label(g, 12, 78, title, 29, INK, bold=True, anchor="start", family=COMPACT)
    label(g, 12, 110, examples, 24, SLATE, anchor="start")
    tint, edge = (pal.STAGE_A, pal.PEACH) if index == "a" else (pal.STAGE_E, pal.ICE)
    box(g, 3, 128, CARD_WIDTH-6, 215, tint, 2, stroke=edge, stroke_width=1.4)
    if index != "c":
        line(g, f"M{CARD_WIDTH+9},8 V397", pal.LINE, 1.35)
    return g


def prompt(parent, accent):
    """Folded prompt page. The highlighted line denotes the relevant input."""
    g = node(parent, "g", transform=f"translate({PROMPT} {TRACK})")
    active = accent == RED
    if active:
        box(g, -32, -31, 64, 62, pal.PEACH, 4, stroke=RED, stroke_width=2.1)
    node(g, "path", d="M-17,-27 H7 L22,-12 V22 Q22,27 17,27 H-17 Q-22,27 -22,22 "
         "V-22 Q-22,-27 -17,-27 Z", fill=WHITE, stroke=accent if active else SLATE, stroke_width=2)
    node(g, "path", d="M7,-26 V-12 H21 Z", fill=pal.LINE)
    line(g, "M7,-26 V-12 H21", SLATE, 1.8)
    line(g, "M-13,-13 H-2 M-13,-4 H12 M-13,15 H5", SLATE, 2.5)
    line(g, "M-13,5 H13", accent, 4)
    label(g, 0, 61, "Prompt", BODY_SIZE, RED if active else SLATE, bold=True, family=COMPACT)


def dial(parent):
    """Continuous angle in the Core, with a soft angular sector."""
    dot(parent, 0, 0, 22, "none", stroke=BLUE, stroke_width=2.1)
    node(parent, "path", d="M0,0 L1.66,-18.93 A19,19 0 0 1 18.71,-3.3 Z", fill=pal.GOLD_TINT)
    for angle in range(0, 360, 30):
        line(parent, "M0,-19.4 V-17", BLUE, 1.65, transform=f"rotate({angle})")
    line(parent, "M0,0 L12,-13.6", ORANGE, 3.5)
    dot(parent, 0, 0, 3.5, BLUE)


def core(parent, mode):
    g = node(parent, "g", transform=f"translate({CORE} {TRACK})")
    if mode == "reread":
        box(g, -32, -31, 64, 62, WHITE, 4, stroke=MUTED,
            stroke_dasharray="5 4", stroke_width=1.8)
        loop_icon(g, 0, 0, 18, MUTED, idle=True)
    else:
        box(g, -32, -31, 64, 62, WHITE, 4, stroke=BLUE, stroke_width=2)
        if mode == "pack":
            loop_icon(g, 0, 0, 18.5, BLUE)
        else:
            dial(g)
    label(g, 0, 61, "Core", BODY_SIZE, GRAY if mode == "reread" else BLUE, bold=True, family=COMPACT)
    label(g, 0, 89, "12L × $N$", 21.5, SLATE)


def slot(parent, mode):
    """An empty, operand-carrying or angle-carrying answer slot."""
    g = node(parent, "g", transform=f"translate({SLOT} {TRACK})")
    idle = mode == "reread"
    edge = MUTED if idle else BLUE
    fill = WHITE if idle else pal.ICE
    if not idle:
        box(g, -36, -33, 72, 66, pal.ICE, 4, stroke=pal.MID, stroke_width=1.9)
    if idle:
        for x in (-15, 15):
            box(g, x - 12, -20, 24, 28, WHITE, 4, stroke=MUTED,
                stroke_width=1.8, stroke_dasharray="4 3")
    elif mode == "pack":
        for x, name in [(-15, "x"), (15, "y")]:
            box(g, x - 12.5, -29, 25, 33, BLUE, 4)
            label(g, x - 0.7, -8, name, 21, WHITE, font_style="italic")
    else:
        line(g, "M-22,-2 A22,22 0 0 1 22,-2", BLUE, 2.6)
        line(g, "M0,-2 L15,-19", ORANGE, 3.3)
        dot(g, 15, -19, 4, ORANGE, stroke=WHITE, stroke_width=1)
        dot(g, 0, -2, 3.5, BLUE)
    # Leave clearance on both sides of the italic theta in the angle slot.
    lip = 2 if mode == "angle" else 5
    node(g, "path", d=f"M-32,-1 H-13 L-8,{lip} H8 L13,-1 H32 L28,23 Q27,27 23,27 "
         "H-23 Q-27,27 -28,23 Z", fill=fill, stroke=edge, stroke_width=2.3, stroke_linejoin="round")
    if mode == "pack":
        label(g, 0, 21, "≈", 21, BLUE, bold=True)
    elif mode == "angle":
        label(g, -1, 22, "θ", 21, BLUE, font_style="italic")
    else:
        line(g, "M-8,14 H8", MUTED, 2)
    label(g, 0, 61, "Ans. Slot", BODY_SIZE, SLATE if idle else BLUE, bold=True, family=COMPACT)


def coda(parent, mode):
    g = node(parent, "g", transform=f"translate({CODA} {TRACK})")
    box(g, -32, -31, 64, 62, pal.PEACH, 4, stroke=RED, stroke_width=2)
    if mode == "reread":
        dot(g, 0, 0, 20, "none", stroke=pal.BAD, stroke_width=2.6)
        for angle in range(0, 360, 90):
            line(g, "M0,-16 V-14", pal.BAD, 2.1, transform=f"rotate({angle})")
        line(g, "M0,-10 V0 L8,5", pal.BAD, 2.8)
        dot(g, 0, 0, 2.5, pal.BAD)
    elif mode == "pack":
        # A single exact last digit settles out of the MLP. The token is illustrative.
        for y in (-13, 0, 13):
            line(g, f"M-20,{y} L1,0", RED, 1.9)
            dot(g, -20, y, 3.5, BLUE)
        box(g, -2, -15, 25, 30, WHITE, 4)
        label(g, 10.5, 8, "7", 22, RED, bold=True)
    else:
        # White keycap plus impact marks for the discrete output letter.
        box(g, -18, -12, 30, 33, RED, 5)
        box(g, -18, -15, 30, 32, WHITE, 5)
        label(g, -3, 9, "K", 23, RED, bold=True)
        line(g, "M10,-21 L11,-25 M16,-17 L20,-21 M18,-11 L24,-12", pal.BAD, 2.4)
    label(g, 0, 61, "Coda MLP" if mode == "pack" else "Coda", BODY_SIZE, RED, bold=True, family=COMPACT)
    label(g, 0, 89, "6L", 21.5, SLATE)


def track(parent, mode):
    g = group(parent, f"track-{mode}")
    prompt(g, RED if mode == "reread" else BLUE)
    core(g, mode)
    slot(g, mode)
    coda(g, mode)
    right_arrow(g, PROMPT + 36, CORE - 39, TRACK, GRAY if mode == "reread" else BLUE, 2.5, 0.9)
    if mode == "reread":
        for start, end in [(CORE + 39, SLOT - 38), (SLOT + 41, CODA - 39)]:
            line(g, f"M{start},{TRACK} H{end-9}", MUTED, 2.3, "4 5")
            tip(g, end, TRACK, MUTED, scale=0.84)
    else:
        right_arrow(g, CORE + 39, SLOT - 38, TRACK, BLUE, 3)
        right_arrow(g, SLOT + 41, CODA - 39, TRACK, RED, 3)


def write_to_slot(g, color):
    line(g, f"M{CORE},200 Q{CORE},181 {CORE+16},181 H{SLOT-16} Q{SLOT},181 {SLOT},194",
         color, 2.7)
    tip(g, SLOT, 204, color, 90)


def footer(parent, text, color, snap=False):
    g = node(parent, "g", transform="translate(218 376)")
    if snap:
        mark = node(g, "g", transform="translate(-146 0)")
        dot(mark, 0, 0, 8, "none", stroke=color, stroke_width=2)
        dot(mark, 0, 0, 3, color)
        line(mark, "M0,-11 V-8 M0,8 V11 M-11,0 H-8 M8,0 H11", color, 1.8)
    else:
        x = -171 if color == RED else -151
        line(g, f"M{x-10},-4 h20 l-5,-5 M{x+10},4 h-20 l5,5", color, 2.5)
    label(g, 18, 8, text, BODY_SIZE, color, bold=True)


def reread():
    g = card("reread", "a", "Subtype-A", "Coda Rereads Prompt",
             "mod_only_m7 · mul_1digit", RED)
    track(g, "reread")
    line(g, f"M{CODA},200 C{CODA},129 {PROMPT},129 {PROMPT},191", RED, 3.4)
    tip(g, PROMPT, 204, RED, 90, 1.33)
    label(g, 213, 192, "Minimal write", BODY_SIZE, GRAY, bold=True)
    footer(g, "Prompt swaps dominate", RED)
    return g


def pack():
    g = card("pack", "b", "Subtype-B", "Core Packs + Coda Settles",
             "add_2d_carry · mod_add_m23", BLUE)
    track(g, "pack")
    label(g, 126, 162, "Operands + coarse sum", 21, BLUE, bold=True,
          family=COMPACT, letter_spacing=-0.35)
    right_arrow(g, 248, 265, 155, RED, 2, 0.75)
    label(g, 348, 162, "exact ones digit", 21, RED, bold=True,
          family=COMPACT, letter_spacing=-0.35)
    write_to_slot(g, BLUE)
    footer(g, "Slot swaps dominate", BLUE)
    return g


def boundary():
    g = card("boundary", "c", "Subtype-B (Boundary)", "Ring Angle → Discrete Snap",
             "caesar_shift", BLUE)
    track(g, "angle")
    label(g, 218, 162, f"Continuous angle · {RING_WITHIN_ONE}% within ±1", BODY_SIZE, OCHRE, bold=True, family=COMPACT)
    write_to_slot(g, ORANGE)
    footer(g, "Discrete token snap", OCHRE, snap=True)
    return g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    drawing = ET.Element("g", transform=f"scale({SCALE})")
    for i, panel in enumerate([reread(), pack(), boundary()]):
        panel.set("transform", f"translate({MARGIN + i * (CARD_WIDTH + GAP)} 0)")
        drawing.append(panel)
    export_figure(STEM, W * SCALE, H * SCALE, "Two class A pathways and a boundary case",
                  (drawing, 0))
    print(f"Saved {STEM.name}.{{svg,pdf}} to {OUT}")


if __name__ == "__main__":
    main()
