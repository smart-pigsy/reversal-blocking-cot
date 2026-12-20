"""Section 5, two interventions in varloop and their matched 2-shot results.

An editable SVG in the temporary output directory is the source for the 6.5-inch TrueType PDF.
The PNG is a 220 dpi rendering of that PDF. Requires matplotlib, fontTools,
DejaVu Sans and Poppler. No TeX toolchain or intermediate bitmaps.
"""
from __future__ import annotations

from paths import SUMMARY, OUTPUT
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib as mpl
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path
from fontTools.svgLib.path.shapes import PathBuilder
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D

sys.dont_write_bytecode = True
import paper_palette as pal
from paper_svg import (
    INK, RED, SANS, SLATE, TEAL, UNITS_PER_IN, WHITE,
    box, check_pdf, clock_icon, dot, group, label, line, loop_icon, node,
    right_arrow, tip, write_svg,
)

SOURCE = SUMMARY / "interventions.json"
STEM = OUTPUT / "fig_sec5_interventions"
SVG = STEM.with_suffix(".svg")
PDF = STEM.with_suffix(".pdf")
TITLE = "Interventions in varloop. Coda feedback and a compiled module in the Core"
# Layout is in PDF points, including all font sizes and stroke widths.
# Move the existing results down by exactly 249 pixels at 220 dpi.
# Their geometry relative to the bottom of the PDF is unchanged.
RESULT_OFFSET = 249 * 72 / 220
WIDTH, HEIGHT, COLUMN = 468, 408 + RESULT_OFFSET, 222
X = (4, 242)
MIN_PT, BODY, HEAD = 7.2, 7.5, 9.4
ORANGE, OCHRE = pal.GOLD, pal.GOLD_EDGE
BG_TEAL, BG_RED = pal.STAGE_E, pal.STAGE_A
BASE, GRID = pal.LINE, pal.GRID

STYLES = ("clean_2shot", "assert_2shot")
OPS = (
    ("floordiv_2", "mul_const2", "mod_only_m7", "add_2d_carry", "mod_add_m23",
     "mod_add_m7", "mul_mod_m23"),
    ("add_2d_carry", "mod_add_m23", "bitwise_xor_4b", "add_2d_carry_double",
     "mod_add_m23_double", "mod_add_m7", "mul_mod_m23"),
)
BASELINE, ORACLE = "baseline_p10", "oracle_assert_p10"
CONTROL = ("core_L17_soft_reset", "naive_coda_moe_in_core")
MAIN = ("coda_soft_dyn_reset", "pure_weight_chip_auto_gated")


@dataclass(frozen=True)
class Result:
    op: str
    baseline: float
    control: float | None
    main: float
    oracle: float

    @property
    def gain(self):
        return self.main - self.baseline


@dataclass(frozen=True)
class Protocol:
    prelude: int
    core: int
    passes: int
    coda: int
    layers: int
    entropy: float
    last_read: int
    chip_passes: tuple[int, int]
    n: int

    @property
    def exit_layer(self):
        return self.prelude + self.core - 1


def chip_schedule(results):
    """Infer the shared single-wall and double-wall firing times from every trial."""
    schedules = {1: set(), 2: set()}
    for op in OPS[1]:
        arm = results[op][STYLES[1]][MAIN[1]]
        passes = []
        for wall in arm["walls"]:
            dist = wall["pass_distribution"]
            if len(dist) != 1 or sum(dist.values()) != arm["n"] or wall["triggered"] != arm["n"]:
                raise ValueError(f"No common Auto-Chip firing time for {op}")
            passes.append(int(next(iter(dist))))
        schedules[1 + op.endswith("_double")].add(tuple(passes))
    (single,), (double,) = schedules[1], schedules[2]
    if len(double) != 2 or single != double[:1] or double[0] >= double[1]:
        raise ValueError("Check Auto-Chip chronology")
    return double


def measurements():
    """Read final evaluation arms only. Audit numerators and paired differences."""
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    cfg, results = data["dynamic"], data["results"]
    reference = results[OPS[0][0]][STYLES[0]][BASELINE]
    depth, passes = reference["layer_counts"], data["runtime"]["passes"]
    p = Protocol(depth["prelude"], depth["core"] // passes, passes, depth["final_coda"],
                 cfg["serial_layers"], cfg["coda_entropy_max"], cfg["coda_last_visit"],
                 chip_schedule(results), reference["n"])
    if (p.prelude, p.core, p.passes, p.coda, p.exit_layer, p.n) != (6, 12, 10, 6, 17, 100):
        raise ValueError("Unexpected varloop architecture or evaluation size")
    if (p.layers != p.prelude + passes * p.core + p.coda or p.last_read != passes-1
            or p.chip_passes[1] > cfg["auto_last_visit"]
            or not all(c["bit_identical"] and c["max_abs_diff"] == 0 for c in data["verify_native"])):
        raise ValueError("Check layer budget, visit schedule and native replay")
    columns = []
    for side, style in enumerate(STYLES):
        rows = []
        for i, op in enumerate(OPS[side]):
            arms = results[op][style]
            ctrl, main = CONTROL[side], MAIN[side]
            if (ctrl in arms) != (side == 0 or i < 2):
                raise ValueError(f"Check availability of {op}/{style}/{ctrl}")

            def percent(arm):
                d = arms[arm]
                rate = d["accuracy"]
                if (d["n"] != p.n or d["style"] != style or d["core_passes"] != passes
                        or not 0 <= rate <= 1 or not math.isclose(rate * p.n, d["correct"])):
                    raise ValueError(f"Invalid result for {op}/{style}/{arm}")
                return rate * 100

            row = Result(op, percent(BASELINE), percent(ctrl) if ctrl in arms else None,
                         percent(main), percent(ORACLE))
            pair = data["paired"][f"{op}/{style}/{BASELINE}->{main}"]
            if not (math.isclose(row.gain, pair["delta_pp"], abs_tol=1e-9) and
                    math.isclose(row.gain, 100 * (pair["gains"] - pair["losses"]) / p.n,
                                 abs_tol=1e-9)):
                raise ValueError(f"Invalid matched effect for {op}/{style}")
            d = arms[main]
            if side and (d["executed_layers"], d["inflight_coda_layers"],
                         d["prelude_bridge_layers"], d["extra_moe_calls"]) != (p.layers, 0, 0, 0):
                raise ValueError(f"Check Auto-Chip depth and Coda calls for {op}")
            rows.append(row)
        columns.append(rows)
    return p, columns


def text(g, x, y, s, size=BODY, color=INK, *, bold=False, align="middle", **attrs):
    """Place an editable string on the specified baseline."""
    if size < MIN_PT:
        raise ValueError(f"Type below minimum for {s}")
    return label(g, x, y, s, size, color, anchor=align, bold=bold, **attrs)


def cross(g, x, y, r=2.25):
    line(g, f"M{x-r},{y-r} l{2*r},{2*r} M{x+r},{y-r} l{-2*r},{2*r}", pal.BAD, 1.55)


def oracle(g, x, y):
    node(g, "path", d=f"M{x},{y-3.15} l3.15,3.15 -3.15,3.15 -3.15,-3.15 Z",
         fill=INK, stroke=WHITE, stroke_width=0.35)


def triangle(g, x, y):
    node(g, "path", d=f"M{x},{y-2.65} l2.8,4.8 h-5.6 Z", fill=WHITE,
         stroke=pal.SLATE, stroke_width=0.95, stroke_linejoin="round")


# Shared token positions. The intervention is pinned to the underscore inside
# the assertion, not to the center of the entire multi-token snippet.
SLOT, T2, ANS = 134, 163, 201.5
TOKENS = (9.5, 34, 61, SLOT, T2, ANS)
STEP_X, STEP_W = 0.5, 111
STEP_Y = (111.5, 132.5, 153.5)


def arrow(g, x1, y1, x2, y2, color, width=1.15, head=4.4):
    """A shaft and a filled tip with an exact endpoint in page coordinates."""
    angle = math.atan2(y2-y1, x2-x1)
    overlap = head * 0.82
    end_x, end_y = x2-overlap*math.cos(angle), y2-overlap*math.sin(angle)
    line(g, f"M{x1},{y1} L{end_x},{end_y}", color, width)
    tip(g, x2, y2, color, math.degrees(angle), head/11)


def token_array(g, side):
    g = group(g, f"tokens-{side+1}")
    text(g, 1, 35, "Tokens", 7.4, SLATE, bold=True, align="start")
    right_arrow(g, 36, 70, 32.5, pal.GRAY, 0.85, 0.36)
    for x, name, color in ((SLOT, "replace slot", TEAL), (ANS, "ans slot", SLATE)):
        text(g, x, 35, name, 7.35, color, bold=True)
        tip(g, x, 39.5, color, 90, 0.28)
    for x, width, s in [(0.5, 18, "…"), (22, 24, "T1"), (49, 24, "op"),
                        (148, 30, "T2"), (181, 41, "Ans:")]:
        ans = s == "Ans:"
        box(g, x, 40.5, width, 14.5, pal.GRID if ans else pal.CLOUD, 2.3,
            stroke=pal.GRAY if ans else pal.LINE, stroke_width=0.65)
        text(g, x+width/2, 50.4, s, 7.9, SLATE, bold=ans)
    box(g, 76, 40.5, 69, 14.5, BG_TEAL, 2.3, stroke=TEAL, stroke_width=1.05)
    text(g, 101, 50.35, "assert v==", 7.6, INK)
    box(g, SLOT-6.5, 42.5, 13, 10.5, TEAL, 1.7)
    text(g, SLOT, 49.6, "_", 9.25, WHITE, bold=True)

    # Each intervention updates only the blank slot in the Prelude state.
    for x in TOKENS:
        for y0, y1 in ((55.45, 61.6), (76.4, 82.45)):
            arrow(g, x, y0, x, y1, TEAL if x == SLOT else pal.GRAY,
                  1.35 if x == SLOT else 0.8, 4.1 if x == SLOT else 3.55)


def layers_before(g, side, p):
    g = group(g, f"layers-before-{side+1}")
    box(g, 0, 62, COLUMN, 14, pal.CLOUD, 1.3, stroke=pal.LINE, stroke_width=.55)
    text(g, 7, 71.9, f"Prelude ({p.prelude}L)", 8.2, pal.SLATE, bold=True, align="start")
    box(g, SLOT-11.5, 62, 23, 14, pal.ICE)
    text(g, SLOT, 71.65, "pre", 7.9, TEAL, bold=True)
    box(g, 0, 83, COLUMN, 16, pal.ICE, 1.3, stroke=pal.E_LIGHT, stroke_width=.55)
    loop_icon(g, 9, 91, 4.3, TEAL)
    end = p.chip_passes[0] if side else "t"
    text(g, 18.5, 93.85, f"Core · passes 1–{end}", 8.1, TEAL, bold=True, align="start")
    # The Coda predicts the missing token from the preceding position.
    tap = SLOT if side else SLOT-17
    box(g, tap-11.5, 83, 23, 16, pal.E)
    for i, h in enumerate((5, 8, 3.5, 7, 5.5)):
        box(g, tap-7.4+3.2*i, 91-h/2, 2, h, WHITE, 0.65)
    for x in (T2, ANS):
        line(g, f"M{x},62.4 V75.6", pal.LINE, 0.8)
        line(g, f"M{x},83.4 V98.6", pal.E_LIGHT, 0.8)
        dot(g, x, 69, 1.7, pal.GRAY)
        dot(g, x, 91, 1.7, pal.MID)


def step(g, i, tint, border):
    box(g, STEP_X, STEP_Y[i]-7.4, STEP_W, 14.8, tint, 2.8,
        stroke=border, stroke_width=0.7)


def loopback(g, p):
    g = group(g, "soft-loopback")
    step(g, 0, BG_RED, pal.PEACH)
    text(g, 29, 114.15, f"Coda {p.coda}L", 7.8, RED, bold=True)
    text(g, 82, 114.15, f"H ≤ {p.entropy:g}", 7.8)
    step(g, 1, BG_TEAL, pal.E_LIGHT)
    text(g, 28, 135.1, "Soft embed", 7.45, TEAL, bold=True)
    formula = group(g, "soft-embedding", aria_label="z = sum over i of p_i E_i")
    text(formula, 60, 134.75, "z = ∑", 7.9, align="start")
    for x, char in [(86, "p"), (96, "E")]:
        text(formula, x, 134.75, char, 8.0, font_style="italic", align="start")
    for x in (82, 91.6, 101.7):
        text(formula, x, 136.85, "i", 7.25, font_style="italic", align="start")
    step(g, 2, pal.CLOUD, pal.LINE)
    text(g, 29, 156.25, f"Prelude {p.prelude}L", 7.5, pal.SLATE, bold=True)
    text(g, 82, 156.25, "re-encode", 7.5, SLATE)


def chip(g):
    g = group(g, "pure-weight-chip")
    step(g, 0, BG_TEAL, pal.E_LIGHT)
    text(g, 36, 114.15, "Learned gate", 7.4, TEAL, bold=True)
    text(g, 90, 114.15, "lock slot", 7.4, SLATE)
    step(g, 1, BG_TEAL, pal.E_LIGHT)
    text(g, 56, 135.15, "Read (v, k) + 2-layer ReLU", 7.25, TEAL, bold=True)
    step(g, 2, pal.GOLD_TINT, pal.GOLD)
    text(g, 3, 156.15, "Add Δpre", 7.25, OCHRE, bold=True, align="start")
    text(g, 109, 156.15, "(key encoding)", 7.25, OCHRE, align="end")


def loop_messages(g, side):
    """Show the interrupted Core-to-Core message transfer on its own edge."""
    g = group(g, f"loop-messages-{side+1}")
    x, top, bottom = 213.5, 99, 167
    mid = (top + bottom) / 2
    line(g, f"M{x},{top} V{mid-6.8}", pal.BAD, 1.55)
    line(g, f"M{x},{mid+6.8} V{bottom-4.8}", pal.BAD, 1.4, "3.4 2.6")
    tip(g, x, bottom, pal.BAD, 90, 0.55)
    line(g, f"M{x-4.4},{mid-4.4} l8.8,8.8 M{x+4.4},{mid-4.4} l-8.8,8.8",
         pal.BAD, 2.45)
    text(g, x-9.6, mid+2.65, "clear msg", 7.25, pal.BAD, bold=True, align="end")


def boundary(g, side, p):
    """Only the intervention connects the L17 state to the pre write."""
    g = group(g, f"pass-boundary-{side+1}")
    read_color, write_color = TEAL, ORANGE if side else TEAL
    read, _, write = STEP_Y
    if side:
        chip(g)
    else:
        loopback(g, p)
    for y in STEP_Y[:-1]:
        arrow(g, 56, y+7.8, 56, y+13.1, read_color, 1.05, 3.8)

    tap = SLOT if side else SLOT-17
    line(g, f"M{tap},99 V{read}", read_color, 1.45)
    arrow(g, tap, read, STEP_X+STEP_W+0.7, read, read_color, 1.5, 4.5)
    if side:
        dot(g, tap, read, 3.15, read_color, stroke=WHITE, stroke_width=0.75)
    arrow(g, STEP_X+STEP_W+0.5, write, SLOT-5.5, write, write_color, 1.6, 5)
    arrow(g, SLOT, write+3.8, SLOT, 166.4, write_color, 1.55, 4.8)
    dot(g, SLOT, write, 4.45, write_color)
    if side:
        line(g, f"M{SLOT-2.2},{write} h4.4 M{SLOT},{write-2.2} v4.4", WHITE, 1.3)
    else:
        dot(g, SLOT, write, 1.7, WHITE)
    text(g, 145 if side else 121, read+2.65, f"L{p.exit_layer} state" if side else f"L{p.exit_layer} before blank", 7.5, SLATE, align="start")
    text(g, 145, write+2.65, "pre + Δpre" if side else "Replace pre", 7.85,
         OCHRE if side else TEAL, bold=True, align="start")


def layers_after(g, side, p):
    g = group(g, f"layers-after-{side+1}")
    box(g, 0, 167, COLUMN, 23, pal.ICE, 1.3, stroke=pal.E_LIGHT, stroke_width=.55)
    loop_icon(g, 9, 178.5, 4.3, TEAL)
    start = p.chip_passes[0]+1 if side else "(t+1)"
    text(g, 18.5, 181.25, f"Core · passes {start}–{p.passes}", 7.95, TEAL,
         bold=True, align="start")
    # The two diagonals follow the true x positions of the newly written digit,
    # second lookup and answer slot, in order of increasing layer depth.
    color = OCHRE if side else TEAL
    arrow(g, SLOT, 171.5, T2-3.4, 177.5, color, 1.55, 5.1)
    arrow(g, T2, 178.5, ANS-3.4, 184.9, color, 1.55, 5.1)
    for x, y in ((SLOT, 171.5), (T2, 178.5), (ANS, 185.5)):
        dot(g, x, y, 2.55, color, stroke=WHITE, stroke_width=0.75)
    text(g, T2, 174.2, "T2", 7.25, TEAL, bold=True)
    text(g, ANS, 178.4, "Ans:", 7.3, TEAL, bold=True)

    arrow(g, ANS, 190, ANS, 196, TEAL, 1.25, 4.2)
    box(g, 0, 196.5, COLUMN, 14.5, pal.PEACH, 1.3, stroke=RED, stroke_width=.5)
    clock = group(g, f"clock-{side+1}", transform="translate(9 203.75) scale(0.285)")
    clock_icon(clock, 0, 0, pal.BAD)
    clock[0].set("id", f"coda-clock-{side+1}")
    text(g, 18.5, 206.6, f"Final Coda ({p.coda}L)", 8.1, pal.BAD, bold=True, align="start")
    box(g, ANS-11.5, 196.5, 23, 14.5, pal.BAD)
    line(g, f"M{ANS},196.8 V210.6", pal.PEACH, 1.0)
    dot(g, ANS, 203.75, 2.45, WHITE)
    arrow(g, ANS, 211.4, ANS, 222.6, INK, 1.2, 4.6)
    text(g, ANS, 231.6, "Answer", 7.9, INK, bold=True)


def panel_title(g, y, letter, heading):
    box(g, 0, y-10, 19, 13.5, pal.E, .9)
    text(g, 9.5, y, f"({letter})", 8.7, WHITE, bold=True)
    text(g, 23, y, heading, HEAD, INK, bold=True, align="start")


def mechanism(root, side, p, rows):
    g = group(root, ("a-loopback", "b-auto-chip")[side], transform=f"translate({X[side]} 0)")
    panel_title(g, 10.5, "ab"[side], f"Path {side+1}")
    first, second = p.chip_passes
    schedule = (f"varloop · trigger t ∈ [1, {p.last_read}]",
                f"varloop · single t = {first} · double t = {first}, {second}")[side]
    text(g, COLUMN, 10.15, schedule, 7.5, SLATE, align="end")
    title = ("Coda Feedback Between Passes", "A Compiled Module in the Core")[side]
    text(g, 0, 23.35, title, HEAD, INK, bold=True, align="start")
    token_array(g, side)
    layers_before(g, side, p)
    boundary(g, side, p)
    loop_messages(g, side)
    layers_after(g, side, p)

    if side:
        naive = [r.control for r in rows if r.control is not None]
        cross(g, 3.5, 218.25)
        text(g, 10, 220.8, f"Coda MoE in Core at pass 2 ({min(naive):.0f}–{max(naive):.0f}%)",
             7.25, RED, align="start")
    else:
        triangle(g, 3.5, 218.3)
        text(g, 10, 220.8, f"Read L{p.exit_layer} directly after pass 2",
             7.45, SLATE, align="start")

    box(g, 0, 237.5, COLUMN, 17, BG_TEAL, 5)
    summary = ("Extra Coda + Prelude", "Compiled module")[side]
    budget = (f"· Fixed {p.passes} Core passes", f"· {p.layers} layers · No extra Coda")[side]
    split = (117, 93)[side]
    text(g, split-1.45, 248.55, summary, 7.25, TEAL, bold=True, align="end")
    text(g, split+1.45, 248.55, budget, 7.25, TEAL, align="start")


def legend(g, side, p):
    """Match the two upper-track symbols to their actual plot geometries."""
    y = 201.8
    box(g, 0, y-2.35, 7.3, 4.7, BASE)
    text(g, 9.5, y+2.55, "Baseline", 7.25, align="start")
    if side:
        cross(g, 47.8, y, 2.1)
        text(g, 53, y+2.55, "Coda MoE", 7.25, align="start")
        box(g, 116, y-2.7, 4, 5.4, TEAL)
        box(g, 120, y-2.7, 4, 5.4, ORANGE)
        text(g, 126, y+2.55, f"Module ({p.layers}L)", 7.25, align="start")
    else:
        triangle(g, 50.5, y)
        text(g, 56.6, y+2.55, f"Core-L{p.exit_layer} ctrl", 7.25, align="start")
        box(g, 112, y-2.7, 4.5, 5.4, TEAL)
        box(g, 116.5, y-2.7, 4.5, 5.4, ORANGE)
        text(g, 124, y+2.55, "Coda feedback", 7.25, align="start")
    oracle(g, 194, y)
    text(g, 199, y+2.55, "Oracle", 7.25, align="start")


START, END = 74, 202
# The last two rows have identical centers and axes in both panels.
CENTERS = ((229, 250.5, 272, 293.5, 315, 347, 367),
           (229, 248, 267, 296, 315, 347, 367))


def xpos(rate):
    return START + (END - START) * rate / 100


def draw_result(g, side, row, y):
    """Separate the comparators and the labeled intervention into two tracks."""
    g = group(g, f"p{side+1}-{row.op}")
    highlight = row.op == "mul_mod_m23"
    # The experiment uses mul_mod_m23 for the catalog operator mod_mul_m23.
    names = {"mod_add_m7": "mod_add_2d_m7",
             "mul_const2": "mul_const2 (E*)"}
    name = names.get(row.op, row.op.replace("_double", " ×2"))
    color = ORANGE if row.op in OPS[side][-2:] else pal.E
    if highlight and side:
        box(g, 0, y-9, START-2, 18, pal.GOLD_TINT, 1)
    text(g, START-5, y+2.3, name, 7.45, INK, bold=highlight, align="end")
    upper, lower = y-4.65, y+3.4
    box(g, START, upper-2.2, xpos(row.baseline)-START, 4.4, BASE)
    if row.control is not None:
        (cross if side else triangle)(g, xpos(row.control), upper)
    oracle(g, xpos(row.oracle), upper)
    end = xpos(row.main)
    number = f"{row.main:.0f}%"
    gain_label = highlight and side == 1
    height = 9.2 if gain_label else 6.9
    box(g, START, lower-height/2, end-START, height, color)
    # Interrupt gridlines under the numbers without touching the comparator track.
    box(g, end+1.1, lower-3.6, 37 if gain_label else 23, 7.5, WHITE)
    if gain_label:
        number = f"{row.gain:+.0f} pp"
        text(g, START+(end-START)/2, lower+2.65,
             f"{row.baseline:.0f}% → {row.main:.0f}%", 7.25, INK, bold=True)
    ink = OCHRE if color == ORANGE else color
    text(g, end+2.4, lower+2.65, number, 7.25 if gain_label else 7.65,
         ink, align="start", bold=True)


def results_panel(root, side, p, rows):
    g = group(root, ("c-clean", "d-assert")[side], transform=f"translate({X[side]} 0)")
    panel_title(g, 190, "cd"[side], f"Path {side+1} Results")
    context = ("clean 2-shot", f"assert 2-shot, {p.layers}L")[side]
    text(g, COLUMN, 189.7, f"{context}, n = {p.n}", 7.45, SLATE, align="end")
    legend(g, side, p)
    # Same linear scale in both columns, with interrupted grid at group headings.
    if side:
        headings = [(216, "One A step", TEAL), (282, "Two A steps", TEAL),
                    (334, "Class T", OCHRE)]
        blocks = [(220, 275), (286, 323), (338, 378)]
    else:
        headings = [(216, "Class A and E*", TEAL), (334, "Class T", OCHRE)]
        blocks = [(220, 323), (338, 378)]
    for y, name, color in headings:
        text(g, 0.4, y, name, 7.8, color, align="start", bold=True)
        rule = pal.GOLD if y == 334 else pal.LINE
        line(g, f"M{START},{y-2.8} H{END}", rule, 0.75, "2.3 2.4")
    for t in (0, 25, 50, 75, 100):
        x = xpos(t)
        for y1, y2 in blocks:
            line(g, f"M{x},{y1} V{y2}", GRID if t else pal.GRAY, 0.52 if t else 0.7)
        line(g, f"M{x},378 v2.3", SLATE, 0.65)
        text(g, x, 388.6, str(t), 7.35, SLATE)
    line(g, f"M{START},378 H{END}", SLATE, 0.7)
    text(g, (START+END)/2, 401.8, "Accuracy (%)", 8)
    for row, y in zip(rows, CENTERS[side], strict=True):
        draw_result(g, side, row, y)


def svg_transform(value):
    """The shared paper_svg icons only use translate, scale and rotate."""
    m = Affine2D()
    for cmd, params in reversed(re.findall(r"([a-z]+)\(([^)]+)\)", value)):
        fn = {"translate": m.translate, "scale": m.scale, "rotate": m.rotate_deg}[cmd]
        fn(*map(float, params.replace(",", " ").split()))
    return m


def shape_path(el):
    """Let fontTools expand SVG arcs and rounded corners into vector curves."""
    shape = ET.Element(el.tag, el.attrib)
    shape.attrib.pop("transform", None)
    builder = PathBuilder()
    if not builder.add_path_from_element(shape):
        raise ValueError(f"Unexpected SVG element {el.tag}")
    pen = RecordingPen()
    parse_path(builder.paths[0], pen)
    points, codes = [], []
    ops = {"moveTo": MplPath.MOVETO, "lineTo": MplPath.LINETO,
           "qCurveTo": MplPath.CURVE3, "curveTo": MplPath.CURVE4}
    for op, pts in pen.value:
        if op == "closePath":
            points.append((0, 0))
            codes.append(MplPath.CLOSEPOLY)
        elif op != "endPath":
            points.extend(pts)
            codes.extend([ops[op]] * len(pts))
    return MplPath(points, codes)


def print_svg():
    """Print the native SVG with the Matplotlib PDF backend and embedded Type 42 fonts.

    Keep paths, text and drawing order intact. The SVG uses only the primitives
    from paper_svg, with all type set explicitly in DejaVu Sans.
    """
    rc = {"pdf.fonttype": 42, "pdf.use14corefonts": False, "font.family": SANS,
          "lines.scale_dashes": False, "savefig.bbox": None, "text.usetex": False}
    fig = Figure(figsize=(WIDTH/72, HEIGHT/72), facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    def paint(el, parent):
        tag = el.tag.split("}")[-1]
        transform = svg_transform(el.get("transform", "")) + parent
        # All icons use uniform scaling. Rotation preserves the unit-vector length.
        scale = math.hypot(*transform.get_matrix()[:2, 0])
        if tag in ("g", "svg"):
            for child in el:
                paint(child, transform)
        elif tag == "text":
            x, y = transform.transform((float(el.get("x")), float(el.get("y"))))
            anchor = {"start": "left", "middle": "center", "end": "right"}[el.get("text-anchor")]
            ax.text(x, y, el.text, va="baseline", ha=anchor, size=float(el.get("font-size"))*scale,
                    color=el.get("fill"), family=el.get("font-family"), weight=el.get("font-weight"),
                    style=el.get("font-style", "normal"), zorder=1)
        elif tag != "title":
            dash = el.get("stroke-dasharray")
            style = (0, [float(v)*scale for v in dash.split()]) if dash else "solid"
            ax.add_patch(PathPatch(shape_path(el), transform=transform+ax.transData, zorder=1,
                                   fc=el.get("fill", "none"), ec=el.get("stroke", "none"),
                                   lw=scale*float(el.get("stroke-width", 0)), linestyle=style,
                                   joinstyle=el.get("stroke-linejoin", "miter"),
                                   capstyle=el.get("stroke-linecap", "butt")))

    with mpl.rc_context(rc):
        paint(ET.parse(SVG).getroot(), Affine2D().scale(72/UNITS_PER_IN))
        fig.savefig(PDF, metadata={"Title": TITLE, "CreationDate": None})


def main():
    p, columns = measurements()
    pt = UNITS_PER_IN/72
    canvas = ET.Element("g", id="interventions", transform=f"scale({pt})")
    line(canvas, "M234,3 V254 M234,264 V485 M4,259 H464", pal.LINE, .55)
    for side, rows in enumerate(columns):
        mechanism(canvas, side, p, rows)
    lower = group(canvas, "results", transform=f"translate(0 {RESULT_OFFSET})")
    for side, rows in enumerate(columns):
        results_panel(lower, side, p, rows)
        print(STYLES[side], "baseline / control / intervention / oracle (%)")
        for r in rows:
            ctrl = "—" if r.control is None else f"{r.control:.0f}"
            print(f"{r.op:22s} {r.baseline:3.0f}  {ctrl:>3}  {r.main:3.0f}  {r.oracle:3.0f}")
    write_svg(SVG, WIDTH*pt, HEIGHT*pt, TITLE, (canvas, 0))
    print_svg()
    check_pdf(SVG, PDF)
    pal.preview(PDF)
    print(f"Saved {SVG.name} and {PDF}")


if __name__ == "__main__":
    main()
