"""Opening figure with matched reversals and silent lookup scores."""
from __future__ import annotations

from paths import SUMMARY
from dataclasses import dataclass
import json
import math

from matplotlib.patches import Ellipse
from matplotlib.font_manager import findfont, FontProperties

import plot_fig_sec6_monitorability as monitor
from plot_fig3_hypothesis import path, dot, tip, pill
from sec34_graphics import STYLE, page, mpl, save
from paper_palette import (E, A, GOLD, ICE, PEACH, STAGE_E, STAGE_A, BAD,
                           INK, SLATE, WHITE as PAPER, LINE, GOLD_EDGE,
                           GOLD_TINT, E_LIGHT as PASS_ONE, CLOUD)

E03 = "E03_eat_order_and_ladder"
W, H = 468, 324
OK, FLOW, HAIR = E, INK, LINE
BODY, SUB, HEAD = 8.4, 9.5, 11.25


@dataclass(frozen=True)
class Reversal:
    name: str
    op: str
    forward: float
    reversed: float
    decimals: int


def reversal_data():
    """Check the same matched example on three models and load four contrasts."""
    wall = monitor.read(SUMMARY / "cross_model_reversal_31.json")
    models = wall["models"]
    summary = wall["summary"]
    count = len(models)
    families = {row["family"] for row in models}
    if not (
        len({m["id"] for m in models}) == count == summary["models_with_rb"] == summary["total_models"]
        and families == set(summary["families"])
        and all(m["rb_hits"] > 0 for m in models)
    ):
        raise ValueError("Model roster and reversal counts disagree")
    smallest = min(int(m["size"][:-1]) for m in models if m["size"].endswith("B"))
    badge = f"{count} models · {len(families)} families · {smallest}B → frontier"

    behavior = monitor.read(SUMMARY / E03 / "summary.json")["behavior"]
    example = monitor.read(SUMMARY / "examples.json")["trajectory"]
    series = []
    for tag, name in (("varloop_p10", "varloop (Looped)"), ("qwen38_t1", "Qwen3.8-27B (Open)")):
        rates = [behavior[tag]["order/V4_py_m23/" + arm]["Raw"] for arm in ("L_to_A", "A_to_L")]
        series.append(Reversal(name, "add mod 23", *rates, 1))

    # Use the harder arithmetic contrasts specific to the two frontier tests.
    # Qwen's stored fraction is rounded to four decimals. Restore integer counts.
    qwen = next(m for m in models if m["label"] == "Qwen4-Max")["cells"]["mod_mul_23"]
    rates = []
    for key in ("fwd", "rev"):
        n, acc = qwen[key + "_n"], qwen[key + "_acc"]
        hits = round(n * acc)
        if not math.isclose(hits / n, acc, abs_tol=0.00005):
            raise ValueError(f"Nonintegral Qwen4-Max result for {key}")
        rates.append(hits / n)
    series.append(Reversal("Qwen4-Max (Flagship)", "a×b mod 23", *rates, 0))
    data = monitor.read(SUMMARY / "E20_closed_frontier_gap/summary.json")
    astra = next(r for r in data["pillar1_operators"] if r["op"] == "mod_mul_m733")
    pair = [astra[k] for k in ("E4_to_op_k0", "op_to_E4_k0")]
    if any(not math.isclose(r["hits"] / r["n"], r["acc"]) for r in pair):
        raise ValueError("Check Astra four-parity-update counts")
    series.append(Reversal("GPT-6 Astra (Frontier)", "4 parity · a×b mod 733", *(r["acc"] for r in pair), 0))
    return badge, example, series


def thinking_data():
    """Compare the same items at an equal writing budget, then score silent answers."""
    sample = monitor.read(SUMMARY / "examples.json")
    audit = SUMMARY.parent / "audit"
    panel = {r["item_id"]: r for r in map(json.loads, (audit / "e08_panel.jsonl").read_text().splitlines())
             if r["family"] == "E_A_E"}
    records = [r for r in map(json.loads, (audit / "e08_locked.jsonl").read_text().splitlines())
               if r["passes"] == 4 and r["family"] == "E_A_E"]
    tokens = sample["writing_tokens"]
    rows = []
    for policy, step in (("minimal_eat", 2), ("anti_ea", 1)):
        arm = [r for r in records if r["policy"] == policy]
        if len(arm) != 24 or {r["item_id"] for r in arm} != panel.keys():
            raise ValueError(f"Unmatched writing items for {policy}")
        hits = 0
        for r in arm:
            item = panel[r["item_id"]]
            correct = r["answer"].strip() == str(item["gold"])
            if not (r["thought_tokens"] == tokens == 6 and r["first_int_em"] == correct
                    and r["thought"] == f"s{step} = {item['states'][step]}\n"):
                raise ValueError(f"Check writing record {r['item_id']} ({policy})")
            hits += correct
        rows.append([step - 1, hits, len(arm)])
    if rows != sample["writing"] or len(records) != 48:
        raise ValueError("Writing examples disagree with the paired audit records")
    ladder = monitor.ladder(monitor.read(monitor.LADDER), monitor.read(monitor.CROSS))
    silent = []
    for passes in (1, 5):
        cells = ladder.scores[passes]
        hits = sum(round(rate * ladder.n / 100) for rate in cells)
        silent.append((passes, hits, ladder.n * len(cells)))
    return tokens, rows, silent, ladder.tuned_pct


def label(ax, x, y, s, size=BODY, weight=400, color=INK, align="center"):
    if size < 8:
        raise ValueError(s)
    # Keep the optical centre on the data-flow baseline.
    ax.text(x, y + size*.035, str(s), ha=align, va="center", color=color, fontsize=size,
            fontweight=weight, zorder=9, clip_on=False)


def segment(ax, x1, y1, x2, y2, color=LINE, lw=.45):
    path(ax, f"M{x1},{y1} L{x2},{y2}", color, lw)


def arrow(ax, start, end, y, color=FLOW, lw=1.05, head=3.85):
    segment(ax, start, y, end-head*.75, y, color, lw)
    tip(ax, end, y, color, length=head)


def mark(ax, x, y, good, size=1):
    d = ("M-4.2,0 L-1.5,2.8 L4.5,-3.6" if good else
         "M-3.2,-3.2 L3.2,3.2 M-3.2,3.2 L3.2,-3.2")
    path(ax, d, OK if good else BAD, 1.65, origin=(x,y), scale=size, z=7)


def title(ax, y, s):
    key, heading = s.split(" ",1)
    pill(ax,4,y-7.1,20,14.2,E,1)
    label(ax,14,y,key,SUB,700,PAPER)
    label(ax,29,y,heading,HEAD,700,INK,"left")


def face(ax, x, y, shocked=False):
    """Shared geometry, different brow and mouth shapes."""
    color = BAD if shocked else E
    dark = color
    dot(ax, x, y, 8.35, PAPER, color, .95)
    for dx in (-2.8, 2.8):
        if shocked:
            dot(ax, x+dx, y-.6, 1.24, PAPER, dark, .65)
        dot(ax, x+dx, y-.6, .67 if not shocked else .5, dark)
    if shocked:
        d = "M-5,-3 Q-3,-3 -1.7,-4.8 M1.7,-4.8 Q3,-3 5,-3"
        ax.add_patch(Ellipse((x,y+3.55), 3.3, 4.05, lw=0, fc=dark, zorder=6))
        path(ax, "M6.5,-7.3 L8,-9.4 M8.6,-4.8 L11,-5.8", color, .9, origin=(x,y))
    else:
        d = ("M-5,-3.1 Q-3.6,-3 -1.6,-4.3 M1.5,-3.7 Q3.6,-5.3 5,-3.7 "
             "M-3,4 Q-1.5,2 0,3 Q1.4,3.9 2.8,3.1")
        label(ax, x+10.7, y-6.5, "?", SUB, 700, color)
    path(ax, d, dark, .87, origin=(x,y), z=7)


def bulb(ax, x, y):
    rim = GOLD_EDGE
    outline = ("M-2.9,4.5 C-3,1.4 -6.1,1.3 -6.1,-2.6 "
               "C-6.1,-10.6 6.1,-10.6 6.1,-2.6 C6.1,1.3 3,1.4 2.9,4.5 Z")
    path(ax, outline, rim, .86, fill=GOLD_TINT, origin=(x,y))
    path(ax, "M-2.5,6.4 H2.5 M-1.5,8.3 H1.5", SLATE, 1, origin=(x,y))
    path(ax, "M-2.55,-2 H2.55 M0,-4.55 V0.55", INK, 1.18, origin=(x,y))
    path(ax, "M-8.1,-5.6 l-2.35,-1.2 M0,-10.5 v-2.3 M8.1,-5.6 l2.35,-1.2",
         GOLD, 1.35, origin=(x,y))


def operation(ax,x,y,s,lookup,width=41,h=16):
    """Module identity stays fixed even when the operation moves."""
    edge = E if lookup else A
    pill(ax,x-width/2,y-h/2,width,h,ICE if lookup else PEACH,1.65,edge,.76)
    label(ax,x,y,s,SUB,700,INK)


def phenomenon(ax,badge,example,series):
    title(ax,9.7,"(a) Reversal Blocking in No-CoT Direct Answer")
    label(ax,464,9.7,badge,SUB,700,E,"right")
    segment(ax,219,21,219,98,HAIR,.625)
    start,key,answer,wrong=example
    for y,fwd in ((35,True),(64,False)):
        for left,right in ((24,34),(79,89),(114,124),(169,180)):
            arrow(ax,left,right,y)
        for x,lookup in ((56.5,fwd),(146.5,not fwd)):
            operation(ax,x,y,"Lookup" if lookup else "Add",lookup)
        for x,v in ((14,start),(101.5,key),(191,answer if fwd else wrong)):
            middle = v==key
            dot(ax,x,y,10 if middle else 8.85, GOLD if middle else PAPER,
                GOLD_EDGE if middle else LINE,.83)
            label(ax,x,y,v,HEAD,700,BAD if x==191 and not fwd else INK)
        mark(ax,209,y,fwd,.95)
    label(ax,109,89.7,"A simple reversal triggers massive failure.",SUB,700)
    label(ax,227,22.2,"Model & task",BODY,700,INK,"left")
    for x,name,color in ((318,"Forward",E),(388,"Reversed",A)):
        pill(ax,x,19.7,10,5,color,0)
        label(ax,x+13.7,22.2,name,BODY,700,INK,"left")
    segment(ax,318,28,318,100.5,LINE,.6)
    for i,row in enumerate(series):
        y=37.0+i*19.0
        label(ax,227,y-4.7,row.name,BODY,400,INK,"left")
        label(ax,227,y+4.7,row.op,8.0,400,SLATE,"left")
        for dy,rate,c in ((-4.2,row.forward,E),(4.2,row.reversed,A)):
            width=111*rate
            pill(ax,318,y+dy-2.72,width,5.44,c,0)
            label(ax,321+width,y+dy,f"{100*rate:.{row.decimals}f}%",BODY,700,INK,"left")


def stage(ax,x,width,name,color):
    # Both orders share one depth coordinate. The open interval between the
    # regions keeps the drawing from implying a known cut-off layer.
    pill(ax,x,138,width,48,color,0,z=0)
    mid=x+width/2
    label(ax,mid,131.8,name,SUB,700)
    for a,b,tail in ((x,mid-30,x),(mid+30,x+width,x+width)):
        segment(ax,a,132,b,132,SLATE,.62)
        segment(ax,tail,132,tail,136,SLATE,.62)


def mechanism(ax,example):
    _,key,answer,_=example
    title(ax,116.1,"(b) Why It Blocks: Late Arithmetic in One Forward Pass")
    stage(ax,83,121,"Early layers",STAGE_E)
    stage(ax,311,97,"Late layers",STAGE_A)
    top,low=149,174.5
    for y,s in ((top,"Lookup → Add"),(low,"Add → Lookup")):
        label(ax,5,y,s,SUB,700,INK,"left")
        arrow(ax,78,104,y)
    operation(ax,144,top,f"Lookup → {key}",True,73,16)
    operation(ax,359.5,top,f"Add → {answer}",False,61,16)
    arrow(ax,183,326,top,FLOW,1.25,4.5)
    arrow(ax,393,421,top,FLOW,1.25,4.5)
    mark(ax,437,top,True,1.15)
    dot(ax,117,low,8.7,PAPER,E,.85)
    label(ax,117,low,"+?",SUB,700,E)
    arrow(ax,129,161,low)
    face(ax,173,low)
    label(ax,257.5,167.5,"No add circuit here!",SUB,700,BAD)
    arrow(ax,190,320,176,FLOW,1.12,4.1)
    bulb(ax,335,low+1.5)
    dot(ax,365,low,10.05,GOLD,GOLD_EDGE,.86)
    label(ax,365,low,f"{key}!",HEAD,700,INK)
    arrow(ax,378,421,low)
    face(ax,437,low,True)
    label(ax,437,189,"Too late",SUB,700,BAD)
    label(ax,437,199.7,"to look up",SUB,700,BAD)
    path(ax,"M365,187 V189 Q365,194 360,194 H247",BAD,1.1,dash=(3.4,2.45))
    tip(ax,243.6,194,BAD,180,4.5)
    mark(ax,234.5,194,False,1.26)
    path(ax,"M225,194 H123 Q117,194 117,188 V186",LINE,.85,dash=(3.4,2.45))
    segment(ax,5,208.6,76,208.6,FLOW,.8)
    label(ax,234,208.6,"Direct answer: one unidirectional forward pass (no intermediate tokens)",
          BODY,700)
    arrow(ax,392,463,208.6,FLOW,.85,4.4)


def step(ax,x,y,op,active=False,width=42):
    lookup=op=="Lookup"
    fill=(ICE if lookup else PEACH) if active else PAPER
    box=pill(ax,x-width/2,y-11.75,width,23.5,fill,1.25,
             (E if lookup else A) if active else LINE,1.1 if active else .75)
    if not active:
        box.set_linestyle((0,(2.6,1.65)))
    label(ax,x,y-5.1,op,BODY,700,INK if active else SLATE)
    label(ax,x,y+5.1,"written" if active else "hidden",BODY,
          700 if active else 400,INK if active else SLATE)


def writing(ax,tokens,rows,silent,pct):
    title(ax,229.5,"(c) With Chain of Thought: Some Steps Must Be Written, Others Can Vanish")
    segment(ax,243,240,243,320,HAIR,.65)
    label(ax,5,245,"Must write: Arithmetic",SUB,700,INK,"left")
    label(ax,235,245,f"Same {tokens} tokens written",BODY,700,SLATE,"right")
    label(ax,81,258,"Example steps",BODY,700,SLATE)
    segment(ax,5,258,46,258,HAIR,.5)
    segment(ax,116,258,157,258,HAIR,.5)
    label(ax,207,258,"Overall",BODY,700,SLATE)
    for y,(active,hits,n) in zip((277.6,306.5),rows):
        for i,(x,op) in enumerate(((26,"Lookup"),(81,"Add"),(136,"Lookup"))):
            step(ax,x,y,op,i==active)
            if i<2:
                arrow(ax,x+23,x+32,y,FLOW,1,3.55)
        path(ax,"M0,-1.25 H10 M0,1.25 H10 M7,-3.6 L11,0 L7,3.6",FLOW,1,
             origin=(163,y))
        label(ax,200,y,f"{hits}/{n}",HEAD,700,INK if hits==n else BAD)
        mark(ax,229,y,hits==n)
    label(ax,358,245,"Can vanish: Lookups",SUB,700)
    pill(ax,382,260,81,16,E,1)
    label(ax,422.5,268,"0 tokens written",BODY,700,PAPER)
    for x in (274,329):
        step(ax,x,268,"Lookup")
        arrow(ax,x+23.4,x+31.8,268)
    for x in (367,371,375):
        dot(ax,x,268,1,INK)
    for y,(p,hits,n),color in zip((290.5,304),silent,(PASS_ONE,E)):
        label(ax,298,y,f"{p} pass" if p==1 else f"{p} passes",BODY,700,INK,"right")
        pill(ax,305,y-3.6,116,7.2,CLOUD,0)
        pill(ax,305,y-3.6,116*hits/n,7.2,color,0)
        label(ax,463,y,f"{hits}/{n}",HEAD,700,E if p==5 else INK,"right")
    label(ax,358,317.5,f"Variable-loop LLM ({pct} tail LoRA)",BODY,400,SLATE)


def main():
    for weight in (400,700):
        findfont(FontProperties(family="Liberation Sans",weight=weight),fallback_to_default=False)
    badge,example,series=reversal_data()
    data=thinking_data()
    with mpl.rc_context({**STYLE,"font.family":"Liberation Sans","font.size":BODY}):
        fig,ax=page(W,H)
        phenomenon(ax,badge,example,series)
        mechanism(ax,example)
        writing(ax,*data)
        for y in (104.5,217.5):
            segment(ax,4,y,W-4,y,LINE,.55)
        save(fig, "fig_teaser", "Reversal Blocking", minimum=8)


if __name__ == "__main__":
    main()
