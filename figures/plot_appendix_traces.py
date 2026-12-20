"""Render the E08 example from frozen traces at a print width of 6.5 inches."""
from paths import SUMMARY, OUTPUT
import paper_palette as pal
import json
from xml.etree.ElementTree import Element
from paper_svg import BLUE, RED, TEAL, GRAY, INK, SLATE, box, line, label, export_figure

OUT = OUTPUT / "fig_appendix_traces"
PALETTE = {"E": (BLUE, pal.STAGE_E), "A": (RED, pal.STAGE_A), "T": (pal.GOLD_EDGE, pal.GOLD_TINT)}
MONO = "DejaVu Sans Mono"


def draw():
    task, base, tuned, locked = json.loads((SUMMARY / "trace.json").read_text())
    assert all(d["p"] == 4 and d["Raw"] and int(d["answer"]) == task["gold"]
               for d in (base, tuned, locked))
    val, work = locked["slots"]
    assert val["action"] == "VAL" and work["action"] == "WORK"
    raw = work["raw_work"].splitlines()
    assert raw[1:] == work["admitted_work"].splitlines()
    assert raw == tuned["thought"].splitlines()[:-1]
    assert raw[0] == f"s2 = {task['states'][2]}"
    tiers = task["op_tiers"]
    assert tiers == list("EAETE")
    names = dict(list_index="Index", mod_add_m23="Add mod 23", cond_select="Select",
                 mod_mul_m23="Multiply mod 23", lookup_dict="Lookup")
    panel = Element("g", id="trace")
    for i, (tier, op, value) in enumerate(zip(tiers, task["op_names"], task["states"][1:], strict=True)):
        color, pale = PALETTE[tier]
        x = i * 132
        box(panel, x, 1, 122, 44, pale, 4)
        label(panel, x+61, 17, names[op], 11, INK, bold=True)
        label(panel, x+61, 35, f"{tier}   s{i+1} = {value}", 11.5, color, bold=True)
        if i < 4:
            line(panel, f"M{x+124} 19 l5 4 -5 4", GRAY, 1.5)

    def group(x, y, w, tier, texts):
        color, pale = PALETTE[tier]
        box(panel, x, y, w, 14*len(texts)+4, pale, 2)
        label(panel, x+10, y+13, tier, 10.6, color, bold=True)
        for j, s in enumerate(texts):
            label(panel, x+21, y+13+14*j, s, 10.15, INK, anchor="start", family=MONO)

    columns = [(0, 236, "Base", "Full trace", base),
               (246, 193, "LoRA", "Minimal trace", tuned),
               (449, 201, "LoRA", "Restricted slots", locked)]
    for x, w, title, subtitle, record in columns:
        label(panel, x+2, 69, title, 13.1, INK, anchor="start", bold=True)
        label(panel, x+w-2, 69, subtitle, 11.1, SLATE, anchor="end")
    first = base["thought"].splitlines()
    assert len(first) == 11
    y = 79
    for tier, lines in zip(tiers, (first[:2], first[2:4], first[4:6], first[6:9], first[9:]), strict=True):
        group(0, y, 236, tier, lines)
        y += len(lines)*14+7

    # Align the non-final arithmetic value across all three conditions.
    label(panel, 342.5, 99, "Index omitted", 11, GRAY)
    group(246, 114, 193, tiers[1], raw[:1])
    label(panel, 342.5, 154, "Selection omitted", 11, GRAY)
    group(246, 165, 193, tiers[3], tuned["thought"].splitlines()[1:])

    group(449, 79, 201, tiers[0], [f"s{val['step']} = {val['raw_value']}"])
    label(panel, 451, 115, "Raw WORK begins", 10.8, SLATE, anchor="start")
    group(449, 121, 201, tiers[1], raw[:1])
    label(panel, 643, 134, "reappears", 10.4, RED, bold=True, anchor="end")
    group(449, 139, 201, tiers[3], raw[1:])
    group(449, 218, 201, tiers[3], [f"s{work['step']} = {work['raw_value']}"])
    label(panel, 549, 256, "First WORK line filtered", 10.6, GRAY)
    for x, w, _, _, record in columns:
        line(panel, f"M{x} 271 h{w}", pal.LINE, 1)
        label(panel, x+w/2, 289, "Answer  " + str(record["answer"]), 12, TEAL, bold=True)
    export_figure(OUT, 650, 295, "One program, three traces", (panel, 0))


if __name__ == "__main__":
    draw()
