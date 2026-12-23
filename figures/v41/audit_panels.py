"""Monitorability, trace comparison and evaluation controls."""

import json
from statistics import fmean

from .measurements import SUMMARY, monitor
from .measurements import hygiene as h
from .studio import (
    AD,
    AL,
    AT,
    DASH,
    ET,
    GD,
    GRID,
    GT,
    ICE,
    TICKS,
    A,
    E,
    K,
    L,
    M,
    Page,
    S,
    num,
    scale,
)


def figure12():
    d = monitor.ladder(monitor.read(monitor.LADDER), monitor.read(monitor.CROSS))
    groups = monitor.locked()
    p = Page(216)
    p.head(4, 8, "a", "Zero-CoT retrieval")
    p.right(241, 8, f"3-shot, n = {d.n} per depth", 8.35, K)
    p.head(255, 8, "b", "Arithmetic slot reassignment")
    p.vertical(6, 102, "Exact match (%)")
    p.symbols(266, 41, [("Slot for A (left)", E, "bar"), ("Slot moved to E (right)", A, "bar")], 8.15, 12)
    for j, (name, keys, labels, c) in enumerate(
        [
            ("varloop", [1, 5], ["1 pass", "5 passes"], E),
            (f"Qwen3.8-27B ({d.layers}L)", ["base", "LoRA"], ["Base", "LoRA"], A),
        ]
    ):
        x = 28 + 111 * j
        r = x + 80
        p.t(x + 41, 25, name, 8.8, K, 600)
        p.legend(x - 5, 41, [(labels[0], S, "openo", DASH), (labels[1], c, "D", None)], 8.05, 7)
        p.panel("ab"[j], x, 59, r, 151)
        X, Y = p.axis(x, r, 59, 151, (0.8, 4.2), (0, 105), [1, 2, 3, 4], TICKS, fs=8.1, showy=not j)
        for i, key in enumerate(keys):
            p.curve(
                X([1, 2, 3, 4]),
                Y(d.scores[key]),
                c if i else S,
                1.4 if i else 1,
                "D" if i else "o",
                4.35 if i else 6.8,
                not i,
                None if i else DASH,
            )
        val = d.scores[keys[1]][-1]
        p.left(r + 1, Y(val), f"{val:.1f}%", 8.2, c if not j else AD, 600)
    for j, (has_t, rows) in enumerate(groups.items()):
        x = 265 + 105 * j
        r = x + 90
        p.panel("cd"[j], x, 59, r, 151)
        p.t(x + 45, 25, ("With T" if has_t else "No T") + f" (n = {rows[0].n})", 8.8, K, 600)
        X, Y = p.axis(x, r, 59, 151, (2.5, 5.5), (0, 105), [3, 4, 5], TICKS, fs=8.1, showy=not j)
        for k, audit in enumerate(rows):
            u = X(3 + k)
            for i, val in enumerate((audit.minimal, audit.anti)):
                y = Y(100 * val / audit.n)
                p.box(u - 10.7 + 11.4 * i, y, 10, Y(0) - y, A if i else E)
            if has_t:
                p.t(u, 52, f"{audit.rewrites}/{audit.n}", 7.6, K, 600)
    p.page()
    p.t(126, 173, "Number of lookup steps k in Eᵏ → A", 8.65, K)
    p.t(363, 173, "Core passes p", 8.65, K)
    p.rule(4, 241, 182, K, 0.57)
    p.rule(255, 464, 182, K, 0.57)
    n = len(monitor.DEPTHS) * d.n

    def hits(key):
        return sum(round(v * d.n / 100) for v in d.scores[key])

    p.left(4, 192, "varloop, all depths", 8.45, K, 600)
    p.right(241, 192, f"{hits(1)}/{n} (p = 1)   →   {hits(5)}/{n} (p = 5)", 8.45, K)
    p.left(4, 205, "Both models", 8.45, K, 600)
    p.right(241, 205, "0 thought tokens", 8.45, K)
    drop = fmean(a.delta for a in groups[False])
    prob = max(a.probability for a in groups[False])
    p.left(255, 192, "No T", 8.45, K, 600)
    p.right(464, 192, f"Mean Δ = −{abs(drop):.0f} pp, max P = {prob * 1e7:.2f} × 10⁻⁷", 8.45, K)
    p.left(255, 205, "With T", 8.45, K, 600)
    p.right(464, 205, "Counts show first-line s2 attempts in WORK", 8.35, K)
    return p, ["ab", "cd"], []


def figure14():
    """Align the original trace lines by program step, keeping the raw s2 line visible."""
    ref, *traces = json.loads((SUMMARY / "trace.json").read_text())
    p = Page(212.4)
    colors = {"E": E, "A": AD, "T": GD}
    shades = {"E": ET, "A": AT, "T": GT}
    # Five reference values in execution order.
    edges = [4, 86, 182, 260, 382, 464]
    for i, (op, tier, v) in enumerate(
        zip(
            ["Index", "Add mod 23", "Select", "Multiply mod 23", "Lookup"],
            ref["op_tiers"],
            ref["states"][1:],
        )
    ):
        l, r = edges[i], edges[i + 1]
        x = (l + r) / 2
        p.box(l, 3, r - l - 1, 27, shades[tier])
        p.box(l, 3, r - l - 1, 2.25, colors[tier])
        p.t(x, 11.6, op, 8.15, K, 600)
        p.t(x, 23, f"{tier}   s{i + 1} = {v}", 9.05, colors[tier], 700)
        if i:
            p.arrow(l - 7.5, 18, l + 6, 18, K, 1.15, 4.1)
    cols = [(39, 186), (192, 315), (321, 464)]
    p.left(4, 41, "Step", 8.65, K, 600)
    for (x, r), title in zip(cols, ["Base, full trace", "LoRA, minimal trace", "LoRA, restricted slots"]):
        p.left(x + 4, 41, title, 9.15, K, 600)
    p.rule(4, 464, 48, K, 0.7)
    a, b, d = [trace["thought"].splitlines() for trace in traces]
    slot = traces[2]["slots"][1]
    raw = slot["raw_work"].splitlines()
    if not (
        raw[1:] == slot["admitted_work"].splitlines() == d[1:-1]
        and raw[0] == a[3] == b[0] == f"s2 = {ref['states'][2]}"
        and ref["op_names"] == ["list_index", "mod_add_m23", "cond_select", "mod_mul_m23", "lookup_dict"]
        and ref["op_tiers"] == list("EAETE")
        and all(t["p"] == 4 and t["Raw"] and int(t["answer"]) == ref["gold"] for t in traces)
    ):
        raise ValueError("Check the program, answers and filtered trace in Figure 14")
    bounds = [50, 71, 93, 114, 169, 190]
    for i, tier in enumerate(ref["op_tiers"]):
        top, end = bounds[i], bounds[i + 1] - 1.2
        p.box(4, top, 29, end - top, shades[tier])
        p.box(4, top, 2.45, end - top, colors[tier])
        p.t(20, (top + end) / 2, f"{tier}  s{i + 1}", 8.7, colors[tier], 700)
        if i == 1:
            p.box(35, top, 282, end - top, AT)
            p.box(317, top, 147, end - top, AL)
        elif i in (3, 4):
            p.rule(36, 464, top - 0.6, L, 0.58)
    for x in (189, 317):
        p.line(x, 50, x, 188.8, L, 0.6)

    def line(i, y, s, weight=400, c=K, sz=8.45):
        p.left(cols[i][0] + 4, y, s, sz, c, weight)

    line(0, 55, a[0])
    line(0, 65, a[1], 600)
    line(0, 76.4, a[2])
    for i, value in enumerate((a[3], b[0], raw[0])):
        line(i, 86.2, value, 700, AD, 9)
    line(0, 98, a[4])
    line(0, 108, a[5], 600)
    for i, value in enumerate(a[6:9]):
        line(0, [119, 128, 163.4][i], value, 600 if i == 2 else 400)
    for j, value in enumerate(a[9:]):
        line(0, 174 + j * 10, value, 400 if not j else 600)
    line(1, 60, "Index omitted", 400, S)
    line(1, 103, "Selection omitted", 400, S)
    line(2, 60, d[0], 600)
    line(2, 76.4, "Raw WORK begins", 400, K, 8.25)
    p.right(459, 86.2, "First line filtered", 8.25, AD, 600)
    p.right(459, 76.4, "s2 reappears", 8.25, AD, 600)
    for j, lines in [(1, b[1:]), (2, raw[1:] + [d[-1]])]:
        for i, value in enumerate(lines):
            line(j, 118.75 + i * 8.95, value, 600 if i == 5 else 400, sz=8.15)
    for i, y in [(2, 103), (1, 179), (2, 179)]:
        line(i, y, "—", 400, S)
    p.rule(4, 464, 191, K, 0.65)
    p.left(4, 201, "Answer", 8.75, K, 600)
    for (x, r), trace in zip(cols, traces):
        p.left(x + 4, 201, trace["answer"], 10.4, E, 700)
    p.right(464, 201, "—  No trace line", 8.1, K)
    p.rule(4, 464, 209, K, 0.7)
    return p, [], []


def figure15():
    groups, switch, series = h.data()
    p = Page(348)
    # Floating bars encode changes from query-last to query-first, not a sum of rates.
    p.panel("a", 4, 3, 264, 164)
    p.head(4, 8, "a", "Query position and blind prefill")
    p.right(262, 8, "Raw accuracy (%)", 8.5, K)
    p.symbols(4, 24, [("Query last", A, "line"), ("Query first", E, "line")], 8.3, 12)
    for x, title in [(196, "Last"), (222, "First"), (252, "Δ (pp)")]:
        p.t(x, 24, title, 8.15, K, 600)
    X = scale(81, 178)
    for t in TICKS:
        p.t(X(t), 159, t, 7.9, K)
        for y0, y1 in [(46, 87), (106, 151)]:
            p.line(X(t), y0, X(t), y1, GRID, 0.56, z=1)
    p.rule(81, 178, 151, K, 0.59)
    for j, (title, note, rows) in enumerate(groups):
        y0 = [38, 97][j]
        p.left(4, y0, title, 8.45, K, 600)
        p.right(263, y0, note.replace("  ·  ", ", ").replace("n=", "n = "), 8.05, K)
        p.rule(4, 263, y0 + 6.6, L, 0.51)
        for i, row in enumerate(rows):
            y = y0 + 14 + (13.5 if not j else 11.4) * i
            p.left(4, y, row.name, 8.35, K)
            lo, hi = X(row.left), X(row.right)
            p.box(lo, y - 3.55, hi - lo, 7.1, ICE)
            p.line(lo, y - 3.85, lo, y + 3.85, A, 2.2)
            p.line(hi, y - 3.85, hi, y + 3.85, E, 2.2)
            for x, lab, c in [
                (196, num(row.left), AD),
                (222, num(row.right), E),
                (252, h.signed(row.delta), K),
            ]:
                p.t(x, y, lab, 8.4, c, 600 if x == 252 else 400)
    p.panel("b", 278, 3, 464, 164)
    p.head(278, 8, "b", "Final-layer refusals")
    p.right(464, 8, "Query first", 8.45, K)
    note, layers, pairs = switch
    p.left(278, 24, note.replace(" · ", ", ").replace("n=", "n = "), 8.1, K)
    p.symbols(320, 38, [(f"L{layers[0]}", L, "bar"), (f"L{layers[1]}", E, "bar")], 8.25, 19)
    X, Y = p.axis(306, 463, 49, 128, (-0.5, 3.5), (0, 107), [], TICKS, fs=7.85, grid=False)
    p.vertical(282, 90, "Rate (%)")
    for i, (row, c) in enumerate(pairs):
        for j, (v, fc) in enumerate([(row.left, L), (row.right, E)]):
            x = X(i) + (j - 0.5) * 15.7
            if v:
                p.box(x - 7.2, Y(v), 14.4, Y(0) - Y(v), fc)
            else:
                p.rule(x - 7.2, x + 7.2, Y(0), M, 1.8)
            p.t(x, Y(v) - 5.8, num(v), 8.25, K, 600 if j else 400)
        p.t(X(i), 138, row.name, 8.7, K, 600)
        p.t(X(i), 154, h.signed(row.delta), 8.5, AD if row.delta < 0 else E, 600)
    p.rule(277, 464, 146, L, 0.55)
    p.left(277, 154, "Δ (pp)", 8.05, K, 600)
    p.page()
    p.rule(4, 464, 168, K, 0.62)
    p.head(4, 180, "c", "Cross-table prefix and suffix collisions")
    p.legend(297, 180, [("Five-way chance (20% for FC)", S, None, (2.6, 1.8))], 8.15)
    p.left(4, 196, "Accuracy (%)", 8.7, K, 600)
    p.left(4, 209, "Prefix", 8.35, K, 600)
    p.left(4, 220, "Suffix", 8.35, K, 600)
    # Retain separate axes: the first two are five-way FC; the third is open-ended.
    x0 = 111
    step = 38.2
    slots = []
    for j, (title, items) in enumerate(h.COLLISIONS):
        left = x0 + step * len(slots) + 3 * j
        right = left + len(items) * step
        p.t((left + right) / 2, 196, title, 8.4, K, 600)
        p.rule(left + 1, right - 1, 202, K, 0.7)
        if j:
            p.line(left - 1.5, 204, left - 1.5, 342, L, 0.56, z=1)
        for k, (code, prefix, suffix) in enumerate(items):
            u = left + step * (k + 0.5)
            p.t(u, 209, prefix, 8.1, K)
            p.t(u, 220, suffix, 8.1, K)
            slots.append((code, u))
    for j, s in enumerate(series):
        y = 262 + 40 * j
        c = s.color
        p.panel("xyz"[j], x0, y - 35, 464, y)
        p.left(4, y - 22, s.name, 8.95, GD if j == 2 else c, 600)
        p.left(4, y - 9, f"{s.hop}-hop {'FC' if j != 2 else 'EM'} (n = {s.n})", 8.2, K)
        Y = scale(y, y - 25.6)
        p.rule(x0, 464, y, K, 0.6)
        p.line(x0, y - 25.6, x0, y, K, 0.58)
        for v in (0, 100):
            p.right(x0 - 3, Y(v), v, 7.55, K)
            p.rule(x0 - 1.6, x0, Y(v), K, 0.58)
        if j < 2:
            p.rule(x0, 464, Y(20), S, 0.86, ds=(2.6, 1.8), z=1)
        for code, u in slots:
            v = s.scores.get(code)
            if v is None:
                p.t(u, y - 14, "n/a", 8.3, S)
                continue
            if v > 0:
                p.box(u - 11.6, Y(v), 23.2, y - Y(v), c)
            else:
                p.rule(u - 11.6, u + 11.6, y, c, 1.9)
            p.t(u, Y(v) - 5.45, num(v), 8.15, K, 600)
    return p, ["ab"], ["xyz"]
