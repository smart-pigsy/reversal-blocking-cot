"""Paper diagrams and matched-path examples. All dimensions are in points."""

import numpy as np

from .measurements.teaser import reversal_data, thinking_data
from .studio import (
    AD,
    AT,
    DASH,
    EM,
    ET,
    GD,
    GRID,
    SUN,
    TICKS,
    A,
    E,
    K,
    L,
    M,
    P,
    Page,
    S,
    W,
    cmap,
    scale,
    txtwidth,
)


def _derivation(p, x, y, forward, values):
    v0, v1, v2, wrong = values
    c = E if forward else A
    p.mark(x + 4, y, "o" if forward else "D", c, 6.1)
    p.left(x + 13, y, "Forward" if forward else "Reversed", 9.6, K, 600)
    p.t(x + 66, y, v0, 13, K, 600)
    for u, label in zip([x + 92, x + 149], ["Lookup", "Add"] if forward else ["Add", "Lookup"]):
        p.arrow(u - 17.5, y, u + 17.5, y, K, 0.83, 3.6)
        p.t(u, y - 8.4, label, 8.8, K)
    p.circle(x + 120, y, 9.25, SUN, GD, 0.7)
    p.t(x + 120, y, v1, 11.6, K, 600)
    p.t(x + 178, y, v2 if forward else wrong, 13, c, 700)
    if forward:
        p.path([(x + 192, y), (x + 195, y + 3), (x + 201, y - 4)], E, 1.6)
    else:
        p.cross(x + 196, y, A, 3.3, 1.45)


def figure01():
    badge, values, series = reversal_data()
    budget, rows, silent, pct = thinking_data()
    p = Page(324)
    p.panel("a", 4, 4, 464, 164)
    p.head(4, 8, "a", "Direct answers without CoT", 9.55)
    p.right(464, 8, badge, 8.6, K)
    _derivation(p, 12, 36, True, values)
    _derivation(p, 250, 36, False, values)
    p.t(234, 56, "Matched path for addition modulo 23    4 → 17 → 0", 8.45, K)
    p.rule(4, 464, 67, K, 0.72)
    for x, s in [(5, "Model"), (114, "Operation")]:
        p.left(x, 77, s, 8.9, K, 600)
    p.t(291, 77, "Direct-answer accuracy (%)", 8.9, K, 600)
    p.t(398, 77, "Forward", 8.9, E, 600)
    p.t(444, 77, "Reversed", 8.9, AD, 600)
    p.rule(4, 464, 85, L, 0.6)
    X = scale(217, 365)
    for v in TICKS:
        p.line(X(v), 88, X(v), 149, GRID, 0.5, z=1)
        p.t(X(v), 155, v, 7.85, S)
    for i, r in enumerate(series):
        y = 94 + i * 15.7
        name, grp = r.name.split(" (")
        p.left(5, y, name, 9, K)
        p.left(5 + txtwidth(name, 9) + 3.5, y, "(" + grp, 8.2, K)
        p.left(114, y, r.op, 8.6, K)
        p.rule(X(r.reversed * 100), X(r.forward * 100), y, M, 1.1)
        for rate, x, c, m in [(r.forward, 412, E, "o"), (r.reversed, 457, A, "D")]:
            p.mark(X(rate * 100), y, m, c, 5.7, W, 0.5)
            p.right(x, y, f"{100 * rate:.{r.decimals}f}%", 9.15, K)
    p.rule(4, 464, 164, K, 0.7)
    p.panel("b", 4, 176, 223, 319)
    p.head(4, 181, "b", "One forward pass without intermediate tokens", 9.35)
    for i, (x, label, c) in enumerate([(102, "Lookup → Add", E), (187, "Add → Lookup", A)]):
        p.t(x, 207, label, 9.35, c, 600)
        p.rule(x - 34, x + 34, 215, c, 0.78)
        p.t(x, 234, "Lookup → 17" if not i else "Sum unavailable", 9.2, K)
        p.arrow(x, 243, x, 265, M, 0.85, 3.75)
        p.t(x, 274, "Add → 0" if not i else "Add → 17", 9.2, K)
        if not i:
            p.arrow(x, 283, x, 297, E, 0.86, 3.6)
        p.t(x, 307, "Correct answer" if not i else "Lookup blocked", 9.15, c, 600)
    p.left(4, 234, "Early layers", 8.75, K, 600)
    p.left(4, 274, "Late layers", 8.75, K, 600)
    p.path([(166, 274), (146, 274), (146, 262)], A, 0.95, (2.45, 1.7))
    p.cross(146, 256, A, 3.15, 1.28)
    p.path([(146, 250), (146, 234)], M, 0.8, (2.45, 1.7))
    p.arrow(146, 234, 152, 234, M, 0.8, 3.15)
    p.line(187, 284, 187, 298, A, 0.75, ds=(2, 2))
    p.panel("c", 239, 176, 464, 319)
    p.head(239, 181, "c", "Chain of thought", 9.35)
    p.right(464, 181, f"{budget} tokens per trace", 8.65, K)
    for x in [287, 344]:
        p.arrow(x - 7, 207, x + 7, 207, K, 0.68, 3)
    for x, s in [(260, "Lookup"), (317, "Add"), (374, "Lookup"), (443, "Correct")]:
        p.t(x, 207, s, 8.9, K, 600)
    p.rule(239, 464, 215, K, 0.6)
    for j, (active, hits, n) in enumerate(rows):
        y = 226 + j * 16
        for k, u in enumerate((260, 317, 374)):
            p.t(
                u,
                y,
                "written" if k == active else "hidden",
                9.1,
                (AD if k == 1 else E) if k == active else S,
                600 if k == active else 400,
            )
        p.t(443, y, f"{hits}/{n}", 9.7, K, 600)
    p.rule(239, 464, 253, L, 0.62)
    p.left(239, 266, "Silent lookups", 9.2, K, 600)
    p.right(464, 266, "0 thought tokens", 8.65, K)
    X = scale(288, 413, 0, silent[0][2])
    for v in [0, 24, 48, 72, 96]:
        p.line(X(v), 275, X(v), 299, K if v == 0 else GRID, 0.5)
        p.t(X(v), 306, v, 7.5, K)
    p.rule(288, 413, 299, K, 0.48)
    for j, (passes, hits, n) in enumerate(silent):
        y = 280 + j * 12
        p.left(239, y, f"{passes} pass" + ("es" if passes != 1 else ""), 9, K)
        p.box(288, y - 3.35, 125 * hits / n, 6.7, EM if not j else E)
        p.t(443, y, f"{hits}/{n}", 9.7, K, 600)
    p.left(239, 317, f"Correct out of 96, variable-loop LLM with {pct} tail LoRA", 8.25, K)
    return p, ["bc"], []


def figure05():
    """A depth strip encodes a soft boundary in (a) and discrete modules in (b)."""
    p = Page(294)

    def node(x, y, label, fill, tc=W):
        p.circle(x, y, 9.35, fill)
        p.t(x, y, label, 9.6, tc, 700)

    def go(x, r, y, c=K):
        p.arrow(x, y, r, y, c, 1.55, 4.9)

    for j, top in enumerate((0, 148)):
        p.panel("ab"[j], 4, top + 2, 464, top + 143)
        p.head(4, top + 9, "ab"[j], ["Non-looped Transformer", "Block-looped Transformer"][j], 9.85)
        p.right(463, top + 9, "Core–Coda boundary" if j else "Soft late boundary", 8.8, K)
        x0, edge, x1 = 67, 300, 380
        if not j:
            # Continuous change in *where* operations resolve, not a measured transition curve.
            p.box(x0, top + 37, edge - 29 - x0, 96, ET)
            p.ramp(edge - 29, top + 37, 34, 96, cmap((0, ET), (0.5, P), (1, AT)))
            p.box(edge + 5, top + 37, x1 - edge - 5, 96, AT)
            p.rule(x0, edge - 29, top + 35, E, 3)
            transition = cmap((0, E), (0.48, L), (1, A))
            for i in range(38):
                p.box(edge - 29 + i * 0.88, top + 33.5, 1.65, 3, transition(i / 37))
            p.rule(edge + 5, x1, top + 35, A, 3)
            p.t(175, top + 25, "Early and middle layers", 8.95, E, 600)
            p.t(338, top + 25, "Late layers (~25%)", 8.55, AD, 600)
        else:
            for a, b, name, fc, col in [
                (x0, 135, "Prelude (6L)", P, S),
                (136, edge - 1, "Core (12L × p)", ET, E),
                (edge + 1, x1, "Coda (6L)", AT, A),
            ]:
                p.box(a, top + 37, b - a, 96, fc)
                p.rule(a, b, top + 35, col, 3)
                p.t((a + b) / 2, top + 25, name, 8.95, col if col != A else AD, 600)
            p.line(edge, top + 33.5, edge, top + 114, K, 1.25)
            p.line(edge, top + 126, edge, top + 133, K, 1.25)
        p.t(29, top + 25, "Order", 8.5, K, 600)
        p.t(428, top + 25, "Outcome", 8.5, K, 600)
        p.rule(4, 464, top + 82, W, 2.1, z=3)
        for k, y in enumerate((top + 55, top + 99)):
            p.left(5, y - 6, ["Forward", "Reversed"][k], 8.7, K, 600)
            op = "Eᵏ" if j else "E"
            p.left(5, y + 7, ("A → " + op if k else op + " → A"), 9.55, AD if k else E, 600)
            p.t(94, y, "Input", 8.95, K, 600)
            go(111, 150, y, S)
            if not k:
                if not j:
                    node(163, y, "E", E)
                    p.t(201, y, "Lookup", 9.1, E, 600)
                    go(222, 243, y, E)
                    node(256, y, "17", SUN, K)
                    go(270, 303, y)
                    node(315, y, "A", A)
                    p.t(343, y, "Add", 8.95, AD, 600)
                    go(359, 406, y, AD)
                    p.t(427, y, "0", 13, E, 700)
                    p.t(427, y + 14, "Direct answer", 8.35, K)
                else:
                    for x, t in [(163, "1"), (205, "2"), (265, "k")]:
                        node(x, y, t, E)
                    go(176, 192, y, E)
                    for x in range(225, 249, 8):
                        p.circle(x, y, 1.4, E)
                    p.path([(265, y + 11), (265, y + 20), (163, y + 20)], E, 1.38)
                    p.arrow(163, y + 20, 163, y + 11, E, 1.38, 4)
                    go(278, 303, y)
                    node(315, y, "A", A)
                    p.t(350, y, "Exact sum", 8.65, AD, 600)
                    go(374, 392, y, AD)
                    p.t(428, y, "Direct answer", 9.4, E, 600)
                    p.t(428, y + 13, "k scales with p", 8.4, K)
            else:
                p.t(213, y, "Key unavailable" if j else "Sum unavailable", 9.3, K, 600)
                go(263, 303, y, S)
                node(315, y, "A", A)
                if j:
                    p.t(350, y, "Exact key", 8.85, AD, 600)
                else:
                    go(328, 344, y, AD)
                    node(356, y, "17", SUN, K)
                go(374, 392, y, AD)
                p.t(428, y, "Core exited" if j else "Lookup blocked", 9.25, AD, 600)
                p.t(428, y + 13, "No re-entry" if j else "Key arrives late", 8.4, K)
                p.path([(354, y + 12), (354, y + 21), (307, y + 21)], AD, 1.56, (3, 2))
                p.cross(edge, y + 21, AD, 3.75, 1.9)
                p.arrow(293, y + 21, 260, y + 21, S, 1.46, 4.6, (3, 2))
                p.right(253, y + 21, "No return to Core" if j else "No backward edge to E", 8.5, K, 600)
    return p, [], ["ab"]


def figure08():
    p = Page(142.465)
    p.rule(4, 464, 3, K, 0.64)
    for x, label in zip(
        (45, 122, 182, 266, 357, 427),
        ("Operation", "Prompt", "Core (12L × N)", "Answer slot", "Coda (6L)", "Swap / probe"),
    ):
        p.t(x, 12, label, 8.65, K, 600)
    p.rule(4, 464, 21, K, 0.53)
    for j in range(3):
        y = 40 + 39 * j
        p.panel("abc"[j], 4, y - 17, 464, y + 17)
        p.left(4, y - 9.6, ["(a)  Subtype A", "(b)  Subtype B", "(c)  B, boundary"][j], 8.6, K, 600)
        for q, op in enumerate(
            [("mod_only_m7", "mul_1digit"), ("add_2d_carry", "mod_add_m23"), ("caesar_shift",)][j]
        ):
            p.left(19, y + 1 + q * 10, op, 8.3, K)
        p.t(122, y + 3, "Tokens", 8.6, K)
        p.arrow(138, y + 3, 153, y + 3, K, 0.75, 3.1)
        p.t(182, y + 3, ["Minimal write", "Pack operands", "Encode angle"][j], 8.45, K)
        p.arrow(211, y + 3, 229, y + 3, M if not j else E, 0.85, 3.3, DASH if not j else None)
        p.arrow(303, y + 3, 324, y + 3, M if not j else E, 0.85, 3.3, DASH if not j else None)
        if not j:
            p.t(266, y + 3, "Little signal", 8.35, S)
            p.t(357, y + 3, "Reread prompt", 8.45, AD, 600)
            p.path([(122, y - 4), (122, y - 13), (357, y - 13)], AD, 0.87)
            p.arrow(357, y - 13, 357, y - 4, AD, 0.87, 3.4)
            msg = ("Prompt swaps", "dominate")
        elif j == 1:
            p.t(266, y - 3, "x, y", 9, E, 600)
            p.t(266, y + 9, "Coarse sum", 8.45, K)
            p.t(357, y - 3, "MLP → 7", 9.05, AD, 600)
            p.t(357, y + 9, "Ones digit", 8.45, K)
            msg = ("Slot swaps", "dominate")
        else:
            p.circle(267, y + 1, 11, W, E, 0.85)
            for n in range(26):
                theta = n * 2 * np.pi / 26
                p.circle(267 + 8.7 * np.cos(theta), y + 1 + 8.7 * np.sin(theta), 0.46, K, z=7)
            p.arrow(267, y + 1, 272.5, y - 5.5, GD, 1.06, 2.8, z=8)
            p.t(248, y + 1, "θ", 9.4, K)
            p.t(357, y - 3, "Snap → K", 8.9, AD, 600)
            p.t(357, y + 9, "Discrete token", 8.35, K)
            msg = ("85% within", "±1 letter")
        for q, line in enumerate(msg):
            p.t(427, y - 3 + q * 11, line, 8.4, K, 400)
        p.rule(4, 464, y + 19.5, K if j == 2 else L, 0.6 if j == 2 else 0.48)
    return p, [], ["abc"]
