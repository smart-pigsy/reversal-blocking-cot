"""Data panels. All coordinates are in points on the original manuscript canvases."""

import numpy as np

from .measurements import curves, local, matrix, orders, probes, swaps
from .studio import (
    AD,
    AT,
    DASH,
    ED,
    EM,
    GRID,
    ICE,
    TICKS,
    A,
    E,
    K,
    L,
    M,
    O,
    P,
    Page,
    S,
    V,
    W,
    cmap,
    contrast,
    mix,
    num,
    scale,
)


def figure02():
    d = orders.load_fig2_data()
    p = Page(203)
    p.head(4, 8, "a", f"Matched trajectories (n = {d.n} per order)")
    p.head(291, 8, "b", f"Arithmetic first at L17 (n = {d.probes})")
    p.vertical(7, 63, "Raw accuracy (%)")
    for j, (name, u, v, cs) in enumerate(
        [
            ("Mod 23", "V4_L_to_A", "V4_A_to_L", (E, A)),
            ("No modulus", "V6_L_to_A", "V6_A_to_L", (E, A)),
            ("Controls", "V4_L_to_L", "V4_A_to_A", (V, O)),
        ]
    ):
        x = 31 + 85 * j
        r = x + 74
        p.panel("ijk"[j], x, 31, r, 96)
        p.t((x + r) / 2, 22, name, 8.75, K, 600)
        X, Y = p.axis(x, r, 31, 96, (0.35, 10.6), (-4, 105), (1, 3, 5, 10), TICKS, fs=7.85, showy=not j)
        p.rule(x, r, Y(d.chance), S, 0.72, ds=(2.4, 1.9), z=2)
        for k, key in enumerate([u, v]):
            vals = d.curves[key]
            kinds = ("s", "^") if j == 2 else ("o", "D")
            p.curve(
                X([1, 3, 5, 10]),
                Y(vals),
                cs[k],
                1.23,
                kinds[k],
                4.5,
                k == 1,
                DASH if k else None,
                z=4 + k * 2,
            )
        if j == 1:
            for k, val in enumerate((d.curves[u][-1], d.curves[v][-1])):
                p.right(r - 5, Y(val) + (8.4 if not k else -7.8), f"{val:g}%", 8, cs[k], 600)
    p.page()
    p.t(152, 116, "varloop Core passes", 8.45, K)
    p.legend(
        4,
        129,
        [
            ("Lookup → Add", E, "o", None),
            ("Add → Lookup", A, "openD", DASH),
            ("E → E", V, "s", None),
            ("A → A", O, "open^", DASH),
            ("Chance 12.5%", S, None, DASH),
        ],
        7.65,
        6,
    )
    p.rule(4, 281, 138, K, 0.58)
    p.left(5, 146, "Mod 23", 8.2, K, 600)
    for xx, st in zip([155, 205, 258], ["Lookup first", "Add first", "Δ (pp)"]):
        p.t(xx, 146, st, 8.15, K, 600)
    p.rule(4, 281, 153, L, 0.48)
    for i, (name, (hi, lo)) in enumerate(
        zip(
            ["varloop (p = 10)", "Inkling 2 Mini (p = 3)", "Qwen3.8-27B"],
            [(d.curves["V4_L_to_A"][-1], d.curves["V4_A_to_L"][-1]), *d.pairs],
        )
    ):
        y = 161 + 13 * i
        p.left(5, y, name, 8.45, K)
        for xx, st in zip([169, 219, 270], [f"{hi:.1f}%", f"{lo:.1f}%", f"−{hi - lo:.1f}"]):
            p.right(xx, y, st, 8.55, K)
    p.rule(4, 281, 196, K, 0.58)
    for j, (vals, ticks, label, c) in enumerate(
        [
            (d.cosine, [0.95, 0.97, 0.99, 1], "Cosine similarity", A),
            (d.drift, [0.1, 0.2, 0.3], "‖Δh‖/‖h‖", E),
        ]
    ):
        x = 326
        r = 460
        y = 22 + 83 * j
        bot = y + 66
        p.panel("mn"[j], x, y, r, bot)
        p.vertical(293, (bot + y) / 2, label, 8.25)
        X, Y = p.axis(
            x,
            r,
            y,
            bot,
            (0.7, 9.35),
            (0.947, 1.002) if not j else (0.09, 0.314),
            range(1, 10, 2),
            ticks,
            xf=lambda a: f"{a}→{a + 1}",
            yf=lambda a: f"{a:.2f}",
            fs=7.6,
            showx=j,
        )
        p.curve(X(np.arange(1, 10)), Y(vals), c, 1.32, "o" if not j else "s", 4.55)
        if not j:
            p.rule(x, r, Y(0.99), S, 0.65, ds=DASH, z=2)
            p.right(455, 67, "Cosine > 0.99 after pass 4", 7.8, AD)
        else:
            p.right(457, 132, f"Final update   {vals[-1]:.2f}", 7.95, E)
    p.t(393, 194, "Adjacent Core passes", 8.5, K)
    return p, ["ijk"], ["mn"]


def figure03():
    """Operations are rows and models are columns."""
    _, groups, bands = matrix.load_wall()
    p = Page(370)
    colors = cmap(
        *[
            ((k - 20) / 80, col)
            for k, col in [
                (20, "#FCE8C8"),
                (35, "#F5C7A4"),
                (40, "#E2895D"),
                (60, "#CA5E34"),
                (80, "#B04222"),
                (100, "#8D2A14"),
            ]
        ]
    )

    def symbol(x, y, status, gap=None):
        if status in ("rb", "partial"):
            # Radius and colour both reflect the stored gap in percentage points.
            radius = 2.4 + 0.019 * gap
            fill = colors(float(np.clip((gap - 20) / 80, 0, 1)))
            if status == "partial":
                p.circle(x, y, radius, fill, A, 0.48)
                p.circle(x, y, 1.48, W, z=6)
            else:
                p.circle(x, y, radius, fill)
        elif status == "pass":
            p.mark(x, y, "D", E, 5.8, W, 0.22)
        elif status == "hard":
            p.circle(x, y, 1.53, M)
        elif status == "skipped_hard":
            p.line(x - 2.1, y + 2.5, x + 2.1, y - 2.5, S, 0.86)
        else:
            raise ValueError(f"Unknown cell status {status}")

    p.left(4, 8, "Reversal blocking in 31/31 models", 9.15, K, 600)
    p.right(464, 8, "13 families, 4 looped models, 4B to 2.4T and closed models", 8.45, K)
    p.rule(4, 464, 17, K, 0.63)
    # One shared column centre for the model, parameter count, and observations.
    x0, pitch = 75.4, 12.48
    models = []
    for j, (group, members) in enumerate(groups):
        left = x0 + (len(models) - 0.5) * pitch
        right = left + len(members) * pitch
        p.t((left + right) / 2, 27, f"{matrix.GROUPS[group]} ({len(members)})", 8.55, E, 600)
        p.rule(left + 1.7, right - 1.7, 35, E, 0.88)
        if j:
            p.line(left, 39, left, 310, L, 0.55, z=0.8)
        for m in members:
            x = x0 + len(models) * pitch
            p.left(x, 117, m["label"], 8.35, K, rot=90)
            p.right(x, 123, m["size"], 7.85, S, rot=90)
            models.append(m)
    p.left(4, 113, "Model", 8.85, K, 600)
    p.left(4, 132, "Size", 8.45, K)
    p.rule(4, 464, 152, K, 0.58)
    row = 0
    for j, (band, ops) in enumerate(bands):
        first = 162 + row * 13 + j * 4
        if j:
            p.rule(4, 464, first - 8.5, L, 0.58)
        center = first + (len(ops) - 1) * 6.5
        family = {"everyday": "Everyday", "modular": "Bitwise\n& mod", "hard_mod": "Hard\nmod"}[band]
        p.t(4, center, family, 7.65, K, 600, ha="left")
        for op in ops:
            y = 162 + row * 13 + j * 4
            p.right(64, y, op["short"], 8.15, K, 600)
            for i, m in enumerate(models):
                cell = m["cells"][op["op_id"]]
                symbol(x0 + i * pitch, y, cell["status"], cell["gap_pp"])
            row += 1
    p.rule(4, 464, 310, K, 0.68)

    p.left(4, 323, "Reversal drop (L → op minus op → L, pp)", 8.25, K, 600)
    for j, value in enumerate((20, 40, 60, 80, 100)):
        x = 14 + 32 * j
        symbol(x, 342, "partial" if value < 40 else "rb", value)
        p.t(x, 357, value, 8, K)
    for x, y, status, lab in [
        (179, 328, "partial", "Partial drop (<40 pp)"),
        (179, 351, "pass", "Both orders ≥80%"),
        (317, 328, "hard", "Single op or L → op <80%"),
        (317, 351, "skipped_hard", "Not run (3%, ≤3.3% on ab%733)"),
    ]:
        symbol(x, y, status, 32)
        p.left(x + 9, y, lab, 8.45, K)
    return p, [], []


def figure04():
    var, qwen, dory = orders.load_fig1_data()
    p = Page(183.6)
    p.left(4, 8, "Accuracy (%)", 8.55, K, 600)
    p.rule(4, 464, 16, K, 0.63)
    p.rule(4, 464, 92, L, 0.58)
    p.head(4, 34, "a", "varloop", 8.9)
    p.legend(6, 48, [("12L Core", E, "o", None)], 8.1)
    p.legend(6, 61, [("Qwen3.8-27B", K, None, (1.25, 1.55))], 8.1)
    p.left(23, 71, "64L", 8.1, K)
    p.head(4, 111, "b", "Dory-4B", 8.9)
    p.legend(6, 126, [("40 sublayers", A, "opens", None)], 8.1)
    p.left(5, 83, "Final (%)", 8.1, K, 600)
    p.left(5, 162, "Final (%)", 8.1, K, 600)
    for j in range(2):
        for i in range(6):
            x = 96 + 62.5 * i
            r = x + 54.75
            y = 23 + 79 * j
            b = y + 39
            p.panel("abcdefghijkl"[6 * j + i], x, y, r, b)
            if not j:
                p.t((x + r) / 2, 8, f"{i + 1} hop" + ("s" if i else ""), 8.6, K, 600)
            vals = dory[i] if j else var[i]
            c, m = (A, "s") if j else (E, "o")
            X, Y = p.axis(
                x,
                r,
                y,
                b,
                (0.5, len(vals) + 0.5),
                (0, 108),
                [1, 4, 8] if j else [1, 5, 10],
                [0, 50, 100],
                fs=7.7,
                showy=i == 0,
            )
            if not j:
                p.rule(x, r, Y(qwen[i, 0]), K, 0.92, ds=(1.25, 1.55), z=3)
            p.curve(X(np.arange(1, len(vals) + 1)), Y(vals), c, 1.05, m, 3.35, j == 1)
            mid = (x + r) / 2
            u = mid if j else mid - 13
            p.mark(u - 8, y + 60, m, W if j else c, 3.8, c, 0.85)
            p.t(u + 3.5, y + 60, f"{vals[-1]:.0f}", 8.15, K)
            if not j:
                p.rule(mid + 5, mid + 12, y + 60, K, 0.88, ds=(1.15, 1.45))
                p.t(mid + 21, y + 60, f"{qwen[i, 0]:.0f}", 8.15, K)
    p.page()
    p.t(280, 176, "Core passes p", 8.6, K)
    return p, ["abcdef", "ghijkl"], ["ag", "bh", "ci", "dj", "ek", "fl"]


def figure06():
    data = probes.probe_results()
    badges, _ = swaps.swap_data()
    p = Page(190.8)
    p.legend(
        21,
        8,
        [
            ("Class A (mean of 5)", A, None, None),
            ("lookup_dict", E, None, None),
            ("fsm_2d", EM, None, (4.5, 1.5)),
            ("compare_gt", O, None, (2, 1.65)),
            ("First lookup ≥0.5", K, "openo", False),
        ],
        8.25,
        13,
    )
    p.vertical(6, 95, "RBF probe skill")
    p.t(238, 165, "Normalized layer depth (%)", 8.75, K)
    for i, (model, (depth, vs, idx)) in enumerate(data.items()):
        name, kind = probes.MODELS[model]
        x = 30 + i * 226
        r = x + 202
        cut, hits, n = badges[model]
        p.page()
        p.head(x - 14, 24, "ab"[i], f"{name} ({len(depth)}L, {kind})", 9.1)
        p.t((r + x) / 2, 181, f"L{cut} prefix swap, A pairs both correct   {hits}/{n}", 8.35, K)
        for j in range(2):
            t = 36 + 60 * j
            b = t + 51
            p.panel("abcd"[j * 2 + i], x, t, r, b)
            X, Y = p.axis(
                x,
                r,
                t,
                b,
                (0, 100),
                (-0.2, 1.045),
                TICKS,
                (0, 0.5, 1),
                yf=lambda v: f"{v:.1f}",
                showx=j,
                fs=7.9,
            )
            p.box(X(75), t, r - X(75), b - t, P, z=0.45)
            p.line(X(75), t, X(75), b, M, 0.55, ds=(2.4, 2.4))
            if not j:
                for op in probes.A_OPS:
                    p.curve(X(depth), Y(vs[op]), mix(A, W, 0.48), 0.73)
                mean = np.mean([vs[op] for op in probes.A_OPS], axis=0)
                p.curve(X(depth), Y(mean), A, 1.78)
                p.right(X(75) - 4, t + 9, "Final 25% →", 7.8, S)
            else:
                for op, c, lw, ds in [
                    ("compare_gt", O, 1.2, (2, 1.65)),
                    ("fsm_2d", EM, 1.24, (4.5, 1.5)),
                    ("lookup_dict", E, 1.6, None),
                ]:
                    p.curve(X(depth), Y(vs[op]), c, lw, ds=ds)
                xx, yy = X(depth[idx]), Y(vs["lookup_dict"][idx])
                p.mark(xx, yy, "o", W, 5.5, K, 1.05)
                p.right(xx - 6, yy - 4, f"{depth[idx]:.1f}%", 8.4, K, 600)
    return p, ["ab", "cd"], ["ac", "bd"]


def figure07():
    """Separate swap rates are not complementary. Give both series their own zero."""
    p = Page(342)
    rows = local.load_data()
    xa, ra = 96, 293
    xb, rb = 325, 464
    p.left(4, 9, "varloop (p = 10)", 8.95, K, 600)
    p.left(4, 25, "Operation", 8.7, K)
    p.head(xa, 9, "a", "L18 donor-following rate (%)")
    p.head(xb, 9, "b", "RBF probe skill")
    p.symbols(xa, 25, [("Answer slots (last 2)", E, "bar"), ("Prompt prefix", A, "bar")], 8.5, 17)
    p.t(359, 25, "L17 (Core)", 8.6, K, 600)
    p.t(429, 25, "L23 (Coda)", 8.6, K, 600)
    p.rule(4, 464, 34, K, 0.68)
    for y, title, c in [
        (45, "E   Core-resolved", E),
        (108, "A   Subtype A (Coda rereads the prompt)", AD),
        (192, "A   Subtype B (Core packs operands, Coda resolves the result)", AD),
    ]:
        p.left(4, y, title, 9.1, c, 600)
    levels = [64, 86, 127, 149, 171, 211, 233, 255, 277, 299]
    for row, y in zip(rows, levels):
        p.left(5, y, row["label"], 8.95, K)
    p.panel("a", xa, 53, ra, 310)
    X = scale(xa, ra)
    for t in TICKS:
        for y1, y2 in [(53, 97), (116, 182), (200, 310)]:
            if t == 0:
                p.line(X(t), y1, X(t), y2, K, 0.6, z=1)
            elif t != 100:
                for row, y in zip(rows, levels):
                    if not y1 < y < y2:
                        continue
                    for dy, key in [(-4.35, "last2"), (4.35, "prompt")]:
                        # Leave a gap where the printed value would cross this gridline.
                        if not X(row[key]) + 1 < X(t) < X(row[key]) + 20:
                            p.line(X(t), y + dy - 5.45, X(t), y + dy + 5.45, GRID, 0.47, z=1)
        p.line(X(t), 310, X(t), 313, K, 0.5)
        p.t(X(t), 320, t, 8.15, K)
    p.rule(xa, ra, 310, K, 0.6)
    for row, y in zip(rows, levels):
        for dy, key, c in [(-4.35, "last2", E), (4.35, "prompt", A)]:
            val = row[key]
            if val > 0:
                p.box(X(0), y + dy - 3.65, X(val) - X(0), 7.3, c)
            p.left(X(val) + 3.3, y + dy, num(val), 7.82, E if dy < 0 else AD, 600)
    p.panel("b", xb, 53, rb, 310)
    # Signed raw skill, including the two slightly negative Core readings.
    colormap = cmap((0, AT), (0.05, P), (0.40, ICE), (0.70, EM), (1, ED))
    for row, y in zip(rows, levels):
        for j, key in enumerate(["l17", "l23"]):
            val = row[key]
            fill = colormap((val + 0.05) / 1.05)
            p.box(xb + 70 * j, y - 10.45, 69, 20.9, fill)
            p.t(xb + 70 * j + 34.5, y, f"{val:.3f}".replace("-", "−"), 9.3, contrast(fill), 600)
    p.ramp(350, 316, 95, 5, colormap)
    p.right(346, 318.5, "−0.05", 7.6, K)
    p.left(449, 318.5, "1.0", 7.6, K)
    p.page()
    p.left(4, 335, "* Coarse magnitude and tens are readable at L17.", 8.2, K)
    p.right(464, 335, "† Circular probe within ±1 letter, 85%", 8.2, K)
    return p, ["ab"], []


def figure13():
    vs, n = curves.load_curves()
    p = Page(183.6, 280.8)
    p.legend(6, 7.5, [("Eᵏ → A", E, "o", None), ("A → Eᵏ", A, "openD", DASH)], 8.4, 12)
    p.right(277, 7.5, f"Untuned varloop, 0-shot, n = {n}", 8.35, K)
    p.vertical(6, 86, "Raw accuracy (%)")
    passes = [1, 3, 5, 10]
    for j in range(4):
        k = j + 1
        x = 31 + 128 * (j % 2)
        t = 29 + 65 * (j // 2)
        b = t + 47
        r = x + 115
        p.panel("abcd"[j], x, t, r, b)
        p.t((r + x) / 2, t - 8.7, f"k = {k}", 8.45, K, 600)
        X, Y = p.axis(
            x,
            r,
            t,
            b,
            (0.3, 10.8),
            (-6, 106),
            passes,
            [0, 50, 100],
            fs=7.7,
            showx=j > 1,
            showy=j % 2 == 0,
            grid=False,
        )
        p.rule(x, r, Y(50), GRID, 0.42, z=1)
        for arm, c, m in [("EA", E, "o"), ("AE", A, "D")]:
            p.curve(
                X(passes),
                Y(vs[arm][k]),
                c,
                1.21,
                m,
                4.25 if arm == "EA" else 3.85,
                arm == "AE",
                DASH if arm == "AE" else None,
            )
        if k == 2:
            for i in (2, 3):
                v = vs["EA"][k][i]
                p.t(X(passes[i]) - i * 1.45, Y(v) - 7.25, f"{v:.0f}%", 7.9, E, 600)
        if j > 1:
            for v in passes:
                p.t(X(v), b + 18, f"{12 + 12 * v}L", 7.4, K)
    p.page()
    rev = np.array(list(vs["AE"].values()))
    p.left(6, 175, "Core passes p and effective depth", 8.35, K)
    p.right(277, 175, f"A → Eᵏ across all k, {rev.min():.0f}–{rev.max():.0f}%", 8.2, AD)
    return p, ["ab", "cd"], ["ac", "bd"]
