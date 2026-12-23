"""Coda mechanisms and intervention studies, at typeset widths."""

import numpy as np

from .measurements import circuit, interventions, probes, swaps
from .studio import (
    AD,
    AL,
    DASH,
    ED,
    EM,
    GD,
    GRID,
    TICKS,
    A,
    E,
    G,
    K,
    L,
    M,
    P,
    Page,
    S,
    V,
    W,
    cmap,
    contrast,
    num,
    scale,
    txtwidth,
)


def figure09():
    d = circuit.load_fig4_data()
    p = Page(419)
    # Discrete interventions. The experimental unit is a pair at left and a holdout at right.
    p.panel("patch", 31, 36, 226, 115)
    p.head(4, 8, "a", "Dual-slot path patching (60 pairs)")
    p.symbols(45, 24, [("Carry add", A, "bar"), ("Mod 23 add", G, "bar")], 8.55, 19)
    p.vertical(6, 76, "Donor follow (%)")
    X, Y = p.axis(31, 226, 36, 115, (-0.55, 3.55), (0, 119), [], TICKS, fs=8.1, grid=False)
    for i, lab in enumerate(d["comp_labels"]):
        p.t(X(i), 129, lab, 8.55, K, 600 if i == 3 else 400)
        for j, key in enumerate(["patch_carry", "patch_mod23"]):
            v = d[key][i]
            x = X(i) + (j - 0.5) * 21.25
            p.box(x - 8.4, Y(v), 16.8, 115 - Y(v), G if j else A)
            p.t(x, Y(v) - 6.25, num(v), 7.9, K, 600 if i == 3 else 400)
    p.panel("ablate", 264, 36, 462, 115)
    p.left(242, 8, "MoE ablation (100 operand-disjoint holdouts)", 9.45, K, 600)
    p.symbols(
        258, 24, [("Base", E, "bar"), ("−L19-E19", A, "bar"), ("−L19-E38 (control)", L, "bar")], 8.1, 11
    )
    p.vertical(239, 76, "Accuracy (%)")
    X, Y = p.axis(264, 462, 36, 115, (-0.5, 2.5), (0, 119), [], TICKS, fs=8.1, grid=False)
    for i, lab in enumerate(d["exp_labels"]):
        for j, (key, c, tc) in enumerate([("exp_base", E, W), ("exp_e19", A, W), ("exp_ctrl", L, K)]):
            v = d[key][i]
            x = X(i) + (j - 1) * 19.6
            p.box(x - 8.4, Y(v), 16.8, 115 - Y(v), c)
            p.t(x, Y(v) + 7.5, num(v), 7.8, tc, 600)
        drop = d["exp_drop"][i]
        p.t(
            X(i),
            Y(d["exp_base"][i]) - 6.2,
            ("−" if drop else "") + num(drop) + " pp",
            8.35,
            AD if drop else E,
            600,
        )
        p.t(X(i), 124, lab, 8.5, K, 600)
        p.t(X(i), 135, "A in Coda" if i < 2 else "E in Core", 8.05, K)
    p.page()
    # Empirical offsets are ten discrete categories. Only the fitted cosine is continuous.
    p.head(4, 153, "b", "Ones-digit rotation at L18")
    p.legend(212, 153, [("Fit  α(s) [cos(36°(k − s)) − cos(36°k)],  s = ±1", K, None, (3.5, 2.2))], 8.5)
    rot = d["rot"]
    p.vertical(6, 230, "Centered mean Δlogit")
    for i, (key, ctrl, title, c) in enumerate(
        [
            ("a_plus", "rand_plus", "Random plane", E),
            ("a_minus", "sub_minus", "True subtraction  v − a", A),
        ]
    ):
        x = 37 + i * 222
        r = x + 197
        top, base = 194, 268
        p.panel("uv"[i], x, top, r, base)
        obs, other = rot[key], rot[ctrl]
        angle = "−36°" if i else "+36°"
        p.symbols(x, 169, [("Add a " + angle, c, "bar")], 8.65)
        p.right(r, 169, f"r = {obs['r']:.2f},  t = {obs['t']:+.2f}", 8.35, K)
        p.symbols(x, 182, [(title + "  " + angle, K, "opens")], 8.4)
        p.right(r, 182, f"t = {other['t']:+.2f}".replace("-", "−"), 8.35, K)
        X, Y = p.axis(
            x,
            r,
            top,
            base,
            (-4.6, 5.6),
            (-0.064, 0.09),
            rot["k"],
            (-0.06, -0.03, 0, 0.03, 0.06, 0.09),
            xf=lambda k: (f"{k:+d}" if k else "0").replace("-", "−"),
            yf=lambda v: f"{v:.2f}".replace("-", "−"),
            fs=7.95,
            showy=not i,
        )
        for k, amount in zip(rot["k"], obs["y"]):
            p.box(X(k) - 6.25, min(Y(amount), Y(0)), 12.5, abs(Y(amount) - Y(0)), c)
        p.rule(x, r, Y(0), S, 0.87, z=3)
        xx = np.linspace(-4, 5, 241)
        a = np.deg2rad(36)
        fit = obs["proj"] * (np.cos(a * (xx - obs["sign"])) - np.cos(a * xx))
        for col, lw, z in [(W, 2.5, 4), (K, 1.43, 5)]:
            p.curve(X(xx), Y(fit), col, lw, ds=(3.5, 2.2), z=z)
        p.mark(X(rot["k"]), Y(other["y"]), "s", W, 4.25, K, 1.03, z=7)
    p.page()
    p.t(247, 289, "Candidate ones-digit offset   k = (d − d*) mod 10", 8.6, K)
    p.head(4, 306, "c", "Single-step accuracy for two-digit (v + a) mod m")
    p.right(464, 306, "n = 120 per cell", 8.5, K)
    # Original 0–100% terracotta-to-teal mapping and underlying unrounded accuracies.
    fill = cmap((0, AD), (0.18, A), (0.38, AL), (0.52, P), (0.70, EM), (0.88, E), (1, ED))
    p.left(5, 334, "Model", 8.8, K, 600)
    p.t(165.5, 321, "Base-10 harmonics", 8.75, E, 600)
    p.t(319.5, 321, "Coprime moduli", 8.75, AD, 600)
    xs = [129.5, 201.5, 283.5, 355.5]
    for x, lab in zip(xs, d["left_op_labels"] + d["right_op_labels"]):
        p.t(x, 334, lab, 8.4, K, 600)
    for i, lab in enumerate(d["model_names"]):
        y = 348 + 14.45 * i
        p.left(5, y, lab, 8.7, K)
        for j, (x, v) in enumerate(zip(xs, [*d["mat_left"][i], *d["mat_right"][i]])):
            shade = fill(v / 100.0)
            p.box(x - 35.55, y - 6.95, 71.1, 13.9, shade)
            p.t(x, y, num(v), 8.75, contrast(shade), 600)
    p.t(434, 330, "Accuracy (%)", 8.45, K, 600)
    p.ramp(414, 341, 11, 71.7, fill, True)
    for t in TICKS:
        y = 412.7 - 0.717 * t
        p.rule(425, 428, y, K, 0.58)
        p.left(432, y, t, 7.8, K)
    return p, [("patch", "ablate"), "uv"], []


def figure10():
    p = Page(183.6)
    _, pairs = swaps.swap_data()
    counts, chance, shots = probes.chain_results()
    p.head(4, 8, "a", "Gemma-4-26B-A4B, L19 (n = 40)")
    p.head(173, 8, "b", f"Chained fsm_2d lookups ({shots}-shot, n = 30)")
    p.symbols(4, 24, [("Answer slots (left)", E, "bar"), ("Prompt prefix (right)", A, "bar")], 7.8, 6)
    X, Y = p.axis(
        28,
        155,
        43,
        151,
        (-0.5, 1.5),
        (0, 117),
        [0, 1],
        TICKS,
        xf=lambda k: ["compare_gt", "lookup_dict"][k],
        fs=8,
        grid=False,
    )
    p.vertical(6, 99, "Donor-following rate (%)")
    for j, k in enumerate(["compare_gt", "lookup_dict"]):
        for i, (hits, n) in enumerate(pairs[k]):
            val = 100 * hits / n
            x = X(j) + (-14.5 if not i else 14.5)
            if hits:
                p.box(x - 11, Y(val), 22, Y(0) - Y(val), A if i else E)
            else:
                p.rule(x - 11, x + 11, Y(0), E, 1.55)
            p.t(x, Y(val) - 5.5, f"{hits}/{n}", 7.8, K)
            p.t(x, Y(val) - 15.5, f"{num(val)}%", 8.45, K, 600)
    p.t(91, 175, "Operation", 8.65, K)
    p.legend(
        181,
        24,
        [
            ("p = 1", S, "openo", DASH),
            ("Last pass or fixed depth", K, "o", None),
            ("25% chance", K, None, (1, 1.6)),
        ],
        8.2,
        18,
    )
    p.vertical(171, 99, "Raw accuracy (%)")
    for j, key in enumerate(probes.SERIES):
        ix = j % 2
        x = 195 + 141 * ix
        r = x + 123
        top = 47 + 62 * (j // 2)
        bottom = top + 42
        p.panel("bcde"[j], x, top, r, bottom)
        label = probes.SERIES[key][0].split(" p1")[0]
        if j < 2:
            p.left(x, top - 9, label + [" (p = 10)", " (p = 8)"][j], 8.4, K, 600)
            for k, c in enumerate((V, AD)):
                u = x + 69 + 28 * k
                p.rule(u, u + 5, top - 9, c, 1.3)
                if k:
                    p.line(u + 2.5, top - 11, u + 2.5, top - 7, c, 1.1)
                p.left(u + 8, top - 9, "p = " + str([[3, 5], [2, 4]][j][k]), 7.85, K)
        else:
            p.t((x + r) / 2, top - 9, label, 8.45, K, 600)
        X, Y = p.axis(
            x,
            r,
            top,
            bottom,
            (0.71, 4.29),
            (0, 106),
            range(1, 5),
            [0, 50, 100],
            fs=7.65,
            showx=j > 1,
            showy=not ix,
        )
        p.rule(x, r, Y(chance), K, 0.72, ds=(1, 1.6))

        def score(key):
            return [100 * a / n for a, n in [counts[key, "fsm_2d_named", k] for k in range(1, 5)]]

        xx = X([1, 2, 3, 4])
        if key in probes.LOOP_BASE:
            first, mids, *_ = probes.LOOP_BASE[key]
            p.curve(xx, Y(score(first)), S, 1, "o", 5.6, True, DASH)
        p.curve(xx, Y(score(key)), [A, GD, E, V][j], 1.33, "o", 4.35)
        if key in probes.LOOP_BASE:
            for q, item in enumerate(mids):
                for u, v in zip(xx, Y(score(item))):
                    dx = 4.95 if q else -4.95
                    for col, lw, z in [(W, 2.65, 7), (AD if q else V, 1.38, 8)]:
                        p.rule(u + dx - 2.05, u + dx + 2.05, v, col, lw, z=z)
                        if q:
                            p.line(u + dx, v - 1.65, u + dx, v + 1.65, col, lw - 0.15, z=z)
    p.page()
    p.t(327, 175, "Chain length k", 8.6, K)
    return p, ["bc", "de"], ["bd", "ce"]


def _intervention(p, side, y, spec):
    """The update is a branch from L17, merged at the blank before Core resumes."""
    first, second = spec.chip_passes
    title = ["Coda feedback between passes", "Compiled module in the Core"][side]
    p.head(4, y, "ab"[side], title)
    steps = (
        f"Single t = {first}, double t = {first}, {second}"
        if side
        else f"Trigger t = 1, …, {spec.last_read}"
    )
    p.right(464, y, steps, 8.55, K)
    mid = y + 21
    stages = [
        (4, 62, f"Prelude ({spec.prelude}L)", GRID, K),
        (81, 138, "Core (1–2)" if side else "Core (1–t)", E, W),
        (157, 220, "pre + Δpre" if side else "Replace pre", G, K),
        (259, 322, "Core (3–10)" if side else "Core (t+1–10)", E, W),
        (342, 397, f"Coda ({spec.coda}L)", A, W),
    ]
    for j, (left, right, name, fill, ink) in enumerate(stages):
        p.box(left, mid - 8.8, right - left, 17.6, fill)
        p.t((left + right) / 2, mid, name, 8.8, ink, 600)
        p.arrow(right + 2, mid, stages[j + 1][0] - 2 if j < 4 else 420, mid, K, 1.3, 4.5)
    p.t(443, mid, "Answer", 9.05, K, 600)
    for x, name in [(71, "pre"), (332, "T2"), (410, "Ans:")]:
        p.t(x, mid - 6.2, name, 7.65, K)
    p.t(240, mid - 6.25, "Clear msg", 7.35, AD, 600)
    c = GD if side else E
    p.path([(110, mid + 9), (110, mid + 16), (34, mid + 16)], c, 1.48)
    p.arrow(34, mid + 16, 34, mid + 24, c, 1.48, 4.5)
    p.arrow(188.5, mid + 23, 188.5, mid + 9, c, 1.48, 4.5)
    p.t(149, mid + 16, "L17 state" if side else "L17 before blank", 7.85, K, 600)
    stages = (
        [("Learned gate", "Lock slot"), ("Read (v, k)", "2-layer ReLU"), ("Add Δpre", "Key encoding")]
        if side
        else [
            ("Coda (6L)", f"H ≤ {spec.entropy}"),
            ("Soft embedding", None),
            ("Prelude (6L)", "Re-encode"),
        ]
    )
    for x, (label, note) in zip([34, 111, 188.5], stages):
        p.t(x, mid + 30, label, 8.7, c, 600)
        if note:
            p.t(x, mid + 41, note, 8.35, K)
        else:
            u = x - 19
            for t, sub in [
                ("z = ∑", False),
                ("i", True),
                (" p", False),
                ("i", True),
                (" E", False),
                ("i", True),
            ]:
                fs = 7.2 if sub else 8.3
                p.left(u, mid + 40 + sub * 2.45, t, fs, K)
                u += txtwidth(t, fs) + 0.25
    for a, b in [(62, 78), (145, 164)]:
        p.arrow(a, mid + 35, b, mid + 35, c, 1.35, 4.35)
    p.line(248, mid + 24, 248, mid + 46, L, 1.55)
    p.left(
        258,
        mid + 29,
        "132 layers, no extra Coda" if side else "Extra Coda + Prelude, 10 Core passes",
        8.65,
        K,
        600,
    )
    p.left(
        258,
        mid + 41,
        "Control: Coda MoE in Core at pass 2 (13–14%)"
        if side
        else "Control: read L17 directly after pass 2",
        8.45,
        K,
    )


def figure11():
    spec, cols = interventions.measurements()
    p = Page(489.491)
    p.left(4, 9, "varloop", 9.15, K, 600)
    p.left(62, 9, "Tokens      …      T1      op      assert v==", 8.7, K)
    p.box(201, 5, 14, 8, G)
    p.left(229, 9, "T2      Ans:", 8.7, K)
    p.rule(250, 266, 14.65, K, 1.23)
    p.symbols(293, 9, [("Replacement slot", G, "bar"), ("Answer slot", K, "line")], 8.35, 18)
    p.rule(4, 464, 20, K, 0.65)
    for side in range(2):
        y = 31 + 79 * side
        p.panel("ab"[side], 4, y - 5, 464, y + 68)
        _intervention(p, side, y, spec)
        p.rule(4, 464, y + 70, K if side else L, 0.7)
    for side, rows in enumerate(cols):
        y = 191 + 153 * side
        p.panel("cd"[side], 4, y - 6, 464, y + 140)
        p.head(4, y, "cd"[side], ["Coda feedback", "Compiled module"][side])
        p.right(
            464,
            y,
            ("Assert 2-shot, 132L" if side else "Clean 2-shot") + f", n = {spec.n} per task",
            8.55,
            K,
        )
        p.left(4, y + 16, "Class", 8.4, K, 600)
        p.left(38, y + 16, "Operation", 8.4, K, 600)
        p.t(194, y + 16, "Accuracy (%)", 8.35, K, 600)
        p.symbols(
            272, y + 16, [("Base", M, "bar"), ("Module" if side else "Feedback", E, "bar")], 8.1, 4.5
        )
        p.t(378, y + 16, "Coda MoE" if side else "L17 ctrl", 8, K, 600)
        p.t(420, y + 16, "Oracle", 8, K, 600)
        p.t(453, y + 16, "Δ (pp)", 8, K, 600)
        p.rule(4, 464, y + 23, K, 0.53)
        X = scale(118, 268)
        for t in TICKS:
            p.line(X(t), y + 25, X(t), y + 128, K if t == 0 else GRID, 0.55, z=1)
            p.t(X(t), y + 136, t, 7.8, K)
            p.line(X(t), y + 128, X(t), y + 130, K, 0.55)
        p.rule(118, 268, y + 128, K, 0.6)
        for i, row in enumerate(rows):
            cy = y + 31.7 + i * 14 + (2.7 if i >= 5 else 0) + (2.7 if i >= 3 and side else 0)
            if i == 5 or (side and i == 3):
                p.rule(4, 464, cy - 8.1, L, 0.58)
            group = {0: "One A" if side else "A, E*", 5: "T"}
            if side:
                group[3] = "Two A"
            if i in group:
                p.left(4, cy, group[i], 8.3, K, 600)
            label = (
                row.op.replace("mul_const2", "mul_const2 (E*)")
                .replace("_double", " ×2")
                .replace("mod_add_m7", "mod_add_2d_m7")
            )
            p.left(38, cy, label, 8.5, K)
            p.box(X(0), cy - 5.9, X(row.baseline) - X(0), 4.9, M)
            p.box(X(0), cy - 0.32, X(row.main) - X(0), 6.15, E)
            for x, v in zip(
                [294, 335, 378, 420, 453], [row.baseline, row.main, row.control, row.oracle, row.gain]
            ):
                s = "—" if v is None else ((f"{v:+.0f}" if x == 453 else f"{v:.0f}").replace("-", "−"))
                p.t(
                    x,
                    cy,
                    s,
                    8.8,
                    (AD if v < 0 else E) if x == 453 else K,
                    600 if x in (335, 453) else 400,
                )
        if not side:
            p.rule(4, 464, y + 143, K, 0.65)
    return p, [], ["ab", "cd"]
