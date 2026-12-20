"""Generate publication-quality Figure 7 (§3.2 Coda arithmetic circuit) for Paper 1.

All numbers are loaded directly from verified primary JSON artifacts in data/summary/.
The preview is rendered from the finished PDF.
"""
from __future__ import annotations

from paths import SUMMARY, OUTPUT
import paper_palette as pal
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

OUT_DIR = OUTPUT
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARLOOP_SUITE_JSON = SUMMARY / "varloop.json"
DUEL_SUITE_JSON = SUMMARY / "decimal.json"

# Match plot_sec2_figures.py styling verbatim for paper-wide visual cohesion
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": pal.INK, "axes.labelcolor": pal.INK, "axes.edgecolor": pal.SLATE,
    "xtick.color": pal.SLATE, "ytick.color": pal.SLATE,
    "font.size": 8.2,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 200,
    "savefig.bbox": None,
})

# Paper 1 shared color palette
C_BLUE, C_TEAL, C_RED, C_ORANGE = pal.E, pal.MID, pal.A, pal.GOLD
C_GRAY, C_LIGHT = pal.SLATE, pal.GRID


def load_fig4_data():
    vl = json.load(open(VARLOOP_SUITE_JSON))
    duel = json.load(open(DUEL_SUITE_JSON))

    # --- Panel (a1): Dual-slot path patching (exact donor-following %) ---
    comp_keys = ["Core_Attn", "Core_MLP", "Coda_Attn", "Coda_MLP"]
    comp_labels = ["Core\nAttn", "Core\nMLP", "Coda\nAttn", "Coda\nMLP"]
    pd = vl["paths_dual"]
    patch_carry = [pd["add_2d_carry"][k]["follow"] * 100.0 for k in comp_keys]
    patch_mod23 = [pd["mod_add_m23"][k]["follow"] * 100.0 for k in comp_keys]

    # --- Panel (a2): Holdout MoE expert ablation ---
    exp_scores = vl["experts"]["scores"]
    exp_tasks = [
        ("add_2d_carry", "Carry add"),
        ("mod_add_m23", "Mod 23"),
        ("lookup_dict", "Lookup"),
    ]
    exp_base = [exp_scores[t]["base"]["accuracy"] * 100.0 for t, _ in exp_tasks]
    exp_e19 = [exp_scores[t]["L19-E19"]["accuracy"] * 100.0 for t, _ in exp_tasks]
    exp_ctrl = [exp_scores[t]["random_L19-E19"]["accuracy"] * 100.0 for t, _ in exp_tasks]
    exp_drop = [exp_scores[t]["L19-E19"]["drop_pp"] for t, _ in exp_tasks]

    # --- Panel (b): L18 ones-digit circle +-36 deg rotation ---
    rot_test = vl["rotation"]["test"]["arms"]
    rot_sub = vl["rotation"]["sub"]["arms"]
    # Order circular offset k in {-4, -3, -2, -1, 0, +1, +2, +3, +4, +5}
    k_vals = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4, 5])
    idx = k_vals % 10

    def extract_centered(arm_dict):
        b = np.asarray(arm_dict["buckets"], dtype=float)
        b_centered = b - b.mean()
        return {
            "y": b_centered[idx],
            "proj": float(arm_dict["projection"]),
            "r": float(arm_dict["r"]),
            "t": float(arm_dict["t"]),
            "sign": int(arm_dict["sign"]),
            "tens_ret": float(arm_dict.get("tens_retention", 1.0)),
        }

    rot = {
        "k": k_vals,
        "a_plus": extract_centered(rot_test["a+36"]),
        "a_minus": extract_centered(rot_test["a-36"]),
        "rand_plus": extract_centered(rot_test["random+36"]),
        "sub_minus": extract_centered(rot_sub["a-36"]),
        "sub_plus": extract_centered(rot_sub["a+36"]),
        "n_test": int(vl["rotation"]["test"]["n"]),
    }

    # --- Panel (c): Cross-model decimal splitting (2-digit mod 10/5 vs 7/11, single-step Raw) ---
    model_spec = [
        ("varloop_p10", "varloop (p10)"),
        ("inkling_mini_p3", "Inkling 2 Mini"),
        ("qwen38_t1", "Qwen3.8-27B"),
        ("gemma4_26b_a4b", "Gemma-4-26B"),
        ("dory_4b_p4", "Dory-4B (p4)"),
    ]
    left_ops = [("mod_add_2d_m10", "mod 10"), ("mod_add_2d_m5", "mod 5")]
    right_ops = [("mod_add_2d_m7", "mod 7"), ("mod_add_2d_m11", "mod 11")]

    mat_left = np.zeros((len(model_spec), 2))
    mat_right = np.zeros((len(model_spec), 2))
    for i, (mkey, _) in enumerate(model_spec):
        ops_dict = duel["models"][mkey]["operators"]
        for j, (op, _) in enumerate(left_ops):
            mat_left[i, j] = ops_dict[op]["behavior"]["op_only"]["Raw"] * 100.0
        for j, (op, _) in enumerate(right_ops):
            mat_right[i, j] = ops_dict[op]["behavior"]["op_only"]["Raw"] * 100.0

    return {
        "comp_labels": comp_labels,
        "patch_carry": patch_carry,
        "patch_mod23": patch_mod23,
        "exp_labels": [lbl for _, lbl in exp_tasks],
        "exp_base": exp_base,
        "exp_e19": exp_e19,
        "exp_ctrl": exp_ctrl,
        "exp_drop": exp_drop,
        "rot": rot,
        "model_names": [lbl for _, lbl in model_spec],
        "left_op_labels": [lbl for _, lbl in left_ops],
        "right_op_labels": [lbl for _, lbl in right_ops],
        "mat_left": mat_left,
        "mat_right": mat_right,
    }


def plot_fig4():
    d = load_fig4_data()

    # All positions and sizes are final PDF points. Keep the two bar charts
    # together across the top and give (b) and (c) a common baseline below.
    width, height = 468, 419
    fig = plt.figure(figsize=(width / 72, height / 72))

    def panel(left, top, w, h):
        return fig.add_axes([left / width, 1 - (top + h) / height, w / width, h / height])

    def heading(x, baseline, title):
        pal.panel_title(fig, x, baseline-3.6, title, mpl.rcParams["axes.titlesize"])

    heading(6, 13, "(a) Coda MLP Patching & Expert Ablation")
    heading(6, 183, "(b) L18 Ones-Digit Clock ±36° Rotation")
    heading(252, 183, "(c) Cross-Model Decimal Splitting")

    # =========================================================================
    # Panel (a1): Dual-slot path patching (top-left)
    # =========================================================================
    ax_a1 = panel(41, 38, 184, 87)
    x = np.arange(len(d["comp_labels"]))
    w = 0.40

    # Soft highlight backdrop on Coda MLP
    ax_a1.axvspan(2.53, 3.47, color=C_RED, alpha=0.085, zorder=0)

    b1 = ax_a1.bar(x - w / 2, d["patch_carry"], width=w, color=C_RED, edgecolor="white",
                   linewidth=0.5, zorder=2)
    b2 = ax_a1.bar(x + w / 2, d["patch_mod23"], width=w, color=C_ORANGE, edgecolor="white",
                   linewidth=0.5, zorder=2)

    # De-emphasize non-Coda-MLP bars while keeping full-saturation legend swatches
    for idx_bar in range(3):
        b1[idx_bar].set_alpha(0.42)
        b2[idx_bar].set_alpha(0.42)
    b1[3].set_edgecolor(pal.BAD)
    b1[3].set_linewidth(0.85)
    b2[3].set_edgecolor(pal.GOLD_EDGE)
    b2[3].set_linewidth(0.85)

    for idx_bar, (r1, r2) in enumerate(zip(b1, b2)):
        v1, v2 = r1.get_height(), r2.get_height()
        is_coda_mlp = (idx_bar == 3)
        s1 = f"{v1:.0f}" if v1 >= 99.9 else f"{v1:.1f}"
        s2 = f"{v2:.1f}"
        ax_a1.text(
            r1.get_x() + r1.get_width() / 2, v1 + 2.5, s1,
            ha="center", va="bottom",
            fontsize=7.4 if is_coda_mlp else 7.2,
            fontweight="bold" if is_coda_mlp else "normal",
            color=pal.BAD if is_coda_mlp else pal.SLATE,
        )
        ax_a1.text(
            r2.get_x() + r2.get_width() / 2 + 0.035, v2 + 2.5, s2,
            ha="center", va="bottom",
            fontsize=7.4 if is_coda_mlp else 7.2,
            fontweight="bold" if is_coda_mlp else "normal",
            color=pal.GOLD_EDGE if is_coda_mlp else pal.SLATE,
        )

    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels(d["comp_labels"], linespacing=1.4)
    ax_a1.set_xlim(-0.5, 3.5)
    # Emphasize Coda MLP tick label
    ax_a1.get_xticklabels()[3].set_fontweight("bold")
    ax_a1.get_xticklabels()[3].set_color(pal.BAD)

    ax_a1.set_ylim(0, 124)
    ax_a1.set_yticks([0, 50, 100])
    ax_a1.set_ylabel("Follow (%)")
    ax_a1.grid(axis="y", color=pal.CLOUD, linewidth=0.7, zorder=0)
    ax_a1.set_title("Dual-slot path patching ($n{=}60$ pairs)",
                    loc="center", fontsize=9.0, fontweight="normal", color=pal.SLATE, pad=7)

    # Keep both legends on the same line, clear of the in-bar numbers.
    leg_a1_handles = [
        Patch(facecolor=C_RED, edgecolor=pal.BAD, linewidth=0.6, label="Carry add"),
        Patch(facecolor=C_ORANGE, edgecolor=pal.GOLD_EDGE, linewidth=0.6, label="Mod 23 add"),
    ]
    ax_a1.legend(
        handles=leg_a1_handles,
        loc="upper center", bbox_to_anchor=(0.50, -0.38), borderaxespad=0,
        frameon=False, ncol=2, handlelength=1.1, handletextpad=0.5, columnspacing=1.2,
    )

    # =========================================================================
    # Panel (a2): Holdout MoE expert ablation (top-right)
    # =========================================================================
    ax_a2 = panel(275, 38, 186, 87)
    x2 = np.arange(len(d["exp_labels"]))
    w2 = 0.30

    rb = ax_a2.bar(x2 - w2, d["exp_base"], width=w2, color=C_BLUE, label="Base", zorder=2)
    re = ax_a2.bar(x2, d["exp_e19"], width=w2, color=C_RED, label="−L19-E19", zorder=2)
    rc = ax_a2.bar(x2 + w2, d["exp_ctrl"], width=w2, color=pal.LINE, edgecolor=pal.SLATE,
                   linewidth=0.65, label="−L19-E38 (ctrl)", zorder=2)

    for i in range(len(x2)):
        drop = d["exp_drop"][i]
        h_e19 = re[i].get_height()
        h_base = rb[i].get_height()
        h_ctrl = rc[i].get_height()
        # Inside-bar crisp percentages on all three bars for immediate visual comparison
        ax_a2.text(
            rb[i].get_x() + rb[i].get_width() / 2, h_base - 7, f"{h_base:.0f}",
            ha="center", va="top", fontsize=7.2, color="white", fontweight="bold",
        )
        ax_a2.text(
            re[i].get_x() + re[i].get_width() / 2, h_e19 - 7, f"{h_e19:.0f}",
            ha="center", va="top", fontsize=7.2, color="white", fontweight="bold",
        )
        ax_a2.text(
            rc[i].get_x() + rc[i].get_width() / 2, h_ctrl - 7, f"{h_ctrl:.0f}",
            ha="center", va="top", fontsize=7.2, color=pal.SLATE, fontweight="bold",
        )
        # Drop callout right above the ablated bar
        if drop > 0:
            lbl = f"−{drop:.0f} pp"
            col = C_RED
        else:
            lbl = "0 pp"
            col = C_TEAL
        ax_a2.text(
            re[i].get_x() + re[i].get_width() / 2, max(h_e19, h_base) + 4.0, lbl,
            ha="center", va="bottom", fontsize=7.4, color=col, fontweight="bold",
        )

    ax_a2.set_xticks(x2)
    ax_a2.set_xticklabels(d["exp_labels"])
    ax_a2.tick_params(axis="x", pad=2.5)
    ax_a2.set_xlim(-0.5, 2.5)
    ax_a2.set_ylim(0, 125)
    ax_a2.set_yticks([0, 50, 100])
    ax_a2.set_ylabel("Holdout acc. (%)")
    ax_a2.grid(axis="y", color=pal.CLOUD, linewidth=0.7, zorder=0)
    # Subtle divider separating Coda-settled A tasks from Core-resolved E control
    ax_a2.axvline(1.5, color=pal.LINE, linestyle="--", linewidth=0.85, zorder=1)
    # Explicit E/A class pills directly under each operator label
    ea_badges = [
        ("A · Coda", pal.BAD, pal.PEACH, pal.A),
        ("A · Coda", pal.BAD, pal.PEACH, pal.A),
        ("E · Core", pal.E, pal.ICE, pal.MID),
    ]
    for xi, (tag, fg, bg, ec) in zip(x2, ea_badges):
        ax_a2.text(
            xi, -0.245, tag,
            transform=ax_a2.get_xaxis_transform(),
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=fg,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=bg, edgecolor=ec, linewidth=0.6),
            clip_on=False,
        )
    fig.text(352 / width, 1 - 31 / height, "Holdout MoE ablation ($n{=}100$, operand-disjoint)",
             ha="center", va="baseline", fontsize=9.0, color=pal.SLATE)
    ax_a2.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.38), borderaxespad=0,
        frameon=False, ncol=3, handlelength=1.1, handletextpad=0.5, columnspacing=1.2,
    )

    # =========================================================================
    # Panel (b): L18 ones-digit circle +-36 deg rotation causal waveform
    # =========================================================================
    ax_b = panel(48, 210, 184, 124)
    rot = d["rot"]
    k = rot["k"]
    k_dense = np.linspace(-4.25, 5.25, 240)

    def theory_wave(k_arr, sign, proj):
        rad = np.deg2rad(36.0)
        return proj * (np.cos(rad * (k_arr - sign)) - np.cos(rad * k_arr))

    ax_b.axhline(0.0, color=pal.GRAY, linestyle="-", linewidth=0.9, zorder=1)
    ax_b.axvline(0.0, color=pal.GRID, linestyle=":", linewidth=1.0, zorder=1)
    ax_b.grid(axis="y", color=pal.CLOUD, linewidth=0.7, zorder=0)

    # Negative controls (rendered behind hero curves)
    h_rand, = ax_b.plot(
        k, rot["rand_plus"]["y"], "^:", color=C_GRAY, linewidth=1.0, markersize=3.5,
        markerfacecolor="white", markeredgewidth=1.0, alpha=0.9,
        label=f"Random plane\n(+36°, $t{{=}}{rot['rand_plus']['t']:+.2f}$)", zorder=2,
    )
    h_sub, = ax_b.plot(
        k, rot["sub_minus"]["y"], "D--", color=pal.GRAY, linewidth=1.0, markersize=3.2,
        markerfacecolor="white", markeredgewidth=1.0, alpha=0.95,
        label=f"True sub. $v{{-}}a$\n(−36°, $t{{=}}{rot['sub_minus']['t']:+.2f}$)", zorder=2,
    )

    # Theory period-10 sinusoids (thin dashed overlays)
    ax_b.plot(
        k_dense, theory_wave(k_dense, +1, rot["a_plus"]["proj"]),
        linestyle="--", color=C_BLUE, linewidth=1.0, alpha=0.72, zorder=3,
    )
    ax_b.plot(
        k_dense, theory_wave(k_dense, -1, rot["a_minus"]["proj"]),
        linestyle="--", color=C_RED, linewidth=1.0, alpha=0.72, zorder=3,
    )

    # Empirical hero curves (mirror-image phase flip)
    h_plus, = ax_b.plot(
        k, rot["a_plus"]["y"], "o-", color=C_BLUE, linewidth=1.6, markersize=4.5,
        markeredgecolor="white", markeredgewidth=0.5,
        label=f"Add $a{{+}}36°$\n($r{{=}}{rot['a_plus']['r']:.2f},\\ t{{=}}{rot['a_plus']['t']:+.2f}$)",
        zorder=4,
    )
    h_minus, = ax_b.plot(
        k, rot["a_minus"]["y"], "s-", color=C_RED, linewidth=1.6, markersize=4.1,
        markeredgecolor="white", markeredgewidth=0.5,
        label=f"Add $a{{-}}36°$\n($r{{=}}{rot['a_minus']['r']:.2f},\\ t{{=}}{rot['a_minus']['t']:+.2f}$)",
        zorder=4,
    )

    # At k=+5 the two estimates differ by less than a point on paper.
    # Keep the teal circumference visible around the terracotta square.
    ax_b.scatter(k[-1], rot["a_plus"]["y"][-1], s=61, facecolor="none",
                 edgecolor=C_BLUE, linewidth=0.85, zorder=5)

    # Clean peak callouts + theory note
    ax_b.annotate(
        f"+36° peak\n($r{{=}}{rot['a_plus']['r']:.2f}$)",
        xy=(4, rot["a_plus"]["y"][np.where(k == 4)[0][0]]),
        xytext=(1.90, 0.081),
        ha="center", va="center", linespacing=1.55, fontsize=7.2, fontweight="bold", color=C_BLUE,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.2),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95, shrinkA=2, shrinkB=4),
    )
    ax_b.annotate(
        f"−36° mirror\n($r{{=}}{rot['a_minus']['r']:.2f}$)",
        xy=(-4, rot["a_minus"]["y"][np.where(k == -4)[0][0]]),
        xytext=(-1.90, 0.075),
        ha="center", va="center", linespacing=1.55, fontsize=7.2, fontweight="bold", color=C_RED,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.2),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95, shrinkA=2, shrinkB=4),
    )
    # Explicit subscripts preserve the print minimum without enlarging the formula.
    x = 6
    for run, sub in [(r"Dashed: $\alpha$", False), ("$s$", True),
                     (r"$[\cos(36°(k{-}s)) - \cos(36°k)]$, fitted $\alpha$", False),
                     ("$s$", True)]:
        item = fig.text(x / width, 1 - (198 + 2.1*sub) / height, run,
                        ha="left", va="baseline", fontsize=7.25 if sub else 8.1,
                        color=pal.SLATE)
        x += item.get_window_extent(fig.canvas.get_renderer()).width * 72 / fig.dpi + .35

    ax_b.set_xticks(k, [f"{v:+d}" if v else "0" for v in k])
    ax_b.set_xlim(-4.45, 5.45)
    ax_b.set_ylim(-0.066, 0.102)
    ax_b.set_yticks([-0.06, -0.03, 0.00, 0.03, 0.06, 0.09])
    # Keep the superscript star above 7.2 pt.
    ax_b.set_xlabel(r"Candidate ones-digit offset $k = (d - d^*)\ \mathrm{mod}\ 10$", fontsize=10.3)
    ax_b.xaxis.set_label_coords(0.435, -0.14)
    ax_b.set_ylabel(r"Centered mean $\Delta$logit", labelpad=2)

    # Hero curves in left column, negative controls in right column
    ax_b.legend(
        handles=[h_plus, h_minus, h_rand, h_sub],
        loc="upper center", bbox_to_anchor=(0.435, -0.292),
        frameon=False, ncol=2, columnspacing=1.6, handlelength=1.7,
        handletextpad=0.5, borderaxespad=0, borderpad=0, labelspacing=0.65,
    )

    # =========================================================================
    # Panel (c): Cross-model decimal splitting heatmap (mod 10/5 | mod 7/11)
    # =========================================================================
    ax_cl = panel(314, 229, 69, 105)
    ax_cr = panel(391, 229, 69, 105)
    cax = panel(278, 365, 172, 8)

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "split_terracotta_teal",
        [(0.00, pal.BAD), (0.18, pal.A), (0.38, pal.PEACH),
         (0.52, pal.CLOUD), (0.70, pal.MID), (0.88, pal.E), (1.00, pal.E_DARK)],
    )
    norm = mpl.colors.Normalize(vmin=0, vmax=100)

    n_models = len(d["model_names"])
    for ax_sub, mat, xlabels, sub_hdr, hdr_col in [
        (ax_cl, d["mat_left"], d["left_op_labels"], "Base-10\nharmonics", C_BLUE),
        (ax_cr, d["mat_right"], d["right_op_labels"], "Coprime\nmoduli", pal.BAD),
    ]:
        # Use the terracotta–white–teal mapping on solid vector cells.
        ax_sub.pcolormesh(mat, cmap=cmap, norm=norm, edgecolors="face", linewidth=0.12)
        ax_sub.invert_yaxis()
        ax_sub.set_xticks([0.5, 1.5])
        ax_sub.set_xticklabels(xlabels, fontsize=7.9, fontweight="bold")
        for i in range(n_models):
            for j in range(2):
                val = mat[i, j]
                val_int = round(float(val))  # Match the appendix at half-percentage ties.
                txt_col = "white" if (val >= 72 or val <= 25) else pal.INK
                ax_sub.text(
                    j + 0.5, i + 0.5, f"{val_int}", ha="center", va="center",
                    color=txt_col, fontsize=8.6,
                    fontweight="bold" if (val >= 85 or val <= 25) else "normal",
                )
        for sp in ax_sub.spines.values():
            sp.set_visible(True)
            sp.set_color(pal.LINE)
            sp.set_linewidth(0.7)
        ax_sub.set_title(sub_hdr, fontsize=9.0, fontweight="bold", color=hdr_col, pad=4, linespacing=1.4)

    ax_cl.set_yticks(np.arange(n_models) + 0.5)
    ax_cl.set_yticklabels(d["model_names"], fontsize=8.0)
    ax_cr.set_yticks([])
    ax_cr.tick_params(axis="x", colors=pal.BAD)

    fig.text(
        252 / width, 1 - 198 / height, r"2-digit $(v{+}a)\ \mathrm{mod}\ m$ · single-step acc. (%)",
        ha="left", va="baseline", fontsize=7.9, color=pal.SLATE,
    )
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("Accuracy (%)")
    cb.set_ticks([10, 40, 70, 100])
    cb.ax.tick_params(length=2.5)
    cb.outline.set_edgecolor(pal.LINE)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.2)

    pdf = OUT_DIR / "fig4_coda_circuit.pdf"
    pal.save_vectors(fig, pdf)
    pal.preview(pdf)
    plt.close(fig)
    print(f"Saved {pdf}")


if __name__ == "__main__":
    plot_fig4()
