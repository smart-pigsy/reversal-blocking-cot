"""Data selection and consistency checks adapted from the original figures."""

from __future__ import annotations

import json

import numpy as np

from . import SUMMARY

VARLOOP_SUITE_JSON = SUMMARY / "varloop.json"
DUEL_SUITE_JSON = SUMMARY / "decimal.json"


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
