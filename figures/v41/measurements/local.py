"""Data selection and consistency checks adapted from the original figures."""

from __future__ import annotations

import json

from . import SUMMARY


def load_data():
    # E04 varloop p10 swaps & L17 -> L23 RBF probe skills
    e04 = json.load(open(SUMMARY / "atlas.json"))
    by_op = {c["op"]: c for c in e04["cells"] if c["cohort"] == "varloop_p10"}

    # Ordered top-to-bottom in three groups: E, Subtype-A, Subtype-B
    varloop_spec = [
        ("lookup_dict", "lookup_dict", "E"),
        ("fsm_2d", "fsm_2d", "E"),
        ("mod_only_m7", "mod_only_m7", "A-prompt"),
        ("mul_1digit", "mul_1digit", "A-prompt"),
        ("floordiv_2", "floordiv_2", "A-prompt"),
        ("add_2d_carry", "add_2d_carry*", "A-pack"),
        ("sub_2digit", "sub_2digit", "A-pack"),
        ("mod_add_m23", "mod_add_m23", "A-pack"),
        ("bitwise_xor_4b", "bitwise_xor_4b", "A-pack"),
        ("caesar_shift", "caesar_shift†", "A-pack"),
    ]

    v_rows = []
    for op, label, grp in varloop_spec:
        c = by_op[op]
        sw = c["swaps"]
        pr = c["probe"]
        v_rows.append(
            {
                "op": op,
                "label": label,
                "group": grp,
                "last2": sw["swap_last2_both_correct"] * 100.0,
                "prompt": sw["swap_prompt_only_both_correct"] * 100.0,
                "l17": pr["core_exit_skill"],
                "l23": pr["coda_final_skill"],
            }
        )

    return v_rows
