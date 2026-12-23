"""Data selection and consistency checks adapted from the original figures."""

from __future__ import annotations

import json
import math
from collections import Counter
from itertools import groupby

from . import SUMMARY

SOURCE = SUMMARY / "cross_model_reversal_31.json"

BANDS = {
    "everyday": ("Everyday", (20, 20, 20, 20, 28)),
    "modular": ("Bitwise & Mod", (28, 28, 27)),
    "hard_mod": ("Hard modular", (28, 33, 32)),
}
GROUPS = {"looped": "Looped", "open_common": "Open", "flagship": "Flagships", "frontier": "Frontier"}


def size_b(s):
    """Convert public scale labels to billions for checking the supplied order."""
    return float(s[:-1]) * {"T": 1000, "B": 1}[s[-1]]


def groups(items, key):
    return [(name, list(chunk)) for name, chunk in groupby(items, key=lambda i: i[key])]


def check_cell(cell):
    """Recompute status from arm rates, allowing unrun reverse arms on hard tasks."""

    def rate(arm):
        n, acc = cell[arm + "_n"], cell[arm + "_acc"]
        if n <= 0 or not 0 <= acc <= 1:
            raise ValueError(f"Invalid {arm} measurement")
        # The JSON stores four decimal places for rates and two for pp.
        exact = round(acc * n) / n
        if not math.isclose(exact, acc, abs_tol=0.000051):
            raise ValueError(f"Invalid {arm} rate for sample size {n}")
        return exact

    gap = None
    if cell["status"] in ("skipped_easy", "skipped_hard"):
        if any(k.endswith("_acc") for k in cell):
            raise ValueError("Unmeasured cell contains a recorded accuracy")
        status = cell["status"]
    else:
        single = rate("single")
        if single < 0.8:
            status = "hard"
        else:
            forward = rate("fwd")
            if forward < 0.8:
                status = "hard"
            else:
                reverse = rate("rev")
                gap = round(100 * (forward - reverse), 2)
                status = "pass" if reverse >= 0.8 else "rb" if gap >= 40 else "partial"
    if status != cell["status"] or gap != cell["gap_pp"]:
        raise ValueError(f"Expected {status}, {gap} pp, got {cell}")


def load_wall():
    raw = json.loads(SOURCE.read_text(encoding="utf-8"))
    models, ops, summary = raw["models"], raw["operators"], raw["summary"]
    op_ids = [op["op_id"] for op in ops]
    row_groups = groups(models, "group")
    bands = groups(ops, "band")
    if (
        [g for g, _ in row_groups] != list(GROUPS)
        or [len(m) for _, m in row_groups] != [4, 17, 6, 4]
        or [b for b, _ in bands] != list(BANDS)
        or len(set(op_ids)) != len(ops)
        or len(ops) != 11
        or len({m["id"] for m in models}) != len(models)
    ):
        raise ValueError("Unexpected matrix structure or duplicate labels")
    sizes = [size_b(m["size"]) for m in models if m["group"] == "open_common"]
    if sizes != sorted(sizes):
        raise ValueError("Open weights must be in the supplied increasing size order")
    totals = Counter()
    for model in models:
        cells = model["cells"]
        if cells.keys() != set(op_ids):
            raise ValueError(f"Missing or extra operations for {model['label']}")
        for cell in cells.values():
            check_cell(cell)
        counts = Counter(c["status"] for c in cells.values())
        if counts["rb"] != model["rb_hits"] or not counts["rb"]:
            raise ValueError(f"Check reversal hits for {model['label']}")
        totals.update(counts)
    if totals != Counter({"rb": 152, "hard": 119, "pass": 48, "partial": 11, "skipped_hard": 11}):
        raise ValueError(f"Unexpected survey counts: {totals}")
    for model in models:
        for key, cell in model["cells"].items():
            if cell["status"] == "skipped_hard" and (
                key != "mul3_mod_97" or model["cells"]["mul_mod_733"]["single_acc"] > 0.0333
            ):
                raise ValueError("Check the final-row skip rule")
    looped = sum(m["arch"] == "looped" for m in models)
    if (
        len(summary["families"]) != 13 or looped != 4
        or len(models) != summary["models_with_rb"]
        or len(models) != summary["total_models"]
        or {m["family"] for m in models} != set(summary["families"])
        or looped != summary["looped_models"]
        or len(models) - looped != summary["non_looped_models"]
    ):
        raise ValueError("Matrix does not match the model summary")
    print(f"{len(models)} models × {len(ops)} operators:", dict(totals))
    for group, members in row_groups:
        print(group, len(members), "models,", len({m["family"] for m in members}), "families")
    return raw, row_groups, bands
