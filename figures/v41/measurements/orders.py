"""Data selection and consistency checks adapted from the original figures."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from . import SUMMARY

E02 = SUMMARY / "E02_nhop_pointer_chase/loop_lens_45deg_summary.json"
DORY = SUMMARY / "dory.json"
E03 = SUMMARY / "E03_eat_order_and_ladder/summary.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_fig1_data():
    """Final Coda readouts at every pass on the 50-row, query-first task."""
    e02 = read(E02)
    if e02["provenance"]["smoke"]:
        raise ValueError("Need the full E02 run")
    varloop = np.full((6, 10), np.nan)
    qwen = np.full((6, 1), np.nan)
    dory = np.full((6, 8), np.nan)
    for s in e02["strata"]:
        if s["arm"] != "question_first":
            continue
        h = s["hop"] - 1
        if s["cohort"] == "varloop_p10" and s["kind"] == "coda_exit" and 1 <= s["t"] <= 10:
            dest, col = varloop, s["t"] - 1
        elif s["cohort"] == "qwen38_t1" and s["kind"] == "terminal":
            dest, col = qwen, 0
        else:
            continue
        cell = s["FC"]
        if (
            not np.isnan(dest[h, col])
            or cell["n"] != s["n"]
            or not math.isclose(cell["mean"], cell["successes"] / cell["n"])
        ):
            raise ValueError(f"Duplicate or inconsistent E02 FC readout at {h + 1} hops")
        dest[h, col] = 100 * cell["mean"]

    sweep = read(DORY)["lookup"]
    for i, j in np.ndindex(dory.shape):
        sample = sweep[str(j + 1)][str(i + 1)]
        cell = sample["FC"]
        if cell["n"] != sample["n"] or not math.isclose(cell["rate"], cell["count"] / cell["n"]):
            raise ValueError(f"Check Dory FC readout at pass {j + 1}, hop {i + 1}")
        dory[i, j] = 100 * cell["rate"]
    if any(not ((a >= 0) & (a <= 100)).all() for a in (varloop, qwen, dory)):
        raise ValueError("Missing or invalid lookup scores")
    return varloop, qwen, dory


PASSES = (1, 3, 5, 10)
V4, V6 = "V4_py_m23", "V6_py"
CONTROLS = ("inkling_mini_p3", "qwen38_t1")


@dataclass(frozen=True)
class Reversal:
    curves: dict
    pairs: list
    n: int
    chance: float
    cosine: list
    drift: list
    probes: int


def load_fig2_data():
    """Match the two orders within each E03 trajectory set, using Raw throughout."""
    e03 = read(E03)
    cohorts = [f"varloop_p{p}" for p in PASSES]
    origins = [e03["origins"]["eval/" + m] for m in [*cohorts, *CONTROLS]]
    if any(o["smoke"] for o in origins) or len({o["dataset_sha256"] for o in origins}) != 1:
        raise ValueError("The paired runs must share the frozen E03 data")
    sizes, floors = set(), set()

    def score(model, variant, arm):
        key = f"order/{variant}/{arm}"
        r, sample = e03["behavior"][model][key], e03["dataset_cells"][key]
        if r["n"] != sample["effective_n"] or r["thinking_leaked"]:
            raise ValueError(f"Check {model}/{key} trial count or output")
        sizes.add(r["n"])
        if arm == "A_to_L":
            floors.add(sample["t2_random_chance"])
        return 100 * r["Raw"]

    def orders(model, variant):
        forward, reverse = [score(model, variant, arm) for arm in ("L_to_A", "A_to_L")]
        (contrast,) = (
            r
            for r in e03["order_contrasts"][model]
            if r["variant"] == variant and r["left"] == "L_to_A" and r["right"] == "A_to_L"
        )
        sizes.add(contrast["n"])
        delta = (contrast["left_only"] - contrast["right_only"]) / contrast["n"]
        if not (
            math.isclose(contrast["raw_difference"], delta)
            and math.isclose(forward - reverse, 100 * delta)
        ):
            raise ValueError(f"Paired Raw difference mismatch for {model}/{variant}")
        return forward, reverse

    curves = {}
    for variant, name in ((V4, "V4"), (V6, "V6")):
        fwd, rev = zip(*(orders(m, variant) for m in cohorts))
        curves[name + "_L_to_A"], curves[name + "_A_to_L"] = fwd, rev
    for arm in ("L_to_L", "A_to_A"):
        curves["V4_" + arm] = [score(m, V4, arm) for m in cohorts]
    pairs = [orders(m, V4) for m in CONTROLS]
    (n,) = sizes
    (chance,) = floors
    fp = e03["fixedpoint"]["A_to_L"]
    raw = fp["statistics"]["digit_slot"]["raw"]
    series = []
    for metric in ("adjacent_cosine", "relative_l2_drift"):
        steps = raw[metric]
        if len(steps) != PASSES[-1] - 1 or any(r["n"] != fp["n"] for r in steps):
            raise ValueError(f"Check the adjacent-pass sample for {metric}")
        series.append([r["mean"] for r in steps])
    return Reversal(curves, pairs, n, 100 * chance, *series, fp["n"])


FORWARD, REVERSE = "V4_L_to_A", "V4_A_to_L"
EASY, HARD = "V4_L_to_L", "V4_A_to_A"
