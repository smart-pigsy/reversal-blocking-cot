"""Validated layer trajectories and chain counts for Sections 3 and 4."""

from __future__ import annotations

import json
import math
import numpy as np
from paths import SUMMARY

PROBE = SUMMARY / "nonloop.json"
DORY = SUMMARY / "dory.json"
BLUE, TEAL, RED, ORANGE = "#1F5A96", "#1B8A7A", "#C94038", "#D97B29"
GRAY, INK, LIGHT = "#6B7280", "#111827", "#E4E8EE"
MODELS = {
    "qwen38": ("Qwen3.8-27B", "linear-hybrid"),
    "gemma4": ("Gemma-4-26B-A4B", "pure attn"),
}
A_OPS = ("mod_only_m7", "sub_2digit", "mod_add_m23", "mod_add_m37", "bitwise_xor_4b")
E_STYLES = {
    "compare_gt": dict(color="#309F92", lw=1.45, ls=(0, (2.5, 1.7))),
    "fsm_2d": dict(color="#4B97D3", lw=1.55, ls="-"),
    "lookup_dict": dict(color=BLUE, lw=1.85, ls="-"),
}
MEAN_STYLE = dict(color=RED, lw=2.2, ls="-")
TASKS = {"fsm_2d_named": "fsm_2d", "minmax_tree": "Alternating max/min"}
LENGTHS = (1, 2, 3, 4)
SERIES = {
    "varloop_p10": ("varloop p1→10", RED),
    "dory_p8": ("Dory-4B p1→8", ORANGE),
    "qwen38_t1": ("Qwen3.8-27B", BLUE),
    "gemma4_26b_a4b": ("Gemma-4-26B-A4B", TEAL),
}
LOOP_BASE = {
    "varloop_p10": ("varloop_p1", ("varloop_p3", "varloop_p5"), "#F5D0CD", "#8F1D18"),
    "dory_p8": ("dory_p1", ("dory_p2", "dory_p4"), "#FBE0C4", "#92400E"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def probe_results():
    """Use the unmodified per-layer digit_slot skill, including negative values."""
    data = read(PROBE)
    probes = data["probes"]
    threshold = probes["threshold"]
    if threshold != 0.5 or probes["qwen_rbf_max_abs_diff"] != 0:
        raise ValueError("Check digit probe threshold and frozen-activation parity")
    results = {}
    for model in MODELS:
        layers = data["protocol"][model]["layers"]
        curves, first = {}, {}
        for op in (*A_OPS, "floordiv_2", "mul_const7", "add_2d_carry", *E_STYLES):
            trace = probes["operators"][op][model]["rbf"]["digit_slot"]["trajectory"]
            if [r["layer"] for r in trace] != list(range(layers)):
                raise ValueError(f"Invalid layer sequence for {model}/{op}")
            skill = np.array([r["skill"] for r in trace], dtype=float)
            if not np.isfinite(skill).all():
                raise ValueError(f"Nonfinite score in {model}/{op}")
            first[op] = int(np.flatnonzero(skill >= threshold)[0])
            summary = data["comparison"][op][model]["rbf"]["digit_slot"]
            if (first[op], skill.argmax()) != (summary["first_ge_05"], summary["peak_layer"]):
                raise ValueError(f"RBF summary mismatch for {model}/{op}")
            curves[op] = skill
        depth = 100 * np.arange(layers) / (layers - 1)
        results[model] = (depth, curves, first["lookup_dict"])
    return results


def chain_results():
    """Validate the Dory and reference cohort counts."""
    data = read(DORY)
    cells = data["chains"]
    counts = {}
    dory_passes = {"dory_p1": "1", "dory_p2": "2", "dory_p4": "4", "dory_p8": "8"}
    all_models = (*SERIES, "varloop_p1", "varloop_p3", "varloop_p5", "dory_p1", "dory_p2", "dory_p4")
    for task in TASKS:
        for k in LENGTHS:
            cell = cells[f"{task}/k{k}"]
            for model in all_models:
                if model in dory_passes:
                    p_str = dory_passes[model]
                    raw = cell["dory"][p_str]["Raw"]
                    if not math.isclose(raw["rate"], raw["count"] / raw["n"]):
                        raise ValueError(f"Dory p{p_str} rate mismatch for {task}/k{k}")
                else:
                    raw = cell["reference"][model]["Raw"]
                if raw["n"] != 30 or not 0 <= raw["count"] <= raw["n"]:
                    raise ValueError(f"Invalid sample for {model}/{task}/k{k}")
                counts[model, task, k] = (raw["count"], raw["n"])

    protocol = read(SUMMARY / "chain_protocol.json")
    return counts, protocol["chance"], protocol["shots"]
