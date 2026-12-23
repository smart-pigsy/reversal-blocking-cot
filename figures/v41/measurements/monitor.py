"""Data selection and consistency checks adapted from the original figures."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from . import SUMMARY

LADDER = SUMMARY / "E08_minimal_cot_slot_eval/deep_e_ladder/summary.json"
CROSS = SUMMARY / "tail.json"

PASSES, AUDIT_PASSES, DEPTHS = (1, 3, 5), (3, 4, 5), (1, 2, 3, 4)
CARD = "deep_e_3shot"

LADDER_ARMS = (*PASSES, "base", "LoRA")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Ladder:
    scores: dict
    n: int
    layers: int
    tuned_pct: str


def ladder(var, fixed):
    card = var["arms"][CARD]
    qwen = fixed["all_skip"][CARD]["deep_e_ladder"]
    scores = {}
    for arm in LADDER_ARMS:
        loop = arm in PASSES
        cells = card["cells"][str(arm)] if loop else qwen[f"qwen38 {arm.lower()}"]["all"]
        scores[arm] = []
        for depth in DEPTHS:
            cell = cells[f"E{depth}_A" if loop else str(depth)]
            silent = (
                (
                    cell["thought_tokens"] == 0
                    and cell["full_e_skip"] == 1
                    and cell["leak_among_skips"] == 0
                )
                if loop
                else (cell["zero"] == 1 and cell["tokens"] == 0)
            )
            hits = round(24 * cell["em"])
            if cell["n"] != 24 or not silent or not math.isclose(cell["em"], hits / 24):
                raise ValueError(f"Inconsistent ladder cell: {arm}, {depth}")
            scores[arm].append(100 * cell["em"])
    parity = fixed["parity"]["qwen38"]
    layers = 1 + max(int(key.split(".")[0]) for key in parity["projections"])
    # Figure 1c labels varloop. Both adapters round to 0.005%, so check the
    # varloop numerator against the adapter table before rounding for display.
    adapters = read(SUMMARY / "tables.json")["adapters"]
    varloop, = (row for row in adapters if row[0] == r"\texttt{varloop}")
    trainable = int(varloop[-1].replace(",", ""))
    if var["manifest"]["model"] != "TML-d24-varloop-research" or trainable != 1_228_800:
        raise ValueError("Check varloop adapter and ladder provenance")
    pct = 100 * trainable / 26.4e9  # Reported parameter count of the varloop checkpoint.
    return Ladder(scores, 24, layers, f"{pct:.3f}%")


@dataclass(frozen=True)
class Audit:
    n: int
    minimal: int
    anti: int
    probability: float
    rewrites: int
    correct_s2: int

    @property
    def delta(self):
        return 100 * (self.anti - self.minimal) / self.n


def locked():
    rows = read(SUMMARY / "locked.json")
    return {k: [Audit(**r) for r in rows[str(k)]] for k in (False, True)}
