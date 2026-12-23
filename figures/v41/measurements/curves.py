"""Data selection and consistency checks adapted from the original figures."""

from __future__ import annotations

import json
import math

from . import SUMMARY

SOURCE = SUMMARY / "varloop.json"
PASSES = (1, 3, 5, 10)
HOPS = (1, 2, 3, 4)
PRELUDE, CORE, CODA = 6, 12, 6

Curves = dict[str, dict[int, list[float]]]


def load_curves() -> tuple[Curves, int]:
    """Use Raw as reported for every pass, direction and hop count. No pooling."""
    behavior = json.loads(SOURCE.read_text(encoding="utf-8"))["behavior"]
    sizes = set()
    curves = {order: {k: [] for k in HOPS} for order in ("EA", "AE")}
    for p in PASSES:
        cells = behavior[f"varloop_p{p}"]["cells"]
        for k in HOPS:
            for order, series in curves.items():
                row = cells[f"add_2d_carry/k{k}"][order]
                sizes.add(row["n"])
                raw = row["Raw"]
                if not (
                    row["n"] == 100
                    and 0 <= raw <= 1
                    and math.isclose(raw, row["hits"] / row["n"], abs_tol=1e-12)
                ):
                    raise ValueError(f"Inconsistent Raw or denominator at p={p}, k={k}, {order}")
                series[k].append(raw * 100)
    (n,) = sizes
    return curves, n
