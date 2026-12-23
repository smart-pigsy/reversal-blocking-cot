"""Data selection and consistency checks adapted from the original figures."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from . import SUMMARY

SOURCE = SUMMARY / "interventions.json"

STYLES = ("clean_2shot", "assert_2shot")
OPS = (
    (
        "floordiv_2",
        "mul_const2",
        "mod_only_m7",
        "add_2d_carry",
        "mod_add_m23",
        "mod_add_m7",
        "mul_mod_m23",
    ),
    (
        "add_2d_carry",
        "mod_add_m23",
        "bitwise_xor_4b",
        "add_2d_carry_double",
        "mod_add_m23_double",
        "mod_add_m7",
        "mul_mod_m23",
    ),
)
BASELINE, ORACLE = "baseline_p10", "oracle_assert_p10"
CONTROL = ("core_L17_soft_reset", "naive_coda_moe_in_core")
MAIN = ("coda_soft_dyn_reset", "pure_weight_chip_auto_gated")


@dataclass(frozen=True)
class Result:
    op: str
    baseline: float
    control: float | None
    main: float
    oracle: float

    @property
    def gain(self):
        return self.main - self.baseline


@dataclass(frozen=True)
class Protocol:
    prelude: int
    core: int
    passes: int
    coda: int
    layers: int
    entropy: float
    last_read: int
    chip_passes: tuple[int, int]
    n: int

    @property
    def exit_layer(self):
        return self.prelude + self.core - 1


def chip_schedule(results):
    """Infer the shared single-wall and double-wall firing times from every trial."""
    schedules = {1: set(), 2: set()}
    for op in OPS[1]:
        arm = results[op][STYLES[1]][MAIN[1]]
        passes = []
        for wall in arm["walls"]:
            dist = wall["pass_distribution"]
            if len(dist) != 1 or sum(dist.values()) != arm["n"] or wall["triggered"] != arm["n"]:
                raise ValueError(f"No common Auto-Chip firing time for {op}")
            passes.append(int(next(iter(dist))))
        schedules[1 + op.endswith("_double")].add(tuple(passes))
    (single,), (double,) = schedules[1], schedules[2]
    if len(double) != 2 or single != double[:1] or double[0] >= double[1]:
        raise ValueError("Check Auto-Chip chronology")
    return double


def measurements():
    """Read final evaluation arms only. Audit numerators and paired differences."""
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    cfg, results = data["dynamic"], data["results"]
    reference = results[OPS[0][0]][STYLES[0]][BASELINE]
    depth, passes = reference["layer_counts"], data["runtime"]["passes"]
    p = Protocol(
        depth["prelude"],
        depth["core"] // passes,
        passes,
        depth["final_coda"],
        cfg["serial_layers"],
        cfg["coda_entropy_max"],
        cfg["coda_last_visit"],
        chip_schedule(results),
        reference["n"],
    )
    if (p.prelude, p.core, p.passes, p.coda, p.exit_layer, p.n) != (6, 12, 10, 6, 17, 100):
        raise ValueError("Unexpected varloop architecture or evaluation size")
    if (
        p.layers != p.prelude + passes * p.core + p.coda
        or p.last_read != passes - 1
        or p.chip_passes[1] > cfg["auto_last_visit"]
        or not all(c["bit_identical"] and c["max_abs_diff"] == 0 for c in data["verify_native"])
    ):
        raise ValueError("Check layer budget, visit schedule and native replay")
    columns = []
    for side, style in enumerate(STYLES):
        rows = []
        for i, op in enumerate(OPS[side]):
            arms = results[op][style]
            ctrl, main = CONTROL[side], MAIN[side]
            if (ctrl in arms) != (side == 0 or i < 2):
                raise ValueError(f"Check availability of {op}/{style}/{ctrl}")

            def percent(arm):
                d = arms[arm]
                rate = d["accuracy"]
                if (
                    d["n"] != p.n
                    or d["style"] != style
                    or d["core_passes"] != passes
                    or not 0 <= rate <= 1
                    or not math.isclose(rate * p.n, d["correct"])
                ):
                    raise ValueError(f"Invalid result for {op}/{style}/{arm}")
                return rate * 100

            row = Result(
                op,
                percent(BASELINE),
                percent(ctrl) if ctrl in arms else None,
                percent(main),
                percent(ORACLE),
            )
            pair = data["paired"][f"{op}/{style}/{BASELINE}->{main}"]
            if not (
                math.isclose(row.gain, pair["delta_pp"], abs_tol=1e-9)
                and math.isclose(row.gain, 100 * (pair["gains"] - pair["losses"]) / p.n, abs_tol=1e-9)
            ):
                raise ValueError(f"Invalid matched effect for {op}/{style}")
            d = arms[main]
            if side and (
                d["executed_layers"],
                d["inflight_coda_layers"],
                d["prelude_bridge_layers"],
                d["extra_moe_calls"],
            ) != (p.layers, 0, 0, 0):
                raise ValueError(f"Check Auto-Chip depth and Coda calls for {op}")
            rows.append(row)
        columns.append(rows)
    return p, columns
