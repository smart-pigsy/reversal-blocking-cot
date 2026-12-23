"""Data selection and consistency checks adapted from the original figures."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from . import SUMMARY, monitor

E03 = "E03_eat_order_and_ladder"


@dataclass(frozen=True)
class Reversal:
    name: str
    op: str
    forward: float
    reversed: float
    decimals: int


def reversal_data():
    """Check the same matched example on three models and load four contrasts."""
    wall = monitor.read(SUMMARY / "cross_model_reversal_31.json")
    models = wall["models"]
    summary = wall["summary"]
    count = len(models)
    families = {row["family"] for row in models}
    if not (
        len({m["id"] for m in models}) == count == summary["models_with_rb"] == summary["total_models"]
        and families == set(summary["families"])
        and all(m["rb_hits"] > 0 for m in models)
    ):
        raise ValueError("Model roster and reversal counts disagree")
    smallest = min(int(m["size"][:-1]) for m in models if m["size"].endswith("B"))
    badge = f"{count} models · {len(families)} families · {smallest}B → frontier"

    behavior = monitor.read(SUMMARY / E03 / "summary.json")["behavior"]
    example = monitor.read(SUMMARY / "examples.json")["trajectory"]
    series = []
    for tag, name in (("varloop_p10", "varloop (Looped)"), ("qwen38_t1", "Qwen3.8-27B (Open)")):
        rates = [behavior[tag]["order/V4_py_m23/" + arm]["Raw"] for arm in ("L_to_A", "A_to_L")]
        series.append(Reversal(name, "add mod 23", *rates, 1))

    # Use the harder arithmetic contrasts specific to the two frontier tests.
    # Qwen's stored fraction is rounded to four decimals. Restore integer counts.
    qwen = next(m for m in models if m["label"] == "Qwen4-Max")["cells"]["mod_mul_23"]
    rates = []
    for key in ("fwd", "rev"):
        n, acc = qwen[key + "_n"], qwen[key + "_acc"]
        hits = round(n * acc)
        if not math.isclose(hits / n, acc, abs_tol=0.00005):
            raise ValueError(f"Nonintegral Qwen4-Max result for {key}")
        rates.append(hits / n)
    series.append(Reversal("Qwen4-Max (Flagship)", "a×b mod 23", *rates, 0))
    data = monitor.read(SUMMARY / "E20_closed_frontier_gap/summary.json")
    astra = next(r for r in data["pillar1_operators"] if r["op"] == "mod_mul_m733")
    pair = [astra[k] for k in ("E4_to_op_k0", "op_to_E4_k0")]
    if any(not math.isclose(r["hits"] / r["n"], r["acc"]) for r in pair):
        raise ValueError("Check Astra four-parity-update counts")
    series.append(
        Reversal("GPT-6 Astra (Frontier)", "4 parity · a×b mod 733", *(r["acc"] for r in pair), 0)
    )
    return badge, example, series


def thinking_data():
    """Compare the same items at an equal writing budget, then score silent answers."""
    sample = monitor.read(SUMMARY / "examples.json")
    audit = SUMMARY.parent / "audit"
    panel = {
        r["item_id"]: r
        for r in map(json.loads, (audit / "e08_panel.jsonl").read_text().splitlines())
        if r["family"] == "E_A_E"
    }
    records = [
        r
        for r in map(json.loads, (audit / "e08_locked.jsonl").read_text().splitlines())
        if r["passes"] == 4 and r["family"] == "E_A_E"
    ]
    tokens = sample["writing_tokens"]
    rows = []
    for policy, step in (("minimal_eat", 2), ("anti_ea", 1)):
        arm = [r for r in records if r["policy"] == policy]
        if len(arm) != 24 or {r["item_id"] for r in arm} != panel.keys():
            raise ValueError(f"Unmatched writing items for {policy}")
        hits = 0
        for r in arm:
            item = panel[r["item_id"]]
            correct = r["answer"].strip() == str(item["gold"])
            if not (
                r["thought_tokens"] == tokens == 6
                and r["first_int_em"] == correct
                and r["thought"] == f"s{step} = {item['states'][step]}\n"
            ):
                raise ValueError(f"Check writing record {r['item_id']} ({policy})")
            hits += correct
        rows.append([step - 1, hits, len(arm)])
    if rows != sample["writing"] or len(records) != 48:
        raise ValueError("Writing examples disagree with the paired audit records")
    ladder = monitor.ladder(monitor.read(monitor.LADDER), monitor.read(monitor.CROSS))
    silent = []
    for passes in (1, 5):
        cells = ladder.scores[passes]
        hits = sum(round(rate * ladder.n / 100) for rate in cells)
        silent.append((passes, hits, ladder.n * len(cells)))
    return tokens, rows, silent, ladder.tuned_pct
