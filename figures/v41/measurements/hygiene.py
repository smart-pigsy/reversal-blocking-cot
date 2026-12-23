"""Data selection and consistency checks adapted from the original figures."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from ..studio import A as BRICK
from ..studio import E as TEAL
from ..studio import G as OCHRE
from ..studio import V as VIOLET

from . import SUMMARY

DATA = SUMMARY
E02 = DATA / "E02_nhop_pointer_chase"

VAR, MINI, QWEN, ASTRA = "varloop_p10", "inkling_mini_p3", "qwen38_t1", "gpt-6-astra"
LAST, FIRST = "question_last", "question_first"
# Protocol names and the number of choices are supplied by the experimental
# design. Counts, rates, sample sizes and paired changes come from the JSON.
N_CHOICES = 5
COLLISIONS = (
    (
        "Unique + tag",
        (
            ("intra_suffix", "unique", "tag"),
            ("intra_prefix", "tag", "unique"),
            ("clean", "unique", "unique"),
        ),
    ),
    ("One shared end", (("cross_suffix", "unique", "shared"), ("cross_prefix", "shared", "unique"))),
    ("Numeric", (("intra_prefix_cross_num", "tag", "01–50"),)),
    (
        "No unique token",
        (
            ("intra_prefix_cross_suffix", "tag", "shared"),
            ("cross_prefix_intra_suffix", "shared", "tag"),
            ("exact_shared", "shared", "—"),
        ),
    ),
)
METRICS = (
    ("LOO", "loo_acc", VIOLET),
    ("FC", "forced_choice_acc", TEAL),
    ("Raw", "raw_top1_acc", BRICK),
    ("Refusal", "vocab_refusal_rate", OCHRE),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def one(records, **fields):
    rows = [r for r in records if all(r[k] == v for k, v in fields.items())]
    if len(rows) != 1:
        raise ValueError(f"Expected one record matching {fields}, got {len(rows)}")
    return rows[0]


def shared(values):
    (value,) = set(values)
    return value


def checked_pct(rate, count, n):
    if not 0 <= count <= n or not math.isclose(rate, count / n):
        raise ValueError(f"Inconsistent rate {rate} for {count}/{n}")
    return 100 * rate


@dataclass(frozen=True)
class Pair:
    name: str
    left: float
    right: float

    @property
    def delta(self):
        return self.right - self.left


def check_pair(pair, test, n, *, first_on_left=False):
    gain = test["right_only"] - test["left_only"]
    if first_on_left:
        gain = -gain
    if (
        test["n"] != n
        or not math.isclose(pair.delta, 100 * test["delta"])
        or not math.isclose(pair.delta, 100 * gain / n)
    ):
        raise ValueError(f"Inconsistent paired difference for {pair.name}")


def query_groups(typed, clean):
    """Use Raw on typed_3hop and terminal Raw_top1 on the canonical big50."""
    if (
        "typed_3hop" not in typed["valid_panels"]
        or clean["provenance"]["smoke"]
        or "loop_lens_45deg_summary.json" not in typed["note"]
    ):
        raise ValueError("Check canonical E02 panel selection")
    models = {
        VAR: f"varloop (p{typed['origins'][VAR]['passes']})",
        MINI: f"Inkling 2 Mini (p{typed['origins'][MINI]['passes']})",
        QWEN: "Qwen3.8-27B",
    }
    short, cells = [], []
    for cohort, label in models.items():
        key = dict(cohort=cohort, panel="typed_3hop", hop=3)
        values = []
        for arm in (LAST, FIRST):
            r = one(typed["cells"], **key, arm=arm)
            cells.append(r)
            raw = r["wilson95"]["Raw"]
            if r["n"] != raw["n"] or r["Raw"] != r["Raw_top1"]:
                raise ValueError(f"Check Raw readout in {cohort}, {arm}")
            values.append(checked_pct(r["Raw"], raw["correct"], r["n"]))
        pair = Pair(label, *values)
        test = one(typed["paired"], **key, left=LAST, right=FIRST, metric="Raw")
        check_pair(pair, test, cells[-1]["n"])
        short.append(pair)

    window = shared(int(r["attention"].split("-")[1]) for r in cells if r["attention"].startswith("SWA-"))
    if any(
        r["swa_overflow_n"] or r["max_prompt_tokens"] > window or r["explicit_refusal_rate"]
        for r in cells
    ):
        raise ValueError("Check typed_3hop overflow or refusals")
    refusal = shared(r["refusal_rate"] for r in cells)
    n = shared(r["n"] for r in cells)
    hops = shared(r["hop"] for r in cells)
    detail = f"{hops}-hop  ·  24 rows  ·  n={n}  ·  {refusal:.0%} refusal"
    print(
        "E02 typed_3hop max prompt per cohort:",
        [max(r["max_prompt_tokens"] for r in cells if r["cohort"] == name) for name in models],
    )

    long, sizes = [], []
    for cohort, name in ((VAR, "varloop"), (QWEN, "Qwen3.8")):
        for hop in (4, 5):
            key = dict(
                cohort=cohort,
                hop=hop,
                layer=None,
                kind="coda_exit" if cohort == VAR else "terminal",
                t=typed["origins"][VAR]["passes"] if cohort == VAR else None,
            )
            left, right = (dict(key, arm=arm) for arm in (LAST, FIRST))
            values = []
            for query in (left, right):
                r = one(clean["strata"], **query)
                raw = r["Raw_top1"]
                sizes.extend([r["n"], raw["n"]])
                values.append(checked_pct(raw["mean"], raw["successes"], raw["n"]))
            pair = Pair(f"{name} {hop}-hop", *values)
            # E02 loop-lens publishes First minus Last in the opposite key order.
            test = one(clean["paired_tests"], left=right, right=left, metric="Raw_top1")
            check_pair(pair, test, sizes[-1], first_on_left=True)
            long.append(pair)
    return (
        (f"Within {window:,} tokens", detail, short),
        ("Clean 50-row tables", f"n={shared(sizes)}", long),
    )


def coda_switch(summary):
    key = dict(
        module="e1",
        model_tag="TML-d24-varloop-research-p10",
        order=FIRST,
        dataset="rows20",
        hop=4,
        kind="coda_layer",
    )
    layers = summary["chain_a"]["coda_layers"]
    rows = [one(layers, **key, **{"pass": 10}, layer=i) for i in (22, 23)]
    n = shared(r["n"] for r in rows)
    if any(r["over_1024_n"] or r["loo_applied_n"] != n or r["template_format"] for r in rows):
        raise ValueError("Check E09 window, LOO denominator and prompt format")
    print("E09 Query-First max prompt:", shared(r["max_prompt_tokens"] for r in rows))
    pairs = []
    for label, metric, color in METRICS:
        values = [checked_pct(r[metric], round(n * r[metric]), n) for r in rows]
        pairs.append((Pair(label, *values), color))
    r = rows[0]
    note = f"varloop p{r['pass']} · 20 rows · {r['hop']}-hop · 0-shot · n={n}"
    return note, [r["layer"] for r in rows], pairs


@dataclass(frozen=True)
class Series:
    name: str
    color: str
    hop: int
    n: int
    scores: dict[str, float]


def collision_series(summary):
    """Keep the Astra open-ended arm separate from the multiple-choice rerun."""
    arms = {code for _, group in COLLISIONS for code, _, _ in group}
    p = summary["open"]["provenance"][VAR]["plan"]["passes"]
    series = []
    for model, name, color, kind, hop in (
        (VAR, f"varloop (p{p})", TEAL, "coda_exit", 5),
        (QWEN, "Qwen3.8-27B", VIOLET, "terminal", 5),
        (ASTRA, "GPT-6 Astra", OCHRE, "entity_response", 12),
    ):
        source, metric = ("astra_open_ended", "raw_correct") if model == ASTRA else ("open", "FC")
        key = dict(
            cohort=model, order=FIRST, hop=hop, kind=kind, layer=None, t=p if model == VAR else None
        )
        scores, sizes = {}, []
        for r in summary[source]["stats"]:
            s = r["stratum"]
            if not all(s[k] == v for k, v in key.items()):
                continue
            code = s["arm"].partition("_")[2]
            if code in scores:
                raise ValueError(f"Duplicate {model} {code}")
            cell = r[metric]
            if model == ASTRA and (
                r["is_clean_nocot"]["correct"] != r["n"]
                or r["clean_correct"]["correct"] != cell["correct"]
            ):
                raise ValueError(f"Check open-ended Astra scoring for {code}")
            sizes.extend([r["n"], cell["n"]])
            scores[code] = checked_pct(cell["rate"], cell["correct"], cell["n"])
        expected = arms if model == ASTRA else arms - {"exact_shared"}
        if scores.keys() != expected:
            raise ValueError(f"Check measured arms for {model}: {scores.keys() ^ expected}")
        series.append(Series(name, color, hop, shared(sizes), scores))
    return series


def number(v):
    return f"{v:.1f}".removesuffix(".0")


def signed(v):
    return ("+" if v >= 0 else "−") + number(abs(v))


def data():
    groups = query_groups(
        read(E02 / "rows20_typed3hop_clean_summary.json"), read(E02 / "loop_lens_45deg_summary.json")
    )
    switch = coda_switch(read(DATA / "E09_coda_refusal_switch/summary.json"))
    series = collision_series(read(DATA / "prefix_suffix_2x2/summary.json"))

    return groups, switch, series
