"""Frozen grid, answer semantics and offline shortcut predictors."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from core.prompt import render_prompt, assert_empty_thinking, EMPTY_THINK

SHOTS = 3
FSM, TREE, PARITY, LOOKUP = "fsm_2d_named", "minmax_tree", "parity_to_lookup", "pure_lookup"
CELLS = tuple(
    [f"{op}/k{k}" for op in (FSM, TREE) for k in range(1, 5)]
    + [cell for d in range(2, 5) for cell in (f"{PARITY}/parity_L{d - 1}", f"{LOOKUP}/lookup_k{d}")]
)
BATCH_SIZES = dict(varloop_p1=8, varloop_p3=4, varloop_p5=8, varloop_p10=4, qwen38_t1=2, gemma4_26b_a4b=8)
COHORTS = {f"varloop_p{p}": ("varloop", p) for p in (1, 3, 5, 10)}
COHORTS |= {"qwen38_t1": ("qwen38", 1), "gemma4_26b_a4b": ("gemma4_26b_a4b", 1)}
MODELS = ("varloop", "qwen38", "gemma4_26b_a4b")
FSM_KEYS = tuple(map(tuple, ("ABCD", "EFGH", "JKLN", "PQRS")))
FSM_INDEX = {key: i for keys in FSM_KEYS for i, key in enumerate(keys)}
LOOKUP_KEYS = tuple(tuple(f"{prefix}{i}" for i in range(6)) for prefix in "ABCD")
RULES = {
    FSM: "Apply steps in ascending order (Step 1 to Step {k}). In Step j, update s = Mj[s][aj] (0-based index aj). Output only the final integer.",
    TREE: "Evaluate levels from 1 upwards. Each pair feeds the indicated max or min. Output only the final integer.",
    PARITY: "Apply steps in ascending order. x % 2 is 0 for even x and 1 for odd x. Output only the final integer.",
    LOOKUP: "Apply steps in ascending order. T[x] looks up x in dictionary T. Output only the final integer.",
}


def cell_of(row):
    return f"{row['op']}/{row['arm']}"


def by_cell(rows):
    groups = {cell: [] for cell in CELLS}
    for row in rows:
        groups[cell_of(row)].append(row)
    return groups


def namespace_groups(row):
    if row["op"] == FSM:
        return [list(matrix) for _, matrix in row["steps"]] + [row["domain"]]
    if row["op"] == TREE:
        return []
    tables = [table for kind, table in row["steps"] if kind == "lookup"]
    return [list(table) for table in tables] + [sorted(tables[-1].values())]


def render(row, examples, family, renderer):
    rule = RULES[row["op"]].format(k=row["k"])
    first = examples[0] | {"statement": rule + "\n" + examples[0]["statement"]}
    text = render_prompt(row, [first, *examples[1:]], family, tokenizer=renderer)
    wrapper = "Give one integer.\n\nProblem: "
    assert text.count(rule) == 1 and text.count(wrapper) == SHOTS + 1
    text = text.replace(wrapper, "")
    assert_empty_thinking(text)
    ordered = [text.index(r["statement"]) for r in [*examples, row]]
    assert ordered == sorted(set(ordered))
    assert text.count("Answer: ") == SHOTS + 1 and text.endswith("Answer: ")
    if family == "inkling":
        assert text.count("Thinking effort level: 0") == 1
    if family == "qwen":
        assert text.count(EMPTY_THINK) == SHOTS + 1
    return text
