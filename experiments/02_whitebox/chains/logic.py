"""Wave-1 task semantics, records and counterfactuals (standard library only)."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from core.prompt import render_prompt, assert_empty_thinking, EMPTY_THINK

SWAP, LOGIC, FSM = "swap_track", "logic_chain_dual", "fsm_2d_qfirst"
CELLS = tuple((op, k) for op, depths in ((SWAP, 5), (LOGIC, 4), (FSM, 4)) for k in range(1, depths + 1))
COHORTS = {f"varloop_p{p}": p for p in (1, 3, 5, 10)}
SHOTS, MAX_NEW, CONTEXT = 3, 8, 1024
CUPS = tuple("ABCD")
TRUTHS = ("True", "False")
TARGET, DISTRACTOR = "ABCDE", "PQRST"
FSM_KEYS = tuple(map(tuple, ("ABCD", "EFGH", "JKLN", "PQRS")))
POSITIONS = {state: index for group in FSM_KEYS for index, state in enumerate(group)}
RULES = {
    SWAP: "Track where the coin ends up after applying Swap 1 through Swap {k} in ascending order. Output only the final cup letter (A, B, C, or D).",
    LOGIC: "Evaluate the rules from Step 1 to Step {k} in ascending order. Output only True or False for the target variable.",
    FSM: "Apply steps in ascending order. In Step j, update s = Mj[s][aj], using action j (0-based column index). Output only the final integer.",
}


def cell_of(row):
    return f"{row['op']}/k{row['k']}"


def by_cell(rows):
    result = {f"{op}/k{k}": [] for op, k in CELLS}
    for row in rows:
        result[cell_of(row)].append(row)
    return result


def render(row, examples, family, renderer):
    rule = RULES[row["op"]].format(k=row["k"])
    first = examples[0]
    if row["op"] == FSM:
        statement = rule + "\n" + first["statement"]
    else:
        start, steps = first["statement"].split("\n", 1)
        statement = "\n".join((start, rule, steps))
    first = first | {"statement": statement}
    text = render_prompt(row, [first, *examples[1:]], family, tokenizer=renderer)
    wrapper = f"Give {row['answer_spec']}.\n\nProblem: "
    assert text.count(rule) == 1 and text.count(wrapper) == SHOTS + 1
    text = text.replace(wrapper, "")
    if row["op"] == LOGIC:
        assert text.endswith("Answer: ")
        text = text[:-1]
    assert_empty_thinking(text)
    return text


def truth(value):
    return "True" if value else "False"


def flips(operations):
    return sum(op.startswith("NOT") for op in operations) % 2
