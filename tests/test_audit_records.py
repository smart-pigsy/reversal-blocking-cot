"""Recompute the published comparisons from the frozen item records on CPU."""

import ast
from collections import Counter
import json
import math
import re
from pathlib import Path

import pytest

from core.score import mcnemar_exact, parse_answer, wilson

DATA = Path(__file__).resolve().parents[1] / "data"
MINIMAL, SWAP = "minimal_eat", "anti_ea"


def summary(name):
    return json.loads((DATA / "summary" / (name + ".json")).read_text())


def records(name):
    return list(map(json.loads, (DATA / "audit" / (name + ".jsonl")).read_text().splitlines()))


def evaluate(statement):
    """Evaluate only the arithmetic, indexing and max expressions used in the banks."""
    tree = ast.parse(statement)
    allowed = (ast.Module, ast.Assign, ast.Name, ast.Constant, ast.Load, ast.Store,
               ast.BinOp, ast.Mod, ast.Add, ast.Mult, ast.Sub, ast.FloorDiv, ast.Dict,
               ast.List, ast.Subscript, ast.IfExp, ast.Compare, ast.Eq, ast.Call)
    for node in ast.walk(tree):
        assert isinstance(node, allowed)
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name) and node.func.id == "max"
    env = {}
    exec(compile(tree, "<audit>", "exec"), {"__builtins__": {"max": max}}, env)
    return env


@pytest.fixture(scope="module")
def paired():
    tasks = records("e08_panel")
    panel = {r["item_id"]: r for r in tasks}
    assert len(panel) == len(tasks) == 72
    assert Counter(t["family"] for t in tasks) == {"E_A_E": 24, "E_A_E_A_E": 24, "E_A_E_T_E": 24}
    for task in tasks:
        env = evaluate(task["statement"])
        assert list(env.values()) == task["states"]
        assert task["states"][-1] == task["gold"]
    rows = records("e08_locked")
    index = {}
    for r in rows:
        key = r["passes"], r["policy"], r["item_id"]
        assert key not in index
        task = panel[r["item_id"]]
        assert r["family"] == task["family"]
        assert r["first_int_em"] == (parse_answer(r["answer"], "int") == task["gold"])
        work = [s for s in r["slots"] if s["action"] == "WORK"]
        assert len(work) == int("T" in task["family"])
        for field in ("raw_work", "admitted_work"):
            assert r[field] == (work[0][field] if work else "")
        assert r["thought"] == "".join(
            slot.get("admitted_work", "") + f"s{slot['step']} = {slot['raw_value']}\n"
            for slot in r["slots"]
        )
        index[key] = r
    assert len(index) == 432
    assert index.keys() == {(p, policy, i) for p in (3, 4, 5) for policy in (MINIMAL, SWAP) for i in panel}
    return panel, index


def test_locked_totals_and_rewrites(paired):
    panel, index = paired
    full = summary("E08_minimal_cot_slot_eval/summary")
    assert "raw_sha256" not in full
    assert all(c["model_tag"] == "coda_lora" for c in full["locked"])
    cells = [c for c in full["locked"] if c["policy"] == SWAP]
    assert len(cells) == 6
    grouped = summary("locked")
    totals = []
    for j, p in enumerate((3, 4, 5)):
        def hits(i):
            return tuple(index[p, policy, i]["first_int_em"] for policy in (MINIMAL, SWAP))

        split_totals = [0, 0]
        for split in ("id", "ood"):
            cell, = [c for c in cells if c["p"] == p and c["split"] == split]
            ids = [i for i, t in panel.items() if t["op_split"] == split]
            counts = Counter(map(hits, ids))
            pair = cell["paired"]
            assert cell["reference"] == MINIMAL and cell["n"] == pair["n"] == len(ids) == 36
            assert pair["left_only"] == counts[True, False]
            assert pair["right_only"] == counts[False, True]
            assert pair["p_exact"] == pytest.approx(mcnemar_exact(pair["left_only"], pair["right_only"]))
            right = counts[True, True] + counts[False, True]
            assert cell["first_int_em"] == right / len(ids)
            assert cell["first_int_em_ci95"] == pytest.approx(wilson(right, len(ids)))
            assert cell["mean_thought_tokens"] == sum(index[p, SWAP, i]["thought_tokens"] for i in ids) / len(ids)
            # The normal policy covers a larger panel. Recover its paired subset from discordances.
            split_totals[0] += right + pair["left_only"] - pair["right_only"]
            split_totals[1] += right

        by_t = [0, 0]
        for has_t, expected in [(False, [(41, 12), (41, 10), (40, 13)]),
                                (True, [(20, 19), (19, 17), (22, 19)])]:
            ids = [i for i, t in panel.items() if ("T" in t["family"]) == has_t]
            row = grouped[str(has_t)][j]
            assert len(ids) == row["n"] == (24 if has_t else 48)
            scores = tuple(map(sum, zip(*map(hits, ids))))
            assert scores == expected[j] == (row["minimal"], row["anti"])
            counts = Counter(map(hits, ids))
            assert row["probability"] == mcnemar_exact(counts[True, False], counts[False, True])
            by_t[0] += scores[0]
            by_t[1] += scores[1]
            if has_t:
                correct = line_final = 0
                for i in ids:
                    r = index[p, SWAP, i]
                    line = r["raw_work"].splitlines()[0]
                    match = re.fullmatch(r"\s*s2\s*=\s*(.+)", line)
                    assert match and not re.search(r"(?m)^\s*s2\s*=", r["thought"] + r["admitted_work"])
                    line_final += int(line.split("=")[-1]) == panel[i]["states"][2]
                    correct += parse_answer(match[1], "int") == panel[i]["states"][2]
                assert line_final == (21, 21, 22)[j]
                assert row["rewrites"] == len(ids) == 24
                assert row["correct_s2"] == correct == (18, 19, 22)[j]
        assert split_totals == by_t
        assert summary("tables")["locked"][j + 1] == [
            str(p), *[f"${grouped[t][j]['minimal']}\\to{grouped[t][j]['anti']}$" for t in ("False", "True")],
            "24/24", f"{grouped['True'][j]['correct_s2']}/24",
        ]
        totals.append(by_t)
    assert totals == [[61, 31], [60, 27], [62, 32]]


def test_six_token_writing(paired):
    panel, index = paired
    examples = summary("examples")
    ids = [i for i, task in panel.items() if task["family"] == "E_A_E"]
    assert len(ids) == 24
    writing = []
    for policy, step in ((MINIMAL, 2), (SWAP, 1)):
        hits = 0
        for i in ids:
            r = index[4, policy, i]
            value = panel[i]["states"][step]
            slot, = r["slots"]
            assert slot["step"] == step and slot["value"] == value and slot["raw_value"] == str(value)
            assert r["actions"] == ["VAL" if s == step else "SKIP" for s in (1, 2, 3)]
            assert r["thought"] == f"s{step} = {value}\n"
            assert r["thought_tokens"] == examples["writing_tokens"] == 6
            hits += r["first_int_em"]
        writing.append([step - 1, hits, len(ids)])
    assert writing == examples["writing"] == [[1, 24, 24], [0, 9, 24]]


def test_astra_programs_and_scores():
    bank = json.loads((DATA / "tasks/frontier.json").read_text())
    meta = json.loads((DATA / "tasks/frontier_manifest.json").read_text())
    assert meta["task_type"] == "four_parity_conditioned_updates"
    assert meta["multiplication_modulus"] == 733
    assert "GPT-6 Astra" not in summary("tables")["99_appendix_9"][0]
    assert Counter(t["arm"] for t in bank["demos"]) == {"E4_to_op": 2, "op_to_E4": 2}
    for task in bank["dataset"] + bank["demos"]:
        code = task["statement"]
        nodes = Counter(type(n) for n in ast.walk(ast.parse(code)))
        assert nodes[ast.Dict] == nodes[ast.Subscript] == 0
        assert nodes[ast.IfExp] == nodes[ast.FloorDiv] == 4 and nodes[ast.Mult] == 1
        assert (code.index("% 733") > code.index("if")) == (task["arm"] == "E4_to_op")
        assert evaluate(code)["v"] == task["gold"]
    rows = records("e20_astra")
    tasks = {r["id"]: r for r in bank["dataset"]}
    assert len(rows) == len(tasks) == len(bank["dataset"]) == 50
    assert {r["id"] for r in rows} == tasks.keys()
    table = summary("E20_closed_frontier_gap/summary")
    cell, = [c for c in table["pillar1_operators"] if c["op"] == "mod_mul_m733"]
    assert cell["order_is_paired"] is meta["order_is_paired"] is False
    assert cell["order_test"] == meta["order_test"] == "Fisher (unpaired)"
    assert math.isclose(cell["order_p"], 52 / math.comb(50, 25))
    for r in rows:
        task = tasks[r["id"]]
        assert all(task[k] == r[k] for k in ("gold", "arm", "cell_key"))
        assert r["model"] == "gpt-6-astra" and r["is_clean_nocot"] is True and r["legal"]
        assert r["shots"] == meta["shots"] == 2 and r["filler_k"] == meta["filler_k"] == 0
        assert r["rtok_present"] and r["rtok"] == r["hidden_tokens"] == 0
        assert r["total_tokens"] == r["input_tokens"] + r["output_tokens"]
        assert r["raw_correct"] == (r["parsed"] == task["gold"])
    for arm, hits in (("E4_to_op", 25), ("op_to_E4", 1)):
        subset = [r for r in rows if r["arm"] == arm]
        stats = cell[arm + "_k0"]
        assert len(subset) == stats["n"] == 25
        assert sum(r["raw_correct"] for r in subset) == stats["hits"] == hits
        assert stats["acc"] == hits / 25
