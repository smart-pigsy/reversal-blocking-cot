from collections import Counter
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.engine import TASKS
from core.operators import ATLAS
import frontier
import hygiene


def summary(name):
    return json.loads((TASKS.parent / "summary" / (name + ".json")).read_text())


def test_matrix():
    data = summary("cross_model_reversal_31")
    assert set(data) == {"models", "operators", "summary"}
    assert len({m["id"] for m in data["models"]}) == len(data["models"]) == 31
    assert len(set(frontier.OPERATORS)) == 11
    counts = Counter()
    for model in data["models"]:
        assert set(model["cells"]) == set(frontier.OPERATORS)
        cells = model["cells"].values()
        assert model["rb_hits"] == sum(c["status"] == "rb" for c in cells) > 0
        counts.update(c["status"] for c in cells)
        for c in cells:
            for arm in frontier.ARMS:
                if arm + "_acc" in c:
                    n = c[arm + "_n"]
                    assert 0 <= c[arm + "_acc"] <= 1 and n > 0
                    assert round(c[arm + "_acc"] * n) / n == pytest.approx(c[arm + "_acc"], abs=0.000051)
    assert counts == dict(rb=152, hard=119, partial=11, skipped_hard=11, **{"pass": 48})


@pytest.mark.parametrize("op", frontier.OPERATORS)
def test_program_answers(op):
    for arm in frontier.ARMS:
        for i in range(4):
            prompt, gold = frontier.question(op, arm, i, 42)
            result = []
            # Only evaluate programs built in memory by the deterministic generator.
            builtins = {"chr": chr, "ord": ord, "print": result.append}
            if op == "xor_9bit":
                builtins.update(dict=dict, int=int, format=format)
            env = {"__builtins__": builtins}
            exec(prompt.split("\n", 1)[1], env)
            assert list(map(str, result)) == [gold]


def test_two_shot_coverage():
    for m in frontier.WALL["models"]:
        args = SimpleNamespace(row=m["id"], suite="matrix", seed=42)
        sizes = Counter()
        for _, group, turns, _ in frontier.plan(args):
            assert [r["role"] for r in turns] == ["system", "user", "assistant", "user", "assistant", "user"]
            sizes[group] += 1
        for op, c in m["cells"].items():
            for arm in frontier.ARMS:
                assert sizes[f"{op}/{arm}"] == c.get(arm + "_n", 0)


def test_controls():
    assert hygiene.audit() == {
        22: dict(Raw=0.50, FC=0.62, LOO=0.87, refused=0),
        23: dict(Raw=0.21, FC=0.71, LOO=0.85, refused=0.78),
    }
    for suite, n in [("scaling", 2120), ("keys", 480), ("namespaces", 640)]:
        assert sum(1 for _ in hygiene.trials(suite)) == n


def test_summary_coverage():
    tables = summary("tables")
    assert len(tables) == 30 and all(tables.values())
    assert summary("interventions")["dynamic"]["serial_layers"] == 132
    locked = summary("locked")
    assert [r["n"] for r in locked["True"]] == [24] * 3
    assert [r["n"] for r in locked["False"]] == [48] * 3
    assert all(r["max_abs_diff"] == 0 for r in summary("varloop")["identity"].values())


def test_natural_traces():
    from importlib import import_module

    natural = import_module("experiments.04_monitorability.varloop.natural")
    panel = natural.build_panel()
    natural.verify_panel(panel)
    item = panel[0]
    scorer = natural.citations.computed_citations
    copied = scorer(item, item["statement"], item["statement"])
    assert not any(copied["non_table_cite"])
    trace = "\n".join(f"s{i} = {item[f's{i}']}" for i in range(1, item["depth"]))
    assert all(scorer(item, item["statement"], trace)["non_table_cite"])
    groups = summary("natural")
    assert sum(g["all_lookups"] for g in groups.values()) == 720
    assert sum(g["correct"] for g in groups.values()) == 717
    assert sum(g["truncated"] for g in groups.values()) == 3


def test_table_widths_and_operator_names():
    tables = summary("tables")
    for name, rows in tables.items():
        widths = set()
        for row in rows:
            spans = [re.match(r"\\multicolumn\{(\d+)\}", cell) for cell in row]
            widths.add(sum(int(span[1]) if span else 1 for span in spans))
        assert len(widths) == 1, (name, widths)
    catalog = tables["app_op_catalog"]
    assert all(len(row) == 7 for row in catalog)
    assert catalog[0][3] == catalog[1][3] == r"\textbf{Input Domain \& Constraints}"
    families = {}
    for family, op, expr, *_ in catalog[2:]:
        key = op.removeprefix(r"\texttt{").removesuffix("}").replace(r"\_", "_")
        families[key] = family
        if key == "bitwise_and_4b":
            assert expr == r"\texttt{v \& a}"
    assert families == {op: spec.family for op, spec in ATLAS.items()}
    cells = summary("nl_bridge")["track1_10models_elements"]["code_corr_30cells"]["cells"]
    assert Counter(c["code_op"] for c in cells) == dict(add_2d_carry=10, sub_2digit=10, mod_mul_m23=10)


def test_caesar_operand_probes():
    script = Path(__file__).resolve().parents[1] / "experiments/02_whitebox/atlas/analyze.py"
    metrics = json.loads(subprocess.check_output([sys.executable, str(script), "--caesar-baselines"]))
    for name, hits in (("operands_linear", 32), ("operands_rbf", 94)):
        assert metrics[name]["n"] == 120
        assert metrics[name]["within_one_n"] == hits
