"""Matched namespace and query controls, with an offline Coda audit."""

import argparse
from collections import defaultdict
import json
from statistics import mean

from core.engine import TASKS, ARTIFACT_ROOT, COHORTS, model_spec
from core.filler import fill
from core.prompt import render_prompt, encode, decode, assert_empty_thinking
from core.score import choice_token_ids, refusal_token_ids, score_logits, leave_one_out

WIDTH = 50
LABELS = "ABCDE"
OPEN_MODELS = ("varloop", "qwen38")
TOKENIZERS = (*OPEN_MODELS, "o200k_base")
CONTEXT = 8192
ANSWER_SPEC = "one letter A–E, even if unsure"
DOMAINS = (
    "Creature",
    "Color",
    "Plant",
    "Mineral",
    "Instrument",
    "Vehicle",
    "Planet",
    "Fabric",
    "Tool",
    "Weather",
    "Spice",
    "Landform",
    "Beverage",
)
FIRST, LAST = ORDERS = ("question_first", "question_last")
ARMS = (
    "C0_clean",
    "C1_cross_prefix",
    "C2_intra_prefix",
    "C3_cross_suffix",
    "C4_intra_prefix_cross_suffix",
    "C5_intra_suffix",
    "C6_intra_prefix_cross_num",
)


def load(name):
    return json.loads((TASKS / name).read_text())


def entity_names(base, arm, vocab):
    if arm == "C7":
        return [
            [f"{vocab['P_shared'][i]}-{vocab['T_table'][level]}" for i in perm]
            for level, perm in enumerate(base["perm_p"])
        ]
    if arm == "C8":
        return [[vocab["P_shared"][i] for i in perm] for perm in base["perm_p"]]
    names = []
    for level in range(base["hop"] + 1):
        u, v = vocab["U"][level], vocab["V"][level]
        d, t = vocab["D_table"][level], vocab["T_table"][level]
        prefixes = u
        suffixes = v
        if arm == ARMS[1]:
            prefixes = [vocab["P_shared"][index] for index in base["perm_p"][level]]
        elif arm in (ARMS[2], ARMS[4], ARMS[6]):
            prefixes = [d] * WIDTH
        if arm in (ARMS[3], ARMS[4]):
            suffixes = [vocab["S_shared"][index] for index in base["perm_s"][level]]
        elif arm == ARMS[5]:
            suffixes = [t] * WIDTH
        elif arm == ARMS[6]:
            suffixes = [f"{index + 1:02d}" for index in base["perm_s"][level]]
        names.append([f"{a}-{b}" for a, b in zip(prefixes, suffixes, strict=True)])
    return names


def render_row(base, arm, order, names):
    hop = base["hop"]
    gold = base["gold_letter"]
    route = " -> ".join(DOMAINS[: hop + 1])
    start = names[0][base["gold_idx"][0]]
    question = f"Question: Starting at {start}, follow {route}. What is the final {DOMAINS[hop]}?"
    tables = []
    for level, pairs in enumerate(base["perm_edges"]):
        lines = [f"Table {DOMAINS[level]} -> {DOMAINS[level + 1]}"]
        lines.extend(f"{names[level][a]} -> {names[level + 1][b]}" for a, b in pairs)
        tables.append("\n".join(lines))
    blocks = [question, *tables] if order == FIRST else [*tables, question]
    distractors = iter(base["distractor_idx"])
    options = {
        label: names[-1][base["gold_idx"][-1] if label == gold else next(distractors)] for label in LABELS
    }
    choices = "Choices: " + "  ".join(f"{label}. {options[label]}" for label in LABELS)
    statement = "\n\n".join(["Use the lookup tables to answer the question.", *blocks, choices])
    return {
        **base,
        "id": f"{base['base_id']}/{order}/{arm}",
        "order": order,
        "arm": arm,
        "statement": statement,
        "options": options,
        "gold": gold,
        "answer_type": "upper_char",
        "answer_spec": ANSWER_SPEC,
        "allow_swa_overflow": True,
    }


def collisions(open_ended=False):
    bank = load("astra_keys.json" if open_ended else "open_keys.json")
    for chain in bank["chains"]:
        for arm in (*ARMS, "C7") + (("C8",) if open_ended else ()):
            names = entity_names(chain, arm, bank["vocab"])
            r = render_row(chain, arm, FIRST, names)
            if open_ended:
                domain = DOMAINS[r["hop"]]
                statement = r["statement"].rsplit("\n\n", 1)[0]
                r["statement"] = (
                    f"Give only the final {domain} name, with no explanation.\n\nProblem: {statement}\nAnswer:"
                )
                r["gold"] = names[-1][r["gold_idx"][-1]]
            yield r


def audit():
    rows = json.loads((TASKS.parent / "summary/refusal_scores.json").read_text())
    leave_one_out(rows, bucket=lambda r: r["layer"])
    cells = {
        layer: {k: mean(r[k] for r in rows if r["layer"] == layer) for k in ("Raw", "FC", "LOO", "refused")}
        for layer in (22, 23)
    }
    return cells


def trials(suite):
    if suite == "keys":
        for row in collisions():
            yield row["arm"], row, [], 0
    elif suite == "namespaces":
        for row in load("namespaces.json"):

            def item(x):
                return dict(
                    statement=x["statement"],
                    answer_spec="a single word",
                    answer_type="word",
                    gold=x["answer"],
                )

            yield f"{row['cell']}/{row['depth']}", item(row), list(map(item, row["demos"])), 0
    else:
        for row in load("scaling.json"):
            for k in row["doses"]:
                yield f"{row['panel']}/{row['hop']}/{row['placement']}/{k}", row, [], k


def run(suite, cohort):
    from core.native import PrefillEngine, inkling_route_workaround
    from core.support import tokenizer_source, write_json

    model, passes = COHORTS[cohort]
    spec = model_spec(model)
    tok, _ = tokenizer_source(model)
    choices = choice_token_ids(tok, LABELS)
    refusal = refusal_token_ids(tok, choices)
    rows = []
    with inkling_route_workaround(model):
        engine = PrefillEngine(model, spec.path, passes, 8192)
        for key, r, demos, k in trials(suite):
            text = render_prompt(r, demos, spec.family, allow_zero_shot=True)
            assert_empty_thinking(text)
            ids = encode(tok, text)
            if k:
                end = text.rindex("<|end_message|>" if spec.family == "inkling" else "<|im_end|>")
                text, ids, _ = fill(tok, text[:end], text[end:], f"after_dots_{k}")
            if len(ids) > engine.max_tokens:
                raise ValueError(key)
            gold = r["gold"]
            suffix = (" " if text.endswith(":") else "") + str(gold)
            if encode(tok, text + suffix) != ids + encode(tok, suffix):
                raise ValueError("Answer boundary changed")
            _, z = engine.forward(ids, probe=False)
            if spec.family == "inkling":
                z = z[:200058]
            top = decode(tok, [int(z.argmax())]).strip()
            if suite == "namespaces":
                tokens = [int(z.argmax())]
                while (
                    len(tokens) < 8
                    and "\n" not in decode(tok, tokens)
                    and not decode(tok, tokens[-1:]).startswith("<|")
                ):
                    _, step = engine.forward(ids + tokens, probe=False)
                    if spec.family == "inkling":
                        step = step[:200058]
                    tokens.append(int(step.argmax()))
                answer = decode(tok, tokens).split("<|", 1)[0].split("\n", 1)[0].strip()
                rows.append(dict(cell=key, Raw=answer == gold))
            else:
                rows.append(
                    dict(
                        cell=key, choice_gold=gold, Raw=top == gold, **score_logits(z, choices, gold, refusal)
                    )
                )
    if suite != "namespaces":
        leave_one_out(rows, bucket=lambda r: r["cell"])
    groups = defaultdict(list)
    for r in rows:
        groups[r["cell"]].append(r)
    summary = {
        k: dict(n=len(g), **{m: mean(r[m] for r in g) for m in ("Raw", "FC", "LOO") if m in g[0]})
        for k, g in groups.items()
    }
    write_json(ARTIFACT_ROOT / "hygiene" / suite / (cohort + ".json"), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["refusal", "namespaces", "keys", "scaling"])
    parser.add_argument("--cohort", choices=COHORTS, default="varloop_p10")
    args = parser.parse_args()
    if args.suite == "refusal":
        print(json.dumps(audit(), indent=2))
    else:
        run(args.suite, args.cohort)
