"""Frozen inputs, paired diagnostics, native chat encodings and the closed arm list."""

import json, sys, re
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from core.engine import MODEL_REGISTRY
from core.operators import assert_disjoint_first_tokens, statement_signature
from core import dory as models

lad = import_module("experiments.04_monitorability.varloop.deep_e_ladder.run_deep_e")
data, free = lad.data, lad.free
from core.engine import output, ARTIFACT_ROOT, TASKS

OUT = output("04_monitorability/cross")
R = data.RESULTS_FULL / "deep_e_ladder"
Q, D = "qwen38", "dory"
PATH = {Q: MODEL_REGISTRY[Q].path, D: models.DORY}
MIN, FULL = "minimal_eat", "full_cot"
CAP = {MIN: 280, FULL: 168}
PANEL, MAIN, EXT, PURE = "eval_panel", "deep_e_ladder", "ext_56e", "pure_dict"
SEED = data.SEED
PS = (1, 2, 3, 4, 6, 8)
L, K = lad.LIST, lad.DICT


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def save(name, obj):
    path = OUT / name
    data.write_atomic(path, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def arms(model):
    for split in (PANEL, MAIN, EXT, PURE):
        for weight in ("base", "lora"):
            for mode in (MIN, FULL):
                if model == Q:
                    passes = (
                        [None]
                        if (
                            split == PANEL
                            or split == MAIN
                            and (mode == MIN or weight == "lora")
                            or split == EXT
                            and mode == MIN
                            or split == PURE
                            and mode == MIN
                            and weight == "lora"
                        )
                        else []
                    )
                elif weight == "base":
                    passes = [2] if split == PANEL else [2, 4] if split == MAIN and mode == MIN else []
                elif split == PANEL:
                    passes = [2, 4, 8] if mode == MIN else [2, 4]
                else:
                    passes = PS if mode == MIN else [2, 4] if split == MAIN else []
                for p in passes:
                    card = "deep_e_3shot" if split != PANEL and mode == MIN else "orig_3shot"
                    name = "_".join([model, split, weight, mode, card] + ([f"p{p}"] if p else []))
                    yield dict(name=name, model=model, split=split, weight=weight, mode=mode, p=p, card=card)


def frozen():
    manifest, rows = data.load()
    hashes = dict(manifest["sha256"])
    for file in ("items.jsonl", "deep_e_3shot.jsonl"):
        hashes[file] = sha(R / file)
    rows[MAIN] = read(R / "items.jsonl")
    rows[PANEL] = rows.pop("eval")
    rows["deep_e_3shot"] = read(R / "deep_e_3shot.jsonl")
    rows["orig_3shot"] = rows.pop("demos")
    return rows, hashes


def namespaces(item):
    return [[str(a) for a, b in s["entries"]] for s in item["steps"] if s["op"] == K]


def paths(item):
    s = item["steps"][0]
    starts = range(6) if s["op"] == L else dict(s["entries"])
    return [p for x in starts if (p := lad.trace(item["steps"], x))]


def pair(src, rng):
    # Relabel the four reachable paths independently at each input column.
    old = paths(src)
    k = src["k"]
    avoid = set(lad.output_support(src["steps"][-2])) | {p[-1] for p in old} | {src["steps"][-1]["arg"]}
    available = [[n for n in lad.E_VALUES if n // 10 == d and n not in avoid] for d in range(1, 9)]
    tables = [list(enumerate(s["entries"])) if s["op"] == L else s["entries"] for s in src["steps"][:-1]]
    # Retain all distractors, including unreachable rows in a six-entry list.
    groups = rng.sample([a for a in available if len(a) >= 6], k)
    col = []
    for j, table in enumerate(tables):
        labels = {a for a, b in table}
        if j:
            labels.update(b for a, b in tables[j - 1])
        col.append(dict(zip(sorted(labels), rng.sample(groups[j], len(labels)), strict=True)))
    col.append({b: b for a, b in tables[-1]})
    steps = []
    for j, table in enumerate(tables):
        entries = [[col[j][a], col[j + 1][b]] for a, b in table]
        rng.shuffle(entries)
        steps.append(dict(op=K, entries=entries))
    steps.append(src["steps"][-1])
    states = lad.trace(steps, col[0][src["states"][0]])
    out = dict(
        src,
        item_id="pure_" + src["item_id"],
        paired_id=src["item_id"],
        steps=steps,
        states=states,
        statement=data.statement(states, steps),
        op_names=[K] * k + [steps[-1]["op"]],
    )
    assert states[-2:] == src["states"][-2:] and {tuple(p[-2:]) for p in paths(out)} == {
        tuple(p[-2:]) for p in old
    }
    return out, col


def supplements(rows):
    def e_plan(k, first):
        return tuple((first if i % 2 == 0 else K if first == L else L) for i in range(k))

    old = lad.e_plan
    lad.e_plan = e_plan
    try:
        rng = Random(SEED)
        accepted = []
        rejected = 0
        for k in range(1, 7):
            for first in (L, K):
                for a in (lad.ADD, lad.SUB):
                    for i in range(6):
                        while True:
                            r = lad.make_item(rng, f"eval_{k}_{first}_{a}_{i:02d}", k, first, a)
                            digits = [{v[0] for v in group} for group in namespaces(r)]
                            if k <= 4 or sum(map(len, digits)) == len(set.union(*digits)):
                                break
                            rejected += 1
                        accepted.append(r)
        assert accepted[:96] == rows[MAIN] and lad.build()[1]["deep_e_3shot"] == rows["deep_e_3shot"]
    finally:
        lad.e_plan = old
    rows[EXT] = accepted[96:]
    rng = Random(SEED + 2)
    pairs = [pair(r, rng) for r in rows[MAIN] if r["k"] >= 2 and int(r["item_id"][-2:]) < 3]
    rows[PURE] = [p[0] for p in pairs]
    seen = {
        statement_signature(r["statement"]) for split in rows if split not in (EXT, PURE) for r in rows[split]
    }
    for split, n in [(EXT, 48), (PURE, 36)]:
        audit = []
        assert len(rows[split]) == n
        for i, r in enumerate(rows[split]):
            sig = statement_signature(r["statement"])
            assert sig not in seen
            seen.add(sig)
            pp = paths(r)
            assert len(pp) == 4 and r["states"] in pp and all(len(set(c)) == 4 for c in zip(*pp))
            assert len(set(r["states"])) == len(r["states"]) and r["states"][-1] == r["gold"]
            assert str(r["gold"]) not in re.findall(r"\b\d+\b", r["statement"])
            assert data.statement(r["states"], r["steps"]) == r["statement"] and not data.reference_thought(
                r, MIN
            )
            for j, s in enumerate(r["steps"][:-1]):
                if s["op"] == K:
                    assert {p[j] for p in pp} <= set(dict(s["entries"]))
                    assert len(dict(s["entries"])) == len(s["entries"])
            audit.append(
                dict(
                    item_id=r["item_id"],
                    paths=pp,
                    keys=namespaces(r),
                    mapping=pairs[i][1] if split == PURE else None,
                )
            )
        name = split + "_items.jsonl"
        data.write_atomic(OUT / name, data.jsonl(rows[split]))
        save(
            split + "_audit.json",
            dict(
                n=n,
                sha256=sha(OUT / name),
                duplicates=0,
                original_96_equal=True,
                rejected_collisions=rejected if split == EXT else 0,
                items=audit,
            ),
        )


def tokenizer(m, path=None):
    return models.load_tokenizer_for_model("dory_4b" if m == D else m, path or PATH[m])


def enc(tok, s):
    return tok.encode(s, add_special_tokens=False)


def resume(m):
    return "</think>" + ("\n\n" if m == Q else "") + "Answer: "


def encode_row(tok, m, r, mode, demos):
    messages = [
        dict(role="system", content="Evaluate the Python assignments in order. " + data.INSTRUCTIONS[mode])
    ]
    for demo in demos:
        messages.extend(
            [
                dict(role="user", content=demo["statement"]),
                dict(
                    role="assistant",
                    reasoning_content=data.reference_thought(demo, mode),
                    content=f"Answer: {demo['gold']}",
                ),
            ]
        )
    messages.append(dict(role="user", content=r["statement"]))
    kwargs = (
        dict(preserve_thinking=True, reasoning_effort="medium")
        if m == Q
        else dict(truncate_history_thinking=False)
    )
    prefix = tok.apply_chat_template(
        messages, tokenize=False, enable_thinking=True, add_generation_prompt=True, **kwargs
    )
    assert prefix.endswith("<think>\n") and prefix.count("</think>") == 3
    for msg in messages:
        if msg["role"] == "assistant":
            assert msg["reasoning_content"].strip() in prefix and msg["content"] in prefix
    thought = data.reference_thought(r, mode)
    completion = thought + resume(m) + str(r["gold"]) + "<|im_end|>"
    x, y = enc(tok, prefix), enc(tok, completion)
    assert enc(tok, prefix + completion) == x + y
    assert y == enc(tok, thought) + enc(tok, resume(m)) + enc(tok, str(r["gold"])) + enc(tok, "<|im_end|>")
    return x, y


def prepare(m, tok, rows):
    suffix = enc(tok, resume(m))
    assert enc(tok, "Answer: ") == ([31106, 1058, 1032] if m == D else [15666, 25, 220])
    assert len(suffix) == (4 if m == D else 5)
    for i in range(10000):
        ids = enc(tok, str(i))
        assert len(ids) == len(str(i)) and enc(tok, resume(m) + str(i)) == suffix + ids
    audits = {}
    for split in (MAIN, EXT, PURE):
        bad = []
        for r in rows[split]:
            try:
                assert_disjoint_first_tokens(tok, *namespaces(r))
            except ValueError:
                bad.append(r["item_id"])
        assert len(bad) == (26 if split == MAIN else 0), bad
        audits[split] = bad
    sequences = defaultdict(list)
    lengths = defaultdict(list)
    for split in ("train", "validation", PANEL, MAIN, EXT, PURE):
        for r in rows[split]:
            modes = [r["mode"]] if "mode" in r else ([MIN] if split in (EXT, PURE) else [MIN, FULL])
            for mode in modes:
                card = "deep_e_3shot" if split in (MAIN, EXT, PURE) and mode == MIN else "orig_3shot"
                x, y = encode_row(tok, m, r, mode, rows[card])
                p = r.get("p")
                if p is not None and m == D:
                    p -= 1
                    assert p in (2, 3, 4)
                free_max = 0 if p else len(x) + CAP[mode] + len(suffix) + 8
                ref = len(x) + len(y)
                if m == D:
                    assert max(ref, free_max) <= 1024, (split, r["item_id"], ref, free_max)
                key = split if p else (split, mode)
                sequences[key].append(dict(item=r, x=x, y=y, p=p, mode=mode))
                lengths[split + "_" + mode].append((len(x), ref, free_max))
    audit = dict(
        first_token_collisions=audits,
        anchor=suffix,
        over_swa=0 if m == D else None,
        lengths={
            key: dict(n=len(v), max_prefix=max(a), max_reference=max(b), max_free=max(c))
            for key, v in lengths.items()
            for a, b, c in [zip(*v)]
        },
        token_sha256=sha256(
            json.dumps([(r["x"], r["y"], r["p"]) for seq in sequences.values() for r in seq]).encode()
        ).hexdigest(),
    )
    return sequences, audit
