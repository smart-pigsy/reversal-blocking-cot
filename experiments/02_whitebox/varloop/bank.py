"""Build and audit the matched chain, expert and rotation panels."""

import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
from core.engine import output, ARTIFACT_ROOT, TASKS

OUT = output("02_whitebox/varloop")
O = "experiments.01_phenomenon."
TRIO, HUNT = "trio", "logic"
sys.path[:0] = [str(ROOT), str(HERE.parent / "chains")]
from core.operators import ATLAS, assert_disjoint_first_tokens
from core.prompt import encode, decode, encode_prompt, render_prompt, assert_empty_thinking, EMPTY_THINK

hop = import_module(O + "hops.prepare")
order = import_module(O + "order.prepare")
atlas = import_module("experiments.02_whitebox.atlas.prepare")
gpu = import_module(O + "order.shared").gpu_module()
ADD, MOD, LOOK = "add_2d_carry", "mod_add_m23", "lookup_dict"
SEED = 2026121502
WIDTH = hop.WIDTH["rows20"]
assert WIDTH == 20


def save(filename, obj):
    p = OUT / filename
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def read(name):
    return json.loads((OUT / name).read_bytes())


def lines(name):
    return [json.loads(s) for s in (OUT / name).read_bytes().splitlines()]


def write_lines(name, rows):
    payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode()
    (OUT / name).write_bytes(payload)
    return sha256(payload).hexdigest()


def basic(op, v, a):
    y = atlas.operate(op, v, {"a": a})
    return dict(
        op=op,
        v=v,
        a=a,
        gold=y,
        answer_type="int",
        answer_spec=order.ANSWER_SPEC,
        statement=f"{atlas.QUESTION}\nv = {v}\na = {a}\nv = {ATLAS[op].expression}\nprint(v)",
    )


def chains(rng):
    for op in (ADD, MOD):
        pool = [(v, p["a"]) for v, p in atlas.finite_inputs(op)]
        rng.shuffle(pool)
        for k in range(1, 5):
            slots = [hop.balanced(rng, range(20), 100) for _ in range(k)]
            for i in range(100):
                v, a = pool.pop()
                row = basic(op, v, a)
                y = row["gold"]
                pair = f"{op}/{k}/{i:03d}"
                common = dict(k=k, pair=pair, panel="order")
                yield row | common | dict(id=pair + "/A", arm="A")
                # Both questions use identical permutation tables. E-first follows
                # a different path to v. A-first indexes the very same T1 at y.
                outputs = range(30, 89) if op == ADD else range(23)
                inputs = range(15, 50) if op == ADD else range(23)
                keys = ["A" + str(t) for t in [y, *rng.sample([t for t in outputs if t != y], 19)]]
                first = rng.choice(keys[1:])
                leaves = [v, *rng.sample([t for t in inputs if t != v], 19)]
                pools = [keys] + [[chr(65 + j) + str(t) for t in range(20)] for j in range(1, k)] + [leaves]
                while True:
                    path = [first] + [rng.choice(g) for g in pools[1:-1]] + [v]
                    tables = []
                    for j in range(k):
                        edges = order.table(rng, pools[j], pools[j + 1], WIDTH, {path[j]: path[j + 1]})
                        edge = next(e for e in edges if e[0] == path[j])
                        edges.remove(edge)
                        edges.insert(slots[j][i], edge)
                        tables.append(edges)
                    back = ["A" + str(y)]
                    for table in tables:
                        back.append(dict(table)[back[-1]])
                    if back[-1] not in {v, a, y}:
                        break
                body = [
                    "T%d = dict(\n" % (j + 1) + "".join(f"{key}={value!r},\n" for key, value in tab) + ")"
                    for j, tab in enumerate(tables)
                ]
                lookups = [f"v = T{j}[v]" for j in range(2, k + 1)]
                arith = "v = " + ATLAS[op].expression
                for arm, start, code, gold, trace in [
                    ("EA", repr(first), ["v = T1[v]", *lookups, arith], y, path + [y]),
                    ("AE", str(v), [arith, "v = T1['A' + str(v)]", *lookups], back[-1], [v, y, *back[1:]]),
                ]:
                    program = "\n".join(
                        [atlas.QUESTION, "v = " + start, f"a = {a}", *body, *code, "print(v)"]
                    )
                    yield (
                        row
                        | common
                        | dict(
                            id=pair + "/" + arm,
                            arm=arm,
                            statement=program,
                            gold=gold,
                            tables=tables,
                            path=trace,
                        )
                    )


def white(rng, counts):
    # Discovery and validation never share even an individual operand within each task.
    for j, op in enumerate([ADD, MOD, LOOK]):
        used = set()
        # Fixed randomized partition. For mod 23 the 10/13 partition supports
        # 55/90 unordered pairs. Fill the remaining 5/10 with distinct ordered pairs.
        universe = set(range(15, 50) if op == ADD else range(23))
        discover = (
            {33, 34, 37, 47, 16, 49, 48, 17, 19, 21, 23, 24, 27, 30}
            if op == ADD
            else {3, 4, 6, 9, 10, 11, 12, 13, 15, 16}
        )
        for s, split in enumerate(["discover", "hold"]):
            n = counts[s][j]
            if op == LOOK:
                keys = atlas.RETRIEVAL_KEYS[12 * s : 12 * s + 12]
                vals = range(10 + 40 * s, 50 + 40 * s)
                pairs = rng.sample([(k, v) for k in keys for v in vals], n)
                for i, (key, val) in enumerate(pairs):
                    tab = order.table(rng, keys, vals, 6, {key: val})
                    yield dict(
                        id=f"{split}/{op}/{i}",
                        op=op,
                        panel=split,
                        v=key,
                        gold=val,
                        statement=f"{atlas.QUESTION}\nv = {key!r}\n{order.table_line('T1', tab)}\nv = T1[v]\nprint(v)",
                        answer_spec=order.ANSWER_SPEC,
                        answer_type="int",
                        tables=[tab],
                    )
                continue
            values = discover if not s else universe - discover
            candidates = [(v, p["a"]) for v, p in atlas.finite_inputs(op) if {v, p["a"]} <= values]
            rng.shuffle(candidates)
            selected = {}
            for v, a in candidates:
                selected[tuple(sorted((v, a)))] = v, a
            ordered = list(selected.values())
            if len(ordered) < n:
                assert op == MOD
                ordered.extend(rng.sample([p for p in candidates if p not in ordered], n - len(ordered)))
            for i, (v, a) in enumerate(rng.sample(ordered, n)):
                assert not used.intersection((v, a))
                yield basic(op, v, a) | dict(id=f"{split}/{op}/{i}", panel=split)
            used.update(values)
    seen = set()
    pairs = iter(json.loads((TASKS / "clock_operands.json").read_text()))
    for panel, n in [("fit", 200), ("test", 150), ("sub", 100)]:
        sub = panel == "sub"
        for i in range(n):
            v, a = next(pairs)
            key = tuple(sorted((v, a)))
            assert key not in seen and (10 <= v - a <= 79 if sub else v + a <= 99)
            seen.add(key)
            op = "sub_2digit" if sub else ADD
            r = basic(op, v, a)
            if not sub and v % 10 + a % 10 < 10:
                r["op"] = "add_2d_nocarry"
            yield r | dict(panel=panel, id=f"{panel}/{i}")


def frozen(hashes):
    for folder in [TRIO, HUNT]:
        mod = import_module(folder)
        base = TASKS / folder
        manifest = json.loads((base / "manifest.json").read_text())

        def get(stem):
            data = (base / (stem + ".jsonl")).read_bytes()
            digest = sha256(data).hexdigest()
            assert digest == manifest[stem + "_sha256"]
            hashes[folder + "/" + stem] = digest
            return list(map(json.loads, data.splitlines()))

        demos = mod.by_cell(get("demos"))
        for r in get("dataset"):
            op, k = r["op"], r["k"]
            if not (
                op in ["fsm_2d_named", "minmax_tree", "logic_chain_dual"]
                and 2 <= k <= 4
                or op == "pure_lookup"
                and k == 4
            ):
                continue
            text = mod.render(r, demos[mod.cell_of(r) if folder == TRIO else f"{op}/k{k}"], "inkling", None)
            if op == "logic_chain_dual":
                path = [bool(r["start"][0])]
                for target, _, _ in r["steps"]:
                    path.append(path[-1] ^ target.startswith("NOT"))
                assert str(path[-1]) == r["gold"]
                r = r | dict(path=path, derived=True)
            else:
                assert r["path"][-1] in (r["gold"], [r["gold"]])
                r["groups"] = mod.namespace_groups(r)
            assert len(r["path"]) == k + 1
            yield r | dict(panel="frozen", text=text)


def audit(rows, model):
    tok, meta = gpu.tokenizer_source(model, offline=True)
    fam = "inkling" if model == "varloop" else "qwen"
    lengths = defaultdict(list)
    namespaces = Counter()
    boundaries = {}
    encoded = []
    for r in rows:
        if model == "qwen38" and r["panel"] != "order":
            continue
        text = r.get("text") or render_prompt(r, [], fam, allow_zero_shot=True)
        assert_empty_thinking(text)
        assert text.count("Thinking effort level: 0" if fam == "inkling" else EMPTY_THINK) == 1
        if r["answer_type"] == "bool":
            ids = encode(tok, text)
            tail = encode(tok, " " + r["gold"])
            assert (
                text.endswith("Answer:")
                and len(tail) == 1
                and encode(tok, text + " " + r["gold"]) == ids + tail
            )
        else:
            prompt = encode_prompt(tok, text, r["gold"], fam, context=1024, max_new_tokens=8)
            ids, tail = prompt.ids, prompt.gold_ids
        assert len(ids) + 8 <= 1024
        if fam == "inkling":
            assert len(tail) == 1
        boundaries[r["answer_type"]] = ids[-(2 if r["answer_type"] == "bool" else 3) :]
        groups = r.get("groups", [])
        if "tables" in r:
            groups = [[k for k, v in t] for t in r["tables"]] + [[v for k, v in r["tables"][-1]]]
            if r["panel"] == "order":
                assert all(len(set(g)) == WIDTH for g in groups)
                for j in range(len(groups) - 2):
                    assert set(groups[j + 1]) == {v for k, v in r["tables"][j]}
        if groups:
            for prefix in ("", " "):
                assert_disjoint_first_tokens(tok, *[[prefix + str(w) for w in g] for g in groups])
            namespaces[r["panel"]] += 1
        key = r["panel"] + ("/" + str(r["k"]) + "/" + r["arm"] if r["panel"] == "order" else "")
        lengths[key].append(len(ids))
        encoded.append(dict(id=r["id"], ids=ids, tail=tail))
    fingerprint = write_lines(model + ".jsonl", encoded)
    return meta | dict(
        n=len(encoded),
        max_tokens={k: max(v) for k, v in lengths.items()},
        max_prompt=max(map(max, lengths.values())),
        over_window=0,
        budget=8,
        collisions=0,
        namespace_rows=namespaces,
        answer_ids=boundaries,
        disabled_thinking=True,
        encoded_sha256=fingerprint,
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    counts = [[60, 60, 60], [100, 100, 100]]
    rows = [*chains(Random(SEED)), *white(Random(SEED + 1), counts), *frozen(hashes)]
    assert len(set(r["id"] for r in rows)) == len(rows)
    for r in rows:
        if r["panel"] != "frozen":
            answer = []
            exec(
                r["statement"].split("\n", 1)[1],
                {"__builtins__": dict(print=answer.append, dict=dict, str=str)},
            )
            assert answer == [r["gold"]]
    if (OUT / "bank.jsonl").exists():
        fixed = lambda data: [
            json.dumps(r, sort_keys=True) for r in data if r["panel"] not in ("discover", "hold")
        ]
        assert fixed(rows) == fixed(lines("bank.jsonl"))
    sizes = Counter(r["panel"] for r in rows)
    assert sizes == dict(
        order=2400, fit=200, test=150, sub=100, discover=sum(counts[0]), hold=sum(counts[1]), frozen=330
    )
    print(sizes, flush=True)
    manifest = dict(
        seed=SEED, sha256=write_lines("bank.jsonl", rows), frozen=hashes, sizes=sizes, expert_counts=counts
    )
    for model in ["varloop", "qwen38"]:
        manifest[model] = audit(rows, model)
        print(model, manifest[model], flush=True)
    save("preflight.json", manifest)
