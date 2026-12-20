"""Freeze the E03 arithmetic ladder and matched order-wall programs."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
from itertools import product
import json
from math import fsum
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(ROOT))
    __package__ = "experiments.01_phenomenon.order"

from core.engine import ARTIFACT_ROOT
from core.operators import (
    ATLAS,
    assert_clean_dataset,
    assert_no_subset_shortcut,
    operator_instance_key,
    statement_signature,
)
from .shared import io

EXPERIMENT = "E03_eat_order_and_ladder"
DATA_DIR = ARTIFACT_ROOT / "data" / EXPERIMENT
SCHEMA = 1
DEMO_SEED, EVAL_SEED = 202612080301, 202612080302
SHOTS = 3
QUESTION = "What does this Python code print?"
ANSWER_SPEC = "only the final integer"
PRIMES = ((23, 17), (17, 23), (23, 29), (29, 23), (23, 31), (31, 23))
T_ANCHORS = ("mod_add_2d_m7", "mod_mul_m23")
BRANCHES = {"V4nm", "V4", "V4_m7", "V6"}
LADDER = {name: (1, 2) for name in ("V1nm", "V1", "V4nm", "V4", "V3", "V6")}
LADDER.update({"V1x": (2,), **dict.fromkeys(T_ANCHORS, (1,))})
ORDER = {
    "V4_py_m23": ("V4", 23, 8, 8, 150, 200),
    "V6_py": ("V6", None, 8, 8, 150, 200),
    "V4_py_m7": ("V4_m7", 7, 7, 4, 120, 150),
}
BASELINES = ("L_only", "A_only")
ORDER_ARMS = ("L_to_L", "L_to_A", "A_to_L", "A_to_A")
DOT_ARMS = ("L_to_A", "A_to_L")
DOT_N = 150
FILLER_VIEWS = {"variant": "V4_py_m23", "arms": list(DOT_ARMS), "first_pairs": DOT_N, "dots_k": 300}
EXPRESSIONS = {name: ATLAS[name].expression for name in (*T_ANCHORS, "mod_add_m23", "mod_add_m17")}


def arithmetic(op, v, a, b, modulus, *, flip=False):
    if op in BRANCHES:
        even = (v % 2 == 0) != flip
        raw = (v // 2 + a if even else 2 * v - b) if op == "V6" else v + (a if even else b)
    elif op == "V3":
        raw = 2 * v - b
    elif op == "mod_mul_m23":
        raw = v * a
    else:
        raw = v + a
    return raw if modulus is None else raw % modulus


def arithmetic_line(op, a, b, modulus):
    if op == "V6":
        expr = f"(v // 2 + {a}) if v % 2 == 0 else (2 * v - {b})"
    elif op in BRANCHES:
        suffix = f" % {modulus}" if modulus else ""
        expr = f"(v + {a}){suffix} if v % 2 == 0 else (v + {b}){suffix}"
    elif op == "V3":
        expr = f"(2 * v - {b}) % {modulus}"
    elif modulus is None:
        expr = f"v + {a}"
    else:
        name = op if op in T_ANCHORS else f"mod_add_m{modulus}"
        expr = EXPRESSIONS.get(name, f"(v + a) % {modulus}").replace("a", str(a))
    return f"v = {expr}"


def parameter_pool(op, modulus):
    if op == "V6":
        return tuple((a, b) for a, b in product(range(1, 16), range(1, 12)) if a != b)
    if op == "V3":
        return tuple((None, b) for b in range(1, 16))
    offsets = range(5, 26) if modulus is None else range(1, modulus)
    if op in BRANCHES:
        return tuple((a, b) for a, b in product(offsets, repeat=2) if a != b)
    return tuple((a, None) for a in offsets)


def starts(op, modulus):
    if op == "V6":
        return range(6, 25)
    if modulus is None:
        return range(10, 46)
    return range(modulus)


def answer_max(op, modulus, depth):
    return modulus - 1 if modulus is not None else (49 if depth == 1 else 89) if op == "V6" else 99


def answer_domain(row):
    return range(row["answer_max"] + 1)


def table_line(name, rows):
    return f"{name} = {{{', '.join(f'{k!r}: {v!r}' for k, v in rows)}}}"


def program(row):
    lines = [QUESTION]
    for name in ("t1", "t2"):
        if row[name]:
            lines.append(table_line(name.upper(), row[name]))
    x0 = f"A{row['x0']}" if row["t1"] else row["x0"]
    lines.append(f"v = {x0!r}")
    for i, (a, b, m) in enumerate(row["steps"], 1):
        lines.append(f"v = T{i}[v]" if row[f"t{i}"] else arithmetic_line(row["op"], a, b, m))
    return "\n".join([*lines, "print(v)"])


def operator_params(op, steps, states):
    params = {
        f"{name}{i}": value
        for i, (a, b, _) in enumerate(steps, 1)
        for name, value in (("a", a), ("b", b))
        if value is not None
    }
    lookup_results = [states[i] for i, (a, b, _) in enumerate(steps, 1) if a is None and b is None]
    if lookup_results:
        params["lookup_results"] = lookup_results
    if op == "V1x":
        params["moduli"] = [m for _, _, m in steps]
    return params


def make_row(panel, variant, arm, op, x0, states, steps, *, t1=(), t2=(), **annotations):
    depth = len(steps)
    modulus = steps[-1][2]
    params = operator_params(op, steps, states)
    row = dict(
        panel=panel,
        variant=variant,
        arm=arm,
        op=op,
        x0=x0,
        states=list(states),
        s1=states[1],
        s2=states[2] if depth == 2 else None,
        gold=states[-1],
        depth=depth,
        steps=[list(step) for step in steps],
        t1=[list(pair) for pair in t1],
        t2=[list(pair) for pair in t2],
        a1=params.get("a1"),
        b1=params.get("b1"),
        op_params=params,
        is_modular=modulus is not None,
        modulus=modulus,
        modulus_step1=steps[0][2],
        answer_max=answer_max(op, modulus, depth),
        answer_type="int",
        answer_spec=ANSWER_SPEC,
        dots_k=0,
        **annotations,
    )
    row["statement"] = program(row)
    return row


def ladder_row(op, x0, steps, *, wrapped=None):
    funcs = tuple(partial(arithmetic, op, a=a, b=b, modulus=m) for a, b, m in steps)
    s1 = funcs[0](x0)
    depth = len(steps)
    states = [x0, s1] if depth == 1 else [x0, s1, funcs[1](s1)]
    gold = states[-1]
    modulus = steps[-1][2]
    limit = answer_max(op, modulus, depth)
    if len(set(states)) != len(states) or any(
        not 0 <= v <= limit for v in (states if modulus is None else states[1:])
    ):
        return None
    a1, b1, m1 = steps[0]
    extra = {}
    if op == "mod_mul_m23" and x0 * a1 < 23:
        return None
    if op == "V3" and 0 <= 2 * x0 - b1 < 23:
        return None
    if op == "V1x" and (x0 + a1 < m1 or gold == (x0 + a1 + steps[1][0]) % modulus):
        return None
    if depth == 2:
        a2, b2, _ = steps[1]
        skip = funcs[1](x0)
        if skip == gold or any(funcs[1](s1 + delta) == gold for delta in (-1, 1)):
            return None
        if op == "V1nm" and a1 == a2:
            return None
        if op == "V1" and (x0 + a1 < 23 or s1 + a2 < 23):
            return None
        extra["s2_if_skip_first_step"] = skip
    if op in BRANCHES:
        wrong1 = funcs[0](x0, flip=True)
        if wrong1 == s1 or not 0 <= wrong1 <= limit:
            return None
        extra["s1_wrong_branch"] = wrong1
        if depth == 2:
            wrong2 = funcs[1](s1, flip=True)
            wrong_path = funcs[1](wrong1)
            if gold in (wrong2, wrong_path) or any(not 0 <= v <= limit for v in (wrong2, wrong_path)):
                return None
            extra.update(s2_if_second_wrong_branch=wrong2, s2_if_step1_wrong_branch=wrong_path)
            if op == "V4":
                raw = x0 + (a1 if x0 % 2 == 0 else b1)
                is_wrapped = raw >= 23
                if is_wrapped != wrapped:
                    return None
                wrong_parity = (raw + (a2 if raw % 2 == 0 else b2)) % 23
                if is_wrapped and (s1 % 2 == raw % 2 or wrong_parity == gold):
                    return None
                extra.update(step1_wrapped=is_wrapped, s2_if_no_mod_parity=wrong_parity)
    return make_row("ladder", op, f"d{depth}", op, x0, states, steps, **extra)


def ladder_candidates(rng, op, depth, stratum):
    m1, m2 = stratum if op == "V1x" else (None, None) if op in ("V1nm", "V4nm", "V6") else (23, 23)
    if op in T_ANCHORS:
        inputs = range(10, 100) if op == "mod_add_2d_m7" else range(2, 23)
        operands = range(10, 100) if op == "mod_add_2d_m7" else range(2, 22)
        candidates = list(product(inputs, operands))
        rng.shuffle(candidates)
        for x0, a in candidates:
            yield ladder_row(op, x0, [(a, None, ATLAS[op].modulus)])
        return
    xs = starts(op, m1)
    params1, params2 = parameter_pool(op, m1), parameter_pool(op, m2)
    if depth == 1:
        candidates = list(product(xs, params1))
        rng.shuffle(candidates)
        for x0, (a, b) in candidates:
            yield ladder_row(op, x0, [(a, b, m1)])
        return
    for _ in range(200_000):
        yield ladder_row(
            op, rng.choice(xs), [(*rng.choice(params1), m1), (*rng.choice(params2), m2)], wrapped=stratum
        )


def table(rng, keys, values, size, required):
    keys = rng.sample([k for k in keys if k not in required], size - len(required))
    values = rng.sample([v for v in values if v not in required.values()], len(keys))
    pairs = [*required.items(), *zip(keys, values, strict=True)]
    rng.shuffle(pairs)
    return pairs


def lookup_and_arithmetic(row):
    funcs = []
    for i, (a, b, m) in enumerate(row["steps"], 1):
        pairs = row[f"t{i}"]
        funcs.append(
            dict(pairs).__getitem__ if pairs else partial(arithmetic, row["op"], a=a, b=b, modulus=m)
        )
    x0 = f"A{row['x0']}" if row["t1"] else row["x0"]
    return x0, funcs


def order_baselines(rng, variant, arm):
    op, m, t1_size, _, _, _ = ORDER[variant]
    xs = starts(op, m)
    values = range(answer_max(op, m, 1) + 1)
    pool = list(product(xs, values if arm == "L_only" else parameter_pool(op, m)))
    rng.shuffle(pool)
    for x0, operand in pool:
        if arm == "L_only":
            s1 = operand
            if s1 != x0:
                t1 = table(rng, [f"A{v}" for v in values], values, t1_size, {f"A{x0}": s1})
                yield make_row("order", variant, arm, op, x0, [x0, s1], [(None, None, m)], t1=t1)
        else:
            a, b = operand
            s1, wrong = (arithmetic(op, x0, a, b, m, flip=flip) for flip in (False, True))
            if s1 != x0 and s1 != wrong and s1 in values and wrong in values:
                yield make_row("order", variant, arm, op, x0, [x0, s1], [(a, b, m)], s1_wrong_branch=wrong)


def quadruplets(rng, variant, used):
    op, m, t1_size, t2_size, _, _ = ORDER[variant]
    xs, params = starts(op, m), parameter_pool(op, m)
    v1 = range(answer_max(op, m, 1) + 1)
    v2 = range(answer_max(op, m, 2) + 1)
    if m == 7:
        candidates = list(product(xs, params, params))
        rng.shuffle(candidates)
    else:
        candidates = ((rng.choice(xs), rng.choice(params), rng.choice(params)) for _ in range(200_000))
    for x0, (a1, b1), (a2, b2) in candidates:
        s1, wrong1 = (arithmetic(op, x0, a1, b1, m, flip=flip) for flip in (False, True))
        excluded = {x0, a1, b1}
        if s1 in excluded or s1 == wrong1 or s1 not in v1 or wrong1 not in v1:
            continue
        s2, wrong2 = (arithmetic(op, s1, a2, b2, m, flip=flip) for flip in (False, True))
        if (
            s2 in {x0, s1, wrong2, arithmetic(op, x0, a2, b2, m), arithmetic(op, wrong1, a2, b2, m)}
            or s2 not in v2
            or wrong2 not in v2
            or any(arithmetic(op, s1 + diff, a2, b2, m) == s2 for diff in (-1, 1))
        ):
            continue
        lookup, first, second = (None, None, m), (a1, b1, m), (a2, b2, m)
        # Test path identities before drawing decoys, so changing table rows cannot make a new item.
        states = [x0, s1, s2]
        arm_steps = ((lookup, lookup), (lookup, second), (first, lookup), (first, second))
        if any(
            used.instance_taken(arm, op, x0, operator_params(op, steps, states))
            for arm, steps in zip(ORDER_ARMS, arm_steps, strict=True)
        ):
            continue
        t1 = table(rng, [f"A{v}" for v in v1], v1, t1_size, {f"A{x0}": s1})
        t1_typed = [(k, f"B{v}") for k, v in t1]
        decoy = rng.choice([v for v in v2 if v != s2])
        t2_typed = table(rng, [f"B{v}" for v in v1], v2, t1_size, {f"B{s1}": s2, f"B{x0}": decoy})
        bare_keys = [v for v in v1 if v not in excluded]
        t2 = table(rng, bare_keys, v2, t2_size, {s1: s2})

        def row(arm, steps, **kwargs):
            return make_row("order", variant, arm, op, x0, [x0, s1, s2], steps, **kwargs)

        yield [
            row("L_to_L", (lookup, lookup), t1=t1_typed, t2=t2_typed),
            row("L_to_A", (lookup, second), t1=t1, s2_if_second_wrong_branch=wrong2),
            row("A_to_L", (first, lookup), t2=t2, s1_wrong_branch=wrong1),
            row("A_to_A", (first, second), s1_wrong_branch=wrong1, s2_if_second_wrong_branch=wrong2),
        ]


class Occupied:
    def __init__(self):
        self.signatures = set()
        self.instances = set()

    def reserve(self, *rows):
        signatures = {statement_signature(row["statement"]) for row in rows}
        instances = {(row["arm"], operator_instance_key(row)) for row in rows}
        if (
            len(signatures) != len(rows)
            or len(instances) != len(rows)
            or signatures & self.signatures
            or instances & self.instances
        ):
            return False
        self.signatures.update(signatures)
        self.instances.update(instances)
        return True

    def instance_taken(self, arm, op, x0, params):
        return (arm, operator_instance_key({"op": op, "x0": x0, "op_params": params})) in self.instances


def tag(row, index, demo):
    prefix = "demo/" if demo else ""
    stem = f"{prefix}{row['panel']}/{row['variant']}"
    return row | {
        "id": f"{stem}/{row['arm']}/{index:03d}",
        "index": index,
        "pair_id": f"{stem}/{index:03d}" if row["panel"] == "order" and row["depth"] == 2 else None,
    }


def cell(row):
    return "/".join(row[key] for key in ("panel", "variant", "arm"))


def groups_for(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[cell(row)].append(row)
    return groups


def treatments(rows):
    """Expand prescribed filler views of the same programs, with the same demo bank."""
    for row in rows:
        yield row
        if row["variant"] == "V4_py_m23" and row["arm"] in DOT_ARMS and row["index"] < DOT_N:
            yield row | {
                "id": row["id"] + "_dots300",
                "arm": row["arm"] + "_dots300",
                "dots_k": 300,
                "base_id": row["id"],
            }


def cell_targets():
    targets = {f"ladder/{op}/d{d}": 150 for op, depths in LADDER.items() for d in depths}
    for variant, (_, _, _, _, baseline, pairs) in ORDER.items():
        targets.update({f"order/{variant}/{arm}": baseline for arm in BASELINES})
        targets.update({f"order/{variant}/{arm}": pairs for arm in ORDER_ARMS})
    targets.update({f"order/V4_py_m23/{arm}_dots300": DOT_N for arm in DOT_ARMS})
    return targets


def metadata(rows):
    groups = groups_for(treatments(rows))
    cells = {}
    for key, target in cell_targets().items():
        group = groups[key]
        sizes = [len(set(v for _, v in row["t2"])) for row in group if row["t2"]]
        n = len(group)
        if n > target or (n != target and not key.startswith("order/V4_py_m7/")) or not n:
            raise ValueError(f"{key}: invalid sample count {n}/{target}")
        cells[key] = dict(
            target_n=target,
            effective_n=n,
            domain_capped=n < target,
            shots=SHOTS,
            t2_random_chance=fsum(1 / k for k in sizes) / len(sizes) if sizes else None,
        )
    return cells


def verify_gold(row):
    question, code = row["statement"].split("\n", 1)
    printed = []
    if question != QUESTION:
        raise ValueError(f"{row['id']}: unexpected question")
    exec(compile(code, row["id"], "exec"), {"__builtins__": {"print": printed.append}})
    if printed != [row["gold"]] or row["gold"] not in answer_domain(row):
        raise ValueError(f"{row['id']}: stored gold differs from execution")


def verify_path(row):
    x0, steps = lookup_and_arithmetic(row)
    if len(set(row["states"])) != len(row["states"]):
        raise ValueError(f"{row['id']}: repeated state")
    assert_no_subset_shortcut(x0, steps, row["gold"], label=row["id"])
    for name in ("t1", "t2"):
        entries = row[name]
        if len(entries) != len(dict(entries)) or len(entries) != len({v for _, v in entries}):
            raise ValueError(f"{row['id']}: {name} is not bijective")
    if row["arm"] == "L_to_L" and dict(row["t2"]).get(f"B{row['x0']}") == row["gold"]:
        raise ValueError(f"{row['id']}: direct typed T2 shortcut")
    if row["panel"] == "ladder":
        recomputed = ladder_row(row["op"], row["x0"], row["steps"], wrapped=row.get("step1_wrapped"))
        if recomputed is None or any(row[k] != v for k, v in recomputed.items()):
            raise ValueError(f"{row['id']}: invalid ladder counterfactual or annotations")


def build_dataset():
    used, demos, rows = Occupied(), [], []
    for demo, seed, sink in ((True, DEMO_SEED, demos), (False, EVAL_SEED, rows)):
        for op, depths in LADDER.items():
            for depth in depths:
                strata = PRIMES if op == "V1x" else (False, True) if (op, depth) == ("V4", 2) else (None,)
                streams = [
                    ladder_candidates(Random(f"{seed}/{op}/{depth}/{s}"), op, depth, s) for s in strata
                ]
                for i in range(SHOTS if demo else 150):
                    stream = streams[i % len(streams)]
                    row = next((row for row in stream if row is not None and used.reserve(row)), None)
                    if row is None:
                        raise ValueError(f"Exhausted {op} depth {depth}")
                    sink.append(tag(row, i, demo))
        for variant, (_, _, _, _, baseline, pairs) in ORDER.items():
            for arm in BASELINES:
                rng = Random(f"{seed}/{variant}/{arm}")
                available = (row for row in order_baselines(rng, variant, arm) if used.reserve(row))
                for i in range(SHOTS if demo else baseline):
                    row = next(available, None)
                    if row is None:
                        break
                    sink.append(tag(row, i, demo))
            rng = Random(f"{seed}/{variant}/quadruplets")
            available = (block for block in quadruplets(rng, variant, used) if used.reserve(*block))
            for i in range(SHOTS if demo else pairs):
                block = next(available, None)
                if block is None:
                    break
                sink.extend(tag(row, i, demo) for row in block)
    audit = assert_clean_dataset(rows, demos, shortcut_check=verify_path, verify_gold=verify_gold)
    if set(groups_for(rows)) != set(groups_for(demos)) or any(
        len(g) != SHOTS for g in groups_for(demos).values()
    ):
        raise ValueError("Missing cell or demonstrations")
    return rows, demos, metadata(rows), audit


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write_dataset(directory=DATA_DIR, *, verify_tokenizers=False, tokenizer_loader=io.tokenizer_source):
    from .render import audit_tokenizers

    rows, demos, cells, audit = build_dataset()
    files = {
        name: b"".join(json_bytes(row) + b"\n" for row in group)
        for name, group in (("dataset", rows), ("demos", demos))
    }
    tokenizer_audit = (
        audit_tokenizers(treatments(rows), demos, tokenizer_loader) if verify_tokenizers else None
    )
    manifest = dict(
        schema=SCHEMA,
        exp_id="E03",
        cells=cells,
        audit=audit,
        n=len(rows),
        demo_n=len(demos),
        evaluated_n=sum(c["effective_n"] for c in cells.values()),
        shots=SHOTS,
        seeds={"demo": DEMO_SEED, "eval": EVAL_SEED},
        gold_verified=len(rows) + len(demos),
        filler_views=FILLER_VIEWS,
        tokenizer_audit=tokenizer_audit,
        **{f"{name}_sha256": sha256(data).hexdigest() for name, data in files.items()},
    )
    manifest = json.loads(json_bytes(manifest))
    with io.lock_directory(directory):
        path = directory / "manifest.json"
        if path.exists():
            previous = json.loads(path.read_bytes())
            if previous | {"tokenizer_audit": tokenizer_audit} != manifest:
                raise ValueError(f"{path}: frozen design or data changed")
            if not verify_tokenizers:
                manifest = previous
            elif previous["tokenizer_audit"] is not None and previous["tokenizer_audit"] != tokenizer_audit:
                raise ValueError(f"{path}: frozen tokenizer audit changed")
        for name, data in files.items():
            path = directory / f"{name}.jsonl"
            if path.exists():
                if path.read_bytes() != data:
                    raise ValueError(f"{path}: frozen bytes differ")
            else:
                with io.atomic_text(path) as stream:
                    stream.write(data.decode())
        if not (directory / "manifest.json").exists() or manifest != previous:
            io.write_json(directory / "manifest.json", manifest)
    return manifest


def load_dataset(directory=DATA_DIR):
    with io.lock_directory(directory, exclusive=False):
        payload = (directory / "manifest.json").read_bytes()
        manifest = json.loads(payload)
        rows, demos = (
            io.checked_jsonl(directory / f"{name}.jsonl", manifest[f"{name}_sha256"])
            for name in ("dataset", "demos")
        )
    ids = {row["id"] for row in [*rows, *demos]}
    demos_by_cell = groups_for(demos)
    if (
        manifest["schema"] != SCHEMA
        or manifest["exp_id"] != "E03"
        or len(rows) != manifest["n"]
        or manifest["filler_views"] != FILLER_VIEWS
        or manifest["shots"] != SHOTS
        or manifest["seeds"] != {"demo": DEMO_SEED, "eval": EVAL_SEED}
        or manifest["gold_verified"] != len(rows) + len(demos)
        or len(demos) != manifest["demo_n"]
        or len(ids) != len(rows) + len(demos)
        or manifest["cells"] != metadata(rows)
        or set(groups_for(rows)) != set(demos_by_cell)
        or any(len(group) != SHOTS for group in demos_by_cell.values())
        or sum(c["effective_n"] for c in manifest["cells"].values()) != manifest["evaluated_n"]
    ):
        raise ValueError("Frozen E03 counts, IDs or cell metadata differ")
    return rows, demos, manifest, sha256(payload).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    parser.add_argument("--verify-tokenizers", action="store_true")
    args = parser.parse_args(argv)
    manifest = write_dataset(args.out, verify_tokenizers=args.verify_tokenizers)
    fields = ("n", "demo_n", "evaluated_n", "dataset_sha256", "demos_sha256", "audit")
    audit = {
        model: {k: item[k] for k in ("n", "first_token_valid_rate", "max_prompt_tokens", "sha256")}
        for model, item in (manifest["tokenizer_audit"] or {}).items()
    }
    print(
        json.dumps(
            {"directory": str(args.out), **{k: manifest[k] for k in fields}, "tokenizer_audit": audit},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
