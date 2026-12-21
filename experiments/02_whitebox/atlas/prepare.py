"""Build and freeze E04 Python programs and their separately seeded demonstrations."""

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path
from random import Random
from string import ascii_lowercase, ascii_uppercase
import argparse
import fcntl
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.engine import ARTIFACT_ROOT
from core.operators import (
    ATLAS,
    assert_clean_dataset,
    assert_no_subset_shortcut,
    operator_instance_key,
    statement_signature,
)
from core.support import atomic_text, write_json

DATA_DIR = ARTIFACT_ROOT / "data/E04_operator_atlas"
DATA_NAME = "dataset.jsonl"
MANIFEST_NAME = "manifest.json"
SCHEMA = 3
EVAL_SEED, DEMO_SEED = 202612070401, 202612070402
QUESTION = "What does this Python code print?"
ARMS = ("op_only", "L_to_op", "op_to_L")
SHOTS = 3
TYPED_SELECTORS = {"cond_select", "list_max4", "list_med3"}
BUILTINS = {func.__name__: func for func in (int, str, max, sorted, print)}
EXPRESSIONS = {name: compile(spec.expression, f"<{name}>", "eval") for name, spec in ATLAS.items()}
INPUTS = {
    "add_1digit": (range(1, 10), range(1, 10)),
    "add_2d_nocarry": (range(10, 46), range(10, 45)),
    "add_2d_carry": (range(15, 50), range(15, 40)),
    "sub_2digit": (range(30, 90), range(10, 30)),
    "mul_1digit": (range(2, 10), range(2, 10)),
    "mod_mul_m23": (range(2, 23), range(2, 22)),
    "bitwise_xor_4b": (range(1, 16), range(1, 16)),
    "bitwise_and_4b": (range(1, 16), range(1, 16)),
    "compare_gt": (range(10, 90), range(25, 76)),
    **{op: (range(int(op[9:])), range(1, int(op[9:]))) for op in ATLAS if op.startswith("mod_add_m")},
    **{op: (range(10, 100), range(10, 100)) for op in ATLAS if op.startswith("mod_add_2d_")},
}
UNARY = {
    "parity_mod2": range(10, 90),
    "mul_const2": range(10, 45),
    "floordiv_2": range(20, 90),
    "mod_only_m7": range(14, 90),
    "digit_reverse": range(12, 90),
    "mul_const10": range(10, 100),
    "mul_const7": range(10, 100),
}
RETRIEVAL_KEYS = [f"A{i}" for i in range(24)]
B_KEYS = [f"B{i}" for i in range(24)]
PRODUCT_SUPPORT = {v * a for v in range(2, 10) for a in range(2, 10)}
OUTPUT_SUPPORT = {
    "compare_gt": range(2),
    "parity_mod2": range(2),
    "fsm_2d": range(6),
    "add_1digit": range(2, 19),
    "add_2d_nocarry": range(20, 90),
    "add_2d_carry": range(30, 89),
    "sub_2digit": range(10, 80),
    "mul_1digit": PRODUCT_SUPPORT,
    "mul_const2": range(20, 89, 2),
    "floordiv_2": range(10, 45),
    "bitwise_xor_4b": range(1, 16),
    "bitwise_and_4b": range(16),
    "digit_reverse": {int(str(v)[::-1]) for v in UNARY["digit_reverse"] if v % 10 and v % 11},
    "count_char": range(1, 8),
    "caesar_shift": ascii_uppercase,
    "mul_const10": range(100, 991, 10),
    "mul_const7": range(70, 694, 7),
}


def arm_names(op):
    return ARMS[:2] if op == "lookup_dict" else ARMS


def finite_inputs(op):
    if op in UNARY:
        return [(v, {}) for v in UNARY[op] if op != "digit_reverse" or (v % 10 and v % 11)]
    if op == "caesar_shift":
        return [(v, {"ALPH": ascii_uppercase, "k": k}) for v, k in product(ascii_uppercase, range(1, 10))]
    if op not in INPUTS:
        return []
    pool = []
    for v, a in product(*INPUTS[op]):
        carry = v % 10 + a % 10 >= 10
        if (
            (op == "add_2d_nocarry" and (carry or v + a > 89))
            or (op == "add_2d_carry" and (not carry or v + a > 88))
            or (op == "sub_2digit" and v - a < 10)
            or (op == "bitwise_xor_4b" and v == a)
        ):
            continue
        pool.append((v, {"t" if op == "compare_gt" else "a": a}))
    return pool


def random_input(op, rng):
    if op == "lookup_dict":
        table = shuffled_table(rng, RETRIEVAL_KEYS, range(10, 90), 6)
        return rng.choice(list(table)), {"T1": table}
    if op == "list_index":
        return rng.randrange(6), {"ARR": rng.sample(range(20, 90), 6)}
    if op == "fsm_2d":
        return rng.randrange(4), {"TRANS": [rng.sample(range(6), 3) for _ in range(4)], "k": rng.randrange(3)}
    if op in TYPED_SELECTORS:
        size = 4 if op == "list_max4" else 3
        v, *others = rng.sample(range(10, 90), size)
        return v, dict(zip("abc", others))
    if op == "count_char":
        v = rng.choice("abcde")
        count = rng.randint(1, 7)
        text = [v] * count + rng.choices(ascii_lowercase.replace(v, ""), k=14 - count)
        rng.shuffle(text)
        return v, {"S": "".join(text)}
    raise KeyError(op)


def shuffled_table(rng, keys, values, size, *, required=None):
    keys, values = list(keys), list(values)
    sample = (
        rng.sample(keys, size)
        if required is None
        else [required, *rng.sample([key for key in keys if key != required], size - 1)]
    )
    pairs = list(zip(sample, rng.sample(values, size), strict=True))
    rng.shuffle(pairs)
    return dict(pairs)


def operate(op, value, params):
    return eval(EXPRESSIONS[op], {"__builtins__": BUILTINS}, {**params, "v": value})


def execution_steps(row):
    op, arm, params = row["op"], row["arm"], row["op_params"]
    t1, t2 = dict(row["t1"]), dict(row["t2"])

    def operator(value):
        result = operate(op, value, params if op != "lookup_dict" else {"T1": t1})
        return f"B{result}" if arm == "op_to_L" and op in TYPED_SELECTORS else result

    second = t2.__getitem__
    if op == "lookup_dict":
        return (operator, second) if t2 else (operator,)
    if arm == "L_to_op":
        return t1.__getitem__, operator
    if arm == "op_to_L":
        return operator, second
    return (operator,)


def assert_shortcuts(row):
    if row["arm"] == "op_only":
        return
    steps = execution_steps(row)
    initial = row["start"]
    intermediate = steps[0](initial)
    if len({initial, intermediate, row["gold"]}) != 3:
        raise ValueError(f"{row['id']}: non-distinct intermediate states")
    assert_no_subset_shortcut(initial, steps, row["gold"], label=row["id"])


def assert_gold(row):
    question, code = row["statement"].split("\n", 1)
    out = StringIO()
    if question != QUESTION:
        raise ValueError("Unexpected Python stimulus header")
    with redirect_stdout(out):
        exec(compile(code, row["id"], "exec"), {"__builtins__": BUILTINS})
    if out.getvalue() != str(row["gold"]) + "\n" or row["gold"] not in answer_domain(row):
        raise ValueError(f"{row['id']}: Python execution disagrees with the stored gold")


def lookup_tables(op, arm, v, params, result, rng):
    if op == "lookup_dict":
        table = params["T1"]
        if arm == "op_only":
            return v, table, {}, result
        # Preserve selected key and row order while mapping T1 into a disjoint namespace.
        table = dict(zip(params["T1"], rng.sample(B_KEYS, len(params["T1"])), strict=True))
        t2 = shuffled_table(rng, table.values(), range(10, 90), len(table))
        return v, table, t2, t2[table[v]]
    if arm == "L_to_op":
        key = rng.choice(RETRIEVAL_KEYS)
        values = (
            ascii_uppercase
            if op == "caesar_shift"
            else sorted(set(params["S"]))
            if op == "count_char"
            else range(6)
            if op == "list_index"
            else range(4)
            if op == "fsm_2d"
            else range(ATLAS[op].modulus)
            if op.startswith("mod_add_m")
            else range(1, 10)
            if op in {"add_1digit", "mul_1digit"}
            else range(1, 16)
            if op.startswith("bitwise_")
            else UNARY.get(op, range(10, 100))
        )
        pool = [value for value in values if value != v]
        alternatives = [value for value in pool if operate(op, value, params) != result]
        if not alternatives:
            raise ValueError("L_to_op lookup needs a counterfactual input")
        alternative = rng.choice(alternatives)
        keys = rng.sample([item for item in RETRIEVAL_KEYS if item != key], min(5, len(pool)))
        values = [alternative, *rng.sample([value for value in pool if value != alternative], len(keys) - 1)]
        pairs = [(key, v), *zip(keys, values, strict=True)]
        rng.shuffle(pairs)
        return key, dict(pairs), {}, result
    if arm == "op_to_L":
        typed = op in TYPED_SELECTORS
        excluded = {v, *(value for value in params.values() if isinstance(value, (int, str)))}
        size = {3: 2, 5: 3, 7: 4}.get(ATLAS[op].modulus, 6) if op.startswith("mod_add_m") else 6
        if typed:
            pool = list(params.values()) if op == "cond_select" else [v, *params.values()]
            keys, target = [f"B{i}" for i in pool], f"B{result}"
        else:
            pool = (
                params["ARR"]
                if op == "list_index"
                else range(ATLAS[op].modulus)
                if ATLAS[op].is_modular and op != "caesar_shift"
                else OUTPUT_SUPPORT[op]
            )
            keys, target = sorted(set(pool) - excluded), result
        if target not in keys or len(keys) < 2:
            raise ValueError("Cannot sample a collision-free required T2 key")
        size = min(size, len(keys))
        if isinstance(result, int):
            values = [i for i in range(10, 90) if i not in excluded | {result}]
        else:
            values = range(10, 90)
        t2 = shuffled_table(rng, keys, values, size, required=target)
        return v, {}, t2, t2[target]
    return v, {}, {}, result


def make_row(op, arm, index, instance, rng, supports, *, demo):
    v, params = instance
    result = operate(op, v, params)
    start, t1, t2, gold = lookup_tables(op, arm, v, params, result, rng)
    params = {key: value for key, value in params.items() if key != "T1"}
    lines = [QUESTION]
    lines += [f"{name} = {table!r}" for name, table in (("T1", t1), ("T2", t2)) if table]
    lines += [f"{key} = {value!r}" for key, value in params.items()]
    lines.append(f"v = {start!r}" if op == "lookup_dict" or not t1 else f"v = T1[{start!r}]")
    lines.append(f"v = {ATLAS[op].expression}")
    if t2:
        lines.append('v = T2["B" + str(v)]' if op in TYPED_SELECTORS else "v = T2[v]")
    lines.append("print(v)")
    prefix = "demo/" if demo else ""
    row = dict(
        id=f"{prefix}{op}/{arm}/{index:03d}",
        op=op,
        arm=arm,
        index=index,
        x0=v,
        start=start,
        s1=result,
        a1=params.get("a"),
        b1=params.get("b"),
        op_params=params,
        gold=gold,
        t1=[list(pair) for pair in t1.items()],
        t2=[list(pair) for pair in t2.items()],
        pair_id=f"{prefix}{op}/{index:03d}" if arm != "op_only" else None,
        answer_type="upper_char" if isinstance(gold, str) else "int",
        answer_spec="a single uppercase letter"
        if isinstance(gold, str)
        else "an integer (digits only, no commas)",
        modulus=ATLAS[op].modulus,
        is_modular=ATLAS[op].is_modular,
        answer_max=None
        if isinstance(gold, str)
        else max(supports)
        if arm != "op_to_L" and op.startswith("mod_")
        else 999,
        statement="\n".join(lines),
    )
    assert_shortcuts(row)
    return row


def reserve(row, occupied):
    instance = ("instance", row["arm"], operator_instance_key(row))
    if instance in occupied:
        return False
    statement = ("statement", statement_signature(row["statement"]))
    if statement in occupied:
        return False
    occupied.update((instance, statement))
    return True


def answer_domain(row):
    """Allowed outputs for the evaluated operator and its chosen arm."""
    if row["t2"]:
        return tuple(sorted(dict(row["t2"]).values()))
    op = row["op"]
    if row["answer_type"] == "upper_char":
        return tuple(ascii_uppercase)
    if row["is_modular"]:
        return tuple(range(row["modulus"]))
    if op == "list_index":
        return tuple(sorted(row["op_params"]["ARR"]))
    return tuple(sorted(OUTPUT_SUPPORT.get(op, range(10, 90))))


def baseline(op, n, pool, supports, rng, occupied, demo):
    rows, gold_counts = [], Counter()
    draw = (make_row(op, "op_only", 0, item, rng, supports, demo=demo) for item in pool)
    if pool:
        candidates = list(draw)
        rng.shuffle(candidates)
        buckets = defaultdict(list)
        for row in candidates:
            buckets[row["gold"]].append(row)
        ordered = list(buckets)
        while len(rows) < n and ordered:
            ordered = [key for key in ordered if buckets[key]]
            for key in ordered:
                if len(rows) == n:
                    break
                while buckets[key]:
                    row = buckets[key].pop()
                    if reserve(row, occupied):
                        rows.append(row)
                        break
    else:
        for _ in range(200 * n):
            row = make_row(op, "op_only", 0, random_input(op, rng), rng, supports, demo=demo)
            if (
                op in {"list_index", "cond_select", "list_max4", "list_med3"}
                and demo
                and gold_counts[row["gold"]]
            ):
                continue
            if reserve(row, occupied):
                rows.append(row)
                gold_counts[row["gold"]] += 1
            if len(rows) == n:
                break
        if len(rows) != n:
            raise RuntimeError(f"{op}: exhausted random baseline sampling")
    for index, row in enumerate(rows):
        row.update(index=index, id=f"{'demo/' if demo else ''}{op}/op_only/{index:03d}")
    return rows


def order_rows(op, limit, pool, supports, rng, occupied, *, demo):
    """Visit each finite operand tuple once, keeping eligible shared pairs aligned."""
    results = {arm: [] for arm in arm_names(op)[1:]}
    if pool:
        candidates = list(pool)
        rng.shuffle(candidates)
    else:
        candidates = (random_input(op, rng) for _ in range(200 * limit))
    prefix = "demo/" if demo else ""
    for instance in candidates:
        for arm, rows in results.items():
            if len(rows) == limit:
                continue
            v, params = instance
            # For ordinary operators the surrounding tables cannot change instance identity.
            if op != "lookup_dict":
                key = operator_instance_key(dict(op=op, x0=v, op_params=params))
                if ("instance", arm, key) in occupied:
                    continue
            try:
                row = make_row(op, arm, len(rows), instance, rng, supports, demo=demo)
            except (KeyError, ValueError):
                continue
            if reserve(row, occupied):
                identity = sha256(json_bytes(operator_instance_key(row))).hexdigest()
                row["pair_id"] = f"{prefix}{op}/{identity}"
                rows.append(row)
        if all(len(rows) == limit for rows in results.values()):
            break
    if not pool and any(len(rows) < limit for rows in results.values()):
        raise RuntimeError(f"{op}: failed to populate a sampled order arm")
    return results


def cell_metadata(rows, target, demos):
    t2_sizes = Counter(len(row["t2"]) for row in rows if row["t2"])
    demo_sizes = Counter(len(row["t2"]) for row in demos if row["t2"])
    sizes = t2_sizes or (demo_sizes if not rows else {})
    n = len(rows)
    chance = sum(count / size for size, count in sizes.items()) / sum(sizes.values()) if sizes else None
    basis = "eval" if t2_sizes else "demo" if sizes else None
    return dict(
        clean_n=n,
        effective_n=n,
        target_n=target,
        domain_capped=n < target,
        shots=len(demos),
        t2_chance=chance,
        t2_chance_basis=basis,
        t2_size_counts={str(size): count for size, count in sorted(t2_sizes.items())},
    )


def build_dataset(n_baseline=120, n_paired=100):
    if min(n_baseline, n_paired) < 1:
        raise ValueError("Sample targets must be positive")
    eval_rows, demos, occupied, cells = [], [], set(), {}
    pools = {op: finite_inputs(op) for op in ATLAS}
    demo_groups = {}
    for demo, seed, sink in ((True, DEMO_SEED, demos), (False, EVAL_SEED, eval_rows)):
        for op, spec in ATLAS.items():
            rng = Random(f"{seed}/{op}")
            pool = pools[op]
            supports = range(spec.modulus) if spec.is_modular and op != "caesar_shift" else range(0, 100)
            n = SHOTS if demo else n_baseline
            groups = {"op_only": baseline(op, n, pool, supports, rng, occupied, demo)}
            groups.update(
                order_rows(op, SHOTS if demo else n_paired, pool, supports, rng, occupied, demo=demo)
            )
            for arm, rows in groups.items():
                sink.extend(rows)
                if demo:
                    if len(rows) < 2:
                        raise ValueError(f"{op}/{arm}: insufficient unique demonstrations")
                    demo_groups[op, arm] = rows
                else:
                    cells.setdefault(op, {})[arm] = cell_metadata(
                        rows, n_baseline if arm == "op_only" else n_paired, demo_groups[op, arm]
                    )
    audit = assert_clean_dataset(eval_rows, demos, shortcut_check=assert_shortcuts, verify_gold=assert_gold)
    return eval_rows, demos, cells, audit


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def write_dataset(directory=DATA_DIR, *, verify_tokenizers=False, n_baseline=120, n_paired=100):
    from runtime import audit_tokenizers

    rows, demos, cells, audit = build_dataset(n_baseline, n_paired)
    data = b"".join(json_bytes(row) + b"\n" for row in rows)
    tokenizer_audit = audit_tokenizers(rows, demos) if verify_tokenizers else None
    manifest = dict(
        schema=SCHEMA,
        n=len(rows),
        shots=SHOTS,
        cells=cells,
        audit=audit,
        dataset_sha256=sha256(data).hexdigest(),
        demos_sha256=sha256(json_bytes(demos)).hexdigest(),
        seeds={"demo": DEMO_SEED, "eval": EVAL_SEED},
        gold_verified=len(rows) + len(demos),
        tokenizer_audit=tokenizer_audit,
        demos=demos,
    )
    path, meta = directory / DATA_NAME, directory / MANIFEST_NAME
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".freeze.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"{directory}: use a new directory for a different frozen dataset")
        if meta.exists():
            previous = json.loads(meta.read_text())
            if (previous | {"tokenizer_audit": tokenizer_audit}) != manifest or not path.exists():
                raise FileExistsError(f"{meta}: frozen manifest differs")
            if not verify_tokenizers or previous == manifest:
                return previous
            old_audit = previous["tokenizer_audit"]
            if old_audit is not None and (
                {model: item["sha256"] for model, item in old_audit.items()}
                != {model: item["sha256"] for model, item in tokenizer_audit.items()}
            ):
                raise ValueError(f"{meta}: verified tokenizer fingerprints changed")
        if not path.exists():
            with atomic_text(path) as output:
                output.write(data.decode())
        write_json(meta, manifest)
    return manifest


def load_dataset(directory):
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    data = (directory / DATA_NAME).read_bytes()
    demos = manifest["demos"]
    if (
        manifest["schema"] != SCHEMA
        or sha256(data).hexdigest() != manifest["dataset_sha256"]
        or sha256(json_bytes(demos)).hexdigest() != manifest["demos_sha256"]
    ):
        raise ValueError("Frozen dataset or demo hash differs")
    rows = [json.loads(line) for line in data.splitlines()]
    expected = {
        (op, arm): cell["clean_n"] for op, arms in manifest["cells"].items() for arm, cell in arms.items()
    }
    expected_keys = {(op, arm) for op in ATLAS for arm in arm_names(op)}
    if (
        expected.keys() != expected_keys
        or len(rows) != manifest["n"]
        or Counter((row["op"], row["arm"]) for row in rows) != {key: n for key, n in expected.items() if n}
        or Counter((row["op"], row["arm"]) for row in demos)
        != {(op, arm): cell["shots"] for op, arms in manifest["cells"].items() for arm, cell in arms.items()}
        or len({row["id"] for row in [*rows, *demos]}) != len(rows) + len(demos)
    ):
        raise ValueError("Frozen dataset counts or IDs differ")
    grouped, grouped_demos = defaultdict(list), defaultdict(list)
    for row in rows:
        grouped[row["op"], row["arm"]].append(row)
    for row in demos:
        grouped_demos[row["op"], row["arm"]].append(row)
    for op, arms in manifest["cells"].items():
        for arm, cell in arms.items():
            if cell != cell_metadata(grouped[op, arm], cell["target_n"], grouped_demos[op, arm]):
                raise ValueError(f"Frozen cell metadata differs: {op}/{arm}")
    assert_clean_dataset(rows, demos)
    return rows, demos, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    parser.add_argument("--verify-tokenizers", action="store_true")
    args = parser.parse_args()
    report = write_dataset(args.out, verify_tokenizers=args.verify_tokenizers)
    print(
        f"{args.out}: {report['n']:,} evaluation rows, {len(report['demos'])} demos, "
        f"SHA-256 {report['dataset_sha256']}"
    )
    print(
        json.dumps({"hygiene": report["audit"], "tokenizers": report["tokenizer_audit"]}, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
