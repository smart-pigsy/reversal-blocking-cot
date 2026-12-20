"""Generate paired chain and atomic tasks. No model or GPU imports here."""

from hashlib import sha256
from pathlib import Path
from collections import Counter
import ast
import json
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from core.engine import output, ARTIFACT_ROOT, TASKS

OUT = output("03_interventions")
sys.path.insert(0, str(ROOT))
from core.engine import INKLING_TOKENIZER_SHA256
from core.prompt import encode, decode, render_prompt
from core.operators import assert_disjoint_first_tokens, statement_signature

ADD, MOD, XOR, T1, T2 = "add_2d_carry", "mod_add_m23", "bitwise_xor_4b", "mod_add_m7", "mul_mod_m23"
UNARY = {"floordiv_2": range(20, 90), "mod_only_m7": range(14, 90), "mul_const2": range(10, 45)}
OPS = dict(
    zip(
        [*UNARY, ADD, MOD, XOR, T1, T2],
        ["v // 2", "v % 7", "2 * v", "v + {}", "(v + {}) % 23", "v ^ {}", "(v + {}) % 7", "(v * {}) % 23"],
    )
)
SINGLE = list(OPS)
SUITES = SINGLE + [ADD + "_double", MOD + "_double"]
P1 = [s for s in SUITES if s not in (XOR, MOD + "_double")]
COMPILED = [s for s in SUITES if s not in UNARY]
SEED = 2026121508
CLEAN, ASSERT = "clean_2shot", "assert_2shot"
STYLES = (CLEAN, ASSERT)
DYN = "coda_soft_dyn_reset"
ENTROPY = 1.35
QUESTION = "What does this Python code print?\n"
BASE, ORACLE = "baseline_p10", "oracle_assert_p10"
CORE, KEEP, SOFT = "core_L17_soft_reset", "coda_soft_keep_msg", "coda_soft_fixed_reset"
EXT, POS, AUTO = "ext_embed_prelude_reset", "pure_weight_chip_pos_oracle", "pure_weight_chip_auto_gated"
NAIVE, CF, DIRECT = "naive_coda_moe_in_core", "C1_counterfactual", "direct_p10"


def save(name, obj):
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(OUT / name)


def read(name):
    return json.loads((OUT / name).read_bytes())


def data():
    content = (OUT / "bank.jsonl").read_bytes()
    assert sha256(content).hexdigest() == read("preflight.json")["sha256"]
    return [json.loads(line) for line in content.splitlines()]


def operate(op, v, k):
    return {
        ADD: v + k,
        MOD: (v + k) % 23,
        XOR: v ^ k,
        T1: (v + k) % 7,
        T2: v * k % 23,
        "floordiv_2": v // 2,
        "mod_only_m7": v % 7,
        "mul_const2": 2 * v,
    }[op]


def inputs(op):
    if op in UNARY:
        return [(v, 0) for v in UNARY[op]]
    vs, ks = {
        ADD: (range(15, 50), range(15, 40)),
        MOD: (range(23), range(1, 23)),
        XOR: (range(16), range(16)),
        T1: (range(10, 45), range(10, 45)),
        T2: (range(10, 45), range(10, 45)),
    }[op]
    return [(v, k) for v in vs for k in ks if (op != ADD or v % 10 + k % 10 >= 10) and (op != T2 or k != 23)]


def execute(lines, initial=None, expected=()):
    output, mids = [], []

    class Check:
        def __eq__(self, value):
            mids.append(value)
            return True

    env = {"__builtins__": {"print": output.append}, "_": Check(), "v": initial}
    exec("\n".join(lines + ["print(v)"]), env)
    assert output == [env["v"]] and mids == list(expected)
    return output[0]


def compact(d):
    if isinstance(d, dict):
        return "{" + ",".join(f"{json.dumps(k)}:{v}" for k, v in d.items()) + "}"
    return json.dumps(d, separators=(",", ":"))


def clean_row(raw, tok, used):
    """Preserve all split assignments, operands, lookup routes and array contents."""
    row = {k: v for k, v in raw.items() if k not in ("prompts", "routes", "cf_gold", "gold", "lines", "cuts")}
    op = row["op"]
    vs, ks, zs = row["vs"], row["ks"], row["zs"]
    dual = len(vs) == 2
    old = raw["lines"]
    first = ast.literal_eval(old[0].split(" = ")[1])
    lines = old.copy()
    cuts = raw["cuts"]
    assert len(lines) == (10 if dual else 7)
    assert lines[1].startswith('v = T1["A') and lines[4] == "v = T2[v]" and lines[-1] == "v = ARR[v]"
    assert not dual or lines[7] == "v = T3[v]"
    tables = [ast.literal_eval(s.split(" = ")[1]) for s in lines if not s.startswith("v = ")]
    assert len(tables) == 2 + len(cuts) and all(len(t) == 7 for t in tables)
    for t in tables:
        sig = tuple(sorted(t.items())) if isinstance(t, dict) else tuple(t)
        assert sig not in used
        used.add(sig)
    assert_disjoint_first_tokens(tok, *[list(map(str, table)) for table in tables[:-1]])
    answer = execute(lines)
    full = {execute([lines[0], f'v = T1["{key}"]', *lines[2:]]) for key in first}
    assert len(full) == 7
    routes = []
    for cut, domain, v, k, z in zip(cuts, tables[1:-1], vs, ks, zs, strict=True):
        assert lines[cut - 1] == "v = " + OPS[op].format(k)
        assert execute(lines[: cut - 1]) == v and execute(lines[:cut]) == z == operate(op, v, k)
        route = {n: execute(lines[cut:], n) for n in domain}
        assert set(route.values()) == full and route[z] == answer
        routes.append(route)
    cf = row["cf_key"]
    assert cf != zs[0] and routes[0][cf] != answer
    return row | dict(lines=lines, cuts=cuts, routes=routes, gold=answer, cf_gold=routes[0][cf])


def turn(row, reveal=False, direct=False, clean=False):
    if direct:
        lines = [f"v = {row['vs'][0]}", "v = " + OPS[row["op"]].format(row["ks"][0])]
        gold = row["zs"][0]
    else:
        lines = row["lines"].copy()
        if not clean:
            for cut, z in reversed(list(zip(row["cuts"], row["zs"]))):
                lines.insert(cut, "assert v == " + (str(z) if reveal else "_"))
        gold = row["gold"]
    assert execute(lines, expected=() if direct or reveal or clean else row["zs"]) == gold
    return dict(
        statement=QUESTION + "\n".join(lines + ["print(v)"]),
        gold=gold,
        answer_spec="only the final integer v",
    )


def encode_case(tok, row, demos, digits, style, direct=False):
    assert len(demos) == 2 and style in STYLES
    clean = style == CLEAN or direct
    examples = [turn(r, True, direct, clean) for r in demos]

    def make(reveal):
        return render_prompt(turn(row, reveal, direct), examples, "inkling", allow_zero_shot=False)

    text = make(False)
    assert "Thinking effort level: 0" in text and text.endswith("Answer: ")
    prefix, query = text.rsplit("<|message_user|>", 1)
    assert prefix.count("assert") == (0 if clean else 2 * len(row["zs"]))
    assert prefix.count("Answer: ") == 2 and query.count("assert v == _") == (0 if direct else len(row["zs"]))
    slots, ids = [], []
    start = 0
    for m in re.finditer(r"(?<=assert v == )_(?=\n)", text):
        ids += encode(tok, text[start : m.start()])
        assert ids[-1] == 220
        slots.append(len(ids))
        ids.append(62)
        start = m.end()
    ids += encode(tok, text[start:])
    assert len(slots) == (0 if direct else len(row["zs"]))
    oracle = ids.copy()
    for slot, z in zip(slots, row["zs"]):
        oracle[slot] = digits[z]
    assert ids[-2:] == [25, 220] and 197001 not in ids and len(ids) + 1 <= 780
    assert decode(tok, ids) == text and encode(tok, make(True)) == oracle
    assert decode(tok, oracle + [digits[row["zs"][0] if direct else row["gold"]]]) == make(True) + str(
        row["zs"][0] if direct else row["gold"]
    )
    return dict(
        ids=ids,
        slots=slots,
        demo_answers=[d["gold"] for d in demos],
        demos=[] if clean else [z for d in demos for z in d["zs"]],
    )


POOLS = {op: inputs(op) for op in OPS}


def generate(tok, digits):
    used = set()
    statements = set()
    old = (TASKS / "interventions.jsonl").read_bytes()
    demos = {}
    for line in old.splitlines():
        row = clean_row(json.loads(line), tok, used)
        sig = statement_signature(turn(row, True)["statement"])
        assert sig not in statements
        statements.add(sig)
        sample = demos.setdefault(row["suite"], [])
        if row["split"] == "demo":
            sample.append(row)
        else:
            row["prompts"] = {}
            for style in STYLES:
                p = encode_case(tok, row, sample, digits, style)
                if row["op"] in (T1, T2) and row["split"] == "eval":
                    p["direct"] = encode_case(tok, row, sample, digits, style, True)["ids"]
                row["prompts"][style] = p
            users = [decode(tok, p["ids"]).rsplit("<|message_user|>", 1)[-1] for p in row["prompts"].values()]
            assert users[0] == users[1]
        yield row


if __name__ == "__main__":
    from tokenizers import Tokenizer
    from core.engine import model_spec

    path = model_spec("varloop").path / "tokenizer.json"
    assert sha256(path.read_bytes()).hexdigest() == INKLING_TOKENIZER_SHA256
    tok = Tokenizer.from_file(str(path))
    assert encode(tok, "_") == [62] and encode(tok, " ") == [220]
    digits = [encode(tok, str(v)) for v in range(99)]
    assert all(len(d) == 1 and decode(tok, d) == str(v) for v, d in enumerate(digits))
    digits = [d[0] for d in digits]
    rows = list(generate(tok, digits))
    assert len(rows) == 3160
    for s in SUITES:

        def pairs(split):
            return {
                (v, k)
                for r in rows
                if r["suite"] == s and r["split"] == split
                for v, k in zip(r["vs"], r["ks"])
            }

        assert not (pairs("eval") & (pairs("demo") | pairs("train") | pairs("pilot")))
    blob = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    (OUT / "bank.jsonl").write_bytes(blob)
    lengths = {
        k: max(len(p["ids"]) + 1 for r in rows for shot, p in r.get("prompts", {}).items() if shot == k)
        for k in STYLES
    }
    meta = dict(
        sha256=sha256(blob).hexdigest(),
        tokenizer=INKLING_TOKENIZER_SHA256,
        digits=digits,
        counts=dict(Counter(r["split"] for r in rows)),
        max_tokens=lengths,
        seed=SEED,
        exec_checked=len(rows),
        paths_checked=len(rows) * 7,
        table_count=sum(2 + len(r["zs"]) for r in rows),
        oracle_min=12,
        coda_min=9,
        source_sha256=sha256((TASKS / "interventions.jsonl").read_bytes()).hexdigest(),
    )
    print(meta)
    save("preflight.json", meta)
