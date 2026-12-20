"""Read only the four frozen banks and validate Dory answer boundaries."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
from core.engine import ARTIFACT_ROOT as CLEAN
from core.engine import output, ARTIFACT_ROOT, TASKS

OUT = output("02_whitebox/dory")
TRIO, HUNT = "trio", "logic"
ATLAS = ROOT / "experiments/02_whitebox/atlas"
sys.path[:0] = list(map(str, (ROOT, ATLAS, HERE.parent / "chains")))
import trio
import logic as hunt
from core.prompt import SYSTEM, Prompt, encode, decode, assert_empty_thinking, valid_first_token
from core.score import choice_token_ids
from core.operators import assert_disjoint_first_tokens
from core.dory import _render_chat_or_base, _user_text
from core import dory as models
from run_stage3a import match_pairs

OPS = "lookup_dict compare_gt list_max4 mod_only_m7 mul_const7 floordiv_2 add_2d_carry sub_2digit mod_add_m23 bitwise_xor_4b".split()
PS = (1, 2, 4, 8)
MODEL = "dory_4b"
LABELS = list("ABCDE")


def save(name, data):
    dest = OUT / name
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(dest)


def source(subdir, hashes):
    folder = CLEAN / subdir
    manifest = json.loads((folder / "manifest.json").read_bytes())

    def checked(stem):
        data = (folder / (stem + ".jsonl")).read_bytes()
        digest = sha256(data).hexdigest()
        assert digest == manifest[stem + "_sha256"]
        hashes[Path(subdir).name + "/" + stem] = digest
        return list(map(json.loads, data.splitlines()))

    rows = checked("dataset")
    if "demos" in manifest:
        demos = manifest["demos"]
        digest = sha256(json.dumps(demos, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert digest == manifest["demos_sha256"]
        hashes[Path(subdir).name + "/demos"] = digest
    else:
        demos = checked("demos") if "demos_sha256" in manifest else []
    return rows, demos


def render(tok, row, demos, task):
    items = [*demos, row]
    if task == 7:
        op = row["op"]
        rule = (trio.RULES | hunt.RULES)[op].format(k=row["k"])
        users = [r["statement"] for r in items]
        if op in (hunt.LOGIC, hunt.SWAP):
            start, rest = users[0].split("\n", 1)
            users[0] = "\n".join((start, rule, rest))
        else:
            users[0] = rule + "\n" + users[0]
    else:
        users = [_user_text(r, r["statement"]) for r in items]
    pairs = [(u, "Answer: " + str(d["gold"])) for u, d in zip(users[:-1], demos, strict=True)]
    integer = row["answer_type"] == "int"
    cue = "Answer: " if integer else "Answer:"
    text = _render_chat_or_base(MODEL, tok, SYSTEM, pairs, users[-1], cue)
    assert_empty_thinking(text)
    assert text.endswith("<think></think>" + cue) and text.count("Answer:") == len(items)
    ids = encode(tok, text)
    boundary = ids[-2:] if integer else ids[-1:]
    assert decode(tok, boundary) == cue[6:] and (not integer or ids[-1] == 1032)
    candidates = {}
    for value in LABELS if task == 1 else row.get("domain", [row["gold"]]):
        tail = encode(tok, ("" if integer else " ") + str(value))
        assert (integer or len(tail) == 1) and decode(tok, boundary + tail) == ": " + str(value)
        assert encode(tok, text + ("" if integer else " ") + str(value)) == ids + tail
        candidates[value] = tail[0]
        if value == row["gold"]:
            gold = tuple(tail)
    if task == 7 and (row["op"], row["k"]) != (trio.TREE, 4):
        assert len(set(candidates.values())) == len(candidates)
    if integer:
        assert valid_first_token(decode(tok, gold[:1]), "int")
    return Prompt(ids, gold, 1032 if integer else None), candidates


def audit_names(tok, rows):
    # Each intermediate domain occurs twice, first as values and then as keys.
    domains = defaultdict(set)
    for r in rows:
        assert len(r["tables"]) == r["hop"]
        for j, table in enumerate(r["tables"]):
            assert len(table) == 50
            for a, b in table:
                domains[j].add(a)
                domains[j + 1].add(b)
    assert len(domains) == 7 and all(len(v) == 50 for v in domains.values())
    audit = {}
    for form, prefix in [("bare", ""), ("space", " ")]:
        owners = defaultdict(list)
        for j, words in domains.items():
            for word in sorted(words):
                owners[encode(tok, prefix + word)[0]].append((j, word))
        audit[form] = dict(
            unique=len(owners),
            shared_ids=sum(len(v) > 1 for v in owners.values()),
            cross_domain_ids=sum(len({j for j, w in v}) > 1 for v in owners.values()),
        )
    return audit


def load(tok):
    hashes = {}
    assert encode(tok, "Answer: ")[-1] == 1032 and decode(tok, [1032]) == " "
    rows, _ = source("data/E02_nhop_pointer_chase/loop_lens_45deg", hashes)
    lens = [r for r in rows if r["arm"] == "question_first" and r["panel"] == "big50_clean"]
    assert Counter(r["hop"] for r in lens) == {i: 100 for i in range(1, 7)}
    rows, examples = source("data/E04_operator_atlas", hashes)
    ops = {op: [r for r in rows if r["op"] == op and r["arm"] == "op_only"] for op in OPS}
    demos = defaultdict(list)
    for d in examples:
        if d["op"] in OPS and d["arm"] == "op_only":
            demos[d["op"], d["arm"]].append(d)
    chains = []
    namespaces = 0
    for bank, n in [(TRIO, 420), (HUNT, 430)]:
        rows, examples = source(TASKS / bank, hashes)
        assert len(rows) == n
        chains.extend(rows)
        for d in examples:
            demos[d["op"], d["arm"]].append(d)
        for r in rows + examples:
            if bank == TRIO:
                groups = trio.namespace_groups(r)
            elif r["op"] == hunt.FSM:
                groups = [list(m) for _, m in r["steps"]] + [r["domain"]]
            else:
                continue
            if groups:
                assert_disjoint_first_tokens(tok, *[list(map(str, g)) for g in groups])
                namespaces += 1
    sig = sha256()
    lengths = {}
    for task, groups in [(1, {"E02": lens}), (3, ops), (7, {"chains": chains})]:
        for key, group in groups.items():
            for r in group:
                ds = [] if task == 1 else demos[r["op"], r["arm"]]
                assert len(ds) == (0 if task == 1 else 3)
                prompt, choices = render(tok, r, ds, task)
                r.update(
                    prompt=prompt,
                    candidates=choices,
                    n_tokens=len(prompt.ids),
                    over_swa=len(prompt.ids) > 1024,
                )
                sig.update(json.dumps([r["id"], prompt.ids, prompt.gold_ids, choices]).encode())
            lengths[key] = dict(
                n=len(group), max=max(r["n_tokens"] for r in group), over=sum(r["over_swa"] for r in group)
            )
    pairs = {
        op: match_pairs([(r, r["prompt"]) for r in group], f"202612070403/{op}") for op, group in ops.items()
    }
    audit = dict(
        source_sha256=hashes,
        encoded_sha256=sig.hexdigest(),
        lengths=lengths,
        entity_tokens=audit_names(tok, lens),
        namespaces_checked=namespaces,
        no_thinking=True,
        space_token=1032,
        answer_ids=encode(tok, "Answer: "),
        choice_tokens=choice_token_ids(tok, LABELS),
        pairs={op: min(40, len(v)) for op, v in pairs.items()},
    )
    return lens, ops, pairs, chains, audit


if __name__ == "__main__":
    tok = models.load_tokenizer_for_model(MODEL, models.DORY)
    audit = load(tok)[-1]
    print(audit)
    save("preflight.json", audit)
