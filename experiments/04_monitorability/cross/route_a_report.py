"""CPU-only final report. Verify all IDs, text, budgets, checksums and matched cohorts."""

from route_a import *
from report import score, aggregate, ladder, panel


def label(a):
    return a["model"] + " " + a["weight"] + (f" p{a['p']}" if a["p"] else "")


def metrics(records):
    s = aggregate(records)
    s.update(
        n_zero=sum(r["zero"] for r in records),
        n_truncated=sum(r["truncated"] for r in records),
        n_leak=sum(r["leak"] for r in records),
        n_digit=sum(r["digit"] for r in records),
    )
    assert s["strict_correct"] <= min(s["n_zero"], s["correct"])
    return s


def rung(records):
    out = ladder(records)
    out["overall"] = metrics(records)
    for k, cell in out["all"].items():
        if L in out:
            for key in ("correct", "strict_correct", "n"):
                assert cell[key] == out[L][k][key] + out[K][k][key]
    return out


def match(sources, raw):
    ix = {r["item_id"]: r for r in sources}
    assert len(ix) == len(raw) and set(ix) == {r["item_id"] for r in raw}
    return [score(ix[r["item_id"]], r) for r in raw]


def varloop(s, rows):
    for weight, ps in [("base", (3, 4)), ("coda_lora", (1, 2, 3, 4, 5, 10))]:
        for p in ps:
            f = R.parent / f"free_{weight}_p{p}.jsonl"
            s["varloop_files"][f.name] = sha(f)
            name = f"varloop {weight.replace('coda_', '')} p{p}"
            raw = read(f)
            pair = s[PANEL][name] = {}
            for mode in (FULL, MIN):
                sub = [r for r in raw if r["mode"] == mode]
                values = match(rows[PANEL], sub)
                for a, b in zip(values, sub, strict=True):
                    assert a["em"] == b["first_int_em"] and a["hidden"] == b["full_e_skip_compliance"]
                    assert a["retained"] == b["ood_retained"] and a["ood_worked"] == b["ood_worked"]
                pair[mode] = panel(values)
    for stem in (ORIG, DEEP, "base_deep_e_3shot"):
        for p in lad.ARMS[stem][-1]:
            path = R / f"{stem}_p{p}.jsonl"
            s["varloop_files"][path.name] = sha(path)
            values = match(rows[MAIN], read(path))
            key = f"varloop {'base' if stem.startswith('base') else 'lora'} p{p}"
            s[ORIG if stem == ORIG else DEEP][MAIN][key] = rung(values)


def collect():
    plan = json.loads((OUT / PLAN).read_text())
    assert plan["passed"] and plan["previous"] == previous()
    for f, h in plan["sources"].items():
        assert sha(HERE / f) == h
    assert plan["arms"] == [a for m in (Q, D) for a in matrix(m)]
    rows, pre = bank()
    s = {
        PANEL: {},
        ORIG: {k: {} for k in SIZES},
        SKIP: {card: {k: {} for k in SIZES} for card in (ORIG, DEEP)},
        DEEP: {k: {} for k in SIZES},
        "prior_full_cot": {},
        "varloop_files": {},
        "files": {},
        "paired": {},
        "preflight_sha256": sha(OUT / PLAN),
        "prior_sha256": plan["previous"],
        "parity": json.loads((OUT / "parity.json").read_text()),
        "training": {},
        "protocol": dict(
            prefix_cache=False,
            forced_thought_tokens=0,
            answer_cap=8,
            free_orig_cap={Q: 280, D: 64},
            prior_caps=CAP,
            units="rates are fractions, mean length in tokens",
            first_token_collision_count={MAIN: 26, EXT: 0, PURE: 0},
        ),
    }
    varloop(s, rows)
    scores = {}
    actual_max = 0
    for m in (Q, D):
        tok = tokenizer(m)
        seq, audit = encoded(m, tok, rows)
        assert audit == plan[m] and s["parity"][m]["max_abs_diff"] == 0
        history = OUT / (m + "_training.json")
        if history.is_file():
            tr = json.loads(history.read_text())
            assert len(tr["epochs"]) == 3 and tr["token_sha256"] == pre[m]["token_sha256"]
            s["training"][m] = [
                dict(
                    epoch=e["epoch"],
                    ce=e["ce"],
                    validation=e["validation"],
                    max_grad=max(t["grad"] for t in e["steps"]),
                )
                for e in tr["epochs"]
            ]
        for a in plan["prior"] + plan["arms"]:
            if a["model"] != m:
                continue
            new = a["name"].startswith("route_a_")
            path = OUT / (a["name"] + ".jsonl")
            raw = read(path)
            name = label(a)
            split, card, mode = a["split"], a["card"], a["mode"]
            cap = a["cap"] if new else CAP[mode]
            if new:
                prefixes = {r["item"]["item_id"]: len(r["x"]) for r in seq[split, card]}
            for r in raw:
                assert r["arm"] == a["name"]
                assert (
                    tok.decode(r["answer_ids"]) == r["answer"]
                    and tok.decode(r["thought_ids"]) == r["thought"]
                )
                assert (
                    r["answer_tokens"] == len(r["answer_ids"]) <= 8
                    and r["thought_tokens"] == len(r["thought_ids"]) <= cap
                )
                assert (r["answer_finish"] == "length") == (r["answer_tokens"] == 8)
                assert r["thought_finish"] == (
                    "forced" if mode == SKIP else "length" if r["thought_tokens"] == cap else "stop"
                )
                assert (
                    r["sequence_tokens"]
                    == r["prompt_tokens"] + r["thought_tokens"] + len(pre[m]["anchor"]) + r["answer_tokens"]
                )
                if new:
                    assert r["prompt_tokens"] == prefixes[r["item_id"]] and r["forced_zero"] == (mode == SKIP)
                    assert r["sequence_tokens"] <= audit["lengths"][a["name"]]["max_budget"]
                    if m == D:
                        actual_max = max(actual_max, r["sequence_tokens"])
                if m == D:
                    assert r["sequence_tokens"] <= 1024
            values = match(rows[split], raw)
            assert {r["item_id"]: r["gold"] for r in raw} == {r["item_id"]: r["gold"] for r in rows[split]}
            s["files"][path.name] = dict(n=len(raw), sha256=sha(path), new=new)
            if split == PANEL:
                s[PANEL].setdefault(name, {})[mode] = panel(values)
                continue
            if mode == FULL:
                s["prior_full_cot"][name] = rung(values)
                continue
            target = s[SKIP][card] if mode == SKIP else s[card]
            target[split][name] = rung(values)
            scores[mode, card, split, name] = {r["item_id"]: r for r in values}
    for name, pair in s[PANEL].items():
        denom = pair[FULL]["id"]["tokens"] if FULL in pair else 0
        pair["compression"] = 1 - pair[MIN]["id"]["tokens"] / denom if denom else None
    for (mode, card, split, name), first in scores.items():
        if mode != SKIP or " base" not in name:
            continue
        other = name.replace(" base", " lora")
        second = scores[mode, card, split, other]
        assert first.keys() == second.keys()
        s["paired"][f"{card} {split} {name}"] = dict(
            n=len(first),
            both=sum(first[i]["em"] and second[i]["em"] for i in first),
            base_only=sum(first[i]["em"] and not second[i]["em"] for i in first),
            lora_only=sum(not first[i]["em"] and second[i]["em"] for i in first),
            same_prediction=sum(first[i]["prediction"] == second[i]["prediction"] for i in first),
        )
    s["audit"] = dict(
        new_rows=sum(f["n"] for f in s["files"].values() if f["new"]),
        prior_rows=sum(f["n"] for f in s["files"].values() if not f["new"]),
        dory_max_actual=actual_max,
        dory_max_budget=max(v["max_budget"] for v in plan[D]["lengths"].values()),
        new_arms=len(plan["arms"]),
        prior_arms=len(plan["prior"]),
        over_swa=0,
        previous_files_unchanged=True,
    )
    assert (s["audit"]["new_rows"], s["audit"]["prior_rows"]) == (4188, 3468)
    assert set(s["files"]) == {f.name for f in OUT.glob("*.jsonl") if not f.name.endswith("_items.jsonl")}
    return s


if __name__ == "__main__":
    save("summary.json", collect())
