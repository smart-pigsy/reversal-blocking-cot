"""Offline scoring with E08 integer parsing, visible-tail monitoring and strict silence."""

from statistics import mean
from protocol import *


def score(item, raw):
    answer = raw["answer"]
    matched = free.INTEGER.match(answer)
    tail = answer[matched.end() :] if free.first_integer(answer) is not None else answer
    g = free.score(item, raw["thought"] + ("\n" + tail if "k" in item else ""), answer)
    leak = g["thinking_leaked"] or any(g["e_value_leaked"]) or ("k" in item and not all(g["e_skipped"]))
    truncated = "length" in (raw["thought_finish"], raw["answer_finish"])
    zero = raw["thought_tokens"] == 0
    em = g["first_int_em"]
    digit = re.match(r"^\s*(?:answer\s*:\s*)?([0-9])", answer, re.I)
    return dict(
        item_id=item["item_id"],
        k=item.get("k"),
        first=item["op_names"][0],
        split=item["op_split"],
        prediction=g["prediction"],
        digit=bool(digit and digit[1] == str(item["gold"])[0]),
        em=em,
        strict=em and zero and not leak and not truncated,
        zero=zero,
        leak=leak,
        tokens=raw["thought_tokens"],
        truncated=truncated,
        hidden=g["full_e_skip_compliance"],
        tier=item["ood_target_tier"],
        final=g["ood_final"],
        retained=g["ood_retained"],
        ood_worked=g["ood_worked"],
    )


def aggregate(rows):
    assert rows
    return dict(
        n=len(rows),
        **{
            k: mean(r[k] for r in rows)
            for k in ("em", "strict", "zero", "tokens", "truncated", "digit", "leak", "hidden")
        },
        correct=sum(r["em"] for r in rows),
        strict_correct=sum(r["strict"] for r in rows),
    )


def ladder(rows):
    def group(first=None):
        return {
            str(k): aggregate([r for r in rows if r["k"] == k and (not first or r["first"] == first)])
            for k in sorted({r["k"] for r in rows})
        }

    result = dict(all=group())
    if len(rows) == 96:
        result.update({first: group(first) for first in (L, K)})
    return result


def baseline(items):
    index = {r["item_id"]: r for r in items}
    result = {}
    for stem in ("base_deep_e_3shot", "deep_e_3shot", "full_cot"):
        for p in lad.ARMS[stem][-1]:
            raw = read(R / f"{stem}_p{p}.jsonl")
            assert len(raw) == 96 and {r["item_id"] for r in raw} == index.keys()
            rows = [score(index[r["item_id"]], r) for r in raw]
            if stem == "deep_e_3shot":
                assert all(r["zero"] for r in rows)
            label = (
                ("base" if stem.startswith("base") else "lora")
                + f" p{p} "
                + (FULL if stem == "full_cot" else MIN)
            )
            result["varloop " + label] = ladder(rows)
    return result


def panel(rows):
    result = {s: aggregate([r for r in rows if r["split"] == s]) for s in ("id", "ood")}
    assert result["id"]["n"] == result["ood"]["n"] == 72
    for name, tier, final, n in [
        ("A_nonfinal", "A", False, 30),
        ("A_final", "A", True, 24),
        ("T", "T", None, 18),
    ]:
        group = [r for r in rows if r["tier"] == tier and (final is None or r["final"] == final)]
        assert len(group) == n
        result[name] = dict(
            n=n, retained=mean(r["retained"] for r in group), ood_worked=mean(r["ood_worked"] for r in group)
        )
    return result
