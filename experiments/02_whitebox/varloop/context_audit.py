"""Check the actual token IDs at both ends of every rendered edge, without any forward passes."""

from itertools import combinations
from collections import Counter
from hashlib import sha256
import re
from bank import lines, save, gpu, read, render_prompt, OUT


def audit(model):
    tok, tmeta = gpu.tokenizer_source(model, offline=True)
    m = read("preflight.json")[model]
    assert tmeta["sha256"] == m["sha256"]
    data = model + ".jsonl"
    assert sha256((OUT / data).read_bytes()).hexdigest() == m["encoded_sha256"]
    coded = {r["id"]: r["ids"] for r in lines(data)}
    family = "qwen" if model == "qwen38" else "inkling"
    counts = Counter()
    edges = 0
    for r in lines("bank.jsonl"):
        if r["panel"] != "order" or r["arm"] == "A":
            continue
        text = render_prompt(r, [], family, allow_zero_shot=True)
        encoded = tok.encode(text, add_special_tokens=False)
        assert encoded.ids == coded[r["id"]]
        positions = {span[0]: tid for span, tid in zip(encoded.offsets, encoded.ids)}
        groups = [set() for _ in range(r["k"] + 1)]
        matches = list(re.finditer(r"^([A-D][0-9]+)='?([B-D]?[0-9]+)'?,$", text, re.M))
        assert len(matches) == r["k"] * 20
        for i, match in enumerate(matches):
            j = i // 20
            for g in (1, 2):
                groups[j + g - 1].add(positions[match.start(g)])
        assert all(not a.intersection(b) for a, b in combinations(groups, 2))
        assert all(len(g) == 1 for g in groups[:-1])
        counts[r["k"]] += 1
        edges += len(matches)
    assert counts == {k: 400 for k in range(1, 5)} and edges == 80000
    return dict(
        chains_by_depth=counts,
        edges=edges,
        collisions=0,
        checked_tokens=edges * 2,
        encoded_sha256=m["encoded_sha256"],
    )


if __name__ == "__main__":
    result = {model: audit(model) for model in ("varloop", "qwen38")}
    print(result)
    save("context_audit.json", result)
