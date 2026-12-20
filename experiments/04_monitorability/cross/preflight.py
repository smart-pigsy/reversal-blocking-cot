import math
from check import unit, new, LowRank
from protocol import *
from worker import generate, ce, advance, Runtime, torch
from report import score, aggregate, baseline
from tail import COUNTS


def tests(m, tok, rows):
    tiny = unit(m)
    gate = LowRank(torch.nn.Linear(16, 3 * 512), 4, 256)
    x = torch.randn(2, 3, 16)
    with torch.no_grad():
        gate.B.normal_()
        diff = (gate(x) - gate.base(x)).view(2, 3, 3, 512)
        assert not diff[..., 256:].any() and diff[..., :256].abs().sum(-1).min() > 0
    rt = Runtime(m, new(m, True).bfloat16())
    rt.install(True)
    sample = [
        dict(x=[1, 2, 3], y=[6, 7, 8], item=rows[MAIN][0], offset=0),
        dict(x=[3, 4], y=[9], item=rows[MAIN][1], offset=6),
    ]
    z = rt.prefix(torch.tensor([[1, 2, 3, 6, 7, 8], [3, 4, 9, 0, 0, 0]]), 2)
    store = torch.cat((z[0], z[1, :3]))
    loss, n = ce(rt, store, sample)
    assert n == 4
    (loss / n).backward()
    assert rt.gradients() > 0

    class Dummy:
        pad_token_id = 0
        eos_token_id = 12

        def convert_tokens_to_ids(self, tag):
            return 12

        def encode(self, *args, **kwargs):
            return [13, 14]

        def decode(self, ids):
            return "".join(map(str, ids))

    class Predict:
        def __init__(self):
            self.i = 0

        def __call__(self, h):
            out = torch.zeros(len(h), 32)
            t = ([13, 0, 4, 12] if m == Q else [13, 4, 12])[self.i]
            self.i += 1
            out[:, t] = 1
            return out

    if m == Q:
        rt.logits = Predict()
    else:
        f = Predict()
        orig = rt.adapter.forward_last_logits
        rt.adapter.forward_last_logits = lambda *args: f(orig(*args))
    result = list(generate(rt, Dummy(), sample, dict(mode=MIN, p=2, name="test")))
    assert all(
        r["answer"] == "4" and not r["thought_tokens"] and r["answer_finish"] == "stop" for r in result
    )
    s = dict(thought_ids=[], answer_ids=[], forced=[], thought_finish="", answer_finish="")
    for _ in range(2 + 8 + (2 if m == Q else 0)):
        advance(s, 4, {13}, Dummy(), 2, [13, 14], m == Q)
    assert s["thought_finish"] == s["answer_finish"] == "length" and len(s["answer_ids"]) == 8
    item = rows[MAIN][0]
    raw = dict(thought="", answer="84", thought_finish="stop", answer_finish="stop", thought_tokens=0)
    assert score(item, raw)["strict"]
    assert not score(item, dict(raw, answer_finish="length"))["strict"]
    assert not score(item, dict(raw, thought=" ", thought_tokens=1))["strict"]
    assert not score(item, dict(raw, answer="84 s1 = 48"))["strict"]
    assert not score(item, dict(raw, answer="840"))["em"]
    return dict(full_count=COUNTS[m], tiny=tiny, gate=True, decode=True, completion_ce=True, strict=True)


def main():
    torch.set_num_threads(2)
    rows, hashes = frozen()
    supplements(rows)
    result = dict(
        frozen=hashes, supplements={s: sha(OUT / (s + "_items.jsonl")) for s in [EXT, PURE]}, tests={}
    )
    result["arms"] = [a for m in (Q, D) for a in arms(m)]
    assert len({a["name"] for a in result["arms"]}) == 39
    assert sum(len(rows[a["split"]]) for a in result["arms"]) == 3468
    assert len(baseline(rows[MAIN])) == 12
    for m in Q, D:
        tok = tokenizer(m)
        seq, audit = prepare(m, tok, rows)
        print(m, audit["lengths"])
        assert len(seq["train"]) == 3160 and len(seq["validation"]) == 144
        if m == D:
            assert [
                audit["lengths"][s]["max_free"]
                for s in ("eval_panel_full_cot", "ext_56e_minimal_eat", "pure_dict_minimal_eat")
            ] == [1024, 1013, 1002]
        result[m] = audit
        result["tests"][m] = tests(m, tok, rows)
    for split in EXT, PURE:
        name = split + "_audit.json"
        a = json.loads((OUT / name).read_text())
        a["first_token_collisions"] = {m: result[m]["first_token_collisions"][split] for m in (Q, D)}
        save(name, a)
    result["sources"] = {f.name: sha(f) for f in HERE.iterdir() if f.suffix in (".py", ".sh")}
    result["passed"] = True
    save("preflight.json", result)
    print("PASS 39 arms, 3468 rows")


if __name__ == "__main__":
    main()
