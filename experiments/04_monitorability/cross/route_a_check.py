from route_a import *
from check import new
from types import SimpleNamespace


def smoke(m, tok, seq, pre):
    with torch.device("meta"):
        rt = Runtime(m, new(m, False))
        rt.install()
    load_weights(rt, pre)
    suffix = enc(tok, resume(m))
    for mode in SKIP, MIN:
        a = next(a for a in matrix(m) if a["mode"] == mode)
        b = seq[a["split"], a["card"]][:1]
        expected = b[0]["x"] + (suffix if mode == SKIP else [])
        # Exercise both exact cap and the forced path with a full two-digit answer.
        if m == Q:
            output = enc(tok, "0") * a["cap"] + (suffix if mode == MIN else []) + enc(tok, "84<|im_end|>")
        else:
            output = enc(tok, "0") * a["cap"] + enc(tok, "84<|im_end|>")
        seen = []

        def fake(ids, *args, **kwargs):
            seen.extend(ids[0].tolist() if m == Q else [])
            if not seen and m == D:
                assert ids[0, : len(expected)].tolist() == expected
            z = torch.zeros(1, max(output) + 1)
            z[0, output.pop(0)] = 1
            if m == D:
                if len(output) == 2:
                    assert ids[0, -len(suffix) :].tolist() == suffix
                return z
            return SimpleNamespace(last_hidden_state=z[:, None], past_key_values=True)

        toy = SimpleNamespace(
            m=m,
            device="cpu",
            bb=fake,
            logits=lambda x: x,
            adapter=SimpleNamespace(pad_token_id=0, forward_last_logits=fake),
        )
        row = list(generate(toy, tok, b, a))[0]
        if m == Q:
            assert seen == b[0]["x"] + enc(tok, "0") * a["cap"] + suffix + enc(tok, "84")
        assert row["answer"] == "84" and row["thought_tokens"] == a["cap"] and not output
        assert row["thought_finish"] == ("forced" if mode == SKIP else "length")
    return rt.count


def main():
    torch.set_num_threads(2)
    rows, pre = bank()
    plan = dict(previous=previous(), arms=[a for m in (Q, D) for a in matrix(m)], tests={})
    prior = [a for m in (Q, D) for a in arms(m) if (OUT / (a["name"] + ".jsonl")).exists()]
    assert len(prior) == 39 and len([a for a in prior if a["split"] == PANEL]) == 11
    for a in prior:
        old = read(OUT / (a["name"] + ".jsonl"))
        assert len(old) == len(rows[a["split"]]) and {r["item_id"] for r in old} == {
            r["item_id"] for r in rows[a["split"]]
        }
    assert len({a["name"] for a in plan["arms"]}) == 66
    assert sum(SIZES[a["split"]] for a in plan["arms"]) == 4188
    for m in (Q, D):
        tok = tokenizer(m)
        seq, audit = encoded(m, tok, rows)
        plan[m] = audit
        plan["tests"][m] = smoke(m, tok, seq, pre)
        print(
            m,
            plan["tests"][m],
            len(audit["lengths"]),
            max(r["max_budget"] for r in audit["lengths"].values()),
        )
    plan["prior"] = prior
    plan["sources"] = {
        f.name: sha(f) for f in HERE.iterdir() if f.suffix in (".py", ".sh") and f.name != "route_a_report.py"
    }
    plan["passed"] = True
    save(PLAN, plan)
    print("Route A PASS. 66 arms / 4188 records, previous inputs SHA pinned")


if __name__ == "__main__":
    main()
