"""Recompute all statistics from per-trial data on CPU."""

from collections import Counter, defaultdict
import numpy as np
from bank import OUT, ADD, MOD, LOOK, lines, read, write_lines, decode, gpu, SEED
from core.probe import ridge_oof
from core.prompt import valid_first_token
from core.score import score_text
from analyze import folds_for, CORE_SKILL

MODELS = ["varloop_p1", "varloop_p3", "varloop_p5", "varloop_p10", "qwen38_t1"]
OPS = [ADD, MOD, LOOK]
ARMS = ["EA", "AE", "A"]
BANK = {r["id"]: r for r in lines("bank.jsonl")}
ENC = {r["id"]: r for r in lines("varloop.jsonl")}
TOKENIZER = gpu.tokenizer_source("varloop", offline=True)[0]


def rate(rows):
    return float(np.mean(rows))


def behavior(name):
    rows = lines(name + ".raw.jsonl")
    expect = {k for k, r in BANK.items() if r["panel"] == "order"}
    assert {x["id"] for x in rows} == expect and len(rows) == 2400
    bins = defaultdict(list)
    for r in rows:
        ref = BANK[r["id"]]
        assert r["gold"] == ref["gold"] and r["length"] + 8 <= 1024
        s = score_text(r["text"], r["gold"], "int")
        assert all(s[k] == r[k] for k in ("Raw", "prediction", "refused", "thinking_leaked"))
        bins[(ref["op"], ref["k"], ref["arm"])].append(r)

    def measures(g):
        return dict(
            n=len(g),
            hits=sum(x["Raw"] for x in g),
            Raw=rate([x["Raw"] for x in g]),
            refused=sum(x["refused"] for x in g),
            refusal_rate=rate([x["refused"] for x in g]),
            first_valid=rate([x["valid"] for x in g]),
            leaks=sum(x["thinking_leaked"] for x in g),
            max_prompt=max(x["length"] for x in g),
            overflow=sum(x["length"] + 8 > 1024 for x in g),
        )

    assert len(bins) == 24 and all(len(v) == 100 for v in bins.values())
    return dict(
        overall=measures(rows),
        cells={
            f"{op}/k{k}": {a: measures(bins[op, k, a]) for a in ARMS} for op in OPS[:2] for k in range(1, 5)
        },
    )


def legal(tokens):
    return rate([valid_first_token(decode(TOKENIZER, [int(t)]), "int") for t in tokens])


def path_scores():
    rows = lines("paths.jsonl")
    assert len(rows) == 120 and len({r[k] for r in rows for k in ["host", "donor"]}) == 240
    passed = {r["id"] for r in lines("varloop_p10.raw.jsonl") if r["Raw"]}
    output = {}
    for op in OPS[:2]:
        group = [r for r in rows if r["op"] == op]
        assert len(group) == 60
        for r in group:
            assert r["host"] in passed and r["donor"] in passed and r["native"] != r["target"]
            assert [r["native"]] == ENC[r["host"]]["tail"] and [r["target"]] == ENC[r["donor"]]["tail"]
        output[op] = {}
        for arm in group[0]["predictions"]:
            pred = [r["predictions"][arm] for r in group]
            n = sum(t != r["native"] for t, r in zip(pred, group))
            follow = sum(t == r["target"] for t, r in zip(pred, group))
            output[op][arm] = dict(
                n=60, flips=n, rate=n / 60, donor_hits=follow, follow=follow / 60, first_valid=legal(pred)
            )
    return output


def expert_scores():
    rank = read("rank.json")
    table = {s["site"]: s for s in rank["ranking"]}
    raw = lines("experts.jsonl")
    assert len(raw) == len({r["id"] for r in raw}) == read("preflight.json")["sizes"]["hold"]
    selected = {}
    for k, sites in rank["arms"].items():
        for l, e in sites:
            label = f"L{l}-E{e}"
            selected[label] = table[label]
    results = {}
    for op in OPS:
        group = [r for r in raw if r["op"] == op]
        assert all(BANK[r["id"]]["panel"] == "hold" and [r["target"]] == ENC[r["id"]]["tail"] for r in group)
        n = len(group)
        base = np.array([r["predictions"]["base"] == r["target"] for r in group])
        metrics = {}
        for k in group[0]["predictions"]:
            pred = [r["predictions"][k] for r in group]
            good = np.array([r["target"] == t for r, t in zip(group, pred)])
            metrics[k] = dict(
                n=n,
                hits=int(good.sum()),
                accuracy=rate(good),
                drop_pp=100 * (int(base.sum()) - int(good.sum())) / n,
                lost=int((base & ~good).sum()),
                gained=int((~base & good).sum()),
                kept=int((good & base).sum()),
                retention=rate(good[base]) if base.any() else None,
                first_valid=legal(pred),
            )
        results[op] = metrics
    discovery = np.load(OUT / "discovery.npz", allow_pickle=False)
    assert Counter(BANK[k]["op"] for k in discovery["ids"]) == {op: 60 for op in OPS}
    assert all(len([r for r in raw if r["op"] == op]) == 100 for op in OPS)
    assert np.all(discovery["route_counts"].sum(1) == rank["tokens"] * 8)
    np.testing.assert_allclose(discovery["weights"].sum(2), 8.0, atol=1e-5)
    matches = {}
    for key, sites in rank["arms"].items():
        if key.startswith("random_") or key == "Top2":
            continue
        ((layer, e),) = sites
        ((layer2, ctrl),) = rank["arms"]["random_" + key]
        assert layer == layer2 and e != ctrl
        freq = discovery["route_counts"][layer - 18] / rank["tokens"]
        gaps = np.abs(freq - freq[e])
        gaps[e] = np.inf
        threshold = max(0.001, gaps.min())
        assert gaps[ctrl] <= threshold
        matches[key] = dict(
            control=f"L{layer}-E{ctrl}",
            gap_pp=float(100 * gaps[ctrl]),
            candidates=int((gaps <= threshold).sum()),
            nearest_only=bool(gaps.min() > 0.001),
        )
    return dict(
        arms=rank["arms"], selected=selected, scores=results, discovery_tokens=rank["tokens"], matches=matches
    )


def decimal_readout():
    f = np.load(OUT / "clock_fit.npz", allow_pickle=False)
    rows = [BANK[k] for k in f["ids"]]
    assert len(rows) == 200 and all(r["panel"] == "fit" for r in rows)
    y = np.array([r["gold"] for r in rows])
    folds = folds_for(y % 10)
    pred = ridge_oof(f["17"], y, folds)
    errors = pred - y
    labels = np.eye(10)[y % 10]
    mod = {l: ridge_oof(f[l], labels, folds).argmax(1) for l in ("17", "23")}
    fold = np.empty(len(rows), int)
    for i, (_, test) in enumerate(folds):
        fold[test] = i
    write_lines(
        "decimal_readout_oof.jsonl",
        [
            dict(
                id=r["id"],
                fold=int(fold[i]),
                gold=r["gold"],
                estimate=float(pred[i]),
                mod10={k: int(v[i]) for k, v in mod.items()},
            )
            for i, r in enumerate(rows)
        ],
    )
    return dict(
        n=len(y),
        mae=rate(abs(errors)),
        sigma=float(errors.std(ddof=1)),
        bias=rate(errors),
        first_valid=legal(f["top"]),
        random=0.1,
        mod10={k: rate(v == y % 10) for k, v in mod.items()},
    )


def rotation():
    rows = lines("rotation.jsonl")
    assert (
        len({tuple(sorted((r["v"], r["a"]))) for r in BANK.values() if r["panel"] in ("fit", "test", "sub")})
        == 450
    )
    summary = {}
    angle = np.arange(10) * np.pi / 5
    projections = []
    for panel, n in [("test", 150), ("sub", 100)]:
        group = [r for r in rows if r["panel"] == panel]
        assert n == len(group) == len({r["id"] for r in group})
        native = np.array([r["top"] for r in group])
        gold = np.array([r["buckets"][0] for r in group])
        assert all([g] == ENC[r["id"]]["tail"] for g, r in zip(gold, group))
        before = native == gold
        result = dict(n=n, baseline=rate(before), first_valid=legal(native), arms={})
        for arm in group[0]["arms"]:
            a = [r["arms"][arm] for r in group]
            sign = 1 if "+" in arm else -1
            # Reference follows the operation: rotating a advances v+a and delays v-a.
            direction = sign if panel == "test" else -sign
            wave = direction * np.sin(angle)
            delta = np.array([r["delta"] for r in a])
            assert delta.shape == (n, 10) and np.isfinite(delta).all()
            mean = delta.mean(0)
            projected = delta @ wave / (wave @ wave)
            for r, p in zip(group, projected):
                projections.append(dict(id=r["id"], arm=arm, projection=float(p)))
            top = np.array([r["top"] for r in a])
            sd = float(projected.std(ddof=1))
            corr = float(np.corrcoef(mean, wave)[0, 1]) if mean.std() > 0 else None
            result["arms"][arm] = dict(
                buckets=mean.tolist(),
                r=corr,
                projection=rate(projected),
                t=float(projected.mean() * np.sqrt(n) / sd) if sd else None,
                changed=int((top != native).sum()),
                changed_rate=rate(top != native),
                accuracy=rate(top == gold),
                delta_pp=100 * (int((top == gold).sum()) - int(before.sum())) / n,
                towards=int(
                    ((top != native) & (top == np.array([r["buckets"][direction] for r in group]))).sum()
                ),
                first_valid=legal(top),
                norm=rate([r["norm"] for r in a]),
                actual_norm=rate([r["actual_norm"] for r in a]),
                max_abs_coarse_shift=max(abs(r["coarse_shift"]) for r in a),
            )
        summary[panel] = result
    write_lines("projections.jsonl", projections)
    return summary


def decode_node(x, values):
    _, labels = np.unique(values, return_inverse=True)
    folds = folds_for(labels)
    parts = [values // 10, values % 10] if values.dtype.kind in "iu" else [labels]
    parts = [part for part in parts if len(np.unique(part)) > 1]
    chance = np.array([np.bincount(y).max() / len(y) for y in parts])
    target = [np.eye(y.max() + 1)[y] for y in parts]
    bounds = np.cumsum([0] + [t.shape[1] for t in target])
    resp = np.hstack(target)
    skill, acc, exact = [], [], []
    for t in range(10):
        guess = ridge_oof(x[:, t], resp, folds, rbf=True)
        correct = np.stack([guess[:, a:b].argmax(1) == y for a, b, y in zip(bounds, bounds[1:], parts)])
        skill.append(rate((correct.mean(1) - chance) / (1 - chance)))
        acc.append(rate(correct))
        exact.append(rate(correct.all(0)))
    return dict(skill=skill, accuracy=acc, exact=exact, majority=chance.tolist())


def state_scores():
    f = np.load(OUT / "frozen.npz", allow_pickle=False)
    x = f["states"]
    assert x.shape == (330, 10, 2304) and np.isfinite(x).all()
    ids = f["ids"].tolist()
    assert len(set(ids)) == 330
    bins = defaultdict(list)
    for i, key in enumerate(ids):
        r = BANK[key]
        bins[r["op"], r["k"]].append(i)
    assert len(bins) == 10
    out = {}
    for (op, k), idx in sorted(bins.items()):
        group = [BANK[ids[i]] for i in idx]
        assert len(idx) == (40 if op == "logic_chain_dual" else 30)
        legal_first = [
            f["text"][i] in (" True", " False")
            if op == "logic_chain_dual"
            else valid_first_token(f["text"][i], "int")
            for i in idx
        ]
        steps = {}
        for s in range(1, k + 1):
            y = np.array([r["path"][s] for r in group]).reshape(len(idx), -1)
            nodes = [decode_node(x[idx], node) for node in y.T]
            step = {
                key: np.mean([u[key] for u in nodes], axis=0).tolist()
                for key in ["accuracy", "exact", "skill"]
            }
            skill = step["skill"]
            steps[f"s{s}"] = step | dict(
                nodes=nodes,
                peak=max(skill),
                peak_t=int(np.argmax(skill)) + 1,
                first_ge_060=next((t + 1 for t, v in enumerate(skill) if v >= CORE_SKILL), None),
            )
        out[f"{op}/k{k}"] = dict(
            n=len(idx),
            first_valid=rate(legal_first),
            steps=steps,
            native_top1=rate([int(f["top"][i]) == ENC[ids[i]]["tail"][0] for i in idx]),
            first_below=next((label for label, v in steps.items() if v["peak"] < CORE_SKILL), None),
        )
    return out
