"""Native p10 prefills. Every intervention is gated by a full-logit identity test."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import partial
from random import Random
import numpy as np
import torch
from bank import ADD, MOD, LOOK, OUT, SEED, save, write_lines, encode, decode
from core.engine import assert_zero_replay_equiv
from core.probe import wrap_forward

PATHS = {
    "Core_Attn": (range(6, 18), "attn"),
    "Core_MLP": (range(6, 18), "mlp"),
    "Coda_Attn": (range(18, 24), "attn"),
    "Coda_MLP": (range(18, 24), "mlp"),
}
CHECKS = Counter()


def check(label, a, b):
    assert_zero_replay_equiv(a, b)
    CHECKS[label] += len(a)


def audit():
    save("identity.json", {k: dict(n=v, max_abs_diff=0, bit_identical=True) for k, v in CHECKS.items()})


def groups(rows, n=8):
    for i in range(0, len(rows), n):
        yield rows[i : i + n]


def ends(rows):
    return np.cumsum([len(r["ids"]) for r in rows]).tolist()


def slots(rows):
    return [x - 1 for x in ends(rows)]


def path_call(run, rows, arm=None, bank=None):
    store = {}
    hits = Counter()

    def hook(l, kind, forward, *args, **kw):
        x = forward(*args, **kw)
        site = (l, kind, hits[l, kind])
        hits[l, kind] += 1
        assert isinstance(x, torch.Tensor) and len(x) == total
        if bank is not None:
            assert bank[site].shape == x.shape
            return bank[site].clone()
        store[site] = x.clone()
        return x

    total = ends(rows)[-1]
    with ExitStack() as stack:
        for name, (layers, kind) in PATHS.items():
            if arm is None or arm == name:
                for l in layers:
                    stack.enter_context(
                        wrap_forward(getattr(run.llm.layers[l], kind), partial(hook, l, kind))
                    )
        y = run.prefill(rows)
    for name, (layers, kind) in PATHS.items():
        if arm is None or name == arm:
            assert all(hits[l, kind] == (10 if l < 18 else 1) for l in layers)
    return y, store


def paths(run, rows, records):
    correct = {r["id"] for r in records if r["Raw"]}
    rng = Random(SEED + 10)
    raw = []
    for op in (ADD, MOD):
        pool = [r for r in rows if r.get("arm") == "A" and r["op"] == op and r["id"] in correct]
        rng.shuffle(pool)
        used = set()
        count = 0
        pool = list({tuple(sorted((r["v"], r["a"]))): r for r in pool}.values())
        for chunk in groups(pool, 8):
            # Screen the very same A-only trials in the native paired batch.
            pairs = []
            for r in chunk:
                key = tuple(sorted((r["v"], r["a"])))
                if key not in used:
                    used.add(key)
                    pairs.append(r)
            if len(pairs) < 2:
                continue
            if len(pairs) % 2:
                pairs.pop()
            pairs = pairs[: 2 * (60 - count)]
            assert len(set(len(r["ids"]) for r in pairs)) == 1
            orig = run.prefill(pairs)
            replay, values = path_call(run, pairs)
            check("path_native", orig, replay)
            for arm in PATHS:
                check(arm + "_self", orig, path_call(run, pairs, arm, values)[0])
            ok = [j for j, (r, t) in enumerate(zip(pairs, orig.argmax(1).tolist())) if t == r["tail"][0]]
            index = list(range(len(pairs)))
            hosts = []
            while len(ok) > 1:
                h = ok.pop()
                d = next((j for j in ok if pairs[j]["gold"] != pairs[h]["gold"]), None)
                if d is not None:
                    ok.remove(d)
                    index[h] = d
                    hosts.append(h)
            if not hosts:
                continue
            perm = torch.tensor(index, device=orig.device)
            swapped = {
                k: x.view(len(pairs), -1, x.shape[-1]).index_select(0, perm).reshape_as(x)
                for k, x in values.items()
            }
            out = {a: path_call(run, pairs, a, swapped)[0].argmax(1).tolist() for a in PATHS}
            for h in hosts:
                d = index[h]
                raw.append(
                    dict(
                        op=op,
                        host=pairs[h]["id"],
                        donor=pairs[d]["id"],
                        host_gold=pairs[h]["gold"],
                        donor_gold=pairs[d]["gold"],
                        native=pairs[h]["tail"][0],
                        target=pairs[d]["tail"][0],
                        predictions={a: t[h] for a, t in out.items()},
                    )
                )
            count += len(hosts)
            del swapped, values
            if count == 60:
                break
        assert count == 60, (op, count)
    assert len({x[key] for x in raw for key in ("host", "donor")}) == 240
    write_lines("paths.jsonl", raw)
    audit()


def gates(run, rows, restore=None, remove=()):
    pos = slots(rows)
    capture = {}

    def hook(l, forward, *args, **kw):
        w, ids = forward(*args, **kw)
        assert len(w) == ends(rows)[-1] and l not in capture
        capture[l] = (w.clone(), ids.clone())
        if restore is not None:
            a, b = restore[l]
            return a.clone(), b.clone()
        for layer, expert in remove:
            if l == layer:
                w = w.masked_fill(ids == expert, 0.0)
        return w, ids

    with ExitStack() as stack:
        for l in range(18, 24):
            stack.enter_context(wrap_forward(run.llm.layers[l].mlp.gate, partial(hook, l)))
        y = run.prefill(rows)
    assert len(capture) == 6
    return y, capture


def name(site):
    return "L%d-E%d" % site


def experts(run, rows, records):
    # Read the final expert split at entry, separately from the order panel.
    from hashlib import sha256
    from bank import read, lines

    meta = read("preflight.json")
    assert meta["expert_counts"] == [[60] * 3, [100] * 3]
    assert sha256((OUT / "bank.jsonl").read_bytes()).hexdigest() == meta["sha256"]
    assert sha256((OUT / "varloop.jsonl").read_bytes()).hexdigest() == meta["varloop"]["encoded_sha256"]
    assert meta["varloop"]["sha256"] == run.b.tokenizer_sha256
    ids = {r["id"]: r for r in lines("varloop.jsonl")}
    rows = [r | ids[r["id"]] for r in lines("bank.jsonl") if r["panel"] in ("discover", "hold")]
    assert Counter((r["panel"], r["op"]) for r in rows) == {
        (s, o): n for s, n in [("discover", 60), ("hold", 100)] for o in (ADD, MOD, LOOK)
    }
    print("expert bank", meta["sha256"], len(rows), flush=True)
    activations = []
    tokens = 0
    counts = np.zeros((6, 128), dtype=int)
    discovery = [r for r in rows if r["panel"] == "discover"]
    for chunk in groups(discovery):
        native = run.prefill(chunk)
        y, bank = gates(run, chunk)
        check("expert_native", native, y)
        check("expert_self", native, gates(run, chunk, restore=bank)[0])
        pos = slots(chunk)
        tokens += ends(chunk)[-1]
        x = np.zeros((len(chunk), 6, 128))
        for l, (w, ids) in bank.items():
            counts[l - 18] += np.bincount(ids.flatten().cpu().numpy(), minlength=128)
            x[np.arange(len(pos))[:, None], l - 18, ids[pos].cpu().numpy()] = w[pos].float().cpu().numpy()
        activations.extend(x)
    act = np.array(activations)
    np.savez(OUT / "discovery.npz", ids=[r["id"] for r in discovery], weights=act, route_counts=counts)
    means = {op: act[[r["op"] == op for r in discovery]].mean(0) for op in (ADD, MOD, LOOK)}
    diff = (means[ADD] + means[MOD]) / 2 - means[LOOK]
    ranked = sorted(((l, e) for l in range(18, 24) for e in range(128)), key=lambda s: -diff[s[0] - 18, s[1]])
    prereg = [(19, 19), (22, 79)]
    top = ranked[:2]
    singles = list(dict.fromkeys(prereg + top))
    rng = Random(SEED + 20)
    matches = {}
    for site in singles:
        l, e = site
        options = [(l, j) for j in range(128) if (l, j) not in singles and (l, j) not in matches.values()]
        freq = counts[l - 18]
        # Uniform draw within the closest 0.1 percentage-point frequency band.
        dmin = min(abs(freq[j] - freq[e]) for _, j in options)
        matches[site] = rng.choice(
            [(l, j) for _, j in options if abs(freq[j] - freq[e]) <= max(dmin, 0.001 * tokens)]
        )
    arms = {name(s): [s] for s in singles} | {"Top2": top}
    arms.update({"random_" + label: [matches[s] for s in sites] for label, sites in list(arms.items())})
    ranking = [
        dict(
            site=name((l, e)),
            rank=i + 1,
            score=float(diff[l - 18, e]),
            frequency=float(counts[l - 18, e] / tokens),
            weights={op: float(v[l - 18, e]) for op, v in means.items()},
        )
        for i, (l, e) in enumerate(ranked)
    ]
    save("rank.json", dict(tokens=tokens, arms=arms, preregistered=list(map(name, prereg)), ranking=ranking))
    raw = []
    for chunk in groups([r for r in rows if r["panel"] == "hold"]):
        native = run.prefill(chunk)
        y, bank = gates(run, chunk)
        check("expert_native", native, y)
        check("expert_self", native, gates(run, chunk, restore=bank)[0])
        check("expert_mask_identity", native, gates(run, chunk, remove=[(l, -1) for l in bank])[0])
        predictions = {"base": native.argmax(1).tolist()}
        for label, sites in arms.items():
            predictions[label] = gates(run, chunk, remove=sites)[0].argmax(1).tolist()
        for i, r in enumerate(chunk):
            raw.append(
                dict(
                    id=r["id"],
                    op=r["op"],
                    target=r["tail"][0],
                    predictions={k: v[i] for k, v in predictions.items()},
                )
            )
    write_lines("experts.jsonl", raw)
    audit()


def capture(run, rows, *, probe=False, boundary=None):
    pos = slots(rows)
    observations = defaultdict(list)

    def observe(l, forward, state, *args, **kw):
        output = forward(state, *args, **kw)
        if l == 17:
            assert kw["pass_idx"] == len(observations[l])
        slim = type(state)(
            state.attn_res, state.partial[pos].contiguous(), [b[pos].contiguous() for b in state.blocks]
        )
        observations[l].append(slim.compute_output().float().clone())
        return output

    def enter(forward, state, *args, **kw):
        observations["partial"].append(state.partial[pos].clone())
        if boundary is not None:
            partial_state = state.partial.clone()
            partial_state[pos] = boundary.to(partial_state)
            state.partial = partial_state
        return forward(state, *args, **kw)

    with ExitStack() as stack:
        if probe:
            for l in (17, 23):
                stack.enter_context(wrap_forward(run.llm.layers[l], partial(observe, l)))
        stack.enter_context(wrap_forward(run.llm.layers[18], enter))
        y = run.prefill(rows)
    if probe:
        assert len(observations[17]) == 10 and len(observations[23]) == 1
    assert len(observations["partial"]) == 1
    return y, observations


def frozen(run, rows, records):
    bank = [r for r in rows if r["panel"] == "frozen"]
    states = []
    tokens = []
    for chunk in groups(bank, 4):
        native = run.prefill(chunk)
        y, obs = capture(run, chunk, probe=True)
        check("frozen_native", native, y)
        states.extend(torch.stack(obs[17], 1).cpu().numpy())
        tokens.extend(y.argmax(1).tolist())
    np.savez(
        OUT / "frozen.npz",
        ids=[r["id"] for r in bank],
        states=np.array(states),
        top=tokens,
        text=[decode(run.tok, [t]) for t in tokens],
    )
    audit()


def orth(x):
    u, _, vh = np.linalg.svd(x, full_matrices=False)
    return u @ vh


def ring_fit(rows, states, rng):
    x = states.astype(float)
    mean = x.mean(0)
    x -= mean
    v, a = np.array([(r["v"], r["a"]) for r in rows]).T

    def circle(z):
        theta = z * (np.pi / 5)
        return np.column_stack((np.cos(theta), np.sin(theta)))

    nuisance = np.column_stack((np.ones(len(v)), v, a, v // 10, a // 10, circle(v)))
    # Preserve a linear sum decoder and the fitted first-operand harmonic.
    gram = x @ x.T
    coarse = x.T @ np.linalg.solve(
        gram + 0.01 * np.trace(gram) / len(x) * np.eye(len(x)), v + a - (v + a).mean()
    )
    coeff = np.linalg.lstsq(np.column_stack((nuisance, circle(a))), x, rcond=None)[0]
    protected = np.linalg.qr(np.column_stack((coarse, coeff[1:-2].T)))[0]

    def plane(coeff):
        raw = coeff[-2:].T
        return orth(raw - protected @ (protected.T @ raw))

    real = plane(coeff)
    shuffle = plane(
        np.linalg.lstsq(np.column_stack((nuisance, circle(rng.permutation(a)))), x, rcond=None)[0]
    )
    return mean, protected, real, shuffle, coarse


def changes(x, fit, rng):
    mean, protected, real, shuffle, coarse = fit
    x = x.astype(float) - mean
    # A random plane with exactly the same projection radius, per trial.
    # First choose a tangent and an auxiliary unit vector orthogonal to x.
    rest = x - x @ protected @ protected.T - x @ real @ real.T
    unit = rest / np.linalg.norm(rest, axis=1, keepdims=True)

    def noise(extra):
        z = rng.normal(size=x.shape)
        z -= z @ protected @ protected.T + z @ real @ real.T
        for vec in [unit, *extra]:
            z -= (z * vec).sum(1, keepdims=True) * vec
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    tangent = noise([])
    radius = np.linalg.norm(x @ real, axis=1, keepdims=True)
    c = radius / np.linalg.norm(rest, axis=1, keepdims=True)
    assert (c <= 1).all()
    radial = unit * c + noise([tangent]) * np.sqrt(1 - c**2)
    result = {}
    for sign in (1, -1):
        phi = sign * np.pi / 5
        cs, sn = np.cos(phi), np.sin(phi)
        rot = np.array([[cs, sn], [-sn, cs]]) - np.eye(2)
        suffix = f"{36 * sign:+d}"
        for label, q in [("ring", real), ("shuffle", shuffle)]:
            result[label + suffix] = (x @ q @ rot) @ q.T
        result["random" + suffix] = radius * ((cs - 1) * radial + sn * tangent)
        np.testing.assert_allclose(
            np.linalg.norm(result["ring" + suffix], axis=1),
            np.linalg.norm(result["random" + suffix], axis=1),
            atol=1e-8,
        )
    assert max(np.abs(d @ coarse).max() for d in result.values()) < 1e-7
    return result


def clock(run, rows, records):
    rng = np.random.default_rng(SEED + 30)
    fitrows = [r for r in rows if r["panel"] == "fit"]
    data = defaultdict(list)
    for chunk in groups(fitrows):
        native = run.prefill(chunk)
        logits, obs = capture(run, chunk, probe=True)
        check("clock_fit_native", native, logits)
        for key in (17, 23, "partial"):
            data[str(key)].extend(obs[key][-1].float().cpu().numpy())
        data["top"].extend(logits.argmax(1).tolist())
    fit = ring_fit(fitrows, np.array(data["partial"]), rng)
    np.savez(
        OUT / "clock_fit.npz",
        ids=[r["id"] for r in fitrows],
        **data,
        mean=fit[0],
        protected=fit[1],
        ring=fit[2],
        shuffle=fit[3],
        coarse=fit[4],
    )
    raw = []
    for panel in ["test", "sub"]:
        for chunk in groups([r for r in rows if r["panel"] == panel]):
            native = run.prefill(chunk)
            replay, obs = capture(run, chunk)
            check("clock_native", native, replay)
            h = obs["partial"][0]
            check("clock_self", native, capture(run, chunk, boundary=h.clone())[0])
            x = h.float().cpu().numpy().astype(float)
            zero = (x - fit[0]) @ fit[2] @ (np.eye(2) - np.eye(2)) @ fit[2].T
            check(
                "clock_zero",
                native,
                capture(run, chunk, boundary=torch.as_tensor(x + zero, device=h.device))[0],
            )
            tokens = [
                [encode(run.tok, str(r["gold"] // 10 * 10 + (r["gold"] + j) % 10)) for j in range(10)]
                for r in chunk
            ]
            assert all(len(t) == 1 for row in tokens for t in row)
            idx = torch.tensor(tokens, device=h.device).squeeze(-1)
            base = native.log_softmax(1).gather(1, idx)
            items = [
                dict(id=r["id"], gold=r["gold"], panel=panel, top=t, buckets=b, lp=p, arms={})
                for r, t, b, p in zip(chunk, native.argmax(1).tolist(), idx.tolist(), base.tolist())
            ]
            for key, d in changes(x, fit, rng).items():
                after = torch.as_tensor(x + d, device=h.device).to(h)
                y, _ = capture(run, chunk, boundary=after)
                dl = (y.log_softmax(1).gather(1, idx) - base).tolist()
                actual = after.float().cpu().numpy() - x
                for j, (item, t) in enumerate(zip(items, y.argmax(1).tolist())):
                    item["arms"][key] = dict(
                        top=t,
                        delta=dl[j],
                        norm=float(np.linalg.norm(d[j])),
                        actual_norm=float(np.linalg.norm(actual[j])),
                        coarse_shift=float(actual[j] @ fit[4]),
                    )
            raw.extend(items)
    write_lines("rotation.jsonl", raw)
    audit()
