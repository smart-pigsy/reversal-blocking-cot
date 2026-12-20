"""Decimal phase rotation. Fit frozen states on CPU, evaluate only test and sub on H200."""

from hashlib import sha256
import sys
from time import monotonic
import numpy as np
import torch
from run import Runner, load
from bank import OUT, SEED, gpu, read, save, write_lines
from patch_gpu import exact, CHECKS, slot_index
from surgery import groups
from core.probe import wrap_forward

ARMS = ("a+36", "a-36", "v+36", "a_oblique+36", "random+36", "random-36", "shuffle+36", "shuffle-36")
PHASE_SEED = int(sha256(b'[2026120503,"phase_planes"]').hexdigest()[:24], 16)


def fixed():
    rows = load("varloop")
    clock = {s: [r for r in rows if r["panel"] == s] for s in ("fit", "test", "sub")}
    assert [len(g) for g in clock.values()] == [200, 150, 100]
    assert len({tuple(sorted((r["v"], r["a"]))) for g in clock.values() for r in g}) == 450
    for s, g in clock.items():
        for r in g:
            v, a = r["v"], r["a"]
            op = "-" if s == "sub" else "+"
            assert r["statement"].splitlines()[1:] == [f"v = {v}", f"a = {a}", f"v = v {op} a", "print(v)"]
            assert r["gold"] == (v - a if op == "-" else v + a) and 0 <= r["gold"] < 100
    return clock


def check_inputs(tok, clock):
    # Reuse template/tokenizer checks on the 450 fixed rows.
    selected = [r for g in clock.values() for r in g]
    from core.prompt import render_prompt, assert_empty_thinking, encode_prompt, encode, decode

    for r in selected:
        text = render_prompt(r, [], "inkling", allow_zero_shot=True)
        assert_empty_thinking(text)
        assert text.count("Thinking effort level: 0") == 1
        p = encode_prompt(tok, text, r["gold"], "inkling", context=1024)
        assert p.ids == r["ids"] and p.ids[-3:] == [3256, 25, 220] and list(p.gold_ids) == r["tail"]
    digits = [encode(tok, str(n)) for n in range(100)]
    assert all(len(v) == 1 and decode(tok, v) == str(n) for n, v in enumerate(digits))
    return dict(
        n=len(selected),
        max_tokens=max(len(r["ids"]) for r in selected),
        overflow=0,
        answer_ids=[3256, 25, 220],
        no_thinking=True,
        digits=[v[0] for v in digits],
        sub_v_minus_a=100,
        unique_unordered_pairs=450,
    )


def ridge(x, y, alpha):
    gram = x @ x.T
    penalty = max(np.trace(gram) * alpha / len(x), 1e-10)
    return x.T @ np.linalg.solve(gram + penalty * np.eye(len(x)), y - y.mean(0))


def basis(b):
    q, r = np.linalg.qr(b)
    assert np.linalg.matrix_rank(r) == 2
    return q * np.where(np.diag(r) < 0, -1, 1)


def ring_fit(rows):
    ids = np.array([r["id"] for r in rows])
    with np.load(OUT / "patch_planes.npz") as saved, np.load(OUT / "clock_fit.npz") as prior:
        assert np.array_equal(ids, saved["ids"]) and np.array_equal(ids, prior["ids"])
        h = saved["hidden"].astype(float)
        assert np.array_equal(h[:, 1, 1], prior["partial"])
        readout = prior["17"].astype(float)
    v, a = np.array([(r["v"], r["a"]) for r in rows]).T
    tv, ta = (np.stack([v, a]) % 10) * (2 * np.pi / 10)
    xy = np.column_stack((np.cos(tv), np.sin(tv), np.cos(ta), np.sin(ta)))
    features = np.column_stack((xy, v // 10, a // 10))
    perm = np.random.default_rng(PHASE_SEED).permutation(len(v))
    shuffled = features.copy()
    shuffled[:, :2] = xy[perm, :2]
    out = dict(ids=ids, mu=h.mean(0), features=features, perm=perm)
    for i, j in np.ndindex(2, 2):
        x = h[:, i, j] - out["mu"][i, j]

        def fit(f):
            coef, _, rank, _ = np.linalg.lstsq(f - f.mean(0), x, rcond=None)
            assert rank == 6
            return coef.T

        b = fit(features)
        out[f"shuffle{i}{j}"] = basis(fit(shuffled)[:, :2])
        out[f"v{i}{j}"] = basis(b[:, :2])
        out[f"a{i}{j}"] = basis(b[:, 2:4])
        out[f"encoder{i}{j}"] = b[:, 2:4]
        out[f"decoder{i}{j}"] = ridge(x, xy, 0.02)[:, 2:4]
    # Diagnostic after the encoders have been fitted. Never used by perturbations.
    out["read_mu"] = readout.mean(0)
    out["read_w"] = ridge(readout - out["read_mu"], v + a, 0.01)
    out["read_bias"] = (v + a).mean()
    np.savez(OUT / "clockfix_planes.npz", **out)
    return out, h


def perturbations(x, fit, rng):
    delta = {arm: np.empty_like(x) for arm in ("zero", *ARMS)}
    for i, j in np.ndindex(2, 2):
        suffix = f"{i}{j}"
        z = x[:, i, j] - fit["mu"][i, j]
        radius = np.linalg.norm(z @ fit["a" + suffix], axis=1, keepdims=True)
        length = np.linalg.norm(z, axis=1, keepdims=True)
        unit = z / length

        def noise(*axes):
            u = rng.normal(size=z.shape)
            for axis in axes:
                u -= (u * axis).sum(1, keepdims=True) * axis
            return u / np.linalg.norm(u, axis=1, keepdims=True)

        tangent = noise(unit)
        c = radius / length
        assert np.all(c <= 1)
        radial = c * unit + np.sqrt(1 - c * c) * noise(unit, tangent)
        for arm, d in delta.items():
            angle = 0 if arm == "zero" else (-1 if "-" in arm else 1) * np.pi / 5
            cs, sn = np.cos(angle), np.sin(angle)
            if arm.startswith("random"):
                d[:, i, j] = radius * ((cs - 1) * radial + sn * tangent)
            else:
                if arm.startswith("a_oblique"):
                    enc, dec = fit["encoder" + suffix], fit["decoder" + suffix]
                else:
                    key = "a" if arm == "zero" else arm[:-3]
                    enc = dec = fit[key + suffix]
                d[:, i, j] = ((z @ dec) @ np.array([[cs - 1, sn], [-sn, cs - 1]])) @ enc.T
    assert np.count_nonzero(delta["zero"]) == 0
    for angle in ("+36", "-36"):
        np.testing.assert_allclose(
            np.linalg.norm(delta["a" + angle], axis=-1),
            np.linalg.norm(delta["random" + angle], axis=-1),
            atol=1e-10,
        )
    return delta


def boundary(run, rows, values=None):
    pos = slot_index(rows, "cuda")
    digit = pos[1::2].contiguous()
    saved = []

    def enter(forward, state, *args, **kw):
        assert len(state.blocks) == 3 and len(state.partial) == sum(len(r["ids"]) for r in rows)
        streams = (state.blocks[2], state.partial)
        if values is not None:
            for i, h in enumerate(streams):
                h.index_copy_(0, pos, values[:, i].reshape(len(pos), -1).to(h))
        slots = torch.stack([h.index_select(0, pos).reshape(len(rows), 2, -1) for h in streams], 1)
        slim = type(state)(
            state.attn_res,
            state.partial.index_select(0, digit).contiguous(),
            [b.index_select(0, digit).contiguous() for b in state.blocks],
        )
        saved.append((slots, slim.compute_output().float().clone()))
        return forward(state, *args, **kw)

    with wrap_forward(run.llm.layers[18], enter):
        y = run.prefill(rows)
    assert len(saved) == 1
    return y, *saved[0]


def evaluate(run, clock, fit, digits):
    idx = torch.tensor(digits, device="cuda")
    rng = np.random.default_rng(SEED + 31)
    raw = []

    def scores(y):
        return y.argmax(1).tolist(), y.log_softmax(1).index_select(1, idx).tolist()

    def coarse(h):
        return ((h.cpu().numpy() - fit["read_mu"]) @ fit["read_w"] + fit["read_bias"]).tolist()

    for panel in ["test", "sub"]:
        for batch, rows in enumerate(groups(clock[panel])):
            native = run.prefill(rows)
            replay, h, base = boundary(run, rows)
            exact("clock_native", native, replay)
            x = h.float().cpu().numpy().astype(float)
            ds = perturbations(x, fit, rng)

            def cast(d):
                return torch.as_tensor(x + d, device=h.device, dtype=h.dtype)

            for name, value in [("clock_dual_self", h.clone()), ("clock_zero", cast(ds["zero"]))]:
                y, actual, probe = boundary(run, rows, value)
                exact(name, native, y)
                assert torch.equal(h, actual) and torch.equal(base, probe)
            tops, lp = scores(native)
            items = [
                dict(id=r["id"], panel=panel, gold=r["gold"], top=t, logp=p, coarse=c, arms={})
                for r, t, p, c in zip(rows, tops, lp, coarse(base), strict=True)
            ]
            for arm in ARMS:
                y, actual, probe = boundary(run, rows, cast(ds[arm]))
                tops, lp = scores(y)
                drift = actual.float().cpu().numpy() - x
                after = coarse(probe)
                for n, item in enumerate(items):
                    item["arms"][arm] = dict(
                        top=tops[n],
                        logp=lp[n],
                        norm=float(np.linalg.norm(ds[arm][n])),
                        actual_norm=float(np.linalg.norm(drift[n])),
                        coarse=after[n],
                    )
            raw.extend(items)
            if batch % 5 == 0:
                print("evaluated", panel, len(raw), flush=True)
        print("finished", panel, len(raw), flush=True)
        write_lines("clockfix_raw.jsonl", raw)


if __name__ == "__main__":
    start = monotonic()
    clock = fixed()
    if sys.argv[1:] == ["--fit"]:
        print(check_inputs(gpu.tokenizer_source("varloop", offline=True)[0], clock)["n"])
        params, hidden = ring_fit(clock["fit"])
        perturbations(hidden[:8], params, np.random.default_rng(SEED))
        print("fitted", hidden.shape)
        raise SystemExit
    assert len(sys.argv) == 1 and torch.cuda.device_count() == 1
    with np.load(OUT / "clockfix_planes.npz") as data:
        params = dict(data)
    assert params["ids"].tolist() == [r["id"] for r in clock["fit"]]
    run = Runner()
    meta = check_inputs(run.tok, clock)
    meta.update(
        cache=run.flags,
        gpu=torch.cuda.get_device_name(),
        init=monotonic() - start,
        arms=list(ARMS),
        planes_sha256=sha256((OUT / "clockfix_planes.npz").read_bytes()).hexdigest(),
    )
    with torch.inference_mode(), run.b.route():
        t = monotonic()
        print("begin clock", flush=True)
        evaluate(run, clock, params, meta["digits"])
        meta["clock_seconds"] = monotonic() - t
        meta["identity"] = {k: dict(n=n, max_abs_diff=0, bit_identical=True) for k, n in CHECKS.items()}
        meta["fresh_requests"] = run.requests
        save("clockfix_audit.json", meta)
        print("done clock", meta["clock_seconds"], flush=True)
