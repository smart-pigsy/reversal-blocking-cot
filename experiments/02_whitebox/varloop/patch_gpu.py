"""Only dual-slot reruns. Never call suite behavior, discovery, or ablation."""

from collections import Counter
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic
import sys
import numpy as np
import torch
from run import Runner, load
from bank import ADD, MOD, SEED, OUT, read, save, lines, write_lines, encode, decode
from surgery import groups, slots, PATHS, ring_fit, changes
from core.probe import wrap_forward
from core.prompt import render_prompt, encode_prompt, assert_empty_thinking

ARMS = ("a+36", "a-36", "v+36", "random+36", "random-36", "shuffle+36", "shuffle-36")
CHECKS = Counter()


def exact(key, x, y):
    assert x.dtype == y.dtype == torch.float32 and x.shape == y.shape
    assert torch.isfinite(x[:, :200058]).all() and torch.isneginf(x[:, 200058:]).all()
    # Compare every fp32 bit, including the sign of zero and the padding mask.
    if not torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32)):
        raise RuntimeError((key, float((x[:, :200058] - y[:, :200058]).abs().max())))
    CHECKS[key] += len(x)


def fixed():
    rows = load("varloop")
    # Recover only the original packing order, with the actual pairs locked to paths.jsonl.
    pairs = lines("paths.jsonl")
    assert len(pairs) == 120 and len({p[k] for p in pairs for k in ("host", "donor")}) == 240
    rng = Random(SEED + 10)
    ok = {r["id"] for r in lines("varloop_p10.raw.jsonl") if r["Raw"]}
    jobs = []
    for op in (ADD, MOD):
        group = [p for p in pairs if p["op"] == op]
        assert len(group) == 60
        pool = [r for r in rows if r.get("arm") == "A" and r["op"] == op and r["id"] in ok]
        rng.shuffle(pool)
        original = list({tuple(sorted((r["v"], r["a"]))): r for r in pool}.values())[:120]
        for chunk in groups(original):
            ids = [r["id"] for r in chunk]
            selection = [p for p in group if p["host"] in ids]
            assert len(selection) == 4 and {p[k] for p in selection for k in ("host", "donor")} == set(ids)
            jobs.append((chunk, selection))
    clock = {s: [r for r in rows if r["panel"] == s] for s in ("fit", "test", "sub")}
    assert [len(c) for c in clock.values()] == [200, 150, 100]
    assert len({tuple(sorted((r["v"], r["a"]))) for c in clock.values() for r in c}) == 450
    return jobs, clock


def audit(tok, jobs, clock):
    selected = [r for group, _ in jobs for r in group] + [r for group in clock.values() for r in group]
    assert len(selected) == 690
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
    )


def slot_index(rows, device):
    return torch.tensor([j for i in slots(rows) for j in [i - 1, i]], device=device, dtype=torch.long)


def patch_paths(run, jobs):
    result = []
    for rows, pairs in jobs:
        pos = slot_index(rows, "cuda")
        ids = [r["id"] for r in rows]
        perm = list(range(len(rows)))
        for p in pairs:
            perm[ids.index(p["host"])] = ids.index(p["donor"])
        src = torch.tensor([i * 2 + j for i in perm for j in (0, 1)], device="cuda")
        bank = {}

        def trial(arm=None, cross=False):
            hits = Counter()

            def hook(layer, kind, f, *args, **kw):
                y = f(*args, **kw)
                visit = layer, kind, hits[layer, kind]
                hits[layer, kind] += 1
                if arm is None:
                    bank[visit] = y.index_select(0, pos)
                    return y
                values = bank[visit]
                if cross:
                    values = values.index_select(0, src)
                return y.index_copy(0, pos, values)

            with ExitStack() as stack:
                for k, (layers, kind) in PATHS.items():
                    if arm is None or k == arm:
                        for layer in layers:
                            stack.enter_context(
                                wrap_forward(getattr(run.llm.layers[layer], kind), partial(hook, layer, kind))
                            )
                y = run.prefill(rows)
            for k, (layers, kind) in PATHS.items():
                if arm is None or k == arm:
                    assert all(hits[l, kind] == (10 if l < 18 else 1) for l in layers)
            return y

        native = run.prefill(rows)
        assert native.argmax(1).tolist() == [r["tail"][0] for r in rows]
        exact("path_native", native, trial())
        for k in PATHS:
            exact(k + "_dual_self", native, trial(k))
        predicted = {k: trial(k, True).argmax(1).tolist() for k in PATHS}
        for p in pairs:
            i = ids.index(p["host"])
            assert p["native"] == rows[i]["tail"][0] != p["target"] == rows[perm[i]]["tail"][0]
            result.append(
                dict(
                    host=p["host"],
                    donor=p["donor"],
                    op=p["op"],
                    native=p["native"],
                    target=p["target"],
                    predictions={k: t[i] for k, t in predicted.items()},
                )
            )
    assert [p["host"] for p in result] == [p["host"] for p in lines("paths.jsonl")]
    write_lines("patch_paths.jsonl", result)


def boundary(run, rows, values=None):
    pos = slot_index(rows, "cuda")
    saved = []

    def enter(f, state, *args, **kw):
        # The prelude appends the embedding at L0, then its partial at L6.
        # L12 appends L6..11. At L18 L12..17 is still the active partial.
        assert len(state.blocks) == 3 and len(state.partial) == sum(len(r["ids"]) for r in rows)
        streams = (state.blocks[2], state.partial)
        if values is None:
            saved.append(torch.stack([h.index_select(0, pos).view(len(rows), 2, -1) for h in streams], 1))
        else:
            saved.append(None)
            for i, h in enumerate(streams):
                h.index_copy_(0, pos, values[:, i].reshape(len(pos), -1).to(h))
        return f(state, *args, **kw)

    with wrap_forward(run.llm.layers[18], enter):
        y = run.prefill(rows)
    assert len(saved) == 1
    return y, saved[0]


def train_planes(fitrows, hidden):
    planes = {}
    for op in ["a", "v"]:
        rows = fitrows if op == "a" else [dict(v=r["a"], a=r["v"]) for r in fitrows]
        for i, j in np.ndindex(2, 2):
            # Same label permutation for all four independently fitted cells.
            fit = ring_fit(rows, hidden[:, i, j], np.random.default_rng(SEED + 30))
            mean, protected, q, shuffled, coarse = fit
            assert np.max(abs(q.T @ protected)) < 1e-9 and np.max(abs(q.T @ q - np.eye(2))) < 1e-9
            planes[op, i, j] = fit
    return planes


def perturbations(x, planes, rng):
    delta = {k: np.zeros_like(x) for k in (*ARMS, "zero")}
    for i, j in np.ndindex(2, 2):
        fit = planes["a", i, j]
        part = x[:, i, j]
        for arm, d in changes(part, fit, rng).items():
            delta[arm.replace("ring", "a")][:, i, j] = d
        for label, angle in [("zero", 0), ("v+36", 36)]:
            mu, _, q, _, coarse = planes["a" if angle == 0 else "v", i, j]
            theta = np.deg2rad(angle)
            c, s = np.cos(theta), np.sin(theta)
            d = ((part - mu) @ q @ (np.array([[c, s], [-s, c]]) - np.eye(2))) @ q.T
            assert np.max(abs(d @ coarse)) < 1e-7
            delta[label][:, i, j] = d
    return delta


def patch_clock(run, clock, digits):
    fit = clock["fit"]
    hs = []
    for group in groups(fit):
        native = run.prefill(group)
        y, h = boundary(run, group)
        exact("fit_native", native, y)
        hs.append(h.float().cpu().numpy())
    hidden = np.concatenate(hs)
    assert hidden.shape == (200, 2, 2, 2304)
    planes = train_planes(fit, hidden)
    np.savez(
        OUT / "patch_planes.npz",
        ids=[r["id"] for r in fit],
        hidden=hidden,
        **{
            f"{op}_{i}_{j}_{key}": x
            for (op, i, j), fitcell in planes.items()
            for key, x in zip(("mean", "protected", "plane", "shuffle", "coarse"), fitcell)
        },
    )
    rng = np.random.default_rng(SEED + 31)
    raw = []
    idx = torch.tensor(digits, device="cuda")

    def scores(y):
        return y.argmax(1).tolist(), y.log_softmax(1).index_select(1, idx).tolist()

    for panel in ["test", "sub"]:
        for rows in groups(clock[panel]):
            native = run.prefill(rows)
            y, h = boundary(run, rows)
            exact("clock_native", native, y)
            exact("clock_dual_self", native, boundary(run, rows, h.clone())[0])
            x = h.float().cpu().numpy().astype(float)
            ds = perturbations(x, planes, rng)

            def cast(d):
                return torch.as_tensor(x + d, device=h.device, dtype=h.dtype)

            exact("clock_zero", native, boundary(run, rows, cast(ds["zero"]))[0])
            tops, lp = scores(native)
            items = [
                dict(id=r["id"], panel=panel, gold=r["gold"], top=t, logp=p, arms={})
                for r, t, p in zip(rows, tops, lp, strict=True)
            ]
            for arm in ARMS:
                v = cast(ds[arm])
                tops, lp = scores(boundary(run, rows, v)[0])
                actual = v.float().cpu().numpy() - x
                drift = np.stack([actual[:, i, j] @ planes["a", i, j][-1] for i, j in np.ndindex(2, 2)], 1)
                for n, item in enumerate(items):
                    item["arms"][arm] = dict(
                        top=tops[n],
                        logp=lp[n],
                        norm=float(np.linalg.norm(ds[arm][n])),
                        actual_norm=float(np.linalg.norm(actual[n])),
                        max_coarse=float(abs(drift[n]).max()),
                    )
            raw.extend(items)
        print("finished", panel, len(raw), flush=True)
    write_lines("patch_clock.jsonl", raw)


if __name__ == "__main__":
    start = monotonic()
    jobs, clock = fixed()
    if "--check" in sys.argv:
        from bank import gpu

        print(audit(gpu.tokenizer_source("varloop", offline=True)[0], jobs, clock))
        raise SystemExit
    assert torch.cuda.device_count() == 1
    run = Runner()
    meta = audit(run.tok, jobs, clock)
    meta.update(cache=run.flags, gpu=torch.cuda.get_device_name(), init=monotonic() - start)
    with torch.inference_mode(), run.b.route():
        for key, func, args in [
            ("clock", patch_clock, (clock, meta["digits"])),
            ("paths", patch_paths, (jobs,)),
        ]:
            t = monotonic()
            print("begin", key, flush=True)
            func(run, *args)
            meta[key + "_seconds"] = monotonic() - t
            meta["identity"] = {k: dict(n=n, max_abs_diff=0, bit_identical=True) for k, n in CHECKS.items()}
            meta["fresh_requests"] = run.requests
            save("patch_audit.json", meta)
            print("done", key, meta[key + "_seconds"], flush=True)
