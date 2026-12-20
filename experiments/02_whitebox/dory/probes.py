"""Fit only E04's two-slot, 5-fold RBF skill on the CPU after the replay gates."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import json
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from inputs import OPS, OUT, CLEAN, save
from analyze import folds_for, probe_targets
from core.probe import SLOTS, PRIMARY_SLOT, ridge_oof


def fit(op):
    gate = json.loads((OUT / f"gate_{op}.json").read_text())
    assert max(gate["errors"].values()) == 0
    rows = [r for r in atlas if r["op"] == op and r["arm"] == "op_only"]
    assert [(x["id"], x["gold"]) for x in rows] == [(x["id"], x["gold"]) for x in gate["records"]]
    hidden = np.load(OUT / f"{op}.npy", allow_pickle=False)
    assert hidden.shape == (len(rows), 192, 2, 2560) and hidden.dtype == np.float16
    labels, targets, responses, chances, _ = probe_targets(rows)
    folds = folds_for(labels)
    response = np.concatenate(responses, axis=1)
    widths = np.cumsum([0] + [x.shape[1] for x in responses])
    visits = [(0, i) for i in range(16)] + [(p, i) for p in range(1, 5) for i in range(16, 56)]
    visits += [(4, i) for i in range(56, 72)]
    trajectory = []
    for index, (p, i) in enumerate(visits):
        point = dict(p=p, layer=i)
        for j, name in enumerate(SLOTS):
            prediction = ridge_oof(hidden[:, index, j], response, folds, rbf=True)
            accuracy = [
                float(np.mean(prediction[:, a:b].argmax(axis=1) == target))
                for a, b, target in zip(widths[:-1], widths[1:], targets, strict=True)
            ]
            point[name] = float(
                np.mean([(acc - c) / (1 - c) for acc, c in zip(accuracy, chances, strict=True) if c < 1])
            )
        trajectory.append(point)
    core = trajectory[-17][PRIMARY_SLOT]
    final = trajectory[-1][PRIMARY_SLOT]
    for j in range(-16, 0):
        trajectory[j]["step"] = trajectory[j][PRIMARY_SLOT] - trajectory[j - 1][PRIMARY_SLOT]
        trajectory[j]["vs_core"] = trajectory[j][PRIMARY_SLOT] - core
    print(op, core, final, flush=True)
    return dict(core=core, final=final, jump=final - core, trajectory=trajectory)


if __name__ == "__main__":
    tic = time.monotonic()
    atlas = list(map(json.loads, (CLEAN / "data/E04_operator_atlas/dataset.jsonl").read_bytes().splitlines()))
    with ThreadPoolExecutor(max_workers=2) as executor:
        probes = dict(zip(OPS, executor.map(fit, OPS), strict=True))
    save("probes.json", dict(operators=probes, seconds=time.monotonic() - tic))


def path_probes():
    from path_states import CELLS

    tic = time.monotonic()
    gate = json.loads((OUT / "path_gates.json").read_text())
    assert all(max(e.values()) == 0 for e in gate["errors"].values())
    records = gate["records"]
    hidden = np.load(OUT / "paths.npy", allow_pickle=False)
    assert hidden.shape == (len(records), 8, 2560)
    output = {}
    for op, k in CELLS:
        indices = [i for i, r in enumerate(records) if (r["op"], r["k"]) == (op, k)]
        paths = [records[i]["targets"] for i in indices]
        x = hidden[indices]
        dist = {}
        for s in range(k):
            values = np.array([p[s] for p in paths]).reshape(len(x), -1)
            nodes = []
            for v in values.T:
                # A numeric node is a two-digit answer even if this sample contains <26 distinct values.
                _, labels = np.unique(v, return_inverse=True)
                folds = folds_for(labels)
                parts = [v // 10, v % 10] if v.dtype.kind in "iu" else [labels]
                parts = [part for part in parts if np.unique(part).size > 1]
                responses = [np.eye(int(part.max()) + 1)[part] for part in parts]
                widths = np.cumsum([0] + [y.shape[1] for y in responses])
                response = np.concatenate(responses, axis=1)
                chances = [np.bincount(part).max() / len(part) for part in parts]
                curve = []
                for t in range(8):
                    pred = ridge_oof(x[:, t], response, folds, rbf=True)
                    acc = [
                        float(np.mean(pred[:, a:b].argmax(1) == part))
                        for a, b, part in zip(widths[:-1], widths[1:], parts, strict=True)
                    ]
                    curve.append(
                        float(np.mean([(a - c) / (1 - c) for a, c in zip(acc, chances, strict=True)]))
                    )
                nodes.append(curve)
            avg = np.mean(nodes, axis=0).tolist()
            dist[f"s{s + 1}"] = dict(
                skill=avg,
                node_skill=nodes,
                peak=max(avg),
                peak_t=1 + int(np.argmax(avg)),
                first_ge_060=next((t for t, a in enumerate(avg, 1) if a >= 0.6), None),
            )
        output[f"{op}/k{k}"] = dict(
            n=len(x),
            steps=dist,
            errors=gate["errors"][f"{op}/k{k}"],
            first_below_060=next((s for s, a in dist.items() if a["peak"] < 0.6), None),
        )
    return dict(cells=output, n=len(records), seconds=time.monotonic() - tic)


if __name__ == "__main__":
    save("path_probes.json", path_probes())
