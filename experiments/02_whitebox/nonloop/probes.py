"""CPU-only E04 statistics. Both models use identical rows and complete-gold splits."""

import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from core.probe import SLOTS, ridge_oof
from shared import E04, OPS, OUT, check, inputs, qfile, read, save, sha

SEED = 202612070404
ALPHA = 0.01
MODELS = {"qwen38": (64, 40, 49), "gemma4": (30, 19, 23)}
METHODS = ("rbf", "linear")


def folds_for(labels):
    rng = np.random.default_rng(SEED)
    bins = [[] for _ in range(5)]
    for value in np.unique(labels):
        for i in rng.permutation(np.flatnonzero(labels == value)):
            min(bins, key=len).append(i)
    return [(np.setdiff1d(np.arange(len(labels)), test), np.asarray(test)) for test in bins]


def targets_for(gold):
    values, labels = np.unique(gold, return_inverse=True)
    if len(values) > 26:
        digits = {
            name: gold // divisor % 10
            for name, divisor in [("hundreds", 100), ("tens", 10), ("ones", 1)]
            if np.unique(gold // divisor % 10).size > 1
        }
        classes = 10
    else:
        digits = {"whole": labels}
        classes = len(values)
    chance = {k: float(np.bincount(d).max() / len(d)) for k, d in digits.items()}
    response = np.concatenate([np.eye(classes)[d] for d in digits.values()], axis=1)
    return folds_for(labels), digits, chance, response


def measure(pred, digits, chance):
    correct = {}
    for (k, target), part in zip(digits.items(), np.split(pred, len(digits), axis=1), strict=True):
        correct[k] = part.argmax(axis=1) == target
    acc = {k: float(c.mean()) for k, c in correct.items()}
    skill = {k: (v - chance[k]) / (1 - chance[k]) for k, v in acc.items()}
    return dict(
        skill=float(np.mean(list(skill.values()))),
        target_skill=skill,
        accuracy=acc,
        joint_oof_accuracy=float(np.logical_and.reduce(list(correct.values())).mean()),
    )


def curve(points, mid):
    skills = [p["skill"] for p in points]
    return dict(
        first_ge_05=next((i for i, v in enumerate(skills) if v >= 0.5), None),
        peak_layer=int(np.argmax(skills)),
        peak_skill=max(skills),
        mid_skill=skills[mid],
        trajectory=points,
    )


def one(args):
    op, rows, hashes, reference = args
    folds, digits, chance, response = targets_for(np.array([r["gold"] for r in rows]))
    result = dict(n=len(rows), chance=chance, test_indices=[test.tolist() for _, test in folds])
    for model, (n_layers, cut, mid) in MODELS.items():
        gemma = model == "gemma4"
        path = OUT / (op + ".npz") if gemma else qfile(op).with_suffix(".npz")
        check(sha(path) == hashes[model], str(path))
        ids = [r["id"] for r in rows]
        with np.load(path, allow_pickle=False) as packed:
            x = packed["hidden"]
            if gemma:
                check(
                    packed["ids"].tolist() == ids
                    and packed["layers"].tolist() == list(range(30))
                    and packed["slots"].tolist() == list(SLOTS)
                    and x.shape[-1] == 2816,
                    op,
                )
            else:
                check(read(qfile(op))["ids"] == ids, op)
        check(
            x.dtype == np.float16
            and x.ndim == 4
            and x.shape[:3] == (len(rows), n_layers, 2)
            and np.isfinite(x).all(),
            str(path),
        )
        result[model] = {}
        for method in METHODS:
            curves = {}
            for j, slot in enumerate(SLOTS):
                points = []
                for i in range(n_layers):
                    pred = ridge_oof(x[:, i, j], response, folds, alpha=ALPHA, rbf=method == "rbf")
                    point = measure(pred, digits, chance)
                    if not gemma and method == "rbf":
                        check(
                            reference[i]["visit"][2] == i and point["skill"] == reference[i][slot],
                            f"Qwen RBF mismatch {op} {slot} L{i}",
                        )
                    points.append(dict(layer=i, **point))
                curves[slot] = curve(points, mid)
            first = [curves[s]["first_ge_05"] for s in SLOTS]
            curves["digit_minus_colon_first"] = first[1] - first[0] if None not in first else None
            result[model][method] = curves
        del x
    return op, result


def main():
    data, audit = inputs()
    run = read(OUT / "run.json")
    check(
        run["input_sha256"] == audit["input_sha256"]
        and sha(E04 / "summary.json") == audit["qwen_summary_sha256"],
        "input changed",
    )
    refs = {
        c["op"]: c["probe"]["trajectory"]
        for c in read(E04 / "summary.json")["cells"]
        if c["cohort"] == "qwen38_t1" and c["op"] in OPS
    }
    work = []
    for op in OPS:
        check(sha(qfile(op)) == audit["qwen"][op]["meta_sha256"], op)
        hashes = dict(qwen38=audit["qwen"][op]["npz_sha256"], gemma4=run["npz_sha256"][op])
        work.append((op, [r for r in data["rows"] if r["op"] == op], hashes, refs[op]))
    probes = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for op, result in pool.map(one, work):
            probes[op] = result
            print("verified", op, flush=True)
    save(
        "probes.json",
        dict(
            input_sha256=audit["input_sha256"],
            run_sha256=sha(OUT / "run.json"),
            seed=SEED,
            alpha=ALPHA,
            folds=5,
            threshold=0.5,
            whole_class_limit=26,
            qwen_rbf_values_checked=len(probes) * 64 * 2,
            qwen_rbf_max_abs_diff=0.0,
            operators=probes,
        ),
    )


if __name__ == "__main__":
    main()
