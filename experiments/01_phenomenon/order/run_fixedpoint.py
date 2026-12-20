"""Capture the ten Varloop core exits and both answer slots for the fixed-point check."""

import argparse
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "experiments.01_phenomenon.order"

import numpy as np

from core.probe import SLOTS, assert_full_topology_layers, assert_token_slots, brauer_demean, full_topology
from core.prompt import SPACE_TOKEN
from .prepare import DATA_DIR, groups_for, load_dataset, treatments
from .runtime import (
    add_run_options,
    audited_prompt,
    control_prompts,
    output_root,
    print_plan,
    read_json,
    run_origin,
    set_environment,
    verify_backend,
    verify_tokenizer_audit,
)
from .shared import gpu_module, io

COHORT = "varloop_p10"
PASSES = 10
ARMS = ("A_only", "A_to_L")
TOPOLOGY = full_topology("inkling", PASSES)
VISITS = tuple(visit for visit in TOPOLOGY if visit[0] in ("core_exit", "coda") or visit[2] == 5)
EXTRACT = [TOPOLOGY.index(visit) for visit in VISITS]
CORE = [i for i, visit in enumerate(VISITS) if visit[0] == "core_exit"]


def make_backend(origin):
    return gpu_module().make_backend(origin)


def replay_check(backend, host, donor):
    return gpu_module().verify_replay(backend, host, donor, space_token=SPACE_TOKEN)


def validate_replay(replay):
    exact = {"max_abs_diff": 0.0, "bit_identical": True}
    if (
        replay["self_swap"] != exact
        or replay["cross_donor"] != exact
        or not np.isfinite(replay["cross_vs_host_max_abs_diff"])
        or replay["cross_vs_host_max_abs_diff"] <= 1e-3
    ):
        raise ValueError("Fixed-point self-swap or cross-donor replay gate failed")


def capture(backend, prompt):
    ids = prompt.ids
    slots = assert_token_slots(backend.tokenizer, ids, ids, space_token=SPACE_TOKEN)
    _, hidden, visits = backend.prefill(ids, capture=True, space_token=SPACE_TOKEN)
    assert_full_topology_layers(visits, "inkling", PASSES)
    if hidden.ndim != 3 or hidden.shape[:2] != (len(TOPOLOGY), len(SLOTS)) or tuple(slots) != SLOTS:
        raise ValueError("Fixed-point capture does not contain all visits and both token slots")
    selected = hidden[EXTRACT].astype(np.float16, copy=False)
    if not np.isfinite(selected).all():
        raise ValueError("Nonfinite fixed-point residuals")
    return selected, [slots[name] for name in SLOTS]


def core_statistics(hidden):
    if (
        hidden.ndim != 4
        or hidden.shape[1:3] != (len(VISITS), len(SLOTS))
        or not len(hidden)
        or not np.isfinite(hidden).all()
    ):
        raise ValueError("Expected finite sample × extracted visit × slot × width residuals")
    core = hidden[:, CORE].astype(np.float64)

    def series(x):
        norms = np.linalg.norm(x, axis=-1)
        dot = (x[:, :-1] * x[:, 1:]).sum(axis=-1)
        final_dot = (x[:, :-1] * x[:, -1:]).sum(axis=-1)
        drift = np.linalg.norm(x[:, 1:] - x[:, :-1], axis=-1)

        def aggregate(values, denom):
            return [
                {
                    "mean": float(np.mean(value[valid] / scale[valid])) if valid.any() else None,
                    "n": int(valid.sum()),
                }
                for value, scale in zip(values.T, denom.T, strict=True)
                for valid in [scale > 0]
            ]

        return {
            "adjacent_cosine": aggregate(dot, norms[:, :-1] * norms[:, 1:]),
            "relative_l2_drift": aggregate(drift, norms[:, :-1]),
            "cosine_to_final": aggregate(final_dot, norms[:, :-1] * norms[:, -1:]),
        }

    centered = brauer_demean(core)
    return {
        slot: {"raw": series(core[:, :, i]), "brauer_centered": series(centered[:, :, i])}
        for i, slot in enumerate(SLOTS)
    }


def save_npz(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, prefix="." + path.stem, suffix=".tmp", delete=False) as output:
        temp = Path(output.name)
        try:
            np.savez_compressed(output, **arrays)
            output.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def validate_arm(directory, arm, origin, ids):
    metadata = read_json(directory / f"{arm}.json")
    path = directory / f"{arm}.npz"
    if (
        metadata["origin"] != origin
        or metadata["item_ids"] != ids
        or metadata["arm"] != arm
        or metadata["npz_sha256"] != io.file_sha256(path)
        or metadata["topology_visits"] != len(TOPOLOGY)
        or metadata["slots"] != list(SLOTS)
    ):
        raise ValueError(f"{path}: fixed-point selection, topology or provenance differs")
    validate_replay(metadata["replay"])
    return metadata


def main(argv=None, *, backend_factory=make_backend, replay=replay_check):
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser, DATA_DIR)
    args = parser.parse_args(argv)
    set_environment()
    base, demos, manifest, manifest_sha = load_dataset(args.data_dir)
    verify_tokenizer_audit(manifest, list(treatments(base)))
    n = 6 if args.smoke else 60
    groups = {
        arm: [row for row in base if row["variant"] == "V4_py_m23" and row["arm"] == arm][:n] for arm in ARMS
    }
    if any(len(rows) != n for rows in groups.values()):
        raise ValueError("Incomplete fixed-point cohort")
    output = output_root(args) / "fixedpoint" / COHORT
    if args.dry_run:
        print_plan(
            "fixedpoint", [COHORT], [row for group in groups.values() for row in group], manifest, output
        )
        return

    origin = run_origin(manifest, manifest_sha, COHORT, smoke=args.smoke, stage="fixedpoint")
    audit = manifest["tokenizer_audit"][origin["model"]]
    demos = groups_for(demos)
    ids = {arm: [row["id"] for row in rows] for arm, rows in groups.items()}
    plan = {"origin": origin, "arms": ids}
    with io.lock_directory(output):
        plan_path = output / "plan.json"
        if plan_path.exists():
            if not args.resume or read_json(plan_path) != plan:
                raise ValueError("Fixed-point --resume requires identical selection and provenance")
        else:
            if any(output.glob("*.npz")) or any(output.glob("*.json")):
                raise ValueError("Fixed-point results lack a run plan")
            io.write_json(plan_path, plan)
        pending = [arm for arm in ARMS if not (output / f"{arm}.json").is_file()]
        for arm in ARMS:
            if arm not in pending:
                validate_arm(output, arm, origin, ids[arm])
        if not pending:
            return
        backend = backend_factory(origin)
        cache_flags = verify_backend(backend, origin)
        prompts = {
            arm: [audited_prompt(row, demos, backend, audit) for row in rows] for arm, rows in groups.items()
        }
        host, donor = control_prompts(prompts["A_only"])
        equivalence = replay(backend, host, donor)
        validate_replay(equivalence)
        for arm in pending:
            hidden, positions = zip(*(capture(backend, prompt) for prompt in prompts[arm]), strict=True)
            hidden = np.stack(hidden)
            path = output / f"{arm}.npz"
            save_npz(
                path,
                hidden=hidden,
                item_ids=np.array(ids[arm]),
                slots=np.array(SLOTS),
                positions=np.array(positions),
                stages=np.array([v[0] for v in VISITS]),
                passes=np.array([v[1] for v in VISITS]),
                layers=np.array([v[2] for v in VISITS]),
                prompt_tokens=np.array([len(p.ids) for p in prompts[arm]]),
            )
            io.write_json(
                path.with_suffix(".json"),
                dict(
                    origin=origin,
                    arm=arm,
                    item_ids=ids[arm],
                    topology_visits=len(TOPOLOGY),
                    slots=list(SLOTS),
                    replay=equivalence,
                    cache_flags=cache_flags,
                    npz_sha256=io.file_sha256(path),
                    statistics=core_statistics(hidden),
                ),
            )
    print(output)


if __name__ == "__main__":
    main()
