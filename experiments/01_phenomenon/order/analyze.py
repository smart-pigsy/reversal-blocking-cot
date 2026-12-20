"""Recompute E03 tables and provenance from completed local raw artifacts."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
from statistics import mean
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "experiments.01_phenomenon.order"

import numpy as np
from scipy.stats import binomtest, fisher_exact

from core.engine import COHORTS, model_spec
from core.probe import SLOTS
from core.score import holm, leave_one_out, mcnemar_exact, summarize, wilson
from .prepare import DATA_DIR, EXPERIMENT, ORDER, cell, groups_for, load_dataset, treatments
from .render import MAX_TOKENS
from .run_eval import PANELS, SMOKE_N
from .run_fixedpoint import ARMS, COHORT, VISITS, core_statistics, validate_arm
from .runtime import RESULTS, code_sha256, read_json, startup_rows, validate_startup, verify_tokenizer_audit
from .shared import HERE, ROOT, io

PAPER = RESULTS.parent.parent / "summaries" / EXPERIMENT

TITLE = "E03 · E/A/T arithmetic ladder and matched order wall"
DATA_DIGEST_FIELDS = ("dataset_sha256", "demos_sha256", "manifest_sha256")
DIGEST_FIELDS = (*DATA_DIGEST_FIELDS, "code_sha256")


def metrics(rows):
    return summarize(rows, experiment="E03", warn=False) | {
        "raw_wilson_95": wilson(sum(row["Raw"] for row in rows), len(rows))
    }


def paired(left, right):
    arms = ({row["pair_id"]: row for row in items} for items in (left, right))
    left, right = arms
    shared = left.keys() & right.keys()
    if not shared:
        return None
    if any(left[k]["gold"] != right[k]["gold"] for k in shared):
        raise ValueError("Paired arms disagree on gold")
    a = sum(left[k]["Raw"] and not right[k]["Raw"] for k in shared)
    b = sum(right[k]["Raw"] and not left[k]["Raw"] for k in shared)
    return dict(
        n=len(shared), left_only=a, right_only=b, raw_difference=(a - b) / len(shared), p=mcnemar_exact(a, b)
    )


def fisher_raw(left, right):
    hits_left, hits_right = (sum(row["Raw"] for row in group) for group in (left, right))
    _, p = fisher_exact(((hits_left, len(left) - hits_left), (hits_right, len(right) - hits_right)))
    return dict(
        method="Fisher exact",
        n_left=len(left),
        n_right=len(right),
        raw_difference=hits_left / len(left) - hits_right / len(right),
        p=float(p),
    )


def ladder_contrasts(cells):
    for left, right, depth in (("V1", "V1x", 2), ("V4nm", "V4", 1), ("V4nm", "V4", 2)):
        a, b = (cells.get(f"ladder/{variant}/d{depth}", []) for variant in (left, right))
        if a and b:
            yield {"left": left, "right": right, "depth": depth, **fisher_raw(a, b)}


def order_contrasts(cells):
    comparisons = []
    for variant in ORDER:
        arms = [("L_to_A", "A_to_L"), ("L_to_A", "A_to_A")]
        if variant == "V4_py_m23":
            arms += [("A_to_L_dots300", "A_to_L"), ("L_to_A_dots300", "L_to_A")]
        for left, right in arms:
            result = paired(
                cells.get(f"order/{variant}/{left}", []), cells.get(f"order/{variant}/{right}", [])
            )
            if result is not None:
                comparisons.append({"variant": variant, "left": left, "right": right, **result})
    for result, p in zip(comparisons, holm(c["p"] for c in comparisons), strict=True):
        result["p_holm"] = p
    return comparisons


def v4_errors(rows):
    groups = {"no_wrap": [], "wrap": []}
    for row in rows:
        groups["wrap" if row["step1_wrapped"] else "no_wrap"].append(row)
    strata = {}
    for name, group in groups.items():
        if not group:
            continue
        answered = [row for row in group if row["in_domain"] and not row["thinking_leaked"]]
        errors = [row for row in answered if not row["Raw"]]
        tests = {
            "no_mod_parity": lambda r: r["prediction"] == r["s2_if_no_mod_parity"],
            "wrong_branch": lambda r: (
                r["prediction"] in (r["s2_if_step1_wrong_branch"], r["s2_if_second_wrong_branch"])
            ),
            "step1_wrong_branch": lambda r: r["prediction"] == r["s2_if_step1_wrong_branch"],
            "second_wrong_branch": lambda r: r["prediction"] == r["s2_if_second_wrong_branch"],
            "stop_at_step1": lambda r: r["prediction"] == r["s1"],
            "skip_first_step": lambda r: r["prediction"] == r["s2_if_skip_first_step"],
        }
        strata[name] = {
            "metrics": metrics(group),
            "answered_n": len(answered),
            "incorrect_in_domain_n": len(errors),
            "no_mod_parity_match_rate": sum(tests["no_mod_parity"](r) for r in answered) / len(group),
            "errors": {
                key: {
                    "count": sum(test(row) for row in errors),
                    "rate_all": sum(test(row) for row in errors) / len(group),
                    "rate_in_domain_incorrect": (
                        sum(test(row) for row in errors) / len(errors) if errors else None
                    ),
                }
                for key, test in tests.items()
            },
        }
    if groups["wrap"] and groups["no_wrap"]:
        strata["wrap_vs_nowrap_fisher"] = {
            "left": "wrap",
            "right": "no_wrap",
            **fisher_raw(groups["wrap"], groups["no_wrap"]),
        }
    return strata


def wrong_key_distances(rows):
    observed, uniform = [], []
    for row in rows:
        if row["Raw"] or not row["in_domain"] or row["thinking_leaked"]:
            continue
        keys_by_value = {value: key for key, value in row["t2"]}
        wrong_key = keys_by_value.get(row["prediction"])
        gold_key = row["s1"]
        if wrong_key is None or wrong_key == gold_key:
            continue
        observed.append(abs(wrong_key - gold_key))
        uniform.append(mean(abs(key - gold_key) for key in keys_by_value.values() if key != gold_key))
    return {
        "n": len(observed),
        "mean_abs_key_distance": mean(observed) if observed else None,
        "uniform_wrong_key_mean_abs_distance": mean(uniform) if uniform else None,
    }


def check_origin(origin, manifest, manifest_sha, cohort, stage):
    model, passes = COHORTS[cohort]
    expected = dict(
        exp_id="E03",
        stage=stage,
        cohort=cohort,
        model=model,
        passes=passes,
        family=model_spec(model).family,
        dataset_sha256=manifest["dataset_sha256"],
        demos_sha256=manifest["demos_sha256"],
        manifest_sha256=manifest_sha,
        tokenizer_sha256=manifest["tokenizer_audit"][model]["sha256"],
        temperature=0.0,
        max_new_tokens=MAX_TOKENS,
        skip_special_tokens=False,
    )
    if (
        any(origin.get(key) != value for key, value in expected.items())
        or type(origin.get("temperature")) not in (int, float)
        or type(origin.get("max_new_tokens")) is not int
        or origin.get("skip_special_tokens") is not False
        or type(origin.get("smoke")) is not bool
    ):
        raise ValueError(f"{cohort}/{stage}: raw provenance differs from the freeze")
    return origin


def read_eval(path, cohort, base, rows, manifest, manifest_sha):
    with io.lock_directory(path, exclusive=False):
        plan = read_json(path / "plan.json")
        origin = check_origin(plan["origin"], manifest, manifest_sha, cohort, "eval")
        startup = read_json(path / "startup_tokenizer_hygiene.json")
        validate_startup(startup, origin, startup_rows(base))
        records = list(io.read_jsonl(path / "predictions.jsonl"))
    io.verify_records(records, plan["item_ids"], origin, path)
    panels = {record["panel"] for record in records}
    expected = [
        row for row in rows if row["panel"] in panels and (not origin["smoke"] or row["index"] < SMOKE_N)
    ]
    if not panels or not panels <= set(PANELS) or [r["id"] for r in expected] != plan["item_ids"]:
        raise ValueError(f"{path}: incomplete or unexpected panel coverage")
    lengths = manifest["tokenizer_audit"][origin["model"]]["prompt_tokens"]
    for row, frozen in zip(records, expected, strict=True):
        if (
            any(row.get(key) != value for key, value in frozen.items())
            or row["prompt_tokens"] != lengths[row["id"]]
            or row["cohort"] != cohort
        ):
            raise ValueError(f"{row['id']}: raw item or prompt length differs from the freeze")
    quality_fields = (
        "first_token_valid_rate",
        "refusal_rate",
        "thinking_leaked",
        "demo_copy_rate",
        "replay",
        "cache_flags",
        "n",
    )
    return origin, records, {key: startup[key] for key in quality_fields}


def read_fixedpoint(path, rows, manifest, manifest_sha):
    with io.lock_directory(path, exclusive=False):
        plan = read_json(path / "plan.json")
        origin = check_origin(plan["origin"], manifest, manifest_sha, COHORT, "fixedpoint")
        counts = 6 if origin["smoke"] else 60
        expected = {
            arm: [row["id"] for row in rows if row["variant"] == "V4_py_m23" and row["arm"] == arm][:counts]
            for arm in ARMS
        }
        if plan["arms"] != expected or any(len(ids) != counts for ids in expected.values()):
            raise ValueError("Fixed-point selection differs from the frozen arms")
        output = {}
        for arm, ids in expected.items():
            meta = validate_arm(path, arm, origin, ids)
            with np.load(path / f"{arm}.npz", allow_pickle=False) as data:
                visits = list(
                    zip(
                        data["stages"].tolist(), data["passes"].tolist(), data["layers"].tolist(), strict=True
                    )
                )
                lengths = [manifest["tokenizer_audit"][origin["model"]]["prompt_tokens"][i] for i in ids]
                if (
                    data["item_ids"].tolist() != ids
                    or data["slots"].tolist() != list(SLOTS)
                    or visits != list(VISITS)
                    or data["prompt_tokens"].tolist() != lengths
                    or data["positions"].tolist() != [[n - 2, n - 1] for n in lengths]
                    or len(data["hidden"]) != len(ids)
                    or data["hidden"].dtype not in (np.float16, np.float32)
                ):
                    raise ValueError(f"{arm}: fixed-point tensor metadata differs")
                stats = core_statistics(data["hidden"])
                if stats != meta["statistics"]:
                    raise ValueError(f"{arm}: stored statistics differ from the residuals")
            output[arm] = {
                "n": len(ids),
                "statistics": stats,
                "replay": meta["replay"],
                "topology_visits": meta["topology_visits"],
                "npz_sha256": meta["npz_sha256"],
            }
    return origin, output


def audit_exclusions(results):
    path = results / "audit_flags.json"
    if not path.exists():
        return []
    flags = read_json(path)["slices"]
    for flag in flags:
        if (
            flag["status"] not in ("INVALID", "LEAKY-SHORTCUT")
            or not flag["reason"]
            or not set(flag["selector"]) <= {"cohort", "panel", "variant", "arm", "id"}
            or not flag["selector"]
        ):
            raise ValueError(f"{path}: invalid exclusion flag")
    return flags


def analyze(results, output, data_dir=DATA_DIR, *, allow_mixed_code_sha=False, code_sha_note=None):
    base, demos, manifest, manifest_sha = load_dataset(data_dir)
    rows = list(treatments(base))
    verify_tokenizer_audit(manifest, rows)
    flags = audit_exclusions(results)
    excluded = [[] for _ in flags]
    origins = {}
    summary = {
        key: {}
        for key in (
            "behavior",
            "ladder_contrasts",
            "v4_wrap",
            "order_contrasts",
            "m7_random_floor",
            "v6_wrong_key_distance",
            "fixedpoint",
            "quality",
        )
    }
    summary["dataset_cells"] = manifest["cells"]
    summary["frozen_tokenizer_quality"] = {
        model: {k: audit[k] for k in ("first_token_valid_rate", "max_prompt_tokens")}
        for model, audit in manifest["tokenizer_audit"].items()
    }
    for cohort in COHORTS:
        path = results / "eval" / cohort
        if not (path / "predictions.jsonl").is_file():
            continue
        origin, raw, startup = read_eval(path, cohort, base, rows, manifest, manifest_sha)
        origins[f"eval/{cohort}"] = origin
        clean = []
        for row in raw:
            matches = [
                i
                for i, flag in enumerate(flags)
                if all(row.get(key) == value for key, value in flag["selector"].items())
            ]
            for match in matches:
                excluded[match].append(row)
            if not matches:
                clean.append(row)
        leave_one_out(clean, bucket=cell)
        cells = groups_for(clean)
        summary["behavior"][cohort] = {key: metrics(records) for key, records in cells.items()}
        summary["ladder_contrasts"][cohort] = list(ladder_contrasts(cells))
        summary["v4_wrap"][cohort] = v4_errors(cells["ladder/V4/d2"])
        summary["order_contrasts"][cohort] = order_contrasts(cells)
        if v6 := cells["order/V6_py/A_to_L"]:
            summary["v6_wrong_key_distance"][cohort] = wrong_key_distances(v6)
        m7 = cells["order/V4_py_m7/A_to_L"]
        if m7:
            chance = manifest["cells"]["order/V4_py_m7/A_to_L"]["t2_random_chance"]
            hits = sum(row["Raw"] for row in m7)
            summary["m7_random_floor"][cohort] = dict(
                n=len(m7),
                Raw=hits / len(m7),
                t2_random_chance=chance,
                raw_difference=hits / len(m7) - chance,
                p=binomtest(hits, len(m7), chance).pvalue,
            )
        summary["quality"][cohort] = {
            "startup": startup,
            "all": metrics(raw),
            "max_prompt_tokens": max(row["prompt_tokens"] for row in raw),
        }
    fixed = results / "fixedpoint" / COHORT
    if all((fixed / f"{arm}.json").is_file() for arm in ARMS):
        origin, summary["fixedpoint"] = read_fixedpoint(fixed, base, manifest, manifest_sha)
        origins[f"fixedpoint/{COHORT}"] = origin
    if not origins:
        raise ValueError(f"{results}: no completed E03 results")
    first_origin = next(iter(origins.values()))
    frozen_digests = {key: first_origin[key] for key in DIGEST_FIELDS}
    modes = {origin["smoke"] for origin in origins.values()}
    if any(origin[key] != frozen_digests[key] for origin in origins.values() for key in DATA_DIGEST_FIELDS):
        raise ValueError("E03 completed results mix dataset, demos or manifest SHA-256 values")
    if len(modes) != 1:
        raise ValueError("E03 completed results mix full and smoke modes")
    code_by_origin = {key: origin["code_sha256"] for key, origin in sorted(origins.items())}
    mixed_code = len(set(code_by_origin.values())) > 1
    if mixed_code:
        if not allow_mixed_code_sha:
            raise ValueError(
                "E03 completed results mix code_sha256 values. Pass --allow-mixed-code-sha to aggregate."
            )
        frozen_digests["code_sha256"] = "mixed"
    if modes == {True} and output.resolve() == PAPER.resolve():
        raise ValueError("Specify --output-dir to analyze smoke results")
    summary["excluded_slices"] = [
        flag | {"metrics": metrics(records)} for flag, records in zip(flags, excluded, strict=True)
    ]
    summary["origins"] = origins
    io.write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS / "full")
    parser.add_argument("--output-dir", type=Path, default=PAPER)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--allow-mixed-code-sha",
        action="store_true",
        help="Aggregate results with different code SHA-256 values",
    )
    parser.add_argument("--code-sha-note", help="Provenance note explaining a code SHA-256 difference")
    args = parser.parse_args(argv)
    analyze(
        args.results_dir,
        args.output_dir,
        args.data_dir,
        allow_mixed_code_sha=args.allow_mixed_code_sha,
        code_sha_note=args.code_sha_note,
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
