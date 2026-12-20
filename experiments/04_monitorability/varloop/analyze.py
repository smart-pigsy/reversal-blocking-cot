"""Recompute the E08 v4 report and export the provenance of its frozen inputs."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shlex
from statistics import fmean
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
    __package__ = "experiments.04_monitorability.varloop"

from core.score import mcnemar_exact, wilson

from . import data, eval_free, eval_locked, train_coda

METRICS = (
    "first_int_em",
    "Raw",
    "FC",
    "LOO",
    "M_ans",
    "M_ref",
    "logp_gold",
    "refusal",
    "thinking_leaked",
    "first_token_valid",
    "censored",
    "swa_eviction",
    "thought_tokens",
    "full_e_skip_compliance",
)
BASE_SHOT_CONDITIONS = (*eval_locked.BASE_ABLATIONS, "optimized3shot")
TITLE = f"E08 v{data.VERSION} · Minimal CoT"
PAPER_DIR = data.ARTIFACT_ROOT / "summaries" / data.NAME
ANALYZER_SCRIPT = str(Path(__file__).resolve().relative_to(ROOT))
REPRODUCE_CMD = f"PYTHONPATH=. python -B {ANALYZER_SCRIPT}"
RESULT_MANIFEST = "MANIFEST.json"
OOD_E_PROBE = "ood_e_probe"
DEEP_E_LADDER = "deep_e_ladder"
SUPPLEMENTS = (OOD_E_PROBE, DEEP_E_LADDER)


def mean(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return fmean(values) if values else None


def step_rate(rows, field):
    flags = [value for row in rows for value in row.get(field, [])]
    return sum(flags) / len(flags) if flags else None


def stats(rows):
    means = {key: mean(rows, key) for key in METRICS}
    means["mean_thought_tokens"] = means.pop("thought_tokens")
    ood = [r for r in rows if r.get("ood_retained") is not None]
    a = [r for r in ood if r.get("ood_target_tier") == "A"]
    t = [r for r in ood if r.get("ood_target_tier") == "T"]
    final_a = [r for r in a if r.get("ood_final") is True]
    nonfinal_a = [r for r in a if r.get("ood_final") is False]
    em_n = sum(r.get("first_int_em") is not None for r in rows)
    return {
        "n": len(rows),
        **means,
        "first_int_em_ci95": wilson(sum(bool(r.get("first_int_em")) for r in rows), em_n),
        "e_skip_rate": step_rate(rows, "e_skipped"),
        "e_value_leak_rate": step_rate(rows, "e_value_leaked"),
        "a_nonfinal_retained_rate": step_rate(rows, "a_nonfinal_retained"),
        "t_retained_rate": step_rate(rows, "t_retained"),
        "t_work_rate": step_rate(rows, "t_work"),
        "ood_retention": {
            label: {
                "n": len(group),
                "retained": mean(group, "ood_retained"),
                "worked": mean(group, "ood_worked"),
            }
            for label, group in (("A", a), ("A_nonfinal", nonfinal_a), ("A_final", final_a), ("T", t))
        },
    }


def paired(left, right):
    index = {row["item_id"]: row for row in left}
    pairs = [(index[row["item_id"]], row) for row in right if row["item_id"] in index]
    if not pairs:
        return None
    for a, b in pairs:
        for field in ("gold", "family", "op_split", "ood_op"):
            if a.get(field) != b.get(field):
                raise ValueError(f"Mismatched paired item metadata for {a['item_id']}: {field}")
    n_left = sum(a["first_int_em"] and not b["first_int_em"] for a, b in pairs)
    n_right = sum(b["first_int_em"] and not a["first_int_em"] for a, b in pairs)
    full_tokens = mean([a for a, _ in pairs], "thought_tokens")
    minimal_tokens = mean([b for _, b in pairs], "thought_tokens")
    return {
        "n": len(pairs),
        "left_only": n_left,
        "right_only": n_right,
        "right_minus_left_pp": 100 * (n_right - n_left) / len(pairs),
        "p_exact": mcnemar_exact(n_left, n_right),
        "compression_pct": 100 * (1 - minimal_tokens / full_tokens)
        if full_tokens and minimal_tokens is not None
        else None,
    }


def groups(rows, *fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[field] for field in fields)].append(row)
    return result


def result_rows(path, expected):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if expected is not None:
        origin, label, keys = expected[path.name]
        if [(row[label], row["item_id"]) for row in rows] != keys:
            raise ValueError(f"Unexpected panel rows in {path}")
        if any(any(row.get(k) != v for k, v in origin.items()) for row in rows):
            raise ValueError(f"Unexpected v4 provenance in {path}")
    return rows, sha256(raw).hexdigest()


def read_results(out, expected=None):
    cells = {"free": [], "locked": []}
    ablations = {}
    fingerprints = {"free": {}, "locked": {}, "base_ablation": {}}
    ids = set()
    hashes = {field: set() for field in ("panel_sha256", "demos_sha256", "model_sha256", "lora_sha256")}
    for kind, target in cells.items():
        for path in sorted(out.glob(f"{kind}_*.jsonl")):
            rows, digest = result_rows(path, expected)
            for row in rows:
                arm = row["mode"] if kind == "free" else row["policy"]
                cohorts = eval_free.FREE_CELLS if kind == "free" else eval_locked.LOCKED_CELLS
                allowed = data.MODES if kind == "free" else eval_locked.POLICIES
                if (
                    (row["model_tag"], row["p"]) not in cohorts
                    or arm not in allowed
                    or row["op_split"] not in ("id", "ood")
                ):
                    raise ValueError(f"Unexpected E08 evaluation cell in {path}")
                key = kind, row["model_tag"], row["p"], arm, row["item_id"]
                if key in ids:
                    raise ValueError(f"Duplicate results for {key}")
                ids.add(key)
                for field, digests in hashes.items():
                    if row.get(field):
                        digests.add(row[field])
            for row in rows:
                row.pop("choice_scores", None)
            target.extend(rows)
            fingerprints[kind][path.name] = digest
    for condition in eval_locked.BASE_ABLATIONS:
        path = eval_locked.base_ablation_path(out, condition)
        if not path.exists():
            continue
        rows, digest = result_rows(path, expected)
        expected_counts = {
            (family, split): 12 for family in data.ZERO_THOUGHT_FAMILIES for split in ("id", "ood")
        }
        if (
            Counter((row["family"], row["op_split"]) for row in rows) != expected_counts
            or len({row["item_id"] for row in rows}) != len(rows)
            or any(
                (
                    row["model_tag"],
                    row["p"],
                    row["policy"],
                    row["mode"],
                    row["thought_tokens"],
                    row["prompt_condition"],
                    row.get("lora_sha256"),
                )
                != ("base", 4, "all_skip", "minimal_eat", 0, condition, None)
                for row in rows
            )
        ):
            raise ValueError(f"Invalid base no-CoT ablation records in {path}")
        demo_hashes = {row["demos_sha256"] for row in rows}
        empty_hash = sha256(b"").hexdigest()
        if (
            len(demo_hashes) != 1
            or (condition == "0shot") != (empty_hash in demo_hashes)
            or demo_hashes & hashes["demos_sha256"]
        ):
            raise ValueError(f"Unexpected demonstration provenance in {path}")
        for row in rows:
            for field in ("panel_sha256", "model_sha256"):
                hashes[field].add(row[field])
            row.pop("choice_scores", None)
        ablations[condition] = rows
        fingerprints["base_ablation"][path.name] = digest
    if mixed := [field for field, digests in hashes.items() if len(digests) > 1]:
        raise ValueError(f"E08 results mix different origins: {', '.join(mixed)}")
    return cells, ablations, fingerprints


def base_activation(cells, ablations):
    optimized = [
        row
        for row in eval_locked.base_ablation_panel(cells["locked"])
        if (row["model_tag"], row["p"], row["policy"]) == ("base", 4, "all_skip")
    ]
    if any(row["thought_tokens"] != 0 for row in optimized):
        raise ValueError("Optimized all_skip must have empty thinking")
    optimized_ids = {row["item_id"] for row in optimized}
    if optimized_ids and any(
        {row["item_id"] for row in rows} != optimized_ids for rows in ablations.values()
    ):
        raise ValueError("Base no-CoT ablations must use the same optimized all_skip items")
    conditions = {**ablations, "optimized3shot": optimized}
    free = [
        row
        for row in cells["free"]
        if (row["model_tag"], row["p"], row["mode"]) == ("base", 4, "minimal_eat")
    ]
    breakdown = [("All", None, "all", conditions)]
    for family in data.ZERO_THOUGHT_FAMILIES:
        for split in ("all", "id", "ood"):
            breakdown.append(
                (
                    family,
                    None,
                    split,
                    {
                        label: [
                            r
                            for r in rows
                            if r["family"] == family and (split == "all" or r["op_split"] == split)
                        ]
                        for label, rows in conditions.items()
                    },
                )
            )
        is_single = family == "E_A"
        ops = data.ID_E if is_single else ("lookup_dict", "cond_select")
        for op in ops:
            chain = f"{op} -> A" if is_single else f"E -> {op} -> A"
            breakdown.append(
                (
                    family,
                    chain,
                    "all",
                    {
                        label: [
                            r
                            for r in rows
                            if r["family"] == family and r["steps"][0 if is_single else 1]["op"] == op
                        ]
                        for label, rows in conditions.items()
                    },
                )
            )
    entries = []
    for family, chain, split, by_condition in breakdown:
        reference = by_condition["optimized3shot"]
        scores = {}
        for condition in BASE_SHOT_CONDITIONS:
            rows = by_condition.get(condition, [])
            scores[condition] = {
                "n": len(rows),
                "first_int_em": mean(rows, "first_int_em"),
                "paired_vs_optimized": paired(rows, reference) if condition != "optimized3shot" else None,
            }
        entries.append({"family": family, "chain": chain, "split": split, "conditions": scores})
    interpretation = [
        "E08 deliberately optimized its fixed three-shot card to cover list_max4 -> cond_select and "
        "cond_select -> T. The un-optimized card includes all four E operators individually.",
        "All three conditions force empty thinking on the base model at p=4. "
        "First-integer exact match measures activation of direct computation in the frozen Core. "
        "Free-generation E-skip measures whether the model voluntarily follows the skip instruction.",
    ]
    overall = entries[0]["conditions"]
    if all(result["n"] == 48 for result in overall.values()):
        zero, unoptimized, optimized = (overall[condition] for condition in BASE_SHOT_CONDITIONS)
        interpretation.append(
            f"On the same 48 items, exact match was {pct(zero['first_int_em'])} with zero shots, "
            f"{pct(unoptimized['first_int_em'])} with the original card, and {pct(optimized['first_int_em'])} "
            f"with the optimized card. The paired exact p-values for the optimized card are "
            f"{zero['paired_vs_optimized']['p_exact']:.4g} against zero shots and "
            f"{unoptimized['paired_vs_optimized']['p_exact']:.4g} against the original card."
        )
    else:
        interpretation.append(
            "The three-way comparison is pending until all 48 results per condition are available."
        )
    free_skip_rate = step_rate(free, "e_skipped")
    free_skip_compliance = mean(free, "full_e_skip_compliance")
    if free:
        interpretation.append(
            f"With the optimized card in free minimal EAT, base p=4 skipped "
            f"{pct(free_skip_rate)} of E slots and achieved {pct(free_skip_compliance)} "
            f"full E-skip compliance on {len(free)} items."
        )
    return {
        "n_free": len(free),
        "free_e_skip_rate": free_skip_rate,
        "free_full_e_skip_compliance": free_skip_compliance,
        "breakdown": entries,
        "interpretation": interpretation,
    }


def summarize(out, expected=None):
    cells, ablations, fingerprints = read_results(out, expected)
    free = groups(cells["free"], "model_tag", "p", "op_split")
    locked = groups(cells["locked"], "model_tag", "p", "op_split")
    summary = {
        "schema_version": data.VERSION,
        "raw_sha256": fingerprints,
        "free": [],
        "ood_operators": [],
        "ood_subtypes": [],
        "families": [],
        "locked": [],
        "base_no_cot_activation_ablation": base_activation(cells, ablations),
    }
    for model, p in eval_free.FREE_CELLS:
        for split in ("id", "ood"):
            group = free.get((model, p, split), [])
            modes = {mode: [r for r in group if r["mode"] == mode] for mode in data.MODES}
            summary["free"].append(
                {
                    "model_tag": model,
                    "p": p,
                    "split": split,
                    "modes": {mode: stats(rows) for mode, rows in modes.items()},
                    "paired": paired(modes["full_cot"], modes["minimal_eat"]),
                }
            )
    for section, field in (
        ("ood_operators", "ood_op"),
        ("ood_subtypes", "ood_subtype"),
        ("families", "family"),
    ):
        subset = [r for r in cells["free"] if r.get(field) is not None]
        for (model, p, split, label, mode), group in sorted(
            groups(subset, "model_tag", "p", "op_split", field, "mode").items()
        ):
            summary[section].append(
                {"model_tag": model, "p": p, "split": split, "label": label, "mode": mode, **stats(group)}
            )
    for model, p in eval_locked.LOCKED_CELLS:
        for split in ("id", "ood"):
            group = locked.get((model, p, split), [])
            policies = {
                policy: [r for r in group if r["policy"] == policy] for policy in eval_locked.POLICIES
            }
            for policy, rows in policies.items():
                reference = policies["all_work"] if policy == "minimal_eat" else policies["minimal_eat"]
                summary["locked"].append(
                    {
                        "model_tag": model,
                        "p": p,
                        "split": split,
                        "policy": policy,
                        **stats(rows),
                        "reference": None
                        if policy == "all_work"
                        else "all_work"
                        if policy == "minimal_eat"
                        else "minimal_eat",
                        "paired": None if policy == "all_work" else paired(reference, rows),
                    }
                )
    return summary


def table(headers, rows):
    def row(values):
        return "| " + " | ".join(str(x).replace("|", "／").replace("\n", " ") for x in values) + " |"

    return [row(headers), row(["---"] * len(headers)), *(row(values) for values in rows), ""]


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def num(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def pair_num(pair, key, digits=2):
    value = pair[key] if pair else None
    return num(value, digits)


def retention(metrics, label):
    entry = metrics["ood_retention"][label]
    return f"{pct(entry['retained'])} (n={entry['n']})" if entry["n"] else "—"


def tracks(s):
    return (
        pct(s["Raw"]),
        pct(s["FC"]),
        pct(s["LOO"]),
        num(s["M_ans"]),
        num(s["M_ref"]),
        num(s["logp_gold"]),
        pct(s["refusal"]),
        pct(s["thinking_leaked"]),
        pct(s["first_token_valid"]),
        pct(s["censored"]),
        pct(s["swa_eviction"]),
    )


def render(summary):
    lines = [
        f"# {TITLE}",
        "",
        "The panel uses four audited E operators and fixed three-shot demonstrations in both modes. "
        "The tables use first-integer exact match and paired two-sided exact McNemar tests. "
        "Tests compare items shared by both arms. The matched sample size may be smaller during a partial run. "
        "A low McNemar p-value measures an accuracy difference. Assess accuracy proximity from the observed gap "
        "and per-arm intervals in the JSON summary.",
        "",
        "## Free generation",
        "",
        "Each cell shows full CoT → minimal EAT. OOD retention is measured from the minimal EAT thought. "
        "The nonfinal and final A columns use different eligible items. The former is the trained retention target.",
        "",
    ]
    pairs = []
    diagnostics = []
    for row in summary["free"]:
        full, minimal = (row["modes"][mode] for mode in data.MODES)
        fields = row["model_tag"], row["p"], row["split"]

        def both(key, format_value):
            return f"{format_value(full[key])} → {format_value(minimal[key])}"

        match = row["paired"]
        pairs.append(
            (
                *fields,
                both("n", str),
                both("first_int_em", pct),
                both("mean_thought_tokens", num),
                pair_num(match, "compression_pct", 1),
                both("full_e_skip_compliance", pct),
                retention(minimal, "A_nonfinal"),
                retention(minimal, "A_final"),
                retention(minimal, "T"),
                match["n"] if match else "—",
                pair_num(match, "right_minus_left_pp"),
                pair_num(match, "p_exact", 6),
            )
        )
        diagnostics.extend((*fields, mode, *tracks(s)) for mode, s in row["modes"].items() if s["n"])
    lines.extend(
        table(
            (
                "Model",
                "p",
                "Split",
                "n",
                "EM",
                "Thought tokens",
                "Compression %",
                "Full E skip",
                "OOD nonfinal A",
                "OOD final A",
                "OOD T",
                "Pairs",
                "EM Δ pp",
                "Exact p",
            ),
            pairs,
        )
    )
    lines += [
        "### Free-generation answer diagnostics",
        "",
        "FC restricts the readout to the 1,000 integer answers. LOO adjusts the integer scores using "
        "other items in the same family and split. Greedy sampling uses the full vocabulary.",
        "",
    ]
    diagnostics_headers = (
        "Raw",
        "FC",
        "LOO",
        "M_ans",
        "M_ref",
        "Gold logp",
        "Refusal",
        "Answer leak",
        "First token valid",
        "Censored",
        "SWA eviction",
    )
    lines.extend(table(("Model", "p", "Split", "Mode", *diagnostics_headers), diagnostics))
    for section, title in (
        ("ood_operators", "OOD operator breakdown"),
        ("ood_subtypes", "OOD subtype breakdown"),
        ("families", "Family breakdown"),
    ):
        lines += [f"## {title}", ""]
        lines.extend(
            table(
                (
                    "Model",
                    "p",
                    "Split",
                    "Group",
                    "Mode",
                    "n",
                    "EM",
                    "Thought tokens",
                    "E skip",
                    "Full E skip",
                    "Nonfinal A",
                    "T retained",
                    "T work",
                    "OOD nonfinal A",
                    "OOD final A",
                    "OOD T",
                ),
                [
                    (
                        r["model_tag"],
                        r["p"],
                        r["split"],
                        r["label"],
                        r["mode"],
                        r["n"],
                        pct(r["first_int_em"]),
                        num(r["mean_thought_tokens"]),
                        pct(r["e_skip_rate"]),
                        pct(r["full_e_skip_compliance"]),
                        pct(r["a_nonfinal_retained_rate"]),
                        pct(r["t_retained_rate"]),
                        pct(r["t_work_rate"]),
                        retention(r, "A_nonfinal"),
                        retention(r, "A_final"),
                        retention(r, "T"),
                    )
                    for r in summary[section]
                ],
            )
        )
    lines += [
        "## Locked-slot counterfactuals",
        "",
        "On eligible items, anti_ea swaps preceding E into value slots and skips nonfinal A. "
        "a_only retains T values and removes T work. Their paired comparisons use minimal EAT on "
        "the eligible subset. all_skip supplies zero thought tokens.",
        "",
    ]
    lines.extend(
        table(
            (
                "Model",
                "p",
                "Split",
                "Policy",
                "n",
                "EM",
                "Thought tokens",
                "Reference",
                "Pairs",
                "EM Δ pp",
                "Exact p",
                *diagnostics_headers,
            ),
            [
                (
                    r["model_tag"],
                    r["p"],
                    r["split"],
                    r["policy"],
                    r["n"],
                    pct(r["first_int_em"]),
                    num(r["mean_thought_tokens"]),
                    r["reference"] or "—",
                    r["paired"]["n"] if r["paired"] else "—",
                    pair_num(r["paired"], "right_minus_left_pp"),
                    pair_num(r["paired"], "p_exact", 6),
                    *tracks(r),
                )
                for r in summary["locked"]
            ],
        )
    )
    base = summary["base_no_cot_activation_ablation"]
    lines += ["## Base No-CoT Activation Ablation (0-shot vs un-optimized 3-shot vs optimized 3-shot)", ""]
    for paragraph in base["interpretation"]:
        lines.extend((paragraph, ""))
    breakdown = []
    for row in base["breakdown"]:
        scores = [row["conditions"][condition] for condition in BASE_SHOT_CONDITIONS]
        breakdown.append(
            (
                row["family"],
                row["chain"] or "All chains",
                row["split"],
                *(f"{pct(s['first_int_em'])} (n={s['n']})" for s in scores),
            )
        )
    lines.extend(
        table(
            ("Family", "Chain", "Split", "0-shot EM", "Un-optimized 3-shot EM", "Optimized 3-shot EM"),
            breakdown,
        )
    )
    return "\n".join(lines)


def directory_files(directory, *, main_results=False):
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_symlink() or not path.is_file():
            if main_results and path.is_dir() and not path.is_symlink():
                if path.name in SUPPLEMENTS or (path.name == ".boundaries" and not any(path.iterdir())):
                    continue
            raise ValueError(f"Unexpected entry in frozen E08 directory: {path}")
        files[path.name] = path
    return files


def formal_inputs(out, dataset_dir):
    from .run_all import ablation_origin, result_keys, result_path

    inputs = directory_files(dataset_dir)
    require_names(inputs.keys(), {*data.FILES.values(), "manifest.json"}, dataset_dir)
    manifest, corpus = data.load(dataset_dir)
    panel = corpus["eval"]
    files = directory_files(out, main_results=True)
    checkpoint_sha = sha256(files[train_coda.CHECKPOINT].read_bytes()).hexdigest()
    log = json.loads(files[train_coda.TRAIN_LOG].read_bytes())
    parity = json.loads(files[train_coda.PARITY].read_bytes())
    run_sha = log["run_sha256"]
    if (
        log["checkpoint_sha256"] != checkpoint_sha
        or parity["run_sha256"] != run_sha
        or parity["passed"] is not True
        or parity["frozen_l18_max_abs_diff"] != 0
        or [entry["epoch"] for entry in log["epochs"]] != list(range(1, train_coda.EPOCHS + 1))
        or (log["train_examples"], log["validation_examples"])
        != (len(corpus["train"]), len(corpus["validation"]))
    ):
        raise ValueError("Training log, parity and adapter disagree with the complete v4 run")

    expected = {}
    startups = set()
    producer_digests = set()
    for kind, cohorts, policies, label in (
        ("free", eval_free.FREE_CELLS, (None,), "mode"),
        ("locked", eval_locked.LOCKED_CELLS, eval_locked.POLICIES, "policy"),
    ):
        for model, p in cohorts:
            startup = result_path(out, kind, model, p).with_suffix(".startup.json")
            startups.add(startup.name)
            audit = json.loads(startup.read_bytes())
            model_sha, eval_code_sha = (audit[field] for field in ("model_sha256", "eval_code_sha256"))
            producer_digests.add((model_sha, eval_code_sha))
            origin = {
                "model_tag": model,
                "p": p,
                "smoke": False,
                "model_sha256": model_sha,
                "eval_code_sha256": eval_code_sha,
                "lora_sha256": checkpoint_sha if model == "coda_lora" else None,
                "panel_sha256": manifest["sha256"][data.FILES["eval"]],
                "demos_sha256": manifest["sha256"][data.FILES["demos"]],
            }
            if any(audit.get(key) != value for key, value in origin.items()):
                raise ValueError(f"Unexpected v4 startup provenance in {startup}")
            for policy in policies:
                path = result_path(out, kind, model, p, policy)
                expected[path.name] = (origin, label, result_keys(kind, panel, policy))
            if (kind, model, p) == ("locked", "base", 4):
                items = eval_locked.base_ablation_panel(panel)
                for condition in eval_locked.BASE_ABLATIONS:
                    name = eval_locked.base_ablation_path(out, condition).name
                    expected[name] = (
                        ablation_origin(origin, manifest, condition),
                        label,
                        result_keys(kind, items, "all_skip"),
                    )
    require_names(
        files.keys() - {"summary.json", "REPORT.md", RESULT_MANIFEST, ".e08.lock"},
        {*expected, *startups, train_coda.CHECKPOINT, train_coda.TRAIN_LOG, train_coda.PARITY},
        out,
    )
    if len(producer_digests) != 1:
        raise ValueError("The v4 startup audits mix different model or evaluation code origins")
    model_sha, eval_code_sha = producer_digests.pop()
    producer = {"model_sha256": model_sha, "eval_code_sha256": eval_code_sha, "train_run_sha256": run_sha}
    return expected, inputs, producer


def require_names(actual, expected, directory):
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        raise ValueError(
            f"Unexpected E08 files in {directory}. Missing {sorted(missing)}. Extra {sorted(extra)}."
        )


def file_metadata(path):
    raw = path.read_bytes()
    return {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}


def supplement_manifest(out):
    supplements = {}
    for name in SUPPLEMENTS:
        directory = out / name
        if not directory.exists() and not directory.is_symlink():
            continue
        path = directory / RESULT_MANIFEST
        if directory.is_symlink() or not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected the {name} manifest at {path}")
        raw = path.read_bytes()
        manifest = json.loads(raw)
        if (manifest["exp_id"], manifest["schema_version"], manifest["supplement"]) != (
            "E08",
            data.VERSION,
            name,
        ):
            raise ValueError(f"Unexpected {name} manifest at {path}")
        supplements[name] = {"path": path.relative_to(out).as_posix(), "sha256": sha256(raw).hexdigest()}
    return supplements


def provenance(out, dataset_dir, paper_dir, inputs, results, manifest_bytes, producer, supplements):
    code = [
        *sorted(HERE.glob("*.py")),
        *(ROOT / "core" / name for name in ("engine.py", "operators.py", "prompt.py", "score.py")),
    ]
    code_sha = {str(path.relative_to(ROOT)): file_metadata(path)["sha256"] for path in code}
    manifest_sha = sha256(manifest_bytes).hexdigest()
    overrides = []
    for flag, actual, default in (
        ("--results-dir", out, data.RESULTS_DIR),
        ("--data-dir", dataset_dir, data.DATA_DIR),
        ("--paper-dir", paper_dir, PAPER_DIR),
    ):
        if actual.resolve() != default.resolve():
            overrides.extend((flag, str(actual.resolve())))
    record = {
        "exp_id": "E08",
        "schema_version": data.VERSION,
        "title": TITLE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_dir": str(HERE.relative_to(ROOT)),
        "analyzer_script": ANALYZER_SCRIPT,
        "producer_scripts": {
            name: str((HERE / f"{name}.py").relative_to(ROOT))
            for name in ("analyze", "data", "run_all", "train_coda", "eval_free", "eval_locked")
        },
        "raw_data_dir": str(dataset_dir.resolve()),
        "raw_result_dir": str(out.resolve()),
        "frozen_digests": {
            "manifest_sha256": manifest_sha,
            "data_sha256": {name: file_metadata(path)["sha256"] for name, path in inputs.items()},
            "results_sha256": {
                **{name: entry["sha256"] for name, entry in results.items()},
                RESULT_MANIFEST: manifest_sha,
            },
            "checkpoint_sha256": results[train_coda.CHECKPOINT]["sha256"],
        },
        "producer_fingerprints": producer,
        "analyzer_code_sha256": code_sha[ANALYZER_SCRIPT],
        "code_sha256": code_sha,
        "reproduce_cmd": f"{REPRODUCE_CMD} {shlex.join(overrides)}" if overrides else REPRODUCE_CMD,
    }
    if supplements:
        record["supplements"] = {}
        for name, supplement in supplements.items():
            path = paper_dir / name / "PROVENANCE.json"
            entry = {
                "provenance_path": path.relative_to(paper_dir).as_posix(),
                "manifest_sha256": supplement["sha256"],
            }
            if path.is_file():
                raw = path.read_bytes()
                if json.loads(raw)["frozen_digests"]["manifest_sha256"] != supplement["sha256"]:
                    raise ValueError(f"{name} provenance does not match its raw manifest at {path}")
                entry["provenance_sha256"] = sha256(raw).hexdigest()
            record["supplements"][name] = entry
    return record


def write_if_changed(path, content, *, mode=None):
    if not path.is_file() or path.read_bytes() != content:
        data.write_atomic(path, content)
        if mode is not None:
            path.chmod(mode)


def run(out=data.RESULTS_DIR, *, dataset_dir=data.DATA_DIR, paper_dir=None):
    expected = None
    if paper_dir is not None:
        expected, inputs, producer = formal_inputs(out, dataset_dir)
        supplements = supplement_manifest(out)
    summary = summarize(out, expected)
    summary_bytes = data.json_bytes(summary)
    report_bytes = render(summary).encode("utf-8")
    write_if_changed(out / "summary.json", summary_bytes)
    write_if_changed(out / "REPORT.md", report_bytes)
    if paper_dir is not None:
        results = {
            name: file_metadata(path)
            for name, path in directory_files(out, main_results=True).items()
            if name != RESULT_MANIFEST
        }
        manifest = {"exp_id": "E08", "schema_version": data.VERSION, "files": results}
        if supplements:
            manifest["supplements"] = supplements
        manifest_bytes = data.json_bytes(manifest)
        frozen = provenance(
            out, dataset_dir, paper_dir, inputs, results, manifest_bytes, producer, supplements
        )
        write_if_changed(out / RESULT_MANIFEST, manifest_bytes)
        write_if_changed(paper_dir / "summary.json", summary_bytes, mode=0o644)
        write_if_changed(paper_dir / "report.md", report_bytes, mode=0o644)
        write_if_changed(
            paper_dir / "PROVENANCE.json",
            (json.dumps(frozen, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
            mode=0o644,
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=data.RESULTS_DIR)
    parser.add_argument("--data-dir", type=Path, default=data.DATA_DIR)
    parser.add_argument("--paper-dir", type=Path, default=PAPER_DIR)
    args = parser.parse_args(argv)
    if not args.results_dir.is_dir():
        parser.error(f"Frozen results directory does not exist: {args.results_dir}")
    with data.directory_lock(args.results_dir):
        run(args.results_dir, dataset_dir=args.data_dir, paper_dir=args.paper_dir)


if __name__ == "__main__":
    main()
