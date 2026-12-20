"""Analyze complete, provenance-checked E02 Loop-Lens runs without a GPU."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = "experiments.01_phenomenon.hops.loop_lens"

from core.score import holm, leave_one_out, mcnemar_exact, wilson

from . import prepare_big50_clean as data
from . import run_loop_lens as runner

io = data.io
SCHEMA = "e02-loop-lens-45deg-analysis-v1"
ACCURACY_METRICS = ("FC", "LOO", "Raw_top1")
BINARY_METRICS = (*ACCURACY_METRICS, "refused")
MATRIX_METRICS = (*ACCURACY_METRICS, "M_ans", "M_ref")
KEY_FIELDS = ("cohort", "hop", "arm", "kind", "t", "layer")


def load_cohort(directory, rows, plan, manifest):
    meta_path = directory / "meta.json"
    startup = directory / "startup_equiv.json"
    predictions = directory / "predictions.jsonl"
    with io.lock_directory(directory, exclusive=False):
        meta = io.read_json(meta_path)
        runner.validate_runtime_meta(meta, plan, rows, startup)
        runner.validate_startup(io.read_json(startup), rows, plan, manifest)
        if meta.get("completed_n") != len(rows):
            raise ValueError(f"{directory}: cohort is incomplete")
        with predictions.open("rb") as stream:
            records = runner.read_predictions(stream, rows, plan, manifest)
        hashes = {path.name: io.file_sha256(path) for path in (predictions, startup, meta_path)}
        if len(records) != len(rows) or hashes[predictions.name] != meta["predictions_sha256"]:
            raise ValueError(f"{directory}: prediction count or SHA256 differs")
    flat = [
        {**{k: record[k] for k in ("cohort", "hop", "arm", "base_id", "choice_gold")}, **readout}
        for record in records
        for readout in record["readouts"]
    ]
    return flat, {"plan": plan, **hashes}


def group_key(row):
    return tuple(row[k] for k in KEY_FIELDS)


def binomial(values):
    total = len(values)
    successes = sum(values)
    return {
        "n": total,
        "successes": successes,
        "mean": successes / total if total else None,
        "wilson95": wilson(successes, total),
    }


def summarize(rows):
    result = {}
    for key, group in rows.items():
        stats = {
            metric: binomial([row[metric] for row in group.values() if row[metric] is not None])
            for metric in BINARY_METRICS
        }
        stats.update({metric: mean(row[metric] for row in group.values()) for metric in runner.FLOAT_METRICS})
        result[key] = {"n": len(group), **stats}
    return result


def paired_test(left, right, metric):
    if left.keys() != right.keys() or any(left[k]["choice_gold"] != right[k]["choice_gold"] for k in left):
        raise ValueError("Paired comparison has a different base-chain selection or gold")
    pairs = [
        (left[k][metric], right[k][metric])
        for k in left
        if left[k][metric] is not None and right[k][metric] is not None
    ]
    left_only = sum(a and not b for a, b in pairs)
    right_only = sum(b and not a for a, b in pairs)
    return {
        "metric": metric,
        "n": len(pairs),
        "left_only": left_only,
        "right_only": right_only,
        "delta": (left_only - right_only) / len(pairs) if pairs else None,
        "p_exact": mcnemar_exact(left_only, right_only) if pairs else None,
    }


def comparisons(groups):
    families = defaultdict(list)

    def compare(contrast, left_key, right_key):
        for metric in BINARY_METRICS:
            test = paired_test(groups[left_key], groups[right_key], metric)
            families[contrast, metric].append(
                {
                    "contrast": contrast,
                    "left": dict(zip(KEY_FIELDS, left_key, strict=True)),
                    "right": dict(zip(KEY_FIELDS, right_key, strict=True)),
                    **test,
                }
            )

    for cohort in runner.COHORTS:
        for hop in data.HOPS:
            for key in runner.readout_keys(cohort):
                compare(
                    f"{cohort}: question_first vs question_last",
                    (cohort, hop, data.ARMS[0], *key),
                    (cohort, hop, data.ARMS[1], *key),
                )
    left = "varloop_p10"
    for right in ("qwen38_t1", "inkling_mini_p3"):
        for hop in data.HOPS:
            for arm in data.ARMS:
                compare(
                    f"{left} vs {right}",
                    (left, hop, arm, *runner.terminal_key(left)),
                    (right, hop, arm, *runner.terminal_key(right)),
                )

    tests = []
    for family in families.values():
        eligible = [test for test in family if test["p_exact"] is not None]
        adjusted = iter(holm(test["p_exact"] for test in eligible))
        for test in family:
            test["p_holm"] = next(adjusted) if test["p_exact"] is not None else None
            test["holm_family_n"] = len(eligible)
            tests.append(test)
    return tests


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell).replace("|", "／").replace("\n", " ") for cell in cells) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def percentage(value):
    return "—" if value is None else f"{value:.1%}"


def decimal(value):
    return "—" if value is None else f"{value:.3f}"


def interval(item):
    bounds = item["wilson95"]
    return (
        "—"
        if bounds is None
        else f"{percentage(item['mean'])} [{percentage(bounds[0])}, {percentage(bounds[1])}]"
    )


def render_report(stats, tests, smoke):
    lines = [
        "# E02 · 45° Loop-Lens 阶梯",
        "",
        f"0-shot big50_clean，1–6 跳，每跳每臂 {2 if smoke else data.N} 条链。",
        "",
        "FC 按选项 token 总质量判分。LOO 在同模型、跳数、臂与读出内，"
        "用其余样本估计选项先验。Raw_top1 要求全词表唯一最高分 token 对应正确选项。"
        "refused 表示最高分 token 未落入 A–E。M_ref 是拒答探针最高 logit 减去最高选项 log-mass。"
        "二元指标的区间采用 Wilson 95%。",
        "",
    ]
    for kind in ("coda_exit", "direct"):
        for arm in data.ARMS:
            lines.extend((f"## varloop_p10 · {kind} · {arm}", ""))
            for metric in MATRIX_METRICS:

                def cell(hop, t):
                    value = stats["varloop_p10", hop, arm, kind, t, None][metric]
                    return percentage(value["mean"]) if metric in ACCURACY_METRICS else decimal(value)

                lines.extend(
                    (
                        f"### {metric}",
                        "",
                        table(
                            ["hop", *(f"t={t}" for t in range(11))],
                            ([hop, *(cell(hop, t) for t in range(11))] for hop in data.HOPS),
                        ),
                        "",
                    )
                )

    lines.extend(("## Coda L18–23 拒答轨迹", "", "每格为 refused 比例与平均 M_ref。", ""))
    trajectory = []
    for cohort in ("varloop_p10", "inkling_mini_p3"):
        for t in (3, 10) if cohort == "varloop_p10" else (3,):
            for arm in data.ARMS:
                for hop in data.HOPS:
                    layers = [stats[cohort, hop, arm, "coda_layer", t, layer] for layer in runner.CODA_LAYERS]
                    trajectory.append(
                        [
                            cohort,
                            t,
                            arm,
                            hop,
                            *(
                                f"{percentage(layer['refused']['mean'])} ({decimal(layer['M_ref'])})"
                                for layer in layers
                            ),
                        ]
                    )
    lines.extend(
        (
            table(["cohort", "t", "arm", "hop", *(f"L{layer}" for layer in runner.CODA_LAYERS)], trajectory),
            "",
            "## 跨模型终点对比",
            "",
        )
    )
    terminal = []
    for hop in data.HOPS:
        for arm in data.ARMS:
            for cohort in runner.COHORTS:
                value = stats[(cohort, hop, arm, *runner.terminal_key(cohort))]
                terminal.append(
                    [
                        hop,
                        arm,
                        cohort,
                        *(interval(value[m]) for m in BINARY_METRICS),
                        decimal(value["M_ans"]),
                        decimal(value["M_ref"]),
                    ]
                )
    lines.extend(
        (
            table(["hop", "arm", "cohort", *BINARY_METRICS, "M_ans", "M_ref"], terminal),
            "",
            "### 终点配对 McNemar 精确检验",
            "",
            "Δ 为左减右。Holm 校正在同一对比与指标内跨跳数和臂进行。"
            "臂间检验覆盖各模型的所有读出，详见 summary.json。",
            "",
        )
    )
    terminal_tests = [
        [
            r["left"]["hop"],
            r["left"]["arm"],
            r["right"]["cohort"],
            r["metric"],
            r["n"],
            r["left_only"],
            r["right_only"],
            percentage(r["delta"]),
            decimal(r["p_exact"]),
            decimal(r["p_holm"]),
        ]
        for r in tests
        if r["left"]["cohort"] != r["right"]["cohort"]
    ]
    lines.extend(
        (
            table(
                ["hop", "arm", "对照", "指标", "配对数", "仅左", "仅右", "Δ", "p", "p Holm"], terminal_tests
            ),
            "",
        )
    )
    return "\n".join(lines)


def write_report(path, report):
    with io.atomic_text(path) as stream:
        stream.write(report)


def analyze(dataset=data.DATA_DIR, results=runner.RESULTS, *, smoke=False):
    rows, manifest = data.load_dataset(dataset)
    rows = runner.select_rows(rows, smoke)
    flat, cohort_sources = [], {}
    for cohort in runner.COHORTS:
        plan = runner.make_plan(cohort, smoke, manifest)
        directory = runner.output_directory(cohort, smoke, results)
        records, cohort_sources[cohort] = load_cohort(directory, rows, plan, manifest)
        flat.extend(records)
    leave_one_out(flat, bucket=group_key)
    groups = defaultdict(dict)
    for row in flat:
        groups[group_key(row)][row["base_id"]] = row
    stats = summarize(groups)
    tests = comparisons(groups)
    provenance = {
        "schema": SCHEMA,
        "smoke": smoke,
        "dataset_sha256": manifest["dataset_sha256"],
        "data_code_sha256": manifest["code_sha256"],
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "analysis_code_sha256": data.code_sha256(Path(__file__).resolve()),
        "cohorts": cohort_sources,
    }
    summary = {
        "schema": SCHEMA,
        "provenance": provenance,
        "strata": [{**dict(zip(KEY_FIELDS, key, strict=True)), **value} for key, value in stats.items()],
        "paired_tests": tests,
    }
    report = render_report(stats, tests, smoke)
    destination = runner.output_directory("", smoke, results)
    io.write_json(destination / "summary.json", summary)
    write_report(destination / "report.md", report)
    print(f"{destination}: {len(stats)} strata, {len(tests)} paired tests")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data", type=Path, default=data.DATA_DIR)
    parser.add_argument("--results", type=Path, default=runner.RESULTS)
    args = parser.parse_args()
    analyze(args.data, args.results, smoke=args.smoke)


if __name__ == "__main__":
    main()
