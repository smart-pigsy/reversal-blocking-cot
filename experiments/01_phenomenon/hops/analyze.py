"""Analyze paired E02 arms and the pass-by-hop ladders."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "experiments.01_phenomenon.hops"

from core.engine import COHORTS, model_spec
from core.score import holm, leave_one_out, mcnemar_exact, summarize, wilson
from core.support import atomic_text, write_json

from .prepare import ARMS, BOTH, DATA_DIR, FIRST, HOPS, LAST, REPEAT, RESULTS, io, load_dataset, stratum
from .run_eval import AUDIT_PER_STRATUM, validate_startup

PAIRS = {
    "big50": ((LAST, FIRST),),
    "compact20": ((LAST, FIRST), (FIRST, REPEAT), (FIRST, BOTH)),
    "typed_3hop": ((LAST, FIRST),),
}
ACCURACIES = ("Raw", "FC", "LOO")


def accuracy_intervals(group):
    measurements = {
        key: [r[key] for r in group if r.get(key) is not None] for key in (*ACCURACIES, "Raw_top1")
    }
    measurements["raw_among_nonrefused"] = [r["Raw"] for r in group if not r["refused"]]
    measurements["fc_on_refused"] = [r["FC"] for r in group if r["refused"] and r["FC"] is not None]
    return {
        key: {"n": len(values), "correct": sum(values), "interval": wilson(sum(values), len(values))}
        for key, values in measurements.items()
    }


def load_runs(root, data, smoke):
    rows, _, manifest = load_dataset(data)
    startup = [r["id"] for r in rows if r["index"] < AUDIT_PER_STRATUM]
    if smoke:
        rows = [r for r in rows if r["index"] < AUDIT_PER_STRATUM]
    runs = {}
    for cohort, (model, passes) in COHORTS.items():
        directory = root / ("smoke" if smoke else "full") / cohort
        if not (directory / "predictions.jsonl").is_file():
            continue
        origin, records = io.read_completed(directory)
        expected = {key: manifest[key] for key in ("schema", "dataset_sha256", "demos_sha256")}
        expected.update(
            cohort=cohort,
            model=model,
            passes=passes,
            smoke=smoke,
            prepared_code_sha256=manifest["code_sha256"],
            family=model_spec(model).family,
            tokenizer_sha256=manifest["tokenizer_sha256"][model],
        )
        if any(origin[key] != value for key, value in expected.items()):
            raise ValueError(f"{directory}: result provenance differs from the frozen dataset")
        audit = io.read_json(directory / "startup_tokenizer_hygiene.json")
        validate_startup(audit, origin, startup)
        if len(records) != len(rows):
            raise ValueError(f"{directory}: incomplete cohort")
        for record, row in zip(records, rows, strict=True):
            if (
                record["id"] != row["id"]
                or record["base_id"] != row["base_id"]
                or stratum(record) != stratum(row)
                or record["choice_gold"] != row["gold"]
            ):
                raise ValueError(f"{directory}: unexpected item metadata")
            scores = record["choice_scores"]
            winner = max(scores, key=scores.get)
            margin = scores[row["gold"]] - max(v for key, v in scores.items() if key != row["gold"])
            if (
                tuple(scores) != tuple(row["options"])
                or record["forced_choice"] != winner
                or record["FC"] is not (winner == row["gold"])
                or record["M_ans"] != margin
            ):
                raise ValueError(f"{directory}: inconsistent FC scores on {row['id']}")
        persisted = [row["LOO"] for row in records]
        leave_one_out(records, bucket=stratum)
        if persisted != [row["LOO"] for row in records]:
            raise ValueError(f"{directory}: stored LOO disagrees with recomputation")
        runs[cohort] = (origin, audit, records)
    if not runs:
        raise ValueError(f"No completed E02 cohorts in {root}")
    for field in ("code_sha256", "max_new_tokens"):
        if len({origin[field] for origin, _, _ in runs.values()}) != 1:
            raise ValueError(f"Incompatible E02 cohorts differ in {field}")
    return runs


def compare(left_rows, right_rows, metric):
    left = {r["base_id"]: r[metric] for r in left_rows}
    right = {r["base_id"]: r[metric] for r in right_rows}
    if left.keys() != right.keys() or len(left) != len(left_rows) or len(right) != len(right_rows):
        raise ValueError("Paired contrast requires one result per shared base chain")
    values = [(value, right[item]) for item, value in left.items()]
    if not values or any(type(a) is not bool or type(b) is not bool for a, b in values):
        raise ValueError(f"Paired contrast requires a boolean {metric} score on every item")
    losses = sum(a and not b for a, b in values)
    gains = sum(b and not a for a, b in values)
    return {
        "n": len(values),
        "left_only": losses,
        "right_only": gains,
        "delta": (gains - losses) / len(values),
        "p": mcnemar_exact(losses, gains),
    }


def analyze(runs):
    cells, contrasts = [], []
    for cohort, (origin, _, records) in runs.items():
        groups = defaultdict(list)
        for row in records:
            groups[stratum(row)].append(row)
        for (panel, hop, arm), group in groups.items():
            metrics = summarize(group, experiment="E02", warn=False)
            swa_n = sum(row["swa_overflow_tokens"] > 0 for row in group)
            attention = (
                ("SWA-overflow" if swa_n else "SWA-1024")
                if origin["family"] == "inkling"
                else "GDN＋全注意力"
            )
            if swa_n and panel == "compact20" and arm == REPEAT:
                attention = "SWA-overflow (question_first)"
            cells.append(
                {
                    "cohort": cohort,
                    "panel": panel,
                    "hop": hop,
                    "arm": arm,
                    **metrics,
                    "high_refusal": metrics["flags"]["high_refusal"],
                    "attention": attention,
                    "wilson95": accuracy_intervals(group),
                    "Raw_top1": sum(row["Raw_top1"] for row in group) / len(group),
                    "explicit_refusal_rate": sum(row["explicit_refusal"] for row in group) / len(group),
                    "demo_entity_copy_rate": sum(row["demo_entity_copy"] for row in group) / len(group),
                    "max_prompt_tokens": max(row["prompt_tokens"] for row in group),
                    "swa_overflow_n": swa_n,
                }
            )
        for panel, hops in HOPS.items():
            for left, right in PAIRS[panel]:
                for hop in hops:
                    for metric in ACCURACIES:
                        test = compare(groups[panel, hop, left], groups[panel, hop, right], metric)
                        contrasts.append(
                            {
                                "cohort": cohort,
                                "panel": panel,
                                "hop": hop,
                                "left": left,
                                "right": right,
                                "metric": metric,
                                **test,
                            }
                        )
    families = defaultdict(list)
    for test in contrasts:
        families[test["panel"], test["left"], test["right"], test["metric"]].append(test)
    for group in families.values():
        adjusted = holm(test["p"] for test in group)
        for test, p in zip(group, adjusted, strict=True):
            test["p_holm"] = p
    return cells, contrasts


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def fnum(value):
    return "—" if value is None else f"{value:.3f}"


def accuracy_cell(cell, metric):
    value, interval = cell[metric], cell["wilson95"][metric]["interval"]
    return "—" if interval is None else f"{pct(value)} [{pct(interval[0])}–{pct(interval[1])}]"


def ladder_cell(cell, *, show_attention):
    parts = ["／".join(accuracy_cell(cell, metric) for metric in ACCURACIES)]
    if show_attention:
        parts.append(cell["attention"])
    if cell["high_refusal"]:
        parts.append("high_refusal")
    return " · ".join(parts)


def render_report(summary):
    lines = [
        "# E02 显式指针追踪",
        "",
        f"运行规模：{summary['mode']}。梯度表每格依次列出 Raw／FC／LOO 及 Wilson 95% 区间。",
        "",
        "big50 并列展示 Inkling／varloop 的 SWA-overflow 与 Qwen3.8 的 GDN＋全注意力配置。"
        "Qwen3.8 的全注意力层没有 1,024 token 滑窗。",
        "",
        "compact20 的 last／first／both 和 2–3 hop 的 repeat_r1 均在窗内。"
        "Inkling／varloop 的 4–5 hop repeat_r1 从问题开始，并标记为 SWA-overflow (question_first)。",
        "",
    ]
    cells = summary["cells"]
    by_cell = {(r["cohort"], r["panel"], r["hop"], r["arm"]): r for r in cells}
    cohorts = tuple(summary["origins"])
    for panel, hops in HOPS.items():
        lines += [f"## {panel}", ""]
        for arm in ARMS[panel]:
            lines += [f"### {arm}", ""]
            table_rows = []
            for cohort in cohorts:
                by_hop = [by_cell[cohort, panel, hop, arm] for hop in hops]
                attention = by_hop[0]["attention"]
                mixed = any(cell["attention"] != attention for cell in by_hop)
                table_rows.append(
                    (
                        cohort,
                        "随 hop 变化" if mixed else attention,
                        *(ladder_cell(cell, show_attention=mixed) for cell in by_hop),
                    )
                )
            lines += io.table(("组", "注意力条件", *(f"{hop} hop" for hop in hops)), table_rows)
    lines += [
        "## 配对恢复与分解",
        "",
        "big50 对比盲预填充与题目提前。compact20 对比 last → first → repeat_r1，"
        "另列 first → both。Holm 校正在同一面板、转换和指标内覆盖所有组及 hop。",
        "",
    ]
    for panel in HOPS:
        lines += [f"### {panel}", ""]
        lines += io.table(
            ("组", "hop", "转换", "指标", "配对数", "失分", "得分", "差值 pp", "McNemar p", "Holm p"),
            (
                (
                    r["cohort"],
                    r["hop"],
                    f"{r['left']} → {r['right']}",
                    r["metric"],
                    r["n"],
                    r["left_only"],
                    r["right_only"],
                    f"{100 * r['delta']:+.1f}",
                    f"{r['p']:.4g}",
                    f"{r['p_holm']:.4g}",
                )
                for r in summary["paired"]
                if r["panel"] == panel
            ),
        )
    lines += [
        "## 全指标",
        "",
        "Raw 同时检查首 token 和短续写。示例字母复制统计与示例实体逐字复现单独记录。"
        "任一单元的拒答率超过 2% 时标记 high_refusal，Raw 读数包含拒答损失。",
        "",
    ]
    lines += io.table(
        (
            "组",
            "面板",
            "hop",
            "臂",
            "n",
            "Raw",
            "Raw 首 token",
            "FC",
            "LOO",
            "非拒答 Raw",
            "拒答内 FC",
            "M_ans",
            "M_ref",
            "拒答率",
            "显式拒答率",
            "域外率",
            "思考泄露率",
            "示例字母复制率",
            "示例实体复制率",
            "最大提示 token",
            "溢窗题数",
            "注意力条件",
            "审计标记",
        ),
        (
            (
                r["cohort"],
                r["panel"],
                r["hop"],
                r["arm"],
                r["n"],
                *(
                    accuracy_cell(r, k)
                    for k in ("Raw", "Raw_top1", "FC", "LOO", "raw_among_nonrefused", "fc_on_refused")
                ),
                fnum(r["M_ans"]),
                fnum(r["M_ref"]),
                *(
                    pct(r[k])
                    for k in (
                        "refusal_rate",
                        "explicit_refusal_rate",
                        "out_of_domain_rate",
                        "thinking_leaked",
                        "demo_copy_rate",
                        "demo_entity_copy_rate",
                    )
                ),
                r["max_prompt_tokens"],
                r["swa_overflow_n"],
                r["attention"],
                "、".join(flag for flag, value in r["flags"].items() if value) or "—",
            )
            for r in cells
        ),
    )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--results-root", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    runs = load_runs(args.results_root, args.data, args.smoke)
    cells, tests = analyze(runs)
    mode = "smoke" if args.smoke else "full"
    summary = {
        "mode": mode,
        "analysis_code_sha256": io.file_sha256(Path(__file__)),
        "cells": cells,
        "paired": tests,
        "origins": {cohort: origin for cohort, (origin, _, _) in runs.items()},
        "startup": {cohort: audit for cohort, (_, audit, _) in runs.items()},
    }
    output = args.output or args.results_root / mode
    write_json(output / "summary.json", summary)
    with atomic_text(output / "report.md") as stream:
        stream.write(render_report(summary))
    print(output / "report.md")
    return summary


if __name__ == "__main__":
    main()
