"""Analyze clean behavior, held-out representation probes, and Core-exit swaps."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from prepare import ATLAS, DATA_DIR, arm_names, build_dataset, load_dataset
from runtime import RESULTS, code_sha256, file_sha256, run_origin, write_json
from core.engine import COHORTS
from core.probe import (
    PRIMARY_SLOT,
    SLOTS,
    assert_full_topology_layers,
    operand_variance_decomposition,
    ridge_oof,
)
from core.score import REFUSAL_LIMIT, holm, mcnemar_exact, summarize, wilson
from core.support import atomic_text

MIN_CLEAN_N = 30
CORE_SKILL = 0.60
ORDER_GAP = CODA_JUMP = 0.15
BASELINE_FLOOR = 0.50
MIN_DELTA_R2 = 0.05
INPUT_R2_CEILING = 0.95
FROZEN_CODE_SHA256 = "22caa37f2747c42ccf3100c3688c6103ab12118b73ebffb66ca9c25980205c1b"


def low_order_gap(order_gap, lookup_control):
    return lookup_control or (order_gap is not None and abs(order_gap) < ORDER_GAP)


def classify_habitat(
    clean_n,
    op_only=None,
    core_exit_skill=None,
    coda_jump_final=None,
    order_gap=None,
    *,
    refusal_rate=None,
    fc=None,
    raw_among_nonrefused=None,
    capability_evidence=True,
    causal_subtype=None,
    delta_r2=None,
    r2_input_only_rbf=None,
    lookup_control=False,
):
    if clean_n < MIN_CLEAN_N:
        return "LOW-N"
    if refusal_rate is not None and refusal_rate > REFUSAL_LIMIT:
        return "REFUSAL-CONFOUNDED"
    if not capability_evidence or op_only is None:
        return "BOUNDARY"
    if op_only < BASELINE_FLOOR:
        if refusal_rate is None:
            return "BOUNDARY"
        if refusal_rate > 0 and (
            (raw_among_nonrefused is not None and raw_among_nonrefused >= BASELINE_FLOOR)
            or (fc is not None and fc >= BASELINE_FLOOR and op_only + refusal_rate >= BASELINE_FLOOR)
        ):
            return "REFUSAL-CONFOUNDED"
        return "T (COT-REQUIRED)"
    if (
        None not in (core_exit_skill, coda_jump_final)
        and core_exit_skill >= CORE_SKILL
        and coda_jump_final < CODA_JUMP
        and low_order_gap(order_gap, lookup_control)
    ):
        gain = (
            delta_r2 is not None
            and delta_r2 >= MIN_DELTA_R2
            and r2_input_only_rbf is not None
            and r2_input_only_rbf < INPUT_R2_CEILING
        )
        return "E (CORE)" if causal_subtype == "Core-Completed" or gain else "E-CANDIDATE"
    if causal_subtype in {"Subtype-A", "Subtype-B"} or (
        order_gap is not None
        and order_gap >= ORDER_GAP
        and (core_exit_skill is None or core_exit_skill < CORE_SKILL or (coda_jump_final or 0) >= CODA_JUMP)
    ):
        return "A (CODA-TRAPPED)"
    return "BOUNDARY"


def folds_for(labels):
    rng = np.random.default_rng(202612070404)
    bins = [[] for _ in range(5)]
    for value in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == value))
        for index in indices:
            min(bins, key=len).append(index)
    indices = np.arange(len(labels))
    return [(np.setdiff1d(indices, test), np.asarray(test)) for test in bins if test]


def operand_features(rows):
    """Use surface operands, including raw lists/table rows, with no selected values or target-derived columns."""
    features = []

    def flatten(name, value, output):
        if isinstance(value, int):
            output[name] = value
        elif isinstance(value, str):
            for i, char in enumerate(value):
                output[f"{name}/{i}/{char}"] = 1
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                flatten(f"{name}/{i}", item, output)

    for row in rows:
        values = {}
        flatten("x0", row["x0"], values)
        for key, value in row["op_params"].items():
            flatten(key, value, values)
        for key in ("t1", "t2"):
            flatten(key, row[key], values)
        features.append(values)
    columns = sorted({name for row in features for name in row})
    return np.asarray([[row.get(name, 0) for name in columns] for row in features], dtype=float)


def probe_targets(rows):
    gold = np.array([r["gold"] for r in rows])
    values, labels, counts = np.unique(gold, return_inverse=True, return_counts=True)
    if rows[0]["answer_type"] == "int" and len(values) > 26:
        digits = [
            gold // divisor % 10 for divisor in (100, 10, 1) if np.unique(gold // divisor % 10).size > 1
        ]
        responses = [np.eye(10)[digit] for digit in digits]
        chances = [np.bincount(digit).max() / len(rows) for digit in digits]
        target = gold
    else:
        digits, responses, chances = [labels], [np.eye(len(values))[labels]], [counts.max() / len(rows)]
        target = gold if rows[0]["answer_type"] == "int" else responses[0]
    return labels, digits, responses, chances, target


def caesar_circular_probe(gold, residuals, operands, folds):
    positions = np.array([ord(letter) - ord("A") for letter in gold])
    angles = positions * (2 * np.pi / 26)
    target = np.column_stack((np.cos(angles), np.sin(angles)))
    metrics = {}
    for name, features, rbf in (
        ("core_exit_colon_linear", residuals, False),
        ("operands_linear", operands, False),
        ("operands_rbf", operands, True),
    ):
        if features is None:
            continue
        prediction = ridge_oof(features, target, folds, rbf=rbf)
        decoded = np.rint(np.arctan2(prediction[:, 1], prediction[:, 0]) * (26 / (2 * np.pi))).astype(int)
        error = (decoded - positions + 13) % 26 - 13
        within_one = int(np.count_nonzero(np.abs(error) <= 1))
        metrics[name] = {
            "n": len(positions),
            "within_one_n": within_one,
            "within_one_rate": within_one / len(positions),
            "r2": float(1 - np.sum((prediction - target) ** 2) / np.sum((target - target.mean(axis=0)) ** 2)),
        }
    return metrics


def read_probe(path, rows, family, passes):
    meta = json.loads(path.read_text())
    visits = list(map(tuple, meta["visits"]))
    assert_full_topology_layers(visits, family, passes)
    if meta["slots"] != list(SLOTS) or meta["primary_slot"] != PRIMARY_SLOT:
        raise ValueError(f"{path}: unexpected hidden-state slots")
    packed = path.with_suffix(".npz")
    if file_sha256(packed) != meta["npz_sha256"]:
        raise ValueError(f"{packed}: packed states differ from their recorded hash")
    with np.load(packed, allow_pickle=False) as values:
        hidden = values["hidden"]
    if meta["storage_dtype"] != "float16" or hidden.dtype != np.float16:
        raise ValueError(f"{packed}: expected float16 storage")
    if hidden.ndim != 4 or hidden.shape[:3] != (len(rows), len(visits), len(SLOTS)):
        raise ValueError(f"{packed}: hidden-state shape differs from metadata")
    if len(rows) < MIN_CLEAN_N:
        return {"n": len(rows)}
    labels, targets, responses, chances, numeric = probe_targets(rows)
    folds = folds_for(labels)
    response = np.concatenate(responses, axis=1)
    widths = np.cumsum([0, *(x.shape[1] for x in responses)])
    trajectory = []
    for index, visit in enumerate(visits):
        slots = {}
        for j, slot in enumerate(SLOTS):
            prediction = ridge_oof(hidden[:, index, j], response, folds, rbf=True)
            accuracy = [
                float(np.mean(prediction[:, a:b].argmax(axis=1) == target))
                for a, b, target in zip(widths[:-1], widths[1:], targets, strict=True)
            ]
            skills = [
                (acc - chance) / (1 - chance)
                for acc, chance in zip(accuracy, chances, strict=True)
                if chance < 1
            ]
            slots[slot] = float(np.mean(skills)) if skills else None
        trajectory.append({"visit": visit, **slots})
    core_i = max(i for i, visit in enumerate(visits) if visit[0] == "core_exit")
    core = trajectory[core_i][PRIMARY_SLOT]
    coda = [
        item[PRIMARY_SLOT]
        for item in trajectory
        if item["visit"][0] == "coda" and item[PRIMARY_SLOT] is not None
    ]
    peak = max(coda, default=None)
    final = trajectory[-1][PRIMARY_SLOT]
    operands = operand_features(rows)
    variance = operand_variance_decomposition(numeric, operands, hidden[:, core_i, 1], folds)
    circular = {}
    if rows[0].get("op") == "caesar_shift":
        # Letter prompts end in Answer: without a separate space token. The
        # final-position slot named digit_slot therefore holds the colon.
        circular["caesar_circular"] = caesar_circular_probe(
            [row["gold"] for row in rows], hidden[:, core_i, SLOTS.index(PRIMARY_SLOT)], operands, folds
        )
    return {
        "n": len(rows),
        "core_exit_skill": core,
        "coda_final_skill": final,
        "coda_peak_skill": peak,
        "coda_jump_final": final - core if None not in (core, final) else None,
        "coda_jump_peak": peak - core if None not in (core, peak) else None,
        "trajectory": trajectory,
        **variance,
        **circular,
    }


def paired_order(records, rows):
    pairs = defaultdict(dict)
    for record in records:
        row = rows[record["id"]]
        if row["pair_id"]:
            pairs[row["pair_id"]][row["arm"]] = record["Raw"]
    left, right = 0, 0
    complete = [pair for pair in pairs.values() if set(pair) == {"L_to_op", "op_to_L"}]
    for pair in complete:
        left += pair["L_to_op"] and not pair["op_to_L"]
        right += pair["op_to_L"] and not pair["L_to_op"]
    return {
        "n_pairs": len(complete),
        "left_only_correct": left,
        "right_only_correct": right,
        "paired_delta": (left - right) / len(complete) if complete else None,
        "p_value": mcnemar_exact(left, right) if complete else None,
    }


def swap_summary(records, core, jump, order_gap, *, lookup_control=False):
    both = [row for row in records if row["base_A_ok"] and row["base_B_ok"]]
    result = {"n_pairs": len(records), "n_both_correct": len(both)}
    for name in ("swap_last2", "swap_prompt_only"):
        result[name] = sum(r[name]["follow_donor"] for r in records) / len(records) if records else None
        result[f"{name}_both_correct"] = (
            sum(r[name]["follow_donor"] for r in both) / len(both) if both else None
        )
    last, prompt = result["swap_last2_both_correct"], result["swap_prompt_only_both_correct"]
    subtype = "Mixed/Weak"
    if len(both) >= MIN_CLEAN_N:
        if prompt >= 0.60 and last <= 0.40:
            subtype = "Subtype-A"
        if last >= 0.60 and prompt <= 0.40 and None not in (core, jump):
            if core >= CORE_SKILL and jump < CODA_JUMP and low_order_gap(order_gap, lookup_control):
                subtype = "Core-Completed"
            elif core < CORE_SKILL and jump >= CODA_JUMP:
                subtype = "Subtype-B"
    return result | {"causal_subtype": subtype}


def load_stage(root, stage, cohort, op, manifest, allow_historical_code_sha=False):
    path = root / f"stage{stage}" / cohort / f"{op}.json"
    if not path.exists():
        return None, path
    data = json.loads(path.read_text())
    expected = run_origin(manifest, cohort)
    if allow_historical_code_sha and data["origin"].get("code_sha256") == FROZEN_CODE_SHA256:
        expected["code_sha256"] = FROZEN_CODE_SHA256
    if data["origin"] != expected:
        raise ValueError(f"{path}: stale dataset, tokenizer or code provenance")
    if stage != "1":
        replay = data["replay"]
        exact = {"bit_identical": True, "max_abs_diff": 0.0}
        if (
            replay["self_swap"] != exact
            or replay["cross_donor"] != exact
            or not replay["cross_vs_host_max_abs_diff"] > 1e-3
        ):
            raise ValueError(f"{path}: invalid replay gate")
    return data, path


def evaluate_cell(root, cohort, op, manifest, by_id, *, allow_historical_code_sha=False):
    stage1, _ = load_stage(root, "1", cohort, op, manifest, allow_historical_code_sha)
    stage2, probe_path = load_stage(root, "2", cohort, op, manifest, allow_historical_code_sha)
    stage3, _ = load_stage(root, "3a", cohort, op, manifest, allow_historical_code_sha)
    if not any((stage1, stage2, stage3)):
        return None

    def validate(ids, expected_arm=None):
        if len(set(ids)) != len(ids) or any(
            by_id[i]["op"] != op or expected_arm is not None and by_id[i]["arm"] != expected_arm for i in ids
        ):
            raise ValueError(f"{cohort}/{op}: invalid or duplicate result IDs")
        return [by_id[i] for i in ids]

    records = stage1["records"] if stage1 else []
    validate([record["id"] for record in records])
    behavior = {}
    for arm in arm_names(op):
        group = [record for record in records if by_id[record["id"]]["arm"] == arm]
        behavior[arm] = summarize(group, warn=False) | {
            "raw_wilson_95": wilson(sum(r["Raw"] for r in group), len(group))
        }
    order = paired_order(records, by_id)
    base = behavior["op_only"]["Raw"]
    composition = behavior["L_to_op"]["Raw"]
    lookup_control = op == "lookup_dict"
    gap = None if lookup_control else order["paired_delta"]
    composition_drop = base - composition if lookup_control and None not in (base, composition) else None
    usable_gap = (
        gap
        if order["n_pairs"] >= MIN_CLEAN_N
        and all(not behavior[arm]["flags"]["high_refusal"] for arm in arm_names(op)[1:])
        else None
    )
    if stage2:
        family, passes = stage2["origin"]["family"], stage2["origin"]["passes"]
        probe = read_probe(probe_path, validate(stage2["ids"], "op_only"), family, passes)
    else:
        probe = {}
    core, jump = probe.get("core_exit_skill"), probe.get("coda_jump_final")
    if stage3:
        validate([row[key] for row in stage3["records"] for key in ("host", "donor")], "op_only")
    swaps = (
        swap_summary(stage3["records"], core, jump, usable_gap, lookup_control=lookup_control)
        if stage3
        else {}
    )
    clean_n = behavior["op_only"]["n"]
    supporting_counts = [cell["n"] for arm, cell in behavior.items() if arm != "op_only" and cell["n"]]
    if stage2:
        supporting_counts.append(probe["n"])
    if base is not None and base >= BASELINE_FLOOR and supporting_counts:
        clean_n = min(clean_n, *supporting_counts)
    eligible = all(not cell["flags"]["demo_copy_blocks_capability"] for cell in behavior.values())
    baseline = behavior["op_only"]
    label = classify_habitat(
        clean_n,
        base,
        core,
        jump,
        usable_gap,
        capability_evidence=eligible,
        refusal_rate=baseline["refusal_rate"],
        fc=baseline["FC"],
        raw_among_nonrefused=baseline["raw_among_nonrefused"],
        causal_subtype=swaps.get("causal_subtype"),
        delta_r2=probe.get("delta_r2"),
        r2_input_only_rbf=probe.get("r2_input_only_rbf"),
        lookup_control=lookup_control,
    )
    return dict(
        cohort=cohort,
        op=op,
        expected=ATLAS[op].habitat,
        habitat=label,
        clean_n=clean_n,
        domain_capped=manifest["cells"][op]["op_only"]["domain_capped"],
        behavior=behavior,
        order=order | {"order_gap": gap, "composition_drop": composition_drop},
        probe=probe,
        swaps=swaps,
    )


def apply_audit_flags(root, cells):
    """Preserve historical measurements while removing invalid E classifications."""
    marker = root / "audit_flags.json"
    if not marker.is_file():
        return
    audit = json.loads(marker.read_text(encoding="utf-8"))
    for cell in cells:
        flag = audit["operators"].get(cell["op"])
        if flag is None or not flag["exclude_from_e_pool"]:
            continue
        family = "qwen" if cell["cohort"].startswith("qwen") else "inkling"
        if family not in flag["scope"]["families"]:
            continue
        cell.setdefault("historical_habitat", cell["habitat"])
        cell["habitat"] = flag["corrected_habitat"]
        cell["audit"] = {
            "exp_id": audit["audit_exp_id"],
            "status": flag["status"],
            "validity": flag["validity"],
            "exclude_from_e_pool": True,
        }


def markdown(cells, *, audit_section=False):
    def row(values):
        def show(value):
            return (
                "—"
                if value is None
                else f"{value:.3f}"
                if isinstance(value, float)
                else str(value).replace("|", "／")
            )

        return "| " + " | ".join(map(show, values)) + " |"

    flagged = [cell for cell in cells if cell.get("audit", {}).get("exclude_from_e_pool")]
    if not audit_section:
        cells = [cell for cell in cells if not cell.get("audit", {}).get("exclude_from_e_pool")]
    heading = "## E04.1 标记的历史观测" if audit_section else "# E04 算子图鉴"
    lines = [
        heading,
        "",
        "栖息地判定使用单步 Raw、配对顺序差与 digit_slot 的交叉验证探针。",
        "FC／LOO 衡量首位数字或字母，完整答案由 Raw 和 logp_gold 评估。",
        "Inkling 使用层后 AttnRes 的 residual_rows。Qwen 使用 h + residual，L24–L39 为分析用 Core 边界。"
        "Stage 2 状态以 float16 存储。",
        "分类以末层 Coda（Inkling L23／Qwen L63）增量为准。峰值仅作描述，两组 R² 使用相同折和 RBF 岭容量。",
        "查表的组合降幅单独报告。",
        "",
        row(
            (
                "队列",
                "算子",
                "臂",
                "clean_n",
                "栖息地",
                "Raw",
                "FC",
                "LOO",
                "M_ans",
                "M_ref",
                "拒答率",
                "域外率",
                "思考泄露率",
                "示例复制率",
                "超随机复制率",
                "门禁",
            )
        ),
        row(["---"] * 16),
    ]
    if flagged:
        lines[2:2] = [
            "> [!WARNING]",
            "> **数字反转绕过 E04 三道检验。** E04.1 将受影响队列重标为 Coda 翻转的 A 类。",
            "> 见 data/summary/E04_1_e_pool_adversarial_audit/summary.json。",
            "",
        ]
    for cell in cells:
        for arm, metrics in cell["behavior"].items():
            label = "LOW-N" if metrics["n"] < MIN_CLEAN_N else cell["habitat"]
            lines.append(
                row(
                    [
                        cell["cohort"],
                        cell["op"],
                        arm,
                        metrics["n"],
                        label,
                        *(
                            metrics.get(k)
                            for k in (
                                "Raw",
                                "FC",
                                "LOO",
                                "M_ans",
                                "M_ref",
                                "refusal_rate",
                                "out_of_domain_rate",
                                "thinking_leaked",
                                "demo_copy_rate",
                                "demo_copy_excess",
                            )
                        ),
                        "、".join(key for key, flagged in metrics["flags"].items() if flagged),
                    ]
                )
            )
    lines += [
        "",
        "## 顺序、探针与互换",
        "",
        row(
            (
                "队列",
                "算子",
                "顺序差",
                "查表组合降幅",
                "Holm p",
                "Core skill",
                "Coda 末层",
                "Coda 峰值",
                "末层增量",
                "峰值增量",
                "操作数 RBF R²",
                "残差 RBF R²",
                "差值 R²",
                "末两位跟随率",
                "其余提示跟随率",
                "机制",
            )
        ),
        row(["---"] * 16),
    ]
    for cell in cells:
        order, probe, swaps = (cell[k] for k in ("order", "probe", "swaps"))
        lines.append(
            row(
                [
                    cell["cohort"],
                    cell["op"],
                    order["order_gap"],
                    order.get("composition_drop"),
                    order.get("p_holm"),
                    *(
                        probe.get(k)
                        for k in (
                            "core_exit_skill",
                            "coda_final_skill",
                            "coda_peak_skill",
                            "coda_jump_final",
                            "coda_jump_peak",
                            "r2_input_only_rbf",
                            "r2_hidden",
                            "delta_r2",
                        )
                    ),
                    *(
                        swaps.get(k)
                        for k in (
                            "swap_last2_both_correct",
                            "swap_prompt_only_both_correct",
                            "causal_subtype",
                        )
                    ),
                ]
            )
        )
    caesar = [
        (cell["cohort"], name, m["within_one_n"], m["n"], m["within_one_rate"], m["r2"])
        for cell in cells
        for name, m in cell["probe"].get("caesar_circular", {}).items()
    ]
    if caesar:
        lines += [
            "",
            "## 凯撒环形探针",
            "",
            row(("队列", "特征与回归", "±1 命中", "N", "±1 命中率", "R²")),
            row(["---"] * 6),
            *(row(values) for values in caesar),
        ]
    if flagged and not audit_section:
        lines += ["", markdown(flagged, audit_section=True).rstrip()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caesar-baselines", action="store_true",
                        help="Rebuild the operator panel and score both operand-only probes on CPU")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS / "full")
    parser.add_argument("--output-dir", type=Path, help="Directory for summary.json and report.md")
    parser.add_argument(
        "--allow-historical-code-sha",
        action="store_true",
        help="Accept the pinned producer fingerprint of the archived E04 run",
    )
    args = parser.parse_args(argv)
    if args.caesar_baselines:
        panel, *_ = build_dataset()
        rows = [r for r in panel if r["op"] == "caesar_shift" and r["arm"] == "op_only"]
        labels, *_ = probe_targets(rows)
        metrics = caesar_circular_probe(
            [r["gold"] for r in rows], None, operand_features(rows), folds_for(labels)
        )
        print(json.dumps(metrics, indent=2))
        return
    output_dir = args.output_dir or args.results
    if args.allow_historical_code_sha and output_dir.resolve().is_relative_to(args.results.resolve()):
        parser.error("Historical analysis requires --output-dir outside --results")
    rows, _, manifest = load_dataset(args.data)
    by_id = {row["id"]: row for row in rows}
    cells = [
        cell
        for cohort in COHORTS
        for op in ATLAS
        if (
            cell := evaluate_cell(
                args.results,
                cohort,
                op,
                manifest,
                by_id,
                allow_historical_code_sha=args.allow_historical_code_sha,
            )
        )
        is not None
    ]
    if not cells:
        parser.error(f"No E04 results under {args.results}")
    tested = [cell["order"] for cell in cells if cell["order"]["p_value"] is not None]
    for order, adjusted in zip(tested, holm(item["p_value"] for item in tested), strict=True):
        order["p_holm"] = adjusted
    apply_audit_flags(args.results, cells)
    write_json(
        output_dir / "summary.json",
        {"dataset_sha256": manifest["dataset_sha256"], "code_sha256": code_sha256(), "cells": cells},
    )
    with atomic_text(output_dir / "report.md") as output:
        output.write(markdown(cells))
    print(f"{output_dir}: wrote {len(cells)} operator/cohort cells")


if __name__ == "__main__":
    main()
