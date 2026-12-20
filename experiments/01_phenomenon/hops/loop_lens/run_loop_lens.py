"""Run eager single-request SGLang Loop-Lens on a frozen E02 data selection."""

import argparse
from array import array
from contextlib import contextmanager, nullcontext
from functools import partial
import inspect
import json
import math
import os
from pathlib import Path
import sys
from types import MethodType
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = "experiments.01_phenomenon.hops.loop_lens"

from core.engine import (
    ARTIFACT_ROOT,
    COHORTS as CORE_COHORTS,
    INKLING_VOCAB_END,
    assert_inkling_softcap,
    assert_uncached_engine,
    assert_zero_replay_equiv,
    mask_inkling_logits,
    model_spec,
    uncached_sglang_args,
)
from core.prompt import decode
from core.score import choice_token_ids, refusal_token_ids, score_logits

from . import prepare_big50_clean as data

io = data.io
RESULTS = ARTIFACT_ROOT / "results/E02_nhop_pointer_chase"
COHORTS = {name: CORE_COHORTS[name] for name in ("varloop_p10", "inkling_mini_p3", "qwen38_t1")}
SCHEMA = "e02-loop-lens-45deg-results-v1"
CODA_LAYERS = tuple(range(18, 24))
QWEN_LAYERS = tuple(range(7, 64, 8))
EARLY_REPLAY = (1, 3, 5)
STARTUP_STRATA = ((1, data.ARMS[0]), (3, data.ARMS[1]), (5, data.ARMS[0]), (6, data.ARMS[1]))
BOOL_METRICS = ("Raw_top1", "FC", "refused")
FLOAT_METRICS = ("M_ans", "M_ref", "entropy")


def output_directory(cohort, smoke, results=RESULTS):
    return results / ("smoke" if smoke else "full") / "loop_lens_45deg" / cohort


def readout_keys(cohort):
    model, passes = COHORTS[cohort]
    if model == "qwen38":
        return (*(("layer", None, layer) for layer in QWEN_LAYERS), ("terminal", None, None))
    coda_times = (3, 10) if model == "varloop" else (3,)
    return (
        *((kind, t, None) for t in range(passes + 1) for kind in ("coda_exit", "direct")),
        *(("coda_layer", t, layer) for t in coda_times for layer in CODA_LAYERS),
    )


def terminal_key(cohort):
    model, passes = COHORTS[cohort]
    return ("terminal", None, None) if model == "qwen38" else ("coda_exit", passes, None)


def select_rows(rows, smoke):
    return [row for row in rows if not smoke or row["index"] < 2]


def startup_rows(rows):
    by_stratum = {(row["hop"], row["arm"]): row for row in rows if row["index"] == 0}
    return [by_stratum[key] for key in STARTUP_STRATA]


def make_plan(cohort, smoke, manifest):
    model, passes = COHORTS[cohort]
    return {
        "schema": SCHEMA,
        "cohort": cohort,
        "smoke": smoke,
        "model": model,
        "passes": passes,
        "dataset_sha256": manifest["dataset_sha256"],
        "data_code_sha256": manifest["code_sha256"],
        "tokenizer_sha256": manifest["tokenizer_sha256"][model],
        "runner_code_sha256": data.code_sha256(Path(__file__).resolve()),
        "checkpoint": str(model_spec(model).path),
        "readouts": [list(key) for key in readout_keys(cohort)],
    }


def audited_prompts(rows, plan, manifest):
    model = plan["model"]
    tokenizer, meta = io.tokenizer_source(model, offline=True)
    audit = manifest["tokenizer_audit"][model]
    if meta["sha256"] != plan["tokenizer_sha256"]:
        raise ValueError(f"{model}: current tokenizer differs from the frozen tokenizer")
    choices = choice_token_ids(tokenizer, data.LABELS)
    if choices != audit["choice_token_ids"]:
        raise ValueError(f"{model}: choice tokens differ from the frozen audit")
    prompts = {}
    for row in rows:
        prompt = data.encode_row(row, tokenizer, audit["family"])
        if io.token_ids_sha256(prompt.ids) != audit["prompt_ids_sha256"][row["id"]]:
            raise ValueError(f"{row['id']}: prompt token IDs differ from the frozen audit")
        prompts[row["id"]] = prompt.ids
    return tokenizer, choices, prompts


def checked_logits(logits, inkling):
    logits = np.asarray(logits)
    if logits.ndim != 1 or not logits.size:
        raise ValueError("Expected one vocabulary vector")
    if inkling:
        if (
            not np.isfinite(logits[:INKLING_VOCAB_END]).all()
            or np.isnan(logits[INKLING_VOCAB_END:]).any()
            or np.isposinf(logits[INKLING_VOCAB_END:]).any()
        ):
            raise ValueError("Nonfinite Inkling logits outside the padding mask")
        return mask_inkling_logits(logits)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite Qwen logits")
    return logits


def score_readout(logits, tokenizer, choices, refusal_ids, gold, *, inkling):
    logits = checked_logits(logits, inkling)
    active = logits[:INKLING_VOCAB_END] if inkling else logits
    if not refusal_ids or any(i >= len(active) for i in refusal_ids):
        raise ValueError("Missing refusal probes in the active vocabulary")
    scores = score_logits(logits, choices, gold, refusal_ids)
    top1 = int(active.argmax())
    owners = {i: label for label, ids in choices.items() for i in ids}
    shifted = active.astype(np.float64) - float(active[top1])
    weights = np.exp(shifted)
    normalizer = weights.sum()
    entropy = max(0.0, float(np.log(normalizer) - (weights * shifted).sum() / normalizer))
    return {
        **scores,
        "Raw_top1": bool(owners.get(top1) == gold and int(np.count_nonzero(shifted == 0)) == 1),
        "refused": bool(top1 not in owners),
        "top1_token_id": top1,
        "top1_text": decode(tokenizer, [top1]),
        "entropy": entropy,
    }


from core.native import PrefillEngine, inkling_route_workaround


def prompt_hashes(plan, manifest):
    return manifest["tokenizer_audit"][plan["model"]]["prompt_ids_sha256"]


def startup_checks(cohort):
    return (
        "instrumented_terminal_vs_native",
        "native_run1_vs_native_run2",
        "captured_terminal_vs_instrumented",
        *(f"coda_exit_t{t}_vs_native" for t in (EARLY_REPLAY if cohort == "varloop_p10" else ())),
    )


def startup_gate(engine, rows, prompts, plan, manifest):
    cohort = plan["cohort"]
    inkling = plan["model"] != "qwen38"

    def compare(actual, expected):
        return assert_zero_replay_equiv(checked_logits(actual, inkling), checked_logits(expected, inkling))

    items = []
    for row in startup_rows(rows):
        item_id = row["id"]
        ids = prompts[item_id]
        readouts, terminal = engine.forward(ids)
        if set(readouts) != set(readout_keys(cohort)):
            raise ValueError(f"{item_id}: startup readout set differs")
        _, native_1 = engine.forward(ids, probe=False)
        _, native_2 = engine.forward(ids, probe=False)
        checks = {
            "instrumented_terminal_vs_native": compare(terminal, native_1),
            "native_run1_vs_native_run2": compare(native_1, native_2),
            "captured_terminal_vs_instrumented": compare(readouts[terminal_key(cohort)], terminal),
        }
        if cohort == "qwen38_t1":
            compare(readouts["layer", None, QWEN_LAYERS[-1]], native_1)
        if cohort == "varloop_p10":
            for t in EARLY_REPLAY:
                _, native_t = engine.forward(ids, probe=False, native_passes=t)
                checks[f"coda_exit_t{t}_vs_native"] = compare(readouts["coda_exit", t, None], native_t)
        items.append(
            {
                "id": item_id,
                "hop": row["hop"],
                "arm": row["arm"],
                "prompt_ids_sha256": prompt_hashes(plan, manifest)[item_id],
                "checks": checks,
            }
        )
    return {"plan": plan, "items": items}


def validate_startup(gate, rows, plan, manifest):
    selected = startup_rows(rows)
    expected_checks = set(startup_checks(plan["cohort"]))
    if gate["plan"] != plan or len(gate["items"]) != len(selected):
        raise ValueError("Startup gate provenance or coverage differs")
    for proof, row in zip(gate["items"], selected, strict=True):
        if (
            any(proof[k] != row[k] for k in ("id", "hop", "arm"))
            or proof["prompt_ids_sha256"] != prompt_hashes(plan, manifest)[row["id"]]
            or set(proof["checks"]) != expected_checks
        ):
            raise ValueError(f"{row['id']}: startup proof does not match the expected checks")
        for check, outcome in proof["checks"].items():
            delta = outcome["max_abs_diff"]
            if type(delta) not in (int, float) or delta != 0.0 or outcome["bit_identical"] is not True:
                raise ValueError(f"{row['id']}/{check}: startup replay was not bit-identical")


def validate_record(record, row, plan, manifest):
    gold = row["gold"]
    if (
        any(record[k] != row[k] for k in ("id", "base_id", "hop", "arm"))
        or record["choice_gold"] != gold
        or record["cohort"] != plan["cohort"]
        or record["prompt_ids_sha256"] != prompt_hashes(plan, manifest)[row["id"]]
    ):
        raise ValueError(f"{row['id']}: prediction provenance differs")
    readouts = record["readouts"]
    if [[m[k] for k in ("kind", "t", "layer")] for m in readouts] != plan["readouts"]:
        raise ValueError(f"{row['id']}: prediction readouts differ")
    choices = manifest["tokenizer_audit"][plan["model"]]["choice_token_ids"]
    owners = {i: label for label, ids in choices.items() for i in ids}
    for metrics in readouts:
        scores = metrics["choice_scores"]
        if (
            tuple(scores) != tuple(data.LABELS)
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in scores.values())
            or any(type(metrics[k]) is not bool for k in BOOL_METRICS)
            or any(
                type(metrics[k]) not in (int, float) or not math.isfinite(metrics[k]) for k in FLOAT_METRICS
            )
            or type(metrics["top1_token_id"]) is not int
            or metrics["top1_token_id"] < 0
            or not isinstance(metrics["top1_text"], str)
            or metrics["entropy"] < 0
        ):
            raise ValueError(f"{row['id']}: invalid prediction metrics")
        winner = max(scores, key=scores.get)
        top_choice = owners.get(metrics["top1_token_id"])
        if (
            metrics["forced_choice"] != winner
            or metrics["FC"] != (winner == gold)
            or metrics["M_ans"] != scores[gold] - max(v for k, v in scores.items() if k != gold)
            or metrics["refused"] != (top_choice is None)
            or (metrics["Raw_top1"] and top_choice != gold)
        ):
            raise ValueError(f"{row['id']}: inconsistent prediction metrics")


def read_predictions(stream, rows, plan, manifest, *, repair_tail=False):
    """Require the committed records to be a prefix of the immutable run plan."""
    stream.seek(0)
    records = []
    while line := stream.readline():
        if not line.endswith(b"\n"):
            if repair_tail:
                stream.truncate(stream.tell() - len(line))
                stream.flush()
                os.fsync(stream.fileno())
                break
            raise ValueError("Incomplete prediction record")
        if len(records) >= len(rows):
            raise ValueError("Unexpected additional prediction records")
        record = json.loads(line)
        validate_record(record, rows[len(records)], plan, manifest)
        records.append(record)
    return records


def validate_runtime_meta(meta, plan, rows, startup_path):
    if (
        meta["plan"] != plan
        or meta["item_ids"] != [row["id"] for row in rows]
        or meta["startup_equiv_sha256"] != io.file_sha256(startup_path)
    ):
        raise ValueError("Run metadata differs from the frozen selection or startup proof")
    flags = meta["cache_flags"]
    if flags["disable_radix_cache"] is not True or flags["chunked_prefill_size"] not in (-1, None):
        raise ValueError("Run metadata does not verify uncached SGLang execution")


def run(output, rows, plan, manifest, prompts, tokenizer, choices, resume):
    startup_path, meta_path = output / "startup_equiv.json", output / "meta.json"
    predictions_path = output / "predictions.jsonl"
    inkling = plan["model"] != "qwen38"
    refusals = refusal_token_ids(tokenizer, choices)
    with io.lock_directory(output):
        artifacts_exist = any(path.exists() for path in (startup_path, meta_path, predictions_path))
        if artifacts_exist and not resume:
            raise ValueError(f"{output}: existing run artifacts require --resume")
        meta = io.read_json(meta_path) if meta_path.exists() else None
        prior_gate = io.read_json(startup_path) if startup_path.exists() else None
        if prior_gate is not None:
            validate_startup(prior_gate, rows, plan, manifest)
        if meta is not None:
            validate_runtime_meta(meta, plan, rows, startup_path)
        if predictions_path.exists() and (meta is None or prior_gate is None):
            raise ValueError("Prediction log lacks metadata or startup proof")
        completed_hash = None if meta is None else meta.get("predictions_sha256")
        if completed_hash is not None and completed_hash != io.file_sha256(predictions_path):
            raise ValueError("Completed prediction log SHA256 differs")
        done = 0
        if predictions_path.exists():
            with predictions_path.open("r+b") as stream:
                done = len(read_predictions(stream, rows, plan, manifest, repair_tail=completed_hash is None))
        if completed_hash is not None:
            if done != len(rows) or meta["completed_n"] != done:
                raise ValueError("Completed prediction count differs")
            print(f"{output}: {done} verified predictions already complete", flush=True)
            return

        # An interrupted run gets a fresh GPU gate before it can append.
        with inkling_route_workaround(plan["model"]):
            engine = PrefillEngine(
                plan["model"],
                model_spec(plan["model"], plan["checkpoint"]).path,
                plan["passes"],
                data.CONTEXT,
            )
            gate = startup_gate(engine, rows, prompts, plan, manifest)
            validate_startup(gate, rows, plan, manifest)
            if prior_gate is None:
                io.write_json(startup_path, gate)
            elif prior_gate != gate:
                raise ValueError("Resumed startup proof differs")
            runtime_meta = {
                "plan": plan,
                "item_ids": [row["id"] for row in rows],
                "startup_equiv_sha256": io.file_sha256(startup_path),
                "cache_flags": engine.cache_flags,
            }
            if meta is not None and meta != runtime_meta:
                raise ValueError("Resumed runtime metadata differs")
            if meta is None:
                io.write_json(meta_path, runtime_meta)

            keys = readout_keys(plan["cohort"])
            with predictions_path.open("ab") as stream:
                for i, row in enumerate(rows[done:], start=done + 1):
                    readouts, terminal = engine.forward(prompts[row["id"]])
                    checked_logits(terminal, inkling)
                    if set(readouts) != set(keys):
                        raise ValueError(f"{row['id']}: unexpected readout keys")
                    record = {k: row[k] for k in ("id", "base_id", "hop", "arm")}
                    record.update(
                        cohort=plan["cohort"],
                        choice_gold=row["gold"],
                        prompt_ids_sha256=prompt_hashes(plan, manifest)[row["id"]],
                        readouts=[],
                    )
                    for kind, t, layer in keys:
                        metrics = score_readout(
                            readouts[kind, t, layer],
                            tokenizer,
                            choices,
                            refusals,
                            row["gold"],
                            inkling=inkling,
                        )
                        record["readouts"].append({"kind": kind, "t": t, "layer": layer, **metrics})
                    validate_record(record, row, plan, manifest)
                    stream.write(
                        (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                    )
                    stream.flush()
                    os.fsync(stream.fileno())
                    if i == len(rows) or i % 10 == 0:
                        print(f"{plan['cohort']}: {i}/{len(rows)} prompts", flush=True)
        io.write_json(
            meta_path,
            {
                **runtime_meta,
                "completed_n": len(rows),
                "predictions_sha256": io.file_sha256(predictions_path),
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Verify audited prompt IDs on CPU, without writing results"
    )
    parser.add_argument("--data", type=Path, default=data.DATA_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows, manifest = data.load_dataset(args.data)
    rows = select_rows(rows, args.smoke)
    plan = make_plan(args.cohort, args.smoke, manifest)
    tokenizer, choices, prompts = audited_prompts(rows, plan, manifest)
    output = args.output or output_directory(args.cohort, args.smoke)
    if args.dry_run:
        print(f"{args.cohort}: verified {len(prompts)} prompts, {len(plan['readouts'])} readouts each")
        print(f"dataset_sha256={plan['dataset_sha256']} tokenizer_sha256={plan['tokenizer_sha256']}")
        print(f"output={output}")
        return
    run(output, rows, plan, manifest, prompts, tokenizer, choices, args.resume)


if __name__ == "__main__":
    main()
