"""Run E02 with a stratified, fail-closed startup audit and resumable batches."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "experiments.01_phenomenon.hops"

from core.engine import COHORTS, assert_zero_replay_equiv, model_spec, run_isolated
from core.prompt import ANSWER_CUE_NO_SPACE, SWA_LIMIT, decode, encode
from core.score import (
    REFUSAL_LIMIT,
    REFUSAL_TEXT,
    choice_token_ids,
    leave_one_out,
    refusal_token_ids,
    score_logits,
    score_text,
    summarize,
)
from core.support import write_json

from .e02_gpu import make_backend
from .prepare import DATA_DIR, HERE, LABELS, MAX_TOKENS, RESULTS, encode_row, io, load_dataset, stratum

BATCH_SIZE = 32
AUDIT_PER_STRATUM = 2


class Evaluator:
    def __init__(self, backend, demos, origin, tokenizer_audit):
        io.verify_backend(backend, origin)
        self.backend, self.demos, self.origin = backend, demos, origin
        self.fingerprints = tokenizer_audit["prompt_ids_sha256"]
        self.mapping = choice_token_ids(backend.tokenizer, LABELS)
        if self.mapping != tokenizer_audit["choice_token_ids"]:
            raise ValueError("Loaded backend choice tokens differ from the frozen tokenizer audit")
        self.owners = {token: label for label, ids in self.mapping.items() for token in ids}
        self.canonical_tokens = {encode(backend.tokenizer, " " + label)[0] for label in LABELS}
        self.refusal_ids = refusal_token_ids(backend.tokenizer, self.mapping)
        if not self.refusal_ids:
            raise ValueError("No refusal probes in the runtime tokenizer")
        self.selected = sorted(self.owners.keys() | set(self.refusal_ids))

    def score(self, row, *, audit=False, replay=False):
        backend = self.backend
        demos = self.demos[row["panel"], row["hop"]]
        prompt = encode_row(row, demos, backend.tokenizer, backend.family, backend.context)
        if io.token_ids_sha256(prompt.ids) != self.fingerprints[row["id"]]:
            raise ValueError(f"{row['id']}: prompt IDs differ from the frozen tokenizer audit")
        sample = backend.generate(prompt.ids, self.selected)
        ids = sample.token_ids
        if not 0 < len(ids) <= MAX_TOKENS or sample.finish_reason not in {"length", "stop", "eos"}:
            raise RuntimeError(f"{row['id']}: invalid short generation")
        visible = ids[:-1] if ids[-1] in backend.stop_ids else ids
        text = decode(backend.tokenizer, visible)
        gold = row["gold"]
        generation = score_text(
            text, gold, row["answer_type"], domain=LABELS, demo_answers=[demo["gold"] for demo in demos]
        )
        demo_entity_copy = any(
            re.match(r"^\s*" + re.escape(demo["chain"][-1]) + r"(?![\w-])", text, re.I) for demo in demos
        )
        predicted = self.owners.get(ids[0])
        raw_top1 = predicted == gold
        scores = score_logits(sample.logits, self.mapping, gold, self.refusal_ids)
        replay_audit, independent_top = None, None
        if audit:
            independent = backend.continuation_logits(prompt.ids)
            independent_top = int(independent.argmax())
            if replay:
                replay_audit = assert_zero_replay_equiv(independent, backend.continuation_logits(prompt.ids))
        over_1024 = max(0, len(prompt.ids) - SWA_LIMIT)
        return {
            "id": row["id"],
            "base_id": row["base_id"],
            "panel": row["panel"],
            "hop": row["hop"],
            "arm": row["arm"],
            "choice_gold": gold,
            **generation,
            **scores,
            "Raw": generation["Raw"] and raw_top1,
            "Raw_top1": raw_top1,
            "explicit_refusal": bool(REFUSAL_TEXT.match(text)),
            "demo_entity_copy": demo_entity_copy,
            "first_token_id": ids[0],
            "first_token_valid": ids[0] in self.canonical_tokens,
            "independent_top_token_id": independent_top,
            "trace": text,
            "generated_token_ids": ids,
            "finish_reason": sample.finish_reason,
            "prompt_tokens": len(prompt.ids),
            "allow_swa_overflow": row["allow_swa_overflow"],
            "prompt_over_1024_tokens": over_1024,
            "swa_overflow_tokens": over_1024 if backend.family == "inkling" else 0,
            "origin": self.origin,
        }, replay_audit


def validate_startup(audit, origin, ids):
    if audit["origin"] != origin or audit["item_ids"] != ids:
        raise ValueError("Startup audit provenance or selection differs")
    if audit["refusal_rate"] > REFUSAL_LIMIT:
        raise ValueError(f"Startup high_refusal abort: refusal_rate={audit['refusal_rate']:.3f} > 0.02")
    if audit["argmax_mismatch_ids"]:
        raise ValueError(f"Startup native argmax disagreement: {audit['argmax_mismatch_ids']}")
    if audit["first_token_valid_rate"] < 0.98:
        raise ValueError(f"Startup first_token_valid_rate={audit['first_token_valid_rate']:.3f} < 0.98")
    if audit["replay"] != {"max_abs_diff": 0.0, "bit_identical": True}:
        raise ValueError("Startup replay was not exact")


def startup_audit(evaluator, rows, directory):
    records, replay = {}, None
    for i, row in enumerate(rows):
        record, control = evaluator.score(row, audit=True, replay=i == 0)
        records[row["id"]] = record
        if control is not None:
            replay = control
    grouped = defaultdict(list)
    for record in records.values():
        grouped[stratum(record)].append(record)
    stats = summarize(records.values(), experiment="E02", warn=False)
    audit = {
        "origin": evaluator.origin,
        "item_ids": list(records),
        "answer_cue": ANSWER_CUE_NO_SPACE,
        "n": len(records),
        "first_token_valid_rate": sum(row["first_token_valid"] for row in records.values()) / len(records),
        "argmax_mismatch_ids": [
            row["id"] for row in records.values() if row["first_token_id"] != row["independent_top_token_id"]
        ],
        "by_stratum": {
            "/".join(map(str, key)): {
                "n": len(group),
                "valid_n": sum(row["first_token_valid"] for row in group),
                "refused_n": sum(row["refused"] for row in group),
                "out_of_domain_n": sum(row["out_of_domain"] for row in group),
            }
            for key, group in grouped.items()
        },
        "replay": replay,
        "cache_flags": evaluator.backend.cache_flags,
        **{key: stats[key] for key in ("refusal_rate", "out_of_domain_rate", "demo_copy_rate")},
    }
    write_json(directory / "startup_tokenizer_hygiene.json", audit)
    validate_startup(audit, evaluator.origin, list(records))
    return records


def main(argv=None, backend_factory=make_backend):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=list(COHORTS))
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS)
    for flag in ("dry-run", "smoke", "resume"):
        parser.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args(argv)
    rows, demos, manifest = load_dataset(args.data)
    startup = [r for r in rows if r["index"] < AUDIT_PER_STRATUM]
    selected = startup if args.smoke else rows
    output = args.output / ("smoke" if args.smoke else "full")
    cohorts = list(dict.fromkeys(args.cohorts))
    if args.dry_run:
        print(
            f"{len(selected)} prompts per cohort, {len(startup)} for startup in {output}. "
            f"Cohorts: {', '.join(cohorts)}"
        )
        return
    if len(cohorts) > 1:
        forward = ["--data", str(args.data), "--output", str(args.output)]
        forward += [flag for flag in ("--smoke", "--resume") if getattr(args, flag[2:])]
        run_isolated(HERE / "run_eval.py", cohorts, forward)
        return
    (cohort,) = cohorts
    model, passes = COHORTS[cohort]
    origin = {key: manifest[key] for key in ("schema", "dataset_sha256", "demos_sha256")}
    origin.update(
        cohort=cohort,
        model=model,
        passes=passes,
        family=model_spec(model).family,
        tokenizer_sha256=manifest["tokenizer_sha256"][model],
        code_sha256=io.code_sha256(HERE),
        prepared_code_sha256=manifest["code_sha256"],
        max_new_tokens=MAX_TOKENS,
        smoke=args.smoke,
    )
    directory = output / cohort
    with io.lock_directory(directory):
        run = io.Run(directory, origin, selected, BATCH_SIZE, args.resume)
        pending = run.pending()
        if run.path.exists() or not pending:
            validate_startup(
                io.read_json(directory / "startup_tokenizer_hygiene.json"),
                origin,
                [row["id"] for row in startup],
            )
        if run.path.exists():
            return
        if pending:
            evaluator = Evaluator(backend_factory(origin), demos, origin, manifest["tokenizer_audit"][model])
            audited = startup_audit(evaluator, startup, directory)
            for path, items in pending:
                records = []
                for row in items:
                    record = audited.get(row["id"])
                    if record is None:
                        record, _ = evaluator.score(row)
                    records.append(record)
                run.save(path, items, records)
        run.finish(lambda records: leave_one_out(records, bucket=stratum))
    print(directory / "predictions.jsonl")


if __name__ == "__main__":
    main()
