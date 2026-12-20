"""Run E03 ladder and order-wall behavior with eight-token greedy answers."""

import argparse
from functools import lru_cache
from importlib import import_module
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "experiments.01_phenomenon.order"

import numpy as np

from core.engine import COHORTS, assert_zero_replay_equiv, run_isolated
from core.prompt import SPACE_TOKEN, assert_startup_audit, decode, encode, valid_first_token
from core.score import leave_one_out, refusal_token_ids, score_logits, score_text, summarize, wilson
from .prepare import DATA_DIR, answer_domain, cell, groups_for, load_dataset, treatments
from .render import MAX_TOKENS, demo_group
from .runtime import (
    add_run_options,
    audited_prompt,
    output_root,
    print_plan,
    read_json,
    run_origin,
    set_environment,
    startup_rows,
    validate_startup,
    verify_backend,
    verify_tokenizer_audit,
)
from .shared import HERE, gpu_module, io

PANELS = ("ladder", "order")
BATCH_SIZE = 24
SMOKE_N = 6


def make_backend(origin):
    return gpu_module().make_backend(origin)


@lru_cache(maxsize=16)
def first_digit_mapping(tokenizer, answer_max):
    mapping = {digit: set() for digit in sorted({str(x)[0] for x in range(answer_max + 1)})}
    owners = {}
    for x in range(answer_max + 1):
        numeral = str(x)
        for form in (numeral, " " + numeral):
            ids = encode(tokenizer, form)
            if ids and ids[0] == SPACE_TOKEN:
                ids = ids[1:]
            if not ids or not decode(tokenizer, ids[:1]).lstrip().startswith(numeral[0]):
                raise ValueError(f"Invalid first-digit encoding for {form!r}")
            if owners.setdefault(ids[0], numeral[0]) != numeral[0]:
                raise ValueError("Answer first-token collision")
            mapping[numeral[0]].add(ids[0])
    mapping = {digit: sorted(ids) for digit, ids in mapping.items()}
    return mapping, refusal_token_ids(tokenizer, mapping)


def sample_batch(backend, prompts):
    for prompt, ids in zip(prompts, backend.generate([p.ids for p in prompts]), strict=True):
        yield ids, backend.continuation_logits(prompt.ids)


def score_item(row, prompt, generated, logits, backend, demos, origin):
    visible = generated[:-1] if generated and generated[-1] in backend.stop_ids else generated
    text = decode(backend.tokenizer, visible)
    raw = score_text(
        text,
        row["gold"],
        "int",
        domain=answer_domain(row),
        demo_answers={demo["gold"] for demo in demo_group(row, demos)},
    )
    mapping, refusals = first_digit_mapping(backend.tokenizer, row["answer_max"])
    choice_gold = str(row["gold"])[0]
    metrics = score_logits(logits, mapping, choice_gold, refusals)
    logp_gold = 0.0
    for i, token in enumerate(prompt.gold_ids):
        native = backend.continuation_logits(prompt.ids + list(prompt.gold_ids[:i])) if i else logits
        full = np.asarray(native, dtype=np.float64)
        logp_gold += float(full[token] - np.logaddexp.reduce(full))
    return {
        **row,
        **raw,
        **metrics,
        "choice_gold": choice_gold,
        "logp_gold": logp_gold,
        "generated_text": text,
        "generated_token_ids": list(generated),
        "prompt_tokens": len(prompt.ids),
        "origin": origin,
        "cohort": origin["cohort"],
    }


def evaluate_batch(rows, demos, backend, audit, origin):
    if not rows:
        return []
    prompts = [audited_prompt(row, demos, backend, audit) for row in rows]
    samples = list(sample_batch(backend, prompts))
    return [
        score_item(row, prompt, ids, logits, backend, demos, origin)
        for row, prompt, (ids, logits) in zip(rows, prompts, samples, strict=True)
    ]


def audit_startup(rows, demos, backend, audit, origin, directory, cache_flags):
    prompts = [audited_prompt(row, demos, backend, audit) for row in rows]
    samples = list(sample_batch(backend, prompts))
    tokens, mismatches, records = [], [], []
    for row, prompt, (ids, logits) in zip(rows, prompts, samples, strict=True):
        tokens.append(decode(backend.tokenizer, ids[:1]))
        if not ids or ids[0] != int(logits.argmax()):
            mismatches.append(row["id"])
        records.append(score_item(row, prompt, ids, logits, backend, demos, origin))
    # Inkling compares generated prefill logits with a fresh exact prefill. Qwen
    # compares two native full-logit prefills and checks generation argmax above.
    replay = assert_zero_replay_equiv(samples[0][1], backend.continuation_logits(prompts[0].ids))
    hygiene = {
        "first_token_valid_rate": sum(valid_first_token(t, "int") for t in tokens) / len(tokens),
        "n": len(rows),
    }
    metrics = summarize(records, experiment="E03", warn=False)
    startup = dict(
        origin=origin,
        item_ids=[row["id"] for row in rows],
        **hygiene,
        replay=replay,
        argmax_mismatch_ids=mismatches,
        space_token=SPACE_TOKEN,
        cache_flags=cache_flags,
        **{k: metrics[k] for k in ("refusal_rate", "thinking_leaked", "demo_copy_rate", "flags")},
    )
    io.write_json(directory / "startup_tokenizer_hygiene.json", startup)
    assert_startup_audit(tokens, ["int"] * len(rows))
    validate_startup(startup, origin, rows)
    return {row["id"]: row for row in records}


def finalize(records, directory):
    leave_one_out(records, bucket=lambda row: (row["cohort"], cell(row)))
    cells = {}
    for key, rows in groups_for(records).items():
        cells[key] = summarize(rows, experiment="E03", warn=False) | {
            "raw_wilson_95": wilson(sum(row["Raw"] for row in rows), len(rows))
        }
    io.write_json(directory / "metrics.json", cells)


def main(argv=None, *, backend_factory=make_backend):
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser, DATA_DIR)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=list(COHORTS))
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    args = parser.parse_args(argv)
    set_environment()
    cohorts = list(dict.fromkeys(args.cohorts))
    directory = output_root(args)
    if len(cohorts) > 1:
        forward = ["--data-dir", str(args.data_dir), "--output-dir", str(directory), "--panels", *args.panels]
        forward += [
            flag for flag in ("--smoke", "--resume", "--dry-run") if getattr(args, flag[2:].replace("-", "_"))
        ]
        run_isolated(HERE / "run_eval.py", cohorts, forward)
        return

    (cohort,) = cohorts
    base, demos, manifest, manifest_sha = load_dataset(args.data_dir)
    rows = list(treatments(base))
    verify_tokenizer_audit(manifest, rows)
    selected = [
        row for row in rows if row["panel"] in args.panels and (not args.smoke or row["index"] < SMOKE_N)
    ]
    directory = directory / "eval" / cohort
    if args.dry_run:
        print_plan("eval", cohorts, selected, manifest, directory)
        return
    origin = run_origin(manifest, manifest_sha, cohort, smoke=args.smoke, stage="eval")
    audit = manifest["tokenizer_audit"][origin["model"]]
    groups, startup = groups_for(demos), startup_rows(base)
    startup_path = directory / "startup_tokenizer_hygiene.json"
    with io.lock_directory(directory):
        run = io.Run(directory, origin, selected, BATCH_SIZE, args.resume)
        pending = run.pending()
        if len(pending) != len(run.batches) or run.path.is_file():
            validate_startup(read_json(startup_path), origin, startup)
        if pending:
            backend = backend_factory(origin)
            flags = verify_backend(backend, origin)
            audited = audit_startup(startup, groups, backend, audit, origin, directory, flags)
            for path, batch in pending:
                fresh = [row for row in batch if row["id"] not in audited]
                records = {row["id"]: row for row in evaluate_batch(fresh, groups, backend, audit, origin)}
                run.save(
                    path,
                    batch,
                    [audited[row["id"]] if row["id"] in audited else records[row["id"]] for row in batch],
                )
        if not run.path.is_file():
            run.finish(lambda records: finalize(records, directory))
    print(run.path)


if __name__ == "__main__":
    main()
