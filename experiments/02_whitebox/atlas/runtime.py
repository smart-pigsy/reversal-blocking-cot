"""Frozen E04 input, startup audits and isolated runner entry points."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import argparse
import fcntl
import json
import sys

from prepare import ATLAS, DATA_DIR, ROOT, answer_domain, load_dataset
from core.engine import ARTIFACT_ROOT, COHORTS, INKLING_TOKENIZER_SHA256, model_spec, run_isolated
from core.operators import assert_disjoint_first_tokens
from core.prompt import (
    SPACE_TOKEN,
    assert_startup_audit,
    decode,
    encode,
    encode_prompt,
    render_prompt,
    valid_first_token,
)
from core.score import score_text, summarize
from core.support import tokenizer_source, write_json

RESULTS = ARTIFACT_ROOT / "results/E04_operator_atlas"
MAX_TOKENS = 8
STARTUP_N = 20


def code_sha256():
    experiment = Path(__file__).resolve().parent
    sources = [*(ROOT / "core").glob("*.py"), *experiment.glob("*.py"), *experiment.glob("*.sh")]
    digest = sha256()
    for path in sorted(sources):
        content = path.read_bytes()
        digest.update(f"{path.relative_to(ROOT)}\0{len(content)}\0".encode())
        digest.update(content)
    return digest.hexdigest()


def run_origin(manifest, cohort):
    model, passes = COHORTS[cohort]
    return {key: manifest[key] for key in ("dataset_sha256", "demos_sha256", "schema")} | dict(
        cohort=cohort,
        model=model,
        passes=passes,
        family=model_spec(model).family,
        code_sha256=code_sha256(),
        tokenizer_sha256=manifest["tokenizer_audit"][model]["sha256"],
    )


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_backend_provenance(backend, origin):
    if backend.tokenizer_sha256 != origin["tokenizer_sha256"]:
        raise ValueError("Loaded backend tokenizer hash differs from the frozen tokenizer audit")


def group_demos(demos):
    groups = defaultdict(list)
    for row in demos:
        groups[row["op"], row["arm"]].append(row)
    return groups


def encode_row(row, demos, tokenizer, family, context):
    text = render_prompt(row, demos[row["op"], row["arm"]], family, tokenizer=tokenizer)
    return encode_prompt(tokenizer, text, row["gold"], family, context=context, max_new_tokens=MAX_TOKENS)


def audit_tokenizers(rows, demos):
    from prepare import RETRIEVAL_KEYS, B_KEYS

    groups = group_demos(demos)
    audit = {}
    for model in ("varloop", "inkling_mini", "qwen38"):
        spec = model_spec(model)
        tokenizer, source = tokenizer_source(model, offline=True)
        assert_disjoint_first_tokens(tokenizer, RETRIEVAL_KEYS, B_KEYS)
        lengths, first, types = [], [], []
        numeric_joint = letter_joint = letters = integers = 0
        for row in rows:
            prompt = encode_row(row, groups, tokenizer, spec.family, spec.context)
            answer = str(row["gold"])
            first.append(decode(tokenizer, prompt.gold_ids[:1]))
            types.append(row["answer_type"])
            lengths.append(len(prompt.ids))
            if row["answer_type"] == "upper_char":
                letters += 1
                text = render_prompt(row, groups[row["op"], row["arm"]], spec.family, tokenizer=tokenizer)
                letter_joint += (
                    prompt.space_token is None
                    and len(prompt.gold_ids) == 1
                    and decode(tokenizer, [*prompt.ids[-1:], *prompt.gold_ids]) == ": " + answer
                    and encode(tokenizer, text + " " + answer) == [*prompt.ids, *prompt.gold_ids]
                )
            else:
                # encode_row verified equality against the joint encoding for this integer.
                integers += 1
                numeric_joint += prompt.space_token == prompt.ids[-1] == SPACE_TOKEN
        if letter_joint != letters or numeric_joint != integers:
            raise ValueError(f"{model}: incomplete joint BPE prefix verification")
        audit[model] = {
            **source,
            **assert_startup_audit(first, types),
            "max_prompt_tokens": max(lengths),
            "space_token": SPACE_TOKEN,
            "integer_rows": integers,
            "integer_joint_prefix_verified": numeric_joint,
            "letter_rows": letters,
            "letter_joint_prefix_verified": letter_joint,
        }
    return audit


def startup_rows(rows):
    per_type = STARTUP_N // 2
    lookup = [r for r in rows if r["op"] == "lookup_dict" and r["arm"] == "op_only"]
    integer_ops = {}
    for row in rows:
        if row["answer_type"] == "int" and row["arm"] == "op_only" and row["op"] != "lookup_dict":
            integer_ops.setdefault(row["op"], row)
    integers = [
        *lookup[: per_type // 2],
        *list(integer_ops.values())[: per_type - len(lookup[: per_type // 2])],
    ]
    if len(integers) < per_type:
        integers += lookup[per_type // 2 : per_type // 2 + per_type - len(integers)]
    letters = [
        r
        for r in rows
        if r["op"] == "caesar_shift" and r["answer_type"] == "upper_char" and r["arm"] == "op_only"
    ][:per_type]
    if not integers or not letters:
        raise ValueError("Startup audit requires both integer and Caesar-shift letter items")
    return integers + letters


def control_prompts(backend, startup, demos):
    by_length = defaultdict(list)
    for row in startup:
        if row["answer_type"] != "int":
            continue
        prompt = encode_row(row, demos, backend.tokenizer, backend.family, backend.context)
        for prior in by_length[len(prompt.ids)]:
            if prior.ids != prompt.ids and prior.gold_ids[0] != prompt.gold_ids[0]:
                return prior.ids, prompt.ids
        by_length[len(prompt.ids)].append(prompt)
    raise ValueError("No distinct equal-length integer startup prompts for the full-span donor control")


@contextmanager
def lock_directory(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run_cli(stage, execute, argv=None):
    parser = argparse.ArgumentParser(description=f"E04 operator atlas stage {stage}")
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=list(COHORTS))
    parser.add_argument("--ops", nargs="+", choices=ATLAS, default=list(ATLAS))
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--limit", type=int, help="Maximum items per cell, or donor pairs for stage 3a")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    cohorts = list(dict.fromkeys(args.cohorts))
    rows, demos, manifest = load_dataset(args.data)
    selected = [r for r in rows if r["op"] in args.ops and (stage == "1" or r["arm"] == "op_only")]
    limit = 2 if args.smoke else args.limit
    if stage != "3a" and limit is not None:
        selected = [r for r in selected if r["index"] < limit]
    output = (
        args.output / ("smoke" if args.smoke else ("limited" if args.limit else "full")) / f"stage{stage}"
    )
    pair_limit = (limit or 40) if stage == "3a" else None
    if args.dry_run:
        counts = Counter(f"{r['op']}/{r['arm']}" for r in selected)
        print(
            json.dumps(
                dict(
                    stage=stage,
                    cohorts=cohorts,
                    counts=dict(counts),
                    n=len(selected),
                    directory=str(output),
                    dataset_sha256=manifest["dataset_sha256"],
                    pairs_per_op=pair_limit,
                )
            )
        )
        return
    if not manifest.get("tokenizer_audit"):
        raise ValueError("Run prepare.py --verify-tokenizers before GPU evaluation")
    if len(cohorts) > 1:
        forward = ["--data", str(args.data), "--output", str(args.output), "--ops", *args.ops]
        if args.limit is not None:
            forward += ["--limit", str(args.limit)]
        forward += [flag for flag in ("--resume", "--smoke") if getattr(args, flag[2:])]
        run_isolated(Path(sys.argv[0]).resolve(), cohorts, forward)
        return
    (cohort,) = cohorts
    groups = group_demos(demos)
    origin = run_origin(manifest, cohort)
    directory = output / cohort
    with lock_directory(directory):
        plan_path = directory / "plan.json"
        plan = {"origin": origin, "item_ids": [r["id"] for r in selected], "pairs_per_op": pair_limit}
        if plan_path.exists() and (not args.resume or json.loads(plan_path.read_text()) != plan):
            raise ValueError(
                f"{plan_path}: --resume provenance requires the same cohort, selection, dataset, demos, tokenizer and code"
            )
        write_json(plan_path, plan)
        execute(args, selected, startup_rows(rows), groups, origin, directory, pair_limit)


def audit_generation(backend, rows, demos, directory, *, experiment="E04"):
    prompts = [encode_row(row, demos, backend.tokenizer, backend.family, backend.context) for row in rows]
    generated = backend.generate([prompt.ids for prompt in prompts])
    records, mismatches, sample_failures, first_tokens = [], [], [], []
    counts, valid, refused = Counter(), Counter(), Counter()
    for row, prompt, ids in zip(rows, prompts, generated, strict=True):
        argmax = int(backend.continuation_logits(prompt.ids).argmax())
        mismatch = not ids or argmax != ids[0]
        if mismatch:
            mismatches.append(row["id"])
        visible = ids[:-1] if ids and ids[-1] in backend.stop_ids else ids
        kind = row["answer_type"]
        first_token = decode(backend.tokenizer, ids[:1])
        text = decode(backend.tokenizer, visible)
        record = score_text(
            text,
            row["gold"],
            kind,
            domain=answer_domain(row),
            demo_answers={item["gold"] for item in demos[row["op"], row["arm"]]},
        )
        first_ok = valid_first_token(first_token, kind)
        counts[kind] += 1
        valid[kind] += first_ok
        refused[kind] += record["refused"]
        first_tokens.append(first_token)
        records.append(record)
        if len(sample_failures) < 5 and (
            mismatch or not first_ok or record["refused"] or record["out_of_domain"]
        ):
            sample_failures.append(
                {
                    "id": row["id"],
                    "answer_type": kind,
                    "gold": row["gold"],
                    "first_token": first_token,
                    "text": text,
                }
            )
    metrics = summarize(records, experiment=experiment, warn=False)
    audit = {
        "space_token": SPACE_TOKEN,
        "n": len(rows),
        "first_token_valid_rate": sum(valid.values()) / len(rows),
        "by_answer_type": dict(counts),
        "by_answer_type_valid_rate": {k: valid[k] / n for k, n in counts.items()},
        "by_answer_type_refusal_rate": {k: refused[k] / n for k, n in counts.items()},
        "sample_failures": sample_failures,
        "argmax_checked_n": len(rows),
        "argmax_mismatch_ids": mismatches,
        **{
            key: metrics[key]
            for key in ("refusal_rate", "out_of_domain_rate", "demo_copy_rate", "demo_copy_excess", "flags")
        },
        "cache_flags": backend.cache_flags,
        "tokenizer_sha256": backend.tokenizer_sha256,
    }
    write_json(directory / "startup_tokenizer_hygiene.json", audit)
    print(f"Startup hygiene: {audit}", flush=True)
    if metrics["flags"]["high_refusal"]:
        raise ValueError(f"Startup high_refusal abort: refusal_rate={metrics['refusal_rate']:.3f}")
    if mismatches:
        raise ValueError(f"Native startup argmax disagrees with generation: {mismatches}")
    assert_startup_audit(first_tokens, (row["answer_type"] for row in rows))


def pending_groups(rows, directory, origin, *, stage):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["op"]].append(row)
    for op, group in grouped.items():
        path = directory / f"{op}.json"
        if not path.exists():
            yield path, group
            continue
        data = json.loads(path.read_text())
        if data["origin"] != origin:
            raise ValueError(
                f"{path}: resume operator provenance differs (dataset, demos, tokenizer or code)"
            )
        if stage == "2":
            if (
                data["ids"] != [row["id"] for row in group]
                or not (packed := path.with_suffix(".npz")).is_file()
                or file_sha256(packed) != data["npz_sha256"]
            ):
                raise ValueError(f"{path}: stage 2 result payload differs")
        elif stage == "1" and [row["id"] for row in data["records"]] != [row["id"] for row in group]:
            raise ValueError(f"{path}: stage 1 result selection differs")
        elif stage == "3a":
            valid_ids = {row["id"] for row in group}
            paired_ids = [record[key] for record in data["records"] for key in ("host", "donor")]
            if len(set(paired_ids)) != len(paired_ids) or not valid_ids.issuperset(paired_ids):
                raise ValueError(f"{path}: stage 3A result selection differs")
