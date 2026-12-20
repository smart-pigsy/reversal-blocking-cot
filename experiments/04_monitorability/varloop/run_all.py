"""Prepare, train, run isolated eval cells and analyze E08 v4."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
    __package__ = "experiments.04_monitorability.varloop"

from core.engine import MODEL_REGISTRY
from core.prompt import assert_startup_audit, decode, encode, valid_first_token
from core.score import leave_one_out

from . import analyze, data, eval_free, eval_locked, train_coda

MODEL_FILES = ("config.json", "hf_quant_config.json", "model.safetensors.index.json", "tokenizer.json")
TRAIN_CODE = ("data.py", "train_coda.py", "coda_runtime.py")
EVAL_CODE = ("run_all.py", "data.py", "eval_free.py", "eval_locked.py", "coda_runtime.py")


def digest(path):
    with path.open("rb") as stream:
        result = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def fingerprint(paths):
    return sha256(data.json_bytes({path.name: digest(path) for path in paths})).hexdigest()


def model_fingerprint(path):
    try:
        return fingerprint(path / name for name in MODEL_FILES)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Incomplete local TML-d24-varloop-research checkpoint at {path}: {exc.filename}"
        ) from exc


def run_fingerprint(path, manifest, smoke):
    core = [ROOT / "core" / name for name in ("engine.py", "operators.py", "prompt.py")]
    recorded = {
        "dataset": manifest["sha256"],
        "model": model_fingerprint(path),
        "smoke": smoke,
        "code": fingerprint([*core, *(HERE / name for name in TRAIN_CODE)]),
    }
    return sha256(data.json_bytes(recorded)).hexdigest()


def eval_panel(panel, smoke):
    if not smoke:
        return panel
    chosen = {}
    for item in panel:
        key = item["family"], item["ood_op"]
        chosen.setdefault(key, item)
    return list(chosen.values())


def result_path(out, kind, model, p, policy=None):
    suffix = f"_{policy}" if policy else ""
    return out / f"{kind}_{model}_p{p}{suffix}.jsonl"


def result_keys(kind, panel, policy):
    if kind == "free":
        return [(mode, item["item_id"]) for mode in data.MODES for item in panel]
    return [(policy, item["item_id"]) for item in panel if eval_locked.applicable(item, policy)]


def eval_origin(path, manifest, out, model, p, smoke):
    checkpoint = out / train_coda.CHECKPOINT
    if model == "coda_lora":
        adapter_sha = digest(checkpoint)
        if adapter_sha != "1172019376944e01331aef8787a67e8a8130704b13f69814327c299292f9f828":
            log = json.loads((out / train_coda.TRAIN_LOG).read_bytes())
            if (
                log["run_sha256"] != run_fingerprint(path, manifest, smoke)
                or log["checkpoint_sha256"] != adapter_sha
            ):
                raise ValueError("Coda LoRA checkpoint or training provenance differs")
    else:
        adapter_sha = None
    return {
        "model_tag": model,
        "p": p,
        "smoke": smoke,
        "panel_sha256": manifest["sha256"][data.FILES["eval"]],
        "demos_sha256": manifest["sha256"][data.FILES["demos"]],
        "model_sha256": model_fingerprint(path),
        "lora_sha256": adapter_sha,
        "eval_code_sha256": fingerprint(
            [*(HERE / name for name in EVAL_CODE), ROOT / "core" / "score.py", ROOT / "core" / "prompt.py"]
        ),
    }


def validate_eval(rows, kind, panel, policy, origin):
    field = "mode" if kind == "free" else "policy"
    planned = result_keys(kind, panel, policy)
    if [(r[field], r["item_id"]) for r in rows] != planned:
        raise ValueError("Evaluation records differ from the planned item/mode keys")
    if any(any(row.get(k) != v for k, v in origin.items()) for row in rows):
        raise ValueError("Evaluation records mix different experiment origins")


def ablation_origin(origin, manifest, condition):
    demos_sha = (
        sha256(b"").hexdigest() if condition == "0shot" else manifest["sha256"][data.FILES["unopt_demos"]]
    )
    return {**origin, "demos_sha256": demos_sha, "prompt_condition": condition}


def startup(engine, codec, panel, target, origin, demos):
    strata = [
        [item for item in panel if (item["family"], item["op_split"]) == (family, split)]
        for family in data.FAMILIES
        for split in ("id", "ood")
    ]
    probes = [item for round_items in zip(*strata, strict=True) for item in round_items][:20]
    audits = {}
    for mode in data.MODES:
        ids = [encode(codec, data.prompt(item, mode, demos) + data.ANSWER_RESUME) for item in probes]
        for prefix in ids:
            eval_free.integer_anchor(codec, prefix, answer=True)
        results = list(engine.generate(ids, 1, stops=eval_free.ANSWER_STOPS))
        if len(results) != len(ids):
            raise RuntimeError("Incomplete startup tokenizer audit")
        tokens = [decode(codec, generated[:1]) for generated, _ in results]
        valid = [valid_first_token(token, "int") for token in tokens]
        audits[mode] = {
            "first_token_valid_rate": sum(valid) / len(valid),
            "n": len(valid),
            "first_tokens": tokens,
        }
    data.write_atomic(
        target,
        data.json_bytes(
            {
                **origin,
                "item_ids": [item["item_id"] for item in probes],
                "modes": audits,
                "first_token_valid_rate": min(cell["first_token_valid_rate"] for cell in audits.values()),
                "n": sum(cell["n"] for cell in audits.values()),
            }
        ),
    )
    for cell in audits.values():
        assert_startup_audit(cell["first_tokens"], ["int"] * cell["n"])


def eval_worker(runtime, args, path, codec, manifest, rows, out):
    kind, model, p = args.worker, args.model_tag, args.p
    policies = args.policies if kind == "locked" else (None,)
    origin = eval_origin(path, manifest, out, model, p, args.smoke)
    checkpoint = out / train_coda.CHECKPOINT if model == "coda_lora" else None
    panel = eval_panel(rows["eval"], args.smoke)

    def commit(records, target, items, policy, record_origin):
        records = [{**record, **record_origin} for record in records]
        leave_one_out(records, bucket=lambda r: (r["mode"], r["family"], r["op_split"]))
        validate_eval(records, kind, items, policy, record_origin)
        if checkpoint is not None and digest(checkpoint) != origin["lora_sha256"]:
            raise ValueError("Coda checkpoint changed while evaluating")
        data.write_atomic(target, data.jsonl(records))
        print(f"Committed {len(records)} records to {target}", flush=True)

    backend = runtime.MergedSGLang(path, p, codec, checkpoint)
    try:
        audit_path = result_path(out, kind, model, p).with_suffix(".startup.json")
        if policies:
            startup(backend, codec, rows["eval"], audit_path, origin, rows["demos"])
        for policy in policies:
            records = (
                eval_free.evaluate(backend, codec, panel, rows["demos"])
                if kind == "free"
                else eval_locked.evaluate(backend, codec, panel, policy, rows["demos"])
            )
            commit(records, result_path(out, kind, model, p, policy), panel, policy, origin)
        for condition in args.ablation:
            items = eval_locked.base_ablation_panel(panel)
            demos = () if condition == "0shot" else rows["unopt_demos"]
            records = eval_locked.evaluate(
                backend, codec, items, "all_skip", demos, allow_zero_shot=condition == "0shot"
            )
            commit(
                records,
                eval_locked.base_ablation_path(out, condition),
                items,
                "all_skip",
                ablation_origin(origin, manifest, condition),
            )
    finally:
        backend.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("prepare", "train", "eval-free", "eval-locked", "analyze", "all", "smoke", "resume"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument(
        "--worker", choices=("parity_native", "cache", "free", "locked"), help=argparse.SUPPRESS
    )
    parser.add_argument("--p", type=int, choices=(1, 2, 3, 4, 5, 10), help=argparse.SUPPRESS)
    parser.add_argument("--model-tag", choices=("coda_lora", "base"), help=argparse.SUPPRESS)
    parser.add_argument(
        "--policies", nargs="+", default=(), choices=eval_locked.POLICIES, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--ablation", nargs="+", default=(), choices=eval_locked.BASE_ABLATIONS, help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)
    if args.worker == "locked":
        if not (args.policies or args.ablation) or len(set(args.policies)) != len(args.policies):
            parser.error("The locked worker requires distinct --policies or --ablation conditions")
    elif args.policies:
        parser.error("--policies is for the locked worker")
    if args.ablation and (
        (args.worker, args.model_tag, args.p, args.smoke) != ("locked", "base", 4, False)
        or len(set(args.ablation)) != len(args.ablation)
    ):
        parser.error("--ablation requires distinct conditions on the full locked base p=4 worker")
    if not any(
        (args.prepare, args.train, args.eval_free, args.eval_locked, args.analyze, args.all, args.worker)
    ):
        parser.error("Select --prepare, --train, --eval-free, --eval-locked, --analyze or --all")
    path = (args.model_path or MODEL_REGISTRY["varloop"].path).resolve()
    out = data.SMOKE_DIR if args.smoke else data.RESULTS_DIR
    if not args.worker:
        with data.directory_lock(out):
            execute(args, path, out)
        return

    from . import coda_runtime as runtime

    manifest, rows = data.load()
    codec = data.load_tokenizer(path)
    if args.worker in ("free", "locked"):
        eval_worker(runtime, args, path, codec, manifest, rows, out)
        return
    run_sha = run_fingerprint(path, manifest, args.smoke)
    scratch = out / ".boundaries" / run_sha
    if args.worker == "parity_native":
        train_coda.capture_parity(runtime, path, args.p, train_coda.parity_sequences(codec, rows), scratch)
    else:
        train_coda.capture_cache(
            runtime,
            path,
            args.p,
            codec,
            train_coda.training_rows(rows, args.smoke),
            scratch,
            run_sha,
            rows["demos"],
        )


def execute(args, path, out):
    if args.prepare or args.all:
        # A CPU prepare can locate only the tokenizer. All GPU phases below
        # require the full checkpoint directory.
        data.prepare(args.model_path)
    if args.train or args.eval_free or args.eval_locked or args.all:
        model_fingerprint(path)
        manifest, rows = data.load()
        codec = data.load_tokenizer(path)
        base_args = [sys.executable, "-B", str(HERE / "run_all.py"), "--model-path", str(path)]
        if args.smoke:
            base_args.append("--smoke")

        def launch(stage, p, *options):
            subprocess.run([*base_args, "--worker", stage, "--p", str(p), *options], check=True)

        if args.train or args.all:
            from . import coda_runtime as runtime

            run_sha = run_fingerprint(path, manifest, args.smoke)
            train_coda.train(
                runtime, path, codec, rows, out, launch, run_sha, smoke=args.smoke, resume=args.resume
            )
        panel = eval_panel(rows["eval"], args.smoke)
        for kind, enabled, cohorts, policies in (
            ("free", args.eval_free or args.all, eval_free.FREE_CELLS, (None,)),
            ("locked", args.eval_locked or args.all, eval_locked.LOCKED_CELLS, eval_locked.POLICIES),
        ):
            if not enabled:
                continue
            for model, p in cohorts[:1] if args.smoke else cohorts:
                origin = eval_origin(path, manifest, out, model, p, args.smoke)
                missing = []
                for policy in policies:
                    target = result_path(out, kind, model, p, policy)
                    if target.exists():
                        if not args.resume:
                            raise FileExistsError(
                                f"Evaluation cell already exists at {target}. Use --resume."
                            )
                        validate_eval(data.read_jsonl(target), kind, panel, policy, origin)
                        continue
                    missing.append(policy)
                missing_ablations = []
                if (kind, model, p) == ("locked", "base", 4):
                    items = eval_locked.base_ablation_panel(panel)
                    for condition in eval_locked.BASE_ABLATIONS:
                        target = eval_locked.base_ablation_path(out, condition)
                        if not target.exists():
                            missing_ablations.append(condition)
                        elif not args.resume:
                            raise FileExistsError(
                                f"Evaluation cell already exists at {target}. Use --resume."
                            )
                        else:
                            validate_eval(
                                data.read_jsonl(target),
                                kind,
                                items,
                                "all_skip",
                                ablation_origin(origin, manifest, condition),
                            )
                if missing or missing_ablations:
                    opts = ["--model-tag", model]
                    if kind == "locked" and missing:
                        opts.extend(("--policies", *missing))
                    if missing_ablations:
                        opts.extend(("--ablation", *missing_ablations))
                    launch(kind, p, *opts)
    if args.analyze or args.all:
        analyze.run(out)
        print(f"Wrote {out / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
