"""Shared E03 run provenance, selection and startup contracts."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import os

from core.engine import ARTIFACT_ROOT, COHORTS, assert_uncached_engine, model_spec
from core.prompt import SPACE_TOKEN, SWA_LIMIT
from .prepare import EXPERIMENT, cell
from .render import MAX_TOKENS, MODELS, demo_group, render
from .shared import E04, HERE, ROOT, io

RESULTS = ARTIFACT_ROOT / "results" / EXPERIMENT
STARTUP_N = 20


def set_environment():
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_PLUGINS="")


def output_root(args):
    return args.output_dir or RESULTS / ("smoke" if args.smoke else "full")


def add_run_options(parser, data_dir):
    from pathlib import Path

    parser.add_argument("--data-dir", type=Path, default=data_dir)
    parser.add_argument(
        "--output-dir", type=Path, help="Override the selected full or smoke result directory"
    )
    for flag in ("--smoke", "--resume", "--dry-run"):
        parser.add_argument(flag, action="store_true")


@lru_cache(maxsize=1)
def code_sha256():
    paths = [*(ROOT / "core").glob("*.py"), *HERE.glob("*.py"), *E04.glob("*.py")]
    digest = sha256()
    for path in sorted(paths):
        data = path.read_bytes()
        digest.update(f"{path.relative_to(ROOT)}\0{len(data)}\0".encode())
        digest.update(data)
    return digest.hexdigest()


def verify_tokenizer_audit(manifest, rows):
    audits = manifest.get("tokenizer_audit")
    if not audits or set(audits) != set(MODELS):
        raise ValueError("Freeze the dataset with prepare.py --verify-tokenizers")
    ids = {row["id"] for row in rows}
    for model, audit in audits.items():
        lengths = audit["prompt_tokens"]
        if (
            set(lengths) != ids
            or audit["first_token_valid_rate"] != 1
            or not audit["namespace_checked"]
            or audit["space_token"] != SPACE_TOKEN
            or audit["joint_prefix_verified"] != len(ids)
            or audit["n"] != len(ids)
            or max(lengths.values()) != audit["max_prompt_tokens"]
            or not all(0 < length <= SWA_LIMIT for length in lengths.values())
        ):
            raise ValueError(f"{model}: incomplete frozen tokenizer audit")


def run_origin(manifest, manifest_sha, cohort, *, smoke, stage):
    model, passes = COHORTS[cohort]
    return dict(
        exp_id="E03",
        cohort=cohort,
        model=model,
        passes=passes,
        family=model_spec(model).family,
        stage=stage,
        smoke=smoke,
        dataset_sha256=manifest["dataset_sha256"],
        demos_sha256=manifest["demos_sha256"],
        manifest_sha256=manifest_sha,
        code_sha256=code_sha256(),
        tokenizer_sha256=manifest["tokenizer_audit"][model]["sha256"],
        temperature=0.0,
        max_new_tokens=MAX_TOKENS,
        skip_special_tokens=False,
    )


def verify_backend(backend, origin):
    io.verify_backend(backend, origin)
    engine = backend.engine if backend.family == "inkling" else backend.llm
    return assert_uncached_engine(engine, backend.family)


def audited_prompt(row, demos, backend, audit):
    encoded = render(row, demo_group(row, demos), backend.tokenizer, backend.family, backend.context)
    if audit["prompt_tokens"][row["id"]] != len(encoded.prompt.ids):
        raise ValueError(f"{row['id']}: prompt length differs from the frozen tokenizer audit")
    return encoded.prompt


def startup_rows(rows):
    items = [row for row in rows if row["depth"] == 1 and not row["dots_k"]][:STARTUP_N]
    if len(items) != STARTUP_N:
        raise ValueError("E03 startup requires 20 baseline rows")
    return items


def control_prompts(prompts):
    by_length = defaultdict(list)
    for prompt in prompts:
        for prior in by_length[len(prompt.ids)]:
            if prior.ids != prompt.ids and prior.gold_ids[0] != prompt.gold_ids[0]:
                return prior.ids, prompt.ids
        by_length[len(prompt.ids)].append(prompt)
    raise ValueError("No equal-length startup prompts with distinct first-digit golds")


def validate_startup(audit, origin, items):
    if (
        audit["origin"] != origin
        or audit["item_ids"] != [row["id"] for row in items]
        or audit["n"] != STARTUP_N
        or not 0.98 <= audit["first_token_valid_rate"] <= 1
        or audit["replay"] != {"max_abs_diff": 0.0, "bit_identical": True}
        or audit["argmax_mismatch_ids"]
        or audit["flags"]["high_refusal"]
    ):
        raise ValueError("Startup provenance, tokenizer hygiene or replay differs")


def print_plan(stage, cohorts, rows, manifest, directory):
    print(
        json.dumps(
            {
                "stage": stage,
                "cohorts": cohorts,
                "n": len(rows),
                "counts": dict(Counter(map(cell, rows))),
                "directory": str(directory),
                "dataset_sha256": manifest["dataset_sha256"],
            }
        )
    )


def read_json(path):
    return json.loads(path.read_bytes())
