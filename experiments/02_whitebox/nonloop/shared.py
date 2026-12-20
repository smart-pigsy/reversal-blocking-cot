"""Frozen non-looped probe inputs, audit contracts and atomic I/O."""

from pathlib import Path
import hashlib
import json
from collections import defaultdict

from core.engine import model_spec

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[2]
from core.engine import output, ARTIFACT_ROOT, TASKS

OUT = output("02_whitebox/nonloop")
E04 = ARTIFACT_ROOT / "results/E04_operator_atlas/full"
DATA = ARTIFACT_ROOT / "data/E04_operator_atlas"
MODEL = "gemma4_26b_a4b"
CKPT = model_spec(MODEL).path
FREEZE = dict(
    dataset_sha256="a130aa65d856cedb48c00b424b18667150bba08cc262707ba6aac8e194bc8932",
    demos_sha256="3f7c1de12d82f0ca8961020f06ff2724c3f15ab73f8007fa11027ef391ee2fda",
    schema=3,
)
OPS = dict(
    compare_gt=120,
    fsm_2d=120,
    lookup_dict=120,
    list_max4=120,
    mod_only_m7=73,
    floordiv_2=67,
    mul_const7=87,
    add_2d_carry=120,
    sub_2digit=120,
    mod_add_m23=120,
    mod_add_m37=120,
    bitwise_xor_4b=120,
)
PAIRS = dict(
    lookup_dict=40,
    compare_gt=40,
    mod_only_m7=36,
    add_2d_carry=40,
    sub_2digit=40,
    mod_add_m23=40,
    bitwise_xor_4b=40,
)
MODES = ("swap_last2", "swap_prompt_only")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(name, value, lines=False):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        for item in value if lines else [value]:
            json.dump(item, stream, allow_nan=False, indent=None if lines else 2, ensure_ascii=False)
            stream.write("\n")
    tmp.replace(path)


def qfile(op, stage="stage2"):
    return E04 / stage / "qwen38_t1" / (op + ".json")


def buckets(rows):
    bins = defaultdict(list)
    for i, r in enumerate(rows):
        bins[r["op"], len(r["ids"])].append(i)
    return [indices[i : i + 16] for _, indices in sorted(bins.items()) for i in range(0, len(indices), 16)]


def inputs():
    audit = read(OUT / "preflight.json")
    path = OUT / "inputs.json"
    check(audit["passed"] and sha(path) == audit["input_sha256"], "Unverified inputs")
    return read(path), audit
