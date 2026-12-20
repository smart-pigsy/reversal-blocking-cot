"""Pinned model sources, uncached runtime setup and exact replay."""

from dataclasses import dataclass, replace
from pathlib import Path
import os
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_ROOT = Path(os.environ.get("ARTIFACT_ROOT", "outputs")).expanduser().resolve()
MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", "models")).expanduser().resolve()
PUBLIC_HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
TASKS = ROOT / "data/tasks"


def output(name):
    folder = ARTIFACT_ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


INKLING_VOCAB_END = 200058
INKLING_SOFTCAP = 30.0
INKLING_TOKENIZER_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"


@dataclass(frozen=True)
class ModelSpec:
    family: str
    path: Path
    context: int
    verify_inkling_tokenizer: bool = False


def snapshot(repo, revision):
    return PUBLIC_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


MODEL_REGISTRY = {
    "varloop": ModelSpec("inkling", (MODEL_ROOT / "TML-d24-varloop-research"), 8192, True),
    "inkling_mini": ModelSpec("inkling", (MODEL_ROOT / "Inkling-2-Mini"), 8192, True),
    "qwen38": ModelSpec(
        "qwen", snapshot("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"), 262144
    ),
    "gemma4_26b_a4b": ModelSpec(
        "gemma", snapshot("google/gemma-4-26B-A4B-it", "47b6801b24d15ff9bcd8c96dfaea0be9ed3a0301"), 262144
    ),
}
for key, spec in list(MODEL_REGISTRY.items()):
    override = os.environ.get(f"RB_{key.upper()}")
    if override:
        MODEL_REGISTRY[key] = replace(spec, path=Path(override).expanduser().resolve())
COHORTS = {
    "varloop_p1": ("varloop", 1),
    "varloop_p3": ("varloop", 3),
    "varloop_p5": ("varloop", 5),
    "varloop_p10": ("varloop", 10),
    "inkling_mini_p3": ("inkling_mini", 3),
    "qwen38_t1": ("qwen38", 1),
}


def model_spec(name, checkpoint=None):
    spec = MODEL_REGISTRY[name]
    if checkpoint is None:
        return spec
    path = Path(checkpoint).expanduser().resolve(strict=True)
    if not (path / "config.json").is_file():
        raise ValueError(f"{path}: expected a model checkpoint directory")
    return replace(spec, path=path, verify_inkling_tokenizer=False)


def uncached_vllm_options(**options):
    required = {"enable_prefix_caching": False, "enable_chunked_prefill": False}
    if any(key in options and options[key] is not value for key, value in required.items()):
        raise ValueError("vLLM prefix cache and chunked prefill must be disabled")
    return options | required


def uncached_sglang_args(args=()):
    args = list(args)
    for arg in args:
        if arg.startswith(("--disable-radix-cache=", "--enable-radix-cache", "--chunked-prefill-size")):
            raise ValueError(f"Conflicting SGLang cache or prefill flag: {arg}")
    if "--disable-radix-cache" not in args:
        args.append("--disable-radix-cache")
    return [*args, "--chunked-prefill-size", "-1"]


def assert_uncached_engine(engine, family):
    def attribute(paths):
        absent = object()
        for path in paths:
            value = engine
            for name in path.split("."):
                value = value.get(name, absent) if isinstance(value, dict) else getattr(value, name, absent)
                if value is absent:
                    break
            if value is not absent:
                return value
        raise ValueError(f"{family}: cannot verify uncached execution; missing {' / '.join(paths)}")

    if family == "inkling":
        radix = attribute(("runner.server_args.disable_radix_cache", "server_args.disable_radix_cache"))
        chunk = attribute(("runner.server_args.chunked_prefill_size", "server_args.chunked_prefill_size"))
        if radix is not True or chunk not in (-1, None):
            raise ValueError(
                f"Inkling cache verification failed: disable_radix_cache={radix!r}, chunked_prefill_size={chunk!r}"
            )
        return {"disable_radix_cache": radix, "chunked_prefill_size": chunk}
    if family in {"qwen", "qwen4"}:

        def vllm_flag(path):
            return attribute(
                tuple(f"{root}.{path}" for root in ("llm_engine.vllm_config", "vllm_config", "llm_engine"))
            )

        return uncached_vllm_options(
            enable_prefix_caching=vllm_flag("cache_config.enable_prefix_caching"),
            enable_chunked_prefill=vllm_flag("scheduler_config.enable_chunked_prefill"),
        )
    raise ValueError(f"Unknown runtime family {family!r}")


def run_isolated(entry, cohorts, arguments=()):
    for cohort in dict.fromkeys(cohorts):
        subprocess.run([sys.executable, "-B", str(entry), *arguments, "--cohorts", cohort], check=True)


def assert_inkling_softcap(config):
    cap = (
        config.get("final_logit_softcapping") if isinstance(config, dict) else config.final_logit_softcapping
    )
    if cap != INKLING_SOFTCAP:
        raise ValueError(f"Expected Inkling final_logit_softcapping=30.0, got {cap!r}")


def mask_inkling_logits(logits):
    """Clone the native array/tensor and mask padded vocabulary entries."""
    if logits.shape[-1] < INKLING_VOCAB_END:
        raise ValueError("Inkling logits are smaller than the active vocabulary")
    masked = logits.copy() if isinstance(logits, np.ndarray) else logits.clone()
    masked[..., INKLING_VOCAB_END:] = -float("inf")
    return masked


def assert_zero_replay_equiv(orig_logits, replay_logits, atol=0.0):
    if atol != 0.0:
        raise ValueError("Replay tolerance must be zero")

    def as_array(logits):
        if hasattr(logits, "detach"):
            return logits.detach().double().cpu().numpy()
        return np.asarray(logits)

    orig, replay = map(as_array, (orig_logits, replay_logits))
    if orig.shape != replay.shape or not np.array_equal(np.isneginf(orig), np.isneginf(replay)):
        raise ValueError("Replay shapes or negative-infinity masks differ")
    finite = np.isfinite(orig)
    if (
        not finite.any()
        or not np.all(finite | np.isneginf(orig))
        or not np.array_equal(finite, np.isfinite(replay))
    ):
        raise ValueError("Invalid or mismatched replay logits")
    delta = float(np.max(np.abs(orig[finite].astype(np.float64) - replay[finite])))
    if (
        delta != 0.0
        or getattr(orig_logits, "dtype", orig.dtype) != getattr(replay_logits, "dtype", replay.dtype)
        or not np.array_equal(np.signbit(orig[finite]), np.signbit(replay[finite]))
    ):
        raise ValueError(f"Replay must be bit-identical (max_abs_diff={delta})")
    return {"max_abs_diff": delta, "bit_identical": True}
