"""File, provenance and tokenizer helpers shared by E01 and E02."""

from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from math import ceil
from pathlib import Path
import fcntl
import json
import subprocess
import sys

import numpy as np

from core.engine import INKLING_TOKENIZER_SHA256, model_spec
from core.prompt import decode, encode
from tempfile import NamedTemporaryFile


@contextmanager
def atomic_text(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def write_json(path, obj):
    with atomic_text(path) as stream:
        json.dump(obj, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")


ROOT = Path(__file__).resolve().parents[1]
EMPTY_SHA256 = sha256(b"").hexdigest()


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_sha256(experiment):
    digest = sha256()
    runtime = {"prepare.py", "run_eval.py", "e02_gpu.py", "scoring.py", "support.py"}
    paths = {
        *(path for path in experiment.glob("*.py") if path.name in runtime),
        Path(__file__).resolve(),
        *(ROOT / "core").glob("*.py"),
    }
    for path in sorted(paths):
        content = path.read_bytes()
        label = path.relative_to(experiment) if path.is_relative_to(experiment) else path.relative_to(ROOT)
        digest.update(f"{label}\0{len(content)}\0".encode())
        digest.update(content)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def token_ids_sha256(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def control(tokenizer, text):
    token_id = tokenizer.token_to_id(text)
    if token_id is None or encode(tokenizer, text) != [token_id] or decode(tokenizer, [token_id]) != text:
        raise ValueError(f"Expected an atomic native control token for {text!r}")
    return token_id


class QwenPrefillWorker:
    """Independent vLLM V2 prefill with private KV/GDN blocks and no sampler."""

    def experiment_prefill_logits(self, ids):
        import torch
        from vllm import SamplingParams
        from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

        runner = self.model_runner
        if runner.execute_model_state is not None:
            raise RuntimeError("vLLM already has an in-flight request")
        config = runner.kv_cache_config
        blocks, first = [], 1
        for group in config.kv_cache_groups:
            end = first + ceil(len(ids) / group.kv_cache_spec.block_size)
            blocks.append(list(range(first, end)))
            first = end
        if not blocks or first > config.num_blocks:
            raise RuntimeError("Insufficient private KV/GDN blocks for independent prefill")
        request = "experiment-audit-prefill"
        scheduled = SchedulerOutput.make_empty()
        scheduled.scheduled_new_reqs = [
            NewRequestData(
                req_id=request,
                prompt_token_ids=ids,
                mm_features=[],
                sampling_params=SamplingParams(temperature=0, max_tokens=1),
                pooling_params=None,
                block_ids=tuple(blocks),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=ids,
            )
        ]
        scheduled.num_scheduled_tokens = {request: len(ids)}
        scheduled.total_num_scheduled_tokens = len(ids)
        if getattr(runner, "kv_block_zeroer", None) is not None:
            scheduled.new_block_ids_to_zero = list(range(1, first))
        try:
            with torch.inference_mode():
                runner.execute_model(scheduled)
                state = runner.execute_model_state
                if state is None or state.hidden_states is None or len(state.hidden_states) != len(ids):
                    raise RuntimeError("Expected one complete vLLM prefill")
                root = runner.model
                lm = getattr(root, "language_model", root)
                return lm.compute_logits(state.hidden_states[-1:])[0].float().cpu().numpy().tobytes()
        finally:
            runner.execute_model_state = None
            runner._remove_request(request)
            runner.step_timing.forward_end()


QWEN_PREFILL_WORKER = f"{__name__}.QwenPrefillWorker"


def qwen_continuation_logits(llm, ids):
    (payload,) = llm.collective_rpc("experiment_prefill_logits", args=(ids,))
    return np.frombuffer(payload, dtype=np.float32)


def write_jsonl(path, rows):
    with atomic_text(path) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=False, allow_nan=False) + "\n")


def checked_jsonl(path, digest):
    # Verify the same bytes we parse, even if another prepare replaces the file.
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"{path}: SHA256 mismatch")
    return [json.loads(line) for line in payload.decode("utf-8").split("\n") if line]


@contextmanager
def lock_directory(directory, *, exclusive=True):
    if exclusive:
        directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a" if exclusive else "r") as lock:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(lock, mode | fcntl.LOCK_NB)
        yield


@lru_cache(maxsize=6)
def tokenizer_source(model, *, offline=False):
    from tokenizers import Tokenizer

    spec = model_spec(model)
    path = spec.path / "tokenizer.json"
    source = str(path)
    content = path.read_bytes()
    digest = sha256(content).hexdigest()
    if spec.verify_inkling_tokenizer and digest != INKLING_TOKENIZER_SHA256:
        raise ValueError(f"{source}: unexpected Inkling tokenizer SHA256")
    return Tokenizer.from_str(content.decode("utf-8")), {"sha256": digest, "source_path": source}


def stage_model(model):
    spec = model_spec(model)
    if not spec.path.is_dir():
        raise FileNotFoundError(spec.path)
    return spec


def verify_backend(backend, origin):
    if backend.tokenizer_sha256 != origin["tokenizer_sha256"] or backend.family != origin["family"]:
        raise ValueError("Backend family or tokenizer provenance differs from the frozen input")


def verify_records(records, ids, origin, path):
    if [row["id"] for row in records] != ids or any(row["origin"] != origin for row in records):
        raise ValueError(f"{path}: result selection or provenance differs")


class Run:
    """Locked by the caller. Publish immutable batches and verify them before skipping."""

    def __init__(self, directory, origin, items, batch_size, resume):
        self.directory = directory
        self.origin = origin
        self.ids = [row["id"] for row in items]
        self.path = directory / "predictions.jsonl"
        self.plan_path = directory / "plan.json"
        self.plan = {"origin": origin, "item_ids": self.ids, "batch_size": batch_size}
        if self.plan_path.exists():
            if not resume or read_json(self.plan_path) != self.plan:
                raise ValueError(f"{self.plan_path}: --resume requires identical selection and provenance")
        else:
            if self.path.exists() or any(directory.glob("batch-*.jsonl")):
                raise ValueError(f"{directory}: results lack run provenance")
            write_json(self.plan_path, self.plan)
        self.batches = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            path = directory / f"batch-{start:05d}.jsonl"
            self.batches.append((path, batch))
            if path.exists():
                self.read_batch(path, batch)
        if self.path.exists():
            verify_records(list(read_jsonl(self.path)), self.ids, origin, self.path)

    def read_batch(self, path, items):
        records = list(read_jsonl(path))
        verify_records(records, [row["id"] for row in items], self.origin, path)
        return records

    def pending(self):
        return [(path, items) for path, items in self.batches if not path.exists()]

    def save(self, path, items, records):
        verify_records(records, [row["id"] for row in items], self.origin, path)
        write_jsonl(path, records)

    def finish(self, transform):
        records = [row for path, items in self.batches for row in self.read_batch(path, items)]
        transform(records)
        write_jsonl(self.path, records)


def read_completed(directory):
    with lock_directory(directory, exclusive=False):
        plan = read_json(directory / "plan.json")
        path = directory / "predictions.jsonl"
        records = list(read_jsonl(path))
        verify_records(records, plan["item_ids"], plan["origin"], path)
    return plan["origin"], records


def table(headers, rows):
    def line(cells):
        cells = [str(cell) if cell is not None else "—" for cell in cells]
        if any("|" in cell or "\n" in cell or "\r" in cell for cell in cells):
            raise ValueError("Markdown cell contains a pipe or newline")
        return "| " + " | ".join(cells) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]
