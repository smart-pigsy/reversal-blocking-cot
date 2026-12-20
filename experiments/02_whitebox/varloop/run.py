"""One eager E04 worker with p10 storage, followed by the stock Qwen checkpoint."""

from core.native import BatchedPrefill
from hashlib import sha256
from time import monotonic
from unittest.mock import patch
import sys
import json
import torch
from bank import OUT, read, save, lines, gpu, decode, write_lines
from core.engine import assert_uncached_engine, mask_inkling_logits, model_spec
from core.prompt import valid_first_token
from core.score import score_text


def batches(data, size=8):
    for j in range(0, len(data), size):
        yield data[j : j + size]


def load(model):
    meta = read("preflight.json")
    for name, h in [("bank.jsonl", meta["sha256"]), (model + ".jsonl", meta[model]["encoded_sha256"])]:
        assert sha256((OUT / name).read_bytes()).hexdigest() == h
    encoded = {r["id"]: r for r in lines(model + ".jsonl")}
    return [r | encoded[r["id"]] for r in lines("bank.jsonl") if r["id"] in encoded]


def score(tok, r, seq):
    text = decode(tok, seq)
    first = decode(tok, seq[:1])
    s = score_text(text, r["gold"], "int")
    return dict(
        id=r["id"],
        tokens=seq,
        text=text,
        first=first,
        valid=valid_first_token(first, "int"),
        length=len(r["ids"]),
        gold=r["gold"],
        **{k: s[k] for k in ("Raw", "prediction", "refused", "thinking_leaked")},
    )


class Runner(BatchedPrefill):
    decode_limit = 8

    def __init__(self):
        from core import native as lens

        default = lens.server_cli

        def args(*a, **kw):
            flags = default(*a, **kw)
            flags[flags.index("--max-running-requests") + 1] = "8"
            return flags

        with patch.object(lens, "server_cli", args):
            self.b = gpu.InklingBackend("varloop", 10)
        self.engine = self.b.engine
        self.tok = self.b.tokenizer
        self.llm = self.engine.llm
        self.flags = self.b.cache_flags
        assert self.b.tokenizer_sha256 == read("preflight.json")["varloop"]["sha256"]
        assert not self.llm.config.loop_share_cache and self.llm.config.sliding_window_size == 1024
        assert list(self.llm.config.loop_core_layers) == list(range(6, 18))
        assert self.llm.config.loop_config["num_passes"] == 10
        self.requests = 0

    def generate(self, rows):
        with self.batch(rows) as b:
            ids = [[] for r in rows]
            done = set()
            prev = None
            for _ in range(8):
                prev = self.forward(b, rows, prev).argmax(1).tolist()
                for i, t in enumerate(prev):
                    if t in self.b.stop_ids:
                        done.add(i)
                    if i not in done:
                        ids[i].append(t)
                if len(done) == len(rows):
                    break
            return ids


def behavior(rows, gen, tok, name):
    order = sorted((r for r in rows if r["panel"] == "order"), key=lambda r: len(r["ids"]))
    assert len(order) == 2400
    start = monotonic()
    records = []
    with (OUT / (name + ".raw.jsonl")).open("w") as f:
        for group in batches(order):
            seq = gen(group)
            for r, tokens in zip(group, seq, strict=True):
                rec = score(tok, r, tokens)
                f.write(json.dumps(rec) + "\n")
                records.append(rec)
            if len(records) % 200 == 0 or len(records) == 8:
                print(name, len(records), round(monotonic() - start, 1), flush=True)
                f.flush()
    return records


def varloop(rows, times):
    run = Runner()
    times["init"] = monotonic() - times.pop("start")
    times["cache"] = run.flags
    with torch.inference_mode(), run.b.route():
        for p in [1, 3, 5, 10]:
            name = f"varloop_p{p}"
            start = monotonic()
            with run.engine.use_passes(p):
                assert run.llm.config.loop_config["num_passes"] == p
                records = behavior(rows, run.generate, run.tok, name)
            times[name] = monotonic() - start
            save("varloop.run.json", times)
        from surgery import paths, experts, clock, frozen

        for func in (paths, experts, clock, frozen):
            start = monotonic()
            print("begin", func.__name__, flush=True)
            func(run, rows, records)
            times[func.__name__] = monotonic() - start
            times["fresh_requests"] = run.requests
            save("varloop.run.json", times)
            print("done", func.__name__, times[func.__name__], flush=True)


def qwen(rows, times):
    from sglang.srt.entrypoints.engine import Engine

    spec = model_spec("qwen38")
    tok, meta = gpu.tokenizer_source("qwen38")
    assert meta["sha256"] == read("preflight.json")["qwen38"]["sha256"]
    conf = json.loads((spec.path / "config.json").read_text())
    assert (
        conf["architectures"] == ["Qwen3_5ForConditionalGeneration"]
        and "loop_config" not in conf["text_config"]
    )
    eng = Engine(
        model_path=str(spec.path),
        tp_size=1,
        dtype="bfloat16",
        context_length=1024,
        disable_cuda_graph=True,
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        disable_multimodal=True,
        max_running_requests=8,
        max_prefill_tokens=8192,
        mem_fraction_static=0.80,
        attention_backend="flashinfer",
    )
    try:
        times["cache"] = assert_uncached_engine(eng, "inkling")
        times["init"] = monotonic() - times.pop("start")
        start = monotonic()
        stops = {tok.token_to_id(s) for s in ("<|im_end|>", "<|endoftext|>")}
        assert None not in stops

        def gen(group):
            outputs = eng.generate(
                input_ids=[r["ids"] for r in group],
                sampling_params=dict(temperature=0, max_new_tokens=8, stop_token_ids=sorted(stops)),
            )
            seq = []
            for r, output in zip(group, outputs, strict=True):
                m = output["meta_info"]
                assert m["cached_tokens"] == 0 and m["prompt_tokens"] == len(r["ids"])
                ids = output["output_ids"]
                seq.append(ids[:-1] if ids and ids[-1] in stops else ids)
            return seq

        behavior(rows, gen, tok, "qwen38_t1")
        times["qwen38_t1"] = monotonic() - start
        times["fresh_requests"] = 2400
        save("qwen38.run.json", times)
    finally:
        eng.shutdown()


if __name__ == "__main__":
    assert torch.cuda.device_count() == 1
    model = sys.argv[1]
    times = dict(
        start=monotonic(), gpu=torch.cuda.get_device_name(), model=model, source=str(model_spec(model).path)
    )
    (varloop if model == "varloop" else qwen)(load(model), times)
