"""One native uncached prefill, with up to three greedy decode steps."""

from dataclasses import dataclass
import os

import numpy as np

from core.engine import (
    assert_inkling_softcap,
    assert_uncached_engine,
    mask_inkling_logits,
    model_spec,
    uncached_vllm_options,
)

from .prepare import MAX_TOKENS, io


@dataclass(frozen=True)
class Sample:
    logits: np.ndarray
    token_ids: list[int]
    finish_reason: str


class InklingBackend:
    family = "inkling"

    def __init__(self, model, passes):
        from core import native

        spec = model_spec(model)
        self.passes = passes
        self.route = lambda: native.inkling_route_workaround(model)
        with self.route():
            self.engine = native.PrefillEngine(model, spec.path, passes, 1024)
        self.engine.stop_ids = native.stops(self.engine.tokenizer)
        self.cache_flags = assert_uncached_engine(self.engine, self.family)
        assert_inkling_softcap(self.engine.llm.config)
        self.tokenizer, meta = io.tokenizer_source(model)
        self.tokenizer_sha256 = meta["sha256"]
        self.context = self.engine.max_tokens
        self.stop_ids = self.engine.stop_ids

    def generate(self, ids, selected):
        from core.native import greedy

        logits, tokens = greedy(self, ids, MAX_TOKENS)
        return Sample(logits, tokens, "eos" if tokens[-1] in self.stop_ids else "length")

    def continuation_logits(self, ids):
        with self.route():
            _, logits = self.engine.forward(ids, probe=False)
        return mask_inkling_logits(logits)


class QwenBackend:
    family = "qwen"

    def __init__(self, model, passes):
        if passes != 1:
            raise ValueError("Stock Qwen requires one pass")
        os.environ.update(VLLM_PLUGINS="", VLLM_USE_V2_MODEL_RUNNER="1")
        from vllm import LLM, SamplingParams, __version__

        if __version__.split("+", 1)[0] != "0.33.0":
            raise RuntimeError(f"Expected vLLM 0.33.0, found {__version__}")
        spec = model_spec(model)
        self.tokenizer, meta = io.tokenizer_source(model)
        self.tokenizer_sha256 = meta["sha256"]
        self.context = 8192
        self.params = SamplingParams
        self.stop_ids = {io.control(self.tokenizer, text) for text in ("<|im_end|>", "<|endoftext|>")}
        options = uncached_vllm_options(
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.88,
            max_model_len=self.context,
            max_num_batched_tokens=self.context,
            max_num_seqs=1,
            enforce_eager=True,
            language_model_only=True,
            trust_remote_code=False,
            enable_lora=False,
            max_logprobs=64,
            logprobs_mode="raw_logits",
        )
        self.llm = LLM(
            model=str(spec.path),
            worker_extension_cls=io.QWEN_PREFILL_WORKER,
            generation_config="vllm",
            gdn_prefill_backend="triton",
            **options,
        )
        self.cache_flags = assert_uncached_engine(self.llm, self.family)

    def generate(self, ids, selected):
        params = self.params(
            temperature=0,
            max_tokens=MAX_TOKENS,
            detokenize=False,
            skip_special_tokens=False,
            stop_token_ids=sorted(self.stop_ids),
            logprob_token_ids=selected,
        )
        (output,) = self.llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        if output.prompt_token_ids != ids:
            raise RuntimeError("vLLM changed audited prompt token IDs")
        (completion,) = output.outputs
        tokens = list(completion.token_ids)
        if not tokens or not completion.logprobs:
            raise RuntimeError("vLLM omitted first-step logits or the generated token")
        first = completion.logprobs[0]
        if not {*selected, tokens[0]} <= first.keys():
            raise RuntimeError("vLLM omitted requested raw logits")
        logits = np.full(max(self.tokenizer.get_vocab_size(), max(first) + 1), -np.inf, dtype=np.float32)
        for key, value in first.items():
            logits[key] = value.logprob
        return Sample(logits, tokens, completion.finish_reason)

    def continuation_logits(self, ids):
        return io.qwen_continuation_logits(self.llm, ids)


def make_backend(origin):
    cls = InklingBackend if origin["family"] == "inkling" else QwenBackend
    return cls(origin["model"], origin["passes"])
