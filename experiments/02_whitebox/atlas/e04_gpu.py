"""Native single-GPU prefills and surgical boundaries for Inkling and stock Qwen."""

from contextlib import ExitStack
import inspect
from math import ceil
import os
import subprocess
import sys

import numpy as np

from core.engine import (
    assert_inkling_softcap,
    assert_uncached_engine,
    assert_zero_replay_equiv,
    mask_inkling_logits,
    model_spec,
    uncached_vllm_options,
)
from core.probe import assert_full_topology_layers, assert_token_slots, full_topology, wrap_forward
from core.prompt import SPACE_TOKEN
from prepare import ROOT
from runtime import MAX_TOKENS, tokenizer_source


def replace_span(host, donor, span):
    start, end = span
    if host.shape != donor.shape or not 0 <= start <= end <= len(host):
        raise ValueError("Swaps require equally shaped residuals and a valid token span")
    result = host.clone()
    result[start:end] = donor[start:end]
    return result


def stack_hidden(rows):
    import torch

    return torch.stack(rows).half().cpu().numpy()


def prefill_without_sampling(runner, ids):
    """Use the vLLM V2 scheduler output with a fresh private KV/GDN allocation."""
    from vllm import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    if runner.execute_model_state is not None:
        raise RuntimeError("vLLM already has an in-flight request")
    config = runner.kv_cache_config
    blocks, first = [], 1
    for group in config.kv_cache_groups:
        stop = first + ceil(len(ids) / group.kv_cache_spec.block_size)
        blocks.append(list(range(first, stop)))
        first = stop
    if not blocks or first > config.num_blocks:
        raise RuntimeError("Insufficient independent KV/GDN blocks for E04 prefill")
    request_id = "e04-prefill"
    request = NewRequestData(
        req_id=request_id,
        prompt_token_ids=ids,
        mm_features=[],
        sampling_params=SamplingParams(temperature=0, max_tokens=1),
        pooling_params=None,
        block_ids=tuple(blocks),
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=ids,
    )
    scheduled = SchedulerOutput.make_empty()
    scheduled.scheduled_new_reqs = [request]
    scheduled.num_scheduled_tokens = {request_id: len(ids)}
    scheduled.total_num_scheduled_tokens = len(ids)
    if getattr(runner, "kv_block_zeroer", None) is not None:
        scheduled.new_block_ids_to_zero = list(range(1, first))
    try:
        runner.execute_model(scheduled)
        state = runner.execute_model_state
        if state is None or state.hidden_states is None or len(state.hidden_states) != len(ids):
            raise RuntimeError("Expected one complete vLLM prefill")
        return state.hidden_states
    finally:
        runner.execute_model_state = None
        runner._remove_request(request_id)
        runner.step_timing.forward_end()


def array_payload(array):
    return {"dtype": array.dtype.str, "shape": array.shape, "data": array.tobytes()}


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
        self.tokenizer, tokenizer_meta = tokenizer_source(model)
        self.tokenizer_sha256 = tokenizer_meta["sha256"]
        self.context = self.engine.max_tokens
        self.stop_ids = self.engine.stop_ids

    def prefill(self, ids, *, capture=False, save_donor=False, swap=None, space_token=SPACE_TOKEN):
        import torch
        from sglang.srt.layers.dp_attention import set_is_extend_in_batch
        from core.native import residual_rows

        llm = self.engine.llm
        if (llm.config.loop_core_layers.start, llm.config.loop_core_layers.stop, len(llm.layers)) != (
            6,
            18,
            24,
        ):
            raise RuntimeError("Unexpected physical Inkling layout")
        hidden, visits, boundary_hits = [], [], []
        expected = full_topology(self.family, self.passes)
        sites = None

        def layer_call(layer):
            def capture_layer(forward, state, *args, **kwargs):
                if len(state.partial) != len(ids):
                    raise RuntimeError("Inkling residual token axis differs from full prefill")
                output = forward(state, *args, **kwargs)
                p = kwargs.get("pass_idx", 0) + 1 if 6 <= layer < 18 else self.passes if layer >= 18 else 0
                stage = (
                    "prelude"
                    if layer < 6
                    else "core_exit"
                    if layer == 17
                    else "core"
                    if layer < 18
                    else "coda"
                )
                visits.append((stage, p, layer))
                hidden.append(residual_rows(state, sites).clone())
                return output

            return capture_layer

        def boundary(forward, state, *args, **kwargs):
            boundary_hits.append(True)
            if save_donor:
                self.donor = (state.partial.clone(), [block.clone() for block in state.blocks])
            if swap is not None:
                donor, blocks = self.donor
                # Carry both the active partial residual and all stored AttnRes blocks.
                state.partial = replace_span(state.partial, donor, swap)
                state.blocks[:] = [
                    replace_span(x, y, swap) for x, y in zip(state.blocks, blocks, strict=True)
                ]
            return forward(state, *args, **kwargs)

        with torch.inference_mode(), self.route(), ExitStack() as stack:
            if capture:
                for layer in dict.fromkeys(key[2] for key in expected):
                    stack.enter_context(wrap_forward(llm.layers[layer], layer_call(layer)))
            if save_donor or swap is not None:
                stack.enter_context(wrap_forward(llm.layers[18], boundary))
            batch = stack.enter_context(self.engine._prefill_batch(ids))
            if batch.extend_prefix_lens_cpu != [0]:
                raise RuntimeError("SGLang returned a cached prefix")
            actual = batch.input_ids.reshape(-1).tolist()
            if capture or save_donor or swap is not None:
                sites = list(
                    assert_token_slots(self.tokenizer, actual, ids, space_token=space_token).values()
                )
            set_is_extend_in_batch(True)
            result = self.engine.runner.forward(batch)
            if result.can_run_graph:
                raise RuntimeError("Instrumented prefill requires eager SGLang execution")
            logits = mask_inkling_logits(result.logits_output.next_token_logits[0]).float().cpu().numpy()
        if (save_donor or swap is not None) and boundary_hits != [True]:
            raise RuntimeError("Inkling did not visit its Coda boundary exactly once")
        if capture:
            assert_full_topology_layers(visits, self.family, self.passes)
        return logits, stack_hidden(hidden) if capture else None, visits

    def continuation_logits(self, ids):
        with self.route():
            _, logits = self.engine.forward(ids, probe=False)
        return mask_inkling_logits(logits)

    def generate(self, prompts):
        with self.route():
            from core.native import greedy

            return [greedy(self, ids, MAX_TOKENS)[1] for ids in prompts]


class E04QwenWorker:
    """Named vLLM worker RPC, using the native V2 single-request prefill path."""

    def e04_prefill(self, ids, slot_ids, capture, save_donor, swap):
        import torch

        root = self.model_runner.model
        lm = getattr(root, "language_model", root)
        decoder = lm.model
        layers = decoder.layers
        config_layers = decoder.config.layer_types
        full = [index for index, name in enumerate(config_layers) if name == "full_attention"]
        if len(layers) != 64 or full != list(range(3, 64, 4)):
            raise RuntimeError("Unexpected stock Qwen3.8 attention topology")
        if type(lm).__name__.startswith("Looped") or hasattr(decoder, "loop_cfg"):
            raise RuntimeError("E04 requires the stock Qwen architecture")
        visits, hidden, hits, inputs = [], [], [], []
        sites = [len(ids) - 2, len(ids) - 1]

        def check_input(forward, *args, **kwargs):
            actual = inspect.signature(forward).bind(*args, **kwargs).arguments.get("input_ids")
            if (
                actual is None
                or actual.reshape(-1).tolist() != ids
                or actual.reshape(-1)[sites].tolist() != slot_ids
            ):
                raise RuntimeError("Qwen worker prefill differs from the audited token slots")
            inputs.append(True)
            return forward(*args, **kwargs)

        def layer_call(visit):
            def capture_layer(forward, *args, **kwargs):
                output = forward(*args, **kwargs)
                h, residual = output[:2]
                if len(h) != len(ids):
                    raise RuntimeError("Qwen hidden token axis does not match the full prefix")
                value = h[sites] if residual is None else h[sites] + residual[sites]
                visits.append(visit)
                hidden.append(value.clone())
                return output

            return capture_layer

        def boundary(forward, *args, **kwargs):
            hits.append(True)
            bound = inspect.signature(forward).bind(*args, **kwargs)
            h, residual = bound.arguments["hidden_states"], bound.arguments.get("residual")
            if save_donor:
                self._e04_donor = h.clone(), None if residual is None else residual.clone()
            if swap is not None:
                donor, donor_residual = self._e04_donor
                if (residual is None) != (donor_residual is None):
                    raise RuntimeError("Qwen donor and host residual representations differ")
                bound.arguments["hidden_states"] = replace_span(h, donor, swap)
                if residual is not None:
                    bound.arguments["residual"] = replace_span(residual, donor_residual, swap)
            return forward(*bound.args, **bound.kwargs)

        with torch.inference_mode(), ExitStack() as stack:
            if slot_ids is not None:
                stack.enter_context(wrap_forward(decoder, check_input))
            if capture:
                for visit in full_topology("qwen", 1):
                    stack.enter_context(wrap_forward(layers[visit[2]], layer_call(visit)))
            if save_donor or swap is not None:
                stack.enter_context(wrap_forward(layers[40], boundary))
            final = prefill_without_sampling(self.model_runner, ids)
            logits = lm.compute_logits(final[-1:])[0].float().cpu().numpy()
        if (slot_ids is not None and inputs != [True]) or (
            (save_donor or swap is not None) and hits != [True]
        ):
            raise RuntimeError("Incorrect Qwen prefill or boundary wrapper call count")
        if capture:
            assert_full_topology_layers(visits, "qwen")
        return array_payload(logits), array_payload(stack_hidden(hidden)) if capture else None, visits


def unpack(payload):
    return np.frombuffer(payload["data"], dtype=payload["dtype"]).reshape(payload["shape"])


class QwenBackend:
    family = "qwen"

    def __init__(self, model, passes):
        if passes != 1:
            raise ValueError("Stock Qwen has one pass")
        os.environ["VLLM_PLUGINS"] = ""
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        from vllm import LLM, SamplingParams, __version__

        if __version__.split("+", 1)[0] != "0.33.0":
            raise RuntimeError(f"Expected vLLM 0.33.0, found {__version__}")
        spec = model_spec(model)
        self.passes = passes
        self.tokenizer, tokenizer_meta = tokenizer_source(model)
        self.tokenizer_sha256 = tokenizer_meta["sha256"]
        self.params = SamplingParams
        self.context = 8192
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
        )
        self.llm = LLM(
            model=str(spec.path),
            worker_extension_cls="e04_gpu.E04QwenWorker",
            generation_config="vllm",
            gdn_prefill_backend="triton",
            **options,
        )
        self.cache_flags = assert_uncached_engine(self.llm, self.family)
        self.stop_ids = {self.tokenizer.token_to_id(token) for token in ("<|im_end|>", "<|endoftext|>")}
        self.stop_ids.discard(None)

    def prefill(self, ids, *, capture=False, save_donor=False, swap=None, space_token=SPACE_TOKEN):
        slot_ids = None
        if capture or save_donor or swap is not None:
            assert_token_slots(self.tokenizer, ids, ids, space_token=space_token)
            slot_ids = ids[-2:]
        (result,) = self.llm.collective_rpc("e04_prefill", args=(ids, slot_ids, capture, save_donor, swap))
        logits, hidden, visits = result
        return unpack(logits), unpack(hidden) if capture else None, [tuple(visit) for visit in visits]

    def continuation_logits(self, ids):
        return self.prefill(ids)[0]

    def generate(self, prompts):
        params = self.params(
            temperature=0,
            max_tokens=MAX_TOKENS,
            detokenize=False,
            skip_special_tokens=False,
            stop_token_ids=sorted(self.stop_ids),
        )
        outputs = self.llm.generate([{"prompt_token_ids": ids} for ids in prompts], params, use_tqdm=False)
        for output, ids in zip(outputs, prompts, strict=True):
            if output.prompt_token_ids != ids:
                raise RuntimeError("vLLM generation changed audited prompt IDs")
        return [list(output.outputs[0].token_ids) for output in outputs]


def make_backend(origin):
    backend = InklingBackend if origin["family"] == "inkling" else QwenBackend
    return backend(origin["model"], origin["passes"])


def verify_replay(backend, host_ids, donor_ids, *, space_token=SPACE_TOKEN):
    if len(host_ids) != len(donor_ids) or len(host_ids) < 2 or list(host_ids) == list(donor_ids):
        raise ValueError("Replay control requires distinct, equal-length prompts")
    span = (0, len(host_ids))
    host_native = backend.continuation_logits(host_ids)
    host_boundary = backend.prefill(host_ids, save_donor=True, space_token=space_token)[0]
    assert_zero_replay_equiv(host_native, host_boundary)
    self_swap = assert_zero_replay_equiv(
        host_native, backend.prefill(host_ids, swap=span, space_token=space_token)[0]
    )
    donor_native = backend.continuation_logits(donor_ids)
    assert_zero_replay_equiv(
        donor_native, backend.prefill(donor_ids, save_donor=True, space_token=space_token)[0]
    )
    swapped = backend.prefill(host_ids, swap=span, space_token=space_token)[0]
    finite = np.isfinite(swapped) & np.isfinite(host_native)
    host_delta = (
        float(np.max(np.abs(swapped[finite].astype(float) - host_native[finite]))) if finite.any() else 0.0
    )
    if host_delta <= 1e-3:
        raise ValueError(
            f"Cross-donor positive control failed to rewrite host logits (max_abs_diff={host_delta})"
        )
    donor_swap = assert_zero_replay_equiv(donor_native, swapped)
    return {"self_swap": self_swap, "cross_donor": donor_swap, "cross_vs_host_max_abs_diff": host_delta}
