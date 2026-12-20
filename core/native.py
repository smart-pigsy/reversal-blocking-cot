"""Shared eager native SGLang backend for single-request instrumented prefills."""

from array import array
from contextlib import contextmanager, nullcontext
from functools import partial
import inspect
from types import MethodType
from unittest.mock import patch

from core.engine import assert_inkling_softcap, assert_uncached_engine, uncached_sglang_args

QWEN_LAYERS = tuple(range(7, 64, 8))


def route_needs_shared_memory_opt_in(n_ids, num_local, num_experts):
    def align16(size):
        return (size + 15) // 16 * 16

    chunks = (n_ids + 31) // 32
    stride = (num_experts + 7) // 8 * 8
    dynamic = (
        align16(chunks * stride * 2)
        + align16((num_experts + 1) * 4)
        + 3 * align16(n_ids * 4)
        + align16((num_local + 1) * 4)
    )
    return dynamic <= 48 * 1024 < dynamic + 32 * 4


def route_metadata_with_fallback(route, ids, weights, start, num_local, num_experts, block_size_m=128):
    args = (ids, weights, start, num_local, num_experts, block_size_m)
    n_ids = ids.numel()
    if route.ROUTE_CUDA_MIN_IDS < n_ids <= route.ROUTE_MAX_IDS and route_needs_shared_memory_opt_in(
        n_ids, num_local, num_experts
    ):
        # The CUDA switch accounts for dynamic memory only. Use Triton if
        # adding the static warp sums exceeds the default shared-memory limit.
        with patch.object(route, "ROUTE_CUDA_MIN_IDS", n_ids):
            return route.route_metadata(*args)
    return route.route_metadata(*args)


@contextmanager
def inkling_route_workaround(model):
    if model == "qwen38":
        yield
        return
    from sglang.kernels.ops.moe import inkling2_route
    from sglang.srt.models.inkling_common import inkling2_moe

    with patch.object(inkling2_moe, "route_metadata", partial(route_metadata_with_fallback, inkling2_route)):
        yield


def run_inkling_loop(llm, state, positions, batch, captures, message_bank, readout):
    """Instrument the reference loop; each exit uses an independent residual state."""
    if batch.extend_prefix_lens_cpu != [0]:
        raise RuntimeError("Loop-Lens requires one full prompt with zero cached prefix")
    config = llm.config.loop_config
    core = llm.config.loop_core_layers
    passes = config["num_passes"]
    if (core.start, core.stop, len(llm.layers)) != (6, 18, 24):
        raise RuntimeError("Unexpected Inkling Prelude/Core/Coda layout")

    def coda_exit(t, source):
        readout(("direct", t, None), source)
        clone = type(source)(llm.attn_res, source.partial.clone(), [block.clone() for block in source.blocks])
        capture_layers = t == passes or (config["is_varloop"] and t == 3)
        # Full prefill overwrites only the Coda's physical KV and conv layers.
        for layer_id in range(core.stop, len(llm.layers)):
            if t == passes:
                visit = core.start + passes * len(core) + layer_id - core.stop
                llm._capture(captures, visit, clone)
            llm.layers[layer_id](clone, positions, batch)
            if capture_layers:
                readout(("coda_layer", t, layer_id), clone)
        readout(("coda_exit", t, None), clone)
        return clone

    for i, layer in enumerate(llm.layers[: core.start]):
        llm._capture(captures, i, state)
        layer(state, positions, batch)
    prelude_partial, prelude_blocks = state.partial, list(state.blocks)
    coda_exit(0, state)
    messages = None
    for pass_idx in range(passes):
        if pass_idx:
            bank = (*state.blocks[len(prelude_blocks) + 1 :], state.partial)
            messages = message_bank(bank, llm.loop_scaled_queries)
            state = type(state)(llm.attn_res, prelude_partial, list(prelude_blocks))
        for offset, layer in enumerate(llm.layers[core.start : core.stop]):
            llm._capture(captures, core.start + pass_idx * len(core) + offset, state)
            layer(state, positions, batch, pass_idx=pass_idx, messages=messages)
        final = coda_exit(pass_idx + 1, state)
    return final


def server_cli(model, checkpoint, passes, context_length):
    qwen = model == "qwen38"
    args = [
        "--model-path",
        str(checkpoint),
        "--tp",
        "1",
        "--ep",
        "1",
        "--dtype",
        "bfloat16",
        "--context-length",
        str(context_length),
        "--attention-backend",
        "flashinfer" if qwen else "fa4",
        "--mem-fraction-static",
        "0.80",
        "--max-running-requests",
        "1",
        "--disable-overlap-schedule",
        "--disable-multimodal",
    ]
    if not qwen:
        args += ["--page-size", "128", "--bf16-gemm-backend", "torch"]
    if model == "varloop":
        args += ["--inkling2-loop-num-passes", str(passes)]
    return uncached_sglang_args(args)


def graph_flags(server_args_class):
    fields = set(getattr(server_args_class, "__struct_fields__", ()))
    if not fields:
        fields = set(inspect.signature(server_args_class).parameters)
    if {"disable_prefill_cuda_graph", "disable_decode_cuda_graph"} <= fields:
        return ["--disable-prefill-cuda-graph", "--disable-decode-cuda-graph"]
    if "disable_cuda_graph" in fields:
        flags = ["--disable-cuda-graph"]
        if "disable_piecewise_cuda_graph" in fields:
            flags.append("--disable-piecewise-cuda-graph")
        return flags
    raise RuntimeError("SGLang ServerArgs has no known switch for disabling CUDA graphs")


def init_eager_forwards(worker):
    # SGLang initializes the eager runner here, including its warmup and buffers.
    # When capture is disabled, either phase slot can point to that same runner.
    worker.init_cuda_graphs(capture_decode_cuda_graph=False)
    runner = worker.model_runner
    eager = runner.eager_runner
    if eager is None:
        raise RuntimeError("SGLang did not initialize its eager runner")
    for phase, phase_runner in (
        ("prefill", runner.prefill_cuda_graph_runner),
        ("decode", runner.decode_cuda_graph_runner),
    ):
        if phase_runner is not None and phase_runner is not eager:
            raise RuntimeError(f"Unexpected SGLang {phase} graph runner: {type(phase_runner).__name__}")


class PrefillEngine:
    """Use the image's scheduler bootstrap and ModelRunner in the calling process."""

    def __init__(self, model, checkpoint, passes, context_length):
        import torch
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.distributed import bootstrap
        from sglang.srt.entrypoints.engine import _set_envs_and_config
        from sglang.srt.layers.moe import initialize_moe_config
        from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
        from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
        from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
        from sglang.srt.managers.tp_worker import TpModelWorker
        from sglang.srt.mem_cache.kv_cache_builder import build_kv_cache
        from sglang.srt.plugins import load_plugins
        from sglang.srt.runtime_context import SpawnRanks, get_device, get_schedule, publish
        from sglang.srt.server_args import ServerArgs, prepare_server_args
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.utils.network import get_free_port_below_ephemeral

        if not torch.cuda.is_available():
            raise RuntimeError("Loop-Lens prefill requires one CUDA GPU in the SGLang image")
        self.torch = torch
        self.is_qwen = model == "qwen38"
        self.passes = passes
        load_plugins()
        options = server_cli(model, checkpoint, passes, context_length) + graph_flags(ServerArgs)
        args = prepare_server_args(options)
        args.resolve_once()
        _set_envs_and_config(args)
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
        dist_port = get_free_port_below_ephemeral()
        model_config = ModelConfig.from_server_args(args)
        bootstrap.init_parallel_runtime(server_args=args, device=get_device().device, dist_port=dist_port)
        bootstrap.init_layer_runtime(model_config=model_config)
        if not self.is_qwen:
            initialize_moe_config()
        initialize_fp8_gemm_config()
        initialize_fp4_gemm_config()
        initialize_bf16_gemm_config()
        try:
            from sglang.kernels.ops.mamba.triton_ops import initialize_mamba_selective_state_update_backend
        except ImportError:
            initialize_mamba_selective_state_update_backend = None
        if initialize_mamba_selective_state_update_backend is not None:
            initialize_mamba_selective_state_update_backend(args)
        worker = TpModelWorker(args, gpu_id=0, nccl_port=dist_port)
        self.runner = worker.model_runner
        self.runner.account_preloaded_weights(worker.preloaded_weights_bytes)
        worker.alloc_memory_pool()
        worker.init_attention_backends()
        init_eager_forwards(worker)
        self.spec_algorithm = SpeculativeAlgorithm.from_string(None)
        cache = build_kv_cache(
            server_args=args,
            model_config=worker.model_config,
            tp_worker=worker,
            page_size=get_schedule().page_size,
            spec_algorithm=self.spec_algorithm,
            enable_metrics=False,
            enable_kv_cache_events=False,
            enable_hierarchical_cache=False,
        )
        self.cache = cache.tree_cache
        self.tokenizer = worker.tokenizer
        self.model = self.runner.model
        self.llm = self.model.model if self.is_qwen else self.model.llm
        self.max_tokens = min(context_length, self.runner.effective_logical_max_total_num_tokens - 1)
        # The core's Inkling branch checks SGLang ServerArgs. Its Qwen
        # branch checks vLLM, whereas both backends here run SGLang.
        self.cache_flags = assert_uncached_engine(self, "inkling")
        if self.is_qwen:
            if len(self.llm.layers) != QWEN_LAYERS[-1] + 1:
                raise RuntimeError("Expected the 64-layer Qwen checkpoint")
        else:
            if type(self.model).__name__ != "Inkling2LoopForConditionalGeneration":
                raise RuntimeError(
                    f"Expected Inkling2LoopForConditionalGeneration, loaded {type(self.model).__name__}"
                )
            if self.llm.config.loop_config["num_passes"] != passes:
                raise RuntimeError("SGLang loaded a different recurrence pass count")
            assert_inkling_softcap(self.llm.config)

    @contextmanager
    def use_passes(self, passes):
        """Reuse the allocated loop slots for a shallower forward, then restore depth."""
        if self.is_qwen or not 1 <= passes <= self.passes:
            raise ValueError("Invalid recurrence depth")
        config = self.llm.config.loop_config
        previous = config["num_passes"]
        try:
            config["num_passes"] = passes
            yield
        finally:
            config["num_passes"] = previous

    def _forward_batch(self, batch):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch

        return ForwardBatch.init_new(batch, self.runner, return_hidden_states_before_norm=False)

    @contextmanager
    def _prefill_batch(self, ids):
        from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
        from sglang.srt.mem_cache.common import release_kv_cache
        from sglang.srt.sampling.sampling_params import SamplingParams

        if not ids or len(ids) > self.max_tokens:
            raise ValueError(f"Prompt length {len(ids)} outside 1..{self.max_tokens}")
        runner = self.runner
        sample = SamplingParams(temperature=0, max_new_tokens=1)
        sample.normalize(self.tokenizer)
        req = Req(
            rid=f"loop-lens-{runner.forward_pass_id}",
            origin_input_text="",
            origin_input_ids=array("q", ids),
            sampling_params=sample,
            vocab_size=runner.model_config.token_id_vocab_size,
        )
        try:
            req.init_next_round_input(self.cache)
            req.lock = self.cache.lock(req.last_node)
            req.extend_end = len(req.full_untruncated_fill_ids)
            if req.prefix_len or list(req.full_untruncated_fill_ids) != ids:
                raise RuntimeError("SGLang changed the audited zero-prefix input IDs")
            batch = ScheduleBatch.init_new(
                [req],
                runner.req_to_token_pool,
                runner.token_to_kv_pool_allocator,
                self.cache,
                runner.model_config,
                False,
                self.spec_algorithm,
            )
            batch.prepare_for_extend()
            if batch.input_ids is None and batch.prefill_input_ids_cpu is not None:
                batch.input_ids = batch.prefill_input_ids_cpu.to(runner.device, non_blocking=True)
                batch.prefill_input_ids_cpu = None
            forward = self._forward_batch(batch)
            if forward.extend_prefix_lens_cpu != [0] or forward.extend_seq_lens_cpu != [len(ids)]:
                raise RuntimeError("Expected a single unchunked, zero-prefix prefill")
            yield forward
        finally:
            if req.kv.holds_kv or req.kv.holds_mamba:
                release_kv_cache(req, self.cache, checkpoint=False)
            elif req.lock is not None:
                self.cache.unlock(req.lock)

    def _logits(self, normalized, batch):
        from sglang.srt.layers.logits_processor import LogitsMetadata

        model = self.model if self.is_qwen else self.llm
        # Native _get_logits applies the checkpoint head precision, softcap and masking.
        return model.logits_processor._get_logits(
            normalized,
            model.lm_head,
            LogitsMetadata.from_forward_batch(batch),
            use_logits_buffer=False,
        )[0].clone()

    @contextmanager
    def _inkling_hook(self, output):
        from sglang.srt.models.inkling_common.inkling2_loop import LoopMessageBank

        def instrumented(llm, state, positions, forward_batch, captures):
            end = forward_batch.extend_seq_lens_cpu[0]

            def readout(key, residual):
                last = residual.compute_output()[end - 1 : end]
                output[key] = self._logits(llm.norm(last), forward_batch)

            return run_inkling_loop(llm, state, positions, forward_batch, captures, LoopMessageBank, readout)

        self.llm._run_loop = MethodType(instrumented, self.llm)
        try:
            yield
        finally:
            del self.llm._run_loop

    @contextmanager
    def _qwen_hooks(self, output):
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        def capture(layer_id):
            def hook(module, args, kwargs, hidden):
                forward_batch = kwargs["forward_batch"]
                # Single-rank dense Qwen has a plain residual add. Clone both
                # operands of the native two-input final norm, which writes in place.
                stream = residual_batch.stream_of(forward_batch)
                if stream.pending is not None and stream.pending.owed is not None:
                    raise RuntimeError("Expected a local Qwen residual with no deferred collective")
                value, residual = stream.export(hidden)
                end = forward_batch.extend_seq_lens_cpu[0]
                value = value[end - 1 : end].clone()
                if residual is None:
                    normalized = self.llm.norm(value)
                else:
                    normalized, _ = self.llm.norm(value, residual[end - 1 : end].clone())
                output[("layer", None, layer_id)] = self._logits(normalized, forward_batch)

            return hook

        handles = []
        try:
            for layer_id in QWEN_LAYERS[:-1]:
                handles.append(
                    self.llm.layers[layer_id].register_forward_hook(capture(layer_id), with_kwargs=True)
                )
            yield
        finally:
            for handle in handles:
                handle.remove()

    def forward(self, ids, probe=True, native_passes=None):
        from sglang.srt.layers.dp_attention import set_is_extend_in_batch

        output = {}
        context = nullcontext()
        if probe:
            context = self._qwen_hooks(output) if self.is_qwen else self._inkling_hook(output)
        loop_config = None if self.is_qwen else self.llm.config.loop_config
        if native_passes is not None:
            if probe or loop_config is None or not 1 <= native_passes <= self.passes:
                raise ValueError("Native pass override requires an uninstrumented Inkling prefill")
            # The higher-pass runner already owns every KV/conv slot used by
            # these shorter native loops. Physical Coda and early core IDs agree.
            loop_config["num_passes"] = native_passes
        try:
            with self.torch.no_grad(), context, self._prefill_batch(ids) as batch:
                set_is_extend_in_batch(True)
                result = self.runner.forward(batch)
                if result.can_run_graph:
                    raise RuntimeError("Unexpected SGLang graph replay during Loop-Lens prefill")
                native = result.logits_output.next_token_logits[0].clone()
                if self.is_qwen and probe:
                    # Qwen layer 63 is already read by the native final norm and LM head.
                    output[("layer", None, QWEN_LAYERS[-1])] = native
                    output[("terminal", None, None)] = native

                def as_array(value):
                    return value.float().cpu().numpy()

                return {key: as_array(value) for key, value in output.items()}, as_array(native)
        finally:
            if native_passes is not None:
                loop_config["num_passes"] = self.passes


def stops(tokenizer):
    tags = ["<|content_model_end_sampling|>", "<|end_message|>", "<|endoftext|>"]
    return {
        tok
        for tok in [tokenizer.eos_token_id, *tokenizer.convert_tokens_to_ids(tags)]
        if tok is not None and tok != tokenizer.unk_token_id
    }


def greedy(backend, ids, limit):
    """Recompute the full prefix at each step to avoid any cross-request state."""
    first = backend.continuation_logits(ids)
    tokens = [int(first.argmax())]
    while tokens[-1] not in backend.stop_ids and len(tokens) < limit:
        tokens.append(int(backend.continuation_logits(list(ids) + tokens).argmax()))
    return first, tokens


def residual_rows(state, sites):
    """Gather the attention residual output at the audited prompt slots."""
    return state.compute_output()[sites]


class BatchedPrefill:
    """Uncached batch construction and exact prompt checks for varloop experiments."""

    @contextmanager
    def batch(self, rows):
        from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
        from sglang.srt.mem_cache.common import release_kv_cache
        from sglang.srt.sampling.sampling_params import SamplingParams

        e = self.engine
        runner = e.runner
        reqs = []
        try:
            for r in rows:
                self.requests += 1
                opts = SamplingParams(temperature=0, max_new_tokens=self.decode_limit)
                opts.normalize(e.tokenizer)
                req = Req(
                    rid=f"suite-{self.requests}",
                    origin_input_text="",
                    origin_input_ids=array("q", r["ids"]),
                    sampling_params=opts,
                    vocab_size=runner.model_config.token_id_vocab_size,
                )
                reqs.append(req)
                req.init_next_round_input(e.cache)
                req.lock = e.cache.lock(req.last_node)
                req.extend_end = len(req.full_untruncated_fill_ids)
                assert req.prefix_len == 0
            b = ScheduleBatch.init_new(
                reqs,
                runner.req_to_token_pool,
                runner.token_to_kv_pool_allocator,
                e.cache,
                runner.model_config,
                False,
                e.spec_algorithm,
            )
            b.prepare_for_extend()
            b.is_extend_in_batch = True
            if b.input_ids is None and b.prefill_input_ids_cpu is not None:
                b.input_ids = b.prefill_input_ids_cpu.to(runner.device, non_blocking=True)
                b.prefill_input_ids_cpu = None
            yield b
        finally:
            for req in reqs:
                if req.kv.holds_kv or req.kv.holds_mamba:
                    release_kv_cache(req, e.cache, checkpoint=False)
                elif req.lock is not None:
                    e.cache.unlock(req.lock)

    def forward(self, b, rows, previous=None):
        import torch
        from core.engine import mask_inkling_logits
        from sglang.srt.layers.dp_attention import set_is_extend_in_batch

        if previous is not None:
            for req, p in zip(b.reqs, previous, strict=True):
                req.output_ids.append(p)
            b.input_ids = torch.tensor(previous, device=self.engine.runner.device, dtype=torch.int64)
            b.prepare_for_decode()
            b.is_extend_in_batch = False
        set_is_extend_in_batch(previous is None)
        fb = self.engine._forward_batch(b)
        if previous is None:
            assert list(fb.extend_prefix_lens_cpu) == [0] * len(rows)
            assert fb.input_ids.reshape(-1).tolist() == [t for r in rows for t in r["ids"]]
        result = self.engine.runner.forward(fb)
        assert not result.can_run_graph
        logits = mask_inkling_logits(result.logits_output.next_token_logits)
        assert logits.shape[0] == len(rows)
        return logits.float()

    def prefill(self, rows):
        with self.batch(rows) as b:
            return self.forward(b, rows)
