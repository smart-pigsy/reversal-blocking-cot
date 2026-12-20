"""Frozen native L18 capture, differentiable Coda replay and SGLang serving."""

from contextlib import ExitStack
from functools import partial
import json
import math
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from core.engine import (
    INKLING_SOFTCAP as SOFTCAP,
    INKLING_VOCAB_END as VOCAB,
    MODEL_REGISTRY,
    assert_uncached_engine,
    uncached_sglang_args,
)
from core.prompt import decode, encode
from core.score import choice_token_ids, refusal_token_ids, score_logits

if __package__:
    from . import data
else:
    import data

LAYERS = tuple(range(18, 24))
PARITY_PASSES = (3, 5)
RANK, ALPHA = 16, 32
ROLE_PROJS = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj")
PROJECTIONS = {"qkv_proj": "qkvr", "o_proj": "wo_ud"}
MERGE_ENV = "E08_CODA_LORA_CHECKPOINT"
BLOCK_SIZE = 6
EPS = 1e-6


class FrozenFP32Linear(torch.autograd.Function):
    """Native FP32 accumulation with a BF16 input gradient and frozen weight."""

    @staticmethod
    def forward(ctx, x, w):
        from sglang.kernels.ops.gemm.inkling2_linear import linear

        ctx.save_for_backward(w)
        return linear(x.contiguous(), w, out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, gradient):
        (w,) = ctx.saved_tensors
        return gradient.to(w.dtype) @ w, None


def fp32_linear(x, w):
    if x.is_cuda and x.dtype == w.dtype == torch.bfloat16:
        return FrozenFP32Linear.apply(x, w)
    return F.linear(x.float(), w.float())


def bf16_linear(x, w):
    return F.linear(x.to(w.dtype), w)


def rms(x, weight=None, eps=EPS, *, dtype=None):
    native_result = None
    if x.is_cuda and x.dtype == torch.bfloat16:
        from sglang.kernels.ops.layernorm.inkling2_rms_norm import rms_norm

        with torch.no_grad():
            native_result = rms_norm(x.contiguous(), weight, eps, output_dtype=dtype or x.dtype)
        if not torch.is_grad_enabled():
            return native_result
    value = x.float()
    value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        value = value * weight.float()
    result = value.to(dtype or x.dtype)
    return straight_through(result, native_result) if native_result is not None else result


def l2_clip(x, threshold, scale=None, tau=None):
    native_result = None
    if x.is_cuda:
        from sglang.kernels.ops.layernorm.inkling2_qk_l2_clip import qk_l2_clip_fwd_cutedsl

        with torch.no_grad():
            native_result = qk_l2_clip_fwd_cutedsl(x, threshold, EPS, scale=scale, output_scale=tau).view(
                x.shape
            )
        if not torch.is_grad_enabled():
            return native_result
    f = x.float()
    if scale is not None:
        f = f * scale.float()
    inv = torch.rsqrt(f.square().sum(dim=-1, keepdim=True) + EPS)
    y = f * (threshold * inv).clamp(max=1)
    if tau is not None:
        y = y.to(x.dtype).float() * tau[:, None, None]
    result = y.to(x.dtype)
    return straight_through(result, native_result) if native_result is not None else result


def residual_mix(blocks, partial, query, *, addend=None):
    native_result = None
    if partial.is_cuda:
        from sglang.srt.models.inkling_common.inkling2_attn_res import block_attn_res

        with torch.no_grad():
            sources = (partial, addend) if addend is not None else partial
            native_result = torch.stack(block_attn_res(list(blocks), sources, query, normalize_values=True))
        if not torch.is_grad_enabled():
            return native_result
    stack = torch.stack([b.float() for b in (*blocks, partial)])
    if addend is not None:
        stack = torch.cat((stack[:-1], (stack[-1] + addend.float()).unsqueeze(0)))
    normed = rms(stack)
    q = query.float().reshape(-1, stack.shape[-1]) * (stack.shape[-1] ** -0.5)
    score = torch.einsum("qf,btf->qbt", q, normed)
    mixed = torch.einsum("qbt,btf->qtf", score.softmax(dim=1), normed)
    result = mixed.to(partial.dtype)
    return straight_through(result, native_result) if native_result is not None else result


def conv(x, weight, dynamic=None):
    """Causal depthwise residual convolution over one continuous sequence."""
    x32 = x.float()
    width = weight.shape[-1] if dynamic is None else weight.shape[0]
    pads = F.pad(x32, (0, 0, width - 1, 0))
    acc = torch.zeros_like(x32)
    if dynamic is None:
        w = weight.reshape(x.shape[1], width).float()
        for tap in range(width):
            acc = torch.addcmul(acc, pads[tap : tap + len(x)], w[:, tap])
    else:
        _, heads, _ = dynamic.shape
        channels = x.shape[1] // heads
        for lag in range(width):
            tap = width - 1 - lag
            coeff = weight[lag].float() + dynamic[:, :, lag].float().repeat_interleave(channels, dim=1)
            acc = torch.addcmul(acc, pads[tap : tap + len(x)], coeff)
    scale = (width * (1 if dynamic is None else 2) + 1) ** -0.5
    return ((acc + x32) * scale).to(x.dtype)


def decode_nvfp4(packed, block_scale, amax, denominator):
    # The checkpoint stores low nibble first, followed by the high nibble.
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
        dtype=torch.float32,
    )
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    unpacked = lut[nibbles.long()].unflatten(-1, (-1, 16))
    outer = (amax.float() / denominator.float()).reshape(-1, 1, 1, 1)
    return (unpacked * block_scale.float().unsqueeze(-1) * outer).flatten(-2).to(torch.bfloat16)


def decode_mxfp8(weight, block_scale):
    values = weight.float().unflatten(-1, (-1, 32))
    scales = torch.exp2(block_scale.int().float() - 127)
    return (values * scales.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def straight_through(value, quantized):
    return quantized + (value - value.detach()) if torch.is_grad_enabled() else quantized


def fake_quantize(x, fmt):
    """Use the H200 Marlin activation quantizers with an identity derivative."""
    if x.is_cuda:
        from sglang.kernels.ops.moe import inkling2_experts_sm90 as sm90

        with torch.no_grad():
            if fmt == "nvfp4":
                quant, amax = sm90.fake_quantize(x.contiguous())
                outer = amax.reshape(-1, 1).float() / 1536.0
            else:
                quant = sm90.fake_quantize_mxfp8(x.contiguous())
                outer = x.new_ones((len(x), 1), dtype=torch.float32)
        normalized = (
            (x.float() / outer.clamp_min(1e-20)).to(quant.dtype) if fmt == "nvfp4" else x.to(quant.dtype)
        )
        return straight_through(normalized, quant), outer
    # Portable reference used by CPU unit tests and numerical inspection.
    width = 16 if fmt == "nvfp4" else 32
    values = x.detach().float().unflatten(-1, (-1, width))
    peak = values.abs().amax(dim=-1, keepdim=True)
    if fmt == "mxfp8":
        scale = torch.exp2(peak.clamp_min(torch.finfo(torch.float32).tiny).log2().floor() - 8)
        rounded = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    else:
        levels = values.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        outer = peak.amax(dim=-2, keepdim=True).clamp_min(1e-20) / 1536
        trials = []
        for bound in (6, 4):
            scale = (peak / (bound * outer)).clamp(0, 448).to(torch.float8_e4m3fn).float() * outer
            q = values.abs() / scale.clamp_min(1e-20)
            nearest = (q.unsqueeze(-1) - levels).abs().argmin(dim=-1)
            trials.append(values.sign() * levels[nearest] * scale)
        errors = [(result - values).abs().mean(dim=-1, keepdim=True) for result in trials]
        rounded = torch.where(errors[0] <= errors[1], trials[0], trials[1])
    outer = outer.reshape(-1, 1) if fmt == "nvfp4" else x.new_ones((len(x), 1), dtype=torch.float32)
    rounded = (rounded.flatten(-2) / outer.clamp_min(1e-20)).to(torch.bfloat16)
    return straight_through((x.float() / outer.clamp_min(1e-20)).bfloat16(), rounded), outer


class RawWeights:
    """Access only requested tensors in the original Hugging Face safetensors."""

    def __init__(self, path, device):
        from safetensors import safe_open

        self.device = torch.device(device)
        self.path = Path(path)
        self.config = json.loads((self.path / "config.json").read_bytes())["text_config"]
        self.groups = json.loads((self.path / "hf_quant_config.json").read_bytes())["model"][
            "parameter_groups"
        ]
        self.index = json.loads((self.path / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.group_by_key = {k: g for g in self.groups for k in g["tensors"]}
        self.stack = ExitStack()
        self.handles = {}
        self.open_file = safe_open

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stack.close()

    def handle(self, key):
        file = self.index[key]
        if file not in self.handles:
            self.handles[file] = self.stack.enter_context(
                self.open_file(str(self.path / file), framework="pt", device="cpu")
            )
        return self.handles[file]

    def get(self, key, dtype=torch.bfloat16):
        raw = self.handle(key).get_tensor(key)
        if raw.dtype != dtype:
            raise ValueError(f"{key}: expected {dtype}, got {raw.dtype}")
        return raw.to(self.device)

    def experts(self, prefix, fmt):
        key = prefix + "_weight"
        group = self.group_by_key[key]
        scale_key = key + "_scale"
        block = self.handle(key).get_slice(key)
        scales = self.handle(scale_key).get_slice(scale_key)
        shape = block.get_shape()
        blocksize, orig_dtype, scale_dtype = (
            (16, torch.uint8, torch.float8_e4m3fn)
            if fmt == "nvfp4"
            else (32, torch.float8_e4m3fn, torch.uint8)
        )
        if (
            group["compute_dtype"] != fmt
            or group["required_activation_quantization"]["block_size"] != blocksize
            or (fmt == "nvfp4" and group["weight_scale_format"] != "amax_denominator")
        ):
            raise ValueError(f"Unexpected checkpoint quantization group for {key}")
        width = shape[-1] * (2 if fmt == "nvfp4" else 1)
        if scales.get_shape() != [*shape[:-1], width // blocksize]:
            raise ValueError(f"Unexpected block-scale layout for {key}")
        result = torch.empty((*shape[:-1], width), dtype=torch.bfloat16, device=self.device)
        if fmt == "nvfp4":
            amax = self.get(key + "_amax", torch.float32)
            denom = self.get(key + "_outer_scale_denominator", torch.float32)
            if denom.item() != 2688.0:
                raise ValueError(f"Unexpected NVFP4 denominator for {key}")
        for start in range(0, shape[0], 4):
            end = min(start + 4, shape[0])
            w, s = block[start:end].to(self.device), scales[start:end].to(self.device)
            if w.dtype != orig_dtype or s.dtype != scale_dtype:
                raise ValueError(f"Unexpected expert storage dtype for {key}")
            if fmt == "nvfp4":
                # Keep the outer FP32 factor separate as in SM90 Marlin.
                # This avoids one premature BF16 rounding of each weight.
                inner = decode_nvfp4(w, s, torch.ones_like(amax[start:end]), torch.ones_like(denom))
            else:
                inner = decode_mxfp8(w, s)
            result[start:end].copy_(inner)
        outer = amax / denom if fmt == "nvfp4" else result.new_ones(shape[0], dtype=torch.float32)
        return result, outer


class LoRALinear(nn.Module):
    def __init__(self, weight, rank=RANK, alpha=ALPHA, adapted_rows=None):
        super().__init__()
        self.register_buffer("weight", weight)
        self.A = nn.Parameter(weight.new_empty(rank, weight.shape[1]))
        self.B = nn.Parameter(weight.new_zeros(adapted_rows or weight.shape[0], rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.merged_forward = False

    def forward(self, x):
        width = self.B.shape[0]
        if self.merged_forward:
            prefix = merged_weight(self.weight[:width], self.A, self.B, self.scale)
            weight = torch.cat((prefix, self.weight[width:])) if width < self.weight.shape[0] else prefix
            return bf16_linear(x, weight)
        base = bf16_linear(x, self.weight)
        x_lora = x.to(self.A.dtype)
        adjusted = base[..., :width] + F.linear(F.linear(x_lora, self.A), self.B).to(base.dtype) * self.scale
        return torch.cat((adjusted, base[..., width:]), dim=-1) if width < base.shape[-1] else adjusted


def merged_weight(weight, a, b, scale):
    return (weight.float() + (b.float() @ a.float()) * scale).to(weight.dtype)


class CodaLayer(nn.Module):
    def __init__(self, raw, layer):
        super().__init__()
        self.layer = layer
        config = raw.config
        self.local = layer in config["local_layer_ids"]
        self.heads, self.kv_heads, self.dim = (
            config[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim")
        )
        self.rel = config["d_rel"]
        self.window = config["sliding_window_size"]
        self.rel_extent = self.window if self.local else config["rel_extent"]
        self.tau_floor, self.tau_alpha = config["log_scaling_n_floor"], config["log_scaling_alpha"]
        self.qk_threshold, self.rel_threshold = (
            config["qk_l2_clip_threshold"],
            config["rel_l2_clip_threshold"],
        )
        self.value_norm = config["use_value_norm_no_gamma"]
        self.topk, self.route_scale = config["num_experts_per_tok"], config["route_scale"]
        self.gate_cap, self.up_cap = config["mlp_gate_softcap"], config["mlp_up_softcap"]
        base = f"model.llm.layers.{layer}."
        packed = [raw.get(base + "attn." + name + ".weight") for name in ROLE_PROJS]
        self.splits = [w.shape[0] for w in packed]
        pad = (-sum(self.splits)) % 8
        if pad:
            packed.append(packed[0].new_zeros(pad, packed[0].shape[1]))
            self.splits.append(pad)
        self.qkv_proj = LoRALinear(torch.cat(packed), adapted_rows=sum(self.splits[:3]))
        self.o_proj = LoRALinear(raw.get(base + "attn.wo_ud.weight"))
        for attr, key in (
            ("q_scale", "attn.q_l2_clip.scale"),
            ("rel_scale", "attn.rel_l2_clip.scale"),
            ("rel_proj", "attn.rel_logits_proj.proj"),
            ("attn_conv", "attn_sconv.weight"),
            ("mlp_conv", "mlp_sconv.weight"),
            ("mlp_norm", "mlp_norm.weight"),
            ("router", "mlp.gate.weight"),
        ):
            self.register_buffer(attr, raw.get(base + key))
        self.register_buffer("router_bias", raw.get(base + "mlp.gate.bias", torch.float32))
        for stream in ("k", "v"):
            convname = "weight" if self.local else "static_w"
            self.register_buffer(stream + "_conv", raw.get(base + f"attn.{stream}_sconv.{convname}"))
            if not self.local:
                self.register_buffer(stream + "_dyn", raw.get(base + f"attn.{stream}_sconv.weight_proj"))
        norms = ("attn_norm",) if self.local else ("q_input_norm", "k_input_norm", "v_input_norm")
        for name in norms:
            self.register_buffer(name, raw.get(base + name + ".weight"))
        self.fmt = "nvfp4" if layer < 20 else "mxfp8"
        for name in ("w13", "w2"):
            weight, outer = raw.experts(base + f"mlp.experts.{name}", self.fmt)
            self.register_buffer(name, weight)
            self.register_buffer(name + "_outer", outer)
        self.register_buffer(
            "attn_query", raw.get(f"model.llm.attn_res.attn_queries.{layer - 1}", torch.float32)
        )
        self.register_buffer("mlp_query", raw.get(f"model.llm.attn_res.mlp_queries.{layer}", torch.float32))

    def attention(self, streams, positions):
        if self.local:
            q_src = k_src = v_src = rms(streams[0], self.attn_norm, dtype=self.attn_norm.dtype)
            q, k, v, rel, gate, sinks = self.qkv_proj(q_src).split(self.splits, dim=-1)[:6]
            k, v = conv(k, self.k_conv), conv(v, self.v_conv)
            tau = None
        else:
            norms = (self.q_input_norm, self.k_input_norm, self.v_input_norm)
            q_src, k_src, v_src = [
                rms(src, weight, dtype=weight.dtype) for src, weight in zip(streams, norms, strict=True)
            ]
            projected = self.qkv_proj(torch.cat((q_src, k_src, v_src))).chunk(3)
            q, _, _, rel, gate, sinks = projected[0].split(self.splits, dim=-1)[:6]
            k = projected[1].split(self.splits, dim=-1)[1]
            v = projected[2].split(self.splits, dim=-1)[2]
            k = conv(k, self.k_conv, bf16_linear(k_src, self.k_dyn).reshape(len(k), self.kv_heads, -1))
            v = conv(v, self.v_conv, bf16_linear(v_src, self.v_dyn).reshape(len(v), self.kv_heads, -1))
            tau = 1 + self.tau_alpha * ((positions + 1).float() / self.tau_floor).clamp_min(1).log()
        q = l2_clip(q.reshape(-1, self.heads, self.dim), self.qk_threshold, self.q_scale, tau)
        k = l2_clip(k.reshape(-1, self.kv_heads, self.dim), self.qk_threshold)
        v = v.reshape(-1, self.kv_heads, self.dim)
        if self.value_norm:
            v = rms(v)
        rel = l2_clip(rel.reshape(-1, self.heads, self.rel), self.rel_threshold, self.rel_scale, tau)
        rel = rel @ self.rel_proj
        span = positions[:, None] - positions[None, :]
        relative = rel.permute(1, 0, 2).gather(
            2, span.clamp(0, self.rel_extent - 1).expand(self.heads, -1, -1)
        )
        relative = relative.masked_fill(span >= self.rel_extent, 0)
        group = self.heads // self.kv_heads
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        # Softmax incorporates a zero-value sink with its own per-query logit.
        allowed = span >= 0
        if self.local:
            allowed = allowed & (span < self.window)
        score = torch.einsum("thd,shd->hts", q.float(), k.float()) * (self.dim**-0.5)
        score = (score + relative.float()).masked_fill(~allowed, -torch.inf)
        sinks = sinks.float().T.unsqueeze(-1)
        normalizer = torch.logaddexp(score.logsumexp(-1, keepdim=True), sinks)
        weighted = torch.einsum("hts,shd->thd", (score - normalizer).exp(), v.float())
        gated = weighted.flatten(1) * gate.float().sigmoid()
        return self.o_proj(gated.to(q.dtype))

    def moe(self, x):
        logits = fp32_linear(x, self.router)
        sigmoid = logits.sigmoid()
        native_weights = None
        if x.is_cuda:
            from sglang.kernels.ops.moe.inkling2_route import route_topk

            with torch.no_grad():
                _, ids, native_weights = route_topk(
                    logits[None], self.router_bias, self.topk, self.route_scale, logits.new_ones(())
                )
                ids = ids.long()
        else:
            ids = (sigmoid + self.router_bias).argsort(dim=-1, descending=True, stable=True)[:, : self.topk]
        weights = sigmoid.gather(1, ids)
        weights = weights * (self.route_scale / weights.sum(1, keepdim=True))
        if native_weights is not None:
            weights = straight_through(weights, native_weights)
        permutations = ids.flatten().argsort(stable=True)
        token_ids = permutations // self.topk
        expert_ids = ids.flatten()[permutations]
        counts = torch.bincount(ids.flatten(), minlength=self.w13.shape[0]).tolist()
        active = [i for i, count in enumerate(counts) if count]
        lengths = [counts[i] for i in active]
        source, outer = fake_quantize(x, self.fmt)
        routed = source[token_ids]
        up = torch.cat([fp32_linear(block, self.w13[i]) for i, block in zip(active, routed.split(lengths))])
        up = up * (outer[token_ids] * self.w13_outer[expert_ids, None])
        gate, values = up.unflatten(-1, (-1, 2)).unbind(-1)
        hidden = (
            self.gate_cap
            * (gate / self.gate_cap).tanh()
            * gate.sigmoid()
            * self.up_cap
            * (values / self.up_cap).tanh()
            * weights.flatten()[permutations, None]
        )
        # The fused native SwiGLU quantizer chooses scales before rounding.
        hidden, outer2 = fake_quantize(hidden, self.fmt)
        down = torch.cat([fp32_linear(block, self.w2[i]) for i, block in zip(active, hidden.split(lengths))])
        down = down * (outer2 * self.w2_outer[expert_ids, None])
        src = torch.empty_like(permutations)
        src[permutations] = torch.arange(len(permutations), device=permutations.device)
        return down[src].reshape(len(x), self.topk, -1).sum(1).to(x.dtype)

    def forward(self, partial, positions, *blocks):
        attention = conv(
            self.attention(residual_mix(blocks, partial, self.attn_query), positions), self.attn_conv
        )
        if self.layer % BLOCK_SIZE == 0:
            middle = residual_mix((*blocks, partial), attention, self.mlp_query)[0]
        else:
            middle = residual_mix(blocks, partial, self.mlp_query, addend=attention)[0]
        mlp = conv(self.moe(rms(middle, self.mlp_norm, dtype=self.mlp_norm.dtype)), self.mlp_conv)
        if self.layer % BLOCK_SIZE == 0:
            return attention + mlp
        return (partial.float() + attention.float() + mlp.float()).to(partial.dtype)


class DifferentiableInkling2Coda(nn.Module):
    def __init__(self, path, device="cuda", gradient_checkpointing=True):
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        with RawWeights(path, device) as raw:
            cfg = raw.config
            loop = cfg["loop_config"]
            layout = (
                loop["core_start"],
                loop["core_end"],
                cfg["num_hidden_layers"],
                cfg["hidden_size"],
                cfg["n_layers_per_attn_res_block"],
                cfg["attn_res_normalize_values"],
                cfg["sconv_kernel_size"],
                cfg["unpadded_vocab_size"],
                cfg["final_logit_softcapping"],
            )
            if layout != (6, 18, 24, 2304, BLOCK_SIZE, True, 4, VOCAB, SOFTCAP):
                raise ValueError(f"Unsupported varloop Coda layout {layout}")
            self.layers = nn.ModuleDict({str(i): CodaLayer(raw, i) for i in LAYERS})
            self.register_buffer("output_query", raw.get("model.llm.attn_res.output_query", torch.float32))
            self.register_buffer("norm", raw.get("model.llm.norm.weight"))
            self.register_buffer("unembed", raw.get("model.llm.unembed.weight"))

    def adapters(self):
        return {f"{i}.{name}": getattr(self.layers[str(i)], name) for i in LAYERS for name in PROJECTIONS}

    def forward(self, boundary, *, take=None, diagnostics=None):
        # The checkpoint specifies BF16 operands and FP32 reductions
        # independently. Preserve that split even under trainer autocast.
        with torch.autocast(device_type=self.norm.device.type, enabled=False):
            return self._forward(boundary, take, diagnostics)

    def _forward(self, boundary, take, diagnostics):
        blocks, partial, pos = boundary["blocks"], boundary["partial"], boundary["positions"]
        device = self.norm.device
        blocks = tuple(b.to(device, non_blocking=True) for b in blocks)
        partial, pos = partial.to(device, non_blocking=True), pos.to(device, non_blocking=True)
        for layer in self.layers.values():
            previous = partial
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                partial = checkpoint(layer, partial, pos, *blocks, use_reentrant=False)
            else:
                partial = layer(partial, pos, *blocks)
            if layer.layer % BLOCK_SIZE == 0:
                blocks = (*blocks, previous)
            if diagnostics is not None:
                diagnostics[str(layer.layer)] = partial.detach().cpu()
        hidden = rms(residual_mix(blocks, partial, self.output_query)[0], self.norm)
        if take is not None:
            hidden = hidden[take]
        projected = fp32_linear(hidden, self.unembed)
        logits = SOFTCAP * (projected / SOFTCAP).tanh()
        return logits.masked_fill(torch.arange(logits.shape[-1], device=device) >= VOCAB, -torch.inf)


def completion_loss(model, boundary, ids, prompt_length):
    if not 0 < prompt_length < len(ids) or max(ids) >= VOCAB:
        raise ValueError("Invalid completion slice or token vocabulary")
    # Rows t predict token t+1. Prompt labels are equivalent to -100 by omission.
    logits = model(boundary, take=slice(prompt_length - 1, len(ids) - 1))
    target = torch.as_tensor(ids[prompt_length:], dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, target, reduction="sum"), len(target)


def adapter_state(model):
    return {
        name: {"A": module.A.detach().cpu(), "B": module.B.detach().cpu()}
        for name, module in model.adapters().items()
    }


def install_adapter(model, state, *, merged=False):
    if state.keys() != model.adapters().keys():
        raise ValueError("Checkpoint does not contain exactly the twelve Coda projections")
    with torch.no_grad():
        for name, module in model.adapters().items():
            for letter in ("A", "B"):
                value = getattr(module, letter)
                incoming = state[name][letter]
                if incoming.shape != value.shape or incoming.dtype != torch.bfloat16:
                    raise ValueError(f"Wrong LoRA layout for {name}/{letter}")
                value.copy_(incoming)
            module.merged_forward = merged


def random_adapter(path):
    cfg = json.loads((path / "config.json").read_bytes())["text_config"]
    heads, kv, dim, hidden = (
        cfg[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim", "hidden_size")
    )
    widths = {"qkv_proj": (dim * (heads + 2 * kv), hidden), "o_proj": (hidden, heads * dim)}
    generator = torch.Generator(device="cpu").manual_seed(124)
    return {
        f"{i}.{name}": {
            "A": (torch.randn(RANK, cols, generator=generator) * 0.025).bfloat16(),
            "B": (torch.randn(rows, RANK, generator=generator) * 0.005).bfloat16(),
        }
        for i in LAYERS
        for name, (rows, cols) in widths.items()
    }


@torch.no_grad()
def merge_into_sglang(llm, state):
    if set(state) != {f"{layer}.{name}" for layer in LAYERS for name in PROJECTIONS}:
        raise ValueError("Expected all twelve Coda attention LoRA leaves")
    targets = []
    for layer in LAYERS:
        attn = llm.layers[layer].attn
        for name, native_name in PROJECTIONS.items():
            packed = getattr(attn, native_name).weight
            width = sum(attn.split_sizes[:3]) if name == "qkv_proj" else packed.shape[0]
            weight = packed[:width]
            a, b = (state[f"{layer}.{name}"][k] for k in ("A", "B"))
            if (
                weight.dtype != torch.bfloat16
                or a.dtype != weight.dtype
                or b.dtype != weight.dtype
                or a.shape != (RANK, weight.shape[1])
                or b.shape != (weight.shape[0], RANK)
                or not torch.isfinite(a).all()
                or not torch.isfinite(b).all()
            ):
                raise ValueError(f"Invalid native BF16 merge layout at L{layer}/{native_name}")
            targets.append((weight, a, b))
    for weight, a, b in targets:
        weight.copy_(merged_weight(weight, a.to(weight.device), b.to(weight.device), ALPHA / RANK))


def capture(engine, ids, *, parity=False):
    from sglang.srt.layers.dp_attention import set_is_extend_in_batch

    llm = engine.llm
    saved, layers, normalized = {}, {}, []

    def cpu(x):
        return x.detach().to("cpu", copy=True)

    def before_coda(_layer, args):
        state, positions, _ = args
        if saved or state.partial.dtype != torch.bfloat16 or len(state.partial) != len(ids):
            raise RuntimeError("L18 capture must see one complete BF16 prefill")
        saved.update(
            blocks=[cpu(x) for x in state.blocks], partial=cpu(state.partial), positions=cpu(positions)
        )

    def read_layer(index):
        def read(_layer, args, _output):
            layers[str(index)] = cpu(args[0].partial)

        return read

    with torch.inference_mode(), route_workaround(), ExitStack() as stack:
        stack.callback(llm.layers[18].register_forward_pre_hook(before_coda).remove)
        if parity:
            for layer in LAYERS:
                stack.callback(llm.layers[layer].register_forward_hook(read_layer(layer)).remove)
            stack.callback(
                llm.norm.register_forward_hook(lambda _, __, out: normalized.append(out.detach())).remove
            )
        batch = stack.enter_context(engine._prefill_batch(ids))
        if batch.extend_prefix_lens_cpu != [0]:
            raise RuntimeError("Cached prefixes invalidate frozen Coda inputs")
        set_is_extend_in_batch(True)
        result = engine.runner.forward(batch)
        if result.can_run_graph or not saved:
            raise RuntimeError("Missing eager L18 boundary")
        if parity:
            if len(normalized) != 1:
                raise RuntimeError("Expected one native final norm result")
            normed = normalized[0]
            processor = llm.logits_processor
            native_last = result.logits_output.next_token_logits[0]
            replayed = processor._compute_lm_head(normed[-1:], llm.lm_head)[0]
            native_valid = native_last[:VOCAB]
            replay_valid = replayed[:VOCAB]
            if not torch.equal(native_valid, replay_valid) or not torch.equal(
                native_valid.signbit(), replay_valid.signbit()
            ):
                max_error = (native_valid - replay_valid).abs().max().item()
                raise RuntimeError(f"Native terminal self-readout differs (max_abs_diff={max_error})")
            logits = processor._compute_lm_head(normed, llm.lm_head).float()
            logits[:, VOCAB:] = -torch.inf
            saved.update(native_logits=cpu(logits), layer_partials=layers, native_self_readout_max_abs=0.0)
    return saved


def compare_logits(expected, candidate, *, prompt_length=None):
    if expected.shape != candidate.shape or candidate.shape[-1] < VOCAB:
        raise ValueError("Parity logits have incompatible shapes")
    if (
        not torch.isneginf(expected[:, VOCAB:]).all()
        or not torch.isneginf(candidate[:, VOCAB:]).all()
        or not torch.isfinite(expected[:, :VOCAB]).all()
        or not torch.isfinite(candidate[:, :VOCAB]).all()
    ):
        raise RuntimeError("Unexpected infinite-logit mask")
    expected, candidate = expected[:, :VOCAB], candidate[:, :VOCAB]
    diff = (expected - candidate).abs()
    eq = expected.argmax(-1) == candidate.argmax(-1)
    start = max(0, (prompt_length - 1) if prompt_length is not None else 0)
    comp_eq = eq[start:]
    p_log = expected.log_softmax(-1)
    q_log = candidate.log_softmax(-1)
    kl = (p_log.exp() * (p_log - q_log)).sum(-1)
    return {
        "tokens": len(diff),
        "top1_equal": int(eq.sum()),
        "completion_tokens": len(comp_eq),
        "completion_top1_equal": int(comp_eq.sum()),
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": float(diff.max()),
        "mean_kl": float(kl.mean()),
        "completion_mean_kl": float(kl[start:].mean()),
    }


def parity_summary(comparisons):
    results = []
    for p in PARITY_PASSES:
        for mode in ("base", "merged"):
            rows = [row for row in comparisons if row["p"] == p and row["mode"] == mode]
            n = sum(row["tokens"] for row in rows)
            top1 = sum(row["top1_equal"] for row in rows) / n
            cn = sum(row.get("completion_tokens", row["tokens"]) for row in rows)
            ctop1 = sum(row.get("completion_top1_equal", row["top1_equal"]) for row in rows) / cn
            diff = math.fsum(row["mean_abs_diff"] * row["tokens"] for row in rows) / n
            kl = math.fsum(row.get("mean_kl", 0.0) * row["tokens"] for row in rows) / n
            results.append(
                {
                    "p": p,
                    "mode": mode,
                    "tokens": n,
                    "top1_agreement": top1,
                    "completion_tokens": cn,
                    "completion_top1_agreement": ctop1,
                    "mean_abs_diff": diff,
                    "mean_kl": kl,
                    "passed": top1 >= 0.95 and ctop1 >= 0.95 and diff < 0.25,
                }
            )
    return results


def run_parity_check(path, scratch, sequences, launch, publish):
    """Run native probes with isolated pass runtimes before replaying in PyTorch."""
    delta = random_adapter(path)
    atomic_torch(scratch / "parity_delta.pt", {"adapters": delta})
    for p in PARITY_PASSES:
        launch("parity_native", p)
    model = DifferentiableInkling2Coda(path, device="cuda", gradient_checkpointing=False)
    report = {"comparisons": [], "gradients": {}, "frozen_l18_max_abs_diff": 0.0}
    for p in PARITY_PASSES:
        for mode in ("base", "merged"):
            if mode == "merged":
                install_adapter(model, delta, merged=True)
            else:
                with torch.no_grad():
                    for module in model.adapters().values():
                        module.B.zero_()
                        module.merged_forward = False
            model.eval()
            for i in range(len(sequences)):
                artifact = torch.load(scratch / f"parity-{p}-{mode}-{i}.pt", weights_only=True)
                diagnostics = {}
                with torch.no_grad():
                    predicted = model(artifact, diagnostics=diagnostics).cpu()
                comparison = compare_logits(
                    artifact["native_logits"], predicted, prompt_length=sequences[i]["prompt_length"]
                )
                comparison.update(p=p, mode=mode, example=i, native_self_readout_max_abs=0.0)
                comparison["layer_partial_mean_abs"] = {
                    j: (value.float() - artifact["layer_partials"][j].float()).abs().mean().item()
                    for j, value in diagnostics.items()
                }
                report["comparisons"].append(comparison)
    model.train()
    with torch.no_grad():
        for module in model.adapters().values():
            module.B.zero_()
            module.merged_forward = False
    for i, sequence in enumerate(sequences):
        artifact = torch.load(scratch / f"parity-3-base-{i}.pt", weights_only=True)
        loss, count = completion_loss(model, artifact, sequence["ids"], sequence["prompt_length"])
        (loss / count).backward()
    for name, module in model.adapters().items():
        finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in (module.A, module.B))
        norm = module.B.grad.detach().float().norm().item() if module.B.grad is not None else 0.0
        report["gradients"][name] = {"finite": finite, "B_grad_norm": norm}
    report["gates"] = parity_summary(report["comparisons"])
    report["passed"] = all(gate["passed"] for gate in report["gates"]) and all(
        v["finite"] and v["B_grad_norm"] > 0 for v in report["gradients"].values()
    )
    publish(report)
    if not report["passed"]:
        raise RuntimeError("Coda parity gate failed. See coda_parity.json for token and layer diagnostics.")
    return report


def atomic_torch(path, value):
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        torch.save(value, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def equal_bits(left, right):
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
    )


def assert_frozen_boundary(base, merged):
    left = (*base["blocks"], base["partial"], base["positions"])
    right = (*merged["blocks"], merged["partial"], merged["positions"])
    if len(left) != len(right) or any(not equal_bits(a, b) for a, b in zip(left, right, strict=True)):
        raise RuntimeError("Native Coda merge changed the frozen L18 input bits")


def route_workaround():
    # Only this scoped route.cuh fallback is shared with the historical runner.
    from core.native import inkling_route_workaround

    return inkling_route_workaround("varloop")


def require_gpu():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("E08 requires one visible CUDA GPU in the Inkling SGLang image")


def native_engine(path=None, passes=3):
    from core.native import PrefillEngine

    require_gpu()
    path = path or MODEL_REGISTRY["varloop"].path
    with route_workaround():
        engine = PrefillEngine("varloop", path, passes, 1024)
    assert_uncached_engine(engine, "inkling")
    return engine


def launch_scheduler(*args, **kwargs):
    from sglang.srt.entrypoints.engine import run_scheduler_process

    with route_workaround():
        return run_scheduler_process(*args, **kwargs)


def launch_merged_scheduler(*args, checkpoint_state=None, **kwargs):
    from sglang.srt.models.inkling2 import Inkling2ForConditionalGeneration

    saved = checkpoint_state
    if saved is None:
        saved = torch.load(os.environ[MERGE_ENV], map_location="cpu", weights_only=True)
    if (saved["rank"], saved["alpha"]) != (RANK, ALPHA):
        raise ValueError("Unexpected E08 LoRA rank or scale")
    original = Inkling2ForConditionalGeneration.post_load_weights

    def post_load(model):
        original(model)
        if model.llm is not None:
            merge_into_sglang(model.llm, saved["adapters"])

    with patch.object(Inkling2ForConditionalGeneration, "post_load_weights", post_load):
        return launch_scheduler(*args, **kwargs)


class MergedSGLang:
    """Native greedy and teacher-forced decoding, with an optional frozen Coda adapter."""

    def __init__(
        self,
        path,
        passes,
        codec,
        checkpoint_path=None,
        *,
        checkpoint_state=None,
        context=1024,
        concurrency=16,
    ):
        from sglang.srt.entrypoints.engine import Engine

        require_gpu()
        if checkpoint_state is not None:
            if checkpoint_path is not None:
                raise ValueError("Provide either an E08 checkpoint path or a loaded checkpoint")
            scheduler = partial(launch_merged_scheduler, checkpoint_state=checkpoint_state)
        else:
            scheduler = launch_merged_scheduler if checkpoint_path else launch_scheduler

        class RoutedEngine(Engine):
            run_scheduler_process_func = staticmethod(scheduler)

        args = uncached_sglang_args()
        self.codec = codec
        self.context = context
        self.choices = choice_token_ids(codec, range(1000))
        self.refusal_ids = refusal_token_ids(codec, self.choices)
        self.selected_ids = sorted({t for ids in self.choices.values() for t in ids} | set(self.refusal_ids))
        self.stop_ids = []
        for marker in (data.END, data.EOS, "<|endoftext|>"):
            mark = encode(codec, marker)
            if len(mark) != 1:
                raise ValueError(f"Expected a native stop token for {marker}")
            self.stop_ids.extend(mark)
        previous = os.environ.get(MERGE_ENV)
        try:
            if checkpoint_path:
                os.environ[MERGE_ENV] = str(checkpoint_path)
            self.engine = RoutedEngine(
                model_path=str(path),
                tp_size=1,
                ep_size=1,
                dtype="bfloat16",
                context_length=self.context,
                attention_backend="fa4",
                bf16_gemm_backend="torch",
                page_size=128,
                mem_fraction_static=0.80,
                max_running_requests=concurrency,
                disable_radix_cache="--disable-radix-cache" in args,
                chunked_prefill_size=int(args[args.index("--chunked-prefill-size") + 1]),
                disable_multimodal=True,
                inkling2_loop_num_passes=passes,
            )
        finally:
            if previous is None:
                os.environ.pop(MERGE_ENV, None)
            else:
                os.environ[MERGE_ENV] = previous

    def close(self):
        self.engine.shutdown()

    def generate(self, prompts, cap, *, stops=()):
        if not prompts:
            return []
        if any(not ids or len(ids) + cap > self.context for ids in prompts):
            raise ValueError("E08 request exceeds the decode context")
        outputs = self.engine.generate(
            input_ids=prompts,
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": cap,
                "stop": list(stops),
                "stop_token_ids": self.stop_ids,
                "skip_special_tokens": False,
                "no_stop_trim": True,
                "ignore_eos": False,
            },
        )
        results = []
        for _prompt, output in zip(prompts, outputs, strict=True):
            reason = output["meta_info"]["finish_reason"]
            if reason["type"] not in ("stop", "length"):
                raise RuntimeError(f"SGLang generation failed: {reason}")
            ids = list(output["output_ids"])
            # Native stop IDs are excluded from the resumed thinking context.
            if ids and ids[-1] in self.stop_ids:
                ids.pop()
            text = decode(self.codec, ids)
            cuts = [text.index(s) for s in stops if s in text]
            if cuts:
                retained = text[: min(cuts)]
                # Keep sampled token IDs before the text stop. Re-encode only
                # a partial token if the stop starts inside it.
                while ids and not retained.startswith(decode(self.codec, ids)):
                    ids.pop()
                tail = retained[len(decode(self.codec, ids)) :]
                ids.extend(encode(self.codec, tail))
            results.append((ids, reason["type"]))
        return results

    def teacher(self, prompts, targets):
        if any(
            len(ids) + len(target) + 1 > self.context for ids, target in zip(prompts, targets, strict=True)
        ):
            raise ValueError("E08 teacher-forced request exceeds the decode context")
        # Every gold is one token. Its teacher-forced logp is exactly the
        # selected-token logp for the next position of this fixed context.
        outputs = self.engine.generate(
            input_ids=prompts,
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": 1,
                "ignore_eos": True,
                "skip_special_tokens": False,
            },
            token_ids_logprob=self.selected_ids,
            return_logprob=True,
        )
        results = []
        for target, output in zip(targets, outputs, strict=True):
            (gold_token,) = target
            metadata = output["meta_info"]
            (entries,) = metadata["output_token_ids_logprobs"]
            scores = {t: v for v, t, *_ in entries}
            sampled_score, sampled_token, *_ = metadata["output_token_logprobs"][0]
            scores[sampled_token] = sampled_score
            if any(
                t not in scores or not math.isfinite(scores[t]) or scores[t] > 0.0001
                for t in self.selected_ids
            ):
                raise RuntimeError("Missing or invalid exact answer-position log probabilities")
            logits = np.full(VOCAB, -np.inf, dtype=np.float64)
            logits[self.selected_ids] = [min(0.0, scores[t]) for t in self.selected_ids]
            gold = int(decode(self.codec, target))
            results.append(
                {
                    "logp_gold": float(logits[gold_token]),
                    "choice_gold": gold,
                    **score_logits(logits, self.choices, gold, self.refusal_ids),
                }
            )
        return results
