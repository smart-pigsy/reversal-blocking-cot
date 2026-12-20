"""Dory decoder, residual probes and offline checkpoint loading."""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import math
import os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from core.engine import MODEL_ROOT
from core.prompt import assert_empty_thinking

DORY_EPS = 1e-6
DORY = Path(os.environ.get("RB_DORY", MODEL_ROOT / "dory_4b")).expanduser().resolve()


def justnorm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """nGPT normalization: x * rsqrt(sum(x^2) + 1e-6) with fp32 accumulation."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).sum(dim=dim, keepdim=True) + DORY_EPS)
    return y.to(x.dtype)


def slerp_norm(a: torch.Tensor, b: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
    ya, yb = justnorm(a).float(), justnorm(b).float()
    return justnorm(ya + lr.float() * (yb - ya)).to(a.dtype)


def slerp_alpha(a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, alpha_scale: float) -> torch.Tensor:
    return slerp_norm(a, b, (alpha.float() * alpha_scale).abs())


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    b, kv_heads, seq_len, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(b, kv_heads, n_rep, seq_len, head_dim)
        .reshape(b, kv_heads * n_rep, seq_len, head_dim)
    )


def _apply_neox_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """NeoX-style rotary embedding. q, k: [B, T, H, D]; cos, sin: [1, T, 1, rot_dim//2]."""
    rot_dim = cos.shape[-1] * 2
    if rot_dim == q.shape[-1]:
        q_rot, k_rot = q, k
        q_pass = k_pass = None
    else:
        q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
        k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]

    def rotate(x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        x1, x2 = xf.chunk(2, dim=-1)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return torch.cat((o1, o2), dim=-1).to(dtype)

    q_out = rotate(q_rot)
    k_out = rotate(k_rot)
    if q_pass is not None:
        q_out = torch.cat((q_out, q_pass), dim=-1)
        k_out = torch.cat((k_out, k_pass), dim=-1)
    return q_out, k_out


@dataclass
class DoryConfig:
    vocab_size: int = 131072
    hidden_size: int = 2560
    num_hidden_layers: int = 72
    intermediate_size: int = 7168
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = False
    ngpt_alpha_init: float = 0.05
    attention_output_gate_logit_scale_init: float | None = None
    mlp_bias: bool = False
    attention_bias: bool = False
    n_input_layers: int = 16
    n_recurrent_layers: int = 40
    n_output_layers: int = 16
    n_recurrent_loops: int = 2
    recurrent_kv_cache_mode: str = "per_loop"
    hidden_act: str = "silu"
    initializer_range: float = 0.0177
    sliding_window: int = 1024
    rope_parameters: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 1.0},
            "full_attention": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 1.0},
        }
    )
    layer_types: list[str] = field(default_factory=list)
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.n_recurrent_loops < 1:
            raise ValueError(f"n_recurrent_loops must be >= 1, got {self.n_recurrent_loops}")
        if self.n_input_layers + self.n_recurrent_layers + self.n_output_layers != self.num_hidden_layers:
            raise ValueError(
                "n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers"
            )
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(f"Expected {self.num_hidden_layers} layer_types, got {len(self.layer_types)}")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

    @classmethod
    def from_json(cls, path: str | Path) -> "DoryConfig":
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)


class DoryRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float, partial_rotary_factor: float = 1.0):
        super().__init__()
        self.rot_dim = int(round(head_dim * partial_rotary_factor))
        inv_freq = 1.0 / (
            float(rope_theta) ** (torch.arange(0, self.rot_dim, 2, dtype=torch.float32) / self.rot_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device))
        return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]


class DoryAttention(nn.Module):
    """GQA attention with NeoX RoPE, post-RoPE nGPT qk-norm, sigmoid output gate, and justnorm."""

    def __init__(self, config: DoryConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(self.hidden_size, self.q_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_size, bias=config.attention_bias)
        self.g_proj = nn.Linear(self.hidden_size, self.q_size, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.q_size, self.hidden_size, bias=config.attention_bias)

        self.sqk = nn.Parameter(torch.empty(self.q_size))
        self.s_gate = nn.Parameter(torch.empty(self.q_size))
        std = config.initializer_range
        self._sqk_factor = self.head_dim**0.5 / std
        g0 = config.attention_output_gate_logit_scale_init
        if g0 is None:
            g0 = config.hidden_size**0.5
        self._s_gate_factor = g0**0.5 / std

        self.layer_type = config.layer_types[layer_idx]
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        rope_cfg = config.rope_parameters[self.layer_type]
        self.rotary_emb = DoryRotaryEmbedding(
            self.head_dim,
            rope_theta=rope_cfg["rope_theta"],
            partial_rotary_factor=rope_cfg.get("partial_rotary_factor", 1.0),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
        *,
        return_attn_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        gate = self.g_proj(hidden_states)

        q, k = _apply_neox_rope(q, k, cos, sin)

        # nGPT qk-norm AFTER RoPE
        sqk = (self.sqk.float() * self._sqk_factor).view(1, 1, self.num_heads, self.head_dim)
        q = (sqk.square() * justnorm(q).float()).to(q.dtype)
        k = justnorm(k)

        q_t = q.transpose(1, 2)  # [B, H, T, D]
        k_t = _repeat_kv(k.transpose(1, 2), self.num_kv_groups)
        v_t = _repeat_kv(v.transpose(1, 2), self.num_kv_groups)

        attn_weights: torch.Tensor | None = None
        if return_attn_weights:
            scores = torch.matmul(q_t.float(), k_t.float().transpose(-2, -1)) * self.scale
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask.float()
            attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32)
            out = torch.matmul(attn_weights.to(v_t.dtype), v_t)
        else:
            out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, scale=self.scale)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.q_size)

        # Output gate (sigmoid, pre-o_proj), then fngpt justnorm over q_size
        sg = (self.s_gate.float() * self._s_gate_factor).square()
        out = (out.float() * torch.sigmoid(gate.float() * sg)).to(out.dtype)
        out = justnorm(out)
        proj = self.o_proj(out)
        if return_attn_weights:
            assert attn_weights is not None
            return proj, attn_weights
        return proj


class DoryMLP(nn.Module):
    """SwiGLU with nGPT suv scaling and fngpt justnorm."""

    def __init__(self, config: DoryConfig):
        super().__init__()
        self.ffn = config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, self.ffn, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.hidden_size, self.ffn, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.ffn, config.hidden_size, bias=config.mlp_bias)
        self.suv_gate = nn.Parameter(torch.empty(self.ffn))
        self.suv_up = nn.Parameter(torch.empty(self.ffn))
        self._suv_factor = config.hidden_size**0.5

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(hidden_states)
        u = self.up_proj(hidden_states)
        g = (g.float() * (self.suv_gate.float() * self._suv_factor)).to(g.dtype)
        u = (u.float() * (self.suv_up.float() * self._suv_factor)).to(u.dtype)
        m = (F.silu(g.float()) * u.float()).to(hidden_states.dtype)
        m = justnorm(m)
        return self.down_proj(m)


class DoryDecoderLayer(nn.Module):
    """Single physical sublayer (attention OR mlp) with nGPT slerp residual."""

    def __init__(self, config: DoryConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_attention = self.layer_type != "mlp"
        self._alpha_scale = config.ngpt_alpha_init / config.initializer_range
        if self.is_attention:
            self.mixer = DoryAttention(config, layer_idx)
            self.attn_alpha = nn.Parameter(torch.empty(config.hidden_size))
        else:
            self.mixer = DoryMLP(config)
            self.mlp_alpha = nn.Parameter(torch.empty(config.hidden_size))

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        *,
        return_attn_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.is_attention:
            if return_attn_weights:
                out, attn_w = self.mixer(hidden_states, cos, sin, attn_mask, return_attn_weights=True)
                return slerp_alpha(hidden_states, out, self.attn_alpha, self._alpha_scale), attn_w
            out = self.mixer(hidden_states, cos, sin, attn_mask)
            return slerp_alpha(hidden_states, out, self.attn_alpha, self._alpha_scale)
        out = self.mixer(hidden_states)
        return slerp_alpha(hidden_states, out, self.mlp_alpha, self._alpha_scale)


def _dory_masks_and_rope(
    layers: nn.ModuleList,
    seq_len: int,
    device: torch.device,
    sliding_window: int | None,
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    pos = torch.arange(seq_len, device=device)
    q_pos = pos[:, None]
    k_pos = pos[None, :]
    full_mask = (k_pos <= q_pos)[None, None, :, :]
    if sliding_window is not None:
        sliding_mask = ((k_pos <= q_pos) & (k_pos > q_pos - sliding_window))[None, None, :, :]
    else:
        sliding_mask = full_mask
    masks = {"full_attention": full_mask, "sliding_attention": sliding_mask}
    rope_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for layer in layers:
        if layer.is_attention and layer.layer_type not in rope_cache:
            rope_cache[layer.layer_type] = layer.mixer.rotary_emb(seq_len, device)
    return masks, rope_cache


class DoryBackbone(nn.Module):
    def __init__(self, config: DoryConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DoryDecoderLayer(config, i) for i in range(config.num_hidden_layers)])

    def _run_layer(
        self,
        layer: DoryDecoderLayer,
        h: torch.Tensor,
        masks: dict[str, torch.Tensor],
        rope_cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
        *,
        return_attn_weights: bool = False,
    ):
        if layer.is_attention:
            cos, sin = rope_cache[layer.layer_type]
            return layer(
                h,
                cos=cos,
                sin=sin,
                attn_mask=masks[layer.layer_type],
                return_attn_weights=return_attn_weights,
            )
        return layer(h)

    def forward(self, input_ids: torch.Tensor, num_loops: int | None = None) -> torch.Tensor:
        loops = self.config.n_recurrent_loops if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")
        seq_len = input_ids.shape[1]
        masks, rope_cache = _dory_masks_and_rope(
            self.layers, seq_len, input_ids.device, self.config.sliding_window
        )
        n_in, n_rec = self.config.n_input_layers, self.config.n_recurrent_layers
        h = self.embeddings(input_ids)
        for layer in self.layers[:n_in]:
            h = self._run_layer(layer, h, masks, rope_cache)
        input_h = h
        state = input_h
        for _ in range(loops):
            h = justnorm(state + input_h)
            for layer in self.layers[n_in : n_in + n_rec]:
                h = self._run_layer(layer, h, masks, rope_cache)
            state = justnorm(h)
        h = state
        for layer in self.layers[n_in + n_rec :]:
            h = self._run_layer(layer, h, masks, rope_cache)
        return h


class DoryForCausalLM(nn.Module):
    def __init__(self, config: DoryConfig):
        super().__init__()
        self.config = config
        self.backbone = DoryBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.logit_scale = nn.Parameter(torch.empty(config.vocab_size))

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hidden_states, self.lm_head.weight).float()
        return logits * (self.lm_head.logit_scale.float() / self.config.initializer_range)

    def forward(self, input_ids: torch.Tensor, num_loops: int | None = None) -> torch.Tensor:
        h = self.backbone(input_ids, num_loops=num_loops)
        return self.compute_logits(h)

    @classmethod
    def from_pretrained_dir(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "DoryForCausalLM":
        from safetensors.torch import load_file

        directory = Path(model_dir)
        config = DoryConfig.from_json(directory / "config.json")
        with torch.device("meta"):
            model = cls(config)
        param_names = set(dict(model.named_parameters()).keys())
        state_dict: dict[str, torch.Tensor] = {}
        shard_files = sorted(directory.glob("*.safetensors"))
        if not shard_files:
            raise FileNotFoundError(f"No .safetensors files in {directory}")
        for shard in shard_files:
            tensors = load_file(str(shard), device="cpu")
            for k, v in tensors.items():
                if k in state_dict:
                    raise ValueError(f"Duplicate tensor {k} across shards")
                state_dict[k] = v.to(dtype=dtype)
        loaded_names = set(state_dict.keys())
        missing = sorted(param_names - loaded_names)
        unexpected = sorted(loaded_names - param_names)
        if missing or unexpected:
            raise RuntimeError(
                f"Dory weight mismatch: missing={missing[:10]} ({len(missing)}), "
                f"unexpected={unexpected[:10]} ({len(unexpected)})"
            )
        model.load_state_dict(state_dict, strict=True, assign=True)
        # Re-materialize non-persistent RoPE buffers (created on meta device)
        for layer in model.backbone.layers:
            if layer.is_attention:
                rope_cfg = config.rope_parameters[layer.layer_type]
                layer.mixer.rotary_emb = DoryRotaryEmbedding(
                    config.head_dim,
                    rope_theta=rope_cfg["rope_theta"],
                    partial_rotary_factor=rope_cfg.get("partial_rotary_factor", 1.0),
                )
        model.to(device=device)
        model.eval()
        return model


# ---------------------------------------------------------------------------
# Unified LoopedModelAdapter interface
# ---------------------------------------------------------------------------


class LoopedModelAdapter:
    """Common zero-cache forward, greedy generation, full topology & surgery API."""

    def __init__(
        self,
        model_key: str,
        family: str,
        model: nn.Module,
        *,
        default_loops: int,
        pad_token_id: int = 0,
        stop_token_ids: tuple[int, ...] = (),
    ):
        self.model_key = model_key
        self.family = family
        self.model = model
        self.default_loops = int(default_loops)
        self.pad_token_id = int(pad_token_id)
        self.stop_token_ids = tuple(dict.fromkeys(int(t) for t in stop_token_ids if t is not None))

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def resolve_loops(self, num_loops: int | None) -> int:
        loops = self.default_loops if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")
        return loops

    def default_cut_names(self, num_loops: int | None = None) -> tuple[str, ...]:
        raise NotImplementedError

    def forward_last_logits(
        self,
        input_ids: torch.Tensor,
        lengths: list[int] | torch.Tensor,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def extract_full_topology(
        self,
        input_ids_1d: list[int] | torch.Tensor,
        slot_indices: list[int] | tuple[int, ...],
        num_loops: int | None = None,
    ) -> tuple[torch.Tensor, list[dict[str, Any]], np.ndarray]:
        raise NotImplementedError

    def _forward_to_cut(
        self, input_ids_1d: torch.Tensor, cut_name: str, num_loops: int
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        raise NotImplementedError

    def _forward_from_cut(
        self, hidden_states: torch.Tensor, ctx: dict[str, Any], cut_name: str, num_loops: int
    ) -> torch.Tensor:
        raise NotImplementedError

    @torch.inference_mode()
    def greedy_generate(
        self,
        input_ids: torch.Tensor,
        lengths: list[int] | torch.Tensor,
        max_new_tokens: int,
        num_loops: int | None = None,
        stop_token_ids: list[int] | tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        lens = [int(x) for x in (lengths.tolist() if isinstance(lengths, torch.Tensor) else lengths)]
        bsz = len(lens)
        stop_set = set(self.stop_token_ids if stop_token_ids is None else stop_token_ids)
        pad_out = self.stop_token_ids[0] if self.stop_token_ids else self.pad_token_id
        seqs = [input_ids[b, : lens[b]].tolist() for b in range(bsz)]
        gen: list[list[int]] = [[] for _ in range(bsz)]
        done = [False] * bsz
        first_logits: torch.Tensor | None = None

        for step in range(max_new_tokens):
            active = [b for b in range(bsz) if not done[b]]
            if not active:
                break
            cur_lens = [len(seqs[b]) for b in active]
            max_len = max(cur_lens)
            batch_ids = torch.full((len(active), max_len), self.pad_token_id, dtype=torch.long)
            for row_i, b in enumerate(active):
                batch_ids[row_i, : cur_lens[row_i]] = torch.tensor(seqs[b], dtype=torch.long)
            logits = self.forward_last_logits(batch_ids, cur_lens, num_loops=num_loops)
            if step == 0:
                first_logits = logits.detach().cpu().float()
            next_toks = logits.argmax(dim=-1).tolist()
            for row_i, b in enumerate(active):
                tok = int(next_toks[row_i])
                gen[b].append(tok)
                seqs[b].append(tok)
                if tok in stop_set:
                    done[b] = True

        assert first_logits is not None
        gen_tensor = torch.full((bsz, max_new_tokens), pad_out, dtype=torch.long)
        for b in range(bsz):
            for j, tok in enumerate(gen[b]):
                gen_tensor[b, j] = tok
        return first_logits, gen_tensor

    @torch.inference_mode()
    def run_residual_surgery(
        self,
        recip_ids_1d: list[int] | torch.Tensor,
        donor_ids_1d: list[int] | torch.Tensor,
        cut_name: str,
        mode: str,
        *,
        max_new_tokens: int = 6,
        num_loops: int | None = None,
        stop_token_ids: list[int] | tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, list[int]]:
        if mode not in ("self_check", "swap_last2", "swap_prompt_only"):
            raise ValueError(f"Unknown surgery mode {mode!r}")
        loops = self.resolve_loops(num_loops)
        recip_list = list(recip_ids_1d.tolist() if isinstance(recip_ids_1d, torch.Tensor) else recip_ids_1d)
        donor_list = list(donor_ids_1d.tolist() if isinstance(donor_ids_1d, torch.Tensor) else donor_ids_1d)
        if len(recip_list) != len(donor_list) or len(recip_list) < 2:
            raise ValueError(
                f"Surgery requires equal-length sequences >= 2, got {len(recip_list)} vs {len(donor_list)}"
            )
        seq_len = len(recip_list)
        r_tensor = torch.tensor(recip_list, dtype=torch.long, device=self.device).unsqueeze(0)
        h_r, ctx_r = self._forward_to_cut(r_tensor, cut_name, loops)
        if mode == "self_check":
            h_mix_prefix = h_r.clone()
        else:
            d_tensor = torch.tensor(donor_list, dtype=torch.long, device=self.device).unsqueeze(0)
            h_d, _ = self._forward_to_cut(d_tensor, cut_name, loops)
            if mode == "swap_last2":
                h_mix_prefix = h_r.clone()
                h_mix_prefix[:, -2:, :] = h_d[:, -2:, :]
            else:  # swap_prompt_only
                h_mix_prefix = h_r.clone()
                h_mix_prefix[:, :-2, :] = h_d[:, :-2, :]

        logits_last = self._forward_from_cut(h_mix_prefix, ctx_r, cut_name, loops)
        first_logits = logits_last[0].detach().cpu().float()
        stop_set = set(self.stop_token_ids if stop_token_ids is None else stop_token_ids)
        gen_ids: list[int] = [int(first_logits.argmax().item())]

        if max_new_tokens > 1 and gen_ids[0] not in stop_set:
            cur_list = list(recip_list) + [gen_ids[0]]
            for _ in range(1, max_new_tokens):
                cur_tensor = torch.tensor(cur_list, dtype=torch.long, device=self.device).unsqueeze(0)
                h_cur, ctx_cur = self._forward_to_cut(cur_tensor, cut_name, loops)
                h_cur = h_cur.clone()
                h_cur[:, :seq_len, :] = h_mix_prefix
                step_logits = self._forward_from_cut(h_cur, ctx_cur, cut_name, loops)[0]
                nxt = int(step_logits.argmax().item())
                gen_ids.append(nxt)
                cur_list.append(nxt)
                if nxt in stop_set:
                    break
        return first_logits, gen_ids


def _pick_last_hidden(hidden_all: torch.Tensor, lengths: list[int] | torch.Tensor) -> torch.Tensor:
    lens = [int(x) for x in (lengths.tolist() if isinstance(lengths, torch.Tensor) else lengths)]
    idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=hidden_all.device)
    batch_idx = torch.arange(len(lens), dtype=torch.long, device=hidden_all.device)
    return hidden_all[batch_idx, idx]


def _make_attention_mask(
    lengths: list[int] | torch.Tensor, max_len: int, device: torch.device
) -> torch.Tensor:
    lens = [int(x) for x in (lengths.tolist() if isinstance(lengths, torch.Tensor) else lengths)]
    mask = torch.zeros((len(lens), max_len), dtype=torch.long, device=device)
    for i, l in enumerate(lens):
        mask[i, :l] = 1
    return mask


def _extract_slots(hidden_3d: torch.Tensor, slot_indices: list[int]) -> np.ndarray:
    # hidden_3d: [1, T, D]
    return hidden_3d[0, slot_indices, :].detach().float().cpu().numpy()


# ---------------------------------------------------------------------------
# White-box autopsy helpers (attention shares, table AUROC, filler NLL, Brauer)
# ---------------------------------------------------------------------------


class DoryAdapter(LoopedModelAdapter):
    def __init__(
        self, model_key: str, model: DoryForCausalLM, *, pad_token_id: int = 11, stop_token_ids=(11,)
    ):
        super().__init__(
            model_key,
            "dory",
            model,
            default_loops=model.config.n_recurrent_loops,
            pad_token_id=pad_token_id,
            stop_token_ids=stop_token_ids,
        )

    def default_cut_names(self, num_loops: int | None = None) -> tuple[str, ...]:
        return ("core_exit",)

    @torch.inference_mode()
    def forward_last_logits(self, input_ids, lengths, num_loops=None) -> torch.Tensor:
        loops = self.resolve_loops(num_loops)
        ids = input_ids.to(self.device)
        hidden_all = self.model.backbone(ids, num_loops=loops)
        h_last = _pick_last_hidden(hidden_all, lengths)
        return self.model.compute_logits(h_last)

    @torch.inference_mode()
    def extract_full_topology(self, input_ids_1d, slot_indices, num_loops=None):
        loops = self.resolve_loops(num_loops)
        slots = [int(s) for s in slot_indices]
        ids = torch.as_tensor(input_ids_1d, dtype=torch.long, device=self.device).unsqueeze(0)
        bb = self.model.backbone
        cfg = bb.config
        n_in, n_rec = cfg.n_input_layers, cfg.n_recurrent_layers
        masks, rope_cache = _dory_masks_and_rope(bb.layers, ids.shape[1], self.device, cfg.sliding_window)

        visits: list[dict[str, Any]] = []
        captured: list[np.ndarray] = []

        def rec(stage: str, pass_idx: int, layer_idx: int, name: str, tensor: torch.Tensor) -> None:
            visits.append(
                {
                    "visit_idx": len(visits),
                    "stage": stage,
                    "pass_idx": pass_idx,
                    "layer_idx": layer_idx,
                    "name": name,
                }
            )
            captured.append(_extract_slots(tensor, slots))

        h = bb.embeddings(ids)
        rec("emb", 0, -1, "emb", h)
        for i in range(n_in):
            h = bb._run_layer(bb.layers[i], h, masks, rope_cache)
            st = "prelude_exit" if i == n_in - 1 else "prelude"
            rec(st, 0, i, f"prelude_L{i}", h)
        input_h = h
        state = input_h
        for p in range(1, loops + 1):
            h = justnorm(state + input_h)
            rec("reinject", p, -1, f"reinject_p{p}", h)
            for i in range(n_in, n_in + n_rec):
                h = bb._run_layer(bb.layers[i], h, masks, rope_cache)
                if i == n_in + n_rec - 1:
                    state = justnorm(h)
                    rec("core_exit", p, i, f"core_p{p}_L{i}", state)
                else:
                    rec("core", p, i, f"core_p{p}_L{i}", h)
        h = state
        for i in range(n_in + n_rec, cfg.num_hidden_layers):
            h = bb._run_layer(bb.layers[i], h, masks, rope_cache)
            st = "coda_exit" if i == cfg.num_hidden_layers - 1 else "coda"
            rec(st, loops, i, f"coda_L{i}", h)
        logits_last = self.model.compute_logits(h[:, -1])[0].detach().cpu().float()
        return logits_last, visits, np.stack(captured, axis=0)

    def _forward_to_cut(self, input_ids_1d: torch.Tensor, cut_name: str, num_loops: int):
        if cut_name != "core_exit":
            raise ValueError(f"Unsupported Dory cut_name {cut_name!r}")
        bb = self.model.backbone
        cfg = bb.config
        n_in, n_rec = cfg.n_input_layers, cfg.n_recurrent_layers
        masks, rope_cache = _dory_masks_and_rope(
            bb.layers, input_ids_1d.shape[1], self.device, cfg.sliding_window
        )
        h = bb.embeddings(input_ids_1d)
        for layer in bb.layers[:n_in]:
            h = bb._run_layer(layer, h, masks, rope_cache)
        input_h = h
        state = input_h
        for _ in range(num_loops):
            h = justnorm(state + input_h)
            for layer in bb.layers[n_in : n_in + n_rec]:
                h = bb._run_layer(layer, h, masks, rope_cache)
            state = justnorm(h)
        return state, {"masks": masks, "rope_cache": rope_cache}

    def _forward_from_cut(
        self, hidden_states: torch.Tensor, ctx: dict[str, Any], cut_name: str, num_loops: int
    ):
        if cut_name != "core_exit":
            raise ValueError(f"Unsupported Dory cut_name {cut_name!r}")
        bb = self.model.backbone
        cfg = bb.config
        h = hidden_states
        for layer in bb.layers[cfg.n_input_layers + cfg.n_recurrent_layers :]:
            h = bb._run_layer(layer, h, ctx["masks"], ctx["rope_cache"])
        return self.model.compute_logits(h[:, -1])


def load_tokenizer_for_model(
    model_key: str, model_dir: str | Path, *, fallback_tok_dir: str | Path | None = None
):
    """Load a local fast tokenizer."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    directory = Path(model_dir)
    if model_key == "dory_4b":
        # Avoid AutoConfig failing on model_type='dory'
        return PreTrainedTokenizerFast.from_pretrained(str(directory), local_files_only=True)
    return AutoTokenizer.from_pretrained(str(directory), local_files_only=True)


def stop_tokens_for_model(model_key: str, tokenizer, config=None) -> tuple[int, ...]:
    ids: list[int] = []
    for obj in (config, tokenizer):
        if obj is None:
            continue
        eos = getattr(obj, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            ids.extend(int(x) for x in eos if x is not None)
        elif eos is not None:
            ids.append(int(eos))
    for tag in ("<|im_end|>", "<|endoftext|>", "</s>"):
        tid = tokenizer.convert_tokens_to_ids(tag) if hasattr(tokenizer, "convert_tokens_to_ids") else None
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -999):
            ids.append(tid)
    return tuple(dict.fromkeys(ids))


def load_model_and_tokenizer(model_key, *, local_dir=DORY, device="cuda", dtype=torch.bfloat16):
    model_dir = Path(local_dir)
    tokenizer = load_tokenizer_for_model(model_key, model_dir)
    model = DoryForCausalLM.from_pretrained_dir(model_dir, device=device, dtype=dtype)
    stops = stop_tokens_for_model(model_key, tokenizer)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stops[0]
    return DoryAdapter(model_key, model, pad_token_id=pad, stop_token_ids=stops), tokenizer, model_dir


def _user_text(item: dict[str, Any], statement: str) -> str:
    return f"Give {item['answer_spec']}.\n\nProblem: {statement}"


def _render_chat_or_base(
    model_key: str,
    tokenizer,
    system_text: str,
    demo_pairs: list[tuple[str, str]],
    final_user: str,
    cue: str,
) -> str:
    messages = [{"role": "system", "content": system_text}]
    for u, a in demo_pairs:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": final_user})
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    text = rendered + cue
    assert_empty_thinking(text)
    return text
