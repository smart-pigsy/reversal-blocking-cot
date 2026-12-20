"""Native full forward and BF16 post-L51 / post-Core replay."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from protocol import Q, D, models, SEED

COUNTS = {Q: 1376256, D: 1310720}
BASE = {Q: 26895998464, D: 3975229440}


class LowRank(nn.Module):
    def __init__(self, base, rank, head=0):
        super().__init__()
        self.base, self.head, self.enabled = base, head, True
        width = base.out_features
        if head:
            assert width % (2 * head) == 0
            width //= 2
        self.A = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.B = nn.Parameter(self.A.new_zeros(width, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        d = F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * 2
        if not self.head:
            return y + d
        q, gate = y.unflatten(-1, (-1, 2 * self.head)).chunk(2, -1)
        return torch.cat((q + d.reshape_as(q), gate), -1).flatten(-2)


class Runtime:
    def __init__(self, m, net):
        self.net, self.m = net.eval().requires_grad_(False), m
        self.bb = net.model.language_model if m == Q else net.backbone
        self.cut = 52 if m == Q else 56
        self.device = next(net.parameters()).device
        if m == D:
            self.adapter = models.DoryAdapter("dory_4b", net)
            assert self.bb.config.sliding_window == 1024
        self.base_params = sum(p.numel() for mod in (self.bb, net.lm_head) for p in mod.parameters())
        self.leaves = {}

    def install(self, tiny=False):
        torch.manual_seed(SEED)
        for i in range(self.cut, len(self.bb.layers)):
            layer = self.bb.layers[i]
            names = ["q_proj", "k_proj", "v_proj", "o_proj"]
            if self.m == D:
                assert layer.is_attention == (i % 2 == 0)
                if not layer.is_attention:
                    continue
                block = layer.mixer
            elif i in (55, 59, 63):
                block = layer.self_attn
            else:
                block = layer.linear_attn
                names = ["in_proj_qkv", "out_proj"]
            for name in names:
                head = self.bb.config.head_dim if self.m == Q and name == "q_proj" else 0
                if head and not tiny:
                    assert head == 256 and getattr(block, name).out_features == 24 * 512
                leaf = LowRank(getattr(block, name), 4 if self.m == Q else 8, head)
                self.leaves[f"{i}.{name}"] = leaf
                setattr(block, name, leaf)
        self.weights = {
            key + "." + name: getattr(leaf, name) for key, leaf in self.leaves.items() for name in ("A", "B")
        }
        self.params = list(self.weights.values())
        self.count = sum(p.numel() for p in self.params)
        assert len(self.params) == (60 if self.m == Q else 64)
        assert {id(p) for p in self.net.parameters() if p.requires_grad} == set(map(id, self.params))
        if not tiny:
            assert self.count == COUNTS[self.m] and self.base_params == BASE[self.m], (
                self.count,
                self.base_params,
            )

    def enabled(self, on):
        for leaf in self.leaves.values():
            leaf.enabled = on

    def gradients(self):
        assert all(p.grad is None for p in self.net.parameters() if not p.requires_grad)
        assert all(p.grad is not None for p in self.params)
        return torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)

    def qlayers(self, h, begin, end):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

        bb = self.bb
        pos = torch.arange(h.shape[1], device=h.device).expand(h.shape[0], -1)
        args = dict(
            config=bb.config, inputs_embeds=h, attention_mask=None, past_key_values=None, position_ids=pos
        )
        masks = dict(
            full_attention=hf.create_causal_mask(**args),
            linear_attention=hf.create_recurrent_attention_mask(**args),
        )
        rope = bb.rotary_emb(h, pos[None].expand(3, -1, -1))
        for i in range(begin, end):
            h = bb.layers[i](
                h,
                position_embeddings=rope,
                attention_mask=masks[bb.config.layer_types[i]],
                position_ids=pos,
                past_key_values=None,
                use_cache=False,
            )
        return h

    @torch.no_grad()
    def prefix(self, ids, p):
        if self.m == Q:
            return self.qlayers(self.bb.embed_tokens(ids), 0, self.cut)
        return self.adapter._forward_to_cut(ids, "core_exit", p)[0]

    def tail(self, h):
        if self.m == Q:
            return self.bb.norm(self.qlayers(h, self.cut, 64))
        masks, rope = models._dory_masks_and_rope(self.bb.layers, h.size(1), self.device, 1024)
        for layer in self.bb.layers[self.cut :]:
            h = self.bb._run_layer(layer, h, masks, rope)
        return h

    def logits(self, h):
        return self.net.lm_head(h).float() if self.m == Q else self.net.compute_logits(h)

    @torch.no_grad()
    def native(self, ids, p):
        cut = []
        handle = self.bb.layers[self.cut].register_forward_pre_hook(
            lambda mod, args: cut.append(args[0].clone())
        )
        try:
            h = self.bb(ids, use_cache=False).last_hidden_state if self.m == Q else self.bb(ids, num_loops=p)
        finally:
            handle.remove()
        assert len(cut) == 1
        return cut[0], h, self.logits(h[:, -3:])

    @torch.no_grad()
    def parity(self, tests, tiny=False):
        def exact(a, b):
            assert a.dtype == b.dtype and a.shape == b.shape
            diff = (a - b).abs().max().item()
            assert diff == 0, diff
            return diff

        base = [self.native(ids, p) for ids, p in tests]
        self.install(tiny)
        report = []
        for phase in ("zero", "nonzero"):
            if phase == "nonzero":
                for leaf in self.leaves.values():
                    leaf.B.normal_(std=0.02)
            for (ids, p), (orig, h0, z0) in zip(tests, base, strict=True):
                boundary, h, z = self.native(ids, p)
                cut = self.prefix(ids, p)
                assert cut.dtype == torch.bfloat16
                replay = self.tail(cut.clone())
                record = dict(
                    phase=phase,
                    p=p,
                    shape=list(cut.shape),
                    dtype=str(cut.dtype),
                    frozen_exit=exact(orig, boundary),
                    cut=exact(cut, boundary),
                    hidden=exact(replay, h),
                    logits=exact(self.logits(replay[:, -3:]), z),
                    max_abs_diff=0,
                )
                if phase == "zero":
                    record.update(zero_hidden=exact(h0, h), zero_logits=exact(z0, z))
                else:
                    record["nonzero_effect"] = (z - z0).abs().max().item()
                    assert record["nonzero_effect"] > 0
                report.append(record)
        for leaf in self.leaves.values():
            leaf.B.zero_()
        return dict(
            boundary_layer=self.cut - 1,
            trainable=self.count,
            base_parameters=self.base_params,
            projections=list(self.leaves),
            checks=report,
            max_abs_diff=0,
        )
