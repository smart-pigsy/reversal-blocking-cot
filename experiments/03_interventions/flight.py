"""Single uncached native batch. No model calls from inside a wall."""

from core.native import BatchedPrefill
from collections import Counter
from types import MethodType
from unittest.mock import patch
import torch
from bank import (
    ROOT,
    read,
    operate,
    ADD,
    XOR,
    BASE,
    ORACLE,
    CORE,
    SOFT,
    KEEP,
    POS,
    AUTO,
    CF,
    NAIVE,
    EXT,
    DIRECT,
)
from bank import DYN
from scan import Scanner, MixedMessages, dynamic_coda
from core.engine import (
    assert_zero_replay_equiv,
    mask_inkling_logits,
    INKLING_VOCAB_END,
    assert_uncached_engine,
)
from core.probe import wrap_forward
from importlib import import_module

BATCH = 8
gpu = import_module("experiments.01_phenomenon.order.shared").gpu_module()


def batches(rows):
    for i in range(0, len(rows), BATCH):
        yield rows[i : i + BATCH]


def copy_state(st):
    return type(st)(st.attn_res, st.partial, list(st.blocks))


def view(st):
    assert len(st.blocks) == 1
    return torch.cat((st.partial, st.blocks[0]), -1)


def store(st, x):
    a, b = x.chunk(2, -1)
    return type(st)(st.attn_res, a.to(st.partial).contiguous(), [b.to(st.blocks[0]).contiguous()])


class Captured(Exception):
    pass


# Same ScheduleBatch protocol as the project's varloop suite, prefill only.
class Worker(BatchedPrefill):
    decode_limit = 1

    def __init__(self):
        from core import native as lens

        default = lens.server_cli

        def args(*a, **kw):
            flags = default(*a, **kw)
            flags[flags.index("--max-running-requests") + 1] = str(BATCH)
            return flags

        with patch.object(lens, "server_cli", args):
            self.b = gpu.InklingBackend("varloop", 10)
        self.engine = self.b.engine
        self.llm = self.engine.llm
        self.flags = assert_uncached_engine(self.engine, "inkling")
        meta = read("preflight.json")
        assert self.b.tokenizer_sha256 == meta["tokenizer"]
        assert not self.llm.config.loop_share_cache and self.llm.config.sliding_window_size == 1024
        assert list(self.llm.config.loop_core_layers) == list(range(6, 18)) and len(self.llm.layers) == 24
        assert self.llm.config.loop_config["num_passes"] == 10
        self.requests = 0
        self.digits = meta["digits"]
        self.lookup = {t: i for i, t in enumerate(self.digits)}
        self.emb = self.llm.embed_tokens.weight[:INKLING_VOCAB_END].float()
        self.device = self.emb.device

    def verify_native(self, rows):
        native = self.prefill(rows)
        replay, _ = self.run(rows, "self")
        return assert_zero_replay_equiv(native, replay)

    def run(self, rows, arm, chips=(), collector=None, probe=None):
        from sglang.srt.models.inkling_common.inkling2_loop import LoopMessageBank
        from sglang.srt.layers.logits_processor import LogitsProcessor

        inputs = []
        slots = []
        bounds = [0]
        for r in rows:
            ids = r["ids"].copy()
            if arm == DIRECT:
                ids = r["direct"]
            if arm == ORACLE:
                for i, z in zip(r["slots"], r["zs"], strict=True):
                    ids[i] = self.digits[z]
            assert len(ids) + 1 <= 780
            inputs.append({"ids": ids})
            slots.append([bounds[-1] + i for i in r["slots"]])
            bounds.append(bounds[-1] + len(ids))
        idx = torch.tensor(slots, device=self.device).T
        counts = Counter(dict.fromkeys(["prelude", "core", "inflight_coda", "bridge", "final_coda"], 0))
        events = [[] for _ in rows]
        nw = len(idx)
        scan = Scanner(idx, bounds, events)
        assert arm != DYN or len(rows) == 1

        def loop(model, state, positions, batch, captures):
            assert len(state.partial) == bounds[-1] and list(batch.extend_prefix_lens_cpu) == [0] * len(rows)
            initial = state.partial.clone()

            def layers(s, start, end, label, **kw):
                for l in range(start, end):
                    if arm == NAIVE and label == "core" and kw["pass_idx"] == 1 and l >= 14:
                        # Only graft the MoE function at this site. Keep the Core
                        # attention, short convolution, residuals and pass index.
                        def graft(forward, x, *a, **kwargs):
                            base = forward(x, *a, **kwargs)
                            donor = model.layers[l + 4].mlp(x, *a, **kwargs)
                            base = base.clone()
                            base[idx[0]] = donor[idx[0]]
                            counts["moe_calls"] += 1
                            return base

                        with wrap_forward(model.layers[l].mlp, graft):
                            model.layers[l](s, positions, batch, **kw)
                    else:
                        model.layers[l](s, positions, batch, **kw)
                    counts[label] += 1
                return s

            pre = layers(state, 0, 6, "prelude")
            assert len(pre.blocks) == 1

            def bridge(loc, z):
                # Re-evaluate the six causal Prelude layers in the same batch,
                # retaining only the requested rows. No inter-request prefix KV.
                initial[loc] = model.embed_norm(z.to(model.embed_tokens.weight.dtype)).to(initial)
                fresh = layers(type(pre)(pre.attn_res, initial.clone()), 0, 6, "bridge")
                result = view(pre)
                result[loc] = view(fresh)[loc]
                return store(pre, result)

            if collector:
                collector.begin(view(pre), idx, bounds)
            cur = None
            reset = False
            for p in range(1, 11):
                messages = None
                if p > 1 and reset is not True:
                    assert len(cur.blocks) == 3
                    messages = LoopMessageBank((*cur.blocks[2:], cur.partial), model.loop_scaled_queries)
                    if torch.is_tensor(reset):
                        messages = MixedMessages(messages, reset)
                reset = False
                cur = layers(copy_state(pre), 6, 18, "core", pass_idx=p - 1, messages=messages)
                if p == 2 and probe is not None:
                    from chip import offsets

                    loc = idx[0]
                    dv, _ = offsets(rows[0]["op"])
                    h = cur.compute_output().float()
                    probe.append(torch.cat([h[loc - dv], h[loc - 1]], dim=-1))
                    if arm == "probe_fit":
                        assert counts["core"] == 24
                        raise Captured
                if arm == DYN:
                    w = len(events[0])
                    if p < 10 and w < nw:
                        z = dynamic_coda(
                            self,
                            model,
                            LogitsProcessor,
                            cur,
                            idx[w],
                            rows[0],
                            w,
                            p,
                            layers,
                            scan.logs[0],
                            events[0],
                        )
                        if z is not None:
                            pre = bridge(idx[w], z)
                            reset = True
                    continue
                if arm in (AUTO, "fit"):
                    if p <= 8:
                        h = cur.compute_output().float()
                        if collector:
                            collector.observe(p, h, positions, scan)
                        result, reset = scan.step(p, h, positions, view(pre), chips)
                        pre = store(pre, result)
                        if p == 8 and collector:
                            codes = collector.codes[collector.start : collector.start + len(rows)]
                            vectors = self.emb[[self.digits[n] for n in codes]]
                            after = bridge(idx[collector.w], vectors)
                            collector.write(view(after), events, dict(counts))
                            raise Captured
                    continue
                if p not in (2, 5)[:nw] or arm in (BASE, ORACLE, DIRECT, NAIVE):
                    continue
                w = (2, 5).index(p)
                loc = idx[w]
                if arm == "self":
                    x = view(pre)
                    x[loc] = x[loc].clone()
                    pre = store(pre, x)
                    continue
                if arm in (CORE, SOFT, KEEP):
                    src = cur if arm == CORE else layers(copy_state(cur), 18, 24, "inflight_coda")
                    slim = type(src)(src.attn_res, src.partial[loc - 1], [b[loc - 1] for b in src.blocks])
                    h = model.norm(slim.compute_output())
                    logits = LogitsProcessor._compute_lm_head(model.logits_processor, h, model.lm_head)
                    logits = logits[:, :INKLING_VOCAB_END].float()
                    z = logits.softmax(-1) @ self.emb
                    assert torch.isfinite(z).all()
                    pre = bridge(loc, z)
                    for e, r, t in zip(events, rows, logits.argmax(-1).tolist()):
                        val = self.lookup.get(t)
                        e.append(
                            dict(
                                pass_id=p,
                                token_id=t,
                                read=val,
                                correct=val == r["zs"][w],
                                demo_copy=val in r["demos"],
                                demo_answer_copy=val in r["demo_answers"],
                                reset_messages=arm != KEEP,
                            )
                        )
                else:
                    h = cur.compute_output().float()
                    chip = chips[w]
                    if arm in (EXT, CF):
                        v, k = chip.predict(h, positions, loc)
                        z = [operate(r["op"], a, b) for r, a, b in zip(rows, v.tolist(), k.tolist())]
                        wrote = [r["cf_key"] for r in rows] if arm == CF else z
                        pre = bridge(loc, self.emb[[self.digits[n] for n in wrote]])
                        for e, a, b, c, d in zip(events, v.tolist(), k.tolist(), z, wrote):
                            e.append(dict(pass_id=p, v=a, k=b, z=c, written=d, reset_messages=True))
                    else:
                        assert arm == POS
                        forced = None
                        if arm == POS:
                            forced = torch.zeros(len(h), device=h.device, dtype=torch.bool)
                            forced[loc] = True
                        out, gate, v, k, z = chip(h, positions, view(pre), forced)
                        pre = store(pre, out)
                        other = gate[idx[1 - w]].tolist() if nw == 2 else [None] * len(rows)
                        fired = torch.stack([gate[a:b].sum() for a, b in zip(bounds, bounds[1:])]).tolist()
                        for e, a, b, c, hit, count, cross in zip(
                            events,
                            v[loc].tolist(),
                            k[loc].tolist(),
                            z[loc].tolist(),
                            gate[loc].tolist(),
                            fired,
                            other,
                        ):
                            e.append(
                                dict(
                                    pass_id=p,
                                    v=a,
                                    k=b,
                                    z=c,
                                    hit=hit,
                                    fired=count,
                                    cross=cross,
                                    reset_messages=True,
                                )
                            )
                reset = arm != KEEP
            return layers(cur, 18, 24, "final_coda")

        with patch.object(self.llm, "_run_loop", MethodType(loop, self.llm)):
            try:
                logits = self.prefill(inputs)
            except Captured:
                assert collector or arm == "probe_fit"
                return
        assert not collector
        extra = counts.pop("moe_calls", 0)
        assert extra == 4 * (arm == NAIVE)
        total = sum(counts.values())
        assert counts["core"] == 120 and counts["prelude"] == counts["final_coda"] == 6
        if arm == DYN:
            assert counts["inflight_coda"] == 6 * len(scan.logs[0]) and counts["bridge"] == 6 * len(events[0])
        else:
            assert total == 132 + nw * (12 if arm in (SOFT, KEEP) else 6 if arm in (CORE, EXT, CF) else 0)
            assert counts["inflight_coda"] == 6 * nw * (arm in (SOFT, KEEP))
        serial = total - counts["inflight_coda"] - counts["bridge"]
        assert serial == 132 and counts["core"] // 12 == 10
        info = dict(
            core_passes=counts["core"] // 12,
            executed_layers=total,
            serial_layers=serial,
            inflight_coda_layers=counts["inflight_coda"],
            prelude_bridge_layers=counts["bridge"],
            layer_counts=dict(counts),
            extra_moe_calls=extra,
        )
        records = []
        for r, inp, e, t in zip(rows, inputs, events, logits.argmax(-1).tolist(), strict=True):
            target = r["zs"][0] if arm == DIRECT else r["cf_gold"] if arm == CF else r["gold"]
            records.append(
                dict(
                    id=r["id"],
                    arm=arm,
                    suite=r["suite"],
                    shots=2,
                    style=r["style"],
                    walls=e,
                    scan=scan.logs[len(records)],
                    tokens=len(inp["ids"]) + 1,
                    top=t,
                    pred=self.lookup.get(t),
                    target=target,
                    correct=t == self.digits[target],
                    **info,
                )
            )
        return logits, records
