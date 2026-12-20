"""Single-device native Gemma4 prefill, post-block slots and L19 pre-hook interventions."""

from contextlib import ExitStack
import socket
from time import monotonic

import numpy as np
import torch
import transformers
from tokenizers import Tokenizer

from core.engine import assert_zero_replay_equiv
from core.prompt import decode
from core.probe import SLOTS
from core.score import score_text
from shared import CKPT, CODE, MODEL, OUT, OPS, MODES, PAIRS, buckets, check, inputs, save, sha

SPANS = {"full": slice(None), "swap_last2": slice(-2, None), "swap_prompt_only": slice(None, -2)}
STOPS = (1, 106)


def transplant(h, donor, mode):
    check(
        h.shape == donor.shape
        and h.ndim == 3
        and h.shape[0] == 1
        and h.shape[1] > 2
        and h.dtype == donor.dtype == torch.bfloat16,
        "surgery requires equal BF16 singletons",
    )
    patched = h.clone()
    span = SPANS[mode]
    patched[:, span, :] = donor[:, span, :]
    return patched


class Native:
    def __init__(self, model):
        self.model = model.eval()
        self.layers = model.model.language_model.layers
        self.device = model.get_output_embeddings().weight.device
        self.config = model.config.get_text_config()
        check(
            len(self.layers) == 30
            and self.config.num_kv_shared_layers == 0
            and self.config.hidden_size_per_layer_input == 0,
            "decoder layout",
        )

    def run(self, seqs, *, slots=False, capture=False, donor=None, mode=None):
        check(len({len(s) for s in seqs}) == 1 and 2 < len(seqs[0]) <= 1024, "mixed length or window")
        check((donor is None) == (mode is None) and (not (capture or mode) or len(seqs) == 1), "batch")
        ids = torch.tensor(seqs, dtype=torch.long, device=self.device)
        geometry = (*ids.shape, self.config.hidden_size)
        states, cut = [], []

        def hook(i):
            def record(module, args, output):
                check(
                    len(states) == i and output.shape == geometry and output.dtype == torch.bfloat16,
                    f"bad residual L{i}",
                )
                states.append(output[:, -2:, :].clone())

            return record

        def entry(module, args):
            h = args[0]
            check(not cut and h.shape == geometry and h.dtype == torch.bfloat16, "L19 input")
            cut.append(h.clone() if capture else None)
            if mode:
                return (transplant(h, donor, mode), *args[1:])

        with ExitStack() as stack:
            if slots:
                for i, layer in enumerate(self.layers):
                    stack.enter_context(layer.register_forward_hook(hook(i)))
            if capture or mode:
                stack.enter_context(self.layers[19].register_forward_pre_hook(entry))
            result = self.model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                return_dict=True,
                logits_to_keep=1,
            )
        check(
            result.past_key_values is None
            and result.logits.shape == (len(seqs), 1, self.config.vocab_size)
            and len(states) == 30 * int(slots)
            and len(cut) == int(bool(capture or mode)),
            "native coverage",
        )
        return (
            result.logits[:, 0].float(),
            torch.stack(states, dim=1) if slots else None,
            cut[0] if capture else None,
        )


def gate(net, a, b):
    def logits(r, **kw):
        return net.run([r["ids"]], **kw)[0]

    x, y = logits(a), logits(b)
    hooked, states, ha = net.run([a["ids"]], slots=True, capture=True)
    hooked_b, _, hb = net.run([b["ids"]], capture=True)
    check(torch.equal(states[:, 18], ha[:, -2:]), "L18 output vs L19 input")
    audit = dict(
        host=a["id"],
        donor=b["id"],
        vocab=x.shape[-1],
        length=len(a["ids"]),
        native_hooked=assert_zero_replay_equiv(x, hooked),
        native_hooked_B=assert_zero_replay_equiv(y, hooked_b),
    )
    for mode in SPANS:
        audit["self_" + mode] = assert_zero_replay_equiv(x, logits(a, donor=ha, mode=mode))
    cross = logits(a, donor=hb, mode="full")
    audit["cross_donor"] = assert_zero_replay_equiv(y, cross)
    audit["cross_vs_host_max_abs_diff"] = (cross - x).abs().max().item()
    check(audit["cross_vs_host_max_abs_diff"] > 1e-3, "ineffective positive control")
    return dict(**audit, passed=True)


def collect(net, rows, tok):
    hidden = np.empty((len(rows), 30, 2, 2816), dtype=np.float16)
    records = [None] * len(rows)
    batches = buckets(rows)
    for k, batch in enumerate(batches, 1):
        seqs = [rows[i]["ids"] for i in batch]
        logits, states, _ = net.run(seqs, slots=True)
        hidden[batch] = states.half().cpu().numpy()
        generated = [[] for _ in batch]
        active = list(range(len(batch)))
        for step in range(8):
            for j, token in zip(active, logits.argmax(-1).tolist(), strict=True):
                generated[j].append(token)
            active = [j for j in active if generated[j][-1] not in STOPS]
            if not active or step == 7:
                break
            logits, _, _ = net.run([seqs[j] + generated[j] for j in active])
        for i, ids in zip(batch, generated, strict=True):
            r = rows[i]
            text = decode(tok, ids[:-1] if ids[-1] in STOPS else ids)
            score = score_text(text, r["gold"], "int")
            records[i] = dict(
                id=r["id"],
                op=r["op"],
                batch=k,
                length=len(r["ids"]),
                gold=r["gold"],
                text=text,
                generated_ids=ids,
                exact=text == str(r["gold"]),
                Raw=score["Raw"],
                first_ok=ids[0] == r["gold_ids"][0],
                thinking_leaked=score["thinking_leaked"],
            )
        if k % 10 == 0 or k == len(batches):
            print("collect", k, len(batches), flush=True)
    save("behavior.jsonl", records, lines=True)
    paths = {}
    for op in OPS:
        ix = [i for i, r in enumerate(rows) if r["op"] == op]
        values = hidden[ix]
        check(len(ix) == OPS[op] and np.isfinite(values).all(), op)
        path = OUT / (op + ".npz")
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, hidden=values, ids=[rows[i]["id"] for i in ix], slots=SLOTS, layers=np.arange(30))
        tmp.replace(path)
        paths[op] = sha(path)
    return paths


def intervene(net, p, a, b):
    x = net.run([a["ids"]])[0]
    y, _, donor = net.run([b["ids"]], capture=True)
    ta, tb = a["gold_ids"][0], b["gold_ids"][0]
    xa, yb = x.argmax().item(), y.argmax().item()
    result = dict(
        **p,
        length=len(a["ids"]),
        gold_A=ta,
        gold_B=tb,
        base_A=xa,
        base_B=yb,
        base_A_ok=xa == ta,
        base_B_ok=yb == tb,
    )
    for mode in MODES:
        z = net.run([a["ids"]], donor=donor, mode=mode)[0].argmax().item()
        result[mode] = dict(argmax=z, follow_donor=z == tb, stay_host=z == ta)
    return result


@torch.inference_mode()
def main():
    start = monotonic()
    data, audit = inputs()
    for f in ("gpu.py", "shared.py"):
        check(sha(CODE / f) == audit["code_sha256"][f], f)
    for f, h in audit["hashes"].items():
        check(sha(CKPT / f) == h, f)
    check(torch.cuda.device_count() == 1, "expected one H200")
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = Tokenizer.from_str((CKPT / "tokenizer.json").read_text())
    info = dict(
        model=MODEL,
        checkpoint=str(CKPT),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        use_cache=False,
        prefix_cache=False,
        dtype="bfloat16",
        attn="sdpa",
        cut_entry=19,
        slots=list(SLOTS),
        batch_max=16,
        padding=0,
        surgery_batch=1,
        input_sha256=audit["input_sha256"],
    )
    print("START", info, flush=True)
    model, loading = transformers.Gemma4ForConditionalGeneration.from_pretrained(
        CKPT,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        check(not loading.get(key), str(loading)[:500])
    model.config.get_text_config().use_cache = False
    net = Native(model)
    check(
        net.config._attn_implementation == "sdpa"
        and net.device.type == "cuda"
        and model.get_output_embeddings().weight.dtype == torch.bfloat16
        and net.config.hidden_size == 2816
        and net.config.vocab_size == 262144
        and not model.training,
        "native config",
    )
    info.update(load_seconds=monotonic() - start, model_class=type(model).__name__)
    print("loaded", info["load_seconds"], flush=True)
    rows, pairs = data["rows"], data["pairs"]
    ix = {r["id"]: r for r in rows}
    gates = {}
    for op in PAIRS:
        p = next(p for p in pairs if p["op"] == op)
        gates[op] = gate(net, ix[p["host"]], ix[p["donor"]])
        print("parity", op, gates[op]["cross_vs_host_max_abs_diff"], flush=True)
    save("parity.json", dict(passed=True, cut_entry=19, batch=1, operators=gates))
    info["npz_sha256"] = collect(net, rows, tok)
    info["collection_end_seconds"] = monotonic() - start
    records = []
    for p in pairs:
        records.append(intervene(net, p, ix[p["host"]], ix[p["donor"]]))
        if len(records) % 20 == 0 or len(records) == len(pairs):
            print("swap", len(records), len(pairs), monotonic() - start, flush=True)
    save("swaps.jsonl", records, lines=True)
    info.update(
        seconds=monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        hashes={f: sha(OUT / f) for f in ("parity.json", "behavior.jsonl", "swaps.jsonl")},
    )
    save("run.json", info)
    print("GPU_DONE", info["seconds"], flush=True)


if __name__ == "__main__":
    main()
