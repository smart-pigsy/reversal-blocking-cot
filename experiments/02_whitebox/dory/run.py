"""Single-process, one Dory load. No KV state or prefix cache."""

from collections import defaultdict
from contextlib import ExitStack
import json
import os
import re
import time
import numpy as np
import torch

from inputs import MODEL, OPS, OUT, PS, load, save, models, decode, valid_first_token
from core.score import ANSWER_END, score_logits, score_text, leave_one_out, THINKING
from core.engine import assert_zero_replay_equiv


def chunks(rows, n):
    for i in range(0, len(rows), n):
        yield rows[i : i + n]


def batch(adapter, seqs):
    lengths = list(map(len, seqs))
    width = max(lengths)
    ids = torch.tensor(
        [s + [adapter.pad_token_id] * (width - len(s)) for s in seqs], dtype=torch.long, device=adapter.device
    )
    return ids, lengths


def base(r):
    return {k: r[k] for k in ("id", "gold", "n_tokens", "over_swa")}


def write(f, row):
    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def check(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    if not torch.equal(a.view(torch.int32), b.view(torch.int32)):
        assert_zero_replay_equiv(a, b)
    return (a - b).abs().amax(dim=1).tolist()


def run_lens(adapter, tok, rows, audit):
    bb = adapter.model.backbone
    choices = audit["choice_tokens"]
    owners = {t: k for k, ids in choices.items() for t in ids}
    checks, outputs = [], []
    for d in range(1, 7):
        items = [r for r in rows if r["hop"] == d]
        count = 4 if d <= 2 else 3
        for j, group in enumerate([items[:count], *chunks(items[count:], 12 if d <= 3 else 6)]):
            ids, lens = batch(adapter, [r["prompt"].ids for r in group])
            masks, rope = models._dory_masks_and_rope(bb.layers, ids.size(1), adapter.device, 1024)

            def block(h, start, end):
                for i in range(start, end):
                    h = bb._run_layer(bb.layers[i], h, masks, rope)
                return h

            pre = state = block(bb.embeddings(ids), 0, 16)
            for t in range(9):
                if t:
                    state = models.justnorm(block(models.justnorm(state + pre), 16, 56))
                hidden = models._pick_last_hidden(block(state, 56, 72), lens)
                logits = adapter.model.compute_logits(hidden)
                if j == 0 and t in PS:
                    independent = adapter.forward_last_logits(ids, lens, num_loops=t)
                    for r, diff in zip(group, check(logits, independent), strict=True):
                        checks.append(dict(id=r["id"], d=d, p=t, max_abs_diff=diff))
                assert torch.isfinite(logits).all()
                for r, z in zip(group, logits.cpu().numpy(), strict=True):
                    top = int(z.argmax())
                    pred = owners.get(top)
                    text = decode(tok, [top])
                    outputs.append(
                        base(r)
                        | dict(
                            t=t,
                            d=d,
                            top1=top,
                            first_token=text,
                            first_valid=valid_first_token(text, "upper_char"),
                            refused=pred is None,
                            Raw=bool(pred == r["gold"] and np.count_nonzero(z == z[top]) == 1),
                            choice_gold=r["gold"],
                            **score_logits(z, choices, r["gold"]),
                        )
                    )
            if j % 5 == 0:
                print("lens", d, j, time.strftime("%T"), flush=True)
        print("lens complete", d, len(outputs), flush=True)
    assert len(checks) == 80 and len(outputs) == 5400
    leave_one_out(outputs, bucket=lambda r: (r["t"], r["d"]))
    with (OUT / "lens.jsonl").open("x") as f:
        for r in outputs:
            write(f, r)
    save("independent.json", checks)


def splice(host, donor, last):
    x = host.clone()
    region = slice(-2, None) if last else slice(None, -2)
    x[:, region] = donor[:, region]
    return x


def capture(adapter, ids):
    visits, states = [], []

    def hook(layer, args, out):
        i = layer.layer_idx
        visits.append(i)
        if i == 55:
            out = models.justnorm(out)
        states.append(out[:, -2:].clone())

    with ExitStack() as stack:
        for layer in adapter.model.backbone.layers:
            stack.callback(layer.register_forward_hook(hook).remove)
        state, ctx = adapter._forward_to_cut(ids, "core_exit", 4)
        replay = adapter._forward_from_cut(state, ctx, "core_exit", 4)
    assert visits == list(range(16)) + list(range(16, 56)) * 4 + list(range(56, 72))
    assert torch.equal(states[-17], state[:, -2:])
    features = torch.stack(states, dim=1).half().cpu().numpy()
    assert np.isfinite(features).all()
    return state, ctx, replay, features


def run_atlas(adapter, tok, ops, pairs):
    pending, gates = {}, {}
    # Keep each pair together at its exact length. All operation gates precede any donor swap.
    for op in OPS:
        group = ops[op]
        idx = {r["id"]: i for i, r in enumerate(group)}
        by_len = defaultdict(list)
        paired = set()
        for (a, pa), (b, pb) in pairs[op][:40]:
            assert len(pa.ids) == len(pb.ids) and pa.gold_ids[0] != pb.gold_ids[0]
            by_len[len(pa.ids)].extend([a, b])
            paired.update((a["id"], b["id"]))
        assert len(paired) == 2 * min(40, len(pairs[op]))
        for r in group:
            if r["id"] not in paired:
                by_len[r["n_tokens"]].append(r)
        records = [None] * len(group)
        features = np.empty((len(group), 192, 2, 2560), dtype=np.float16)
        pending[op] = []
        errors = dict(native_replay=0.0, self_last2=0.0, self_prompt=0.0)
        for same in by_len.values():
            for part in chunks(same, 32):
                ids, lens = batch(adapter, [r["prompt"].ids for r in part])
                native = adapter.forward_last_logits(ids, lens, num_loops=4)
                state, ctx, replay, acts = capture(adapter, ids)
                errors["native_replay"] = max(errors["native_replay"], max(check(native, replay)))
                for key, last in [("self_last2", True), ("self_prompt", False)]:
                    z = adapter._forward_from_cut(splice(state, state, last), ctx, "core_exit", 4)
                    errors[key] = max(errors[key], max(check(native, z)))
                firsts = native.argmax(1).tolist()
                for r, top, h in zip(part, firsts, acts, strict=True):
                    i = idx[r["id"]]
                    target = r["prompt"].gold_ids[0]
                    text = decode(tok, [top])
                    records[i] = base(r) | dict(
                        target=target,
                        top1=top,
                        first_token=text,
                        first_valid=valid_first_token(text, "int"),
                        correct=target == top,
                    )
                    features[i] = h
                n = sum(r["id"] in paired for r in part)
                if n:
                    assert n % 2 == 0 and all(r["id"] in paired for r in part[:n])
                    pending[op].append((state[:n], ctx, [records[idx[r["id"]]] for r in part[:n]]))
        assert all(records) and max(errors.values()) == 0.0
        np.save(OUT / (op + ".npy"), features, allow_pickle=False)
        gates[op] = dict(n=len(records), errors=errors, available=len(pairs[op]), records=records)
        save("gate_" + op + ".json", gates[op])
        print("probe", op, len(group), errors, flush=True)
        del features
    with (OUT / "swaps.jsonl").open("x") as f:
        for op in OPS:
            for state, ctx, records in pending.pop(op):
                a, b = state[::2], state[1::2]
                preds = []
                for last in (True, False):
                    z = adapter._forward_from_cut(splice(a, b, last), ctx, "core_exit", 4)
                    assert torch.isfinite(z).all()
                    preds.append(z.argmax(1).tolist())
                for host, donor, last, prompt in zip(records[::2], records[1::2], *preds, strict=True):
                    write(
                        f,
                        dict(
                            op=op,
                            host=host["id"],
                            donor=donor["id"],
                            base_A_ok=host["correct"],
                            base_B_ok=donor["correct"],
                            last_top=last,
                            prompt_top=prompt,
                            swap_last2=last == donor["target"],
                            swap_prompt_only=prompt == donor["target"],
                        ),
                    )
            print("swap", op, min(40, len(pairs[op])), flush=True)


def direct(tok, r, p, tokens, stops, first_scores):
    visible = tokens[:-1] if tokens[-1] in stops else tokens
    text = decode(tok, visible)
    first = decode(tok, tokens[:1])
    kind = r["answer_type"]
    if kind == "bool":
        match = re.match(r"^\s*(True|False)" + ANSWER_END, text)
        raw = bool(match and match[1] == r["gold"] and not THINKING.search(text))
        valid = first.strip() in ("True", "False")
    else:
        raw = score_text(text, r["gold"], kind, domain=r["domain"])["Raw"]
        valid = valid_first_token(first, kind)
    if r["op"] == "minmax_tree":
        raw = text.strip() == str(r["gold"])
    candidates = list(r["candidates"].values())
    target = r["candidates"][r["gold"]]
    scores = dict(zip(candidates, first_scores, strict=True))
    winner = max(sorted(scores), key=scores.get)
    return base(r) | dict(
        op=r["op"],
        k=r["k"],
        arm=r["arm"],
        p=p,
        first_token=first,
        first_valid=valid,
        text=text,
        tokens=tokens,
        Raw=raw,
        thinking_leaked=bool(THINKING.search(text)),
        FC=(winner == target if candidates.count(target) == 1 else None),
        fc_scores=scores,
        fc_target=target,
    )


def run_chains(adapter, tok, rows):
    ordered = sorted(rows, key=lambda r: r["n_tokens"])
    with (OUT / "chains.jsonl").open("x") as f:
        for p in PS:
            for j, group in enumerate(chunks(ordered, 32)):
                gen = [[] for r in group]
                scores = {}
                active = list(range(len(group)))
                for step in range(8):
                    ids, lens = batch(adapter, [group[i]["prompt"].ids + gen[i] for i in active])
                    z = adapter.forward_last_logits(ids, lens, num_loops=p)
                    assert torch.isfinite(z).all()
                    if not step:
                        arr = z.cpu().numpy()
                        for i, r in enumerate(group):
                            scores[i] = arr[i, list(r["candidates"].values())].tolist()
                    for i, t in zip(active, z.argmax(dim=1).tolist(), strict=True):
                        gen[i].append(t)
                    active = [i for i in active if gen[i][-1] not in adapter.stop_token_ids]
                    if not active:
                        break
                for i, r in enumerate(group):
                    write(f, direct(tok, r, p, gen[i], adapter.stop_token_ids, scores[i]))
                f.flush()
                if j % 5 == 0:
                    print("chains", p, j, time.strftime("%T"), flush=True)


@torch.inference_mode()
def main():
    start = time.monotonic()
    assert torch.cuda.device_count() == 1
    path = models.DORY
    adapter, tok, _ = models.load_model_and_tokenizer(MODEL, local_dir=path)
    assert isinstance(adapter, models.DoryAdapter) and not adapter.model.training
    cfg = adapter.model.config
    assert (cfg.n_input_layers, cfg.n_recurrent_layers, cfg.n_output_layers, cfg.sliding_window) == (
        16,
        40,
        16,
        1024,
    )
    assert adapter.stop_token_ids == (11, 2)
    lens, ops, pairs, chains, audit = load(tok)
    assert audit == json.loads((OUT / "preflight.json").read_text()), audit
    meta = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        checkpoint=MODEL,
        use_cache=False,
        load_count=1,
        stop_ids=adapter.stop_token_ids,
        seconds=dict(setup=time.monotonic() - start),
    )
    print("ready", meta, flush=True)
    for name, func, args in [
        ("01", run_lens, (lens, audit)),
        ("03", run_atlas, (ops, pairs)),
        ("07", run_chains, (chains,)),
    ]:
        tic = time.monotonic()
        func(adapter, tok, *args)
        torch.cuda.synchronize()
        meta["seconds"][name] = time.monotonic() - tic
        meta["seconds"]["total"] = time.monotonic() - start
        save("runtime.json", meta)
        print("finished", name, meta["seconds"], flush=True)
    from path_states import extract_paths

    tic = time.monotonic()
    extract_paths(adapter, chains, batch, chunks, check, splice, base)
    torch.cuda.synchronize()
    meta["seconds"]["paths"] = time.monotonic() - tic
    meta["seconds"]["total"] = time.monotonic() - start
    save("runtime.json", meta)
    print("finished paths", meta["seconds"], flush=True)


if __name__ == "__main__":
    main()
