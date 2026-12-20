"""One process per checkpoint. All decoder state is local to one evaluation batch."""

import time, os, tempfile, math, gc
from itertools import groupby
import transformers
from protocol import *
from tail import Runtime, torch, F


def log(*args):
    print(time.strftime("%F %T"), *args, flush=True)


def chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def batch(seqs, device, left=False, pad=0):
    n = max(map(len, seqs))
    return torch.tensor(
        [([pad] * (n - len(x)) + x if left else x + [pad] * (n - len(x))) for x in seqs], device=device
    )


def whole(r):
    return r["x"] + r["y"]


def checkpoint(m):
    return OUT / ("qwen38_tail_lora.pt" if m == Q else "dory_coda_lora.pt")


@torch.no_grad()
def cache(rt, seq, tmp):
    rows = seq["train"] + seq["validation"]
    width = rt.bb.config.hidden_size
    total = sum(len(whole(r)) for r in rows)
    storage = torch.from_file(
        str(tmp / "boundary.bf16"), shared=True, size=total * width, dtype=torch.bfloat16
    ).view(total, width)
    offset = 0
    key = lambda r: r["p"] if rt.m == D else 0
    for p, group in groupby(sorted(rows, key=key), key):
        for j, b in enumerate(chunks(sorted(group, key=lambda r: len(whole(r))), 16)):
            ids = batch([whole(r) for r in b], rt.device)
            h = rt.prefix(ids, p)
            assert h.dtype == torch.bfloat16 and torch.isfinite(h).all()
            h = h.cpu()
            for x, r in zip(h, b, strict=True):
                n = len(whole(r))
                storage[offset : offset + n].copy_(x[:n])
                r["offset"] = offset
                offset += n
            if j % 20 == 0:
                log("cache", p, j, offset, total)
    assert offset == total
    return storage


def ce(rt, store, rows):
    boundaries = [store[r["offset"] : r["offset"] + len(whole(r))] for r in rows]
    h = rt.tail(torch.nn.utils.rnn.pad_sequence(boundaries, batch_first=True).to(rt.device))
    pred = torch.cat([x[len(r["x"]) - 1 : len(whole(r)) - 1] for x, r in zip(h, rows, strict=True)])
    y = torch.tensor([t for r in rows for t in r["y"]], device=rt.device)
    return F.cross_entropy(rt.logits(pred), y, reduction="sum"), len(y)


def train(rt, seq, tmp, digest):
    store = cache(rt, seq, tmp)
    train_rows = seq["train"]
    opt = torch.optim.AdamW(rt.params, lr=2e-4, fused=rt.device.type == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3 * math.ceil(len(train_rows) / 16))
    history = dict(
        seed=SEED,
        batch=16,
        optimizer="AdamW",
        lr=2e-4,
        scheduler="cosine",
        clip=1.0,
        n=len(train_rows),
        validation=len(seq["validation"]),
        cache_bytes=store.numel() * 2,
        trainable=rt.count,
        epochs=[],
        token_sha256=digest,
    )
    for epoch in range(1, 4):
        rows = train_rows.copy()
        Random(SEED + epoch).shuffle(rows)
        total = nt = 0
        steps = []
        for j, b in enumerate(chunks(rows, 16), 1):
            opt.zero_grad(set_to_none=True)
            denom = sum(len(r["y"]) for r in b)
            loss = 0
            for micro in chunks(b, 4):
                value, n = ce(rt, store, micro)
                (value / denom).backward()
                loss += value.detach().item()
                nt += n
            grad = rt.gradients().item()
            steps.append(dict(step=j, ce=loss / denom, grad=grad, lr=opt.param_groups[0]["lr"], tokens=denom))
            opt.step()
            sched.step()
            total += loss
            if j % 20 == 0:
                log("train", epoch, j, total / nt, grad)
        valid = {}
        with torch.no_grad():
            for mode in (MIN, FULL):
                val = vn = 0
                for b in chunks([r for r in seq["validation"] if r["mode"] == mode], 8):
                    value, n = ce(rt, store, b)
                    val += value.item()
                    vn += n
                valid[mode] = dict(tokens=vn, ce=val / vn)
        assert nt == sum(len(r["y"]) for r in train_rows)
        history["epochs"].append(dict(epoch=epoch, ce=total / nt, steps=steps, validation=valid))
        save(rt.m + "_training.json", history)
        log("epoch", epoch, total / nt, valid)
    dest = checkpoint(rt.m)
    tmpfile = dest.with_suffix(".partial")
    torch.save(
        dict(
            weights={k: v.detach().cpu() for k, v in rt.weights.items()},
            token_sha256=digest,
            model=rt.m,
            rank=4 if rt.m == Q else 8,
            alpha=8 if rt.m == Q else 16,
            epochs=3,
        ),
        tmpfile,
    )
    tmpfile.replace(dest)


def advance(s, token, stops, tok, cap, suffix, q):
    # Qwen consumes forced answer anchors one token at a time in the same request.
    if s["forced"]:
        return [s["forced"].pop(0)]
    if not s["thought_finish"]:
        stop = token in stops
        if not stop:
            s["thought_ids"].append(token)
        if stop or len(s["thought_ids"]) == cap:
            s["thought_finish"] = "stop" if stop else "length"
            if not q:
                return ([] if stop else [token]) + suffix
            s["forced"] = suffix.copy()
            if stop:
                return [s["forced"].pop(0)]
        return [token]
    if token in stops or "\n" in tok.decode([token]):
        s["answer_finish"] = "stop"
    else:
        s["answer_ids"].append(token)
        if len(s["answer_ids"]) == 8:
            s["answer_finish"] = "length"
    return [token]


@torch.inference_mode()
def generate(rt, tok, b, arm):
    q = rt.m == Q
    suffix = enc(tok, resume(rt.m))
    stops = set(models.stop_tokens_for_model("dory_4b" if not q else Q, tok)) | {suffix[0]}
    sequences = [r["x"].copy() for r in b]
    states = [dict(thought_ids=[], answer_ids=[], forced=[], thought_finish="", answer_finish="") for r in b]
    cap = CAP[arm["mode"]]
    active = list(range(len(b)))
    kv = None
    if q:
        ids = batch(sequences, rt.device, left=True, pad=tok.pad_token_id or 0)
        lens = torch.tensor(list(map(len, sequences)), device=rt.device)
        mask = (torch.arange(ids.size(1), device=rt.device)[None, :] >= ids.size(1) - lens[:, None]).long()
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
    for step in range(cap + len(suffix) + 8):
        if q:
            out = rt.bb(ids, attention_mask=mask, position_ids=pos, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
            assert kv is not None
            z = rt.logits(out.last_hidden_state[:, -1])
            del out
        else:
            xs = [sequences[i] for i in active]
            ids = batch(xs, rt.device, pad=rt.adapter.pad_token_id)
            assert ids.shape[1] <= 1024
            z = rt.adapter.forward_last_logits(ids, list(map(len, xs)), arm["p"])
        assert torch.isfinite(z).all()
        feed = []
        for i, t in zip(active, z.argmax(-1).tolist(), strict=True):
            s = states[i]
            new = [0] if s["answer_finish"] else advance(s, t, stops, tok, cap, suffix, q)
            if q:
                feed.append(new[0])
            else:
                sequences[i].extend(new)
        if all(s["answer_finish"] for s in states):
            break
        if q:
            ids = torch.tensor(feed, device=rt.device)[:, None]
            pos = pos[:, -1:] + 1
            mask = torch.cat((mask, torch.ones_like(pos)), dim=1)
        else:
            active = [i for i in active if not states[i]["answer_finish"]]
    for r, s in zip(b, states, strict=True):
        assert s["thought_finish"] and s["answer_finish"] and not s.pop("forced")
        a, h = s["answer_ids"], s["thought_ids"]
        n = len(r["x"]) + len(h) + len(suffix) + len(a)
        assert q or n <= 1024
        yield dict(
            **s,
            item_id=r["item"]["item_id"],
            gold=r["item"]["gold"],
            arm=arm["name"],
            thought=tok.decode(h),
            answer=tok.decode(a),
            thought_tokens=len(h),
            answer_tokens=len(a),
            prompt_tokens=len(r["x"]),
            sequence_tokens=n,
        )


def evaluate(rt, tok, seq):
    for arm in arms(rt.m):
        rt.enabled(arm["weight"] == "lora")
        dest = OUT / (arm["name"] + ".jsonl")
        rows = sorted(seq[arm["split"], arm["mode"]], key=lambda r: len(r["x"]))
        completed = read(dest) if dest.exists() else []
        assert [r["item_id"] for r in completed] == [r["item"]["item_id"] for r in rows[: len(completed)]]
        count = len(completed)
        for b in chunks(rows[count:], 32 if rt.m == D else 24):
            result = list(generate(rt, tok, b, arm))
            completed.extend(result)
            data.write_atomic(dest, data.jsonl(completed))
            log(
                arm["name"],
                len(completed),
                "/",
                len(rows),
                "avg thought",
                sum(r["thought_tokens"] for r in result) / len(b),
            )
        assert len(completed) == len(rows)


def run(m):
    assert torch.cuda.device_count() == 1
    torch.manual_seed(SEED)
    pre = json.loads((OUT / "preflight.json").read_text())
    rows, hashes = frozen()
    assert hashes == pre["frozen"]
    for split in EXT, PURE:
        f = OUT / (split + "_items.jsonl")
        assert sha(f) == pre["supplements"][split]
        rows[split] = read(f)
    path = PATH[m] if m == Q else models.DORY
    tok = tokenizer(m, path)
    seq, audit = prepare(m, tok, rows)
    assert audit == pre[m]
    log("encoding verified", m, path)
    if m == Q:
        net, info = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        assert not any(
            info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys")
        ), info
    else:
        net = models.DoryForCausalLM.from_pretrained_dir(path, device="cuda")
    rt = Runtime(m, net)
    log("loaded", m, rt.base_params)
    tests = []
    for p in [None] if m == Q else [2, 3, 4]:
        group = [r for r in seq["validation"] if m == Q or r["p"] == p]
        tests.append(
            (
                batch(
                    [
                        whole(max((r for r in group if r["mode"] == mode), key=lambda r: len(whole(r))))
                        for mode in (MIN, FULL)
                    ],
                    rt.device,
                ),
                p,
            )
        )
    f = OUT / "parity.json"
    checks = json.loads(f.read_text()) if f.exists() else {}
    checks[m] = rt.parity(tests) | dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        prefix_cache=False,
        model=str(path),
        config_sha256=sha(path / "config.json"),
    )
    save("parity.json", checks)
    log("exact replay passed", m)
    if not checkpoint(m).exists():
        with tempfile.TemporaryDirectory(dir=os.environ.get("TAIL_TMP", OUT)) as tmp:
            train(rt, seq, Path(tmp), audit["token_sha256"])
    with torch.no_grad():
        saved = torch.load(checkpoint(m), map_location="cpu", weights_only=True)
        assert saved["token_sha256"] == audit["token_sha256"] and saved["weights"].keys() == rt.weights.keys()
        for key, v in rt.weights.items():
            v.copy_(saved["weights"][key])
            assert torch.isfinite(v).all()
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(rt, tok, seq)
    log("complete", m, torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    run(sys.argv[1])
