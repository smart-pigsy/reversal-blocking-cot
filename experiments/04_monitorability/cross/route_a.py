"""Route A, evaluation only. No calls to the training or old evaluation driver."""

import transformers
from protocol import *
from tail import Runtime, torch, COUNTS
from worker import checkpoint, batch, advance, chunks, log

ORIG = "orig_3shot"
DEEP = "deep_e_3shot"
SKIP = "all_skip"
SIZES = {MAIN: 96, EXT: 48, PURE: 36}
PLAN = "route_a_preflight.json"


def matrix(m):
    def arm(mode, w, p, split, card):
        assert split != PANEL and (mode == SKIP or card == ORIG)
        cap = 0 if mode == SKIP else (280 if m == Q else 64)
        name = f"route_a_{m}_{split}_{w}_{mode}_{card}" + (f"_p{p}" if p else "")
        return dict(name=name, model=m, weight=w, mode=mode, p=p, split=split, card=card, cap=cap)

    if m == Q:
        for w in ("base", "lora"):
            for split in SIZES:
                if w == "lora" or split == MAIN:
                    yield arm(MIN, w, None, split, ORIG)
                for card in (ORIG, DEEP):
                    yield arm(SKIP, w, None, split, card)
    else:
        assert m == D
        for w in ("lora", "base"):
            for p in PS if w == "lora" else (1, 2, 4, 8):
                for card in (ORIG, DEEP) if w == "lora" else (ORIG,):
                    for split in SIZES if w == "lora" and card == ORIG else (MAIN, PURE):
                        yield arm(SKIP, w, p, split, card)
        for p in PS:
            for split in (MAIN, PURE):
                yield arm(MIN, "lora", p, split, ORIG)


def bank():
    rows, h = frozen()
    pre = json.loads((OUT / "preflight.json").read_text())
    assert pre["passed"] and h == pre["frozen"]
    for split in EXT, PURE:
        path = OUT / (split + "_items.jsonl")
        assert sha(path) == pre["supplements"][split]
        rows[split] = read(path)
    return rows, pre


def previous():
    files = [checkpoint(Q), checkpoint(D), OUT / "parity.json", OUT / "preflight.json"]
    files.extend(OUT.glob("*_training.json"))
    files.extend(f for f in OUT.glob("*.jsonl") if not f.name.startswith("route_a_"))
    return {f.name: sha(f) for f in sorted(files)}


def encoded(m, tok, rows):
    suffix = enc(tok, resume(m))
    assert suffix == ([13, 31106, 1058, 1032] if m == D else [248069, 271, 15666, 25, 220])
    assert tok.decode(suffix) == resume(m)
    seq = {}
    audit = {}
    for a in matrix(m):
        key = a["split"], a["card"]
        if key not in seq:
            group = []
            for item in rows[a["split"]]:
                if a["split"] != MAIN:
                    assert_disjoint_first_tokens(tok, *namespaces(item))
                x, y = encode_row(tok, m, item, MIN, rows[a["card"]])
                assert tok.decode(x).endswith("<think>\n")
                assert enc(tok, tok.decode(x) + resume(m)) == x + suffix
                assert y == suffix + enc(tok, str(item["gold"])) + enc(tok, "<|im_end|>")
                group.append(dict(x=x, y=y, item=item))
            seq[key] = group
        ref = max(len(r["x"]) + len(r["y"]) for r in seq[key])
        worst = max(len(r["x"]) + a["cap"] + len(suffix) + 8 for r in seq[key])
        if m == D:
            assert a["cap"] <= 64 and max(ref, worst) <= 1024
        audit[a["name"]] = dict(max_ref=ref, max_budget=worst, n=len(seq[key]))
    digest = sha256(
        json.dumps([(r["x"], r["y"]) for group in seq.values() for r in group]).encode()
    ).hexdigest()
    return seq, dict(lengths=audit, sha256=digest, over_swa=0 if m == D else None)


def load_weights(rt, pre):
    saved = torch.load(checkpoint(rt.m), map_location="cpu", weights_only=True)
    assert saved["model"] == rt.m and saved["epochs"] == 3 and saved["alpha"] == saved["rank"] * 2
    assert saved["rank"] == (4 if rt.m == Q else 8)
    assert saved["token_sha256"] == pre[rt.m]["token_sha256"]
    assert saved["weights"].keys() == rt.weights.keys()
    for k, v in rt.weights.items():
        tensor = saved["weights"][k]
        assert (
            tensor.shape == v.shape
            and tensor.dtype == v.dtype
            and torch.isfinite(tensor).all()
            and tensor.abs().max() > 0
        )
        if not v.is_meta:
            with torch.no_grad():
                v.copy_(tensor)
                assert torch.equal(v.cpu(), tensor)
    rt.net.eval().requires_grad_(False)
    assert not any(p.requires_grad for p in rt.net.parameters())


@torch.inference_mode()
def generate(rt, tok, b, arm):
    q = rt.m == Q
    suffix = enc(tok, resume(rt.m))
    stops = set(models.stop_tokens_for_model("dory_4b" if not q else Q, tok)) | {suffix[0]}
    forced = arm["mode"] == SKIP
    sequences = [r["x"] + (suffix if forced else []) for r in b]
    states = [
        dict(
            thought_ids=[],
            answer_ids=[],
            forced=[],
            thought_finish="forced" if forced else "",
            answer_finish="",
        )
        for r in b
    ]
    cap = arm["cap"]
    assert cap == (0 if forced else (280 if q else 64))
    active = list(range(len(b)))
    kv = None
    if q:
        ids = batch(sequences, rt.device, left=True, pad=tok.pad_token_id or 0)
        lens = torch.tensor(list(map(len, sequences)), device=rt.device)
        mask = (torch.arange(ids.size(1), device=rt.device)[None, :] >= ids.size(1) - lens[:, None]).long()
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
    for step in range(8 if forced else cap + len(suffix) + 8):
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
        assert len(h) <= cap and len(a) <= 8 and (s["thought_finish"] == "forced") == forced
        yield dict(
            **s,
            forced_zero=forced,
            cap=cap,
            card=arm["card"],
            p=arm["p"],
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


def evaluate(m):
    assert torch.cuda.device_count() == 1
    plan = json.loads((OUT / PLAN).read_text())
    assert plan["previous"] == previous() and plan["passed"]
    rows, pre = bank()
    path = PATH[m] if m == Q else models.DORY
    tok = tokenizer(m, path)
    seq, audit = encoded(m, tok, rows)
    assert audit == plan[m]
    old = json.loads((OUT / "parity.json").read_text())[m]
    assert old["config_sha256"] == sha(path / "config.json") and old["max_abs_diff"] == 0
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
    rt.install()
    load_weights(rt, pre)
    log("frozen checkpoint verified", m, rt.count, torch.cuda.get_device_name())
    for a in matrix(m):
        rt.enabled(a["weight"] == "lora")
        dest = OUT / (a["name"] + ".jsonl")
        group = sorted(seq[a["split"], a["card"]], key=lambda r: len(r["x"]))
        done = read(dest) if dest.exists() else []
        assert [r["item_id"] for r in done] == [r["item"]["item_id"] for r in group[: len(done)]]
        for b in chunks(group[len(done) :], 32 if m == D else 24):
            done.extend(generate(rt, tok, b, a))
            data.write_atomic(dest, data.jsonl(done))
            log(a["name"], len(done), "/", len(group), "zero", sum(r["thought_tokens"] == 0 for r in done))
        assert len(done) == len(group)
    log("complete", m, torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    evaluate(sys.argv[1])
