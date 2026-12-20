"""Run entirely on CPU. Read frozen sources without importing legacy runners."""

from collections import Counter
import hashlib
import json
import struct
import unittest

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

from core.operators import assert_disjoint_first_tokens
from core.probe import assert_token_slots, assert_full_topology_layers, SLOTS
from core.prompt import render_prompt, encode_prompt, decode
from shared import (
    CKPT,
    CODE,
    DATA,
    E04,
    FREEZE,
    MODEL,
    OPS,
    OUT,
    PAIRS,
    ROOT,
    buckets,
    check,
    qfile,
    read,
    save,
    sha,
)


class Renderer:
    def __init__(self):
        self.template = _compile_jinja_template((CKPT / "chat_template.jinja").read_text())

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        check(not tokenize and add_generation_prompt and not enable_thinking, "template flags")
        return self.template.render(
            messages=messages,
            bos_token="<bos>",
            tools=None,
            add_generation_prompt=True,
            enable_thinking=False,
        )


def checkpoint():
    config = read(CKPT / "config.json")
    text = config["text_config"]
    expected = dict(
        hidden_size=2816,
        num_hidden_layers=30,
        model_type="gemma4_text",
        num_experts=128,
        top_k_experts=8,
        enable_moe_block=True,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        sliding_window=1024,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        vocab_size=262144,
        final_logit_softcapping=30,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 5,
    )
    check(
        config["architectures"] == ["Gemma4ForConditionalGeneration"] and expected.items() <= text.items(),
        "model layout",
    )
    index = read(CKPT / "model.safetensors.index.json")["weight_map"]
    headers = {}
    for shard in sorted(set(index.values())):
        path = CKPT / shard
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        check(set(header) == {k for k, v in index.items() if v == shard}, "weight keys")
        check(max(t["data_offsets"][1] for t in header.values()) + 8 + n == path.stat().st_size, "truncated")
        headers[shard] = dict(
            tensors=len(header),
            size=path.stat().st_size,
            dtypes=dict(Counter(t["dtype"] for t in header.values())),
            blob=path.resolve().name,
        )
    check(len(headers) == 2, "shard count")
    return dict(
        checkpoint=str(CKPT),
        shards=headers,
        architecture=expected,
        hashes={
            f: sha(CKPT / f)
            for f in ("config.json", "model.safetensors.index.json", "tokenizer.json", "chat_template.jinja")
        },
    )


def audit_pairs(op, records, lookup):
    check(len(records) == PAIRS[op], "pair count")
    seen = set()
    for p in records:
        a, b = (lookup[p[key]] for key in ("host", "donor"))
        check(a["op"] == b["op"] == op and len(a["ids"]) == len(b["ids"]), "pair length or op")
        check(a["gold_ids"][0] != b["gold_ids"][0], "first-token collision")
        check(not seen.intersection([a["id"], b["id"]]), "reused pair member")
        seen.update((a["id"], b["id"]))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    audit = checkpoint()
    manifest = read(DATA / "manifest.json")
    check(
        FREEZE.items() <= manifest.items()
        and sha(DATA / "dataset.jsonl") == FREEZE["dataset_sha256"]
        and hashlib.sha256(
            json.dumps(manifest["demos"], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == FREEZE["demos_sha256"],
        "E04 SHA",
    )
    raw = [json.loads(line) for line in (DATA / "dataset.jsonl").read_bytes().splitlines()]
    check(len(raw) == 9597, "E04 size")
    tok = Tokenizer.from_str((CKPT / "tokenizer.json").read_text())
    renderer = Renderer()
    assert_disjoint_first_tokens(tok, *[[f"{letter}{i}" for i in range(24)] for letter in "AB"])
    rows = []
    for r in raw:
        if r["arm"] != "op_only" or r["op"] not in OPS:
            continue
        demos = [d for d in manifest["demos"] if d["op"] == r["op"] and d["arm"] == "op_only"]
        check(len(demos) == 3 and r["answer_type"] == "int", r["id"])
        text = render_prompt(r, demos, "gemma", tokenizer=renderer)
        check(text.endswith("<|turn>model\n<|channel>thought\n<channel|>Answer: "), "empty thought")
        p = encode_prompt(
            tok, text, r["gold"], "gemma", context=1024, max_new_tokens=8, allow_native_gemma_space=True
        )
        assert_token_slots(tok, p.ids, tok.encode(text, add_special_tokens=False).ids, space_token=236743)
        check(
            p.ids[-3:] == [7925, 236787, 236743]
            and p.ids[0] == 2
            and p.ids.count(2) == 1
            and 0 not in p.ids
            and [decode(tok, [i]) for i in p.gold_ids] == list(str(r["gold"])),
            r["id"],
        )
        rows.append(dict(id=r["id"], op=r["op"], gold=r["gold"], ids=p.ids, gold_ids=p.gold_ids))
    lookup = {r["id"]: r for r in rows}
    lengths = Counter(len(r["ids"]) for r in rows)
    batches = buckets(rows)
    print(min(lengths), max(lengths), sum(lengths.elements()), len(batches), lengths)
    check(Counter(r["op"] for r in rows) == OPS and len(lookup) == 1307, "selection")
    check(
        (min(lengths), max(lengths), sum(lengths.elements()), len(batches)) == (231, 470, 386446, 94)
        and sorted(sum(batches, [])) == list(range(1307))
        and all(len({len(rows[i]["ids"]) for i in b}) == 1 and 1 <= len(b) <= 16 for b in batches),
        "buckets",
    )
    frozen, pairs = {}, []
    for op in OPS:
        ids = [r["id"] for r in rows if r["op"] == op]
        q = qfile(op)
        meta = read(q)
        check(
            FREEZE.items() <= meta["origin"].items()
            and meta["origin"]["cohort"] == "qwen38_t1"
            and meta["ids"] == ids
            and meta["slots"] == list(SLOTS)
            and meta["primary_slot"] == "digit_slot"
            and meta["storage_dtype"] == "float16",
            op,
        )
        assert_full_topology_layers(map(tuple, meta["visits"]), "qwen")
        check(sha(q.with_suffix(".npz")) == meta["npz_sha256"], op)
        frozen[op] = dict(meta_sha256=sha(q), npz_sha256=meta["npz_sha256"])
    for op in PAIRS:
        path = qfile(op, "stage3a")
        obj = read(path)
        check(obj["origin"] == read(qfile(op))["origin"], op)
        audit_pairs(op, obj["records"], lookup)
        frozen[op]["pairs_sha256"] = sha(path)
        pairs.extend(dict(op=op, host=p["host"], donor=p["donor"]) for p in obj["records"])
    check(len(pairs) == 276 and [tok.token_to_id(mark) for mark in ("<eos>", "<turn|>")] == [1, 106], "stops")
    suite = unittest.defaultTestLoader.discover(str(CODE), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    check(result.testsRun > 0 and result.wasSuccessful() and not result.skipped, "tests failed")
    save("inputs.json", dict(rows=rows, pairs=pairs))
    audit.update(
        **FREEZE,
        passed=True,
        tests=result.testsRun,
        input_sha256=sha(OUT / "inputs.json"),
        qwen=frozen,
        qwen_summary_sha256=sha(E04 / "summary.json"),
        counts=OPS,
        pairs=PAIRS,
        pair_count=len(pairs),
        unique_members=552,
        equal_length=True,
        distinct_gold_first=True,
        n=len(rows),
        lengths=dict(sorted(lengths.items())),
        batches=len(batches),
        max_batch=16,
        padding_tokens=0,
        prompt_tokens=sum(lengths.elements()),
        min_length=min(lengths),
        max_length=max(lengths),
        max_with_generation=max(lengths) + 8,
        shots=3,
        enable_thinking=False,
        nonempty_thoughts=0,
        tail_ids=[7925, 236787, 236743],
        slots=list(SLOTS),
        disjoint_lookup_first_tokens=True,
        code_sha256={p.name: sha(p) for p in CODE.glob("*.py")},
    )
    save("preflight.json", audit)
    print("PASS", audit["n"], audit["pair_count"], audit["batches"], audit["input_sha256"])


if __name__ == "__main__":
    main()
