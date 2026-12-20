"""Measure eight-token greedy accuracy and first-token option margins."""

from collections import defaultdict
from functools import lru_cache
import math

from prepare import answer_domain
from runtime import (
    assert_backend_provenance,
    audit_generation,
    encode_row,
    pending_groups,
    run_cli,
    write_json,
)
from core.prompt import decode, encode
from core.score import leave_one_out, refusal_token_ids, score_logits, score_text, summarize, wilson


@lru_cache(maxsize=16)
def answer_groups(tokenizer, domain):
    mapping = defaultdict(set)
    owners = {}
    for value in domain:
        answer = str(value)
        label = answer[0]
        for form in (answer, " " + answer):
            ids = encode(tokenizer, form)
            if ids and ids[0] == 220:
                ids = ids[1:]
            if not ids:
                raise ValueError("Empty candidate continuation")
            token_id = ids[0]
            if owners.setdefault(token_id, label) != label:
                raise ValueError("Answer first-token collision")
            mapping[label].add(token_id)
    return {label: sorted(tokens) for label, tokens in sorted(mapping.items())}


def logp(logits, token):
    import numpy as np

    return float(logits[token] - np.logaddexp.reduce(logits))


def score_sample(row, prompt, generated, backend, demos):
    visible = generated[:-1] if generated and generated[-1] in backend.stop_ids else generated
    text = decode(backend.tokenizer, visible)
    key, kind = (row["op"], row["arm"]), row["answer_type"]
    domain = answer_domain(row)
    mapping = answer_groups(backend.tokenizer, domain)
    raw = score_text(
        text, row["gold"], kind, domain=domain, demo_answers={demo["gold"] for demo in demos[key]}
    )
    logits = backend.continuation_logits(prompt.ids)
    choice_gold = str(row["gold"])[0]
    metrics = score_logits(logits, mapping, choice_gold, refusal_token_ids(backend.tokenizer, mapping))
    gold_logps = [logp(logits, prompt.gold_ids[0])]
    for i, token in enumerate(prompt.gold_ids[1:], start=1):
        gold_logps.append(logp(backend.continuation_logits([*prompt.ids, *prompt.gold_ids[:i]]), token))
    return {
        **raw,
        **metrics,
        "id": row["id"],
        "arm": row["arm"],
        "gold": row["gold"],
        "choice_gold": choice_gold,
        "logp_gold": math.fsum(gold_logps),
        "text": text,
        "generated_token_ids": generated,
    }


def execute(args, rows, startup, demos, origin, directory, _pair_limit):
    from e04_gpu import make_backend

    pending = list(pending_groups(rows, directory, origin, stage="1"))
    if not pending:
        return
    backend = make_backend(origin)
    assert_backend_provenance(backend, origin)
    audit_generation(backend, startup, demos, directory)
    for path, group in pending:
        records = []
        for start in range(0, len(group), 24):
            batch = group[start : start + 24]
            prompts = [
                encode_row(row, demos, backend.tokenizer, backend.family, backend.context) for row in batch
            ]
            generated = backend.generate([prompt.ids for prompt in prompts])
            records.extend(
                score_sample(row, prompt, ids, backend, demos)
                for row, prompt, ids in zip(batch, prompts, generated, strict=True)
            )
        leave_one_out(records, bucket=lambda row: row["arm"])
        stats = {}
        for arm in dict.fromkeys(row["arm"] for row in records):
            subset = [r for r in records if r["arm"] == arm]
            stats[arm] = summarize(subset) | {
                "raw_wilson_95": wilson(sum(r["Raw"] for r in subset), len(subset))
            }
        print(f"{origin['cohort']} {path.stem}: {stats}", flush=True)
        write_json(path, {"origin": origin, "metrics": stats, "records": records})


if __name__ == "__main__":
    run_cli("1", execute)
