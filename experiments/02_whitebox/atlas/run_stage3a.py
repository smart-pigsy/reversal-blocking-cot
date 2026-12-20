"""Match equal-length prompts and swap disjoint spans at the Core exit."""

from collections import defaultdict
from heapq import heapify, heappop, heappush
from random import Random

from runtime import (
    assert_backend_provenance,
    audit_generation,
    control_prompts,
    encode_row,
    pending_groups,
    run_cli,
    write_json,
)


def match_pairs(plans, seed):
    plans = list(plans)
    random = Random(seed)
    random.shuffle(plans)
    lengths = defaultdict(lambda: defaultdict(list))
    for item, prompt in plans:
        lengths[len(prompt.ids)][prompt.gold_ids[0]].append((item, prompt))
    matches = []
    for classes in lengths.values():
        heap = [(-len(group), token) for token, group in classes.items()]
        heapify(heap)
        while len(heap) > 1:
            selected = [heappop(heap), heappop(heap)]
            matches.append(tuple(classes[token].pop() for _, token in selected))
            for count, token in selected:
                if count < -1:
                    heappush(heap, (count + 1, token))
    random.shuffle(matches)
    return matches


def assess_pair(backend, host, donor):
    host_row, a = host
    donor_row, b = donor
    a_token, b_token = a.gold_ids[0], b.gold_ids[0]
    if len(a.ids) != len(b.ids) or a_token == b_token:
        raise ValueError("Stage 3A requires equal-length prefixes and distinct target tokens")
    baseline_a = backend.prefill(a.ids, space_token=a.space_token)[0]
    baseline_b = backend.prefill(b.ids, save_donor=True, space_token=b.space_token)[0]
    pivot = len(a.ids) - 2
    output = {
        "host": host_row["id"],
        "donor": donor_row["id"],
        "base_A_ok": int(baseline_a.argmax()) == a_token,
        "base_B_ok": int(baseline_b.argmax()) == b_token,
    }
    for name, span in (("swap_last2", (pivot, len(a.ids))), ("swap_prompt_only", (0, pivot))):
        logits = backend.prefill(a.ids, swap=span, space_token=a.space_token)[0]
        output[name] = {
            "follow_donor": int(logits.argmax()) == b_token,
            "stay_host": int(logits.argmax()) == a_token,
        }
    return output


def execute(args, rows, startup, demos, origin, directory, pair_limit):
    from e04_gpu import make_backend, verify_replay

    pending = list(pending_groups(rows, directory, origin, stage="3a"))
    if not pending:
        return
    backend = make_backend(origin)
    assert_backend_provenance(backend, origin)
    audit_generation(backend, startup, demos, directory)
    replay_gate = verify_replay(backend, *control_prompts(backend, startup, demos))
    for path, group in pending:
        plans = [(r, encode_row(r, demos, backend.tokenizer, backend.family, backend.context)) for r in group]
        pairs = match_pairs(plans, f"202612070403/{path.stem}")
        records = [assess_pair(backend, host, donor) for host, donor in pairs[:pair_limit]]
        write_json(
            path, {"origin": origin, "replay": replay_gate, "available_pairs": len(pairs), "records": records}
        )
        print(f"{origin['cohort']} {path.stem}: {len(records)} matched pairs, {replay_gate}", flush=True)


if __name__ == "__main__":
    run_cli("3a", execute)
