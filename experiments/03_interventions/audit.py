"""Reconstruct the design and every score from token IDs and the frozen bank."""

from collections import defaultdict, Counter
from hashlib import sha256
import json
from bank import (
    OUT,
    HERE,
    read,
    data,
    save,
    P1,
    COMPILED,
    SUITES,
    ADD,
    MOD,
    T1,
    T2,
    operate,
    BASE,
    ORACLE,
    CORE,
    KEEP,
    SOFT,
    NAIVE,
    EXT,
    AUTO,
    POS,
    CF,
    DIRECT,
)
from bank import DYN, ENTROPY
from core.score import wilson, mcnemar_exact, holm


from protocol import schedule, decide, SIZES, STYLES, CLEAN, ASSERT


def parse(which, bank, gate, *, partial=False):
    digits = read("preflight.json")["digits"]
    lookup = {t: i for i, t in enumerate(digits)}
    groups = defaultdict(dict)
    wanted = (
        schedule(gate) if which == "eval" else {(s, k): [BASE, ORACLE, SOFT] for s in SIZES for k in STYLES}
    )
    for line in (OUT / (which + ".jsonl")).read_bytes().splitlines():
        if partial and not line.endswith(b"}"):
            continue
        item = json.loads(line)
        i, s, a, k = [item[key] for key in ("id", "suite", "arm", "style")]
        r = bank[i]
        assert s == r["suite"] and r["split"] == which
        assert item["shots"] == 2 and a in wanted[s, k]
        p = r["prompts"][str(k)]
        n = len(r["zs"])
        mid = n * 6 * (a in (KEEP, SOFT))
        extra = n * 6 * (a in (KEEP, SOFT, CORE, CF, EXT))
        if a in (DYN, AUTO):
            scan = item["scan"]
            ev = item["walls"]
            assert len(ev) <= n
            limit = 9 if a == DYN else 8
            assert len(scan) == (ev[-1]["pass_id"] if len(ev) == n else limit)
            stage = 0
            for j, t in enumerate(scan, 1):
                assert t["pass_id"] == j and t["wall"] == stage + 1
                if a == DYN:
                    assert t["read"] == lookup.get(t["token_id"])
                    assert t["correct"] == (t["read"] == r["zs"][stage])
                    assert t["demo_copy"] == (t["read"] in p["demos"])
                    assert t["demo_answer_copy"] == (t["read"] in p["demo_answers"])
                    fire = t["read"] is not None and t["entropy"] <= ENTROPY
                    assert fire == t["reset_messages"]
                else:
                    assert t["z"] == operate(r["op"], t["v"], t["k"])
                    fire = t["candidates"] > 0
                if fire:
                    event = ev[stage]
                    assert event["pass_id"] == j and event["wall"] == stage + 1
                    if a == DYN:
                        assert t == event
                    else:
                        assert event["hit"] == (event["position"] == p["slots"][stage])
                        if n == 2:
                            assert event["cross"] == (event["position"] == p["slots"][1 - stage])
                        assert event["written"] == operate(r["op"], event["actual_v"], event["actual_k"])
                    stage += 1
            assert stage == len(ev)
            if a == DYN:
                mid, extra = len(scan) * 6, len(ev) * 6
            else:
                assert len({e["position"] for e in ev}) == len(ev)
        layers = 132 + mid + extra
        assert item["layer_counts"] == dict(
            prelude=6, core=120, inflight_coda=mid, bridge=extra, final_coda=6
        )
        assert item["core_passes"] == 10 and item["executed_layers"] == layers <= 198
        assert (
            item["serial_layers"] == 132
            and item["inflight_coda_layers"] == mid
            and item["prelude_bridge_layers"] == extra
        )
        assert item["extra_moe_calls"] == 4 * (a == NAIVE)
        assert item["tokens"] == 1 + len(p["direct" if a == DIRECT else "ids"]) <= 780
        y = r["zs"][0] if a == DIRECT else r["cf_gold"] if a == CF else r["gold"]
        assert item["target"] == y and item["correct"] == (item["top"] == digits[y])
        assert lookup.get(item["top"]) == item["pred"]
        if a not in (DYN, AUTO):
            assert len(item["walls"]) == n * (a in (KEEP, SOFT, CORE, EXT, POS, CF))
        for w, t in enumerate(item["walls"]):
            assert (a in (DYN, AUTO) or t["pass_id"] == (2, 5)[w]) and t["reset_messages"] == (a != KEEP)
            z = r["zs"][w]
            if a in (CORE, KEEP, SOFT, DYN):
                assert t["correct"] == (t["token_id"] == digits[z]) and t["read"] == lookup.get(t["token_id"])
                assert t["demo_copy"] == (t["read"] in p["demos"])
                assert t["demo_answer_copy"] == (t["read"] in p["demo_answers"])
            else:
                assert t["z"] == operate(r["op"], t["v"], t["k"])
                t.update(v_ok=t["v"] == r["vs"][w], k_ok=t["k"] == r["ks"][w], z_ok=t["z"] == z)
                if a == CF:
                    assert (
                        t["written"] == r["cf_key"] != z
                        and y == r["routes"][w][str(r["cf_key"])] != r["gold"]
                    )
                if a == EXT:
                    assert t["written"] == t["z"]
                if a == POS:
                    assert t["hit"] and t["fired"] == 1 and not t["cross"]
                if a == AUTO:
                    assert t["fired"] >= int(t["hit"]) + int(bool(t["cross"]))
        key = s, k, a
        assert i not in groups[key]
        groups[key][i] = item
    if partial:
        return groups
    assert set(groups) == {(s, k, a) for (s, k), arms in wanted.items() for a in arms}
    for (s, k, a), rows in groups.items():
        assert set(rows) == {i for i, r in bank.items() if r["split"] == which and r["suite"] == s}
    return groups


def aggregate(items):
    rows = list(items.values())
    first = rows[0]
    n = len(rows)
    ok = sum(x["correct"] for x in rows)
    result = {
        key: first[key]
        for key in [
            "core_passes",
            "executed_layers",
            "serial_layers",
            "inflight_coda_layers",
            "prelude_bridge_layers",
            "layer_counts",
            "extra_moe_calls",
        ]
    }
    result.update(
        style=first["style"],
        n=n,
        correct=ok,
        accuracy=ok / n,
        wilson95=wilson(ok, n),
        outside_numeric_domain=sum(x["pred"] is None for x in rows),
        walls=[],
    )
    if first["arm"] in (DYN, AUTO):
        if first["arm"] == DYN:
            for key in ("executed_layers", "inflight_coda_layers", "prelude_bridge_layers"):
                values = [x[key] for x in rows]
                result[key] = dict(
                    min=min(values),
                    max=max(values),
                    mean=sum(values) / n,
                    distribution=dict(sorted(Counter(values).items())),
                )
            result["layer_counts"] = dict(
                prelude=6,
                core=120,
                final_coda=6,
                inflight_coda=result["inflight_coda_layers"],
                bridge=result["prelude_bridge_layers"],
            )
        for j in range(1 + int(first["suite"].endswith("_double"))):
            events = [x["walls"][j] for x in rows if len(x["walls"]) > j]
            scans = [u for x in rows for u in x["scan"] if u["wall"] == j + 1]
            total = len(events)
            wall = dict(
                triggered=total,
                trigger_rate=total / n,
                missed=n - total,
                pass_distribution=dict(sorted(Counter(t["pass_id"] for t in events).items())),
                observations=len(scans),
            )
            if first["arm"] == DYN:
                wall.update(
                    read_histogram=dict(Counter(t["read"] for t in events).most_common()),
                    read_accuracy=sum(t["correct"] for t in events) / total if total else None,
                    read_correct_per_question=sum(t["correct"] for t in events) / n,
                    all_scan_accuracy=sum(t["correct"] for t in scans) / len(scans) if scans else None,
                    demo_answer_copy_rate=sum(t["demo_answer_copy"] for t in events) / total
                    if total
                    else None,
                    demo_copy_rate=sum(t["demo_copy"] for t in events) / total
                    if total and first["shots"]
                    else None,
                    all_scan_copy_rate=sum(t["demo_copy"] for t in scans) / len(scans)
                    if scans and first["shots"]
                    else None,
                )
            else:
                hits = sum(t["hit"] for t in events)
                wall.update(
                    gate_fires=total,
                    gate_hits=hits,
                    gate_precision=hits / total if total else None,
                    gate_recall=hits / n,
                    cross_wall_rate=sum(t["cross"] for t in events) / n
                    if first["suite"].endswith("_double")
                    else None,
                    cross_candidate_count=sum(bool(t["cross_candidate"]) for t in scans),
                    multi_candidate_count=sum(t["candidates"] > 1 for t in scans),
                    correct_write_rate=sum(t["hit"] and t["z_ok"] for t in events) / n,
                    operands_accuracy=sum(t["v_ok"] and t["k_ok"] for t in events) / total if total else None,
                    **{
                        name + "_accuracy": sum(t[name + "_ok"] for t in events) / total if total else None
                        for name in ("v", "k", "z")
                    },
                )
                wall["alu_accuracy"] = wall.pop("z_accuracy")
            result["walls"].append(wall)
        return result
    for ts in zip(*(x["walls"] for x in rows)):
        if "read" in ts[0]:
            w = dict(
                read_histogram=dict(Counter(str(t["read"]) for t in ts).most_common()),
                read_accuracy=sum(t["correct"] for t in ts) / n,
                demo_answer_copy_rate=sum(t["demo_answer_copy"] for t in ts) / n,
                demo_copy_rate=sum(t["demo_copy"] for t in ts) / n if first["shots"] else None,
            )
        else:
            w = dict(
                v_accuracy=sum(t["v_ok"] for t in ts) / n,
                k_accuracy=sum(t["k_ok"] for t in ts) / n,
                operands_accuracy=sum(t["k_ok"] and t["v_ok"] for t in ts) / n,
                alu_accuracy=sum(t["z_ok"] for t in ts) / n,
            )
            if "hit" in ts[0]:
                hits = sum(t["hit"] for t in ts)
                fires = sum(t["fired"] for t in ts)
                w.update(
                    gate_hits=hits,
                    gate_fires=fires,
                    gate_precision=hits / fires if fires else None,
                    gate_recall=hits / n,
                    cross_wall_rate=sum(t["cross"] for t in ts) / n if len(first["walls"]) == 2 else None,
                    correct_write_rate=sum(t["hit"] and t["z_ok"] for t in ts) / n,
                )
        result["walls"].append(w)
    return result


def compare(left, right):
    gains = sum(right[i]["correct"] and not x["correct"] for i, x in left.items())
    losses = sum(x["correct"] and not right[i]["correct"] for i, x in left.items())
    return dict(
        gains=gains,
        losses=losses,
        delta_pp=100 * (gains - losses) / len(left),
        p=mcnemar_exact(gains, losses),
    )


def validate_pilot(bank):
    gate = read("decision.json")
    checks = read("verify_native.json")
    assert len(checks) == 4 and all(c["max_abs_diff"] == 0 and c["bit_identical"] for c in checks)
    records = parse("pilot", bank, None)
    assert len(gate["cells"]) == 4
    for c in gate["cells"]:
        s, k = c["suite"], c["style"]
        for key, a in [("baseline", BASE), ("oracle", ORACLE)]:
            assert c[key] == aggregate(records[s, k, a])["correct"]
        walls = aggregate(records[s, k, SOFT])["walls"]
        assert c["coda"] == [round(w["read_accuracy"] * 20) for w in walls]
        assert c["copies"] == [round(w["demo_copy_rate"] * 20) for w in walls]
        assert c["answer_copies"] == [round(w["demo_answer_copy_rate"] * 20) for w in walls]
        assert c["v1"] == sum(r["v1_pred"] == bank[i]["vs"][0] for i, r in records[s, k, SOFT].items())
        if k == CLEAN:
            assert not any(c["copies"])
        import torch

        fit = torch.load(OUT / f"pilot.{s}.{k}.pt", map_location="cpu", weights_only=True)
        assert set(fit["ids"]) == {i for i, r in bank.items() if r["suite"] == s and r["split"] == "train"}
        assert len(fit["ids"]) == 300 and fit["weight"].shape[-1] == 50
    assert gate == decide(gate["cells"])
    assert {(c["suite"], c["style"]) for c in checks} == {(s, k) for s in SIZES for k in STYLES}
    return gate, checks


def audit_chip(s, w, style, bank, fit, name):
    """Validate live sampling and independently replay the saved arithmetic on CPU."""
    import torch
    from chip import Chip, WIDTH, GRID, onehot

    op = s.removesuffix("_double")
    weights = torch.load(OUT / (name + ".pt"), map_location="cpu", weights_only=True)
    assert weights["gate_w"].shape[1] == 1 and weights["gate_b"].numel() == 1
    assert weights["book"].shape[0] == 99 and all(torch.isfinite(x).all() for x in weights.values())
    chip = Chip(
        op,
        [(weights[k + "w"], weights[k + "b"]) for k in ("v", "k")],
        weights["book"],
        (weights["gate_w"], weights["gate_b"]),
    )
    chip.load_state_dict(weights, strict=True)
    assert len(weights["out_w"]) == GRID[op] ** 2
    a, b = torch.cartesian_prod(torch.arange(WIDTH[op]), torch.arange(WIDTH[op])).T
    expected = onehot(torch.tensor([operate(op, v, k) for v, k in zip(a.tolist(), b.tolist())]), 99)
    assert torch.equal(chip.alu(a, b), expected)
    assert len(a) == fit["meta"]["alu_verified"]
    visits = defaultdict(list)
    for row, p, age, loc, other, lock in fit["visits"]:
        tr = fit["training"][row]
        prompt = bank[tr["id"]]["prompts"][style]
        assert prompt["slots"][w - 1] == loc
        assert other == (prompt["slots"][2 - w] if len(prompt["slots"]) == 2 else -1)
        if w == 1:
            assert p == age and lock == -1
        else:
            (event,) = tr["prior"]
            assert event["reset_messages"] and event["pass_id"] + age == p and lock == event["position"]
        visits[row].append(p)
    for row, tr in enumerate(fit["training"]):
        start = 1 if w == 1 else (tr["prior"][0]["pass_id"] + 1 if tr["prior"] else 9)
        assert visits[row] == list(range(start, 9))
    return dict(cpu_verified_pairs=len(a), on_policy_visits=len(fit["visits"]))


def audit():
    bank = {r["id"]: r for r in data()}
    meta = read("preflight.json")
    import torch

    torch.set_num_threads(2)
    gate, checks = validate_pilot(bank)
    runs = parse("eval", bank, gate)
    results, tests, training = {}, {}, {}
    for (s, style), arms in schedule(gate).items():
        case = {a: runs[s, style, a] for a in arms}
        out = results.setdefault(s, {})[style] = {a: aggregate(items) for a, items in case.items()}
        for arm, records in case.items():
            if arm != DIRECT:
                reachable = [x for i, x in records.items() if x["pred"] in bank[i]["routes"][0].values()]
                out[arm].update(
                    reachable_count=len(reachable),
                    reachable_rate=len(reachable) / 100,
                    zero_rate=sum(x["pred"] == 0 for x in records.values()) / 100,
                    accuracy_given_reachable=sum(x["correct"] for x in reachable) / len(reachable)
                    if reachable
                    else None,
                )
            if arm in (SOFT, DYN, EXT, POS, AUTO):

                def good(i, x):
                    return len(x["walls"]) == len(bank[i]["zs"]) and all(
                        t["correct"] if arm in (SOFT, DYN) else (t.get("hit", True) and t["z_ok"])
                        for t in x["walls"]
                    )

                writes = [x for i, x in records.items() if good(i, x)]
                out[arm].update(
                    all_walls_correct=len(writes),
                    end_correct_with_good_walls=sum(x["correct"] for x in writes),
                )
            if arm in (AUTO, POS, EXT):
                for j, wall in enumerate(out[arm]["walls"]):
                    all_rows = [x for x in records.values() if len(x["walls"]) > j]
                    clean_rows = [
                        x for x in all_rows if all(t.get("hit", True) and t["z_ok"] for t in x["walls"][:j])
                    ]
                    pair_ok = [x for x in clean_rows if x["walls"][j]["v_ok"] and x["walls"][j]["k_ok"]]
                    wall.update(
                        prior_correct_n=len(clean_rows),
                        both_read_after_prior_correct=len(pair_ok),
                        final_correct_given_both_n=sum(x["correct"] for x in pair_ok),
                        alu_correct_despite_operand_error=sum(
                            x["walls"][j]["z_ok"] and not (x["walls"][j]["v_ok"] and x["walls"][j]["k_ok"])
                            for x in all_rows
                        ),
                    )
        if CF in case:
            out[CF]["original_accuracy"] = (
                sum(x["pred"] == bank[i]["gold"] for i, x in case[CF].items()) / 100
            )
            out[CF]["changed_rate"] = (
                sum(x["pred"] != case[EXT][i]["pred"] for i, x in case[CF].items()) / 100
            )
        for a, b in [(BASE, DYN), (SOFT, DYN), (BASE, EXT), (BASE, AUTO), (DYN, AUTO)]:
            if a in case and b in case:
                tests[s + "/" + style + "/" + a + "->" + b] = compare(case[a], case[b])
        if AUTO not in arms:
            continue
        assert s not in training
        training[s] = []
        for w in range(1, 2 + int(s.endswith("_double"))):
            name = s + f".w{w}"
            fit = read(name + ".fit.json")
            tr = fit["training"]
            assert len(tr) == 300 and {t["id"] for t in tr} == {
                i for i, r in bank.items() if r["suite"] == s and r["split"] == "train"
            }
            assert set(t["code"] for t in tr) == set(range(99))
            assert all(
                t["layer_counts"]["core"] == 96 and t["layer_counts"]["inflight_coda"] == 0 for t in tr
            )
            if w == 2:
                assert fit["meta"]["trajectory"] == "auto_w1_reset_live"
                assert (
                    sum(bool(t["prior"]) and t["prior"][0]["hit"] for t in tr) == fit["meta"]["prior_writes"]
                )
                for row, p, age, loc, other, lock in fit["visits"]:
                    (prior,) = tr[row]["prior"]
                    assert prior["reset_messages"] and p - prior["pass_id"] == age >= 1
                    assert prior["position"] == lock
            assert fit["meta"]["early_negatives"] > 0
            if s.endswith("_double"):
                assert fit["meta"]["other_negatives"] > 0
            checked = audit_chip(s, w, style, bank, fit, name)
            training[s].append(
                fit["meta"]
                | checked
                | {"style": style, "weights_sha256": sha256((OUT / (name + ".pt")).read_bytes()).hexdigest()}
            )
    for test, p in zip(tests.values(), holm(x["p"] for x in tests.values())):
        test["p_holm"] = p
    runtime = read("runtime.json")
    assert runtime["finished"] and runtime["loads"] == runtime["devices"] == 1
    assert runtime["cache"] == dict(disable_radix_cache=True, chunked_prefill_size=-1)
    assert all(
        sha256((HERE / name).read_bytes()).hexdigest() == digest for name, digest in runtime["hashes"].items()
    )
    counts = dict(
        scored_eval=sum(len(v) for v in runs.values()),
        pilot=240,
        pilot_fit_traces=4 * 300,
        native_and_replay=sum(x["n"] * 2 for x in checks),
        train_traces=300 * sum(map(len, training.values())),
    )
    assert sum(counts.values()) == runtime["fresh_requests"]
    assert counts["scored_eval"] == runtime["formal_records"]
    pilot = parse("pilot", bank, None)
    return dict(
        dynamic=dict(
            coda_entropy_max=ENTROPY,
            coda_last_visit=9,
            auto_last_visit=8,
            auto_gate="first positive round, largest logit among unlocked sites",
            serial_layers=132,
            budget="prelude + 10x12 core + final coda",
        ),
        runtime=runtime,
        counts=counts,
        preflight=meta,
        verify_native=checks,
        decision=gate,
        results=results,
        paired=tests,
        training=training,
        pilot_results={
            s: {
                k: {a: aggregate(rows) for (ss, kk, a), rows in pilot.items() if (s, k) == (ss, kk)}
                for k in STYLES
            }
            for s in SIZES
        },
        raw_sha256={n: sha256((OUT / n).read_bytes()).hexdigest() for n in ["pilot.jsonl", "eval.jsonl"]},
    )


if __name__ == "__main__":
    save("summary.json", audit())
