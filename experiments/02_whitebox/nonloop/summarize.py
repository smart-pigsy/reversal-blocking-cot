"""Check raw records against the locked pairs and the two source models."""

import json
from collections import Counter

from probes import METHODS, MODELS
from shared import CODE, E04, FREEZE, MODES, OPS, OUT, PAIRS, buckets, check, inputs, qfile, read, save, sha


def records(name):
    return [json.loads(line) for line in (OUT / name).read_bytes().splitlines()]


def aggregate(items):
    def rate(group):
        result = dict(n=len(group))
        for mode in MODES:
            f, h = (sum(r[mode][k] for r in group) for k in ("follow_donor", "stay_host"))
            check(not any(r[mode]["follow_donor"] and r[mode]["stay_host"] for r in group), mode)
            result[mode] = dict(
                follow_donor_n=f,
                stay_host_n=h,
                other_n=len(group) - f - h,
                follow_donor=f / len(group) if group else None,
                stay_host=h / len(group) if group else None,
            )
        return result

    return dict(all=rate(items), both_correct=rate([r for r in items if r["base_A_ok"] and r["base_B_ok"]]))


def verify_pairs(data, audit, behavior):
    lookup = {r["id"]: r for r in data["rows"]}
    gemma = records("swaps.jsonl")
    check(len(gemma) == 276 and Counter(r["op"] for r in gemma) == PAIRS, "pair count")
    ref = {c["op"]: c["swaps"] for c in read(E04 / "summary.json")["cells"] if c["cohort"] == "qwen38_t1"}
    qwen, summary = [], {}
    changed = []
    for op in PAIRS:
        path = qfile(op, "stage3a")
        check(sha(path) == audit["qwen"][op]["pairs_sha256"], op)
        matches = read(path)["records"]
        qwen.extend(matches)
        q = aggregate(matches)
        for group, suffix, key in [
            ("all", "", "n_pairs"),
            ("both_correct", "_both_correct", "n_both_correct"),
        ]:
            check(
                q[group]["n"] == ref[op][key]
                and all(q[group][m]["follow_donor"] == ref[op][m + suffix] for m in MODES),
                op,
            )
        summary[op] = dict(qwen38=q, gemma4=aggregate([r for r in gemma if r["op"] == op]))
    for p, q, g in zip(data["pairs"], qwen, gemma, strict=True):
        check(p.items() <= g.items() and all(p[k] == q[k] for k in ("host", "donor")), p)
        a, b = [lookup[p[k]] for k in ("host", "donor")]
        check(
            g["length"] == len(a["ids"]) == len(b["ids"])
            and g["gold_A"] == a["gold_ids"][0]
            and g["gold_B"] == b["gold_ids"][0],
            p,
        )
        for side, row in zip("AB", (a, b)):
            token_id = g["base_" + side]
            check(g["base_" + side + "_ok"] == (token_id == g["gold_" + side]), p)
            if token_id != behavior[row["id"]]["generated_ids"][0]:
                changed.append(row["id"])
        for m in MODES:
            z = g[m]["argmax"]
            check(g[m]["follow_donor"] == (z == g["gold_B"]) and g[m]["stay_host"] == (z == g["gold_A"]), p)
    summary["pooled"] = dict(gemma4=aggregate(gemma), qwen38=aggregate(qwen))
    return summary, changed


def verify_behavior(rows):
    logs = records("behavior.jsonl")
    order = {i: k for k, b in enumerate(buckets(rows), 1) for i in b}
    for i, (log, r) in enumerate(zip(logs, rows, strict=True)):
        check(
            log["id"] == r["id"]
            and log["op"] == r["op"]
            and log["batch"] == order[i]
            and log["length"] == len(r["ids"])
            and log["gold"] == r["gold"]
            and 1 <= len(log["generated_ids"]) <= 8
            and log["exact"] == (log["text"] == str(r["gold"]))
            and log["first_ok"] == (log["generated_ids"][0] == r["gold_ids"][0]),
            r["id"],
        )

    def summarize(group):
        counts = {k: sum(r[k] for r in group) for k in ("Raw", "exact", "first_ok", "thinking_leaked")}
        return dict(
            n=len(group),
            **counts,
            accuracy=counts["Raw"] / len(group),
            exact_accuracy=counts["exact"] / len(group),
            first_accuracy=counts["first_ok"] / len(group),
        )

    behavior = {op: summarize([r for r in logs if r["op"] == op]) for op in OPS}
    behavior["pooled"] = summarize(logs)
    return {r["id"]: r for r in logs}, behavior


def main():
    data, audit = inputs()
    run = read(OUT / "run.json")
    for name, digest in run["hashes"].items():
        check(sha(OUT / name) == digest, name)
    parity = read(OUT / "parity.json")
    check(parity["passed"] and set(parity["operators"]) == set(PAIRS), "gate coverage")
    for op, g in parity["operators"].items():
        check(
            g["passed"]
            and g["vocab"] == 262144
            and g["cross_vs_host_max_abs_diff"] > 1e-3
            and all(
                g[k] == dict(max_abs_diff=0.0, bit_identical=True)
                for k in (
                    "native_hooked",
                    "native_hooked_B",
                    "self_full",
                    "self_swap_last2",
                    "self_swap_prompt_only",
                    "cross_donor",
                )
            ),
            op,
        )
    logs, behavior = verify_behavior(data["rows"])
    swaps, changed = verify_pairs(data, audit, logs)
    probes = read(OUT / "probes.json")
    check(
        probes["run_sha256"] == sha(OUT / "run.json")
        and probes["input_sha256"] == audit["input_sha256"]
        and probes["qwen_rbf_values_checked"] == 1536
        and probes["qwen_rbf_max_abs_diff"] == 0,
        "probe audit",
    )
    compare = {}
    for op in OPS:
        compare[op] = {}
        for model, (depth, cut, mid) in MODELS.items():
            compare[op][model] = {}
            for method in METHODS:
                curves = probes["operators"][op][model][method]
                points = {}
                for slot in ("colon_slot", "digit_slot"):
                    c = curves[slot]
                    check([p["layer"] for p in c["trajectory"]] == list(range(depth)), op)
                    points[slot] = dict(
                        first_ge_05=c["first_ge_05"],
                        peak_layer=c["peak_layer"],
                        peak_skill=c["peak_skill"],
                        pre_cut=c["trajectory"][cut - 1],
                        mid=c["trajectory"][mid],
                    )
                compare[op][model][method] = dict(
                    **points, digit_minus_colon_first=curves["digit_minus_colon_first"]
                )
    coverage = {
        m: {
            method: [op for op in OPS if compare[op][m][method]["digit_slot"]["mid"]["skill"] >= 0.5]
            for method in METHODS
        }
        for m in MODELS
    }
    save(
        "summary.json",
        dict(
            **FREEZE,
            mid_digit_ge_05=coverage,
            run=run,
            parity=parity,
            preflight_sha256=sha(OUT / "preflight.json"),
            code_sha256={p.name: sha(p) for p in CODE.iterdir() if p.suffix in (".py", ".sh")},
            protocol={m: dict(layers=n, entry=cut, mid=mid) for m, (n, cut, mid) in MODELS.items()},
            behavior=behavior,
            singleton_vs_bucket_first_argmax_changes=changed,
            swaps=swaps,
            comparison=compare,
            probes=probes,
        ),
    )
    print(behavior["pooled"], swaps["pooled"], "changed", changed)


if __name__ == "__main__":
    main()
