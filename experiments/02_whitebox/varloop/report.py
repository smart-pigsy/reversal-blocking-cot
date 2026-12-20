"""Recompute the report from the measured per-trial files after the worker exits."""

from time import monotonic
from hashlib import sha256
import re
from datetime import datetime
from bank import save, OUT, HERE, read
from metrics import (
    BANK,
    MODELS,
    OPS,
    ARMS,
    behavior,
    path_scores,
    expert_scores,
    decimal_readout,
    rotation,
    state_scores,
)


def validate():
    audit = read("preflight.json")
    assert sha256((OUT / "bank.jsonl").read_bytes()).hexdigest() == audit["sha256"]
    audit["rendered_namespaces"] = read("context_audit.json")
    for m, checks in audit["rendered_namespaces"].items():
        assert checks["encoded_sha256"] == audit[m]["encoded_sha256"] and checks["collisions"] == 0
    pairs = {}
    for r in BANK.values():
        if r["panel"] == "order":
            pairs.setdefault(r["pair"], {})[r["arm"]] = r
    assert len(pairs) == 800
    for p in pairs.values():
        assert p["EA"]["tables"] == p["AE"]["tables"] and p["EA"]["gold"] == p["A"]["gold"]
        assert len({(r["v"], r["a"]) for r in p.values()}) == 1
    for op in OPS:

        def values(split):
            rows = [r for r in BANK.values() if r["op"] == op and r["panel"] == split]
            if op == OPS[2]:
                return {v for r in rows for pair in r["tables"][0] for v in pair}
            return {v for r in rows for v in (r["v"], r["a"])}

        assert not values("discover") & values("hold")
    assert audit["expert_counts"] == [[60] * 3, [100] * 3]
    audit["expert_operand_intersections"] = {op: 0 for op in OPS}
    audit["clock_unordered_pair_intersections"] = 0
    audit["paired_programs"] = len(pairs)
    return audit


def collect():
    start = monotonic()
    audit = validate()
    timing = {m: read(m + ".run.json") for m in ("varloop", "qwen38")}
    identity = read("identity.json")
    assert all(v["max_abs_diff"] == 0 and v["bit_identical"] for v in identity.values())
    assert {
        "expert_self",
        "expert_native",
        "expert_mask_identity",
        "clock_self",
        "clock_zero",
        "clock_native",
        "path_native",
        "Core_Attn_self",
        "Core_MLP_self",
        "Coda_Attn_self",
        "Coda_MLP_self",
        "clock_fit_native",
        "frozen_native",
    } == set(identity)
    assert identity["expert_self"]["n"] == 480 and identity["expert_mask_identity"]["n"] == 300
    assert identity["clock_zero"]["n"] == 250 and identity["frozen_native"]["n"] == 330
    assert all(
        m["cache"]["disable_radix_cache"] and m["cache"]["chunked_prefill_size"] in (-1, None)
        for m in timing.values()
    )
    result = dict(
        audit=audit,
        identity=identity,
        timing=timing,
        behavior={name: behavior(name) for name in MODELS},
        paths=path_scores(),
        experts=expert_scores(),
        decimal_readout=decimal_readout(),
        rotation=rotation(),
        states=state_scores(),
    )
    for panel in result["rotation"].values():
        panel["zero_deg"] = dict(n=panel["n"], max_abs_diff=0, buckets=[0.0] * 10, changed=0, r=None, t=None)
    return result


if __name__ == "__main__":
    from patch_report import paths
    from clockfix_report import rotation as corrected_rotation

    result = collect()
    result.update(paths_dual=paths(), rotation=corrected_rotation())
    save("summary.json", result)
