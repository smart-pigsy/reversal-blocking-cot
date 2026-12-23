"""Data selection and consistency checks adapted from the original figures."""

from __future__ import annotations

import math

from . import probes as source

SWAP_OPS = ("mod_only_m7", "sub_2digit", "mod_add_m23", "bitwise_xor_4b", "add_2d_carry")
READOUT_OPS = ("compare_gt", "lookup_dict")
ARMS = ("swap_last2", "swap_prompt_only")


def swap_data():
    d = source.read(source.PROBE)
    if not d["parity"]["passed"] or d["parity"]["cut_entry"] != d["protocol"]["gemma4"]["entry"]:
        raise ValueError("Check Gemma interchange parity")
    for op in (*SWAP_OPS, *READOUT_OPS):
        parity = d["parity"]["operators"][op]
        if not parity["passed"] or any(
            v.get("max_abs_diff", 0) != 0 for v in parity.values() if isinstance(v, dict)
        ):
            raise ValueError(f"Check exact swap parity for {op}")

    def readout(op, model, arm, subset):
        group = d["swaps"][op][model][subset]
        result, n = group[arm], group["n"]
        hits = result["follow_donor_n"]
        if hits + result["stay_host_n"] + result["other_n"] != n or not math.isclose(
            result["follow_donor"], hits / n
        ):
            raise ValueError(f"Donor outcomes disagree at {model}/{op}/{arm}")
        return hits, n

    badges = {}
    for model, spec in d["protocol"].items():
        # Only the pairs originally correct in both donor and host enter the badge.
        hits, ns = zip(*(readout(op, model, ARMS[1], "both_correct") for op in SWAP_OPS))
        pooled = readout("pooled", model, ARMS[1], "both_correct")
        controls = [readout(op, model, ARMS[1], "both_correct") for op in READOUT_OPS]
        if (sum(hits) + sum(h for h, _ in controls), sum(ns) + sum(n for _, n in controls)) != pooled:
            raise ValueError(f"Mismatch in pooled swap totals for {model}")
        badges[model] = spec["entry"], sum(hits), sum(ns)
    # These two interventions were measured independently. In particular, the
    # prefix score is not the complement of following the swapped answer slots.
    pairs = {op: [readout(op, "gemma4", arm, "all") for arm in ARMS] for op in READOUT_OPS}
    print("Arithmetic prefix swaps (both correct):", badges)
    print("Gemma donor follows (answer slots, prefix):", pairs)
    return badges, pairs
