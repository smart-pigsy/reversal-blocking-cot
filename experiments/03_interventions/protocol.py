"""Frozen routing for the paired 20-question pilot."""

from bank import (
    CLEAN,
    ASSERT,
    STYLES,
    ADD,
    MOD,
    T1,
    T2,
    BASE,
    ORACLE,
    CORE,
    KEEP,
    SOFT,
    DYN,
    AUTO,
    POS,
    EXT,
    NAIVE,
    DIRECT,
    CF,
    P1,
    COMPILED,
    read,
)

SIZES = (ADD, ADD + "_double")


def decide(cells):
    meta = read("preflight.json")
    assert (meta["oracle_min"], meta["coda_min"]) == (12, 9)
    by = {(c["suite"], c["style"]): c for c in cells}
    assert len(by) == 4 and all(c["n"] == 20 for c in cells)
    oracle = {s: {k: by[s, k]["oracle"] >= 12 for k in STYLES} for s in SIZES}
    clean_ok = {s: oracle[s][CLEAN] and by[s, CLEAN]["coda"][0] >= 9 for s in SIZES}
    unified = all(clean_ok.values())
    plans = {}
    for s in SIZES:
        # Do not advance a geometry without a usable Oracle.
        p1 = CLEAN if clean_ok[s] else None
        compiled = CLEAN if unified else ASSERT if oracle[s][ASSERT] else CLEAN if oracle[s][CLEAN] else None
        plans[s] = dict(p1=p1, compiled=compiled)
    return dict(
        cells=cells,
        unified=unified,
        plans=plans,
        stop_all=not any(p["compiled"] for p in plans.values()),
        oracle_min=12,
        coda_min=9,
    )


def schedule(decision):
    """Group by suite and context, sharing reference arms only for identical prompts."""
    runs = {}
    for path, suites in [("p1", P1), ("compiled", COMPILED)]:
        for s in suites:
            size = SIZES[int(s.endswith("_double"))]
            style = decision["plans"][size][path]
            if not style:
                continue
            arms = runs.setdefault((s, style), [BASE, ORACLE])
            if path == "p1":
                arms.extend([CORE, KEEP, SOFT, DYN])
                if s in (T1, T2):
                    arms.append(DIRECT)
            else:
                arms.extend([NAIVE, EXT, CF, POS, AUTO] if s in (ADD, MOD) else [EXT, POS, AUTO])
    return runs
