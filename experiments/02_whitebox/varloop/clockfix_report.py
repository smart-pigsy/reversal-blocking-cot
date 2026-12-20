"""Aggregate the decimal rotation and matched controls."""

from datetime import datetime
import re
import sys
import numpy as np
from bank import OUT, HERE, read, save, lines, write_lines, decode
from metrics import BANK, ENC, TOKENIZER, legal
from patch_report import bucket, reference, digest, LABELS
from clockfix import ARMS, PHASE_SEED


def tens(token):
    text = decode(TOKENIZER, [int(token)]).strip()
    return int(text) // 10 if re.fullmatch(r"[0-9]+", text) else -1


def rotation():
    raw = lines("clockfix_raw.jsonl")
    before = lines("patch_clock.jsonl")
    assert len(raw) == len(before) == 250
    assert all(r["id"] == p["id"] for r, p in zip(raw, before))
    prior = {r["id"]: r for r in before}
    stats = {}
    projections = []
    for panel, n in [("test", 150), ("sub", 100)]:
        rows = [r for r in raw if r["panel"] == panel]
        assert len(rows) == n and [r["id"] for r in rows] == [
            r["id"] for r in BANK.values() if r["panel"] == panel
        ]
        for r in rows:
            b = BANK[r["id"]]
            assert r["gold"] == b["gold"] == b["v"] + (1 if panel == "test" else -1) * b["a"]
            assert set(r["arms"]) == set(ARMS)
            for angle in ("+36", "-36"):
                assert abs(r["arms"]["a" + angle]["norm"] - r["arms"]["random" + angle]["norm"]) < 1e-7
        native = np.array([r["top"] for r in rows])
        native_tens = np.array(list(map(tens, native)))
        gold = np.array([r["gold"] for r in rows])
        target = np.array([ENC[r["id"]]["tail"][0] for r in rows])
        baseline = np.asarray([r["logp"] for r in rows], dtype=float)
        assert baseline.shape == (n, 100)
        coarse = np.asarray([r["coarse"] for r in rows])
        sums = np.array([BANK[r["id"]]["v"] + BANK[r["id"]]["a"] for r in rows])
        result = dict(
            n=n,
            baseline=float(np.mean(native == target)),
            first_valid=legal(native),
            arms={},
            prior_top_equal=sum(r["top"] == prior[r["id"]]["top"] for r in rows),
            prior_max_logp_diff=float(abs(baseline - np.array([prior[r["id"]]["logp"] for r in rows])).max()),
            native_tens_correct=float(np.mean(native_tens == gold // 10)),
            native_coarse_sum_mae=float(np.mean(abs(coarse - sums))),
            zero_deg=dict(
                n=n,
                max_abs_diff=0,
                buckets=[0.0] * 10,
                changed=0,
                r=None,
                t=None,
                sign=0,
                positive_projection_n=0,
                positive_projection_fraction=0.0,
                first_valid=legal(native),
                accuracy=float(np.mean(native == target)),
                norm=0.0,
                actual_norm=0.0,
                tens_retained_n=int(sum(native_tens >= 0)),
                tens_retention=float(np.mean(native_tens >= 0)),
                mean_coarse_shift=0.0,
                mean_abs_coarse_shift=0.0,
                max_abs_coarse_shift=0.0,
                readout_tens_retention=1.0,
            ),
        )
        for arm in ARMS:
            sign, wave = reference(panel, arm)
            values = [r["arms"][arm] for r in rows]
            delta = np.array([a["logp"] for a in values], dtype=float) - baseline
            assert delta.shape == (n, 100) and np.isfinite(delta).all()
            bins = np.stack([bucket(d, r["gold"]) for d, r in zip(delta, rows, strict=True)])
            average = bins.mean(0)
            projection = bins @ wave / (wave @ wave)
            amp = projection * (2 * np.sin(np.pi / 10))
            se = projection.std(ddof=1) / np.sqrt(n)
            top = np.array([a["top"] for a in values])
            top_tens = np.array(list(map(tens, top)))
            kept = (native_tens >= 0) & (top_tens == native_tens)
            post = np.asarray([v["coarse"] for v in values])
            drift = post - coarse
            assert np.isfinite(drift).all()
            for i, r in enumerate(rows):
                projections.append(
                    dict(
                        id=r["id"],
                        arm=arm,
                        sign=sign,
                        buckets=bins[i].tolist(),
                        projection=float(projection[i]),
                        amplitude=float(amp[i]),
                        coarse_shift=float(drift[i]),
                        tens_retained=bool(kept[i]),
                    )
                )
            result["arms"][arm] = dict(
                sign=sign,
                theory=wave.tolist(),
                buckets=average.tolist(),
                r=float(np.corrcoef(average, wave)[0, 1]) if average.std() else None,
                projection=float(projection.mean()),
                mean_amplitude=float(amp.mean()),
                t=float(projection.mean() / se) if se else None,
                positive_projection_n=int(sum(projection > 0)),
                positive_projection_fraction=float(np.mean(projection > 0)),
                changed=int(sum(native != top)),
                changed_rate=float(np.mean(native != top)),
                accuracy=float(np.mean(top == target)),
                delta_pp=100 * (int(sum(top == target)) - int(sum(native == target))) / n,
                first_valid=legal(top),
                norm=float(np.mean([v["norm"] for v in values])),
                actual_norm=float(np.mean([v["actual_norm"] for v in values])),
                mean_coarse_shift=float(drift.mean()),
                mean_abs_coarse_shift=float(abs(drift).mean()),
                max_abs_coarse_shift=float(abs(drift).max()),
                tens_retained_n=int(sum(kept)),
                tens_retention=float(kept.mean()),
                tens_correct=float(np.mean(top_tens == gold // 10)),
                readout_tens_retention=float(np.mean(np.rint(post) // 10 == np.rint(coarse) // 10)),
            )
        stats[panel] = result
    write_lines("clockfix_projections.jsonl", projections)
    return stats
