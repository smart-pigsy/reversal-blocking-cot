"""Merge only the two scoped measurements into the immutable previous run."""

from datetime import datetime
from hashlib import sha256
import json
import re
import numpy as np
from bank import OUT, HERE, ADD, MOD, read, save, lines, write_lines
from metrics import BANK, ENC, legal

ARMS = ("a+36", "a-36", "v+36", "random+36", "random-36", "shuffle+36", "shuffle-36")
LABELS = {"test": "加法", "sub": "真减法"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def reference(panel, arm):
    sign = 1 if "+" in arm else -1
    if panel == "sub" and not arm.startswith("v"):
        sign = -sign
    k = np.arange(10)
    wave = np.cos(np.deg2rad(36 * (k - sign))) - np.cos(np.deg2rad(36 * k))
    np.testing.assert_allclose(
        wave, sign * 2 * np.sin(np.deg2rad(18)) * np.sin(np.deg2rad(36 * k - 18 * sign)), atol=1e-14
    )
    return sign, wave


def bucket(delta, gold):
    d = np.arange(100)
    keep = d != gold
    labels = (d[keep] - gold) % 10
    sizes = np.bincount(labels, minlength=10)
    assert sizes.tolist() == [9] + [10] * 9
    return np.bincount(labels, weights=delta[keep], minlength=10) / sizes


def paths():
    orig = lines("paths.jsonl")
    raw = lines("patch_paths.jsonl")
    assert len(raw) == len(orig) == 120
    for p, q in zip(orig, raw, strict=True):
        assert all(p[k] == q[k] for k in ["host", "donor", "op", "native", "target"])
        assert p["native"] != p["target"] and set(p["predictions"]) == set(q["predictions"])
    out = {}
    for op in [ADD, MOD]:
        rows = [r for r in raw if r["op"] == op]
        assert len(rows) == len(set(r["host"] for r in rows)) == 60
        out[op] = {}
        for key in rows[0]["predictions"]:
            pred = [r["predictions"][key] for r in rows]
            changed = sum(t != r["native"] for t, r in zip(pred, rows))
            hits = sum(t == r["target"] for t, r in zip(pred, rows))
            out[op][key] = dict(
                n=60,
                flips=changed,
                rate=changed / 60,
                donor_hits=hits,
                follow=hits / 60,
                first_valid=legal(pred),
            )
    return out
