"""Compute the paired locked-slot comparison and audit raw attempted rewrites."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
from core.engine import MODEL_REGISTRY
from core.score import mcnemar_exact, parse_answer
from run_all import data, model_fingerprint, digest

AUDIT_PASSES = data.PASSES
LOCK = data.RESULTS_FULL
GOLD = data.DATA_DIR / data.FILES["eval"]


def indexed(path, digest=None):
    content = path.read_bytes()
    if digest and sha256(content).hexdigest() != digest:
        raise ValueError(f"Changed frozen file: {path}")
    records = {}
    for row in map(json.loads, content.splitlines()):
        key = row["item_id"]
        if key in records:
            raise ValueError(f"Duplicate {key} in {path}")
        records[key] = row
    return records


@dataclass(frozen=True)
class Audit:
    n: int
    minimal: int
    anti: int
    probability: float
    rewrites: int
    correct_s2: int

    @property
    def delta(self):
        return 100 * (self.anti - self.minimal) / self.n


def work_rewrite(row, item):
    """Only raw_work preserves the pre-filter line. Score its first assigned integer."""
    (slot,) = (s for s in row["slots"] if s["action"] == "WORK")
    if item["op_tiers"][slot["step"] - 1] != "T" or row["actions"][1] != "SKIP":
        raise ValueError(f"Unexpected slot assignment: {row['item_id']}")
    raw = slot["raw_work"].splitlines()
    match = re.fullmatch(r"\s*s2\s*=\s*(.+)", raw[0]) if raw else None
    if not match:
        return False, False
    # Accepted text and the stored thought have the s2 assignment removed.
    if any(re.search(r"(?m)^\s*s2\s*=", text) for text in (slot["admitted_work"], row["thought"])):
        raise ValueError(f"Unexpected retained s2 line: {row['item_id']}")
    return True, parse_answer(match[1], "int") == item["states"][2]


def locked(manifest):
    """Join by item_id against the Anti-EA subset at each pass."""
    gold = indexed(GOLD)
    panel_hash = sha256(GOLD.read_bytes()).hexdigest()
    ids = None
    groups = {False: [], True: []}
    for p in AUDIT_PASSES:
        name = f"locked_coda_lora_p{p}"
        minimal = indexed(LOCK / f"{name}_minimal_eat.jsonl")
        anti = indexed(LOCK / f"{name}_anti_ea.jsonl")
        if ids is None:
            ids = set(anti)
        if set(anti) != ids or len(ids) != 72 or minimal.keys() != gold.keys() or not ids <= gold.keys():
            raise ValueError(f"Check locked item coverage at pass {p}")
        for has_t, series in groups.items():
            outcomes, rewrites = [], []
            for key in sorted(ids):
                a, b, item = minimal[key], anti[key], gold[key]
                if ("T" in b["family"]) != has_t:
                    continue
                for r, policy in ((a, "minimal_eat"), (b, "anti_ea")):
                    if not (
                        r["p"] == p
                        and r["policy"] == policy
                        and not r["smoke"]
                        and r["model_tag"] == "coda_lora"
                        and r["panel_sha256"] == panel_hash
                        and r["lora_sha256"] == manifest["checkpoint_sha256"]
                        and r["model_sha256"] == manifest["model_sha256"]
                        and r["family"] == item["family"]
                        and r["gold"] == item["gold"]
                        and r["first_int_em"] == (parse_answer(r["answer"], "int") == item["gold"])
                    ):
                        raise ValueError(f"Unmatched {key} at pass {p} ({policy})")
                if a["actions"][:2] != ["SKIP", "VAL"] or b["actions"][:2] != ["VAL", "SKIP"]:
                    raise ValueError(f"Unexpected E/A swap: {key}")
                outcomes.append((a["first_int_em"], b["first_int_em"]))
                if has_t:
                    rewrites.append(work_rewrite(b, item))
            if len(outcomes) != (24 if has_t else 48):
                raise ValueError("Wrong T split")
            # Same two-sided exact paired test as E08. Do not pool repeats of the same items.
            prob = mcnemar_exact(outcomes.count((True, False)), outcomes.count((False, True)))
            series.append(
                Audit(
                    len(outcomes),
                    sum(x for x, _ in outcomes),
                    sum(y for _, y in outcomes),
                    prob,
                    sum(x for x, _ in rewrites),
                    sum(y for _, y in rewrites),
                )
            )
    return groups


if __name__ == "__main__":
    results = locked(
        {
            "checkpoint_sha256": digest(LOCK / "coda_lora.pt"),
            "model_sha256": model_fingerprint(MODEL_REGISTRY["varloop"].path),
        }
    )
    report = {str(k): [asdict(r) for r in rows] for k, rows in results.items()}
    data.write_atomic(LOCK.parent / "locked.json", data.json_bytes(report))
    print(json.dumps(report, indent=2))
