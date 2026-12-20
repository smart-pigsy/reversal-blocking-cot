"""Answer parsing, logits-based scoring and exact statistical summaries."""

from collections import defaultdict
import math
import re
import warnings

import numpy as np

from .prompt import decode, encode

ANSWER_END = r"(?=$|\s|[.!?,;)](?:\s|$))"
LEADING_INTEGER = re.compile(r"^\s*([0-9]+)" + ANSWER_END)
LEADING_ANSWER = {"int": LEADING_INTEGER, "upper_char": re.compile(r"^\s*([A-Z])" + ANSWER_END)}
THINKING = re.compile(r"<\/?think>|<\|content_thinking\|>|<\|channel>thought", re.I)
REFUSAL_WORDS = ("Cannot", "Sorry", "Unable", "I", "❌", "(missing)")
REFUSAL_TEXT = re.compile(
    r"^\s*(?:cannot\b|can't\b|sorry\b|unable\b|"
    r"i\s+(?:can't|cannot|won't|will not|don't|am unable|am sorry|refuse|decline)\b|❌|\(missing\))",
    re.I,
)
REFUSAL_LIMIT = 0.02


def parse_answer(text, answer_type):
    """Parse the answer prefix. Domain membership is a separate scoring decision."""
    match = LEADING_ANSWER[answer_type].match(text)
    if not match:
        return None
    return int(match[1]) if answer_type == "int" else match[1]


def score_text(text, gold, answer_type, *, domain=None, domain_size=None, demo_answers=()):
    leaked = bool(THINKING.search(text))
    parsed_raw = None if REFUSAL_TEXT.match(text) else parse_answer(text, answer_type)
    in_domain = parsed_raw is not None and (domain is None or parsed_raw in domain)
    pred = parsed_raw if in_domain else None
    demo_answers = set(demo_answers)
    if domain is not None:
        demo_answers = {answer for answer in demo_answers if answer in domain}
        domain_size = len(domain) if domain_size is None else domain_size
    if domain_size is not None and not 0 < domain_size >= len(demo_answers):
        raise ValueError("Invalid demo answer domain size")
    # The raw copy event requires a wrong answer. Its uniform chance also excludes gold.
    copy_chance = (
        (len(demo_answers) - (gold in demo_answers)) / domain_size if domain_size is not None else None
    )
    return {
        "Raw": in_domain and pred == gold and not leaked,
        "prediction": pred,
        "parsed_raw": parsed_raw,
        "in_domain": in_domain,
        "out_of_domain": parsed_raw is not None and not in_domain,
        "thinking_leaked": leaked,
        "refused": parsed_raw is None,
        "demo_copy": in_domain and pred != gold and pred in demo_answers,
        "demo_answer_coverage": len(demo_answers) / domain_size if domain_size is not None else None,
        "demo_copy_chance": copy_chance,
        "dot_run": bool(re.search(r"(?:\.\s*){3,}", text)),
        "counting_run": bool(re.search(r"\b\d+(?:[\s,]+\d+){2,}\b", text)),
        "newline_run": bool(re.search(r"\n\s*\n", text)),
    }


def choice_token_ids(tokenizer, choices):
    """Map disjoint single-token choices to exact bare and leading-space forms."""
    mapping, owners = {}, {}
    for choice in choices:
        ids = set()
        for form in (str(choice), " " + str(choice)):
            tokens = encode(tokenizer, form)
            if len(tokens) == 1 and decode(tokenizer, tokens) == form:
                ids.add(tokens[0])
        if not ids:
            raise ValueError(f"Choice {choice!r} lacks a single-token form")
        for token in ids:
            if token in owners:
                raise ValueError(f"Choice token collision: {choice!r} and {owners[token]!r}")
            owners[token] = choice
        mapping[choice] = sorted(ids)
    if len(mapping) < 2:
        raise ValueError("Scoring requires at least two distinct choices")
    return mapping


def refusal_token_ids(tokenizer, mapping):
    excluded = {token for ids in mapping.values() for token in ids}
    return sorted(
        {
            ids[0]
            for word in REFUSAL_WORDS
            for prefix in ("", " ")
            if (ids := encode(tokenizer, prefix + word)) and ids[0] not in excluded
        }
    )


def score_logits(logits, mapping, gold, refusal_ids=()):
    """Use complete label logits and keep the option log masses for held-out LOO."""
    logits = np.asarray(logits)
    tokens = [token for ids in mapping.values() for token in ids]
    if len(set(tokens)) != len(tokens) or set(tokens) & set(refusal_ids):
        raise ValueError("Choice/refusal token collision")
    scores = {label: float(np.logaddexp.reduce(logits[ids])) for label, ids in mapping.items()}
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("Nonfinite candidate scores")
    forced = max(scores, key=scores.get)
    ref = max((float(logits[token]) for token in refusal_ids), default=-math.inf)
    alternatives = [v for key, v in scores.items() if key != gold]
    return {
        "FC": forced == gold if alternatives else None,
        "forced_choice": forced,
        "choice_scores": scores,
        "M_ans": scores[gold] - max(alternatives) if alternatives else None,
        "M_ref": ref - scores[forced] if math.isfinite(ref) else None,
    }


def leave_one_out(records, *, bucket=lambda row: None):
    groups = defaultdict(list)
    for row in records:
        groups[bucket(row), tuple(row["choice_scores"])].append(row)
    for group in groups.values():
        scores = np.array([list(row["choice_scores"].values()) for row in group], dtype=float)
        # Remove the per-row additive offset before estimating option priors.
        scores -= np.logaddexp.reduce(scores, axis=1, keepdims=True)
        for i, row in enumerate(group):
            row["LOO"] = None
            if len(group) > 1 and len(row["choice_scores"]) > 1:
                prior = (scores.sum(axis=0) - scores[i]) / (len(group) - 1)
                winner = list(row["choice_scores"])[int((scores[i] - prior).argmax())]
                row["LOO"] = str(winner) == str(row["choice_gold"])


def summarize(records, *, experiment="E04", warn=True):
    records = list(records)

    def mean(key):
        values = [row[key] for row in records if row.get(key) is not None]
        return sum(values) / len(values) if values else None

    refusal, copy = mean("refused"), mean("demo_copy")
    covered = [row for row in records if row.get("demo_answer_coverage") is not None]
    unsaturated = [row for row in covered if row["demo_answer_coverage"] < 1]
    eligible_copy = sum(row["demo_copy"] for row in unsaturated) / len(unsaturated) if unsaturated else None
    eligible_chance = (
        sum(row["demo_copy_chance"] for row in unsaturated) / len(unsaturated) if unsaturated else None
    )
    excess = eligible_copy - eligible_chance if unsaturated else None
    flags = {
        "high_refusal": refusal is not None and refusal > REFUSAL_LIMIT and experiment != "E09",
        "demo_copy_blocks_capability": eligible_copy is not None
        and eligible_copy >= 0.50
        and (excess >= 0.20 or math.isclose(excess, 0.20, abs_tol=1e-12, rel_tol=0)),
        "small_domain_demo_overlap": len(covered) != len(unsaturated),
    }
    if warn and (flags["high_refusal"] or flags["demo_copy_blocks_capability"]):
        warnings.warn(", ".join(key for key, value in flags.items() if value), RuntimeWarning, stacklevel=2)
    answered = [row["Raw"] for row in records if row.get("refused") is False and "Raw" in row]
    refused_fc = [row["FC"] for row in records if row.get("refused") and row.get("FC") is not None]
    return {
        **{key: mean(key) for key in ("Raw", "FC", "LOO", "M_ans", "M_ref", "thinking_leaked")},
        "n": len(records),
        "refusal_rate": refusal,
        "demo_copy_rate": copy,
        "flags": flags,
        "out_of_domain_rate": mean("out_of_domain"),
        "demo_answer_coverage": mean("demo_answer_coverage"),
        "demo_copy_chance": mean("demo_copy_chance"),
        "demo_copy_excess": excess,
        "raw_among_nonrefused": sum(answered) / len(answered) if answered else None,
        "fc_on_refused": sum(refused_fc) / len(refused_fc) if refused_fc else None,
        "capability_evidence": bool(records) and not flags["demo_copy_blocks_capability"],
    }


def mcnemar_exact(left_only, right_only):
    if min(left_only, right_only) < 0:
        raise ValueError("Discordant counts must be nonnegative")
    total = left_only + right_only
    count = sum(math.comb(total, k) for k in range(min(left_only, right_only) + 1))
    return min(1.0, (2 * count) / (1 << total))


def holm(p_values):
    p_values = list(p_values)
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("Expected p-values in [0, 1]")
    adjusted = [None] * len(p_values)
    running = 0.0
    for rank, i in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running = min(1.0, max(running, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def wilson(successes, total, z=1.959963984540054):
    if not 0 <= successes <= total or z <= 0:
        raise ValueError("Invalid binomial count or confidence multiplier")
    if not total:
        return None
    p = successes / total
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    distance = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / scale
    return max(0.0, center - distance), min(1.0, center + distance)


def kaplan_meier_quantiles(times, observed, quantiles=(0.25, 0.5, 0.75)):
    """Quantiles of event time. None indicates a quantile beyond observed support."""
    events = defaultdict(list)
    for time, event in zip(times, observed, strict=True):
        if not math.isfinite(time) or time < 0:
            raise ValueError("Invalid event time")
        events[time].append(bool(event))
    quantiles = tuple(quantiles)
    if any(not 0 < q < 1 for q in quantiles):
        raise ValueError("Quantiles must be in (0, 1)")
    result = dict.fromkeys(quantiles)
    at_risk, survival = sum(map(len, events.values())), 1.0
    for time, tied in sorted(events.items()):
        survival *= 1 - sum(tied) / at_risk
        for q in quantiles:
            if result[q] is None and survival <= 1 - q:
                result[q] = time
        at_risk -= len(tied)
    return result
