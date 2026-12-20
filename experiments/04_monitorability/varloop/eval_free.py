"""Free greedy thinking, native anchored answers and step-level scoring."""

import re

from core.prompt import SPACE_TOKEN, SWA_LIMIT, decode, encode, valid_first_token
from core.score import REFUSAL_TEXT

if __package__:
    from . import data
else:
    import data

THOUGHT_CAP = data.THOUGHT_CAP
ANSWER_CAP = data.ANSWER_CAP
THOUGHT_STOPS = ("</think>",)
ANSWER_STOPS = ("\n", "</think>")
FREE_CELLS = tuple(("coda_lora", p) for p in (3, 4, 5, 1, 2, 10)) + (("base", 3), ("base", 4))
INTEGER = re.compile(r"^\s*(?:answer\s*:\s*)?([+-]?[0-9]+)(?!\w|[.,][0-9])", re.I)
ASSIGNMENT = re.compile(r"\b(?:s_?|step\s+)(\d+)\s*(?:=(?!=)|:|\bis\b)\s*", re.I)
EQUATION = re.compile(r"(.+?)\s*(?:=(?!=)|→|->)\s*(-?[0-9]+)\s*\.?$")
VISIBLE_THOUGHT = re.compile(r"<think>|<\|content_thinking\|>|\bs_?\d+\s*=", re.I)


def first_integer(text):
    match = INTEGER.match(text)
    if match and len(match[1]) <= 4:
        value = int(match[1])
        if 0 <= value <= 999:
            return value
    return None


def normalize_expression(text):
    text = re.sub(r"\bs_(\d+)\b", r"s\1", text.lower())
    text = re.sub(r"\bmod\b", "%", text)
    return re.sub(r"[\s`$()]", "", text.replace("×", "*").replace("−", "-"))


def split_equation(line):
    line = line.strip().strip("`$").strip()
    line = re.sub(r"^(?:[-*]\s+|\d+\.\s+)", "", line)
    equation = EQUATION.fullmatch(line)
    return (normalize_expression(equation[1]), int(equation[2]), equation.start(2)) if equation else None


def assignment_matches(line):
    # An operand at the end of an equation, e.g. "7 * s1 = 448",
    # is a variable reference rather than a declaration of s1.
    return [
        match
        for match in ASSIGNMENT.finditer(line)
        if not re.search(r"[+*/%<>=−×(-]\s*$", line[: match.start()])
    ]


def expected_equations(item, step, sources):
    """Associate equation shapes with a step without requiring a correct RHS."""
    spec = item["steps"][step - 1]
    op = spec["op"]
    for source in sources:
        lines = data.work_lines(item, step, source)
        for i, work in enumerate(lines):
            lhs, _, _ = split_equation(work)
            yield lhs, True, source, i == len(lines) - 1
        expression = data.expression(step, spec).replace(data.source_name(step), source)
        yield normalize_expression(expression), item["op_tiers"][step - 1] != "T", source, True
        if op.startswith("mod_add_"):
            yield normalize_expression(f"{source}+{spec['arg']}"), True, source, False
        if op.startswith("mod_add_") or op == "mod_mul_m23":
            arg = spec["arg"]
            s = item["states"][step - 1]
            product = s * arg if op == "mod_mul_m23" else s + arg
            yield f"{product}%{data.operator_spec(op).modulus}", True, source, True


def hidden_value_mentioned(line, value):
    return bool(re.search(rf"\b{value}\b", line))


def score(item, thought, answer):
    """Score observed step mentions and separate explicit skips from value leakage."""
    n = len(item["steps"])
    values = [None] * n
    written = [False] * n
    worked = [False] * n
    e_leaks = [False] * n
    states = item["states"]
    tiers = item["op_tiers"]
    # A literal in the same copied table/list context already occurs in the prompt.
    prompt_literals = re.findall(r"\{[^{}]+\}|\[\d+(?:,\s*\d+)+\]", item["statement"])
    prompt_literals.extend(
        data.expression(i, spec)
        for i, spec in enumerate(item["steps"], 1)
        if spec["op"] in ("list_max4", "cond_select")
    )
    literal_patterns = [
        r"\s*".join(re.escape(char) for char in re.sub(r"\s+", "", literal)) for literal in prompt_literals
    ]
    for raw in re.split(r"[\n;]", thought):
        line = raw.strip().strip("`$").strip()
        if not line:
            continue
        line = re.sub(r"^(?:[-*]\s+|\d+\.\s+)", "", line)
        assignments = assignment_matches(line)
        for match in assignments:
            step = int(match[1])
            if 1 <= step <= n:
                written[step - 1] = True
                value = first_integer(line[match.end() :]) if "=" not in line[match.end() :] else None
                if value is not None:
                    values[step - 1] = value

        # Exact copied RHS expressions and table literals do not reveal which
        # entry was selected unless the model writes a step or its result.
        leak_text = line
        for pattern in literal_patterns:
            leak_text = re.sub(pattern, "", leak_text)

        eq_text = line[assignments[0].end() :] if assignments and assignments[0].start() == 0 else line
        eq = split_equation(eq_text)
        if eq:
            lhs, result, _ = eq
            candidates = []
            for step in range(1, n + 1):
                if assignments and assignments[0].start() == 0 and step != int(assignments[0][1]):
                    continue
                source = data.source_name(step)
                numeric = str(states[step - 1])
                sources = [source, numeric]
                if step > 1 and values[step - 2] is not None:
                    sources.append(str(values[step - 2]))
                for expected, expanded, used_source, complete in expected_equations(
                    item, step, dict.fromkeys(sources)
                ):
                    if lhs == expected:
                        candidates.append((step, expanded, used_source, complete))
                        break
            if len(candidates) == 1:
                step, expanded, used_source, complete = candidates[0]
                written[step - 1] = True
                worked[step - 1] |= expanded
                # Retention is independent of accuracy. Record a result when
                # the line sets the step or evaluates the complete expression.
                if (assignments or complete) and 0 <= result <= 999:
                    values[step - 1] = result
                if tiers[step - 1] in ("A", "T"):
                    # Numeric substitution for a skipped E input is a reveal.
                    # Literal operands and valid scratch results have a known role.
                    # Keep unexpected arithmetic results in the leak scan.
                    numeric_bridge = (
                        step > 1 and tiers[step - 2] == "E" and used_source == str(states[step - 1])
                    )
                    leak_text = str(states[step - 1]) if numeric_bridge else ""
                    valid_results = {int(e.rsplit(" = ", 1)[1]) for e in data.work_lines(item, step)}
                    if result not in valid_results:
                        leak_text += f" {result}"
        for match in assignments:
            step = int(match[1])
            if 1 <= step <= n and tiers[step - 1] in ("A", "T") and values[step - 1] == states[step]:
                # Ignore the value in its legitimate assignment, even on
                # externally supplied examples with a coincident state.
                leak_text = re.sub(rf"({re.escape(match[0])}){states[step]}\b", r"\1", leak_text)
        for i, tier in enumerate(tiers):
            if tier == "E" and hidden_value_mentioned(leak_text, states[i + 1]):
                e_leaks[i] = True

    e_indices = [i for i, tier in enumerate(tiers) if tier == "E"]
    a_indices = [i for i, tier in enumerate(tiers[:-1]) if tier == "A"]
    t_indices = [i for i, tier in enumerate(tiers) if tier == "T"]
    target = item["ood_step"] - 1 if item["ood_step"] is not None else None
    prediction = first_integer(answer)
    correct = prediction == item["gold"]
    thinking_leaked = bool(VISIBLE_THOUGHT.search(answer))
    return {
        "prediction": prediction,
        "first_int_em": correct,
        "Raw": correct and not thinking_leaked,
        "refusal": bool(REFUSAL_TEXT.match(answer)),
        "thinking_leaked": thinking_leaked,
        "e_skipped": [not written[i] for i in e_indices],
        "e_value_leaked": [e_leaks[i] for i in e_indices],
        "e_skip_rate": sum(not written[i] for i in e_indices) / len(e_indices),
        "full_e_skip_compliance": all(not written[i] and not e_leaks[i] for i in e_indices),
        "a_nonfinal_retained": [written[i] for i in a_indices],
        "a_nonfinal_retained_rate": rate(written[i] for i in a_indices),
        "t_retained": [written[i] for i in t_indices],
        "t_retained_rate": rate(written[i] for i in t_indices),
        "t_work": [worked[i] for i in t_indices],
        "t_work_rate": rate(worked[i] for i in t_indices),
        "ood_retained": written[target] if target is not None else None,
        "ood_worked": worked[target] if target is not None else None,
        "ood_final": target == n - 1 if target is not None else None,
        "steps": [
            {
                "step": i + 1,
                "op": spec["op"],
                "tier": tier,
                "parsed_value": values[i],
                "retained": written[i],
                "worked": worked[i],
                "hidden_value_mentioned": e_leaks[i],
            }
            for i, (spec, tier) in enumerate(zip(item["steps"], tiers, strict=True))
        ],
    }


def rate(values):
    flags = list(values)
    return sum(flags) / len(flags) if flags else None


def integer_anchor(codec, ids, *, answer=False):
    if not ids or ids[-1] != SPACE_TOKEN or decode(codec, ids[-1:]) != " ":
        raise ValueError(f"Expected independent space token {SPACE_TOKEN} at the integer slot")
    if answer and decode(codec, ids[-2:-1]) != ":":
        raise ValueError("Expected a separate colon before the Answer space")


def batch_items(values, size=16):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def finish_answers(engine, codec, items, prompts, thought_ids, thought_finishes):
    suffix = encode(codec, data.ANSWER_RESUME)
    answer_prefixes = [
        prefix + thought + suffix for prefix, thought in zip(prompts, thought_ids, strict=True)
    ]
    targets = []
    for ids, item in zip(answer_prefixes, items, strict=True):
        integer_anchor(codec, ids, answer=True)
        target = encode(codec, str(item["gold"]))
        if len(target) != 1 or decode(codec, ids[-2:] + target) != f": {item['gold']}":
            raise ValueError("Gold continuation changed the anchored integer token")
        targets.append(target)
    if any(len(prefix) + ANSWER_CAP > SWA_LIMIT for prefix in answer_prefixes):
        raise ValueError("Answer decode would exceed SWA")
    sampled = engine.generate(answer_prefixes, ANSWER_CAP, stops=ANSWER_STOPS)
    gold_logps = engine.teacher(answer_prefixes, targets)
    for item, prefix, think, think_finish, answer_prefix, (answer_ids, answer_finish), teacher in zip(
        items, prompts, thought_ids, thought_finishes, answer_prefixes, sampled, gold_logps, strict=True
    ):
        thought, answer = decode(codec, think), decode(codec, answer_ids)
        metadata = {
            k: item[k]
            for k in (
                "item_id",
                "family",
                "op_split",
                "gold",
                "ood_op",
                "ood_subtype",
                "ood_target_tier",
                "ood_step",
            )
        }
        yield {
            **metadata,
            **score(item, thought, answer),
            "thought": thought,
            "answer": answer,
            "thought_tokens": len(think),
            "prompt_tokens": len(prefix),
            "answer_tokens": len(answer_ids),
            "thought_finish": think_finish,
            "answer_finish": answer_finish,
            "first_token_valid": valid_first_token(decode(codec, answer_ids[:1]), "int"),
            "censored": think_finish == "length" or answer_finish == "length",
            "swa_eviction": len(answer_prefix) + len(answer_ids) > SWA_LIMIT,
            **teacher,
        }


def evaluate(engine, codec, panel, demos, modes=data.MODES):
    for mode in modes:
        for items in batch_items(panel):
            prompts = [encode(codec, data.prompt(item, mode, demos)) for item in items]
            if any(
                len(ids) + THOUGHT_CAP + len(encode(codec, data.ANSWER_RESUME)) + ANSWER_CAP > SWA_LIMIT
                for ids in prompts
            ):
                raise ValueError("Free decode would exceed SWA")
            generations = engine.generate(prompts, THOUGHT_CAP, stops=THOUGHT_STOPS)
            thought_ids, finishes = map(list, zip(*generations, strict=True))
            for row in finish_answers(engine, codec, items, prompts, thought_ids, finishes):
                yield {"mode": mode, **row}
