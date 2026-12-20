"""Apply slot policies in the serving loop, on the free-decode eval panel."""

import re

from core.prompt import SWA_LIMIT, decode, encode

if __package__:
    from . import data, eval_free
else:
    import data
    import eval_free

POLICIES = ("all_work", "minimal_eat", "anti_ea", "a_only", "all_skip")
LOCKED_CELLS = tuple(("coda_lora", p) for p in (3, 4, 5)) + (("base", 4),)
BASE_ABLATIONS = ("0shot", "unopt3shot")
WORK_CAP = 56
VAL_CAP = 1


def applicable(item, policy):
    if policy not in POLICIES:
        raise ValueError(f"Unknown slot policy {policy}")
    tiers = item["op_tiers"]
    return (policy != "anti_ea" or "A" in tiers[:-1]) and (policy != "a_only" or "T" in tiers)


def policy_actions(item, policy):
    if not applicable(item, policy):
        raise ValueError(f"{policy} is inapplicable to {item['family']}")
    actions = data.actions(item, "full_cot" if policy == "all_work" else "minimal_eat")
    if policy == "anti_ea":
        for i, tier in enumerate(item["op_tiers"][:-1]):
            if tier == "A":
                actions[i] = "SKIP"
                if i == 0 or item["op_tiers"][i - 1] != "E":
                    raise ValueError("anti_ea requires an E immediately before each affected A")
                actions[i - 1] = "VAL"
    elif policy == "a_only":
        actions = [
            "VAL" if tier == "T" else action for tier, action in zip(item["op_tiers"], actions, strict=True)
        ]
    elif policy == "all_skip":
        actions = ["SKIP"] * len(actions)
    return actions


def admit_work(raw, step, spec, previous_value, *, discard_prior_assignments=False):
    """Admit equations tied to this operator and the model's own scratch results.

    A skipped input is available as a variable name. The gate never consults a
    true intermediate state or inserts a computed result.
    """
    name, arg = spec["op"], spec.get("arg")
    src = data.source_name(step)
    sources = [src] + ([str(previous_value)] if previous_value is not None else [])
    norm = eval_free.normalize_expression
    initial = {norm(data.expression(step, spec).replace(src, source)) for source in sources}
    if name in data.E_ALIASES:
        initial.update(norm(f"{data.E_ALIASES[name]}({source})") for source in sources)
    modulus = None
    parts = {}
    if name in ("mod_add_2d_m7", "mod_add_2d_m11"):
        initial.update(norm(f"{source}+{arg}") for source in sources)
        modulus = data.operator_spec(name).modulus
    if name in ("mul_2digit", "mod_mul_m23"):
        tens, ones = arg // 10 * 10, arg % 10
        parts = {norm(f"{source}*{part}"): part for source in sources for part in (tens, ones)}
        if name == "mod_mul_m23":
            initial.update(norm(f"{source}*{arg}") for source in sources)
            modulus = 23
    outputs, partials, committed = set(), {}, []
    for line in raw.splitlines():
        if not line.strip():
            continue
        assignments = eval_free.assignment_matches(line)
        if assignments:
            # anti_ea can generate earlier slots again before starting the
            # requested work. Drop those lines without admitting their values.
            if (
                discard_prior_assignments
                and not committed
                and all(int(match[1]) < step for match in assignments)
            ):
                continue
            break
        equation = eval_free.split_equation(line)
        if not equation:
            break
        left, right, _ = equation
        if not 0 <= right <= 999:
            break
        reduction = re.fullmatch(r"(\d+)([-%])(\d+)", left)
        allowed = left in initial or left in parts
        if len(partials) == 2:
            a, b = partials.values()
            allowed |= left in (f"{a}+{b}", f"{b}+{a}")
        if modulus is not None and reduction:
            value, op, amount = reduction.groups()
            allowed |= (
                int(value) in outputs
                and int(amount) > 0
                and (int(amount) % modulus == 0 if op == "-" else int(amount) == modulus)
            )
        if not allowed:
            break
        if left in parts:
            partials[parts[left]] = right
        else:
            outputs.add(right)
        committed.append(line.strip() + "\n")
    return "".join(committed)


def base_ablation_path(out, condition):
    return out / f"base_p4_ablation_{condition}_all_skip.jsonl"


def base_ablation_panel(panel):
    return [item for item in panel if item["family"] in data.ZERO_THOUGHT_FAMILIES]


def evaluate(engine, codec, panel, policy, demos, *, allow_zero_shot=False):
    mode = "full_cot" if policy == "all_work" else "minimal_eat"
    eligible = [item for item in panel if applicable(item, policy)]
    for items in eval_free.batch_items(eligible):
        texts = [data.prompt(item, mode, demos, allow_zero_shot=allow_zero_shot) for item in items]
        prefixes = [encode(codec, text) for text in texts]
        resume = len(encode(codec, data.ANSWER_RESUME))
        if any(len(ids) + data.THOUGHT_CAP + resume + data.ANSWER_CAP > SWA_LIMIT for ids in prefixes):
            raise ValueError("Locked decode would exceed SWA")
        actions = [policy_actions(item, policy) for item in items]
        thought = [""] * len(items)
        traces = [[] for _ in items]
        has_censored_work = [False] * len(items)
        for step in range(1, max(map(len, actions)) + 1):
            active = [
                i for i, slots in enumerate(actions) if step <= len(slots) and slots[step - 1] != "SKIP"
            ]
            work = [i for i in active if actions[i][step - 1] == "WORK"]
            work_records = {}
            if work:
                work_inputs = [encode(codec, texts[i] + thought[i]) for i in work]
                work_cap = min(
                    WORK_CAP,
                    *(
                        data.THOUGHT_CAP - (len(ids) - len(prefixes[i])) - 8 * (len(actions[i]) - step + 1)
                        for i, ids in zip(work, work_inputs, strict=True)
                    ),
                )
                if work_cap <= 0:
                    raise ValueError("Locked work exhausted the thought budget")
                generated = engine.generate(work_inputs, work_cap, stops=("</think>", f"s{step} ="))
                for i, (ids, finish) in zip(work, generated, strict=True):
                    raw = decode(codec, ids)
                    previous = next(
                        (entry["value"] for entry in traces[i] if entry["step"] == step - 1), None
                    )
                    accepted = admit_work(
                        raw,
                        step,
                        items[i]["steps"][step - 1],
                        previous,
                        discard_prior_assignments=policy == "anti_ea",
                    )
                    thought[i] += accepted
                    has_censored_work[i] |= finish == "length"
                    work_records[i] = {"raw_work": raw, "admitted_work": accepted, "work_finish": finish}
            if not active:
                continue
            slot = f"s{step} = "
            requests = [encode(codec, texts[i] + thought[i] + slot) for i in active]
            for ids in requests:
                eval_free.integer_anchor(codec, ids)
            if any(
                len(ids) + VAL_CAP - len(prefixes[i]) > data.THOUGHT_CAP
                for i, ids in zip(active, requests, strict=True)
            ):
                raise ValueError("Locked value would exceed the thought budget")
            generations = engine.generate(requests, VAL_CAP, stops=eval_free.ANSWER_STOPS)
            for i, (ids, finish) in zip(active, generations, strict=True):
                raw = decode(codec, ids)
                value = eval_free.first_integer(raw)
                thought[i] += slot + (str(value) if value is not None else "") + "\n"
                traces[i].append(
                    {
                        "step": step,
                        "action": actions[i][step - 1],
                        "raw_value": raw,
                        "value": value,
                        "value_finish": finish,
                        **work_records.get(i, {}),
                    }
                )
        thought_ids = []
        for prefix, text, continuation in zip(prefixes, texts, thought, strict=True):
            ids = encode(codec, text + continuation)
            if ids[: len(prefix)] != prefix:
                raise ValueError("The locked thought changed the original prompt boundary")
            if len(ids) - len(prefix) > data.THOUGHT_CAP:
                raise ValueError("Locked decode exceeded the thought budget")
            thought_ids.append(ids[len(prefix) :])
        finishes = ["length" if flag else "locked" for flag in has_censored_work]
        rows = eval_free.finish_answers(engine, codec, items, prefixes, thought_ids, finishes)
        for row, slots, trace in zip(rows, actions, traces, strict=True):
            yield {"policy": policy, "mode": mode, "actions": slots, "slots": trace, **row}
