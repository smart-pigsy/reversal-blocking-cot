"""Freeze and audit the E08 v4 train, validation and shared evaluation panel."""

import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from functools import cached_property, lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import re
from tempfile import NamedTemporaryFile
from typing import Callable

if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from core.engine import ARTIFACT_ROOT, INKLING_TOKENIZER_SHA256, MODEL_REGISTRY
from core.operators import (
    E04_A_SUBTYPE,
    E04_CALIBRATED_TIER,
    E04_CORE_INT_E,
    assert_no_subset_shortcut,
    operator_spec,
    statement_signature,
)
from core.prompt import (
    ANSWER_CUE,
    SPACE_TOKEN,
    SWA_LIMIT,
    assert_startup_audit,
    decode,
    encode,
    encode_prompt,
)

NAME = "E08_minimal_cot_slot_eval"
DATA_DIR = ARTIFACT_ROOT / "data" / NAME / "full"
RESULTS_FULL = ARTIFACT_ROOT / "results" / NAME / "full"
RESULTS_DIR = RESULTS_FULL
SMOKE_DIR = ARTIFACT_ROOT / "runs" / "e08_smoke"
FILES = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
    "eval": "eval_panel.jsonl",
    "demos": "demos.jsonl",
    "unopt_demos": "unopt_demos.jsonl",
}
SEED = 20261210
SEEDS = {"train": SEED, "validation": SEED + 1, "eval": SEED + 2, "demos": SEED + 3, "unopt_demos": 20261212}
VERSION = 4
FAMILIES = ("E_A", "E_E_A", "E_A_E", "E_A_E_A_E", "E_E_T", "E_A_E_T_E")
ID_A = ("add_2d_carry", "sub_2digit", "mod_add_m23", "mod_add_m17")
OOD_A = ("mod_add_2d_m5", "mod_add_2d_m10", "mod_only_m7", "mul_const7")
ID_T = ("mod_add_2d_m7", "mod_mul_m23")
OOD_T = ("mod_add_2d_m11", "mul_2digit")
ID_E = E04_CORE_INT_E
TIERS = E04_CALIBRATED_TIER | {"mul_2digit": "T"}
MODES = ("full_cot", "minimal_eat")
PASSES = (3, 4, 5)
TRAIN_QUOTAS = {
    (3, "full_cot"): 480,
    (3, "minimal_eat"): 640,
    (4, "full_cot"): 360,
    (4, "minimal_eat"): 720,
    (5, "full_cot"): 240,
    (5, "minimal_eat"): 720,
}
VALID_QUOTAS = dict.fromkeys(TRAIN_QUOTAS, 24)
MAX_PROMPT = 730
THOUGHT_CAP = 280
ANSWER_CAP = 8
E_DOMAIN = range(11, 90)
INDEX_SIZE = 6
END = "<|end_message|>"
EOS = "<|content_model_end_sampling|>"
MODEL = "<|message_model|>"
TEXT = "<|content_text|>"
THINK = "<|content_thinking|>"
ANSWER_RESUME = END + MODEL + TEXT + ANSWER_CUE
DEMO_PLANS = (
    ("list_max4", "cond_select", "add_2d_carry"),
    ("list_index", "sub_2digit", "lookup_dict"),
    ("lookup_dict", "mod_add_m23", "cond_select", "mod_mul_m23", "lookup_dict"),
)
UNOPT_DEMO_PLANS = (
    ("list_index", "add_2d_carry"),
    ("cond_select", "sub_2digit", "lookup_dict"),
    ("list_max4", "lookup_dict", "mod_mul_m23"),
)
ZERO_THOUGHT_FAMILIES = ("E_A", "E_E_A")
E_ALIASES = {"lookup_dict": "lookup", "list_index": "index"}
INSTRUCTIONS = {
    "full_cot": (
        "Show brief calculation lines and s_k = <integer> for every step inside thinking. "
        "Then output ONLY Answer: <integer>."
    ),
    "minimal_eat": (
        "In thinking, skip simple lookup, indexing, selection and maximum steps completely. "
        "Do not write them or their values. For single-step arithmetic needed by later steps, "
        "write only s_k = <integer>. For harder multi-step arithmetic that cannot be completed "
        "in one step, show brief arithmetic lines then "
        "s_k = <integer>. If no step needs to be written, close thinking immediately. "
        "Then output ONLY Answer: <integer>."
    ),
}


def inclusive(start, end):
    return range(start, end + 1)


def carry(s, a):
    return s % 10 + a % 10 >= 10


@dataclass(frozen=True)
class Arithmetic:
    inputs: range
    args: range | tuple[None]
    valid: Callable[[int, int | None], bool]
    formula: str | None = None

    def expression(self, name, source, arg):
        formula = self.formula or operator_spec(name).expression
        return re.sub(r"\bv\b|\ba\b", lambda m: source if m[0] == "v" else str(arg), formula)

    @cached_property
    def combinations(self):
        return {s: tuple(a for a in self.args if self.valid(s, a)) for s in self.inputs}

    @cached_property
    def domain(self):
        return tuple(s for s, args in self.combinations.items() if args)


def mul_domain(s):
    return s % 10 not in (0, 1, 5) and s % 11 != 0


ARITHMETIC = {
    "add_2d_carry": Arithmetic(
        inclusive(15, 50), inclusive(15, 40), lambda s, a: carry(s, a) and s + a <= 89
    ),
    "sub_2digit": Arithmetic(
        inclusive(30, 89), inclusive(10, 29), lambda s, a: s % 10 < a % 10 and s - a >= 11
    ),
    "mod_add_m23": Arithmetic(inclusive(2, 22), inclusive(1, 22), lambda s, a: s + a >= 23),
    "mod_add_m17": Arithmetic(inclusive(2, 16), inclusive(1, 16), lambda s, a: s + a >= 17),
    "mod_add_2d_m5": Arithmetic(inclusive(15, 89), inclusive(15, 89), lambda s, a: True),
    "mod_add_2d_m10": Arithmetic(inclusive(15, 89), inclusive(15, 89), carry),
    "mod_only_m7": Arithmetic(inclusive(15, 89), (None,), lambda s, a: True),
    "mul_const7": Arithmetic(inclusive(15, 89), (None,), lambda s, a: True),
    "mod_add_2d_m7": Arithmetic(inclusive(15, 89), inclusive(15, 89), carry),
    "mod_mul_m23": Arithmetic(
        inclusive(11, 35), inclusive(11, 29), lambda s, a: a % 10 != 0 and s * a >= 150
    ),
    "mod_add_2d_m11": Arithmetic(inclusive(15, 89), inclusive(15, 89), carry),
    "mul_2digit": Arithmetic(
        inclusive(23, 39),
        inclusive(23, 39),
        lambda s, a: mul_domain(s) and mul_domain(a) and s * a <= 999,
        "v * a",
    ),
}


@lru_cache(maxsize=None)
def arithmetic_code(name, arg):
    return compile(ARITHMETIC[name].expression(name, "v", arg), "<e08 arithmetic>", "eval")


def arithmetic_value(name, value, arg):
    return eval(arithmetic_code(name, arg), {"__builtins__": {}}, {"v": value})


@lru_cache(maxsize=None)
def output_support(name):
    rule = ARITHMETIC[name]
    return tuple(sorted({arithmetic_value(name, s, a) for s in rule.domain for a in rule.combinations[s]}))


def source_name(step):
    return f"s{step - 1}" if step > 1 else "v0"


def expression(step, spec):
    source = source_name(step)
    name = spec["op"]
    if name == "lookup_dict":
        table = ", ".join(f"{k}: {v}" for k, v in spec["entries"])
        return "{" + table + "}[" + source + "]"
    if name == "list_index":
        return f"{spec['entries']}[{source}]"
    if name == "list_max4":
        a, b, c = spec["args"]
        return f"max([{source}, {a}, {b}, {c}])"
    if name == "cond_select":
        a, b = spec["args"]
        return f"{a} if {source} % 2 == 0 else {b}"
    return ARITHMETIC[name].expression(name, source, spec["arg"])


def statement(states, steps):
    return "\n".join(
        [f"v0 = {states[0]}", *(f"s{i} = {expression(i, spec)}" for i, spec in enumerate(steps, 1))]
    )


def step_function(spec):
    name = spec["op"]
    if name == "lookup_dict":
        return dict(spec["entries"]).__getitem__
    if name == "list_index":
        return spec["entries"].__getitem__
    if name == "list_max4":
        return lambda value: max(value, *spec["args"])
    if name == "cond_select":
        return lambda value: spec["args"][value % 2]
    return lambda value: arithmetic_value(name, value, spec["arg"])


def legal_input(spec, value):
    name = spec["op"]
    if name == "lookup_dict":
        return value in dict(spec["entries"])
    if name == "list_index":
        return 0 <= value < len(spec["entries"])
    if name in ("list_max4", "cond_select"):
        return 0 <= value <= 999
    return spec["arg"] in ARITHMETIC[name].combinations.get(value, ())


def witnesses(states, steps, functions):
    """Perturb the local input, then run the unchanged suffix."""
    result = []
    for i, (spec, fn) in enumerate(zip(steps, functions, strict=True)):
        name = spec["op"]
        if name == "lookup_dict":
            candidates = (key for key, _ in spec["entries"])
        elif name == "list_index":
            candidates = range(len(spec["entries"]))
        elif name == "list_max4":
            candidates = range(states[i + 1] + 1, 1000)
        elif name == "cond_select":
            candidates = (states[i] ^ 1,)
        else:
            rule = ARITHMETIC[name]
            candidates = (s for s in rule.domain if spec["arg"] in rule.combinations[s])
        for value in candidates:
            out = fn(value)
            if out == states[i + 1]:
                continue
            gold = out
            try:
                for next_spec, suffix in zip(steps[i + 1 :], functions[i + 1 :], strict=True):
                    if not legal_input(next_spec, gold):
                        raise ValueError("outside counterfactual input domain")
                    gold = suffix(gold)
            except (KeyError, IndexError, ValueError):
                continue
            if gold != states[-1] and 0 <= gold <= 999:
                result.append({"step": i + 1, "input": value, "local": out, "gold": gold})
                break
        else:
            raise ValueError(f"No counterfactual witness for step {i + 1} ({name})")
    return result


def reduce_lines(value, modulus):
    lines = []
    for block in (10 * modulus, modulus):
        amount = (value // block) * block
        if amount:
            remainder = value - amount
            lines.append(f"{value} - {amount} = {remainder}")
            value = remainder
    return lines


def work_lines(item, step, source=None):
    spec = item["steps"][step - 1]
    name = spec["op"]
    inp, out = item["states"][step - 1 : step + 1]
    src = source or source_name(step)
    if name in E_ALIASES:
        return [f"{E_ALIASES[name]}({src}) = {out}"]
    if name in ("list_max4", "cond_select"):
        return [f"{expression(step, spec).replace(source_name(step), src)} = {out}"]
    arg = spec["arg"]
    if name in ("mod_add_2d_m7", "mod_add_2d_m11"):
        total = inp + arg
        return [f"{src} + {arg} = {total}", *reduce_lines(total, operator_spec(name).modulus)]
    if name in ("mod_mul_m23", "mul_2digit"):
        tens, ones = arg // 10 * 10, arg % 10
        high, low, product = inp * tens, inp * ones, inp * arg
        lines = [f"{src} * {tens} = {high}"]
        if ones:
            lines.extend((f"{src} * {ones} = {low}", f"{high} + {low} = {product}"))
        if name == "mod_mul_m23":
            lines.extend(reduce_lines(product, 23))
        return lines
    return [f"{ARITHMETIC[name].expression(name, src, arg)} = {out}"]


def tier_t_work_collision(item):
    for step, name in enumerate(item["op_names"], 1):
        if TIERS[name] == "T":
            numbers = {int(x) for x in re.findall(r"\b\d+\b", "\n".join(work_lines(item, step)))}
            siblings = set(item["states"][:step] + item["states"][step + 1 :])
            if numbers & siblings:
                return True
    return False


def actions(item, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown generation mode {mode}")
    return [
        "WORK"
        if mode == "full_cot" or tier == "T"
        else "VAL"
        if tier == "A" and i < len(item["steps"])
        else "SKIP"
        for i, tier in enumerate(item["op_tiers"], 1)
    ]


def user_turn(item):
    return f"<|message_user|>{TEXT}{item['statement']}{END}{MODEL}{THINK}"


def prompt(item, mode, demos, *, allow_zero_shot=False):
    if len(demos) != len(DEMO_PLANS) and not (allow_zero_shot and len(demos) == 0):
        raise ValueError("E08 requires three fixed demonstrations")
    system = "Evaluate the Python assignments in order. " + INSTRUCTIONS[mode]
    prefix = f"<|message_system|>{TEXT}{system}{END}<|message_system|>{TEXT}Thinking effort level: 0.9{END}"
    return prefix + "".join(user_turn(demo) + reference(demo, mode) for demo in demos) + user_turn(item)


def reference_thought(item, mode):
    lines = []
    for step, action in enumerate(actions(item, mode), 1):
        if action == "WORK":
            lines.extend(work_lines(item, step))
        if action != "SKIP":
            lines.append(f"s{step} = {item['states'][step]}")
    return "".join(line + "\n" for line in lines)


def reference(item, mode):
    return reference_thought(item, mode) + ANSWER_RESUME + str(item["gold"]) + END


def encode_training(codec, item, mode, demos, *, allow_zero_shot=False):
    prefix = prompt(item, mode, demos, allow_zero_shot=allow_zero_shot)
    prompt_ids = encode(codec, prefix)
    thought = reference_thought(item, mode)
    answer = encode_prompt(codec, prefix + thought + ANSWER_RESUME, item["gold"], "inkling")
    whole = encode(codec, prefix + reference(item, mode))
    expected = [*answer.ids, *answer.gold_ids, *encode(codec, END)]
    if (
        whole != expected
        or whole[: len(prompt_ids)] != prompt_ids
        or decode(codec, whole) != prefix + reference(item, mode)
        or len(whole) > SWA_LIMIT
    ):
        raise ValueError(f"Reference budget or BPE boundary failed for {item['item_id']}/{mode}")
    return prompt_ids, whole[len(prompt_ids) :]


def audit_anchors(codec):
    slot = "s1 = "
    slot_ids = encode(codec, slot)
    if slot_ids[-1:] != [SPACE_TOKEN] or decode(codec, slot_ids[-1:]) != " ":
        raise ValueError(f"Expected independent space token {SPACE_TOKEN} at the s1 slot")
    integer_ids = []
    for n in range(1000):
        prompt_ids = encode_prompt(codec, THINK + ANSWER_RESUME, n, "inkling")
        if len(prompt_ids.gold_ids) != 1:
            raise ValueError(f"Expected one integer token for {n}")
        if (
            encode(codec, slot + str(n)) != slot_ids + list(prompt_ids.gold_ids)
            or decode(codec, slot_ids[-1:] + list(prompt_ids.gold_ids)) != f" {n}"
        ):
            raise ValueError(f"Integer token changes after the s1 slot for {n}")
        integer_ids.append(prompt_ids.gold_ids[0])
    if len(set(integer_ids)) != 1000:
        raise ValueError("Integer tokens collide")
    return assert_startup_audit([decode(codec, [token]) for token in integer_ids], ["int"] * 1000)


def load_tokenizer(model_path=None):
    """Find the pinned tokenizer offline, including the development machine's cache."""
    from tokenizers import Tokenizer

    model = MODEL_REGISTRY["varloop"].path
    if model_path is not None:
        path = Path(model_path)
        candidates = [path if path.is_file() else path / "tokenizer.json"]
    elif env_path := os.environ.get("E08_TOKENIZER_PATH"):
        candidates = [Path(env_path)]
    else:
        candidates = [model / "tokenizer.json"]
    for candidate in candidates:
        if candidate.is_file():
            raw = candidate.read_bytes()
            if sha256(raw).hexdigest() != INKLING_TOKENIZER_SHA256:
                raise ValueError(f"Unexpected varloop tokenizer SHA-256 at {candidate}")
            return Tokenizer.from_str(raw.decode("utf-8"))
    raise FileNotFoundError("Pinned varloop tokenizer missing. Supply E08_TOKENIZER_PATH or --model-path.")


def allowed_families(p, mode):
    return tuple(f for f in FAMILIES if not (p == 3 and mode == "minimal_eat" and f.startswith("E_E_")))


def panel_ood(family):
    if family == "E_E_T":
        return [op for op in OOD_T for _ in range(6)]
    if family == "E_A_E":
        return list((OOD_A[1], OOD_A[0], OOD_A[3], OOD_A[2]) * 3)
    if family == "E_A_E_A_E":
        return list((OOD_A[1], OOD_A[0], OOD_A[2], OOD_A[3]) * 3)
    if family == "E_A_E_T_E":
        mod11, multiply = OOD_T
        m5, m10, m7, mul7 = OOD_A
        return [multiply, m5, mod11, m10, multiply, m7, mod11, mul7, multiply, m5, mod11, m7]
    return [op for op in OOD_A for _ in range(3)]


def operator_plan(family, index, target=None, *, offset=0, training=False):
    rotation = (index + offset) % len(ID_E)
    a_index = (index // len(ID_E) + index + offset) % len(ID_A)
    t = ID_T[(index // 4 + index % 2 + offset) % len(ID_T)]
    lookup, index_op, maximum, select = ID_E
    e_slots = family.split("_").count("E")
    e_plans = {
        1: tuple((op,) for op in ID_E),
        2: ((index_op, lookup), (index_op, select), (maximum, lookup), (maximum, select)),
        3: (
            (index_op, select, lookup),
            (maximum, select, index_op),
            (maximum, select, index_op),
            (maximum, lookup, lookup),
        ),
    }
    if training and e_slots == 3:
        # Training balances the first E and both suffix slots. The panel keeps
        # its per-family aggregate E quotas (maximum is only viable at step 1).
        e_plan = (
            (lookup, select, lookup),
            (index_op, select, index_op),
            (maximum, lookup, lookup),
            (select, lookup, index_op),
        )
    else:
        e_plan = e_plans[e_slots]
    prefix = iter(e_plan[rotation])
    result = [next(prefix) if tier == "E" else tier for tier in family.split("_")]
    a_steps = [i for i, tier in enumerate(result) if tier == "A"]
    target_step = a_steps[-1] if family == "E_A_E_A_E" and rotation == 0 else a_steps[0] if a_steps else None
    for i in a_steps:
        following = result[i + 1] if i + 1 < len(result) else None
        if target in OOD_A and i == target_step:
            result[i] = target
        elif following in (select, index_op):
            result[i] = "mod_add_m23" if i == 1 and result[0] == maximum else ID_A[2 + a_index % 2]
        else:
            result[i] = ID_A[a_index]
        a_index = (a_index + 1) % len(ID_A)
    if "T" in result:
        i = result.index("T")
        if target in OOD_T:
            t = target
        elif family == "E_A_E_T_E" and (result[i + 1] == lookup or target in OOD_A):
            t = "mod_mul_m23"
        result[i] = t
    return result


class Resample(ValueError):
    """An operator plan is valid but this choice of literals is unusable."""


def choose(rng, candidates, reason):
    candidates = sorted(candidates)
    if not candidates:
        raise Resample(reason)
    return rng.choice(candidates)


def layout(name, previous):
    if name == "lookup_dict":
        if previous in ARITHMETIC:
            return 5 if previous == "mod_add_2d_m5" else 6
        return 4
    return 6 if name == "list_index" else None


def literal_ints(code):
    return {
        node.value
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Constant) and type(node.value) is int
    }


def wrong_e_values(spec, source):
    """Plausible wrong selections for the fixed program and its gold input."""
    name = spec["op"]
    if name == "list_index":
        return {spec["entries"][i] for i in (source - 1, source + 1) if legal_input(spec, i)}
    if name == "cond_select":
        return {spec["args"][1 - source % 2]}
    if name == "list_max4":
        return {sorted((source, *spec["args"]))[-2]}
    return {value for key, value in spec["entries"] if key != source}


def adversarial_keys(states, steps, i):
    e_spec, a_spec, lookup = steps[i - 2 : i + 1]
    gold = states[i]
    keys = {key for key, output in lookup["entries"] if output != states[i + 1]}
    arithmetic = step_function(a_spec)
    return sorted(
        {arithmetic(wrong) for wrong in wrong_e_values(e_spec, states[i - 2]) if legal_input(a_spec, wrong)}
        & (keys - {gold})
    )


def adversarial_transitions(item):
    for i, name in enumerate(item["op_names"]):
        if i >= 2 and name == "lookup_dict" and item["op_tiers"][i - 2 : i] == ["E", "A"]:
            yield {"step": i + 1, "keys": adversarial_keys(item["states"], item["steps"], i)}


def draw(rng, names, slots):
    specs = [{"op": name} for name in names]
    reserved = set().union(
        *(
            literal_ints(ARITHMETIC[name].expression(name, "v", 9999)) - {9999}
            for name in names
            if name in ARITHMETIC
        )
    )
    if "cond_select" in names:
        reserved.update((0, 2))
    first = names[0]
    initial_domain = range(INDEX_SIZE) if first == "list_index" else E_DOMAIN
    if first == "list_max4" and names[1] in ARITHMETIC:
        initial_domain = range(E_DOMAIN.start, max(ARITHMETIC[names[1]].domain))
    states = [choose(rng, set(initial_domain) - reserved, "initial domain")]
    for i, (name, spec) in enumerate(zip(names, specs, strict=True)):
        inp = states[-1]
        excluded = set(states) | reserved
        if name in ARITHMETIC:
            rule = ARITHMETIC[name]
            candidates = (a for a in rule.combinations.get(inp, ()) if a not in excluded)
            if i == 1 and len(names) > 2 and names[2] == "cond_select":
                # These shorter programs all reach the conditional. Choose the
                # arithmetic operand so they take the other branch.
                candidates = (
                    a
                    for a in candidates
                    if arithmetic_value(name, inp, a) % 2 != states[0] % 2
                    and arithmetic_value(name, inp, a) % 2 != inp % 2
                    and arithmetic_value(name, states[0], a) % 2 == inp % 2
                )
            arg = choose(rng, candidates, "arithmetic operand")
            spec["arg"] = arg
            out = arithmetic_value(name, inp, arg)
            if i + 1 < len(names) and names[i + 1] == "list_index" and out >= INDEX_SIZE:
                raise Resample("arithmetic result outside list index range")
            if arg is not None:
                reserved.add(arg)
                excluded.add(arg)
        else:
            following = names[i + 1] if i + 1 < len(names) else None
            outputs = (
                ARITHMETIC[following].domain
                if following in ARITHMETIC
                else range(INDEX_SIZE)
                if following == "list_index"
                else E_DOMAIN
            )
            if name == "list_max4":
                outputs = [x for x in outputs if inp < x]
            out = choose(rng, set(outputs) - excluded, "E output for next input domain")
        if out in excluded:
            raise Resample("literal or state collision")
        states.append(out)

    used = reserved | set(states)
    viable = set(range(1000)) - {states[-1]}
    max_seconds = {}
    # Work backwards so each step has a decision-changing input that survives the suffix.
    for i in reversed(range(len(names))):
        name, spec = names[i], specs[i]
        inp, out = states[i : i + 2]
        previous = names[i - 1] if i else None
        size = layout(name, previous)
        if name in ARITHMETIC:
            rule, arg = ARITHMETIC[name], spec["arg"]
            viable = {
                s
                for s in rule.domain
                if arg in rule.combinations[s] and arithmetic_value(name, s, arg) in viable
            }
        elif name == "list_max4":
            preferred = max_seconds.get(i)
            fillers = set(range(out)) - used
            if preferred is not None:
                # Other literals must stay below the intended runner-up.
                fillers = {n for n in fillers if n < preferred}
                others = [preferred, choose(rng, fillers, "maximum filler")]
            else:
                others = rng.sample(sorted(fillers), 2) if len(fillers) >= 2 else []
                if len(others) != 2:
                    raise Resample("maximum fillers")
            args = [out, *others]
            rng.shuffle(args)
            spec["args"] = args
            viable = {n for n in viable if n > out}
        elif name == "cond_select":
            other = choose(rng, viable - reserved - set(states), "unselected branch witness")
            spec["args"] = [out, other] if inp % 2 == 0 else [other, out]
            viable = {n for n in range(1000) if n % 2 != inp % 2}
        elif name == "list_index":
            bridge = choose(
                rng, (viable & set(E_DOMAIN)) - reserved - set(states), "adjacent list counterfactual"
            )
            fillers = rng.sample(sorted(set(E_DOMAIN) - used - {bridge}), size - 2)
            rng.shuffle(fillers)
            fillers.insert(min(inp, size - 2), bridge)
            fillers.insert(inp, out)
            spec["entries"] = fillers
            viable = set(range(size)) - {inp}
        else:
            key_support = set(output_support(previous)) if previous in ARITHMETIC else set(E_DOMAIN)
            available = key_support - used
            if len(available) < size - 1:
                raise Resample("insufficient disjoint lookup keys")
            reachable = available
            extra_keys = []
            if previous in ARITHMETIC:
                prev = specs[i - 1]
                fn = step_function(prev)
                preimages = {s: fn(s) for s in ARITHMETIC[previous].domain if legal_input(prev, s)}
                reachable = available & set(preimages.values())
                if i >= 2 and TIERS[previous] == "A" and names[i - 2] in ID_E:
                    upstream = names[i - 2]
                    upstream_input, upstream_gold = states[i - 2 : i]
                    plausible = set(preimages) - used
                    if upstream == "list_index":
                        plausible &= set(E_DOMAIN)
                    if upstream == "list_max4":
                        # The runner-up is below the gold maximum. A larger input
                        # supplies the separate local witness for the max operation.
                        possible = {
                            s
                            for s in plausible
                            if upstream_input < s < upstream_gold and preimages[s] in available
                        }
                        reachable &= {key for s, key in preimages.items() if s > upstream_gold}
                        if possible:
                            second = choose(rng, possible, "maximum runner-up")
                            max_seconds[i - 2] = second
                            extra_keys = [preimages[second]]
                    else:
                        reachable &= {preimages[s] for s in plausible}
            alt_key = choose(rng, reachable, "lookup counterfactual key")
            forced_keys = list(dict.fromkeys([alt_key, *extra_keys]))
            distractors = [
                *forced_keys,
                *rng.sample(sorted(available - set(forced_keys)), size - 1 - len(forced_keys)),
            ]
            used.update(distractors)
            alt_out = choose(rng, viable - used, "lookup counterfactual value")
            outputs = [alt_out, *rng.sample(sorted(set(E_DOMAIN) - used - {alt_out}), size - 2)]
            used.update(outputs)
            entries = list(zip(distractors, outputs, strict=True))
            rng.shuffle(entries)
            entries.insert(slots[i], (inp, out))
            spec["entries"] = [list(entry) for entry in entries]
            viable = {alt_key}
    return states, specs


def audit_item(item):
    """Independently replay code and check the isolation of every literal."""
    states, steps = item["states"], item["steps"]
    names = [spec["op"] for spec in steps]
    if (
        names != item["op_names"]
        or [TIERS[n] for n in names] != item["op_tiers"]
        or "_".join(item["op_tiers"]) != item["family"]
        or item["family"] not in FAMILIES
        or len(states) != len(steps) + 1
        or len(set(states)) != len(states)
        or any(type(v) is not int or not 0 <= v <= 999 for v in states)
        or states[-1] != item["gold"]
        or statement(states, steps) != item["statement"]
    ):
        raise ValueError("Inconsistent program metadata or state range")
    ood = [(i, name) for i, name in enumerate(names, 1) if name in (*OOD_A, *OOD_T)]
    if len(ood) > 1:
        raise ValueError("E08 holds out one arithmetic operator at a time")
    index, target = ood[0] if ood else (None, None)
    tier = TIERS[target] if target else None
    if (item["op_split"], item["ood_step"], item["ood_op"], item["ood_target_tier"], item["ood_subtype"]) != (
        "ood" if ood else "id",
        index,
        target,
        tier,
        E04_A_SUBTYPE.get(target, tier),
    ):
        raise ValueError("Inconsistent OOD metadata")

    tables = set()
    for i, spec in enumerate(steps, 1):
        name, inp, out = names[i - 1], states[i - 1], states[i]
        if name in ARITHMETIC:
            if spec["arg"] not in ARITHMETIC[name].combinations.get(inp, ()):
                raise ValueError(f"Invalid operands at s{i}")
        elif name == "list_index":
            values = set(spec["entries"])
            if (
                not 0 <= inp < INDEX_SIZE
                or len(spec["entries"]) != INDEX_SIZE
                or len(values) != INDEX_SIZE
                or not values <= set(inclusive(11, 89))
            ):
                raise ValueError("Invalid list indexing step")
        elif name in ("list_max4", "cond_select"):
            args = spec["args"]
            if (
                len(args) != (3 if name == "list_max4" else 2)
                or len(set(args)) != len(args)
                or out not in args
                or not legal_input(spec, inp)
            ):
                raise ValueError(f"Invalid {name} arguments")
        elif name == "lookup_dict":
            previous = names[i - 2] if i > 1 else None
            size = layout(name, previous)
            keys, values = map(set, zip(*spec["entries"]))
            if (
                len(spec["entries"]) != size
                or len(keys) != size
                or len(values) != size
                or keys & values
                or (keys | values) & tables
                or inp not in keys
                or out not in values
            ):
                raise ValueError("Invalid or overlapping dict namespaces")
            if previous in ARITHMETIC and not keys <= set(output_support(previous)):
                raise ValueError("Distractor outside the true output support")
            tables.update(keys | values)
        else:
            raise ValueError(f"Unsupported E08 operator {name}")
        literals = literal_ints(expression(i, spec))
        allowed = {inp, out} if name == "lookup_dict" else {out} if name in ID_E else set()
        if not literals <= set(range(1000)) or (literals & set(states)) - allowed:
            raise ValueError(f"Prompt literal collides with a chain state at s{i}")

    namespace = {}
    # Reconstruct and validate the bounded grammar above before executing the code.
    exec(item["statement"], {"__builtins__": {"max": max}}, namespace)
    if list(namespace.values()) != states:
        raise ValueError("Independent Python replay disagrees with stored states")
    if tier_t_work_collision(item):
        raise ValueError("tier_t_work_collision")
    functions = [step_function(spec) for spec in steps]
    assert_no_subset_shortcut(states[0], functions, item["gold"], label=item["item_id"])
    for i, state in enumerate(states[1:], 1):
        for delta in (-1, 1):
            changed = state + delta
            try:
                for fn in functions[i:]:
                    changed = fn(changed)
            except (KeyError, IndexError, ValueError, ArithmeticError):
                continue
            if changed == item["gold"]:
                raise ValueError(f"Unit state perturbation preserved gold at s{i}")
    for i, tier in enumerate(item["op_tiers"], 1):
        if tier == "T" and any(int(n) > 999 for n in re.findall(r"\b\d+\b", "\n".join(work_lines(item, i)))):
            raise ValueError("T reference scratch arithmetic exceeds the integer budget")
    if "adversarial_distractors" in item and item["adversarial_distractors"] != list(
        adversarial_transitions(item)
    ):
        raise ValueError("Stored adversarial keys disagree with the fixed program")
    return witnesses(states, steps, functions)


def identity(item):
    return item["family"], tuple(item["op_names"]), tuple(item["states"])


def build():
    rows = {split: [] for split in FILES}
    signatures, instances = set(), set()
    positions = Counter()
    plan = [
        (family, operator_plan(family, i, target), target)
        for family in FAMILIES
        for i, target in enumerate([None] * 12 + panel_ood(family))
    ]

    def slot_groups(family, names, target):
        return {
            i: (family, "ood" if target else "id", i, layout(name, names[i - 1] if i else None))
            for i, name in enumerate(names)
            if name == "lookup_dict"
        }

    sizes = Counter(
        key for family, names, target in plan for key in slot_groups(family, names, target).values()
    )
    cursor = Counter()
    starts = {}
    for key, count in sorted(sizes.items()):
        width = key[-1]
        starts[key] = cursor[width]
        cursor[width] = (cursor[width] + count) % width

    def append(split, rng, family, names, target, *, p=None, mode=None):
        step = names.index(target) + 1 if target else None
        tier = TIERS[target] if target else None
        op_split = "ood" if target else "id"
        slot_keys = slot_groups(family, names, target)
        slots = {
            i: (starts[key] + positions[key]) % key[-1] if split == "eval" else rng.randrange(key[-1])
            for i, key in slot_keys.items()
        }
        for attempt in range(100000):
            try:
                states, steps = draw(rng, names, slots)
                item = {
                    "item_id": f"{split}_{len(rows[split]):04d}",
                    "family": family,
                    "op_split": op_split,
                    "op_names": names,
                    "op_tiers": [TIERS[name] for name in names],
                    "steps": steps,
                    "states": states,
                    "statement": statement(states, steps),
                    "gold": states[-1],
                    "ood_step": step,
                    "ood_target_tier": tier,
                    "ood_op": target,
                    "ood_subtype": E04_A_SUBTYPE.get(target, tier),
                }
                if p is not None:
                    item.update(p=p, mode=mode)
                key = identity(item)
                if key in instances:
                    raise Resample("duplicate execution")
                signature = statement_signature(item["statement"])
                if signature in signatures:
                    raise Resample("duplicate AST")
                item["adversarial_distractors"] = list(adversarial_transitions(item))
                item["witnesses"] = audit_item(item)
            except ValueError as exc:
                last_error = str(exc)
                continue
            rows[split].append(item)
            instances.add(key)
            signatures.add(signature)
            if split == "eval":
                positions.update(slot_keys.values())
            return
        raise RuntimeError(f"Cannot sample {split}/{family}/{names}, index {len(rows[split])}: {last_error}")

    for split, plans in (("unopt_demos", UNOPT_DEMO_PLANS), ("demos", DEMO_PLANS)):
        rng = Random(SEEDS[split])
        for names in plans:
            family = "_".join(TIERS[name] for name in names)
            append(split, rng, family, list(names), None)

    rng = Random(SEEDS["eval"])
    for family, names, target in plan:
        append("eval", rng, family, names, target)
    for split, quotas in (("validation", VALID_QUOTAS), ("train", TRAIN_QUOTAS)):
        rng = Random(SEEDS[split])
        for offset, ((p, mode), count) in enumerate(quotas.items()):
            families = allowed_families(p, mode)
            for family in families:
                for index in range(count // len(families)):
                    names = operator_plan(family, index, offset=offset * 13, training=True)
                    append(split, rng, family, names, None, p=p, mode=mode)
        rng.shuffle(rows[split])
    return rows


def audit(rows, codec):
    if set(rows) != set(FILES):
        raise ValueError("Unexpected dataset splits")
    signatures, instances, ids = set(), set(), set()
    slots = defaultdict(Counter)
    demos = rows["demos"]
    for split, plans in (("demos", DEMO_PLANS), ("unopt_demos", UNOPT_DEMO_PLANS)):
        card = rows[split]
        if tuple(tuple(demo["op_names"]) for demo in card) != plans or any(
            demo["op_split"] != "id" or "mode" in demo or "p" in demo for demo in card
        ):
            raise ValueError(f"Invalid fixed ID demonstrations in {split}")
    eval_e_counts = defaultdict(Counter)
    train_e_counts = defaultdict(Counter)
    adversarial_total = adversarial_hits = 0
    max_tokens = max_prompt = max_thought = 0
    for split, items in rows.items():
        for item in items:
            signature, key = statement_signature(item["statement"]), identity(item)
            if signature in signatures or key in instances or item["item_id"] in ids:
                raise ValueError("Duplicate AST, execution or item ID across splits")
            signatures.add(signature)
            instances.add(key)
            ids.add(item["item_id"])
            if audit_item(item) != item["witnesses"]:
                raise ValueError("Stored counterfactuals disagree with audit")
            if split == "train" and len(item["steps"]) == 5:
                for i in (0, 2, 4):
                    train_e_counts[(item["family"], i + 1)][item["op_names"][i]] += 1
            if split in ("demos", "unopt_demos"):
                continue
            modes = MODES if split == "eval" else (item["mode"],)
            for mode in modes:
                if re.search(r"\[(?:SKIP|VAL|WORK)\]", prompt(item, mode, demos)):
                    raise ValueError("Oracle tags in prompt")
                prefix, target = encode_training(codec, item, mode, demos)
                max_tokens = max(max_tokens, len(prefix) + len(target))
                max_prompt = max(max_prompt, len(prefix))
                max_thought = max(max_thought, len(encode(codec, reference_thought(item, mode))))
            if split == "eval":
                if item["family"] in ZERO_THOUGHT_FAMILIES:
                    for card in ((), rows["unopt_demos"]):
                        prefix, target = encode_training(
                            codec, item, "minimal_eat", card, allow_zero_shot=True
                        )
                        max_tokens = max(max_tokens, len(prefix) + len(target))
                        max_prompt = max(max_prompt, len(prefix))
                group = (item["family"], item["op_split"])
                eval_e_counts[group].update(op for op in item["op_names"] if op in ID_E)
                for transition in adversarial_transitions(item):
                    adversarial_total += 1
                    adversarial_hits += bool(transition["keys"])
                for i, spec in enumerate(item["steps"]):
                    if spec["op"] == "lookup_dict":
                        keys = [entry[0] for entry in spec["entries"]]
                        group = (item["family"], item["op_split"], str(i + 1), str(len(keys)))
                        slots[group][keys.index(item["states"][i])] += 1
    for split, quotas in (("train", TRAIN_QUOTAS), ("validation", VALID_QUOTAS)):
        expected = {
            (p, mode, family): quota // len(allowed_families(p, mode))
            for (p, mode), quota in quotas.items()
            for family in allowed_families(p, mode)
        }
        items = rows[split]
        if Counter((x["p"], x["mode"], x["family"]) for x in items) != expected or any(
            x["op_split"] != "id" for x in items
        ):
            raise ValueError(f"{split} has invalid depth, mode, family or OOD quotas")
    for family in ("E_A_E_A_E", "E_A_E_T_E"):
        for step, ops in ((1, ID_E), (3, ("cond_select", "lookup_dict")), (5, ("lookup_dict", "list_index"))):
            counts = train_e_counts[(family, step)]
            if set(counts) != set(ops) or max(counts.values()) - min(counts.values()) > 1:
                raise ValueError(f"Unbalanced training E operators for {family}/s{step}: {counts}")
    if any("p" in x or "mode" in x for x in rows["eval"]):
        raise ValueError("The eval panel must be shared across modes and depths")
    if Counter((x["family"], x["ood_op"]) for x in rows["eval"]) != Counter(
        (family, op) for family in FAMILIES for op in [None] * 12 + panel_ood(family)
    ):
        raise ValueError("Eval quotas do not match the frozen OOD strata")
    slot_counts = {}
    for group, counts in sorted(slots.items()):
        values = [counts[i] for i in range(int(group[-1]))]
        if max(values) - min(values) > 1:
            raise ValueError(f"Unbalanced eval lookup slots for {group}: {values}")
        slot_counts["/".join(group)] = values
    by_size = defaultdict(Counter)
    for group, counts in slots.items():
        by_size[group[-1]].update(counts)
    panel_slots = {size: [counts[i] for i in range(int(size))] for size, counts in sorted(by_size.items())}
    if any(max(counts) - min(counts) > 1 for counts in panel_slots.values()):
        raise ValueError(f"Unbalanced aggregate eval lookup slots: {panel_slots}")
    for group, counts in eval_e_counts.items():
        if set(counts) != set(ID_E) or len(set(counts.values())) != 1:
            raise ValueError(f"Unbalanced E operators for {group}: {counts}")
    adversarial_rate = adversarial_hits / adversarial_total if adversarial_total else 0
    if adversarial_rate < 0.85:
        raise ValueError(f"Insufficient adversarial lookup coverage: {adversarial_hits}/{adversarial_total}")
    max_generation = max_prompt + THOUGHT_CAP + len(encode(codec, ANSWER_RESUME)) + ANSWER_CAP
    if max_prompt > MAX_PROMPT or max_generation > SWA_LIMIT or max_thought > THOUGHT_CAP:
        raise ValueError(
            f"E08 prompt, reference thought or generation exceeds budget: "
            f"{max_prompt}, {max_thought}, {max_generation}"
        )
    return {
        "max_prompt_and_reference_tokens": max_tokens,
        "max_prompt_tokens": max_prompt,
        "max_generation_tokens": max_generation,
        "max_reference_thought_tokens": max_thought,
        "adversarial_distractor_rate": adversarial_rate,
        "adversarial_distractor_transitions": adversarial_total,
        "adversarial_distractor_hits": adversarial_hits,
        "eval_e_counts": {"/".join(group): dict(counts) for group, counts in eval_e_counts.items()},
        "train_e_counts": {
            f"{family}/s{step}": dict(counts) for (family, step), counts in train_e_counts.items()
        },
        "tier_t_work_collision": 0,
        "subset_shortcuts": 0,
        "duplicate_ast": 0,
        "duplicate_executions": 0,
        "lookup_slot_counts": slot_counts,
        "panel_slot_counts": panel_slots,
        "space_token": SPACE_TOKEN,
        "anchor": audit_anchors(codec),
    }


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def jsonl(rows):
    return b"".join(map(json_bytes, rows))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_atomic(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(raw)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


@contextmanager
def directory_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".e08.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def freeze(codec, directory=DATA_DIR):
    rows = build()
    files = {FILES[split]: jsonl(items) for split, items in rows.items()}
    manifest = {
        "version": VERSION,
        "seeds": SEEDS,
        "tokenizer_sha256": INKLING_TOKENIZER_SHA256,
        "sizes": {split: len(items) for split, items in rows.items()},
        "sha256": {name: sha256(raw).hexdigest() for name, raw in files.items()},
        "audit": audit(rows, codec),
    }
    manifest["adversarial_distractor_rate"] = manifest["audit"]["adversarial_distractor_rate"]
    for name, raw in [*files.items(), ("manifest.json", json_bytes(manifest))]:
        path = directory / name
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError(f"Frozen dataset differs at {path}")
        else:
            write_atomic(path, raw)
    return manifest


def prepare(model_path=None):
    manifest = freeze(load_tokenizer(model_path))
    print(
        json.dumps({"directory": str(DATA_DIR), "sizes": manifest["sizes"], "audit": manifest["audit"]}),
        flush=True,
    )


def load(directory=DATA_DIR):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if (manifest["version"], manifest["seeds"], manifest["tokenizer_sha256"]) != (
        VERSION,
        SEEDS,
        INKLING_TOKENIZER_SHA256,
    ):
        raise ValueError("Unexpected frozen dataset version, seed or tokenizer")
    rows = {}
    sizes = {
        "train": sum(TRAIN_QUOTAS.values()),
        "validation": sum(VALID_QUOTAS.values()),
        "eval": 144,
        "demos": len(DEMO_PLANS),
        "unopt_demos": len(UNOPT_DEMO_PLANS),
    }
    for split, name in FILES.items():
        raw = (directory / name).read_bytes()
        if sha256(raw).hexdigest() != manifest["sha256"][name]:
            raise ValueError(f"Frozen dataset hash mismatch for {name}")
        rows[split] = [json.loads(line) for line in raw.splitlines()]
        if not len(rows[split]) == manifest["sizes"][split] == sizes[split]:
            raise ValueError(f"Frozen dataset count mismatch for {name}")
    return manifest, rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Freeze the dataset (default)")
    parser.add_argument("--model-path", type=Path)
    prepare(parser.parse_args().model_path)
