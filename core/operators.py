"""Canonical operator expectations and data leakage checks."""

from dataclasses import dataclass
from itertools import permutations
import ast


@dataclass(frozen=True)
class Operator:
    family: str
    expression: str
    habitat: str
    modulus: int | None = None
    bypass: bool = False
    boundary: str | None = None

    @property
    def is_modular(self):
        return self.modulus is not None


ATLAS = {
    "lookup_dict": Operator("Retrieval", "T1[v]", "E"),
    "list_index": Operator("Retrieval", "ARR[v]", "E"),
    "cond_select": Operator("Selection", "a if v % 2 == 0 else b", "E"),
    "compare_gt": Operator("Selection", "int(v > t)", "E"),
    "parity_mod2": Operator("Selection", "v % 2", "E", 2),
    "fsm_2d": Operator("Retrieval", "TRANS[v][k]", "E"),
    **{
        f"mod_add_m{m}": Operator("Linear", f"(v + a) % {m}", "BOUNDARY", m)
        for m in (3, 5, 7, 11, 13, 17, 23, 37)
    },
    "add_1digit": Operator("Linear", "v + a", "E", bypass=True),
    "add_2d_nocarry": Operator("Linear", "v + a", "BOUNDARY"),
    "add_2d_carry": Operator("Linear", "v + a", "A"),
    "sub_2digit": Operator("Linear", "v - a", "BOUNDARY"),
    "mul_1digit": Operator("Products", "v * a", "BOUNDARY"),
    "mul_const2": Operator("Linear", "2 * v", "BOUNDARY"),
    "floordiv_2": Operator("Linear", "v // 2", "BOUNDARY"),
    "mod_only_m7": Operator("Linear", "v % 7", "T", 7),
    "mod_mul_m23": Operator("Products", "(v * a) % 23", "T", 23),
    "bitwise_xor_4b": Operator("Digit/bit", "v ^ a", "E"),
    "bitwise_and_4b": Operator("Digit/bit", "v & a", "BOUNDARY"),
    "list_max4": Operator("Selection", "max([v, a, b, c])", "BOUNDARY"),
    "list_med3": Operator("Selection", "sorted([v, a, b])[1]", "BOUNDARY"),
    "digit_reverse": Operator("Digit/bit", "int(str(v)[::-1])", "BOUNDARY"),
    "count_char": Operator("Control", "S.count(v)", "BOUNDARY"),
    "caesar_shift": Operator("Linear", "ALPH[(ALPH.index(v) + k) % 26]", "BOUNDARY", 26),
    **{
        f"mod_add_2d_m{m}": Operator("Linear", f"(v + a) % {m}", label, m)
        for m, label in ((5, "A"), (7, "T"), (10, "A"), (11, "T"))
    },
    "mul_const10": Operator("Digit/bit", "10 * v", "A"),
    "mul_const7": Operator("Linear", "7 * v", "T"),
}
# mod_add_m7 operands both lie in 0..6. The paired arm uses a four-row T2.
ATLAS["mod_add_m7"] = Operator(
    "Linear", "(v + a) % 7", "BOUNDARY", 7, boundary="single-step Core, two-step Coda (T2 floor 25%–28.6%)"
)
OPERATORS = {
    **ATLAS,
    "lookup_disjoint": Operator("Retrieval", "T1[v]", "E"),
    "V1nm": Operator("ladder", "v + a", "E", bypass=True),
    "V4nm": Operator("ladder", "v + (a if v % 2 else b)", "E", bypass=True),
    "V6": Operator("ladder", "v + (a if v % 2 else b)", "A"),
    "V1": Operator("ladder", ATLAS["mod_add_m23"].expression, "BOUNDARY", 23),
    "V1x": Operator("ladder", "(((v + a1) % m1) + a2) % m2", "A"),
    "V3": Operator("ladder", "(2 * v - b) % 23", "A", 23),
    "V4": Operator("ladder", "(v + a) % 23 if v % 2 == 0 else (v + b) % 23", "A", 23),
    "V4_m7": Operator("ladder", "(v + a) % 7 if v % 2 == 0 else (v + b) % 7", "BOUNDARY", 7),
    "mod_7_small": Operator("Linear", "v % 7", "BOUNDARY", 7, boundary=ATLAS["mod_add_m7"].boundary),
}
assert len(ATLAS) == 36


# E04 empirical calibration, kept separate from the original Atlas priors.
E04_GOLDEN_E = ("lookup_dict", "compare_gt", "parity_mod2", "fsm_2d")
E04_CORE_INT_E = ("lookup_dict", "list_index", "list_max4", "cond_select")
E04_FALSE_POSITIVE_E = ("digit_reverse",)
E04_GOLDEN_A_SUBTYPE_B = (
    "mod_add_m23",
    "mod_add_m17",
    "mod_add_2d_m5",
    "mod_add_2d_m10",
    "sub_2digit",
    "add_2d_carry",
)
E04_GOLDEN_A_SUBTYPE_A = ("mod_only_m7", "mul_const7")
E04_GOLDEN_T = ("mod_add_2d_m7", "mod_add_2d_m11", "mod_mul_m23")
E04_A_SUBTYPE = {
    **dict.fromkeys(E04_GOLDEN_A_SUBTYPE_B, "Subtype-B"),
    **dict.fromkeys(E04_GOLDEN_A_SUBTYPE_A, "Subtype-A"),
}
E04_CALIBRATED_TIER = {
    **dict.fromkeys((*E04_GOLDEN_E, *E04_CORE_INT_E), "E"),
    **dict.fromkeys(E04_A_SUBTYPE, "A"),
    **dict.fromkeys(E04_GOLDEN_T, "T"),
    "list_med3": "E",
    # E04.1 traced the false-positive E to digit flipping in Coda.
    "digit_reverse": "A",
}


def operator_spec(name):
    if name.casefold() in {"brew", "lookup_shared", "shared_first_token_lookup"}:
        raise ValueError("Shared-first-token lookup is banned")
    return OPERATORS[name]


def assert_disjoint_first_tokens(tokenizer, *namespaces):
    seen_words, seen_tokens = set(), set()
    for namespace in namespaces:
        tokens = set()
        for word in namespace:
            key = word.casefold()
            if key in seen_words:
                raise ValueError(f"Repeated lookup label {word!r}")
            seen_words.add(key)
            ids = tokenizer.encode(word, add_special_tokens=False)
            tokens.add(getattr(ids, "ids", ids)[0])
        if seen_tokens & tokens:
            raise ValueError("Lookup namespaces share a first token")
        seen_tokens.update(tokens)


class _CanonicalProgram(ast.NodeTransformer):
    def visit_Dict(self, node):
        self.generic_visit(node)
        # Only reorder unique literal keys. Reordering a general dict can change its semantics.
        if all(isinstance(key, ast.Constant) for key in node.keys):
            keys = [key.value for key in node.keys]
            if len(set(keys)) == len(keys):
                items = sorted(zip(node.keys, node.values), key=lambda item: ast.dump(item[0]))
                node.keys, node.values = map(list, zip(*items)) if items else ([], [])
        return node


def statement_signature(statement):
    """Ignore Python formatting and the order of literal lookup rows."""
    _, _, code = statement.partition("\n")
    try:
        tree = ast.parse(code if code and statement.splitlines()[0].endswith("?") else statement)
    except SyntaxError:
        return " ".join(statement.split())
    return ast.dump(_CanonicalProgram().visit(tree))


def operator_instance_key(row):
    """Identify the executed operands independently of the surrounding lookup tables."""

    def freeze(value):
        if isinstance(value, dict):
            return tuple((key, freeze(item)) for key, item in sorted(value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(map(freeze, value))
        return value

    op = row["op"]
    if op == "lookup_dict":
        key = row["x0"]
        selected = dict(row["t1"])[key]
        if row.get("t2"):
            selected = dict(row["t2"])[selected]
        return op, (key, selected)
    return op, (row["x0"], freeze(row["op_params"]))


def assert_no_subset_shortcut(initial, steps, gold, *, label="row"):
    """Verify the full path and exhaust all shorter orders, including the empty path."""

    def execute(order):
        value = initial
        for step in order:
            value = step(value)
        return value

    if execute(steps) != gold:
        raise ValueError(f"{label}: full execution disagrees with gold")
    for size in range(len(steps)):
        for order in permutations(range(len(steps)), size):
            try:
                value = execute(steps[i] for i in order)
            except (KeyError, IndexError, TypeError, ValueError, AttributeError, ArithmeticError):
                continue
            if value == gold:
                raise ValueError(f"{label}: subset shortcut {order}")


def assert_clean_dataset(
    eval_rows, demos, *, shortcut_check=None, verify_gold=None, instance_key=operator_instance_key
):
    """Audit global statement identity, all demo overlap, T2 keys and optional task semantics."""
    demo_rows, eval_rows = list(demos), list(eval_rows)
    demo_signatures = {statement_signature(row["statement"]) for row in demo_rows}
    if len(demo_signatures) != len(demo_rows):
        raise ValueError("Duplicate demo statements")
    seen = set()
    for row in eval_rows:
        signature = statement_signature(row["statement"])
        if signature in seen:
            raise ValueError(f"Duplicate eval statement: {row['id']}")
        if signature in demo_signatures:
            raise ValueError(f"Demo-eval overlap: {row['id']}")
        seen.add(signature)
    occupied = set()
    for split, rows in (("demo", demo_rows), ("eval", eval_rows)):
        local = set()
        for row in rows:
            key = row["arm"], instance_key(row)
            if key in local:
                raise ValueError(f"Duplicate {split} operator instance: {row['id']}")
            if key in occupied:
                raise ValueError(f"Demo-eval operator instance overlap: {row['id']}")
            local.add(key)
        occupied.update(local)
    for row in (*demo_rows, *eval_rows):
        operator_spec(row["op"])
        entries = row.get("t2", ())
        keys = set(entries if isinstance(entries, dict) else (key for key, _ in entries))
        params = row.get("op_params", {})
        operands = {row.get(name) for name in ("x0", "a1", "b1")}
        operands.update(value for value in params.values() if isinstance(value, (int, str)))
        if keys & operands:
            raise ValueError(f"T2 operand-key collision: {row['id']}")
        if shortcut_check:
            shortcut_check(row)
        if verify_gold:
            verify_gold(row)
    return {
        "duplicate_eval": 0,
        "demo_eval_overlap": 0,
        "operand_key_collisions": 0,
        "duplicate_eval_instances": 0,
        "demo_eval_instance_overlap": 0,
        "subset_shortcuts": 0 if shortcut_check else None,
    }
