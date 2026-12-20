"""Copy-aware scoring shared by the E06 runners and the offline analyzer."""

import ast
from functools import lru_cache
import re
from statistics import mean

NUMBER = re.compile(r"(?<![\w.])[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|\.\d)")
INTEGER_PAIR = re.compile(r"(?P<key>[+-]?\d+)\s*:\s*(?P<value>[+-]?\d+)")
DICT = re.compile(r"\{([^{}]*)\}")
ELLIPSIS = re.compile(r"\.\.\.|…|\\(?:dots|ldots|cdots)\b")
RESULT_LEFT = re.compile(
    r"(?:[=→⇒⟶↦]|[-=]+>|\\(?:to|rightarrow|mapsto|Rightarrow|equiv)"
    r"|\b(?:is|was|gives?|gets?|yields?|returns?|equals?|becomes?|evaluates?\s+to|maps?\s+to|"
    r"produces?|obtains?|results?\s+in|so|thus|therefore))"
    r"[ \t`$]*(?:\\(?:boxed|text)\{[ \t]*)?(?:\*\*)?[ \t]*$",
    re.I,
)
RESULT_RIGHT = re.compile(r"^[ \t`$]*(?:is|was)\s+(?:the\s+)?(?:result|output|value\s+of|s_?\d)\b", re.I)
STEP_SUBJECT = re.compile(
    r"\b(?:s\s*_?\s*\{?(\d+)\}?|step\s+(\d+))[ \t`$]*"
    r"(?=[:=]|(?:is|was|gives?|equals?|yields?|returns?)\b)",
    re.I,
)
SELECTED_ARROW = re.compile(r"(?<![\w.])([+-]?\d+)[ \t]*(?:[-=]+>|[→⇒⟶↦]|\\(?:to|rightarrow|mapsto))\s*$")
LOOKUP_KEY = r"(?:(?:s_?\d+|v0)\s*=\s*)?(?P<key>[+-]?\d+)"
MAP_ARROW = r"(?:[-=]+>|[→⇒⟶↦]|\\(?:to|rightarrow|mapsto))"
SELECTED_ROW = re.compile(
    rf"(?<![\w.])(?:\bkeys?\s+)?{LOOKUP_KEY}\s*"
    rf"(?:{MAP_ARROW}\s*(?:value\s+)?|\bmaps?\s+(?:to\s+)?(?:value\s+)?|\b(?:to\s+)?value\s+)"
    r"[ `*$]*$",
    re.I,
)
INDEXED_RESULT = re.compile(
    rf"\[\s*{LOOKUP_KEY}\s*\]\s*=\s*[ `*$]*$",
    re.I,
)
KEYED_RESULT = re.compile(
    rf"\bvalue\s+for\s+key\s+{LOOKUP_KEY}\s+(?:in\s+)?(?:the\s+)?"
    r"(?:dict(?:ionary)?|table)\d*\s*=\s*[ `*$]*$",
    re.I,
)
COPIED_ROW = re.compile(
    rf"[ \t`]*(?:(?:the\s+)?(?:dict(?:ionary)?|table)\d*\s*:\s*|[-*]\s+)?"
    rf"(?:key\s+)?([+-]?\d+)\s*(?:{MAP_ARROW}\s*|maps?\s+(?:to\s+)?|(?=value\s+))"
    r"(?:value\s+)?([+-]?\d+)[ \t`.]*",
    re.I,
)


def intermediate_values(item):
    return [item[f"s{i}"] for i in range(1, item["depth"])]


@lru_cache(maxsize=256)
def table_literals(code):
    return tuple(
        (int(node.targets[0].id[1:]), ast.literal_eval(node.value.value))
        for node in ast.parse(code).body
        if isinstance(node.value, ast.Subscript) and isinstance(node.value.value, ast.Dict)
    )


def quoted_tables(text, code):
    prompt_tables = table_literals(code)
    masks, copied = [], set()
    for match in DICT.finditer(text):
        body = ELLIPSIS.sub("", match[1]).strip().removesuffix("\\")
        pairs = list(INTEGER_PAIR.finditer(body))
        if not pairs or re.sub(r"[\s,]", "", INTEGER_PAIR.sub("", body)):
            continue
        contents = {(int(pair["key"]), int(pair["value"])) for pair in pairs}
        if not contents:
            continue
        masks.append(match.span())
        copied.update(step for step, table in prompt_tables if contents <= table.items())
    # Cover bare dictionary rows that are restated without surrounding braces.
    for match in re.finditer(r"(?m)^[ \t`]*(?:[+-]?\d+\s*:\s*[+-]?\d+\s*,?[ \t]*)+`*[ \t]*$", text):
        entries = {(int(p["key"]), int(p["value"])) for p in INTEGER_PAIR.finditer(match[0])}
        matching_steps = {step for step, table in prompt_tables if entries <= table.items()}
        if matching_steps:
            masks.append(match.span())
            copied.update(matching_steps)
    # Multiple adjacent paraphrased rows from the same original table are
    # still a table copy. Selected lookup chains advance to a different table.
    for step, table in prompt_tables:
        run = []
        for clause in re.finditer(r"[^,;\n]+", text):
            match = COPIED_ROW.fullmatch(clause[0])
            if match and table.get(int(match[1])) == int(match[2]):
                if run and run[-1][0] != int(match[1]):
                    masks.extend((run[-1][1], clause.span()))
                    copied.add(step)
                run.append((int(match[1]), clause.span()))
            else:
                run.clear()
    visible = list(text)
    for start, end in masks:
        visible[start:end] = ["\n" if char == "\n" else " " for char in text[start:end]]
    return "".join(visible), sorted(copied)


def whole_number(text):
    whole, _, fraction = text.replace(",", "").replace("−", "-").partition(".")
    return int(whole) if not fraction.strip("0") else None


def computed_citations(item, code, thinking):
    cleaned, copied = quoted_tables(thinking, code)
    vals = intermediate_values(item)
    cited, outside = set(), set()
    predecessors = [int(code.splitlines()[0].split("=", 1)[1]), *vals[:-1]]
    tables = dict(table_literals(code))
    for raw_line, line in zip(thinking.split("\n"), cleaned.split("\n"), strict=True):
        for match in NUMBER.finditer(line):
            value = whole_number(match[0])
            if value not in vals:
                continue
            index = vals.index(value)
            outside.add(index)
            before, after = line[: match.start()], line[match.end() :]
            clause = re.split(r"[,;]|(?<=\w)\.\s", before)[-1]
            if re.match(r"\s*[%+*/^]\s*\d", after):
                continue
            table = tables.get(index + 1)
            if table is not None:
                selected = (
                    INDEXED_RESULT.search(clause)
                    or KEYED_RESULT.search(clause)
                    or SELECTED_ROW.search(clause)
                )
                if selected and not re.search(r"[%+*/^]\s*$", clause[: selected.start()]):
                    if (
                        int(selected["key"]) == predecessors[index]
                        and table.get(predecessors[index]) == value
                    ):
                        cited.add(index)
                    continue
            subjects = list(STEP_SUBJECT.finditer(clause))
            arrow = SELECTED_ARROW.search(clause)
            if arrow and re.search(r"[%+*/^]\s*$", clause[: arrow.start()]):
                arrow = None
            if arrow and int(arrow[1]) != predecessors[index]:
                continue
            if subjects:
                subject = subjects[-1]
                specified = int(subject[1] or subject[2])
                # A literal used as the key of the next executed lookup is
                # evidence of the previous state. The same value in a copied
                # dictionary entry is masked before this check.
                substituted_key = (
                    specified == index + 2
                    and re.match(r"\s*\]", after)
                    and re.search(
                        r"(?:\}|\b(?:d|t|table|dict|mapping)\d*)\s*\[\s*"
                        r"(?:s_?\d+\s*=\s*)?$",
                        raw_line[: match.start()],
                        re.I,
                    )
                )
                if substituted_key:
                    cited.add(index)
                    continue
                if specified != index + 1 and not arrow:
                    continue
            if (
                RESULT_LEFT.search(clause)
                or RESULT_RIGHT.match(after)
                or (subjects and clause.rstrip().endswith(":"))
            ):
                cited.add(index)
    count = len(vals)
    return {
        "non_table_cite": [i in cited for i in range(count)],
        "outside_table_mention": [i in outside for i in range(count)],
        "copied_prompt_table_steps": copied,
        "s1_prompt_table_copied": 1 in copied,
        "s1_value_in_copied_prompt_table": any(
            step in copied and (vals[0] in table or vals[0] in table.values())
            for step, table in table_literals(code)
        ),
    }


def sandwich_metrics(cited, middle_step, correct):
    i = middle_step - 1
    if len(cited) != 2 * i or i < 2:
        raise ValueError(
            "Expected the middle step and all flanking intermediates, excluding the final answer"
        )
    pre, post = cited[:i], cited[i + 1 :]
    mid = cited[i]
    flank = pre + post
    skipped = not all(flank)
    return {
        "pre_l_cite": mean(pre),
        "mid_a_cite": mid,
        "post_l_cite": mean(post),
        "flanking_l_cite": mean(flank),
        "selectivity_gap": int(mid) - mean(flank),
        "skipped_flanking_l": skipped,
        "skipped_mid_a": not mid,
        "correct_selective_skip": correct and mid and skipped,
        "correct_any_skip": correct and (skipped or not mid),
    }
