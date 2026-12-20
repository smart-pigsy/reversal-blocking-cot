"""Render the shared three-shot prompts and audit the exact filler and answer boundaries."""

from collections import defaultdict
from dataclasses import dataclass

from core.engine import model_spec
from core.filler import NEUTRAL_NOTE, fill
from core.operators import assert_disjoint_first_tokens
from core.prompt import (
    Prompt,
    SPACE_TOKEN,
    SWA_LIMIT,
    SYSTEM,
    assert_empty_thinking,
    assert_startup_audit,
    decode,
    encode_prompt,
    render_prompt,
)
from .prepare import cell, groups_for, ORDER

MODELS = ("varloop", "inkling_mini", "qwen38")
MAX_TOKENS = 8
END_TAG = {"inkling": "<|end_message|>", "qwen": "<|im_end|>\n"}


@dataclass(frozen=True)
class Rendered:
    text: str
    prompt: Prompt
    filler: dict


def demo_group(row, groups):
    return groups[cell(row).removesuffix("_dots300")]


def render(row, demos, tokenizer, family, context):
    text = render_prompt(row, demos, family, tokenizer=tokenizer)
    if row["panel"] == "order":
        text = text.replace(SYSTEM, SYSTEM + NEUTRAL_NOTE, 1)
    end = text.rindex(END_TAG[family])
    geometry = {"dose": 0}
    gate_ids = None
    if row["dots_k"]:
        if row["dots_k"] != 300 or not text[:end].endswith(row["statement"]):
            raise ValueError("E03 filler must follow the final user program")
        text, gate_ids, geometry = fill(tokenizer, text[:end], text[end:], "after_dots_300")
    assert_empty_thinking(text)
    prompt = encode_prompt(tokenizer, text, row["gold"], family, context=context, max_new_tokens=MAX_TOKENS)
    if (
        prompt.ids[-1] != SPACE_TOKEN
        or len(prompt.ids) > SWA_LIMIT
        or (gate_ids is not None and prompt.ids != gate_ids)
    ):
        raise ValueError(f"{row['id']}: invalid Gate G3 IDs, answer slot or SWA length")
    return Rendered(text, prompt, geometry)


def audit_tokenizers(rows, demos, tokenizer_loader):
    rows, groups = list(rows), groups_for(demos)
    audits = {}
    label_count = max(m or 50 for _, m, *_ in ORDER.values())
    for model in MODELS:
        spec = model_spec(model)
        tokenizer, source = tokenizer_loader(model, offline=True)
        assert_disjoint_first_tokens(
            tokenizer, [f"A{i}" for i in range(label_count)], [f"B{i}" for i in range(label_count)]
        )
        lengths, cells, first = {}, defaultdict(list), []
        for row in rows:
            rendered = render(row, demo_group(row, groups), tokenizer, spec.family, spec.context)
            n = len(rendered.prompt.ids)
            first.append(decode(tokenizer, rendered.prompt.gold_ids[:1]))
            lengths[row["id"]] = n
            cells[cell(row)].append(n)
            if row["dots_k"] and n - lengths[row["base_id"]] != row["dots_k"]:
                raise ValueError(f"{row['id']}: paired prompt delta differs from dose")
        audits[model] = {
            **source,
            **assert_startup_audit(first, ["int"] * len(rows), min_rate=1),
            "max_prompt_tokens": max(lengths.values()),
            "space_token": SPACE_TOKEN,
            "joint_prefix_verified": len(rows),
            "namespace_checked": True,
            "cells": {key: {"n": len(ns), "max_prompt_tokens": max(ns)} for key, ns in cells.items()},
            "prompt_tokens": lengths,
        }
    return audits
