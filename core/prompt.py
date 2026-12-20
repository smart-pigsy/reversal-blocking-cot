"""Symmetric answer-only chat prompts and tokenizer audits."""

from dataclasses import dataclass
import re

SPACE_TOKEN = 220
SWA_LIMIT = 1024
SYSTEM = "Answer immediately. Give only the requested answer. Do not explain or show reasoning."
EMPTY_THINK = "<think>\n\n</think>\n\n"
ANSWER_CUE_NO_SPACE = "Answer:"
ANSWER_CUE = ANSWER_CUE_NO_SPACE + " "
GEMMA_SPACE_TOKEN = 236743


def encode(tokenizer, text):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return list(getattr(encoded, "ids", encoded))


def decode(tokenizer, ids):
    return tokenizer.decode(list(ids), skip_special_tokens=False)


def assert_empty_thinking(text):
    for opening, closing in (
        ("<think>", "</think>"),
        ("<|content_thinking|>", "<|end_message|>"),
        ("<|channel>thought", "<channel|>"),
    ):
        for segment in text.split(opening)[1:]:
            head, separator, _ = segment.partition(closing)
            if not separator or head.strip():
                raise ValueError("Unclosed or nonempty No-CoT thinking channel")
    if text.count("<think>") != text.count("</think>"):
        raise ValueError("Unbalanced No-CoT thinking tags")


def render_prompt(row, demos, family, *, tokenizer=None, allow_zero_shot=False):
    if len(demos) not in (2, 3) and not (allow_zero_shot and len(demos) == 0):
        raise ValueError("Expected 2–3 demonstrations (zero-shot requires explicit opt-in)")
    users = [f"Give {item['answer_spec']}.\n\nProblem: {item['statement']}" for item in [*demos, row]]
    answers = [ANSWER_CUE + str(demo["gold"]) for demo in demos]
    cue = ANSWER_CUE_NO_SPACE if row.get("answer_type") in ("upper_char", "word") else ANSWER_CUE
    if any(re.search(r"<n>", text, re.I) for text in users + answers):
        raise ValueError("The <n> placeholder is banned")
    if family == "inkling":
        system = (
            f"<|message_system|><|content_text|>{SYSTEM}<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        )
        user, assistant, end = (
            "<|message_user|><|content_text|>",
            "<|message_model|><|content_text|>",
            "<|end_message|>",
        )
    elif family in {"qwen", "qwen4"}:
        system = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        user, assistant, end = "<|im_start|>user\n", "<|im_start|>assistant\n" + EMPTY_THINK, "<|im_end|>\n"
    elif family == "gemma":
        if tokenizer is None:
            raise ValueError("Gemma rendering requires its native tokenizer template")
        messages = [{"role": "system", "content": SYSTEM}]
        for question, answer in zip(users[:-1], answers, strict=True):
            messages.extend(({"role": "user", "content": question}, {"role": "assistant", "content": answer}))
        messages.append({"role": "user", "content": users[-1]})
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        assert_empty_thinking(text)
        return text + cue
    else:
        raise ValueError(f"Unknown chat family {family!r}")
    turns = [system]
    for question, answer in zip(users[:-1], answers, strict=True):
        turns.extend((user, question, end, assistant, answer, end))
    text = "".join([*turns, user, users[-1], end, assistant, cue])
    assert_empty_thinking(text)
    return text


@dataclass(frozen=True)
class Prompt:
    ids: list[int]
    gold_ids: tuple[int, ...]
    space_token: int | None = SPACE_TOKEN


def encode_prompt(
    tokenizer,
    text,
    gold,
    family,
    *,
    context=8192,
    max_new_tokens=8,
    allow_swa_overflow=False,
    allow_native_gemma_space=False,
):
    answer = str(gold)
    letter = bool(re.fullmatch(r"[A-Z]", answer))
    ids = encode(tokenizer, text)
    if letter:
        if not text.endswith(ANSWER_CUE_NO_SPACE) or len(ids) < 2 or decode(tokenizer, ids[-1:]) != ":":
            raise ValueError("Expected terminal Answer: cue ending at the colon for an uppercase letter")
        space_id, continuation, boundary = None, " " + answer, ids[-1:]
    else:
        space_id = GEMMA_SPACE_TOKEN if family == "gemma" and allow_native_gemma_space else SPACE_TOKEN
        if (
            not text.endswith(ANSWER_CUE)
            or len(ids) < 2
            or ids[-1] != space_id
            or decode(tokenizer, ids[-1:]) != " "
            or decode(tokenizer, ids[-2:-1]) != ":"
        ):
            raise ValueError(f"Expected terminal Answer: cue with space token {space_id} and a separate colon")
        continuation, boundary = answer, ids[-2:]
    if len(ids) + max_new_tokens > context:
        raise ValueError("Prompt plus generation exceeds context")
    if family == "inkling" and len(ids) > SWA_LIMIT and not allow_swa_overflow:
        raise ValueError(f"Inkling SWA-1024 budget exceeded ({len(ids)} tokens)")
    tail = encode(tokenizer, continuation)
    if letter and (len(tail) != 1 or decode(tokenizer, tail) != continuation):
        raise ValueError("Expected a single leading-space letter token")
    if not tail or decode(tokenizer, [*boundary, *tail]) != ": " + answer:
        raise ValueError("Invalid continuation at the answer boundary")
    if encode(tokenizer, text + continuation) != [*ids, *tail]:
        raise ValueError("Appending gold changes the prompt token IDs")
    if not valid_first_token(decode(tokenizer, tail[:1]), "upper_char" if letter else "int"):
        raise ValueError("Gold continuation starts outside its answer format")
    return Prompt(ids, tuple(tail), space_id)


def valid_first_token(text, answer_type):
    if answer_type == "upper_char":
        return bool(re.fullmatch(r" ?[A-Z]", text))
    if answer_type == "int":
        return bool(re.match(r"[0-9]", text))
    raise KeyError(answer_type)


def assert_startup_audit(first_tokens, answer_types, *, min_rate=0.98):
    if not 0.98 <= min_rate <= 1:
        raise ValueError("Startup threshold must be at least 98%")
    flags = [valid_first_token(text, kind) for text, kind in zip(first_tokens, answer_types, strict=True)]
    rate = sum(flags) / len(flags) if flags else 0.0
    if rate < min_rate:
        raise ValueError(f"first_token_valid_rate={rate:.3f} < {min_rate:.2f}")
    return {"first_token_valid_rate": rate, "n": len(flags)}
