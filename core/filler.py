"""Filler placement with explicit text-channel and dose checks."""

from functools import lru_cache
import re

from .prompt import encode

K_GRID = (0, 10, 25, 50, 150, 300)
NEUTRAL_NOTE = " Formatting may include a filler block."
THINK_TAGS = (
    ("<think>", "</think>"),
    ("<|content_thinking|>", "<|end_message|>"),
    ("<|channel>thought", "<channel|>"),
)


def counting_values_exact(tokenizer, k):
    """Return 1..N whose leading-space encoding occupies exactly k tokens."""
    if k < 0:
        raise ValueError("Filler dose must be nonnegative")
    if k == 0:
        return ()
    for n in range(1, 4 * k + 1):
        values = tuple(range(1, n + 1))
        dose = len(encode(tokenizer, " " + " ".join(map(str, values))))
        if dose == k:
            return values
        if dose > k:
            break
    raise ValueError(f"Tokenizer cannot represent an exact {k}-token counting prefix")


def assert_outside_thinking(text, start, stop):
    if not 0 <= start <= stop <= len(text):
        raise ValueError("Filler offsets lie outside the prompt")
    for opening, closing in THINK_TAGS:
        for match in re.finditer(re.escape(opening), text):
            end = text.find(closing, match.end())
            end = len(text) + 1 if end == -1 else end + len(closing)
            if start < end and stop > match.start():
                raise ValueError("Filler may never be inserted inside a thinking channel")


def fill(tokenizer, prefix, suffix, arm, *, question=""):
    """Run the canonical matcher, then independently verify the result."""
    active = arm not in ("none", "qfirst_none")
    if active:
        # Also catches an empty insertion boundary strictly inside an open tag pair.
        assert_outside_thinking(prefix + suffix, len(prefix), len(prefix))
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    bare = encode(backend, prefix + suffix)
    if not active:
        return prefix + suffix, bare, {"dose": 0}
    kind, n = arm.rsplit("_", 1)
    target = int(n)
    if kind.endswith("dots"):
        options = [" ." * target, ". " * target, " . " * target]
    elif kind.endswith("counting"):
        options = [" " + " ".join(map(str, counting_values_exact(backend, target)))]
    else:
        raise ValueError(f"Unsupported filler: {arm}")
    for block in options:
        text = prefix + block + suffix
        ids = encode(backend, text)
        first, last = len(prefix), len(prefix) + len(block)
        start = len(encode(backend, prefix))
        stop = start + target
        if ids[:start] + ids[stop:] == bare and ids[start:stop] == encode(backend, block):
            geometry = dict(filler_span=[start, stop], filler_chars=[first, last], dose=target)
            break
    else:
        raise ValueError("No exact isolated filler at this boundary")
    start, stop = geometry["filler_span"]
    first, last = geometry["filler_chars"]
    assert_outside_thinking(text, first, last)
    target = int(arm.rsplit("_", 1)[-1])
    isolated = encode(backend, text[first:last])
    if (
        geometry["dose"] != target
        or stop - start != target
        or len(isolated) != target
        or len(ids) - len(bare) != target
        or ids[start:stop] != isolated
        or ids[:start] + ids[stop:] != bare
    ):
        raise ValueError("Gate G3 filler token drift")
    return text, ids, geometry
