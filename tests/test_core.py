from types import SimpleNamespace

import numpy as np
import pytest

from core.engine import assert_zero_replay_equiv, uncached_sglang_args, uncached_vllm_options
from core.native import PrefillEngine
from core.operators import ATLAS, assert_no_subset_shortcut, assert_disjoint_first_tokens
from core.prompt import assert_empty_thinking, render_prompt
from core.score import score_text, score_logits
from core.filler import assert_outside_thinking


def test_operator_grid():
    assert len(ATLAS) == 36
    for m in (3, 5, 7, 11, 13, 17, 23, 37):
        op = ATLAS[f"mod_add_m{m}"]
        assert op.modulus == m and op.expression == f"(v + a) % {m}"


def test_shortcuts():
    assert_no_subset_shortcut(1, [lambda v: v + 3, lambda v: v * 2], 8)
    with pytest.raises(ValueError, match="shortcut"):
        assert_no_subset_shortcut(1, [lambda v: v, lambda v: v * 2], 2)


def test_first_token_collisions():
    tok = SimpleNamespace(encode=lambda x, **kw: [ord(x[0])])
    assert_disjoint_first_tokens(tok, ["apple"], ["blue"])
    with pytest.raises(ValueError):
        assert_disjoint_first_tokens(tok, ["apple"], ["amber"])


@pytest.mark.parametrize("text", ["7a", "7.5", "<think>7</think>7", "7 <think>", "I cannot answer", "17"])
def test_bad_answer(text):
    assert not score_text(text, 7, "int", domain=range(10))["Raw"]


def test_copy_control():
    record = score_text(" 8.", 7, "int", domain=range(10), demo_answers=[7, 8, 8, 12])
    assert record["demo_copy"] and record["demo_copy_chance"] == 0.1
    assert score_text("7.", 7, "int")["Raw"]
    assert score_text("I refuse", "I", "upper_char")["refused"]


def test_logits():
    scores = score_logits([2, 2, 2.5, 5], {"A": [0, 1], "B": [2]}, "A", [3])
    assert scores["FC"] and scores["M_ref"] > 0
    with pytest.raises(ValueError):
        score_logits([2, 3], {"A": [0], "B": [0]}, "A")


def test_templates():
    item = dict(statement="v = 4", answer_spec="a number", gold=4)
    for family in ("qwen", "inkling"):
        prompt = render_prompt(item, [item, item], family)
        assert prompt.endswith("Answer: ") and prompt.count("Answer:") == 3
        assert_empty_thinking(prompt)
    with pytest.raises(ValueError):
        assert_empty_thinking("<think>hidden</think>")
    with pytest.raises(ValueError):
        assert_outside_thinking("<think>stuff</think>", 7, 8)


def test_uncached_replay():
    assert not uncached_vllm_options()["enable_prefix_caching"]
    assert "--disable-radix-cache" in uncached_sglang_args()
    with pytest.raises(ValueError):
        uncached_vllm_options(enable_prefix_caching=True)
    z = np.array([0.0, -np.inf, 1.0])
    assert assert_zero_replay_equiv(z, z.copy())["max_abs_diff"] == 0
    with pytest.raises(ValueError):
        assert_zero_replay_equiv(z, np.nextafter(z, 0))


def test_depth_restored_on_failure():
    e = PrefillEngine.__new__(PrefillEngine)
    e.is_qwen = False
    e.passes = 10
    config = {"num_passes": 10}
    e.llm = SimpleNamespace(config=SimpleNamespace(loop_config=config))
    with pytest.raises(RuntimeError):
        with e.use_passes(3):
            assert config["num_passes"] == 3
            raise RuntimeError
    assert config["num_passes"] == 10
