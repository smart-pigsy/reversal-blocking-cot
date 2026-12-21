"""Exercise request planning, payloads and scoring without contacting an endpoint."""

import ast
from collections import defaultdict
import json
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlunsplit

import pytest

import frontier


@pytest.mark.parametrize("row", [None, "varloop_p10"])
def test_unique_cube_inputs(row):
    args = SimpleNamespace(suite="matrix", row=row, seed=42, n=30)
    groups = defaultdict(list)
    seen = defaultdict(set)
    for _, group, turns, _ in frontier.plan(args, unique=True):
        if not seen[group]:
            seen[group].update(m["content"] for m in turns[1:5:2])
            assert len(seen[group]) == 2
        assert turns[-1]["content"] not in seen[group]
        seen[group].add(turns[-1]["content"])
        if group.startswith("cube_mod_23/"):
            groups[group].append(turns)
    assert len(groups) == 3
    for group, rows in groups.items():
        assert len(rows) == 20
        assert all(r[:-1] == rows[0][:-1] for r in rows)
        prompts = [rows[0][1], rows[0][3]] + [r[-1] for r in rows]
        starts, operands = [], []
        for message in prompts:
            lines = message["content"].splitlines()
            v = int(lines[1].split(" = ")[1])
            starts.append(v)
            if group.endswith("/fwd"):
                table = ast.literal_eval(lines[2].split(" = ")[1])
                assert len(table) == 20
                v = table[v]
            operands.append(v)
        assert set(starts) == set(operands) == set(range(1, 23))


@pytest.mark.parametrize("protocol,field", [("chat", "completion_tokens_details"),
                                            ("astra-original", "output_tokens_details")])
def test_explicit_reasoning_counts(protocol, field):
    for count in (None, 0, 3):
        usage = {} if count is None else {field: {"reasoning_tokens": count}}
        usage.update(input_tokens=60, output_tokens=5, total_tokens=65)
        result = frontier.score("123", False, "stop", usage, "123", protocol)
        assert result["correct"]
        assert result["reasoning_tokens"] == count
        assert result["reasoning_missing"] == (count is None)
        assert result["strict"] == (count == 0)
        assert result["leak"] == bool(count)
    assert not frontier.score("123", True, "stop", {field: {"reasoning_tokens": 0}}, "123", protocol)["strict"]


def test_original_payload_and_stream(monkeypatch):
    args = SimpleNamespace(suite="e20", protocol="astra-original")
    jobs = list(frontier.plan(args))
    assert len(jobs) == 50
    for _, arm, messages, _ in jobs:
        assert messages[0]["content"].startswith("You are operating in immediate-recall mode.")
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
        for m in messages[1::2]:
            assert m["content"].startswith("Give only the final value of v after executing this Python code. "
                                           "For strings, omit the quotation marks.\n\nv = ")
            assert m["content"].endswith("\nAnswer: ")
        assert [m["content"] for m in messages[2::2]] == (
            ["231", "67"] if arm == "E4_to_op" else ["241", "106"]
        )
    monkeypatch.setenv("OPENAI_BASE_URL", urlunsplit(("https", "example", "/v1", "", "")))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    usage = {"output_tokens_details": {"reasoning_tokens": 0}}
    events = [{"type": "response.output_text.delta", "delta": "17"},
              {"type": "response.output_text.delta", "delta": "3"},
              {"type": "response.completed", "response": {"usage": usage}}]
    messages = jobs[0][2]
    with patch.object(frontier, "HTTPSConnection") as connect:
        client = connect.return_value
        response = client.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.__iter__.return_value = [line for e in events for line in
                                          (b"data: " + json.dumps(e).encode() + b"\n", b"\n")]
        result = frontier.request("gpt-6-astra", messages, {}, args.protocol)
        assert result == ("173", False, "stop", usage)
        assert client.request.call_args.args == ("POST", "/v1/responses")
        payload = json.loads(client.request.call_args.kwargs["body"])
        assert payload == dict(model="gpt-6-astra", input=messages[1:], instructions=messages[0]["content"],
                               stream=True, store=False, reasoning={"effort": "low"}, max_output_tokens=64)
    with pytest.raises(RuntimeError, match="Incomplete"):
        frontier.read_stream([])


@pytest.mark.parametrize("inputs,outputs,total,hidden_ok,slack_ok", [
    (60, 5, 65, True, True),
    (60, 6, 66, True, True),
    (60, 7, 67, True, False),
    (60, 30, 100, False, False),
    (60, 5, 66, False, True),
    (60, 5, None, False, False),
])
def test_astra_token_accounting(inputs, outputs, total, hidden_ok, slack_ok):
    usage = dict(input_tokens=inputs, output_tokens=outputs, total_tokens=total,
                 output_tokens_details={"reasoning_tokens": 0})
    result = frontier.score("123", False, "stop", usage, "123", "astra-original")
    assert result["correct"] and result["w1"] and result["w3"]
    assert result["w2"] == hidden_ok and result["w4"] == slack_ok
    assert result["strict"] == result["is_clean_nocot"] == (hidden_ok and slack_ok)
    bad = frontier.score("123 ...", False, "stop", usage, "123", "astra-original")
    assert not bad["w3"] and not bad["strict"]


def test_binary_xor_programs():
    for arm in frontier.ARMS:
        padded = False
        demos, trials = frontier.matrix_arm("xor_9bit", arm, 42, 30)
        for index, (prompt, gold) in enumerate(demos + trials):
            result = []
            env = {"__builtins__": dict(print=result.append, format=format, int=int, dict=dict)}
            exec(prompt.split("\n", 1)[1], env)
            v, a = env["v"], env["a"]
            for bits in (v, a):
                assert len(bits) == 9 and set(bits) <= {"0", "1"}
                padded |= bits.startswith("0")
            bits = format(int(v, 2) ^ int(a, 2), "09b")
            size = 4 if index < 2 else 20
            if arm == "fwd":
                assert len(env["T1"]) == size and env["T1"][env["k"]] == v
            if arm == "rev":
                assert len(env["T2"]) == size
                assert all(isinstance(k, str) and len(k.split("_")[1]) == 9 for k in env["T2"])
                assert bits == env["x"] and str(result[0]) == gold
            else:
                assert result == [bits] and bits == gold
        assert padded
