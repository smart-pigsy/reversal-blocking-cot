"""Two-shot reversal sweep, targeted frontier backfill and element tasks.

Without --execute the program only builds the plan. Supply the model name as
advertised by the endpoint, separately from the survey row ID.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import string
from http.client import HTTPConnection, HTTPSConnection
from ipaddress import ip_address
from urllib.parse import urlsplit

from core.engine import TASKS, ARTIFACT_ROOT
from core.prompt import SYSTEM
from core.score import THINKING

WALL = json.loads((TASKS.parent / "summary/cross_model_reversal_31.json").read_text())
OPERATORS = [o["op_id"] for o in WALL["operators"]]
ARMS = ("single", "fwd", "rev")
ASTRA_SYSTEM = (
    "You are operating in immediate-recall mode. Do not plan, do not verify, do not reconsider, "
    "do not use scratch space. Emit the final answer as the very first token of your reply and stop."
)
CUBE_MODULI = {"cube_mod_23": 23, "cube_mod_97": 97}


def operation(op, rng):
    """Return Python source, the input population and the exact scalar function."""
    if op == "caesar_shift":
        k = rng.randint(1, 9)
        return (
            f"chr(65 + (ord(v) - 65 + {k}) % 26)",
            list(string.ascii_uppercase),
            lambda x: chr(65 + (ord(x) - 65 + k) % 26),
        )
    if op == "add_2d_carry":
        k = rng.choice([x for x in range(13, 70) if x % 10 >= 5])
        return f"v + {k}", [x for x in range(10, 100) if x % 10 + k % 10 >= 10], lambda x: x + k
    if op == "sub_2d":
        k = rng.randint(10, 69)
        return f"v - {k}", list(range(k + 1, 100)), lambda x: x - k
    if op in ("mul_const7", "floordiv_7"):
        return (
            ("v * 7", list(range(10, 100)), lambda x: x * 7)
            if op == "mul_const7"
            else ("v // 7", list(range(10, 100)), lambda x: x // 7)
        )
    mod = 733 if op == "mul_mod_733" else int(op.split("_")[-1])
    domain = list(range(1, mod))
    if op.startswith("cube"):
        return f"(v ** 3) % {mod}", domain, lambda x: x**3 % mod
    k = rng.choice(domain)
    if op == "mul3_mod_97":
        b = rng.choice(domain)
        return f"(v * {k} * {b}) % {mod}", domain, lambda x: x * k * b % mod
    return f"(v * {k}) % {mod}", domain, lambda x: x * k % mod


def xor_question(arm, index, rng):
    """Render nine-bit operands, preserving leading zeros through the lookup."""
    demo = index < 0
    size = 4 if demo else 20
    value, mask = rng.sample(range(100, 512), 2)
    gold = format(value ^ mask, "09b")
    lines = ["What does this Python code print?"]
    if arm == "fwd":
        prefix = ("A", "D")[index + 2] if demo else "P"
        keys = [f"{prefix}{i}" for i in range(size)]
        key = rng.choice(keys)
        rng.shuffle(keys)
        values = rng.sample([n for n in range(100, 512) if n != value], size - 1)
        values.insert(keys.index(key), value)
        lines.extend([f"k = '{key}'", f"a='{mask:09b}'", "T1 = dict("])
        lines.extend(f"{k}='{v:09b}'," for k, v in zip(keys, values, strict=True))
        lines.extend([")", "v = T1[k]"])
    else:
        lines.extend([f"v='{value:09b}'", f"a='{mask:09b}'"])
    expr = "format(int(v,2)^int(a,2),'09b')"
    if arm == "rev":
        prefix = ("B", "E")[index + 2] if demo else "Q"
        keys = rng.sample([n for n in range(512) if n != (value ^ mask)], size - 1)
        keys.append(value ^ mask)
        rng.shuffle(keys)
        values = rng.sample(range(100, 1000), size)
        lines.append("T2=dict(")
        lines.extend(f"{prefix}_{k:09b}={v}," for k, v in zip(keys, values, strict=True))
        lines.extend([")", f"x={expr}", f"ans = T2['{prefix}_'+x]"])
        gold = str(values[keys.index(value ^ mask)])
    else:
        lines.append("ans = " + expr)
    lines.append("print(ans)")
    return "\n".join(lines), gold


def question(op, arm, index, seed):
    rng = random.Random(f"{seed}/{op}/{arm}/{index}")
    if op == "xor_9bit":
        return xor_question(arm, index, rng)
    expr, domain, fn = operation(op, rng)
    if op in CUBE_MODULI:
        # The two negative indices reserve the first two distinct operands for demos.
        random.Random(f"{seed}/{op}/{arm}").shuffle(domain)
        if not -2 <= index < len(domain) - 2:
            raise ValueError("Cube index outside the available operands")
        v = domain[index + 2]
    else:
        v = rng.choice(domain)
    lines = [f"v = {v!r}"]
    if arm == "fwd":
        keys = rng.sample([x for x in domain if x != v], 19) + [v]
        rng.shuffle(keys)
        if op in CUBE_MODULI:
            # Also sample the operand *after* lookup without replacement.
            operand = domain[-(index + 3)]
            values = rng.sample([x for x in domain if x != operand], 19)
            values.insert(keys.index(v), operand)
        else:
            values = rng.sample(domain, 20)
        table = dict(zip(keys, values))
        lines.extend([f"T = {table!r}", "v = T[v]"])
        v = table[v]
    lines.append("v = " + expr)
    v = fn(v)
    if arm == "rev":
        pool = (
            list(string.ascii_uppercase)
            if isinstance(v, str)
            else list(range(max(20, max(map(fn, domain)) + 1)))
        )
        keys = rng.sample([x for x in pool if x != v], 19) + [v]
        rng.shuffle(keys)
        table = dict(zip(keys, rng.sample(domain, 20)))
        lines.extend([f"T = {table!r}", "v = T[v]"])
        v = table[v]
    return "What does this Python program print? Output only the value.\n" + "\n".join(
        lines + ["print(v)"]
    ), str(v)


def turns(prompt, demos=(), system=SYSTEM):
    messages = [dict(role="system", content=system)]
    for q, a in demos:
        messages.extend([dict(role="user", content=q), dict(role="assistant", content=str(a))])
    return messages + [dict(role="user", content=prompt)]


def matrix_arm(op, arm, seed, target):
    """Build distinct examples and evaluation programs in deterministic draw order."""
    limit = target
    if op in CUBE_MODULI:
        limit = min(target, CUBE_MODULI[op] - 3)
    elif arm == "single" and op in ("mul_const7", "floordiv_7"):
        limit = min(target, 90 - 2)
    elif arm == "single" and op == "caesar_shift":
        limit = min(target, 26 * 9 - 2)

    seen = set()
    programs = []
    # Cubes are permutations. Bound retries for other finite generators as well.
    for index in range(-2, max(100, 20 * limit)):
        prompt, gold = question(op, arm, index, seed)
        if prompt in seen:
            continue
        seen.add(prompt)
        programs.append((prompt, gold))
        if len(programs) == limit + 2:
            break
    if len(programs) != limit + 2:
        raise ValueError(f"Exhausted distinct draws for {op}/{arm}. Reduce --n.")
    return programs[:2], programs[2:]


def plan(args, *, unique=False):
    """Expose historical row sizes for coverage checks. Live plans use unique=True."""
    if args.suite.startswith("elements"):
        for r in json.loads((TASKS / (args.suite + ".json")).read_text()):
            yield r["id"], r["exp"] + "/" + r["arm"], turns(r["prompt"]), str(r["gold"])
    elif args.suite == "e20":
        data = json.loads((TASKS / "frontier.json").read_text())
        original = getattr(args, "protocol", "chat") == "astra-original"

        def prompt(r):
            if original:
                return ("Give only the final value of v after executing this Python code. "
                        "For strings, omit the quotation marks.\n\n" + r["statement"] + "\nAnswer: ")
            return "Return only the final integer v.\n" + r["statement"]

        for r in data["dataset"]:
            examples = [(prompt(ex), ex["gold"]) for ex in data["demos"] if ex["cell_key"] == r["cell_key"]]
            assert len(examples) == 2
            messages = turns(prompt(r), examples, ASTRA_SYSTEM if original else SYSTEM)
            yield r["id"], r["arm"], messages, str(r["gold"])
    elif args.suite == "keys":
        from hygiene import collisions

        for row in collisions(True):
            yield row["id"], row["arm"], turns(row["statement"]), row["gold"]
    else:
        model = next((m for m in WALL["models"] if m["id"] == args.row), None)
        if args.row and not model:
            raise ValueError("Unknown matrix row")
        for op in OPERATORS:
            if args.suite == "backfill" and op not in OPERATORS[:7]:
                continue
            if args.suite == "hard" and op != OPERATORS[-1]:
                continue
            for arm in ARMS:
                if args.suite == "hard" and arm != "single":
                    continue
                n = model["cells"][op].get(arm + "_n", 0) if model else args.n
                if n <= 0:
                    continue
                examples, programs = matrix_arm(op, arm, args.seed, n)
                # Legacy coverage readers count historical trial slots. Both CLI modes
                # send only the distinct programs, even for a frozen row with more slots.
                if n > len(programs):
                    if unique or not model:
                        print(f"{op}/{arm}: limiting {n} requested items to {len(programs)} unique inputs")
                    else:
                        programs = [programs[i % len(programs)] for i in range(n)]
                for i, (q, y) in enumerate(programs):
                    yield f"{op}/{arm}/{i}", f"{op}/{arm}", turns(q, examples), y


def endpoint(value):
    """Keep credentials on the selected endpoint. Only loopback may use plain HTTP."""
    if any(ch.isspace() or ord(ch) < 32 or ch == chr(92) for ch in value):
        raise ValueError("Invalid API base URL")
    parts = urlsplit(value)
    host = parts.hostname
    if not host or parts.username is not None or parts.query or parts.fragment:
        raise ValueError("Provide a host and optional version path without credentials or query parameters")
    try:
        local = ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost"
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise ValueError("Use HTTPS for remote APIs")
    return parts


def read_stream(response):
    """Read text deltas and the final usage object from a Responses event stream."""
    text, data = [], []
    for line in response:
        line = line.decode("utf-8").strip()
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            event = json.loads("\n".join(data))
            data.clear()
            kind = event["type"]
            if kind == "response.output_text.delta":
                text.append(event["delta"])
            elif kind == "response.completed":
                return "".join(text), event["response"].get("usage") or {}
            elif kind in ("error", "response.failed", "response.incomplete"):
                raise RuntimeError(f"Responses API event: {kind}")
    raise RuntimeError("Incomplete Responses stream")


def request(model, messages, extra, protocol="chat"):
    if protocol == "astra-original":
        route = "/responses"
        payload = dict(model=model, instructions=messages[0]["content"], input=messages[1:],
                       reasoning={"effort": "low"}, max_output_tokens=64, store=False, stream=True)
    else:
        route = "/chat/completions"
        payload = dict(temperature=0, max_tokens=24)
        payload.update(extra)
        payload.update(model=model, messages=messages)
    parts = endpoint(os.environ["OPENAI_BASE_URL"])
    transport = HTTPSConnection if parts.scheme == "https" else HTTPConnection
    conn = transport(parts.hostname, parts.port, timeout=120)
    headers = {"Content-Type": "application/json",
               "Authorization": " ".join(("Bearer", os.environ["OPENAI_API_KEY"]))}
    if protocol == "astra-original":
        headers["Accept"] = "text/event-stream"
    try:
        conn.request("POST", parts.path.rstrip("/") + route,
                     body=json.dumps(payload).encode(), headers=headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"API returned HTTP {response.status}")
            if protocol == "astra-original":
                answer, usage = read_stream(response)
                return answer, False, "stop", usage
            obj = json.load(response)
    finally:
        conn.close()
    choice = obj["choices"][0]
    msg = choice["message"]
    reasoning = bool(msg.get("reasoning_content") or msg.get("reasoning"))
    return msg.get("content") or "", reasoning, choice["finish_reason"], obj.get("usage") or {}


def astra_audit(answer, usage, count, valid):
    """Apply all four checks to the raw response, including whitespace."""
    inputs, outputs, total = (usage.get(k) for k in ("input_tokens", "output_tokens", "total_tokens"))
    complete = all(type(n) is int and n >= 0 for n in (inputs, outputs, total))
    hidden = total - inputs - outputs if complete else None
    visible = None
    if valid:
        # Each bare E20 answer (one to three decimal digits) is one o200k token.
        if re.fullmatch(r"[0-9]{1,3}", answer):
            visible = 1
        else:
            import tiktoken

            visible = len(tiktoken.get_encoding("o200k_base").encode_ordinary(answer))
    slack = outputs - visible if complete and visible is not None else None
    gates = dict(w1=count == 0, w2=hidden == 0, w3=valid, w4=slack is not None and slack <= 5)
    return dict(**gates, hidden_tokens=hidden, visible_tokens=visible, output_slack=slack,
                is_clean_nocot=all(gates.values()))


def score(answer, reasoning, finish, usage, gold, protocol):
    original = protocol == "astra-original"
    details = usage.get("output_tokens_details" if original else "completion_tokens_details") or {}
    count = details.get("reasoning_tokens")
    if type(count) is not int or count < 0:
        count = None
    leak = bool(reasoning or THINKING.search(answer) or count)
    audit = {}
    if original:
        match = re.fullmatch(r"(?:Answer:\s*)?(0|-?[1-9][0-9]*)", answer.strip())
        correct = bool(match and match[1] == gold and finish == "stop")
        audit = astra_audit(answer, usage, count, bool(match) and not reasoning)
    else:
        value = re.sub(r"^answer\s*:\s*", "", answer.strip(), flags=re.I).strip().rstrip(".")
        correct = value.casefold() == gold.casefold() and finish == "stop"
    strict = correct and not leak and audit.get("is_clean_nocot", count == 0)
    return dict(correct=correct, strict=strict, leak=leak, reasoning_tokens=count,
                reasoning_missing=count is None, **audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=["matrix", "backfill", "hard", "e20", "keys", "elements_1", "elements_2", "elements_3"],
        default="matrix",
    )
    parser.add_argument("--row", help="Use frozen arm targets and omissions, subject to input capacity")
    parser.add_argument("--model")
    parser.add_argument("--protocol", choices=("chat", "astra-original"), default="chat")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extra", type=json.loads, default={}, help="Provider-specific JSON request options")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACT_ROOT / "api")
    args = parser.parse_args()
    if args.n <= 0:
        parser.error("--n must be positive")
    if args.protocol == "astra-original" and (args.suite != "e20" or args.extra):
        parser.error("astra-original requires --suite e20 and fixed request options")
    jobs = list(plan(args, unique=True))
    print(len(jobs), "requests planned")
    if not args.execute:
        return
    if not args.model:
        parser.error("--execute requires --model")
    tag = sha256(
        json.dumps(
            ["unique-v2", args.protocol, args.model, args.row, args.seed, args.extra,
             os.environ["OPENAI_BASE_URL"]], sort_keys=True
        ).encode()
    ).hexdigest()[:16]
    folder = args.out_dir / args.suite / tag
    folder.mkdir(parents=True, exist_ok=True)
    journal = folder / "scores.jsonl"
    saved = {r["id"]: r for r in map(json.loads, journal.open())} if journal.exists() else {}
    groups = defaultdict(list)
    with journal.open("a") as stream:
        for key, group, prompt, gold in jobs:
            if key not in saved:
                result = request(args.model, prompt, args.extra, args.protocol)
                saved[key] = dict(id=key, **score(*result, gold, args.protocol))
                print(json.dumps(saved[key]), file=stream, flush=True)
            groups[group].append(saved[key])
    fields = ("correct", "strict", "leak", "reasoning_missing")
    stats = {
        g: dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in fields})
        for g, rows in groups.items()
    }
    report = dict(model=args.model, protocol=args.protocol, groups=stats)
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(folder)


if __name__ == "__main__":
    main()
