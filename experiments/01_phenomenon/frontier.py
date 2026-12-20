"""Two-shot reversal sweep, targeted frontier backfill and element tasks.

Without --execute the program only builds the plan. Supply the model name as
advertised by a compatible chat completions server, separately from the row ID.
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
    if op == "xor_9bit":
        k = rng.randrange(256, 512)
        return f"v ^ {k}", list(range(256, 512)), lambda x: x ^ k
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


def question(op, arm, index, seed):
    rng = random.Random(f"{seed}/{op}/{arm}/{index}")
    expr, domain, fn = operation(op, rng)
    v = rng.choice(domain)
    lines = [f"v = {v!r}"]
    if arm == "fwd":
        keys = rng.sample([x for x in domain if x != v], 19) + [v]
        rng.shuffle(keys)
        table = dict(zip(keys, rng.sample(domain, 20)))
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


def turns(prompt, demos=()):
    messages = [dict(role="system", content=SYSTEM)]
    for q, a in demos:
        messages.extend([dict(role="user", content=q), dict(role="assistant", content=str(a))])
    return messages + [dict(role="user", content=prompt)]


def plan(args):
    if args.suite.startswith("elements"):
        for r in json.loads((TASKS / (args.suite + ".json")).read_text()):
            yield r["id"], r["exp"] + "/" + r["arm"], turns(r["prompt"]), str(r["gold"])
    elif args.suite == "e20":
        data = json.loads((TASKS / "frontier.json").read_text())

        def prompt(r):
            return "Return only the final integer v.\n" + r["statement"]

        for r in data["dataset"]:
            examples = [(prompt(ex), ex["gold"]) for ex in data["demos"] if ex["cell_key"] == r["cell_key"]]
            assert len(examples) == 2
            yield r["id"], r["arm"], turns(prompt(r), examples), str(r["gold"])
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
                examples = [question(op, arm, i, args.seed) for i in (-2, -1)]
                for i in range(n):
                    q, y = question(op, arm, i, args.seed)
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


def request(model, messages, extra):
    payload = dict(temperature=0, max_tokens=24)
    payload.update(extra)
    payload.update(model=model, messages=messages)
    parts = endpoint(os.environ["OPENAI_BASE_URL"])
    transport = HTTPSConnection if parts.scheme == "https" else HTTPConnection
    conn = transport(parts.hostname, parts.port, timeout=120)
    headers = {"Content-Type": "application/json",
               "Authorization": " ".join(("Bearer", os.environ["OPENAI_API_KEY"]))}
    try:
        conn.request("POST", parts.path.rstrip("/") + "/chat/completions",
                     body=json.dumps(payload).encode(), headers=headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"API returned HTTP {response.status}")
            obj = json.load(response)
    finally:
        conn.close()
    choice = obj["choices"][0]
    msg = choice["message"]
    answer = msg.get("content") or ""
    usage = obj.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    leak = bool(
        THINKING.search(answer)
        or msg.get("reasoning_content")
        or msg.get("reasoning")
        or details.get("reasoning_tokens", 0)
    )
    return answer, leak, choice["finish_reason"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=["matrix", "backfill", "hard", "e20", "keys", "elements_1", "elements_2", "elements_3"],
        default="matrix",
    )
    parser.add_argument("--row", help="Row ID to reproduce measured arm sizes and omissions")
    parser.add_argument("--model")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extra", type=json.loads, default={}, help="Provider-specific JSON request options")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACT_ROOT / "api")
    args = parser.parse_args()
    jobs = list(plan(args))
    print(len(jobs), "requests planned")
    if not args.execute:
        return
    if not args.model:
        parser.error("--execute requires --model")
    tag = sha256(
        json.dumps(
            [args.model, args.row, args.seed, args.extra, os.environ["OPENAI_BASE_URL"]], sort_keys=True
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
                answer, leak, finish = request(args.model, prompt, args.extra)
                value = re.sub(r"^answer\s*:\s*", "", answer.strip(), flags=re.I).strip().rstrip(".")
                correct = value.casefold() == gold.casefold() and finish == "stop"
                saved[key] = dict(id=key, correct=correct, strict=correct and not leak, leak=leak)
                print(json.dumps(saved[key]), file=stream, flush=True)
            groups[group].append(saved[key])
    stats = {
        g: dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in ("correct", "strict", "leak")})
        for g, rows in groups.items()
    }
    (folder / "summary.json").write_text(json.dumps(dict(model=args.model, groups=stats), indent=2) + "\n")
    print(folder)


if __name__ == "__main__":
    main()
