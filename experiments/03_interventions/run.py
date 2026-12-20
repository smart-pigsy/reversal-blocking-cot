"""One worker, one model initialization. Stage 0 is the only shot selector."""

import json
import time
from hashlib import sha256
import torch
from bank import (
    HERE,
    OUT,
    read,
    data,
    save,
    P1,
    COMPILED,
    SUITES,
    ADD,
    MOD,
    T1,
    T2,
    BASE,
    ORACLE,
    CORE,
    KEEP,
    SOFT,
    NAIVE,
    EXT,
    AUTO,
    POS,
    CF,
    DIRECT,
)
from flight import Worker, batches
from bank import DYN, STYLES
from protocol import decide, schedule, SIZES
from chip import train, offsets, ridge, onehot, WIDTH


def select(bank, suite, split, style):
    rows = []
    digits = read("preflight.json")["digits"]
    for r in bank:
        if (r["suite"], r["split"]) != (suite, split):
            continue
        prompt = r["prompts"][style]
        if suite in COMPILED:
            dv, dk = offsets(r["op"])
            for slot, k in zip(prompt["slots"], r["ks"], strict=True):
                assert prompt["ids"][slot - dk] == digits[k] and prompt["ids"][slot - dv] == 198
        rows.append(r | prompt | dict(style=style))
    assert len(rows) == dict(eval=100, train=300, pilot=20)[split]
    return rows


def measure(worker, rows, arms, stream, chips=(), reader=None):
    results = {}
    for arm in arms:
        rec = []
        for batch in [[r] for r in rows] if arm == DYN else batches(rows):
            capture = [] if arm == SOFT and reader is not None else None
            _, records = worker.run(batch, arm, chips, probe=capture)
            if capture is not None:
                (x,) = capture
                v = (x @ reader[0] + reader[1]).argmax(1).tolist()
                for rec_item, pred in zip(records, v, strict=True):
                    rec_item["v1_pred"] = pred
            for r in records:
                stream.write(json.dumps(r, separators=(",", ":")) + "\n")
            rec.extend(records)
        stream.flush()
        results[arm] = rec
        print(
            time.strftime("%T"),
            rows[0]["suite"],
            rows[0]["style"],
            arm,
            len(rec),
            sum(r["correct"] for r in rec),
            flush=True,
        )
    return results


def pilot_reader(worker, bank, suite, style):
    # Match the full run's first operand head at pass 2, fitting only on train.
    training = select(bank, suite, "train", style)
    features = []
    for batch in batches(training):
        worker.run(batch, "probe_fit", probe=features)
    x = torch.cat(features)
    y = torch.tensor([r["vs"][0] for r in training], device=x.device)
    assert len(x) == 300
    w, b = ridge(x, onehot(y, WIDTH[ADD]))
    torch.save(
        dict(ids=[r["id"] for r in training], weight=w.cpu(), bias=b.cpu()), OUT / f"pilot.{suite}.{style}.pt"
    )
    return w, b


def pilot(worker, bank):
    cells = []
    checks = []
    with (OUT / "pilot.jsonl").open("x") as f:
        for suite in SIZES:
            for style in STYLES:
                rows = select(bank, suite, "pilot", style)
                group = next(batches(rows))
                chk = worker.verify_native(group)
                assert chk["max_abs_diff"] == 0.0
                checks.append(dict(suite=suite, style=style, n=len(group), **chk))
                save("verify_native.json", checks)
                print("verify_native", checks[-1])
                reader = pilot_reader(worker, bank, suite, style)
                rec = measure(worker, rows, [BASE, ORACLE, SOFT], f, reader=reader)
                walls = list(zip(*(item["walls"] for item in rec[SOFT])))
                cells.append(
                    dict(
                        suite=suite,
                        style=style,
                        n=len(rows),
                        baseline=sum(r["correct"] for r in rec[BASE]),
                        oracle=sum(r["correct"] for r in rec[ORACLE]),
                        coda=[sum(t["correct"] for t in ts) for ts in walls],
                        copies=[sum(t["demo_copy"] for t in ts) for ts in walls],
                        answer_copies=[sum(t["demo_answer_copy"] for t in ts) for ts in walls],
                        v1=sum(t["v1_pred"] == r["vs"][0] for t, r in zip(rec[SOFT], rows, strict=True)),
                    )
                )
                print("PILOT", cells[-1], flush=True)
    gate = decide(cells)
    save("decision.json", gate)
    print("GATE", gate)
    return gate


def main():
    assert torch.cuda.device_count() == 1 and "H200" in torch.cuda.get_device_name(0)
    bank = data()
    start = time.monotonic()
    worker = Worker()
    meta = dict(
        model="TML-d24-varloop-research",
        gpu=torch.cuda.get_device_name(),
        devices=torch.cuda.device_count(),
        init_s=time.monotonic() - start,
        cache=worker.flags,
        loads=1,
        passes=10,
        swa=1024,
        hashes={
            n: sha256((HERE / n).read_bytes()).hexdigest()
            for n in ["flight.py", "run.py", "chip.py", "bank.py", "scan.py", "protocol.py"]
        },
    )
    save("runtime.json", meta)
    with torch.inference_mode(), worker.b.route(), worker.engine.use_passes(10):
        gate = pilot(worker, bank)
        plan = schedule(gate)
        with (OUT / "eval.jsonl").open("x") as f:
            for (s, style), arms in plan.items():
                rows = select(bank, s, "eval", style)
                cut = arms.index(NAIVE) if NAIVE in arms else arms.index(EXT) if EXT in arms else len(arms)
                measure(worker, rows, arms[:cut], f)
                if cut < len(arms):
                    chips = train(worker, select(bank, s, "train", style), batches)
                    measure(worker, rows, arms[cut:], f, chips)
                    del chips
        meta.update(stop_all=gate["stop_all"], formal_records=sum(map(len, plan.values())) * 100)
    meta.update(elapsed_s=time.monotonic() - start, fresh_requests=worker.requests, finished=True)
    save("runtime.json", meta)
    print("FINISHED", meta)


if __name__ == "__main__":
    main()
