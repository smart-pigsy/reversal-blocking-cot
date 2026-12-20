"""Extra p8 Core path probes reuse the 330 already scored prompts."""

import numpy as np
import torch
from inputs import OUT, models, save, hunt, trio

CELLS = [
    (op, k)
    for op in (trio.TREE, trio.LOOKUP, trio.FSM, hunt.LOGIC)
    for k in ((4,) if op == trio.LOOKUP else (2, 3, 4))
]


def truth_path(r):
    if r["op"] == hunt.LOGIC:
        # E2 stores the two starts and per-step operations, not an explicit path.
        ops = [step[0] for step in r["steps"]]
        assert set(ops) <= {"NOT", "NOT()", "AND", "OR"}
        path = [hunt.truth(r["start"][0] ^ hunt.flips(ops[:j])) for j in range(r["k"] + 1)]
    else:
        path = r["path"]
    assert len(path) == r["k"] + 1
    assert (path[-1][0] if r["op"] == trio.TREE else path[-1]) == r["gold"]
    return path[1:]


def extract_paths(adapter, chains, batch, chunks, check, splice, base):
    meta, hidden = [], []
    bb = adapter.model.backbone
    errors = {}
    for op, k in CELLS:
        items = [r for r in chains if (r["op"], r["k"]) == (op, k)]
        assert len(items) == (40 if op == hunt.LOGIC else 30)
        gate = dict(native_replay=0.0, self_last2=0.0)
        for part in chunks(items, 20):
            ids, lens = batch(adapter, [r["prompt"].ids for r in part])
            native = adapter.forward_last_logits(ids, lens, num_loops=8)
            states = []

            def hook(layer, args, out):
                states.append(models._pick_last_hidden(models.justnorm(out), lens))

            with bb.layers[55].register_forward_hook(hook):
                state, ctx = adapter._forward_to_cut(ids, "core_exit", 8)
            assert len(states) == 8 and torch.equal(states[-1], models._pick_last_hidden(state, lens))

            def finish(h):
                for layer in bb.layers[56:]:
                    h = bb._run_layer(layer, h, ctx["masks"], ctx["rope_cache"])
                return adapter.model.compute_logits(models._pick_last_hidden(h, lens))

            gate["native_replay"] = max(gate["native_replay"], max(check(native, finish(state))))
            own = state.clone()
            for i, n in enumerate(lens):
                own[i : i + 1, :n] = splice(state[i : i + 1, :n], state[i : i + 1, :n], True)
            gate["self_last2"] = max(gate["self_last2"], max(check(native, finish(own))))
            assert max(gate.values()) == 0.0
            hidden.append(torch.stack(states, dim=1).half().cpu().numpy())
            meta.extend(base(r) | dict(op=op, k=k, targets=truth_path(r)) for r in part)
        errors[f"{op}/k{k}"] = gate
        print("path", op, k, len(items), gate, flush=True)
    features = np.concatenate(hidden)
    assert features.shape == (330, 8, 2560) and np.isfinite(features).all()
    np.save(OUT / "paths.npy", features, allow_pickle=False)
    save("path_gates.json", dict(records=meta, errors=errors))
