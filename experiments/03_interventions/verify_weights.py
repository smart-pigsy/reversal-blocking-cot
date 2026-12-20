"""Check the distribution hashes and each compiled arithmetic circuit on CPU."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch
from core.engine import ROOT
from bank import COMPILED, operate
from chip import Chip, WIDTH, onehot

ADAPTERS = {"varloop_coda_lora": (16, 12), "qwen38_tail_lora": (4, 60), "dory_coda_lora": (8, 64)}


def check_circuit(name, state):
    op = name.split(".")[0].removesuffix("_double")
    readers = [(state[key + "w"], state[key + "b"]) for key in ("v", "k")]
    chip = Chip(op, readers, state["book"], (state["gate_w"], state["gate_b"]))
    chip.load_state_dict(state, strict=True)
    values = torch.arange(WIDTH[op])
    a, b = torch.cartesian_prod(values, values).T
    result = torch.tensor([operate(op, v, k) for v, k in zip(a.tolist(), b.tolist())])
    torch.testing.assert_close(chip.alu(a, b), onehot(result, 99), atol=0, rtol=0)
    return len(a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    folder = parser.parse_args().weights
    expected = {f"tail_lora/{k}.pt" for k in ADAPTERS}
    expected.update(
        f"compiled_core_modules/{name}.w{i}.pt"
        for name in COMPILED
        for i in ([1, 2] if name.endswith("_double") else [1])
    )
    checks = {k: h for h, k in (s.split() for s in (folder / "SHA256SUMS.txt").read_text().splitlines())}
    if checks.keys() != expected:
        raise ValueError("Unexpected manifest entries")
    total = 0
    for name, digest in sorted(checks.items()):
        path = folder / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {name}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if path.stem in ADAPTERS:
            tensors = state.get("adapters", state.get("weights"))
            if (state["rank"], len(tensors)) != ADAPTERS[path.stem]:
                raise ValueError(f"Unexpected adapter format in {name}")
        else:
            total += check_circuit(path.stem, state)
    print(f"Checked {len(checks)} files and {total} operand pairs across {len(COMPILED)} tasks.")


if __name__ == "__main__":
    main()
