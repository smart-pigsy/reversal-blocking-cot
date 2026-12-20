"""Save every physical layer visit at the colon and digit slots."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from runtime import (
    assert_backend_provenance,
    audit_generation,
    control_prompts,
    encode_row,
    file_sha256,
    pending_groups,
    run_cli,
    write_json,
)
from core.engine import assert_zero_replay_equiv
from core.probe import PRIMARY_SLOT, SLOTS, assert_full_topology_layers


def save_hidden(path, hidden):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", delete=False) as temporary:
        name = Path(temporary.name)
        try:
            np.savez(temporary, hidden=np.asarray(hidden, dtype=np.float16))
            temporary.close()
            digest = file_sha256(name)
            name.replace(path)
            return digest
        finally:
            name.unlink(missing_ok=True)


def execute(args, rows, startup, demos, origin, directory, _pair_limit):
    from e04_gpu import make_backend, verify_replay

    pending = list(pending_groups(rows, directory, origin, stage="2"))
    if not pending:
        return
    backend = make_backend(origin)
    assert_backend_provenance(backend, origin)
    audit_generation(backend, startup, demos, directory)
    replay_gate = verify_replay(backend, *control_prompts(backend, startup, demos))
    for path, group in pending:
        stacked, visits = [], None
        for i, row in enumerate(group):
            prompt = encode_row(row, demos, backend.tokenizer, backend.family, backend.context)
            logits, hidden, visits = backend.prefill(prompt.ids, capture=True, space_token=prompt.space_token)
            assert_full_topology_layers(visits, backend.family, backend.passes)
            if (
                hidden.ndim != 3
                or hidden.shape[:2] != (len(visits), len(SLOTS))
                or not np.isfinite(hidden).all()
            ):
                raise ValueError(f"{row['id']}: incomplete layer/slot captures")
            if i == 0:
                assert_zero_replay_equiv(backend.continuation_logits(prompt.ids), logits)
            stacked.append(hidden)
        digest = save_hidden(path.with_suffix(".npz"), np.stack(stacked))
        write_json(
            path,
            {
                "origin": origin,
                "ids": [r["id"] for r in group],
                "slots": SLOTS,
                "primary_slot": PRIMARY_SLOT,
                "visits": visits,
                "npz_sha256": digest,
                "storage_dtype": "float16",
                "replay": replay_gate,
            },
        )
        print(
            f"{origin['cohort']} {path.stem}: {len(group)} items × {len(visits)} visits, {replay_gate}",
            flush=True,
        )


if __name__ == "__main__":
    run_cli("2", execute)
