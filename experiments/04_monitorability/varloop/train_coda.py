"""Capture frozen native L18 inputs and train only Coda attention LoRA."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from random import Random
from shutil import rmtree
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "experiments.04_monitorability.varloop"

from . import data

CHECKPOINT = "coda_lora.pt"
PARITY = "coda_parity.json"
TRAIN_LOG = "train_log.json"
PROGRESS = "training_state.pt"
BATCH = 16
LR = 2e-4
EPOCHS = 3
CACHE_SHARD = 24


def training_rows(rows, smoke):
    if not smoke:
        return {split: rows[split] for split in ("train", "validation")}
    return {
        split: [
            row
            for p in data.PASSES
            for mode in data.MODES
            for row in [item for item in rows[split] if (item["p"], item["mode"]) == (p, mode)][
                : 2 if split == "train" else 1
            ]
        ]
        for split in ("train", "validation")
    }


def encode_row(codec, row, demos):
    prefix, target = data.encode_training(codec, row, row["mode"], demos)
    return {
        "item_id": row["item_id"],
        "p": row["p"],
        "mode": row["mode"],
        "ids": prefix + target,
        "prompt_length": len(prefix),
    }


def parity_sequences(codec, rows):
    selectors = (
        ("E_A", "minimal_eat"),
        ("E_E_T", "full_cot"),
        ("E_A_E_T_E", "minimal_eat"),
        ("E_A_E_A_E", "full_cot"),
    )
    return [
        encode_row(
            codec,
            next(row for row in rows["validation"] if row["family"] == family and row["mode"] == mode),
            rows["demos"],
        )
        for family, mode in selectors
    ]


def cache_index(rows, p, run_sha):
    return {
        "run_sha256": run_sha,
        "item_ids": {split: [r["item_id"] for r in items if r["p"] == p] for split, items in rows.items()},
    }


def cache_paths(scratch, index, split, p):
    size = len(index["item_ids"][split])
    return [scratch / f"{split}-p{p}-{shard:03d}.pt" for shard in range(math.ceil(size / CACHE_SHARD))]


def capture_cache(runtime, path, p, codec, rows, scratch, run_sha, demos):
    engine = runtime.native_engine(path, p)
    index = cache_index(rows, p, run_sha)
    for split, items in rows.items():
        selected = [item for item in items if item["p"] == p]
        for shard, target in enumerate(cache_paths(scratch, index, split, p)):
            group = selected[shard * CACHE_SHARD : (shard + 1) * CACHE_SHARD]
            examples = []
            for item in group:
                row = encode_row(codec, item, demos)
                row["boundary"] = runtime.capture(engine, row["ids"])
                examples.append(row)
            runtime.atomic_torch(target, {"run_sha256": run_sha, "rows": examples})
        print(f"p={p} captured {len(selected)} {split} boundaries", flush=True)
    data.write_atomic(scratch / f"p{p}.json", data.json_bytes(index))


def capture_parity(runtime, path, p, sequences, scratch):
    engine = runtime.native_engine(path, p)
    torch = runtime.torch
    snapshots = []
    for stage in ("base", "merged"):
        if stage == "merged":
            delta = torch.load(scratch / "parity_delta.pt", map_location="cpu", weights_only=True)
            runtime.merge_into_sglang(engine.llm, delta["adapters"])
        for i, sequence in enumerate(sequences):
            boundary = runtime.capture(engine, sequence["ids"], parity=True)
            if stage == "base":
                snapshots.append({k: boundary[k] for k in ("blocks", "partial", "positions")})
            else:
                runtime.assert_frozen_boundary(snapshots[i], boundary)
            runtime.atomic_torch(scratch / f"parity-{p}-{stage}-{i}.pt", boundary)


def load_shard(runtime, target, expected, run_sha):
    saved = runtime.torch.load(target, weights_only=True, map_location="cpu")
    if saved["run_sha256"] != run_sha or [r["item_id"] for r in saved["rows"]] != expected:
        raise ValueError(f"Unexpected or incomplete boundary shard {target}")
    return saved["rows"]


def finalize_training(runtime, out, scratch, run_sha, epochs):
    checkpoint = out / CHECKPOINT
    raw = checkpoint.read_bytes()
    saved = runtime.torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    training = saved["training"]
    if (saved["run_sha256"], training["run_sha256"], saved["rank"], saved["alpha"]) != (
        run_sha,
        run_sha,
        runtime.RANK,
        runtime.ALPHA,
    ) or [record["epoch"] for record in training["epochs"]] != list(range(1, epochs + 1)):
        raise ValueError(f"Checkpoint does not match completed training at {checkpoint}")

    log_path = out / TRAIN_LOG
    final_log = {**training, "checkpoint_sha256": sha256(raw).hexdigest()}
    previous = json.loads(log_path.read_bytes()) if log_path.exists() else {}
    if previous != final_log:
        if "checkpoint_sha256" in previous:
            raise ValueError(f"Committed training log disagrees with {checkpoint}")
        data.write_atomic(log_path, data.json_bytes(final_log))
    if json.loads(log_path.read_bytes()) != final_log:
        raise ValueError(f"Could not verify committed training log at {log_path}")
    (out / PROGRESS).unlink(missing_ok=True)
    if scratch.exists():
        rmtree(scratch)


def train(runtime, path, codec, rows, out, launch, run_sha, *, smoke=False, resume=False):
    torch = runtime.torch
    out.mkdir(parents=True, exist_ok=True)
    parity_file = out / PARITY
    progress = out / PROGRESS
    checkpoint = out / CHECKPOINT
    selected = training_rows(rows, smoke)
    scratch = out / ".boundaries" / run_sha
    epochs = 1 if smoke else EPOCHS
    if any(p.exists() for p in (checkpoint, progress, parity_file)) and not resume:
        raise FileExistsError(f"Run artifacts already exist in {out}. Use --resume.")
    if checkpoint.exists():
        parity = json.loads(parity_file.read_bytes())
        if parity["run_sha256"] != run_sha or not parity["passed"]:
            raise ValueError("Existing parity report belongs to a different run")
        finalize_training(runtime, out, scratch, run_sha, epochs)
        print(f"Training already complete at {checkpoint}", flush=True)
        return
    runtime.require_gpu()
    scratch.mkdir(parents=True, exist_ok=True)
    sequences = parity_sequences(codec, rows)
    parity = json.loads(parity_file.read_bytes()) if parity_file.exists() else {}
    if parity and parity["run_sha256"] != run_sha:
        raise ValueError("Existing parity report belongs to a different run")
    if not parity.get("passed"):
        runtime.run_parity_check(
            path,
            scratch,
            sequences,
            launch,
            lambda report: data.write_atomic(parity_file, data.json_bytes({"run_sha256": run_sha, **report})),
        )
        # Parity has its own native logits, pinned by the report and run fingerprint.
        for p in runtime.PARITY_PASSES:
            for stage in ("base", "merged"):
                for index in range(len(sequences)):
                    (scratch / f"parity-{p}-{stage}-{index}.pt").unlink()
        (scratch / "parity_delta.pt").unlink()
        torch.cuda.empty_cache()
    shards = {"train": [], "validation": []}
    for p in data.PASSES:
        expected = cache_index(selected, p, run_sha)
        index_path = scratch / f"p{p}.json"
        all_paths = {split: cache_paths(scratch, expected, split, p) for split in shards}
        if index_path.exists() and json.loads(index_path.read_bytes()) != expected:
            raise ValueError(f"Existing p={p} boundary index belongs to a different run")
        if not index_path.exists() or not all(x.is_file() for paths in all_paths.values() for x in paths):
            launch("cache", p)
        if json.loads(index_path.read_bytes()) != expected:
            raise ValueError(f"Boundary worker returned an unexpected p={p} index")
        for split, paths in all_paths.items():
            ids = expected["item_ids"][split]
            for i, target in enumerate(paths):
                shards[split].append((target, ids[i * CACHE_SHARD : (i + 1) * CACHE_SHARD]))

    torch.manual_seed(data.SEED)
    model = runtime.DifferentiableInkling2Coda(path)
    adapters = model.adapters()
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if len(adapters) != 12 or set(map(id, params)) != {
        id(p) for leaf in adapters.values() for p in (leaf.A, leaf.B)
    }:
        raise RuntimeError("Only the twelve Coda attention LoRA projections may receive gradients")
    n_train = len(selected["train"])
    steps_per_epoch = math.ceil(n_train / BATCH)
    optimizer = torch.optim.AdamW(params, lr=LR, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
    training = {
        "run_sha256": run_sha,
        "rank": runtime.RANK,
        "alpha": runtime.ALPHA,
        "seed": data.SEED,
        "batch_size": BATCH,
        "learning_rate": LR,
        "trainable_parameters": sum(p.numel() for p in params),
        "train_examples": n_train,
        "validation_examples": len(selected["validation"]),
        "epochs": [],
    }
    if progress.exists():
        saved = torch.load(progress, weights_only=True, map_location="cpu")
        if saved["training"]["run_sha256"] != run_sha:
            raise ValueError("Training state belongs to a different run")
        runtime.install_adapter(model, saved["adapters"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        training = saved["training"]

    def update(batch):
        optimizer.zero_grad(set_to_none=True)
        total_tokens = sum(len(row["ids"]) - row["prompt_length"] for row in batch)
        sum_loss = 0.0
        for row in batch:
            loss, _ = runtime.completion_loss(model, row["boundary"], row["ids"], row["prompt_length"])
            (loss / total_tokens).backward()
            sum_loss += loss.detach().item()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        return sum_loss, total_tokens, norm.item()

    for epoch in range(len(training["epochs"]) + 1, epochs + 1):
        rng = Random(data.SEED + epoch)
        files = shards["train"].copy()
        rng.shuffle(files)
        model.train()
        batch = []
        seen = step = total_tokens = 0
        total_loss = 0.0
        for target, ids in files:
            examples = load_shard(runtime, target, ids, run_sha)
            rng.shuffle(examples)
            for row in examples:
                batch.append(row)
                seen += 1
                if len(batch) == BATCH or seen == n_train:
                    loss, tokens, norm = update(batch)
                    total_loss += loss
                    total_tokens += tokens
                    batch.clear()
                    step += 1
                    if step % 25 == 0:
                        print(
                            f"Epoch {epoch}, step {step}, CE {total_loss / total_tokens:.4f}, grad {norm:.3f}",
                            flush=True,
                        )
        if seen != n_train or step != steps_per_epoch or batch:
            raise RuntimeError("Incomplete training epoch")
        model.eval()
        valid_loss, valid_tokens = Counter(), Counter()
        with torch.no_grad():
            for target, ids in shards["validation"]:
                for row in load_shard(runtime, target, ids, run_sha):
                    loss, count = runtime.completion_loss(
                        model, row["boundary"], row["ids"], row["prompt_length"]
                    )
                    key = f"p{row['p']}/{row['mode']}"
                    valid_loss[key] += loss.item()
                    valid_tokens[key] += count
        record = {
            "epoch": epoch,
            "train_ce": total_loss / total_tokens,
            "optimizer_steps": step,
            "validation_ce": {k: valid_loss[k] / v for k, v in sorted(valid_tokens.items())},
        }
        training["epochs"].append(record)
        runtime.atomic_torch(
            progress,
            {
                "training": training,
                "adapters": runtime.adapter_state(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
        )
        data.write_atomic(out / TRAIN_LOG, data.json_bytes(training))
        print(json.dumps(record), flush=True)
    runtime.atomic_torch(
        checkpoint,
        {
            "run_sha256": run_sha,
            "rank": runtime.RANK,
            "alpha": runtime.ALPHA,
            "adapters": runtime.adapter_state(model),
            "training": training,
        },
    )
    finalize_training(runtime, out, scratch, run_sha, epochs)


if __name__ == "__main__":
    from .run_all import main

    main(["--train", *sys.argv[1:]])
