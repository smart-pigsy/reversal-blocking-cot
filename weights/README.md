# Released weights

All 12 released `.pt` weight files (3 tail LoRA adapters and 9 compiled write-back modules, ~48 MB total; no base model weights) are bundled directly under `weights/`.

From the repository root, verify the checksums and test all circuits on CPU:

```bash
(cd weights && sha256sum -c SHA256SUMS.txt)
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 python experiments/03_interventions/verify_weights.py
```

The last command requires CPU PyTorch (tested with 2.7.0). It checks hashes, loads tensors with `weights_only=True`, verifies adapter formats, restores all nine circuit state dictionaries and exhaustively tests the arithmetic for each operand pair.

## Tail adapters

| File under `tail_lora/` | Base | Rank | Trainable share |
| --- | --- | --- | --- |
| `varloop_coda_lora.pt` | varloop | 16 | 0.0047% |
| `qwen38_tail_lora.pt` | Qwen3.8-27B | 4 | 0.0051% |
| `dory_coda_lora.pt` | Dory-4B | 8 | 0.033% |

These are project-specific PyTorch dictionaries. The varloop loader reads `adapters` and the other two loaders read `weights`. Use the original base checkpoints and tokenizers. Each adapter is also subject to its base model's original license. Confirm the terms for use and redistribution with the respective distributor.

For evaluation with these adapters, run the shell setup in section 2 of [REPRODUCE.md](../REPRODUCE.md) from the repository root. Keep the same shell so that `M`, `ARTIFACT_ROOT`, `PYTHONPATH` and `MODEL_ROOT` stay set. Use a fresh artifact directory. The commands below replace the training steps in §6.

```bash
V="$ARTIFACT_ROOT/results/E08_minimal_cot_slot_eval/full"
C="$ARTIFACT_ROOT/04_monitorability/cross"
python "$M/varloop/run_all.py" --prepare
mkdir -p "$V" "$C"
cp weights/tail_lora/varloop_coda_lora.pt "$V/coda_lora.pt"
python "$M/varloop/run_all.py" --eval-free --eval-locked
python "$M/varloop/audit_locked.py"
python "$M/varloop/deep_e_ladder/run_deep_e.py" --run
python "$M/cross/preflight.py"
cp weights/tail_lora/{qwen38_tail_lora,dory_coda_lora}.pt "$C/"
for model in qwen38 dory; do python "$M/cross/worker.py" "$model"; done
python "$M/cross/route_a_check.py"
for model in qwen38 dory; do python "$M/cross/route_a.py" "$model"; done
python "$M/cross/route_a_report.py"
```

## Compiled write-back modules

`compiled_core_modules/` contains one state dictionary per write site. The five single-write tasks are addition with carry, four-bit XOR, addition modulo 7, addition modulo 23 and multiplication modulo 23. The two double-write tasks are addition with carry and addition modulo 23. Their files end in `.w1.pt` and `.w2.pt` in execution order. Each state dictionary includes the operand readers, gate, arithmetic buffers and write-back codebook. See [chip.py](../experiments/03_interventions/chip.py) for the module definition.
