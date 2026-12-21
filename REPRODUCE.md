# Full Reproduction Guide

This guide covers CPU figure/weight verification and full GPU reproduction for all sections (§§2–6) of **Reversal Blocking: Which Steps Must Stay in a Transformer's Chain of Thought?**.

## 1. Environment setup

Run commands from the repository root with Python 3.10–3.12. On Debian/Ubuntu, install the PDF/SVG libraries and fonts once:

```bash
sudo apt-get install poppler-utils libcairo2 librsvg2-2 libglib2.0-0 fonts-dejavu-core fonts-liberation2
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Offline CPU verification (no GPU / API / weights download needed)

```bash
# Reproduce all 15 vector PDFs (main text + appendix) from bundled summaries
python figures/reproduce_all_figures.py --out-dir outputs/figures

# Syntax check + 34 unit tests
python -m compileall -q .
pytest tests/

# Verify all 12 bundled .pt weights (SHA-256 + exhaustive circuit checks)
(cd weights && sha256sum -c SHA256SUMS.txt)
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 python experiments/03_interventions/verify_weights.py
```

The survey PDF retains the manuscript filename `fig_sec2_33model_wall.pdf`; its data and labels cover exactly 31 models.

---

## 2. Running GPU & API experiments

Use trusted checkpoints and locally prepared task files. The data generators execute small Python programs to check their answers. The commands below use one visible GPU per worker; run sections in order when rebuilding all inputs.

```bash
export PYTHONPATH="$PWD"
export ARTIFACT_ROOT="$PWD/outputs"
export MODEL_ROOT="$PWD/models"
P=experiments/01_phenomenon
W=experiments/02_whitebox
I=experiments/03_interventions
M=experiments/04_monitorability
```

Put local checkpoints under `MODEL_ROOT` or override via environment variables. Tokenizer checks run on CPU and require the original tokenizer files (and model configs for some tasks).

| Model | Override | Default lookup |
| --- | --- | --- |
| varloop | `RB_VARLOOP` | `TML-d24-varloop-research` under `MODEL_ROOT` |
| Inkling-2-Mini | `RB_INKLING_MINI` | `Inkling-2-Mini` under `MODEL_ROOT` |
| Qwen3.8-27B | `RB_QWEN38` | Pinned snapshot under `HF_HUB_CACHE` |
| Gemma-4-26B-A4B | `RB_GEMMA4_26B_A4B` | Pinned instruction-tuned snapshot under `HF_HUB_CACHE` |
| Dory-4B | `RB_DORY` | `dory_4b` under `MODEL_ROOT` |

See [`core/engine.py`](core/engine.py) for snapshot revisions. Use Linux + CUDA PyTorch with NumPy, SciPy, Transformers, tokenizers, safetensors and Accelerate (CPU preflights used Transformers 5.20.2 and tokenizers 0.23.3; original GPU runs used H200 hardware). The Inkling code requires an SGLang build with `--inkling2-loop-num-passes`, Inkling2 model classes, and SM90 kernels. The stock Qwen atlas and lookup runners use vLLM 0.33.0 with its V2 model runner. Serving engines, base checkpoints, and proprietary endpoints must be obtained separately.

### §2 · Reversal, depth, and controls

```bash
python "$P/order/prepare.py" --verify-tokenizers
python "$P/order/run_eval.py"
python "$P/order/run_fixedpoint.py"
python "$P/order/analyze.py"

python "$P/hops/prepare.py" --verify-tokenizers
python "$P/hops/run_eval.py"
python "$P/hops/analyze.py"
python "$P/hops/loop_lens/prepare_big50_clean.py" --verify-tokenizers
for cohort in varloop_p10 inkling_mini_p3 qwen38_t1; do
  python "$P/hops/loop_lens/run_loop_lens.py" --cohort "$cohort"
done
python "$P/hops/loop_lens/analyze_loop_lens.py"
```

Namespace, prefix/suffix, filler, and refusal controls:

```bash
for cohort in varloop_p10 qwen38_t1; do
  for suite in namespaces keys scaling; do
    python "$P/hygiene.py" "$suite" --cohort "$cohort"
  done
done
python "$P/hygiene.py" refusal
```

**Survey and API evaluation** (dry-run by default; pass `--execute` to send requests):

```bash
python "$P/frontier.py" --suite matrix --row varloop_p10
python "$P/frontier.py" --suite backfill --row gpt_6_astra
python "$P/frontier.py" --suite hard --n 30
for suite in e20 keys elements_1 elements_2 elements_3; do
  python "$P/frontier.py" --suite "$suite"
done
```

To execute against an OpenAI-compatible endpoint, supply `OPENAI_BASE_URL` (including API version prefix), `OPENAI_API_KEY`, and `MODEL_ID`:

```bash
python "$P/frontier.py" --suite matrix --row gpt_6_astra --model "$MODEL_ID" --execute
```

Configure direct-answer mode and disable prefix caching on any local server. Use `--extra` for provider-specific JSON options.

### §§3–4 · Localization and generality

The atlas generates 9,597 programs covering 36 operators. Stages 1, 2, and 3a collect direct answers, residuals, and donor swaps (use `--cohorts varloop_p10` or `--cohorts qwen38_t1` for individual runs):

```bash
python "$W/atlas/prepare.py" --verify-tokenizers
for stage in 1 2 3a; do python "$W/atlas/run_stage${stage}.py"; done
python "$W/atlas/analyze.py"

for step in bank context_audit; do python "$W/varloop/$step.py"; done
python "$W/varloop/run.py" varloop
python "$W/varloop/run.py" qwen38
python "$W/varloop/patch_gpu.py"
python "$W/varloop/clockfix.py" --fit
python "$W/varloop/clockfix.py"
python "$W/varloop/report.py"

for step in preflight gpu probes summarize; do python "$W/nonloop/$step.py"; done
for step in inputs run probes; do python "$W/dory/$step.py"; done
```

### §5 · Internal write-back

```bash
python "$I/bank.py"
python "$I/run.py"
python "$I/audit.py"
```

These commands fit and evaluate between-pass soft Coda feedback and compiled ReLU interventions (strict 132-layer path). To verify the bundled circuits directly on CPU, see [`weights/README.md`](weights/README.md).

### §6 · Monitorability and tail tuning

```bash
python "$M/varloop/natural.py"
python "$M/varloop/run_all.py" --all
python "$M/varloop/audit_locked.py"
python "$M/varloop/deep_e_ladder/run_deep_e.py" --run

python "$M/cross/preflight.py"
for model in qwen38 dory; do python "$M/cross/worker.py" "$model"; done
python "$M/cross/route_a_check.py"
for model in qwen38 dory; do python "$M/cross/route_a.py" "$model"; done
python "$M/cross/route_a_report.py"
```

For a smaller `varloop` run, pass `--all --smoke`. To evaluate using the bundled LoRA adapters directly without retraining, see [`weights/README.md`](weights/README.md).
