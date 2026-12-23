# Full Reproduction Guide

This guide covers CPU figure/weight verification and the available GPU and API experiments for §§2–6 of **Reversal Blocking: Which Steps Must Stay in a Transformer's Chain of Thought?**.

## 1. Environment setup

Run the following commands from the repository root. We verified the V4.1 renderer and CPU tests on Linux with CPython 3.11. Use the pinned NumPy, Matplotlib, fontTools and Pillow versions for matching PDF output. The renderer uses Matplotlib’s non-interactive Agg backend and embeds the Source Sans 3 Regular, Semibold and Bold faces in [figures/v41/fonts](figures/v41/fonts/). Matplotlib supplies the DejaVu Sans fallback. No system font installation, TeX or external PDF tools are required for plotting.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Additional dependency for CPU weight verification
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
```

### Offline CPU verification (no GPU / API / weights download needed)

```bash
# Reproduce all 15 vector PDFs (main text and appendix) from the local records
python figures/reproduce_all_figures.py --out-dir outputs/figures

# Syntax check and offline tests
python -m compileall -q .
pytest tests/

# Verify all 12 bundled .pt weights (SHA-256 + exhaustive circuit checks)
(cd weights && sha256sum -c SHA256SUMS.txt)
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 python experiments/03_interventions/verify_weights.py
```

For the checksum step on macOS use `(cd weights && shasum -a 256 -c SHA256SUMS.txt)`. Use a separate CUDA environment for GPU runs.

### Figure outputs

The command writes the 15 single-page PDFs directly to the chosen directory. It checks panel alignment and page dimensions before replacing the outputs. Measurement readers in [figures/v41/measurements](figures/v41/measurements/) resolve `data/summary/` and `data/audit/` relative to the repository, independently of the working directory. They use the frozen results without loading any checkpoint or contacting a service.

To select figures by manuscript number, pass the numbers as arguments. The optional `--extras` flag adds `PNG/` (600 dpi by default), `SVG/` (editable text with embedded font subsets) and `SVG_outlined/` (glyph outlines).

```bash
python figures/reproduce_all_figures.py 1 3 12 15 --out-dir outputs/selected --extras
```

In Figure 3, rows are operations and columns are models. The 341 cells comprise 152 blocked, 119 too hard, 48 solved in both orders, 11 partial drops and 11 unmeasured cells. Slashes appear only in the final row (`abc%97`). In Figure 15c, the dashed 20% chance level applies to the two five-way forced-choice rows. The last row uses open-ended exact match. A zero denotes a measured score and `n/a` denotes an unmeasured condition.

### What can be checked offline?

Run `pytest -q tests/test_audit_records.py` to recompute the following comparisons directly from [data/audit/](data/audit/). No model download is needed.

- **Table 15 and Figure 12b.** Join the 72 programs in `e08_panel.jsonl` to the 432 outputs in `e08_locked.jsonl` by `item_id`. Each item has two policies at three, four and five passes. The audit uses the original minimal policy and the corrected reassignment run. The correction skips attempted earlier assignments while retaining eligible calculations in the later scratchpad. The released locked summary excludes the older base-model comparisons.
- **Figure 1c.** At four passes, both policies write the correct intermediate value in six recorded thinking tokens on every E–A–E item. Final accuracy is 24/24 versus 9/24. The test checks the exact text and stored token counts. Re-tokenization requires the original model tokenizer.
- **Figure 1a.** Join `e20_astra.jsonl` to `data/tasks/frontier.json` by full ID. The two orders independently sample four parity-conditioned updates and a multiplication modulo 733 (25/25 versus 1/25). Figure 3 uses a separate single-lookup survey (10/10 versus 8/30 for this model and modulus).

In the E08 summary, the minimal policy covers 144 programs. For the 72 eligible programs use the two `anti_ea` rows per pass (ID and OOD). The paired minimal count equals the reassigned count plus `left_only` minus `right_only`. In `locked.json`, `False` and `True` indicate absence and presence of a later T step, respectively. Rows are ordered by passes 3, 4, 5. A restoration attempt must begin the raw scratchpad with an assignment to `s2`. The first integer after the assignment sign matches the gold value in 18, 19 and 22 cases.

### Scope of the release

The frozen table cells are in [tables.json](data/summary/tables.json). Rerunning model inference requires the corresponding checkpoints or endpoint access.

| Evidence | Available inputs and outputs |
| --- | --- |
| §2 matched order and lookup depth | Task generators, scoring and model runners under `experiments/01_phenomenon/`. Figure 3 uses frozen survey counts. The matrix command generates fresh programs. |
| Tables 1–3, 36 operators | The atlas generator rebuilds the program panel. Tables 2–3 give frozen eight-model results in `app_model_totals` and `app_8models`. The atlas runner covers the cohorts listed in `core/engine.py`, a subset of the full comparison. |
| Tables 7–8, §5 interventions | Task bank, GPU runner, audit code and compiled weights. CPU checks cover the bundled circuits. |
| Tables 9–15, §6 adapters | Training and evaluation code for the listed model runs, bundled adapters and frozen comparisons. Table 15 also has the paired offline audit above. |
| GPQA Diamond and SimpleQA Verified | Aggregate results in §6 and the free-generation appendix of the paper. The benchmark inputs and individual completions are outside this release. The included natural trace audit covers the separate 48-program experiment. |
| Tables 22–25, language tasks | Frozen table cells and element task banks. The API commands below run the supplied element prompts. |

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

Configure direct-answer mode and disable prefix caching on any local server. The default `chat` protocol uses Chat Completions and accepts provider-specific JSON through `--extra`. A strict hit requires a correct answer, no visible reasoning and an explicit zero reasoning-token count. Positive counts flag a leak. Missing counts are recorded as `null` and tallied under `reasoning_missing` separately.

The 9-bit XOR generator preserves leading zeros in both operands and the XOR result. Lookup-first programs read a nine-bit string from a table. Lookup-last programs use a string key such as `Q_001011010` and return an integer. Demonstrations have four table entries and evaluation items have twenty. The generator draws fresh examples in this format.

The survey uses frozen row sizes as targets. Both dry runs and execution deduplicate programs within each arm, including demonstrations. The Python helper `plan(args, unique=True)` returns these same requests. Its legacy coverage mode with `unique=False` retains historical trial counts for named rows. New cube tasks reserve two distinct nonzero inputs for demonstrations and sample without replacement within each arm. This caps modulo 23 at 20 evaluation inputs and modulo 97 at 94. The CLI reports any reduction before execution.

**Original Astra protocol.** The following dry run reconstructs 50 requests from the recorded programs and two demonstrations per order. Append `--execute` to send them to a Responses API endpoint with the environment variables above.

```bash
python "$P/frontier.py" --suite e20 --protocol astra-original --model gpt-6-astra
```

This option uses the immediate-recall instructions, the original user template ending in `Answer:` plus one space, streamed Responses with low reasoning effort, a 64-token output limit and zero filler. The audit records contain parsed answers and token usage. The original HTTP bodies and response streams were not archived. See [protocol metadata](data/tasks/frontier_manifest.json).

For live Astra scoring, install `tiktoken` and cache its vocabulary before sending requests.

```bash
python -m pip install tiktoken
python -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'
```

An Astra strict hit requires a correct, completed answer and all four checks. The API must report zero reasoning tokens. Total tokens must equal input plus output tokens. The response must contain a single integer, optionally prefixed by `Answer:`. Reported output tokens may exceed the visible text length by at most five tokens, measured with `o200k_base` before stripping whitespace. Missing usage counts fail the strict check.

### §§3–4 · Localization and generality

Rebuild the two Caesar operand baselines on CPU from the repository root with `python experiments/02_whitebox/atlas/analyze.py --caesar-baselines`. Both use the same five folds and decode the predicted angle to the nearest letter. Allowing one letter of circular error gives 32/120 for linear ridge and 94/120 for RBF kernel ridge. The full probe run also fits the Core-exit linear probe to model activations.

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

**Hardware check.** The GPU runner in `experiments/03_interventions/run.py` asserts that exactly one CUDA device is visible and that its name contains `H200`. Select one H200 with `CUDA_VISIBLE_DEVICES` before running this section. CPU weight verification is independent of this requirement.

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
