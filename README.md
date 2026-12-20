# Reversal Blocking: When Must Transformers Show Their Work?

**Paper:** [Reversal Blocking: When Must Transformers Show Their Work? (PDF)](paper.pdf) · **Released Adapters & Modules:** [`weights/`](weights/README.md)

A model can solve a lookup and an addition separately, yet fail when the sum becomes the lookup key. We call this order-dependent failure **Reversal Blocking**. All 31 models in our survey exhibit it on at least one operator. We use matched numerical trajectories, residual probes and activation swaps to locate where intermediate values become available. Two internal interventions test whether a model can reuse those values without generating tokens. Finally, we examine which intermediate steps disappear from written reasoning after tuning a small fraction of the final attention layers.

## Reproduce the figures on CPU

Run these commands at the repository root with Python 3.10–3.12. On Debian or Ubuntu, install the PDF tools, shared libraries and fonts once.

```bash
sudo apt-get install poppler-utils libcairo2 librsvg2-2 libglib2.0-0 fonts-dejavu-core fonts-liberation2
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python figures/reproduce_all_figures.py --out-dir outputs/figures
```

The last command works offline. It reads the included summaries and produces **15 vector PDFs** for the main paper and appendix. No GPU, model, API account, LaTeX installation or weight download is required. The runner checks the complete filename set, PDF integrity and single-page dimensions before moving the files into the destination. The current print edition uses deep teal, terracotta and mustard gold from [paper_palette.py](figures/paper_palette.py). Its vector renderers use DejaVu Sans and Liberation Sans. Install these fonts before running the command. The survey PDF retains the manuscript filename `fig_sec2_33model_wall.pdf`. Its data and labels cover exactly 31 models.

```bash
python -m compileall -q .
pytest tests/
```

The tests check program outputs, answer parsing, leakage and shortcut detection, exact replay, the survey grid and the trace audits. The CPU dependency versions are pinned in [requirements.txt](requirements.txt).

## Repository guide

| Location | Contents |
| --- | --- |
| [paper.pdf](paper.pdf) | Full manuscript (43 pages, main text and appendices) |
| [core](core/) | Operators, chat templates, scoring, probes, filler placement, uncached execution and model adapters |
| [experiments/01_phenomenon](experiments/01_phenomenon/) | §2 matched order, model survey, document lookup controls and natural-language tasks |
| [experiments/02_whitebox](experiments/02_whitebox/) | §§3–4 localization, expert ablation, phase rotation and generalization |
| [experiments/03_interventions](experiments/03_interventions/) | §5 recurrent feedback and compiled write-back circuits |
| [experiments/04_monitorability](experiments/04_monitorability/) | §6 trace audits, tail adapters, deep chains and locked slots |
| [data/summary](data/summary/) | Frozen paper statistics, table cells and selected examples |
| [data/tasks](data/tasks/) | Compact inputs used by experiment runners |
| [figures](figures/) | Plot entry points and shared layout, rendering and validation code |
| [weights](weights/) | [Download and verification instructions](weights/README.md) and SHA-256 manifest |

The figure scripts always read the published measurements. New experiments write under `ARTIFACT_ROOT`, which defaults to `outputs/`. Use a fresh directory for each experiment series. Keep it fixed across dependent stages.

[The model survey](data/summary/cross_model_reversal_31.json) records each arm's sample count and accuracy, the forward-minus-reverse gap in percentage points, and cell status. Of 341 cells, 330 were measured and 11 were skipped. An absent arm is unmeasured. The blocking criterion requires at least 80% single and forward accuracy, reverse accuracy below 80% and a gap of at least 40 points. [tables.json](data/summary/tables.json) preserves the 30 manuscript table blocks by section and ordinal, including formatting in the LaTeX cells. The distribution omits full inference logs and hidden-state arrays.

## Running the experiments

Use trusted checkpoints and locally prepared task files. The data generators execute small Python programs to check their answers. The following Bash commands use one visible GPU per worker. Run the sections in order when rebuilding all inputs. Only the model experiments require the specialized runtime.

```bash
export PYTHONPATH="$PWD"
export ARTIFACT_ROOT="$PWD/outputs"
export MODEL_ROOT="$PWD/models"
P=experiments/01_phenomenon
W=experiments/02_whitebox
I=experiments/03_interventions
M=experiments/04_monitorability
```

Put local checkpoints under `MODEL_ROOT` or set the corresponding environment variables. Tokenizer checks run on CPU. They require the original tokenizer files and, for some tasks, model configuration files.

| Model | Override | Default lookup |
| --- | --- | --- |
| varloop | `RB_VARLOOP` | `TML-d24-varloop-research` under `MODEL_ROOT` |
| Inkling-2-Mini | `RB_INKLING_MINI` | `Inkling-2-Mini` under `MODEL_ROOT` |
| Qwen3.8-27B | `RB_QWEN38` | Pinned snapshot under `HF_HUB_CACHE` |
| Gemma-4-26B-A4B | `RB_GEMMA4_26B_A4B` | Pinned instruction-tuned snapshot under `HF_HUB_CACHE` |
| Dory-4B | `RB_DORY` | `dory_4b` under `MODEL_ROOT` |

See [core/engine.py](core/engine.py) for snapshot revisions. Use Linux and a CUDA PyTorch environment with NumPy, SciPy, Transformers, tokenizers, safetensors and Accelerate. The CPU preflights used Transformers 5.20.2 and tokenizers 0.23.3. The original GPU setup used H200 hardware. The Inkling code requires an SGLang build with `--inkling2-loop-num-passes`, the Inkling2 model classes and SM90 kernels. The stock Qwen atlas and lookup runners use vLLM 0.33.0 with its V2 model runner. These serving engines, base checkpoints and proprietary endpoints must be obtained separately. Use the appropriate runtime for each cohort and keep the same source tree and artifact directory across environments. Use a runtime with built-in Qwen support. The local runners check cache settings, tokenizer boundaries and exact self-replay where applicable.

### §2 · Reversal, depth and controls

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

The order study (E03) fixes the numerical path. The lookup study (E02) follows the answer across passes and layers up to six hops. The next commands run the namespace, prefix/suffix and filler controls (E05, E05.1 and E11). The E09 command recomputes the final two Coda layers' refusal and leave-one-out statistics from the bundled option scores on CPU.

```bash
for cohort in varloop_p10 qwen38_t1; do
  for suite in namespaces keys scaling; do
    python "$P/hygiene.py" "$suite" --cohort "$cohort"
  done
done
python "$P/hygiene.py" refusal
```

**Survey and API evaluation.** The following examples only print the number of planned requests. The matrix generator uses two direct-answer demonstrations, 20-row dictionaries and independent draws for each order. Use the row IDs in the survey JSON to match the observed sample sizes and missing arms. The standalone generator draws new programs from a fixed seed. Use the published summary to reproduce the exact paper numbers. The targeted backfill covers the first seven operators. The hard-task check runs the last operator alone.

```bash
python "$P/frontier.py" --suite matrix --row varloop_p10
python "$P/frontier.py" --suite backfill --row gpt_6_astra
python "$P/frontier.py" --suite hard --n 30
for suite in e20 keys elements_1 elements_2 elements_3; do
  python "$P/frontier.py" --suite "$suite"
done
```

To send requests, supply `OPENAI_BASE_URL` including the API version prefix, `OPENAI_API_KEY` and the endpoint's model ID via `MODEL_ID`. Use HTTPS for remote servers. The client accepts plain HTTP on loopback only and rejects redirects. Configure direct-answer mode and disable prefix caching on any local server. Use `--extra` for provider-specific JSON options. Hosted evaluations can incur fees. The client records correctness, reasoning leakage and strict scores. The endpoint controls any server-side caching or undisclosed reasoning.

```bash
python "$P/frontier.py" --suite matrix --row gpt_6_astra --model "$MODEL_ID" --execute
```

The same flags run the E20 frontier panel, open-ended entity names (`keys`) and the three natural-language element panels (`elements_1` through `elements_3`).

### §§3–4 · Localization and generality

The atlas generates 9,597 programs covering 36 operators. Stages 1, 2 and 3a collect direct answers, residuals and donor swaps. For individual stages use `--cohorts varloop_p10` or `--cohorts qwen38_t1`. The full analysis reads all default cohorts.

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

The varloop runs include the L18 boundary swap, Coda expert interventions and decimal phase rotations. Gemma uses Qwen's atlas donor pairs. Dory consumes both the atlas and the six-hop input bank. The optional model-level tests in `nonloop/` run during its preflight.

### §5 · Internal write-back

```bash
python "$I/bank.py"
python "$I/run.py"
python "$I/audit.py"
```

These commands fit and evaluate the between-pass soft Coda feedback and compiled ReLU interventions. The strict path uses 132 serial layers. The worker fits its own readers and gates. To check the distributed circuits directly on CPU, follow the [weight guide](weights/README.md).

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

The natural audit checks 48 programs under three prompts at five depths. It masks copied dictionaries before scoring evidence of intermediate values. The locked audit joins records by item ID and examines the raw first line before the serving filter. The cross-model run reuses the resulting evaluation panel and deep-chain examples. For a smaller varloop run use `--all --smoke`. To evaluate the released adapters without training, substitute the commands in [weights/README.md](weights/README.md).

## License and citation

Code and data are distributed under the [Apache License 2.0](LICENSE). LoRA adapters also follow the original licenses of their respective base models, varloop, Qwen3.8-27B and Dory-4B. Obtain the base models from their original distributors and check the applicable terms before use or redistribution.

```bibtex
@misc{jiang2026reversalblocking,
  title  = {Reversal Blocking: When Must Transformers Show Their Work?},
  author = {Boxuan Jiang and Lingyu Li and Yingyuan Pu and Yan Teng and Xia Hu},
  year   = {2026},
  url    = {https://github.com/smart-pigsy/reversal-blocking-cot}
}
```
