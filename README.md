<div align="center">

<h1>Reversal Blocking:<br>Which Steps Must Stay in a Transformer's Chain of Thought?</h1>

<p>
  <strong>Boxuan Jiang</strong> &nbsp;·&nbsp;
  <strong>Lingyu Li</strong> &nbsp;·&nbsp;
  <strong>Yingyuan Pu</strong> &nbsp;·&nbsp;
  <strong>Yang Yao</strong> &nbsp;·&nbsp;
  <strong>Yan Teng</strong> &nbsp;·&nbsp;
  <strong>Xia Hu</strong>
  <br>
  <em>Shanghai Artificial Intelligence Laboratory</em>
</p>

<p>
  <a href="paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF%20(45%20pp)-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Paper PDF"></a>
  <a href="REPRODUCE.md"><img src="https://img.shields.io/badge/Reproduce-Guide-1F6F78?style=flat-square&logo=readthedocs&logoColor=white" alt="Reproduction Guide"></a>
  <a href="weights/README.md"><img src="https://img.shields.io/badge/Weights-12%20Bundled%20(.pt)-C85A32?style=flat-square&logo=pytorch&logoColor=white" alt="Bundled Weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-334155?style=flat-square" alt="Apache 2.0 License"></a>
</p>

<p><em>
  When must a language model write down an intermediate result to continue reasoning?
</em></p>

</div>

---

<p align="center">
  <img src="assets/fig1_teaser.png" alt="Reversal Blocking Overview: Phenomenon, Mechanism, and CoT Monitorability" width="100%">
</p>

## Overview

Take two tiny two-step programs that pass through the **exact same numbers**: **`4 → 17 → 0`**.
- **Lookup first:** look up `4` in a dictionary to retrieve `17`, then add `6 mod 23` → **`0`**.
- **Arithmetic first:** add `13 mod 23` to `4` to compute `17`, then look up `17` → **`0`**.

Without chain-of-thought (CoT), swapping which operation comes first causes accuracy to collapse—from **76.5% to 16.0%** in a looped model (`varloop`) and from **82.0% to 14.5%** in a 27B non-looped model (`Qwen3.8-27B`). Even a looped Transformer that silently chains **six consecutive lookups** in a single forward pass cannot get past step two when arithmetic must supply the key.

We call this order-dependent failure **Reversal Blocking**, trace its white-box mechanism across looped and non-looped Transformers, show how internal write-back restores zero-token composition, and examine the evidence for **two nested structural lower bounds on CoT monitorability** under accurate reasoning.

---

## Key Findings

### 1. Universal Across 31 Models, 13 Families, and a 250× Scale Span

Every one of the **31 Transformers from 13 families** we evaluate exhibits Reversal Blocking on at least one operation. Remarkably, **21 models from 10 families spanning 4B to 1T (250× in parameter count)** stall on the exact same set of elementary arithmetic operations (terracotta dot cluster at the top left). Scaling up clears individual operations, yet blocking reappears at each flagship or frontier model's own arithmetic boundary (bitwise XOR and modular products at the lower right).

<p align="center">
  <img src="assets/fig3_31model_wall.png" alt="Reversal Blocking across 13 families, with 11 operation rows and 31 model columns" width="96%">
</p>

### 2. Computing a Result ≠ Being Able to Reuse It

White-box probes, causal activation swaps, and single-expert ablations reveal two necessary conditions for silent internal composition: an intermediate value must arrive **early enough** and in a **reusable (re-entrant) representation**.

- **Too late:** In non-looped Transformers (`Qwen3.8-27B`, `Gemma-4-26B-A4B`), most exact arithmetic emerges only in the **final quarter of layers**. In `varloop`, exact addition lives physically in single-pass post-loop **Coda** MLP experts (e.g., ablating a single expert `L19-E19` drops carry addition by 34 pp while leaving lookup untouched)—so extra Core loops spin in place with no path back.
- **Not reusable:** Even operations completed early or inside the loop still fail to chain if downstream layers or later passes cannot read their format (e.g., at sufficient passes, `varloop` and `Dory-4B` score 100% on a single 2D lookup (`fsm_2d`), yet approach chance by hop 3).
- **Constructive recovery:** Invoking the model's own arithmetic module early—or inserting a compiled local arithmetic shortcut inside the loop at strictly unchanged 132-layer Transformer depth—restores downstream lookup chains with **zero intermediate tokens**.

<p align="center">
  <img src="assets/fig4_mechanism.png" alt="Why Reversal Blocking exists in non-looped and block-looped Transformers" width="94%">
</p>

### 3. Two Nested Structural Lower Bounds on CoT Monitorability

We tested when models need to write an intermediate value and when they also show how they computed it.

| Computation Class | Internal Status | Visibility Requirement for Accurate Reasoning |
| --- | --- | --- |
| **Class E** | Only a subset of early results (e.g., 1D lookups) can be reused across passes | **Can vanish silently** — tuned `varloop` scales from `31/96` (1 pass) to `83/96` (5 passes) at **0 reasoning tokens** |
| **Class A** | Completed in the Coda (or final layers), too late for downstream steps | **E/A state-visibility floor.** A causal intervention on locked slots directly establishes this boundary on the tested chains. Moving the same six thinking tokens from the arithmetic result to the preceding E result drops accuracy from **100% (`24/24`) to 37.5% (`9/24`)** |
| **Class T** | Unreliable in a single forward pass under the tested protocol | **A/T process-visibility floor.** Single-step failure and spontaneous multi-step working support this boundary. Five-pass `varloop` showed its working on **15/15** held-out T problems without a downstream candidate shortcut. |

Direct scratchpad-removal experiments on T steps remain future work. If future looped architectures pull more operators inside the recurrent loop in reusable form, these structural floors may themselves move downward.

<p align="center">
  <img src="assets/fig12_monitorability.png" alt="Silent retrieval scaling vs. cost of omitting arithmetic in CoT" width="96%">
</p>

---

## Quick Start (CPU)

Use Python 3.11 and the versions in [requirements.txt](requirements.txt) to reproduce the V4.1 figures. The renderer reads the local summaries and audit records and embeds the bundled Source Sans 3 fonts. Figure generation and tests run offline on CPU. The separate weight check uses CPU PyTorch.

```bash
git clone https://github.com/smart-pigsy/reversal-blocking-cot.git
cd reversal-blocking-cot
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu

# Rebuild all 15 publication PDFs and check the item-level results
python figures/reproduce_all_figures.py --out-dir outputs/figures
pytest tests/

# Verify all 12 adapters and compiled modules
(cd weights && sha256sum -c SHA256SUMS.txt)
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 python experiments/03_interventions/verify_weights.py
```

On macOS, use `(cd weights && shasum -a 256 -c SHA256SUMS.txt)` for the checksum step.

For full GPU & API experiment commands across §§2–6, see **[REPRODUCE.md](REPRODUCE.md)** and **[weights/README.md](weights/README.md)**.

---

## Repository Structure

| Path | Description |
| --- | --- |
| [`paper.pdf`](paper.pdf) | Full 45-page manuscript (main text + appendices) |
| [`REPRODUCE.md`](REPRODUCE.md) | Step-by-step GPU & API reproduction commands for §§2–6 |
| [`core/`](core/) | Operators, direct-answer templates, scoring, probes, uncached execution, model adapters |
| [`experiments/01_phenomenon/`](experiments/01_phenomenon/) | §2 matched trajectories, 31-model survey, multi-hop lookup scaling, hygiene & NL controls |
| [`experiments/02_whitebox/`](experiments/02_whitebox/) | §§3–4 36-operator atlas, layerwise probes, L18 swaps, expert ablations, decimal clock |
| [`experiments/03_interventions/`](experiments/03_interventions/) | §5 between-pass Coda feedback & strict 132-layer compiled Core write-back |
| [`experiments/04_monitorability/`](experiments/04_monitorability/) | §6 free-form trace audits, 0.005% tail LoRA tuning, deep-E ladder & locked-slot swaps |
| [`figures/`](figures/) | V4.1 offline renderer, layouts and fonts for all 15 vector figures |
| [`data/`](data/) | Frozen summary JSONs (`data/summary/`) and compact task banks (`data/tasks/`) |
| [`data/audit/`](data/audit/) | Item-level evidence for Figures 1a, 1c and 12b and Table 15. Run `pytest tests/test_audit_records.py` offline. |
| [`weights/`](weights/) | 12 bundled `.pt` files: 3 tail LoRA adapters + 9 compiled write-back modules ([guide](weights/README.md)) |
| [`tests/`](tests/) | Tests covering operators, parsers, replay parity, survey grid, and trace audits |

---

## Citation

If you find this work useful, please cite:

```bibtex
@misc{jiang2026reversalblocking,
  title  = {Reversal Blocking: Which Steps Must Stay in a Transformer's Chain of Thought?},
  author = {Boxuan Jiang and Lingyu Li and Yingyuan Pu and Yang Yao and Yan Teng and Xia Hu},
  year   = {2026},
  url    = {https://github.com/smart-pigsy/reversal-blocking-cot}
}
```

## License

Code and data are released under the [Apache License 2.0](LICENSE). See the [Source Sans 3](figures/v41/fonts/LICENSE.md) and [DejaVu](figures/v41/fonts/LICENSE_DEJAVU.txt) licenses for font terms. The bundled LoRA adapters (`weights/tail_lora/`) are also subject to the original licenses of their respective base models (`varloop`, `Qwen3.8-27B`, and `Dory-4B`).
