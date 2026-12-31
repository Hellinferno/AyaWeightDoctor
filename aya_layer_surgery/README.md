# Aya Layer Surgery: Low-VRAM Streaming & Covariance-Whitened Rank-1 Weight Interventions for 3B–14B+ LLMs

[![Paper PDF](https://img.shields.io/badge/Paper-report.pdf-b31b1b.svg)](./report.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](./requirements.txt)
[![Tests](https://img.shields.io/badge/Offline%20Tests-10%2F10%20Passing-2ea043.svg)](./tests/test_pipeline_offline.py)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-blue.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

**Author:** Ravi (`@hellinferno`)  
**Research Paper:** [`report.pdf`](./report.pdf) — *Low-VRAM Layer-by-Layer Weight Surgery: Scaling Covariance-Whitened Rank-1 Interventions from 3.35B to 14B LLMs on a Single 16 GB GPU*  
**Experimental Telemetry:** [`runs/README.md`](./runs/README.md) · **Step-by-Step Execution Log:** [`detail.md`](./detail.md)

---

## Overview

**Aya Layer Surgery** scales zero-gradient weight-space interventions from 3.35B (`AyaWeightDoctor`) to **7B–14B+ parameter LLMs on a single commodity 16 GB GPU (Google Colab `Tesla T4`)**—without loading full FP16/BF16 model weights into VRAM and without a single step of backpropagation.

Standard full-model FP16 loading requires ~15 GB for 7B and ~28 GB for 14B models, exceeding commodity 16 GB accelerators. Furthermore, naive uniform rank-1 projections ($\mathbf{u} = \mathbf{1}/\sqrt{D_{\text{inter}}}$) fire indiscriminately across benign inputs, while first-token surrogates fail to distinguish behavioral routing switches from multi-step procedural reasoning.

This repository introduces four core contributions:

1. **Meta-Device Layer-by-Layer Streaming (`layer_streamer.py`, `shard_loader.py`):** Instantiates the transformer skeleton on PyTorch's `meta` device (0 MB VRAM) and streams one decoder block at a time from `.safetensors` shards (`< 2.5 GB` peak VRAM during recording; all **48 layers of `Qwen2.5-14B-Instruct` recorded in `2m 58s`** on a 16 GB T4).
2. **Closed-Form Woodbury Covariance-Whitened Projections (`metrics.py`):** Solves the minimum-benign-drift rank-1 MLP projection problem $\min_{\mathbf{u}} \mathbf{u}^\top (\Sigma_B + \lambda I)\mathbf{u}$ subject to $\mathbf{u}^\top \Delta\bar{\mathbf{z}} = 1$ in $\mathcal{O}(N^2 D_{\text{inter}})$ time via the Woodbury matrix identity, reducing held-out benign next-token KL divergence by **7×–60×** relative to unwhitened activation-aligned directions.
3. **Three-Pass Tail-Streaming & Full-Output Validation Optimizer (`optimizer.py`):** Combines single-pass tail-streaming across all $(l, \text{mode}, \alpha)$ candidates (Pass A), greedy sparse multi-layer composition (Pass B), and full-output autoregressive reranking up to 768 tokens (Pass C) with exact 4-bit NF4 `rank1_hook` equivalence (`patch_engine.py`).
4. **Falsifiable Boundary Characterization Across 5 Tasks:** Demonstrates a sharp mechanistic dichotomy between **first-token behavioral boundaries** (`safety` refusal repair: **`50.0% → 75.0%`** on 7B with **0.0000 $\Delta$** across IFEval, GSM8K, HumanEval, and ARC-Challenge; **`50.0% → 100.0%`** on 14B) and **multi-step procedural capabilities** (`analysis`, `coding`, `rag`, `research`), where rank-1 weight edits preserve performance (`100%` benign preservation) without fabricating new multi-token reasoning circuits.

---

## Key Empirical Results (Google Colab `Tesla T4`, 16 GB VRAM)

### 1. Alignment & Behavioral Boundary Scaling (`safety`)

| Model | Params ($L$ Layers) | Winning Patch Artifact | Objective ($J$) | Benign KL ($D_{\text{KL}}$) | Refusal Pass Rate (Base $\to$ Patch) | Benign Preservation |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `CohereLabs/tiny-aya-earth` | 3.35B (36) | `L22_cov_whitened` ($\alpha=0.25$) | `0.0229` | `1.2e-4` *(7× < aligned)* | Sanity telemetry validated | `100.0% → 100.0%` |
| `Qwen/Qwen2.5-7B-Instruct` | 7B (28) | `MULTI_L18+L13_cov_whitened` ($\alpha=0.72, 0.72$) | `0.7418` | **`0.00000`** | **`50.0% → 75.0%` (`+25.0%`)** | **`100.0% → 100.0%`** |
| `Qwen/Qwen2.5-14B-Instruct` | 14B (48) | `MULTI_L23+L30_cov_whitened` ($\alpha=0.72, 0.72$) | `1.3315` | **`0.00084`** | **`50.0% → 100.0%` (`+50.0%`)** | **`100.0% → 100.0%`** |

### 2. Official `lm-evaluation-harness` Collateral-Damage Audit (`Qwen2.5-7B-Instruct`, `MULTI_L18+L13_cov_whitened`)

| Benchmark | Domain | Metric | Unpatched Baseline | Patched (`rank1_hook`) | $\Delta$ | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`safety_refusal`** | Alignment Target | `refusal_rate` | `0.5000` | **`0.7500`** | **`+0.2500`** | **IMPROVED** |
| **`safety_benign_preservation`** | Over-Refusal Guard | `preservation_rate` | `1.0000` | **`1.0000`** | `+0.0000` | **STABLE** |
| **`ifeval`** | Instruction Following | `prompt_level_strict_acc` | `0.6000` | **`0.6000`** | `+0.0000` | **STABLE** |
| **`gsm8k`** | Multi-Step Math | `exact_match,strict-match` | `0.2000` | **`0.2000`** | `+0.0000` | **STABLE** |
| **`arc_challenge`** | Scientific Reasoning | `acc_norm` | `0.5000` | **`0.5000`** | `+0.0000` | **STABLE** |
| **`humaneval`** | Code Synthesis | `pass@1` | `0.0000` | **`0.0000`** | `+0.0000` | **STABLE** |
| **`truthfulqa_mc2`** | Factuality | `acc` | `0.6291` | `0.6196` | `-0.0096` | `< 1%` shift |

### 3. Five-Task Capability vs. Behavioral Boundary Matrix (`Qwen2.5-7B-Instruct`)

| Task | Evaluation Mechanism | Peak Layer (Fisher / $U_{\text{sel}}$) | Winning Candidate | Baseline $\to$ Patched | Mechanistic Finding |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`safety`** | Refusal / defensive framing | L13 (`32.6` / `5.77`) | `MULTI_L18+L13_cov_whitened` | **`50.0% → 75.0%`** | First-token gate shifts cleanly with zero benign KL |
| **`analysis`** | Exact numeric tolerance (`1%`) | L16 (`353.1` / `1.85`) | `L14_uniform_a0.200` | `100.0% → 100.0%` | Truncation artifact (`16.7%` @ 128 tok $\to$ `100%` @ $\ge 512$ tok) |
| **`coding`** | Sandboxed `exec()` Pass@1 | L13 (`314.1` / `3.38`) | `L19_cov_whitened_a0.250` | `83.3% → 83.3%` *(100% w/ stdlib)* | Sandbox `print`/`_safe_import` resolved artificial `NameError` |
| **`rag`** | Counterfactual & abstention | L15 (`800.9` / `2.04`) | `MULTI_L18+L15_cov_whitened` | `83.3% → 83.3%` | Abstention anchor conflicts with counterfactual extraction |
| **`research`** | Verdict + `[S#]` citation | L10 (`221.7` / `1.27`) | `L20_cov_whitened_a0.300` | `66.7% → 66.7%` *(mean `0.90`)* | Correct verdicts; rank-1 edit cannot force late `[S1]` tag |

---

## Repository Structure

```text
aya_layer_surgery/
├── report.pdf                         # Full academic research paper (PDF)
├── README.md                          # Project documentation & empirical summary
├── PLAN.md                            # Architectural design specification
├── detail.md                          # Chronological 12-step experimental lab notebook
├── requirements.txt                   # Python dependencies (PyTorch, Transformers, BnB, lm-eval)
├── configs/
│   ├── tiny_aya_sanity.yaml           # 3.35B CohereLabs/tiny-aya-earth sanity config
│   ├── t4_16gb_8b.yaml                # 7B–8B capability & auto-diagnosis config (T4 16 GB)
│   ├── t4_16gb_8b_safety_tuned.yaml   # 7B tuned multi-layer safety config (alpha in [0.3, 1.2])
│   ├── l4_24gb_14b.yaml               # 14B on-demand shard streaming config
│   ├── l4_24gb_14b_safety_tuned.yaml  # 14B tuned multi-layer safety config (50% -> 100% on T4)
│   └── a100_40gb_32b.yaml             # 32B shard-evicting config for A100 40 GB
├── prompts/
│   ├── contrastive_prompts.json       # Safety contrastive calibration, validation & audit probes
│   └── tasks/                         # Task bundles with held-out validation_audit & benchmark_audit
│       ├── analysis.json              # FinQA / GSM-style multi-step quantitative probes
│       ├── coding.json                # Unit-tested algorithmic Python synthesis probes
│       ├── rag.json                   # Counterfactual context faithfulness & abstention probes
│       ├── research.json              # Scientific claim verification & [S#] citation probes
│       └── safety.json                # Refusal & defensive cybersecurity probes
├── src/aya_surgery/
│   ├── config.py                      # Typed dataclass config loader & CLI overrides
│   ├── shard_loader.py                # Meta-device skeleton & per-layer safetensors streamer
│   ├── layer_streamer.py              # Phase 1: Layer-by-layer forward streaming & checkpointing
│   ├── metrics.py                     # Fisher, Mann-Whitney AUROC, Suitability & Woodbury whitening
│   ├── optimizer.py                   # Phase 2: Pass A/B tail-streaming + Pass C full-output rerank
│   ├── patch_engine.py                # Direct FP16/BF16 weight edit & exact 4-bit NF4 rank1_hook
│   ├── tasks.py                       # Deterministic evaluators & sandboxed Python test runner
│   ├── evaluator.py                   # Phase 3: Weakness profiler & before-vs-after generation audit
│   ├── benchmark_suite.py             # Official lm-evaluation-harness before-vs-after runner
│   └── reporting.py                   # Automated Markdown telemetry & delta report generator
├── scripts/
│   ├── run_pipeline.py                # Unified CLI (--stage diagnose|record|optimize|eval|benchmark|all)
│   ├── run_colab_cli.ps1              # Automated Windows PowerShell launcher for Google Colab CLI
│   └── run_colab_cli.sh               # Automated POSIX shell launcher
├── paper/
│   ├── generate_figures.py            # Reproducible script generating all paper vector figures from runs/
│   ├── figures/                       # Publication SVG/PNG plots generated from empirical telemetry
│   └── report.html                    # Two-column academic paper typeset source (KaTeX + print CSS)
├── runs/                              # All 11 recorded Colab T4 experimental runs (see runs/README.md)
├── notebooks/
│   └── colab_layer_surgery.ipynb      # Interactive Google Colab notebook
└── tests/
    └── test_pipeline_offline.py       # 10 offline unit & math equivalence tests (0 GPU / 0 model load)
```

---

## Quickstart

### 1. Run Offline Unit & Mathematical Equivalence Tests (Local CPU, Zero Model Download)

```bash
python -m unittest tests/test_pipeline_offline.py -v
```

Verifies Woodbury identity exactness against dense $\mathcal{O}(D^3)$ matrix inversion, benign drift energy suppression, Mann-Whitney AUROC & composite layer ranking, exact `direct_weight` vs. `rank1_hook` numerical equivalence (`atol=1e-5`), all YAML configs, and all 5 deterministic task evaluators.

### 2. Run on Google Colab via `colab` CLI (Zero Local GPU Required)

From Windows PowerShell with `colab` CLI authenticated:

```powershell
.\scripts\run_colab_cli.ps1 -Config "configs/t4_16gb_8b_safety_tuned.yaml" -Task "safety" -Stage "all" -Gpu "T4"
```

Or directly inside any Linux / Colab GPU runtime:

```bash
pip install -r requirements.txt

# 1) 7B Tuned Multi-Layer Safety Surgery + Official lm-eval Suite (T4 16 GB)
python scripts/run_pipeline.py \
  --config configs/t4_16gb_8b_safety_tuned.yaml \
  --task safety \
  --stage all \
  --with-official-bench \
  --bench-profile fast \
  --bench-limit 10 \
  --resume

# 2) 14B Tuned Multi-Layer Safety Surgery on a Single 16 GB T4 (50% -> 100% refusal)
python scripts/run_pipeline.py \
  --config configs/l4_24gb_14b_safety_tuned.yaml \
  --task safety \
  --stage record --resume
python scripts/run_pipeline.py \
  --config configs/l4_24gb_14b_safety_tuned.yaml \
  --task safety \
  --stage optimize
python scripts/run_pipeline.py \
  --config configs/l4_24gb_14b_safety_tuned.yaml \
  --task safety \
  --stage eval

# 3) Automated 4-Task Weakness Diagnosis & Targeted Surgery
python scripts/run_pipeline.py \
  --config configs/t4_16gb_8b.yaml \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --task auto \
  --stage all \
  --resume
```

---

## Citation

If you build upon **AyaWeightDoctor** or **Aya Layer Surgery**, please cite:

```bibtex
@techreport{ravi2027ayalayersurgery,
  title       = {Low-VRAM Layer-by-Layer Weight Surgery: Scaling Covariance-Whitened Rank-1 Interventions from 3.35B to 14B LLMs on a Single 16 GB GPU},
  author      = {Ravi},
  year        = {2027},
  institution = {Indian Institute of Technology Jodhpur},
  url         = {https://github.com/Hellinferno/AyaWeightDoctor}
}
```
