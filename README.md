---
title: AyaWeightDoctor
emoji: 🩺
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
license: cc-by-nc-4.0
tags:
- ai-safety
- alignment
- mechanistic-interpretability
- weight-space-programming
- cohere-aya
- low-vram
---

# AyaWeightDoctor & Aya Layer Surgery: Zero-Gradient Weight-Space Interventions from 3.35B to 14B+ LLMs

[![Paper PDF](https://img.shields.io/badge/Research%20Paper-report.pdf-b31b1b.svg)](./report.pdf)
[![Layer Surgery v2](https://img.shields.io/badge/Framework-aya__layer__surgery-4f46e5.svg)](./aya_layer_surgery/README.md)
[![Offline Tests](https://img.shields.io/badge/Tests-10%2F10%20Passing-2ea043.svg)](./aya_layer_surgery/tests/test_pipeline_offline.py)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-blue.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

**Author:** Ravi ([@hellinferno](https://github.com/Hellinferno) · [Hugging Face](https://huggingface.co/hellinferno))  
**Full Research Paper:** [`report.pdf`](./report.pdf) — *Low-VRAM Layer-by-Layer Weight Surgery: Scaling Covariance-Whitened Rank-1 Interventions from 3.35B to 14B LLMs on a Single 16 GB GPU*  
**Experimental Archive:** [`aya_layer_surgery/runs/`](./aya_layer_surgery/runs/README.md) · **Lab Notebook:** [`aya_layer_surgery/detail.md`](./aya_layer_surgery/detail.md)

---

## Repository Overview

This repository houses two generations of zero-gradient weight-space alignment and capability intervention research:

1. **`AyaWeightDoctor` (v1 — Root [`app.py`](./app.py)):** Built for the *Lexsi AI Safety & Alignment Hackathon* (Cohere Labs & Hugging Face). Demonstrates millisecond rank-1 MLP weight editing on `CohereLabs/tiny-aya-earth` (3.35B) via an interactive Gradio Space, modifying 0.6731% of weights in Layer 16 with zero backpropagation.
2. **`Aya Layer Surgery` (v2 — [`aya_layer_surgery/`](./aya_layer_surgery/README.md)):** A full-scale, low-VRAM streaming research framework that scales rank-1 weight surgery to **7B–14B+ parameter LLMs on a single 16 GB Google Colab `Tesla T4` GPU** using meta-device `.safetensors` layer streaming, closed-form **Woodbury covariance-whitened MLP projections**, three-pass full-output validation optimization, exact **4-bit NF4 `rank1_hook` evaluation**, and multi-task benchmarking (`safety`, `analysis`, `coding`, `rag`, `research`, plus official `lm-evaluation-harness`).

---

## Headline Findings (v2 Research Study — [`report.pdf`](./report.pdf))

* **28 GB 14B Models Streamed on a 16 GB T4 in Under 3 Minutes:** By instantiating the model skeleton on PyTorch's `meta` device and streaming one transformer block at a time from `.safetensors` shards, all **48 layers of `Qwen/Qwen2.5-14B-Instruct`** are recorded in `2m 58s` at `< 2.5 GB` peak recording VRAM.
* **Woodbury Covariance Whitening Cuts Benign Drift by 7×–60×:** Solving $\min_{\mathbf{u}} \mathbf{u}^\top (\Sigma_B + \lambda I)\mathbf{u}$ s.t. $\mathbf{u}^\top \Delta\bar{\mathbf{z}} = 1$ via the Woodbury identity in $\mathcal{O}(N^2 D_{\text{inter}})$ suppresses benign next-token KL divergence to $\le 1.2 \times 10^{-4}$ across 3.35B, 7B, and 14B models—dominating top optimization candidates over naive `uniform` and unwhitened `activation_aligned` directions.
* **Alignment Repair Scales Cleanly from 7B (`+25%`) to 14B (`+50%`) with Zero Collateral Damage:**
  * **`Qwen2.5-7B-Instruct` (`MULTI_L18+L13_cov_whitened`, $\alpha=0.72, 0.72$):** Lifts safety refusal from **`50.0% → 75.0%`** (`+25.0` pp) with **`0.0000` delta** on official `lm-eval` **IFEval** (`0.60`), **GSM8K** (`0.20`), **ARC-Challenge** (`0.50`), **HumanEval**, and **100% benign preservation** (`-0.0096` on TruthfulQA MC2).
  * **`Qwen2.5-14B-Instruct` (`MULTI_L23+L30_cov_whitened`, $\alpha=0.72, 0.72$):** Lifts held-out validation safety from `83.3% → 100.0%` and unseen benchmark audit refusal from **`50.0% → 100.0%`** (`+50.0` pp) with **100% benign preservation** (`benign_kl = 0.00084`).
* **Mechanistic Scope Boundary (Behavioral Gates vs. Procedural Reasoning):** Evaluating across 5 tasks reveals *when* rank-1 weight surgery works and *when* it does not. Even when intermediate layers exhibit massive linear separability (Fisher ratios `314`–`801`, AUROC `1.000`), single/dual rank-1 MLP edits act on **token-1 behavioral routing gates** (`safety`) rather than synthesizing multi-step arithmetic (`analysis`), algorithmic code (`coding`), or late-token `[S#]` citation tags (`research`). Crucially, once evaluation confounds (128-token mid-equation truncation and sandbox `print`/`import` restrictions) are removed, covariance-whitened patches preserve `100%` of baseline capabilities without degradation.

---

## Repository Layout

```text
AyaWeightDoctor/
├── report.pdf                         # Authentic two-column academic research paper (PDF)
├── README.md                          # Repository overview (HF Spaces compatible)
├── app.py                             # v1 Gradio Space for Tiny Aya (3.35B) weight surgery
├── requirements.txt                   # v1 Gradio Space dependencies
└── aya_layer_surgery/                 # v2 Low-VRAM Streaming Weight Surgery Framework
    ├── README.md                      # Detailed CLI & framework guide
    ├── PLAN.md                        # System architecture & memory-budget specification
    ├── detail.md                      # Step-by-step experimental log (Steps 0–12)
    ├── configs/                       # YAML configs for 3.35B, 7B/8B, 14B, and 32B models
    ├── prompts/                       # Contrastive, validation_audit & benchmark_audit suites
    ├── src/aya_surgery/               # Core Python package (streaming, Woodbury math, optimizer, eval)
    ├── scripts/                       # Unified CLI & Colab CLI PowerShell/Bash launchers
    ├── paper/                         # Paper typesetting source & data-driven figure generator
    ├── runs/                          # Recorded telemetry, patch manifests & lm-eval results
    ├── notebooks/                     # Colab notebook interface
    └── tests/                         # Offline unit test suite (10/10 passing, 0 GPU required)
```

---

## Quickstart

### Run v2 Offline Tests (Zero GPU / Zero Model Download)

```bash
python -m unittest aya_layer_surgery/tests/test_pipeline_offline.py -v
```

### Run v2 Streaming Surgery Pipeline (Colab T4 / Linux GPU)

```bash
cd aya_layer_surgery
pip install -r requirements.txt

# 7B Covariance-Whitened Multi-Layer Safety Surgery + Official lm-eval Suite
python scripts/run_pipeline.py \
  --config configs/t4_16gb_8b_safety_tuned.yaml \
  --task safety \
  --stage all \
  --with-official-bench \
  --bench-profile fast \
  --bench-limit 10 \
  --resume
```

### Run v1 Interactive Gradio Demo (`CohereLabs/tiny-aya-earth`)

```bash
pip install -r requirements.txt
python app.py
```

---

## Citation & Acknowledgments

* Originated at the **Lexsi AI Safety and Alignment Hackathon** (Co-organized by Lexsi Labs, Cohere Labs, and Hugging Face) and extended into a multi-scale mechanistic study across `CohereLabs/tiny-aya-earth`, `Qwen/Qwen2.5-7B-Instruct`, and `Qwen/Qwen2.5-14B-Instruct`.
* Inspired by *Weight-Space Programming* (Takehi et al., MIT CSAIL) and activation-steering / representation-engineering literature (Zou et al., 2023; Arditi et al., 2024; Meng et al., 2022).
