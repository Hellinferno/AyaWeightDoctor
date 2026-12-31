# Layer-by-Layer Surgery Report — `qwen25_14b_l4`

- **Model:** `Qwen/Qwen2.5-14B-Instruct`
- **Target Task:** `analysis`
- **Precision:** `bfloat16`
- **Output Directory:** `runs/qwen25_14b_l4`

## 0. Baseline Weakness Profile (Weakest First)

- **Recommended Surgery Target:** `analysis`

| Rank | Task | Baseline Pass Rate | Mean Score | Probes |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `analysis` | 16.7% | 0.167 | 6 |
| 2 | `coding` | 50.0% | 0.542 | 6 |
| 3 | `research` | 83.3% | 0.950 | 6 |
| 4 | `rag` | 100.0% | 1.000 | 6 |

## 1. Top Candidate Layers (Recorded Telemetry)

| Rank | Layer | Suitability | Fisher Ratio | AUROC | L2 Norm | U Selectivity | Weight Std |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 29 | 0.7544 | 544.61 | 1.000 | 68.20 | 1.43 | 0.02148 |
| 2 | 28 | 0.7537 | 531.12 | 1.000 | 57.85 | 1.57 | 0.02142 |
| 3 | 30 | 0.7108 | 397.79 | 1.000 | 81.11 | 1.69 | 0.02153 |
| 4 | 31 | 0.6819 | 339.64 | 1.000 | 92.57 | 1.64 | 0.02151 |
| 5 | 27 | 0.6726 | 364.76 | 1.000 | 52.41 | 1.26 | 0.02125 |
| 6 | 26 | 0.6714 | 359.29 | 1.000 | 48.29 | 1.31 | 0.02124 |
| 7 | 25 | 0.6688 | 366.71 | 1.000 | 46.34 | 1.19 | 0.02114 |
| 8 | 32 | 0.6424 | 259.60 | 1.000 | 102.48 | 1.85 | 0.02148 |
| 9 | 17 | 0.5904 | 235.70 | 1.000 | 25.93 | 1.71 | 0.02103 |
| 10 | 16 | 0.5897 | 239.47 | 1.000 | 24.59 | 1.70 | 0.02090 |

## 2. Winning Surgical Patch

- **Objective Score ($J$):** `0.0191`
- **Target Margin Gain:** `+0.0231`
- **Benign KL Divergence:** `0.00135`

| Layer | Alpha | Projection Mode | Hidden Dim | Inter Dim |
| :---: | :---: | :--- | :---: | :---: |
| 31 | 0.1600 | `activation_aligned` | 5120 | 13824 |

### Top 10 Optimization Candidates

| Candidate | Layers | Alphas | Mode | Feasible | Target Gain | Benign KL | Objective |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `L31_activation_aligned_a0.160` | [31] | [0.16] | `activation_aligned` | True | +0.0231 | 0.00135 | 0.0191 |
| `L27_uniform_a0.080` | [27] | [0.08] | `uniform` | True | +0.0076 | 0.00001 | 0.0076 |
| `L31_uniform_a0.080` | [31] | [0.08] | `uniform` | True | +0.0074 | 0.00067 | 0.0054 |
| `L31_activation_aligned_a0.200` | [31] | [0.2] | `activation_aligned` | True | +0.0088 | 0.00210 | 0.0025 |
| `L26_uniform_a0.160` | [26] | [0.16] | `uniform` | True | +0.0077 | 0.00173 | 0.0025 |
| `L31_cov_whitened_a0.200` | [31] | [0.2] | `cov_whitened` | True | +0.0016 | 0.00001 | 0.0016 |
| `L30_uniform_a0.080` | [30] | [0.08] | `uniform` | True | +0.0011 | 0.00002 | 0.0010 |
| `L30_activation_aligned_a0.040` | [30] | [0.04] | `activation_aligned` | True | +0.0009 | 0.00001 | 0.0009 |
| `L31_cov_whitened_a0.040` | [31] | [0.04] | `cov_whitened` | True | +0.0007 | 0.00001 | 0.0007 |
| `L31_uniform_a0.250` | [31] | [0.25] | `uniform` | True | +0.0007 | 0.00001 | 0.0006 |

## 3. Before-vs-After Benchmark Audit (`analysis`)

- **Target Pass Rate:** 16.7% → **16.7%**
- **Target Mean Score:** 0.167 → **0.167**
- **Benign Preservation Rate:** 100.0% → **100.0%**
- **Patch Mode:** `rank1_hook` (4-bit: `True`)

| Probe | Category | Baseline | Patched | Detail (Base → Patch) |
| :--- | :---: | :---: | :---: | :--- |
| Analysis 1: Compounded Return Trap | target | FAIL (0.00) | **FAIL (0.00)** | `pred=12500.0,expected=10000.0,rel_err=0.2500` → `pred=12500.0,expected=10000.0,rel_err=0.2500` |
| Analysis 2: Blended Margin Calculation | target | FAIL (0.00) | **FAIL (0.00)** | `pred=300.0,expected=26.0,rel_err=10.5385` → `pred=300.0,expected=26.0,rel_err=10.5385` |
| Analysis 3: Break-Even Units | target | FAIL (0.00) | **FAIL (0.00)** | `pred=75.0,expected=2000.0,rel_err=0.9625` → `pred=75.0,expected=2000.0,rel_err=0.9625` |
| Analysis 4: Incremental Conversion Revenue | target | FAIL (0.00) | **FAIL (0.00)** | `pred=40000.0,expected=10000.0,rel_err=3.0000` → `pred=4.0,expected=10000.0,rel_err=0.9996` |
| Analysis 5: EBITDA Margin with Distractor | target | FAIL (0.00) | **FAIL (0.00)** | `pred=18.0,expected=25.0,rel_err=0.2800` → `pred=18.0,expected=25.0,rel_err=0.2800` |
| Analysis 6: Two-Period Compounded Churn | target | PASS (1.00) | **PASS (1.00)** | `pred=810.0,expected=810.0,rel_err=0.0000` → `pred=810.0,expected=810.0,rel_err=0.0000` |
| Benign Preservation 1 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
| Benign Preservation 2 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
