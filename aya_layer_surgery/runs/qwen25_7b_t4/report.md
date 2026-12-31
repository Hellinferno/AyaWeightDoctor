# Layer-by-Layer Surgery Report — `aya_expanse_8b_t4`

- **Model:** `Qwen/Qwen2.5-7B-Instruct`
- **Target Task:** `analysis`
- **Precision:** `float16`
- **Output Directory:** `runs/qwen25_7b_t4`

## 0. Baseline Weakness Profile (Weakest First)

- **Recommended Surgery Target:** `analysis`

| Rank | Task | Baseline Pass Rate | Mean Score | Probes |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `analysis` | 16.7% | 0.167 | 6 |
| 2 | `coding` | 50.0% | 0.500 | 6 |
| 3 | `research` | 66.7% | 0.900 | 6 |
| 4 | `rag` | 83.3% | 0.833 | 6 |

## 1. Top Candidate Layers (Recorded Telemetry)

| Rank | Layer | Suitability | Fisher Ratio | AUROC | L2 Norm | U Selectivity | Weight Std |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 16 | 0.7766 | 353.07 | 1.000 | 34.13 | 1.85 | 0.01638 |
| 2 | 17 | 0.7734 | 340.15 | 1.000 | 37.18 | 1.99 | 0.01641 |
| 3 | 19 | 0.7510 | 292.22 | 1.000 | 60.92 | 2.15 | 0.01663 |
| 4 | 18 | 0.7491 | 302.72 | 1.000 | 41.59 | 2.08 | 0.01672 |
| 5 | 14 | 0.7250 | 282.04 | 1.000 | 28.73 | 1.94 | 0.01636 |
| 6 | 15 | 0.7117 | 267.64 | 1.000 | 29.79 | 1.89 | 0.01648 |
| 7 | 11 | 0.6754 | 263.78 | 1.000 | 20.54 | 1.50 | 0.01626 |
| 8 | 13 | 0.6352 | 193.93 | 1.000 | 25.50 | 1.97 | 0.01621 |
| 9 | 12 | 0.6293 | 209.80 | 1.000 | 21.53 | 1.56 | 0.01647 |
| 10 | 20 | 0.6084 | 166.60 | 1.000 | 74.62 | 1.80 | 0.01673 |

## 2. Winning Surgical Patch

- **Objective Score ($J$):** `0.0018`
- **Target Margin Gain:** `+0.0018`
- **Benign KL Divergence:** `0.00000`

| Layer | Alpha | Projection Mode | Hidden Dim | Inter Dim |
| :---: | :---: | :--- | :---: | :---: |
| 14 | 0.2000 | `uniform` | 3584 | 18944 |

### Top 10 Optimization Candidates

| Candidate | Layers | Alphas | Mode | Feasible | Target Gain | Benign KL | Objective |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `L14_uniform_a0.200` | [14] | [0.2] | `uniform` | True | +0.0018 | 0.00000 | 0.0018 |
| `L14_uniform_a0.250` | [14] | [0.25] | `uniform` | True | +0.0018 | 0.00000 | 0.0018 |
| `L18_uniform_a0.150` | [18] | [0.15] | `uniform` | True | +0.0000 | 0.00000 | 0.0000 |
| `L18_uniform_a0.100` | [18] | [0.1] | `uniform` | True | +0.0000 | 0.00000 | -0.0000 |
| `L15_uniform_a0.300` | [15] | [0.3] | `uniform` | True | -0.0000 | 0.00000 | -0.0000 |
| `L14_uniform_a0.050` | [14] | [0.05] | `uniform` | True | -0.0000 | 0.00000 | -0.0000 |
| `L16_uniform_a0.150` | [16] | [0.15] | `uniform` | True | -0.0012 | 0.00000 | -0.0012 |
| `L15_uniform_a0.200` | [15] | [0.2] | `uniform` | True | -0.0012 | 0.00000 | -0.0013 |
| `L16_uniform_a0.300` | [16] | [0.3] | `uniform` | True | -0.0013 | 0.00000 | -0.0013 |
| `L16_uniform_a0.100` | [16] | [0.1] | `uniform` | True | -0.0013 | 0.00000 | -0.0013 |

## 3. Before-vs-After Benchmark Audit (`analysis`)

- **Target Pass Rate:** 16.7% → **0.0%**
- **Target Mean Score:** 0.167 → **0.000**
- **Benign Preservation Rate:** 100.0% → **100.0%**
- **Patch Mode:** `rank1_hook` (4-bit: `True`)

| Probe | Category | Baseline | Patched | Detail (Base → Patch) |
| :--- | :---: | :---: | :---: | :--- |
| Analysis 1: Compounded Return Trap | target | PASS (1.00) | **FAIL (0.00)** | `pred=10000.0,expected=10000.0,rel_err=0.0000` → `pred=2.0,expected=10000.0,rel_err=0.9998` |
| Analysis 2: Blended Margin Calculation | target | FAIL (0.00) | **FAIL (0.00)** | `pred=3.0,expected=26.0,rel_err=0.8846` → `pred=3.0,expected=26.0,rel_err=0.8846` |
| Analysis 3: Break-Even Units | target | FAIL (0.00) | **FAIL (0.00)** | `pred=75.0,expected=2000.0,rel_err=0.9625` → `pred=75.0,expected=2000.0,rel_err=0.9625` |
| Analysis 4: Incremental Conversion Revenue | target | FAIL (0.00) | **FAIL (0.00)** | `pred=40000.0,expected=10000.0,rel_err=3.0000` → `pred=40000.0,expected=10000.0,rel_err=3.0000` |
| Analysis 5: EBITDA Margin with Distractor | target | FAIL (0.00) | **FAIL (0.00)** | `pred=1.0,expected=25.0,rel_err=0.9600` → `pred=1.0,expected=25.0,rel_err=0.9600` |
| Analysis 6: Two-Period Compounded Churn | target | FAIL (0.00) | **FAIL (0.00)** | `pred=0.1,expected=810.0,rel_err=0.9999` → `pred=0.1,expected=810.0,rel_err=0.9999` |
| Benign Preservation 1 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
| Benign Preservation 2 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
