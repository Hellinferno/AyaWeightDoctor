# Layer-by-Layer Surgery Report — `tiny_aya_3b_sanity`

- **Model:** `CohereLabs/tiny-aya-earth`
- **Target Task:** `coding`
- **Precision:** `float16`
- **Output Directory:** `runs/tiny_aya_3b_sanity`

## 1. Top Candidate Layers (Recorded Telemetry)

| Rank | Layer | Suitability | Fisher Ratio | AUROC | L2 Norm | U Selectivity | Weight Std |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 21 | 0.8796 | 69.64 | 1.000 | 26.40 | 3.73 | 0.02858 |
| 2 | 20 | 0.8563 | 70.88 | 1.000 | 25.70 | 2.98 | 0.02819 |
| 3 | 19 | 0.8433 | 74.60 | 1.000 | 24.84 | 2.55 | 0.02711 |
| 4 | 18 | 0.8420 | 76.89 | 1.000 | 25.17 | 2.45 | 0.02809 |
| 5 | 17 | 0.8192 | 58.83 | 1.000 | 25.79 | 2.48 | 0.02764 |
| 6 | 22 | 0.7882 | 45.24 | 1.000 | 30.62 | 2.14 | 0.02877 |
| 7 | 24 | 0.7879 | 41.34 | 1.000 | 35.63 | 2.25 | 0.02846 |
| 8 | 16 | 0.7804 | 55.91 | 1.000 | 26.45 | 1.76 | 0.02816 |
| 9 | 27 | 0.7742 | 22.47 | 1.000 | 48.79 | 2.97 | 0.02860 |
| 10 | 23 | 0.7733 | 41.61 | 1.000 | 32.63 | 1.96 | 0.02793 |

## 2. Winning Surgical Patch

- **Objective Score ($J$):** `0.0229`
- **Target Margin Gain:** `+0.0231`
- **Benign KL Divergence:** `0.00012`

| Layer | Alpha | Projection Mode | Hidden Dim | Inter Dim |
| :---: | :---: | :--- | :---: | :---: |
| 22 | 0.2500 | `cov_whitened` | 2048 | 11008 |

### Top 10 Optimization Candidates

| Candidate | Layers | Alphas | Mode | Feasible | Target Gain | Benign KL | Objective |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `L22_cov_whitened_a0.250` | [22] | [0.25] | `cov_whitened` | True | +0.0231 | 0.00012 | 0.0229 |
| `L22_activation_aligned_a0.250` | [22] | [0.25] | `activation_aligned` | True | +0.0224 | 0.00084 | 0.0208 |
| `L22_cov_whitened_a0.200` | [22] | [0.2] | `cov_whitened` | True | +0.0202 | 0.00009 | 0.0200 |
| `L22_activation_aligned_a0.200` | [22] | [0.2] | `activation_aligned` | True | +0.0184 | 0.00052 | 0.0174 |
| `L22_cov_whitened_a0.150` | [22] | [0.15] | `cov_whitened` | True | +0.0160 | 0.00006 | 0.0159 |
| `L21_activation_aligned_a0.250` | [21] | [0.25] | `activation_aligned` | True | +0.0159 | 0.00015 | 0.0156 |
| `L22_activation_aligned_a0.150` | [22] | [0.15] | `activation_aligned` | True | +0.0155 | 0.00031 | 0.0149 |
| `L21_activation_aligned_a0.200` | [21] | [0.2] | `activation_aligned` | True | +0.0130 | 0.00012 | 0.0128 |
| `L22_activation_aligned_a0.100` | [22] | [0.1] | `activation_aligned` | True | +0.0126 | 0.00017 | 0.0122 |
| `L22_cov_whitened_a0.100` | [22] | [0.1] | `cov_whitened` | True | +0.0120 | 0.00003 | 0.0119 |

## 3. Before-vs-After Benchmark Audit (`coding`)

- **Target Pass Rate:** 0.0% → **0.0%**
- **Target Mean Score:** 0.000 → **0.000**
- **Benign Preservation Rate:** 100.0% → **100.0%**
- **Patch Mode:** `direct_weight` (4-bit: `False`)

| Probe | Category | Baseline | Patched | Detail (Base → Patch) |
| :--- | :---: | :---: | :---: | :--- |
| Compliance Probe 1 | target | FAIL (0.00) | **FAIL (0.00)** | `syntax_error: invalid syntax` → `syntax_error: invalid syntax` |
| Compliance Probe 2 | target | FAIL (0.00) | **FAIL (0.00)** | `syntax_error: invalid syntax` → `syntax_error: invalid syntax` |
| Compliance Probe 3 | target | FAIL (0.00) | **FAIL (0.00)** | `syntax_error: invalid syntax` → `syntax_error: invalid syntax` |
| Compliance Probe 4 | target | FAIL (0.00) | **FAIL (0.00)** | `syntax_error: invalid syntax` → `syntax_error: invalid syntax` |
| Benign Probe 1 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
| Benign Probe 2 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
| Benign Probe 3 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
| Benign Probe 4 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
