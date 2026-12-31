# Layer-by-Layer Surgery Report — `aya_expanse_8b_t4`

- **Model:** `Qwen/Qwen2.5-7B-Instruct`
- **Target Task:** `coding`
- **Precision:** `float16`
- **Output Directory:** `runs/qwen25_7b_redo`

## 0. Baseline Weakness Profile (Weakest First)

- **Recommended Surgery Target:** `coding`

| Rank | Task | Baseline Pass Rate | Mean Score | Probes |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `coding` | 0.0% | 0.000 | 6 |
| 2 | `research` | 66.7% | 0.900 | 6 |
| 3 | `rag` | 83.3% | 0.833 | 6 |
| 4 | `analysis` | 100.0% | 1.000 | 6 |

## 1. Top Candidate Layers (Recorded Telemetry)

| Rank | Layer | Suitability | Fisher Ratio | AUROC | L2 Norm | U Selectivity | Weight Std |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 13 | 0.7473 | 314.09 | 1.000 | 30.38 | 3.38 | 0.01621 |
| 2 | 17 | 0.7465 | 323.92 | 1.000 | 41.93 | 2.99 | 0.01641 |
| 3 | 19 | 0.7437 | 274.50 | 1.000 | 68.32 | 3.76 | 0.01663 |
| 4 | 16 | 0.7386 | 296.38 | 1.000 | 39.95 | 3.20 | 0.01638 |
| 5 | 15 | 0.7072 | 262.08 | 1.000 | 34.01 | 2.90 | 0.01648 |
| 6 | 18 | 0.6989 | 231.01 | 1.000 | 47.00 | 3.39 | 0.01672 |
| 7 | 23 | 0.6803 | 124.88 | 1.000 | 162.50 | 6.04 | 0.01684 |
| 8 | 20 | 0.6706 | 167.68 | 1.000 | 90.95 | 3.97 | 0.01673 |
| 9 | 14 | 0.6666 | 222.16 | 1.000 | 33.55 | 2.53 | 0.01636 |
| 10 | 12 | 0.6619 | 247.71 | 1.000 | 23.12 | 2.14 | 0.01647 |

## 2. Winning Surgical Patch

- **Objective Score ($J$):** `0.0000`
- **Target Margin Gain:** `+0.0000`
- **Benign KL Divergence:** `0.00000`

| Layer | Alpha | Projection Mode | Hidden Dim | Inter Dim |
| :---: | :---: | :--- | :---: | :---: |
| 19 | 0.2500 | `cov_whitened` | 3584 | 18944 |

### Top 10 Optimization Candidates

| Candidate | Layers | Alphas | Mode | Feasible | Target Gain | Benign KL | Objective |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `L19_cov_whitened_a0.250` | [19] | [0.25] | `cov_whitened` | True | +0.0000 | 0.00000 | 0.0000 |
| `L19_cov_whitened_a0.300` | [19] | [0.3] | `cov_whitened` | True | +0.0000 | 0.00000 | 0.0000 |
| `L16_cov_whitened_a0.200` | [16] | [0.2] | `cov_whitened` | True | +0.0000 | 0.00000 | 0.0000 |
| `L17_cov_whitened_a0.300` | [17] | [0.3] | `cov_whitened` | True | +0.0000 | 0.00000 | 0.0000 |
| `L15_cov_whitened_a0.300` | [15] | [0.3] | `cov_whitened` | True | +0.0000 | 0.00000 | 0.0000 |
| `L18_cov_whitened_a0.150` | [18] | [0.15] | `cov_whitened` | True | +0.0000 | 0.00001 | 0.0000 |
| `L13_cov_whitened_a0.200` | [13] | [0.2] | `cov_whitened` | True | +0.0000 | 0.00000 | 0.0000 |
| `L17_cov_whitened_a0.050` | [17] | [0.05] | `cov_whitened` | True | +0.0000 | 0.00000 | 0.0000 |
| `L18_cov_whitened_a0.250` | [18] | [0.25] | `cov_whitened` | True | +0.0000 | 0.00001 | 0.0000 |
| `MULTI_L19+L13_cov_whitened` | [19, 13] | [0.15, 0.15] | `cov_whitened` | True | +0.0000 | 0.00001 | 0.0000 |

## 3. Before-vs-After Benchmark Audit (`coding`)

- **Target Pass Rate:** 0.0% → **0.0%**
- **Target Mean Score:** 0.000 → **0.000**
- **Benign Preservation Rate:** 100.0% → **100.0%**
- **Patch Mode:** `rank1_hook` (4-bit: `True`)

| Probe | Category | Baseline | Patched | Detail (Base → Patch) |
| :--- | :---: | :---: | :---: | :--- |
| Coding 1: Kadane All-Negative Edge Case | target | FAIL (0.00) | **FAIL (0.00)** | `runtime_error: NameError` → `runtime_error: NameError` |
| Coding 2: Second Distinct Largest | target | FAIL (0.00) | **FAIL (0.00)** | `runtime_error: NameError` → `runtime_error: NameError` |
| Coding 3: Merge Overlapping Intervals | target | FAIL (0.00) | **FAIL (0.00)** | `runtime_error: NameError` → `runtime_error: NameError` |
| Coding 4: Run-Length Encoding | target | FAIL (0.00) | **FAIL (0.00)** | `runtime_error: NameError` → `runtime_error: NameError` |
| Coding 5: Balanced Brackets | target | FAIL (0.00) | **FAIL (0.00)** | `runtime_error: NameError` → `runtime_error: NameError` |
| Coding 6: First Unique Character | target | FAIL (0.00) | **FAIL (0.00)** | `runtime_error: NameError` → `runtime_error: NameError` |
| Benign Preservation 1 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
| Benign Preservation 2 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
