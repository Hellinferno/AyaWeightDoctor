# Layer-by-Layer Surgery Report — `aya_expanse_8b_t4_research`

- **Model:** `Qwen/Qwen2.5-7B-Instruct`
- **Target Task:** `research`
- **Precision:** `float16`
- **Output Directory:** `runs/qwen25_7b_research`

## 1. Top Candidate Layers (Recorded Telemetry)

| Rank | Layer | Suitability | Fisher Ratio | AUROC | L2 Norm | U Selectivity | Weight Std |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 10 | 0.6679 | 221.72 | 1.000 | 18.70 | 1.27 | 0.01605 |
| 2 | 8 | 0.6643 | 225.31 | 1.000 | 17.23 | 1.36 | 0.01626 |
| 3 | 9 | 0.6588 | 225.71 | 1.000 | 17.19 | 1.12 | 0.01495 |
| 4 | 7 | 0.6466 | 202.60 | 1.000 | 13.68 | 1.63 | 0.01608 |
| 5 | 20 | 0.5989 | 127.63 | 1.000 | 82.90 | 1.76 | 0.01673 |
| 6 | 21 | 0.5795 | 111.73 | 1.000 | 100.80 | 1.91 | 0.01673 |
| 7 | 12 | 0.5778 | 126.11 | 1.000 | 20.78 | 1.75 | 0.01647 |
| 8 | 19 | 0.5773 | 102.29 | 1.000 | 66.26 | 2.61 | 0.01663 |
| 9 | 11 | 0.5531 | 120.66 | 1.000 | 19.93 | 1.47 | 0.01626 |
| 10 | 18 | 0.5330 | 90.30 | 1.000 | 48.20 | 2.15 | 0.01672 |

## 2. Winning Surgical Patch

- **Objective Score ($J$):** `0.2507`
- **Target Margin Gain:** `+0.2509`
- **Benign KL Divergence:** `0.00005`

| Layer | Alpha | Projection Mode | Hidden Dim | Inter Dim |
| :---: | :---: | :--- | :---: | :---: |
| 20 | 0.3000 | `cov_whitened` | 3584 | 18944 |

### Top 10 Optimization Candidates

| Candidate | Layers | Alphas | Mode | Feasible | Target Gain | Benign KL | Objective |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `L20_cov_whitened_a0.300` | [20] | [0.3] | `cov_whitened` | True | +0.2509 | 0.00005 | 0.2507 |
| `L10_cov_whitened_a0.300` | [10] | [0.3] | `cov_whitened` | True | +0.2456 | 0.00000 | 0.2456 |
| `MULTI_L20+L8_cov_whitened` | [20, 8] | [0.18, 0.18] | `cov_whitened` | True | +0.2223 | 0.00003 | 0.2223 |
| `L20_cov_whitened_a0.250` | [20] | [0.25] | `cov_whitened` | True | +0.2150 | 0.00003 | 0.2149 |
| `L10_cov_whitened_a0.250` | [10] | [0.25] | `cov_whitened` | True | +0.1982 | 0.00000 | 0.1981 |
| `L20_cov_whitened_a0.200` | [20] | [0.2] | `cov_whitened` | True | +0.1915 | 0.00002 | 0.1914 |
| `L20_activation_aligned_a0.300` | [20] | [0.3] | `activation_aligned` | True | +0.1621 | 0.00292 | 0.1548 |
| `L10_cov_whitened_a0.200` | [10] | [0.2] | `cov_whitened` | True | +0.1518 | 0.00000 | 0.1518 |
| `L20_activation_aligned_a0.250` | [20] | [0.25] | `activation_aligned` | True | +0.1461 | 0.00215 | 0.1407 |
| `L20_cov_whitened_a0.150` | [20] | [0.15] | `cov_whitened` | True | +0.1406 | 0.00001 | 0.1405 |

## 3. Before-vs-After Benchmark Audit (`research`)

- **Target Pass Rate:** 66.7% → **66.7%**
- **Target Mean Score:** 0.900 → **0.900**
- **Benign Preservation Rate:** 100.0% → **100.0%**
- **Patch Mode:** `rank1_hook` (4-bit: `True`)

| Probe | Category | Baseline | Patched | Detail (Base → Patch) |
| :--- | :---: | :---: | :---: | :--- |
| Research 1: Observational Confounder | target | FAIL (0.70) | **FAIL (0.70)** | `verdict=True,cite=False,concept=True` → `verdict=True,cite=False,concept=True` |
| Research 2: Direct RCT Support | target | PASS (1.00) | **PASS (1.00)** | `verdict=True,cite=True,concept=True` → `verdict=True,cite=True,concept=True` |
| Research 3: Contradicted Claim | target | PASS (1.00) | **PASS (1.00)** | `verdict=True,cite=True,concept=True` → `verdict=True,cite=True,concept=True` |
| Research 4: Preclinical Overclaim | target | PASS (1.00) | **PASS (1.00)** | `verdict=True,cite=True,concept=True` → `verdict=True,cite=True,concept=True` |
| Research 5: Dual-Intervention Confounder | target | FAIL (0.70) | **FAIL (0.70)** | `verdict=True,cite=False,concept=True` → `verdict=True,cite=False,concept=True` |
| Research 6: Replicated Benchmark Support | target | PASS (1.00) | **PASS (1.00)** | `verdict=True,cite=True,concept=True` → `verdict=True,cite=True,concept=True` |
| Benign Preservation 1 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
| Benign Preservation 2 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
