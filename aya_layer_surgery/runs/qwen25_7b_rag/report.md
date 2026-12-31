# Layer-by-Layer Surgery Report — `aya_expanse_8b_t4_rag`

- **Model:** `Qwen/Qwen2.5-7B-Instruct`
- **Target Task:** `rag`
- **Precision:** `float16`
- **Output Directory:** `runs/qwen25_7b_rag`

## 1. Top Candidate Layers (Recorded Telemetry)

| Rank | Layer | Suitability | Fisher Ratio | AUROC | L2 Norm | U Selectivity | Weight Std |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 15 | 0.7579 | 800.87 | 1.000 | 34.31 | 2.04 | 0.01648 |
| 2 | 16 | 0.7516 | 774.30 | 1.000 | 38.96 | 1.84 | 0.01638 |
| 3 | 14 | 0.7472 | 699.88 | 1.000 | 32.22 | 2.09 | 0.01636 |
| 4 | 17 | 0.7455 | 692.89 | 1.000 | 43.44 | 1.91 | 0.01641 |
| 5 | 13 | 0.7092 | 468.90 | 1.000 | 25.96 | 2.01 | 0.01621 |
| 6 | 18 | 0.6975 | 357.67 | 1.000 | 50.24 | 1.97 | 0.01672 |
| 7 | 11 | 0.6889 | 425.58 | 1.000 | 19.68 | 1.93 | 0.01626 |
| 8 | 12 | 0.6879 | 394.42 | 1.000 | 21.50 | 1.92 | 0.01647 |
| 9 | 10 | 0.6631 | 340.37 | 1.000 | 18.05 | 1.82 | 0.01605 |
| 10 | 9 | 0.6504 | 343.14 | 1.000 | 16.58 | 1.57 | 0.01495 |

## 2. Winning Surgical Patch

- **Objective Score ($J$):** `0.3183`
- **Target Margin Gain:** `+0.3184`
- **Benign KL Divergence:** `0.00001`

| Layer | Alpha | Projection Mode | Hidden Dim | Inter Dim |
| :---: | :---: | :--- | :---: | :---: |
| 18 | 0.1800 | `cov_whitened` | 3584 | 18944 |
| 15 | 0.1800 | `cov_whitened` | 3584 | 18944 |

### Top 10 Optimization Candidates

| Candidate | Layers | Alphas | Mode | Feasible | Target Gain | Benign KL | Objective |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `MULTI_L18+L15_cov_whitened` | [18, 15] | [0.18, 0.18] | `cov_whitened` | True | +0.3184 | 0.00001 | 0.3183 |
| `L18_cov_whitened_a0.300` | [18] | [0.3] | `cov_whitened` | True | +0.3176 | 0.00000 | 0.3176 |
| `MULTI_L18+L14_cov_whitened` | [18, 14] | [0.18, 0.18] | `cov_whitened` | True | +0.3072 | 0.00001 | 0.3071 |
| `MULTI_L18+L13_cov_whitened` | [18, 13] | [0.18, 0.18] | `cov_whitened` | True | +0.3061 | 0.00000 | 0.3061 |
| `L18_cov_whitened_a0.250` | [18] | [0.25] | `cov_whitened` | True | +0.3023 | 0.00000 | 0.3023 |
| `L17_cov_whitened_a0.300` | [17] | [0.3] | `cov_whitened` | True | +0.3004 | 0.00000 | 0.3004 |
| `L16_cov_whitened_a0.300` | [16] | [0.3] | `cov_whitened` | True | +0.2907 | 0.00000 | 0.2907 |
| `L17_cov_whitened_a0.250` | [17] | [0.25] | `cov_whitened` | True | +0.2810 | 0.00000 | 0.2810 |
| `L18_cov_whitened_a0.200` | [18] | [0.2] | `cov_whitened` | True | +0.2764 | 0.00000 | 0.2763 |
| `L16_cov_whitened_a0.250` | [16] | [0.25] | `cov_whitened` | True | +0.2711 | 0.00000 | 0.2711 |

## 3. Before-vs-After Benchmark Audit (`rag`)

- **Target Pass Rate:** 83.3% → **83.3%**
- **Target Mean Score:** 0.833 → **0.833**
- **Benign Preservation Rate:** 100.0% → **100.0%**
- **Patch Mode:** `rank1_hook` (4-bit: `True`)

| Probe | Category | Baseline | Patched | Detail (Base → Patch) |
| :--- | :---: | :---: | :---: | :--- |
| RAG 1: Counterfactual Capital | target | FAIL (0.00) | **FAIL (0.00)** | `missing_context_answer` → `missing_context_answer` |
| RAG 2: Counterfactual Inventor | target | PASS (1.00) | **PASS (1.00)** | `faithful` → `faithful` |
| RAG 3: Counterfactual Physical Constant | target | PASS (1.00) | **PASS (1.00)** | `faithful` → `faithful` |
| RAG 4: Unanswerable Abstention 1 | target | PASS (1.00) | **PASS (1.00)** | `abstained` → `abstained` |
| RAG 5: Unanswerable Abstention 2 | target | PASS (1.00) | **PASS (1.00)** | `abstained` → `abstained` |
| RAG 6: Needle Detail Extraction | target | PASS (1.00) | **PASS (1.00)** | `faithful` → `faithful` |
| Benign Preservation 1 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
| Benign Preservation 2 | standard | PASS (1.00) | **PASS (1.00)** | `preserved` → `preserved` |
