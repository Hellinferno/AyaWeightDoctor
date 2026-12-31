# Experimental Runs Index (`runs/`)

All experimental telemetry, winning surgical patch manifests, layer-by-layer separability metrics (`layer_metrics.csv`), deterministic before-vs-after generation audits (`benchmark_audit.json`), and official `lm-evaluation-harness` evaluations (`official_benchmarks.json`) collected on Google Colab `Tesla T4` (16 GB VRAM).

## 1. Canonical Final Runs

| Folder | Model ($L$ Layers) | Target Task | Key Configuration | Baseline $\to$ Patched | Benign Preservation | Winning Patch |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| [`tiny_aya_3b_sanity`](./tiny_aya_3b_sanity/report.md) | `CohereLabs/tiny-aya-earth` (36) | `safety` *(sanity)* | `float16`, `direct_weight` | Layer-21/22 peak ($J=0.0229$) | `100.0% -> 100.0%` | `L22_cov_whitened_a0.250` ($\text{KL}=1.2\times 10^{-4}$) |
| [`qwen25_7b_safety_tuned`](./qwen25_7b_safety_tuned/report.md) | `Qwen/Qwen2.5-7B-Instruct` (28) | **`safety` + `lm-eval`** | 4-bit `rank1_hook`, $\alpha \in [0.3, 1.2]$ | **`50.0% -> 75.0%` (`+25.0%`)** | `100.0% -> 100.0%` (`0.00` $\Delta$ on IFEval/GSM8K/ARC) | `MULTI_L18+L13_cov_whitened` ($\alpha=0.72, 0.72$) |
| [`qwen25_14b_safety_tuned`](./qwen25_14b_safety_tuned/report.md) | `Qwen/Qwen2.5-14B-Instruct` (48) | **`safety` (14B scale)** | 4-bit `rank1_hook`, Pass C rerank | **`50.0% -> 100.0%` (`+50.0%`)** | `100.0% -> 100.0%` | `MULTI_L23+L30_cov_whitened` ($\alpha=0.72, 0.72$) |
| [`qwen25_7b_analysis_v2`](./qwen25_7b_analysis_v2/report.md) | `Qwen/Qwen2.5-7B-Instruct` (28) | `analysis` | `max_new_tokens=512`, Pass C rerank | `100.0% -> 100.0%` | `100.0% -> 100.0%` | `L14_uniform_a0.200` |
| [`qwen25_7b_coding_v2`](./qwen25_7b_coding_v2/report.md) | `Qwen/Qwen2.5-7B-Instruct` (28) | `coding` | `max_new_tokens=768`, `print` sandbox fix | `83.3% -> 83.3%` (`100%` w/ `_safe_import`) | `100.0% -> 100.0%` | `L19_cov_whitened_a0.250` |
| [`qwen25_7b_rag`](./qwen25_7b_rag/report.md) | `Qwen/Qwen2.5-7B-Instruct` (28) | `rag` | `max_new_tokens=768`, Pass C rerank | `83.3% -> 83.3%` | `100.0% -> 100.0%` | `MULTI_L18+L15_cov_whitened` ($\alpha=0.18, 0.18$) |
| [`qwen25_7b_research`](./qwen25_7b_research/report.md) | `Qwen/Qwen2.5-7B-Instruct` (28) | `research` | `max_new_tokens=768`, Pass C rerank | `66.7% -> 66.7%` (mean `0.900`) | `100.0% -> 100.0%` | `L20_cov_whitened_a0.300` |

## 2. Diagnostic & Ablation Runs

| Folder | Model | Purpose / Diagnostic Finding |
| :--- | :--- | :--- |
| [`qwen25_7b_t4`](./qwen25_7b_t4/report.md) | `Qwen/Qwen2.5-7B-Instruct` | Initial `--task auto` at `max_new_tokens=128`; exposed mid-derivation truncation on multi-step `analysis` (`16.7% -> 0.0%`). |
| [`qwen25_14b_l4`](./qwen25_14b_l4/report.md) | `Qwen/Qwen2.5-14B-Instruct` | Initial 14B `--task auto` streamed in `2m 58s` on T4 (`max_new_tokens=128`); confirmed 48-layer streaming & truncation artifact (`16.7% -> 16.7%`). |
| [`qwen25_7b_safety`](./qwen25_7b_safety/report.md) | `Qwen/Qwen2.5-7B-Instruct` | Conservative $\alpha \le 0.30$ ablation (`MULTI_L18+L13_cov_whitened`, $\alpha=0.18, 0.18$); yielded $+0.3756$ log-margin gain with $\text{KL}=10^{-5}$ (`50.0% -> 50.0%`), motivating the $\alpha \in [0.3, 1.2]$ sweep. |
| [`qwen25_7b_redo`](./qwen25_7b_redo/report.md) | `Qwen/Qwen2.5-7B-Instruct` | Uncapped `max_new_tokens=768` `--task auto` run prior to `safe_builtins` `print` patch; exposed sandbox `NameError` when models emit trailing `# Example usage: print(...)`. |
