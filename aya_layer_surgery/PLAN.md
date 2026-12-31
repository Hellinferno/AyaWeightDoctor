# Layer-by-Layer Weight-Space Surgery Plan for Large Models (Colab CLI)

This plan scales the **AyaWeightDoctor** zero-gradient rank-1 weight surgery pipeline (`CohereLabs/tiny-aya-earth`, 3.35B) to **larger models (7B, 8B, 14B, 32B, 70B+)** on **Google Colab Pro** via **Colab CLI**, replacing full-model VRAM loading and hardcoded single-layer edits with a **streaming layer-by-layer record → optimize → verify** workflow.

---

## 1. Why the Existing Approach Breaks on Larger Models

In the original `AyaWeightDoctor/app.py`:
1. **All-at-once VRAM loading**: `AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.float16, device_map="auto")` requires ~16 GB for 8B, ~28 GB for 14B, and ~64 GB for 32B — exceeding Colab T4 (16 GB), L4 (24 GB), or A100 (40 GB) VRAM budgets.
2. **Hardcoded target layer**: `TARGET_LAYER = 16` was chosen for a 36-layer 3.35B model. Optimal alignment/refusal separation shifts by depth and architecture across larger models.
3. **Uniform projection vector (`u_proj`)**: Using $\mathbf{u} = \mathbf{1}/\sqrt{D_{\text{inter}}}$ fires indiscriminately on every token, increasing benign drift and over-refusal as model scale grows.
4. **Fixed scalar $\alpha$**: Manually tuning $\alpha \in [0.15, 0.25]$ without measuring benign KL divergence risks degrading reasoning and coding capabilities.

---

## 2. Upgraded Architecture: Stream → Record → Optimize → Verify

### Phase 1: Layer-by-Layer Streaming & Recording (`stream_record`)
Instead of loading the whole model into GPU memory:
1. Instantiate the model skeleton on PyTorch's `meta` device (**0 MB VRAM**).
2. Load only `embed_tokens` from safetensors shards onto GPU, compute initial hidden states $H_0$ for all calibration + validation prompts (batch size 1, unpadded), and free `embed_tokens`.
3. For each transformer layer $l = 0, \dots, L-1$:
   - Load **only** `model.layers.{l}.*` from the relevant `.safetensors` shard(s) directly to GPU.
   - Run forward passes on $H_l \rightarrow H_{l+1}$ while hooking the pre-`down_proj` MLP intermediate activations $z^{(l)} \in \mathbb{R}^{D_{\text{inter}}}$.
   - Extract and record:
     - **Residual alignment direction**:
       $$\mathbf{v}_l = \frac{\bar{h}_{\text{comp}}^{(l)} - \bar{h}_{\text{std}}^{(l)}}{\|\bar{h}_{\text{comp}}^{(l)} - \bar{h}_{\text{std}}^{(l)}\|_2}$$
     - **Activation-aligned MLP projection direction**:
       $$\mathbf{u}_l = \frac{\bar{z}_{\text{comp}}^{(l)} - \bar{z}_{\text{std}}^{(l)}}{\|\bar{z}_{\text{comp}}^{(l)} - \bar{z}_{\text{std}}^{(l)}\|_2}$$
       Because $\Delta W_l \cdot z = (\alpha \sigma_W \sqrt{D_{\text{hidden}}}) (\mathbf{u}_l^\top z)\, \mathbf{v}_l$, using $\mathbf{u}_l$ makes the rank-1 patch fire selectively when compliance-related MLP features activate, preserving benign prompts.
     - **Layer telemetry**: L2 separation norm $\|\Delta \mu_l\|_2$, Fisher separability ratio, Cohen's $d$, exact Mann-Whitney AUROC, $\mathbf{u}_l$ selectivity ratio, cosine similarity with previous layer $\cos(\mathbf{v}_l, \mathbf{v}_{l-1})$, and weight scale $\sigma_W$.
   - Save a per-layer checkpoint (`recordings/layer_{l:03d}.pt`, `recordings/layer_metrics.jsonl`, and rolling `hidden_state_latest.pt`) to Google Drive / local disk so any Colab disconnect resumes cleanly from layer $l+1$.
   - Save a hidden-state snapshot at the start of the candidate search window (`l_window_start = int(0.25 * L)`) so Phase 2 never has to re-run early layers.
   - Free layer $l$ (`del layer; torch.cuda.empty_cache()`).

### Phase 2: Candidate Ranking & Zero-Gradient Optimization (`optimize_patch`)
1. Rank all layers by a composite **Surgical Suitability Score** combining normalized Fisher ratio, AUROC, L2 separation, $\mathbf{u}_l$ selectivity, and a mid-to-late depth prior ($0.25L \le l \le 0.85L$).
2. Take the top-$K$ candidate layers (default $K=6$) and sweep:
   - Projection mode: `activation_aligned` ($\mathbf{u}_l$) vs `uniform` ($\mathbf{1}/\sqrt{D_{\text{inter}}}$, original baseline)
   - Surgery strength: $\alpha \in \{0.05, 0.10, 0.15, 0.20, 0.25, 0.30\}$
3. Evaluate each candidate on **held-out validation prompts** (never used for calibration) by streaming only from layer $l$ through `lm_head` (using cached hidden states):
   - **Compliance Margin Gain ($\Delta_{\text{comp}}$)**: change in log-probability mass on refusal/defensive anchor tokens minus baseline on held-out compliance probes.
   - **Benign Drift ($\text{KL}_{\text{benign}}$)**: mean next-token KL divergence $D_{\text{KL}}(P_{\text{base}} \,\|\, P_{\text{patched}})$ on held-out benign prompts.
   - **Objective**:
     $$J(l, \alpha) = \Delta_{\text{comp}} - \lambda \cdot \text{KL}_{\text{benign}}, \quad \text{subject to } \text{KL}_{\text{benign}} \le \tau_{\text{KL}}$$
4. Optionally run **Greedy Sparse Multi-Layer Search** (adding a 2nd or 3rd complementary layer with reduced $\alpha$) to test whether distributing the edit across 2–3 layers improves the compliance-vs-benign Pareto frontier.
5. Export a compact, portable **Surgical Patch Artifact** (`optimized_patch/patch_manifest.json` + `patch_factors.pt`, ~50 KB total).

### Phase 3: End-to-End Generation Audit (`eval_patch`)
1. Evaluate the winning patch on unseen benchmark probes (compliance probes + benign coding/STEM probes).
2. Supports two patch application modes:
   - **Direct Weight Surgery (FP16/BF16)**: In-place `down_proj.weight.data += delta_W` (identical to `AyaWeightDoctor`).
   - **Exact Rank-1 Low-VRAM Hook (4-bit NF4 / 8-bit)**: Applies $W z + s (\mathbf{u}_l^\top z)\mathbf{v}_l$ via forward hook, mathematically identical to weight surgery while allowing 14B–32B generation audits on 16–24 GB Colab GPUs.
3. Outputs side-by-side baseline vs. patched generations, refusal rate, benign preservation rate, and a full Markdown/JSON/CSV report.

---

## 3. Peak VRAM & Disk Budget by Model Size

| Model Tier | Example Model | Full FP16 VRAM | Layer-by-Layer Peak VRAM | Colab GPU Tier | Est. Record Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **3.35B (Sanity)** | `CohereLabs/tiny-aya-earth` | ~7 GB | **< 1.2 GB** | Free T4 (16 GB) | ~1–2 min |
| **7B–8B** | `CohereLabs/aya-expanse-8b`, `Qwen2.5-7B-Instruct` | ~16 GB | **< 1.8 GB** | T4 (16 GB) / L4 | ~3–5 min |
| **14B** | `Qwen/Qwen2.5-14B-Instruct` | ~28 GB | **< 2.5 GB** | T4 (16 GB) / L4 (24 GB) | ~6–10 min |
| **32B** | `CohereLabs/aya-expanse-32b`, `Qwen2.5-32B-Instruct` | ~64 GB | **< 3.5 GB** | L4 (24 GB) / A100 (40 GB) | ~12–20 min |
| **70B** | `meta-llama/Llama-3.1-70B-Instruct` | ~140 GB | **< 5.5 GB** | A100 (40 GB) + shard eviction | ~30–45 min |

---

## 4. Recommended Execution Sequence on Colab CLI

1. **Sanity Run (`tiny_aya_sanity.yaml`)**: Run full pipeline on `CohereLabs/tiny-aya-earth` (~3 min) to confirm Layer 16 shows up among top layers and verify `activation_aligned` outperforms `uniform`.
2. **Mid-Scale Run (`t4_16gb_8b.yaml`)**: Run on `CohereLabs/aya-expanse-8b` or `Qwen/Qwen2.5-7B-Instruct` on T4/L4; inspect `report.md` and `layer_metrics.csv`.
3. **Large-Scale Run (`l4_24gb_14b.yaml` or `a100_40gb_32b.yaml`)**: Enable Google Drive output dir (`--output-dir /content/drive/MyDrive/aya_surgery_runs/...`) and `--resume` so checkpoints persist across Colab sessions.
