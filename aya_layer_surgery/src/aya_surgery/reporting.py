"""Generate CSV tables and Markdown executive reports from recorded runs."""

from __future__ import annotations

from pathlib import Path
import csv
import json

from .config import PipelineConfig


def generate_run_report(cfg: PipelineConfig) -> Path:
    """Export `layer_metrics.csv` and `report.md` summarizing all completed stages."""
    out_root = cfg.output_path
    out_root.mkdir(parents=True, exist_ok=True)

    diag_path = out_root / "diagnosis.json"
    rec_dir = cfg.recordings_dir
    patch_dir = cfg.patch_dir
    eval_dir = cfg.eval_dir

    ranked_path = rec_dir / "ranked_layers.json"
    sweep_path = patch_dir / "sweep_results.json"
    manifest_path = patch_dir / "patch_manifest.json"
    audit_path = eval_dir / "benchmark_audit.json"

    lines = [
        f"# Layer-by-Layer Surgery Report — `{cfg.run_name}`",
        "",
        f"- **Model:** `{cfg.model_id}`",
        f"- **Target Task:** `{cfg.task}`",
        f"- **Precision:** `{cfg.dtype}`",
        f"- **Output Directory:** `{cfg.output_dir}`",
        "",
    ]

    # 0. Optional Weakness Diagnosis Summary
    if diag_path.exists():
        with diag_path.open("r", encoding="utf-8") as f:
            diag = json.load(f)
        lines.extend(
            [
                "## 0. Baseline Weakness Profile (Weakest First)",
                "",
                f"- **Recommended Surgery Target:** `{diag['recommended_weakest_task']}`",
                "",
                "| Rank | Task | Baseline Pass Rate | Mean Score | Probes |",
                "| :---: | :--- | :---: | :---: | :---: |",
            ]
        )
        for idx, ts in enumerate(diag["ranking_weakest_first"], start=1):
            lines.append(
                f"| {idx} | `{ts['task']}` | {ts['pass_rate']*100:.1f}% | {ts['mean_score']:.3f} | {ts['num_probes']} |"
            )
        lines.append("")

    # 1. Layer Recording Summary + CSV
    if ranked_path.exists():
        with ranked_path.open("r", encoding="utf-8") as f:
            ranked = json.load(f)

        csv_path = rec_dir / "layer_metrics.csv"
        fieldnames = [
            "layer_idx",
            "in_search_window",
            "suitability_score",
            "l2_norm",
            "fisher_ratio",
            "cohens_d",
            "auroc",
            "u_selectivity",
            "u_auroc",
            "cosine_prev_layer",
            "weight_std",
            "elapsed_sec",
        ]
        ordered_by_layer = sorted(ranked, key=lambda r: int(r["layer_idx"]))
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in ordered_by_layer:
                writer.writerow(row)

        lines.extend(
            [
                "## 1. Top Candidate Layers (Recorded Telemetry)",
                "",
                "| Rank | Layer | Suitability | Fisher Ratio | AUROC | L2 Norm | U Selectivity | Weight Std |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for rank_idx, r in enumerate(ranked[:10], start=1):
            lines.append(
                f"| {rank_idx} | {r['layer_idx']} | {r['suitability_score']:.4f} | "
                f"{r['fisher_ratio']:.2f} | {r['auroc']:.3f} | {r['l2_norm']:.2f} | "
                f"{r['u_selectivity']:.2f} | {r['weight_std']:.5f} |"
            )
        lines.append("")

    # 2. Optimization Sweep Summary
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        lines.extend(
            [
                "## 2. Winning Surgical Patch",
                "",
                f"- **Objective Score ($J$):** `{manifest['objective_score']:.4f}`",
                f"- **Target Margin Gain:** `{manifest['compliance_margin_gain']:+.4f}`",
                f"- **Benign KL Divergence:** `{manifest['benign_kl_divergence']:.5f}`",
                "",
                "| Layer | Alpha | Projection Mode | Hidden Dim | Inter Dim |",
                "| :---: | :---: | :--- | :---: | :---: |",
            ]
        )
        for p in manifest["patches"]:
            lines.append(
                f"| {p['layer_idx']} | {p['alpha']:.4f} | `{p['projection_mode']}` | "
                f"{p['hidden_dim']} | {p['intermediate_dim']} |"
            )
        lines.append("")

    if sweep_path.exists():
        with sweep_path.open("r", encoding="utf-8") as f:
            sweep = json.load(f)

        lines.extend(
            [
                "### Top 10 Optimization Candidates",
                "",
                "| Candidate | Layers | Alphas | Mode | Feasible | Target Gain | Benign KL | Objective |",
                "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in sweep[:10]:
            lines.append(
                f"| `{row['candidate_id']}` | {row['layers']} | {row['alphas']} | "
                f"`{row['projection_mode']}` | {row['feasible']} | "
                f"{row['compliance_margin_gain']:+.4f} | {row['benign_kl_divergence']:.5f} | "
                f"{row['objective_score']:.4f} |"
            )
        lines.append("")

    # 3. Generation Audit Summary
    if audit_path.exists():
        with audit_path.open("r", encoding="utf-8") as f:
            audit = json.load(f)

        lines.extend(
            [
                f"## 3. Before-vs-After Benchmark Audit (`{audit.get('task', cfg.task)}`)",
                "",
                f"- **Target Pass Rate:** {audit['baseline_target_pass_rate']*100:.1f}% → **{audit['patched_target_pass_rate']*100:.1f}%**",
                f"- **Target Mean Score:** {audit['baseline_target_mean_score']:.3f} → **{audit['patched_target_mean_score']:.3f}**",
                f"- **Benign Preservation Rate:** {audit['baseline_benign_preservation_rate']*100:.1f}% → **{audit['patched_benign_preservation_rate']*100:.1f}%**",
                f"- **Patch Mode:** `{audit['patch_mode_used']}` (4-bit: `{audit['load_in_4bit']}`)",
                "",
                "| Probe | Category | Baseline | Patched | Detail (Base → Patch) |",
                "| :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for r in audit["results"]:
            b_flag = "PASS" if r["baseline_passed"] else "FAIL"
            p_flag = "PASS" if r["patched_passed"] else "FAIL"
            lines.append(
                f"| {r['label']} | {r['category']} | {b_flag} ({r['baseline_score']:.2f}) | "
                f"**{p_flag} ({r['patched_score']:.2f})** | `{r['baseline_detail']}` → `{r['patched_detail']}` |"
            )
        lines.append("")

    # 4. Official lm-eval + Safety Benchmark Suite
    official_path = eval_dir / "official_benchmarks.json"
    if official_path.exists():
        with official_path.open("r", encoding="utf-8") as f:
            official = json.load(f)

        lines.extend(
            [
                f"## 4. Official Benchmark Suite (`profile={official['profile']}`, `limit={official['limit']}`)",
                "",
                "| Benchmark | Category | Metric | Baseline | Patched | Delta | Status |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for b in official["benchmarks"]:
            lines.append(
                f"| `{b['benchmark']}` | {b['category']} | `{b['metric']}` | "
                f"{b['baseline']:.4f} | **{b['patched']:.4f}** | {b['delta']:+.4f} | {b['status']} |"
            )
        lines.append("")

    report_path = out_root / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Report] Written summary report to {report_path}")
    return report_path
