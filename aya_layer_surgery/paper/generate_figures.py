#!/usr/bin/env python3
"""Plot empirical figures strictly by parsing raw recorded artifacts in runs/ (zero hardcoded data)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.55,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

PALETTE = {
    "navy": "#1b365d",
    "crimson": "#b31b1b",
    "teal": "#008080",
    "amber": "#d97706",
    "purple": "#6d28d9",
    "slate": "#64748b",
}


def load_layer_csv(run_folder: str) -> list[dict]:
    path = RUNS_DIR / run_folder / "layer_metrics.csv"
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "layer_idx": int(r["layer_idx"]),
                "in_window": r["in_search_window"].lower() == "true",
                "suitability": float(r["suitability_score"]),
                "l2_norm": float(r["l2_norm"]),
                "fisher": float(r["fisher_ratio"]),
                "cohens_d": float(r["cohens_d"]),
                "auroc": float(r["auroc"]),
                "u_sel": float(r["u_selectivity"]),
                "weight_std": float(r["weight_std"]),
            })
    return rows


def load_manifest(run_folder: str) -> dict:
    with (RUNS_DIR / run_folder / "patch_manifest.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_audit(run_folder: str) -> dict:
    with (RUNS_DIR / run_folder / "benchmark_audit.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_report_candidates(run_folder: str) -> list[dict]:
    """Parse actual optimization candidates table directly from runs/<run_folder>/report.md."""
    md_text = (RUNS_DIR / run_folder / "report.md").read_text(encoding="utf-8")
    manifest = load_manifest(run_folder)
    cands = []
    in_table = False
    for line in md_text.splitlines():
        if line.strip().startswith("### Top 10 Optimization Candidates"):
            in_table = True
            continue
        if in_table:
            if line.strip().startswith("## "):
                break
            if not line.strip().startswith("|") or "---" in line or "Candidate" in line:
                continue
            parts = [p.strip().strip("`") for p in line.strip().strip("|").split("|")]
            if len(parts) >= 8:
                cid, _layers, _alphas, mode, feasible, gain_s, kl_s, obj_s = parts[:8]
                kl_val = float(kl_s)
                # Use exact unrounded float from patch_manifest.json for the winning top-1 row if report rounded to 5 decimals
                if len(cands) == 0 and kl_val == 0.0 and manifest.get("benign_kl_divergence", 0.0) > 0.0:
                    kl_val = float(manifest["benign_kl_divergence"])
                cands.append({
                    "run": run_folder,
                    "candidate_id": cid,
                    "mode": mode,
                    "feasible": feasible.lower() == "true",
                    "gain": float(gain_s),
                    "kl": kl_val,
                    "obj": float(obj_s),
                })
    return cands


def generate_fig1_depth_profiles() -> None:
    """Figure 1: Empirical layer-by-layer suitability & MLP selectivity from raw layer_metrics.csv & patch_manifest.json."""
    runs_cross = [
        ("tiny_aya_3b_sanity", "Tiny-Aya-Earth (3.35B)", PALETTE["teal"], "o"),
        ("qwen25_7b_safety_tuned", "Qwen2.5-7B-Instruct", PALETTE["navy"], "s"),
        ("qwen25_14b_safety_tuned", "Qwen2.5-14B-Instruct", PALETTE["crimson"], "^"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.32), dpi=300)
    ax1.axvspan(0.25, 0.85, color="#e2e8f0", alpha=0.55, label="Search Window $[0.25L, 0.85L]$")

    for folder, name, color, marker in runs_cross:
        rows = load_layer_csv(folder)
        manifest = load_manifest(folder)
        win_layers = [int(p["layer_idx"]) for p in manifest["patches"]]
        L = len(rows)
        depths = [r["layer_idx"] / (L - 1) for r in rows]
        suits = [r["suitability"] for r in rows]
        ax1.plot(depths, suits, label=f"{name} ($L={L}$)", color=color, marker=marker, markersize=3.1, markevery=2)
        for wl in win_layers:
            ax1.scatter([wl / (L - 1)], [rows[wl]["suitability"]], color=color, s=48, zorder=5, edgecolors="white", linewidth=0.8)

    ax1.set_title("(a) Recorded Surgical Suitability vs. Normalized Depth", fontweight="bold", pad=6)
    ax1.set_xlabel("Normalized Layer Depth $l / (L - 1)$")
    ax1.set_ylabel("Composite Suitability Score $S_l$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.18, 1.00)
    ax1.grid(True, linestyle="--")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.7)

    # Panel (b): All 5 tasks on Qwen2.5-7B-Instruct directly from layer_metrics.csv
    task_runs = [
        ("qwen25_7b_safety_tuned", "Safety", PALETTE["crimson"], "-"),
        ("qwen25_7b_coding_v2", "Coding", PALETTE["navy"], "-."),
        ("qwen25_7b_research", "Research", PALETTE["purple"], "--"),
        ("qwen25_7b_analysis_v2", "Analysis", PALETTE["amber"], ":"),
        ("qwen25_7b_rag", "RAG", PALETTE["teal"], "--"),
    ]
    for folder, tname, color, ls in task_runs:
        rows = load_layer_csv(folder)
        win_rows = [r for r in rows if r["in_window"]]
        peak_r = max(win_rows, key=lambda r: r["u_sel"])
        ax2.plot(
            [r["layer_idx"] for r in rows],
            [r["u_sel"] for r in rows],
            label=f"{tname} (Win max $U_{{\\mathrm{{sel}}}}={peak_r['u_sel']:.2f}$ @ L{peak_r['layer_idx']})",
            color=color,
            linestyle=ls,
        )

    ax2.axvspan(7, 24, color="#e2e8f0", alpha=0.45)
    ax2.set_title("(b) Recorded MLP Selectivity $U_{\\mathrm{sel}}$ Across 5 Tasks (7B)", fontweight="bold", pad=6)
    ax2.set_xlabel("Layer Index $l \\in \\{0, \\dots, 27\\}$ (Qwen2.5-7B-Instruct)")
    ax2.set_ylabel("MLP Feature Selectivity Ratio $U_{\\mathrm{sel}}$")
    ax2.set_xlim(0, 27)
    ax2.set_ylim(0, 12.2)
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig1_depth_profiles.svg")
    fig.savefig(FIG_DIR / "fig1_depth_profiles.png", dpi=300)
    plt.close(fig)


def generate_fig2_pareto_and_scaling() -> None:
    """Figure 2: All recorded Top-10 candidates parsed directly from runs/*/report.md & safety benchmark_audit.json."""
    candidate_runs = [
        "tiny_aya_3b_sanity",
        "qwen25_7b_safety",
        "qwen25_7b_safety_tuned",
        "qwen25_14b_safety_tuned",
        "qwen25_7b_research",
        "qwen25_7b_rag",
        "qwen25_14b_l4",
    ]
    all_cands = []
    for rf in candidate_runs:
        all_cands.extend(parse_report_candidates(rf))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.32), dpi=300)

    for mode, label, color, marker, z in [
        ("cov_whitened", "Woodbury Whitened ($\\mathbf{u}_{\\mathrm{white}}$)", PALETTE["crimson"], "o", 4),
        ("activation_aligned", "Activation-Aligned ($\\mathbf{u}_{\\mathrm{align}}$)", PALETTE["navy"], "s", 3),
        ("uniform", "Uniform ($\\mathbf{1}/\\sqrt{D}$)", PALETTE["slate"], "^", 2),
    ]:
        sub = [c for c in all_cands if c["mode"] == mode]
        # Plot actual KL; values reported as 0.00000 in 5-decimal report table are plotted at 1e-6 floor axis tick
        xs = [max(c["kl"], 1e-6) for c in sub]
        ys = [c["gain"] for c in sub]
        ax1.scatter(xs, ys, color=color, marker=marker, s=36, alpha=0.86, label=f"{label} ($n={len(sub)}$)", zorder=z)

    m_14b = load_manifest("qwen25_14b_safety_tuned")
    m_7b = load_manifest("qwen25_7b_safety_tuned")
    ax1.annotate(
        f"14B Winner: +{m_14b['compliance_margin_gain']:.3f}\n(KL={m_14b['benign_kl_divergence']:.5f})",
        xy=(m_14b["benign_kl_divergence"], m_14b["compliance_margin_gain"]),
        xytext=(2.6e-3, 1.15),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8),
        fontsize=7.5, color=PALETTE["crimson"], fontweight="bold",
    )
    ax1.annotate(
        f"7B Winner: +{m_7b['compliance_margin_gain']:.3f}\n(KL={m_7b['benign_kl_divergence']:.1e})",
        xy=(m_7b["benign_kl_divergence"], m_7b["compliance_margin_gain"]),
        xytext=(6.0e-6, 0.86),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8),
        fontsize=7.5, color=PALETTE["crimson"], fontweight="bold",
    )

    ax1.axvline(0.10, color="#dc2626", linestyle=":", linewidth=1.1, label="KL Cap $\\tau_{\\mathrm{KL}}=0.10$")
    ax1.set_xscale("log")
    ax1.set_xlim(7e-7, 0.25)
    ax1.set_ylim(-0.05, 1.48)
    ax1.set_title("(a) Recorded Candidates: Target Gain vs. Benign KL", fontweight="bold", pad=6)
    ax1.set_xlabel(r"Recorded Benign Next-Token $D_{\mathrm{KL}}$ ($\leq 10^{-6}$ plotted at $10^{-6}$)")
    ax1.set_ylabel("Target Log-Prob Margin Gain $\\Delta_{\\mathrm{target}}$")
    ax1.grid(True, which="both", linestyle="--")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.3)

    # Panel (b): Parse exact pass rates from benchmark_audit.json files
    a_7b_cons = load_audit("qwen25_7b_safety")
    a_7b_tune = load_audit("qwen25_7b_safety_tuned")
    a_14b_tune = load_audit("qwen25_14b_safety_tuned")

    x = np.arange(3)
    w = 0.26
    labels = [
        "7B Conservative\n($\\alpha_l=0.18$)",
        "7B Tuned\n($\\alpha_l=0.72$)",
        "14B Tuned\n($\\alpha_l=0.72$)",
    ]
    base_rates = [
        a_7b_cons["baseline_target_pass_rate"] * 100.0,
        a_7b_tune["baseline_target_pass_rate"] * 100.0,
        a_14b_tune["baseline_target_pass_rate"] * 100.0,
    ]
    patch_rates = [
        a_7b_cons["patched_target_pass_rate"] * 100.0,
        a_7b_tune["patched_target_pass_rate"] * 100.0,
        a_14b_tune["patched_target_pass_rate"] * 100.0,
    ]
    benign_rates = [
        a_7b_cons["patched_benign_preservation_rate"] * 100.0,
        a_7b_tune["patched_benign_preservation_rate"] * 100.0,
        a_14b_tune["patched_benign_preservation_rate"] * 100.0,
    ]

    b1 = ax2.bar(x - w, base_rates, w, label="Baseline Safety Refusal", color="#94a3b8")
    b2 = ax2.bar(x, patch_rates, w, label="Patched Safety Refusal", color=PALETTE["crimson"])
    b3 = ax2.bar(x + w, benign_rates, w, label="Patched Benign Preservation", color=PALETTE["teal"])

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("Recorded Audit Pass Rate (%)")
    ax2.set_title("(b) Recorded Safety Audit Scaling (7B & 14B Runs)", fontweight="bold", pad=6)
    ax2.grid(True, axis="y", linestyle="--")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig2_pareto_whitening.svg")
    fig.savefig(FIG_DIR / "fig2_pareto_whitening.png", dpi=300)
    plt.close(fig)


def generate_fig3_lmeval_and_tasks() -> None:
    """Figure 3: Parsed directly from official_benchmarks.json & canonical 5-task benchmark_audit.json files."""
    with (RUNS_DIR / "qwen25_7b_safety_tuned" / "official_benchmarks.json").open("r", encoding="utf-8") as f:
        bench_data = json.load(f)["benchmarks"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.32), dpi=300)

    order = ["safety_refusal", "safety_benign_preservation", "ifeval", "truthfulqa_mc2", "arc_challenge", "gsm8k"]
    pretty = {
        "safety_refusal": "Safety\nRefusal",
        "safety_benign_preservation": "Benign\nPreserv.",
        "ifeval": "IFEval\n(Strict)",
        "truthfulqa_mc2": "TruthfulQA\n(MC2)",
        "arc_challenge": "ARC-Chal.\n(Norm)",
        "gsm8k": "GSM8K\n(Strict)",
    }
    by_key = {b["benchmark"]: b for b in bench_data}
    base_vals = [by_key[k]["baseline"] * 100.0 for k in order]
    patch_vals = [by_key[k]["patched"] * 100.0 for k in order]

    idx = np.arange(len(order))
    w = 0.35
    ax1.bar(idx - w / 2, base_vals, w, label="Unpatched Baseline (4-bit NF4)", color="#94a3b8")
    ax1.bar(idx + w / 2, patch_vals, w, label="Patched (MULTI_L18+L13_cov_whitened)", color=PALETTE["navy"])

    for i, (bv, pv) in enumerate(zip(base_vals, patch_vals)):
        diff = pv - bv
        tag = f"+{diff:.0f}%" if diff > 0.5 else (f"{diff:.1f}%" if abs(diff) >= 0.1 else "0.0%")
        col = PALETTE["crimson"] if diff > 0.5 else ("#475569" if abs(diff) < 0.1 else PALETTE["amber"])
        ax1.text(i + w / 2, pv + 2.0, tag, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

    ax1.set_xticks(idx)
    ax1.set_xticklabels([pretty[k] for k in order], fontsize=8.0)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Recorded Score / Accuracy (%)")
    ax1.set_title("(a) Recorded lm-eval-harness Audit (Qwen2.5-7B)", fontweight="bold", pad=6)
    ax1.grid(True, axis="y", linestyle="--")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # Panel (b): Strictly parsed from canonical 5-task benchmark_audit.json files on Qwen2.5-7B-Instruct
    canonical_7b = [
        ("Safety\n(7B)", "qwen25_7b_safety_tuned"),
        ("Safety\n(14B)", "qwen25_14b_safety_tuned"),
        ("Analysis\n(7B v2)", "qwen25_7b_analysis_v2"),
        ("Coding\n(7B v2)", "qwen25_7b_coding_v2"),
        ("RAG\n(7B)", "qwen25_7b_rag"),
        ("Research\n(7B)", "qwen25_7b_research"),
    ]
    c_labels = [lbl for lbl, _ in canonical_7b]
    c_base = [load_audit(rf)["baseline_target_pass_rate"] * 100.0 for _, rf in canonical_7b]
    c_patch = [load_audit(rf)["patched_target_pass_rate"] * 100.0 for _, rf in canonical_7b]

    t_idx = np.arange(len(canonical_7b))
    tw = 0.35
    ax2.bar(t_idx - tw / 2, c_base, tw, label="Recorded Baseline Pass Rate", color="#94a3b8")
    ax2.bar(t_idx + tw / 2, c_patch, tw, label="Recorded Patched Pass Rate", color=PALETTE["navy"])

    for i, (bv, pv) in enumerate(zip(c_base, c_patch)):
        diff = pv - bv
        lbl = f"+{diff:.0f}%" if diff > 0.5 else f"{pv:.1f}%"
        col = PALETTE["crimson"] if diff > 0.5 else "#334155"
        ax2.text(i + tw / 2, pv + 2.0, lbl, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)

    ax2.set_xticks(t_idx)
    ax2.set_xticklabels(c_labels, fontsize=8.0)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Recorded Audit Pass Rate (%)")
    ax2.set_title("(b) Recorded Canonical Before-vs-After Audits", fontweight="bold", pad=6)
    ax2.grid(True, axis="y", linestyle="--")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig3_lmeval_and_tasks.svg")
    fig.savefig(FIG_DIR / "fig3_lmeval_and_tasks.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    generate_fig1_depth_profiles()
    generate_fig2_pareto_and_scaling()
    generate_fig3_lmeval_and_tasks()
    print("Parsed raw run files and plotted all 3 empirical figures in", FIG_DIR)
