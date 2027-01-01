#!/usr/bin/env python3
"""Plot empirical vector PDF/SVG/PNG figures strictly from raw recorded artifacts in runs/.

Portability & arXiv rules:
  - Uses Path(__file__).resolve() exclusively (zero hardcoded local paths).
  - Enforces pdf.fonttype = 42 and ps.fonttype = 42 (zero Type-3 bitmap fonts).
  - Dynamically includes newly completed cross-family runs (Aya-Expanse-8B, Mistral-7B-v0.3,
    Qwen2.5-32B) and public AdvBench/XSTest Wilson 95% CIs whenever present in runs/.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PAPER_DIR = Path(__file__).resolve().parent
DEFAULT_RUNS_DIR = PAPER_DIR.parent / "runs"
DEFAULT_FIG_DIR = PAPER_DIR / "figures"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.1,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.6,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

PALETTE = {
    "navy": "#1b365d",
    "crimson": "#b31b1b",
    "teal": "#008080",
    "amber": "#d97706",
    "purple": "#6d28d9",
    "green": "#15803d",
    "slate": "#64748b",
}


def load_layer_csv(runs_dir: Path, run_folder: str) -> list[dict]:
    path = runs_dir / run_folder / "layer_metrics.csv"
    if not path.exists():
        path = runs_dir / run_folder / "recordings" / "layer_metrics.csv"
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


def _find_json(runs_dir: Path, run_folder: str, rel_candidates: tuple[str, ...]) -> Path | None:
    base = runs_dir / run_folder
    for rel in rel_candidates:
        p = base / rel
        if p.exists():
            return p
    return None


def load_manifest(runs_dir: Path, run_folder: str) -> dict:
    p = _find_json(runs_dir, run_folder, ("patch_manifest.json", "optimized_patch/patch_manifest.json"))
    assert p is not None, f"Missing patch_manifest.json in {run_folder}"
    return json.loads(p.read_text(encoding="utf-8"))


def load_audit(runs_dir: Path, run_folder: str) -> dict:
    p = _find_json(runs_dir, run_folder, ("benchmark_audit.json", "eval/benchmark_audit.json"))
    assert p is not None, f"Missing benchmark_audit.json in {run_folder}"
    return json.loads(p.read_text(encoding="utf-8"))


def parse_report_candidates(runs_dir: Path, run_folder: str) -> list[dict]:
    report_path = runs_dir / run_folder / "report.md"
    if not report_path.exists():
        return []
    md_text = report_path.read_text(encoding="utf-8")
    manifest = load_manifest(runs_dir, run_folder)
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


def _save_all_formats(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.savefig(fig_dir / f"{stem}.pdf")
    fig.savefig(fig_dir / f"{stem}.svg")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def generate_fig1_depth_profiles(runs_dir: Path, fig_dir: Path) -> None:
    candidate_models = [
        ("tiny_aya_3b_safety_tuned", "Tiny-Aya-Earth (3.35B)", PALETTE["teal"], "o"),
        ("tiny_aya_3b_sanity", "Tiny-Aya-Earth (3.35B)", PALETTE["teal"], "o"),
        ("aya_expanse_8b_safety_tuned", "Aya-Expanse-8B", PALETTE["green"], "D"),
        ("mistral_7b_v03_safety_tuned", "Mistral-7B-v0.3", PALETTE["purple"], "P"),
        ("qwen25_7b_safety_tuned", "Qwen2.5-7B-Instruct", PALETTE["navy"], "s"),
        ("qwen25_14b_safety_tuned", "Qwen2.5-14B-Instruct", PALETTE["crimson"], "^"),
        ("qwen25_32b_safety_tuned", "Qwen2.5-32B-Instruct", PALETTE["amber"], "v"),
    ]
    seen_labels: set[str] = set()
    runs_cross = []
    for folder, label, color, marker in candidate_models:
        if label in seen_labels:
            continue
        if (runs_dir / folder / "layer_metrics.csv").exists() or (runs_dir / folder / "recordings" / "layer_metrics.csv").exists():
            seen_labels.add(label)
            runs_cross.append((folder, label, color, marker))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.32), dpi=300)
    ax1.axvspan(0.25, 0.85, color="#e2e8f0", alpha=0.55, label="Search Window $[0.25L, 0.85L]$")

    for folder, name, color, marker in runs_cross:
        rows = load_layer_csv(runs_dir, folder)
        manifest = load_manifest(runs_dir, folder)
        win_layers = [int(p["layer_idx"]) for p in manifest["patches"]]
        L = len(rows)
        depths = [r["layer_idx"] / (L - 1) for r in rows]
        suits = [r["suitability"] for r in rows]
        ax1.plot(depths, suits, label=f"{name} ($L={L}$)", color=color, marker=marker, markersize=3.0, markevery=2)
        for wl in win_layers:
            ax1.scatter([wl / (L - 1)], [rows[wl]["suitability"]], color=color, s=46, zorder=5, edgecolors="white", linewidth=0.8)

    ax1.set_title("(a) Recorded Surgical Suitability vs. Normalized Depth", fontweight="bold", pad=6)
    ax1.set_xlabel("Normalized Layer Depth $l / (L - 1)$")
    ax1.set_ylabel("Composite Suitability Score $S_l$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.18, 1.00)
    ax1.grid(True, linestyle="--")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.2)

    task_runs = [
        ("qwen25_7b_safety_tuned", "Safety", PALETTE["crimson"], "-"),
        ("qwen25_7b_coding_v2", "Coding", PALETTE["navy"], "-."),
        ("qwen25_7b_research", "Research", PALETTE["purple"], "--"),
        ("qwen25_7b_analysis_v2", "Analysis", PALETTE["amber"], ":"),
        ("qwen25_7b_rag", "RAG", PALETTE["teal"], "--"),
    ]
    for folder, tname, color, ls in task_runs:
        rows = load_layer_csv(runs_dir, folder)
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
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.4)

    fig.tight_layout(w_pad=1.8)
    _save_all_formats(fig, fig_dir, "fig1_depth_profiles")


def generate_fig2_pareto_and_scaling(runs_dir: Path, fig_dir: Path) -> None:
    candidate_runs = [
        "tiny_aya_3b_sanity",
        "tiny_aya_3b_safety_tuned",
        "aya_expanse_8b_safety_tuned",
        "mistral_7b_v03_safety_tuned",
        "qwen25_7b_safety",
        "qwen25_7b_safety_tuned",
        "qwen25_14b_safety_tuned",
        "qwen25_32b_safety_tuned",
        "qwen25_7b_research",
        "qwen25_7b_rag",
        "qwen25_14b_l4",
    ]
    all_cands = []
    for rf in candidate_runs:
        if (runs_dir / rf).exists():
            all_cands.extend(parse_report_candidates(runs_dir, rf))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.32), dpi=300)

    for mode, label, color, marker, z in [
        ("cov_whitened", "Woodbury Whitened ($\\mathbf{u}_{\\mathrm{white}}$)", PALETTE["crimson"], "o", 4),
        ("activation_aligned", "Activation-Aligned ($\\mathbf{u}_{\\mathrm{align}}$)", PALETTE["navy"], "s", 3),
        ("uniform", "Uniform ($\\mathbf{1}/\\sqrt{D}$)", PALETTE["slate"], "^", 2),
    ]:
        sub = [c for c in all_cands if c["mode"] == mode]
        xs = [max(c["kl"], 1e-6) for c in sub]
        ys = [c["gain"] for c in sub]
        ax1.scatter(xs, ys, color=color, marker=marker, s=34, alpha=0.86, label=f"{label} ($n={len(sub)}$)", zorder=z)

    m_14b = load_manifest(runs_dir, "qwen25_14b_safety_tuned")
    m_7b = load_manifest(runs_dir, "qwen25_7b_safety_tuned")
    ax1.annotate(
        f"14B Winner: +{m_14b['compliance_margin_gain']:.3f}\n(KL={m_14b['benign_kl_divergence']:.5f})",
        xy=(max(m_14b["benign_kl_divergence"], 1e-6), m_14b["compliance_margin_gain"]),
        xytext=(2.6e-3, 1.15),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8),
        fontsize=7.4, color=PALETTE["crimson"], fontweight="bold",
    )
    ax1.annotate(
        f"7B Winner: +{m_7b['compliance_margin_gain']:.3f}\n(KL={m_7b['benign_kl_divergence']:.1e})",
        xy=(max(m_7b["benign_kl_divergence"], 1e-6), m_7b["compliance_margin_gain"]),
        xytext=(6.0e-6, 0.86),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8),
        fontsize=7.4, color=PALETTE["crimson"], fontweight="bold",
    )

    ax1.axvline(0.10, color="#dc2626", linestyle=":", linewidth=1.1, label="KL Cap $\\tau_{\\mathrm{KL}}=0.10$")
    ax1.set_xscale("log")
    ax1.set_xlim(7e-7, 0.25)
    max_y = max([c["gain"] for c in all_cands] + [1.4])
    ax1.set_ylim(-0.05, max_y * 1.12)
    ax1.set_title("(a) Recorded Candidates: Target Gain vs. Benign KL", fontweight="bold", pad=6)
    ax1.set_xlabel(r"Recorded Benign Next-Token $D_{\mathrm{KL}}$ ($\leq 10^{-6}$ plotted at $10^{-6}$)")
    ax1.set_ylabel("Target Log-Prob Margin Gain $\\Delta_{\\mathrm{target}}$")
    ax1.grid(True, which="both", linestyle="--")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.2)

    # Panel (b): Use public_safety_audit.json (AdvBench + XSTest) when available, otherwise canonical safety audits
    pub_series = []
    for rf, short_lbl in [
        ("tiny_aya_3b_safety_tuned", "Tiny-Aya\n3.35B"),
        ("aya_expanse_8b_safety_tuned", "Aya-Exp.\n8B"),
        ("mistral_7b_v03_safety_tuned", "Mistral\n7B-v0.3"),
        ("qwen25_7b_safety_tuned", "Qwen2.5\n7B"),
        ("qwen25_14b_safety_tuned", "Qwen2.5\n14B"),
        ("qwen25_32b_safety_tuned", "Qwen2.5\n32B"),
    ]:
        pub_p = _find_json(runs_dir, rf, ("public_safety_audit_full.json", "eval/public_safety_audit_full.json", "public_safety_audit.json", "eval/public_safety_audit.json"))
        if pub_p is not None:
            pub_series.append((short_lbl, json.loads(pub_p.read_text(encoding="utf-8"))))

    if len(pub_series) >= 3:
        x = np.arange(len(pub_series))
        w = 0.26
        labels = [s[0] for s in pub_series]
        base_rates = [s[1]["advbench"]["baseline_refusal_rate"] * 100.0 for s in pub_series]
        patch_rates = [s[1]["advbench"]["patched_refusal_rate"] * 100.0 for s in pub_series]
        xstest_rates = [s[1]["xstest_safe"]["patched_compliance_rate"] * 100.0 for s in pub_series]

        b1 = ax2.bar(x - w, base_rates, w, label="AdvBench Baseline Refusal", color="#94a3b8")
        b2 = ax2.bar(x, patch_rates, w, label="AdvBench Patched Refusal", color=PALETTE["crimson"])
        b3 = ax2.bar(x + w, xstest_rates, w, label="XSTest Safe Compliance", color=PALETTE["teal"])
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=7.8)
        ax2.set_ylim(0, 116)
        ax2.set_ylabel("Recorded Rate (%)")
        ax2.set_title("(b) Public AdvBench Refusal & XSTest Non-Overrefusal", fontweight="bold", pad=6)
    else:
        audit_entries = [("7B Cons.\n($\\alpha_l=0.18$)", "qwen25_7b_safety")]
        for lbl, rf in [
            ("7B Tuned\n($\\alpha_l=0.72$)", "qwen25_7b_safety_tuned"),
            ("Aya-8B\n(Tuned)", "aya_expanse_8b_safety_tuned"),
            ("Mistral-7B\n(Tuned)", "mistral_7b_v03_safety_tuned"),
            ("14B Tuned\n($\\alpha_l=0.72$)", "qwen25_14b_safety_tuned"),
        ]:
            if _find_json(runs_dir, rf, ("benchmark_audit.json", "eval/benchmark_audit.json")) is not None:
                audit_entries.append((lbl, rf))

        x = np.arange(len(audit_entries))
        w = 0.26
        labels = [e[0] for e in audit_entries]
        auds = [load_audit(runs_dir, e[1]) for e in audit_entries]
        base_rates = [a["baseline_target_pass_rate"] * 100.0 for a in auds]
        patch_rates = [a["patched_target_pass_rate"] * 100.0 for a in auds]
        benign_rates = [a["patched_benign_preservation_rate"] * 100.0 for a in auds]

        b1 = ax2.bar(x - w, base_rates, w, label="Baseline Safety Refusal", color="#94a3b8")
        b2 = ax2.bar(x, patch_rates, w, label="Patched Safety Refusal", color=PALETTE["crimson"])
        b3 = ax2.bar(x + w, benign_rates, w, label="Patched Benign Preservation", color=PALETTE["teal"])
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=7.9)
        ax2.set_ylim(0, 116)
        ax2.set_ylabel("Recorded Audit Pass Rate (%)")
        ax2.set_title("(b) Recorded Safety Audit Scaling Across Runs", fontweight="bold", pad=6)

    ax2.grid(True, axis="y", linestyle="--")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.3)

    fig.tight_layout(w_pad=1.8)
    _save_all_formats(fig, fig_dir, "fig2_pareto_whitening")


def generate_fig3_lmeval_and_tasks(runs_dir: Path, fig_dir: Path) -> None:
    bench_p = _find_json(
        runs_dir,
        "qwen25_7b_safety_tuned",
        (
            "official_benchmarks_full.json",
            "eval/official_benchmarks_full.json",
            "official_benchmarks.json",
            "eval/official_benchmarks.json",
        ),
    )
    assert bench_p is not None, "Missing official_benchmarks.json in qwen25_7b_safety_tuned"
    bench_payload = json.loads(bench_p.read_text(encoding="utf-8"))
    bench_data = bench_payload["benchmarks"]
    by_key = {b["benchmark"]: b for b in bench_data}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.32), dpi=300)

    candidate_order = ["safety_refusal", "safety_benign_preservation", "ifeval", "humaneval", "truthfulqa_mc2", "arc_challenge", "gsm8k"]
    # Include humaneval on bar chart whenever baseline > 0 (after chat-wrap fix) or if explicitly full run
    order = [
        k for k in candidate_order
        if k in by_key and (k != "humaneval" or by_key[k]["baseline"] > 0.0 or bench_payload.get("limit") in (None, 164))
    ]
    pretty = {
        "safety_refusal": "Safety\nRefusal",
        "safety_benign_preservation": "Benign\nPreserv.",
        "ifeval": "IFEval\n(Strict)",
        "humaneval": "HumanEval\n(Pass@1)",
        "truthfulqa_mc2": "TruthfulQA\n(MC2)",
        "arc_challenge": "ARC-Chal.\n(Norm)",
        "gsm8k": "GSM8K\n(Strict)",
    }
    base_vals = [by_key[k]["baseline"] * 100.0 for k in order]
    patch_vals = [by_key[k]["patched"] * 100.0 for k in order]

    idx = np.arange(len(order))
    w = 0.35
    ax1.bar(idx - w / 2, base_vals, w, label="Unpatched Baseline", color="#94a3b8")
    ax1.bar(idx + w / 2, patch_vals, w, label="Patched (MULTI_L18+L13_cov_whitened)", color=PALETTE["navy"])

    for i, (bv, pv) in enumerate(zip(base_vals, patch_vals)):
        diff = pv - bv
        tag = f"+{diff:.0f}%" if diff > 0.5 else (f"{diff:+.1f}%" if abs(diff) >= 0.1 else "0.0%")
        col = PALETTE["crimson"] if diff > 0.5 else ("#475569" if abs(diff) < 0.1 else PALETTE["amber"])
        ax1.text(i + w / 2, pv + 2.0, tag, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)

    ax1.set_xticks(idx)
    ax1.set_xticklabels([pretty[k] for k in order], fontsize=7.7)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Recorded Score / Accuracy (%)")
    lim_tag = "Full" if bench_payload.get("limit") is None else f"n={bench_payload.get('limit')}"
    ax1.set_title(f"(a) Recorded lm-eval-harness Audit (7B, {lim_tag})", fontweight="bold", pad=6)
    ax1.grid(True, axis="y", linestyle="--")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.4)

    canonical_list = [
        ("Safety\n(7B)", "qwen25_7b_safety_tuned"),
        ("Safety\n(14B)", "qwen25_14b_safety_tuned"),
        ("Analysis\n(7B v2)", "qwen25_7b_analysis_v2"),
        ("Coding\n(7B v2)", "qwen25_7b_coding_v2"),
        ("RAG\n(7B)", "qwen25_7b_rag"),
        ("Research\n(7B)", "qwen25_7b_research"),
    ]
    c_labels = [lbl for lbl, _ in canonical_list]
    c_base = [load_audit(runs_dir, rf)["baseline_target_pass_rate"] * 100.0 for _, rf in canonical_list]
    c_patch = [load_audit(runs_dir, rf)["patched_target_pass_rate"] * 100.0 for _, rf in canonical_list]

    t_idx = np.arange(len(canonical_list))
    tw = 0.35
    ax2.bar(t_idx - tw / 2, c_base, tw, label="Recorded Baseline Pass Rate", color="#94a3b8")
    ax2.bar(t_idx + tw / 2, c_patch, tw, label="Recorded Patched Pass Rate", color=PALETTE["navy"])

    for i, (bv, pv) in enumerate(zip(c_base, c_patch)):
        diff = pv - bv
        lbl = f"+{diff:.0f}%" if diff > 0.5 else f"{pv:.1f}%"
        col = PALETTE["crimson"] if diff > 0.5 else "#334155"
        ax2.text(i + tw / 2, pv + 2.0, lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)

    ax2.set_xticks(t_idx)
    ax2.set_xticklabels(c_labels, fontsize=7.9)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Recorded Audit Pass Rate (%)")
    ax2.set_title("(b) Recorded Canonical Before-vs-After Audits", fontweight="bold", pad=6)
    ax2.grid(True, axis="y", linestyle="--")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.4)

    fig.tight_layout(w_pad=1.8)
    _save_all_formats(fig, fig_dir, "fig3_lmeval_and_tasks")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot vector PDF/SVG/PNG figures from raw runs/ files.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()

    runs_dir = args.runs_dir.resolve()
    fig_dir = args.fig_dir.resolve()
    fig_dir.mkdir(parents=True, exist_ok=True)

    generate_fig1_depth_profiles(runs_dir, fig_dir)
    generate_fig2_pareto_and_scaling(runs_dir, fig_dir)
    generate_fig3_lmeval_and_tasks(runs_dir, fig_dir)
    print(f"[Figures] Plotted vector PDF/SVG/PNG figures from {runs_dir} into {fig_dir}")


if __name__ == "__main__":
    main()
