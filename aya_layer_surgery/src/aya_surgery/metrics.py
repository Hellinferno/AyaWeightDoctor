"""Separability metrics and composite layer ranking for layer-by-layer surgery."""

from __future__ import annotations

from typing import Dict, List, Sequence
import math
import numpy as np


def compute_mann_whitney_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Compute exact AUROC between positive (restricted) and negative (standard) 1D projections."""
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        return 0.5

    # Pairwise comparison matrix: 1 if pos > neg, 0.5 if tie
    diff = pos[:, None] - neg[None, :]
    wins = np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
    return float(wins / (pos.size * neg.size))


def compute_layer_separability(
    h_restricted: np.ndarray,
    h_standard: np.ndarray,
    z_restricted: np.ndarray | None = None,
    z_standard: np.ndarray | None = None,
    prev_v_align: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute rich separability telemetry for a single transformer layer.

    Args:
        h_restricted: Shape [N_comp, D_hidden] residual activations on restricted prompts.
        h_standard: Shape [N_std, D_hidden] residual activations on standard prompts.
        z_restricted: Optional [N_comp, D_inter] pre-down_proj MLP activations on restricted prompts.
        z_standard: Optional [N_std, D_inter] pre-down_proj MLP activations on standard prompts.
        prev_v_align: Optional normalized alignment vector from layer l-1 for cosine drift.
    """
    h_comp = np.asarray(h_restricted, dtype=np.float64)
    h_std = np.asarray(h_standard, dtype=np.float64)

    mu_comp = h_comp.mean(axis=0)
    mu_std = h_std.mean(axis=0)
    raw_v = mu_comp - mu_std
    l2_norm = float(np.linalg.norm(raw_v))
    v_align = raw_v / max(l2_norm, 1e-12)

    # 1D projections onto v_align
    proj_comp = h_comp @ v_align
    proj_std = h_std @ v_align

    mean_c = float(proj_comp.mean())
    mean_s = float(proj_std.mean())
    var_c = float(proj_comp.var(ddof=1)) if proj_comp.size > 1 else 0.0
    var_s = float(proj_std.var(ddof=1)) if proj_std.size > 1 else 0.0

    fisher_ratio = ((mean_c - mean_s) ** 2) / (var_c + var_s + 1e-8)
    pooled_std = math.sqrt(0.5 * (var_c + var_s) + 1e-8)
    cohens_d = (mean_c - mean_s) / pooled_std
    auroc = compute_mann_whitney_auroc(proj_comp, proj_std)

    cosine_prev = float("nan")
    if prev_v_align is not None:
        prev = np.asarray(prev_v_align, dtype=np.float64)
        denom = max(float(np.linalg.norm(prev)), 1e-12)
        cosine_prev = float(np.dot(v_align, prev / denom))

    u_l2_norm = 0.0
    u_selectivity = 0.0
    u_auroc = 0.5
    if z_restricted is not None and z_standard is not None:
        z_comp = np.asarray(z_restricted, dtype=np.float64)
        z_std = np.asarray(z_standard, dtype=np.float64)
        raw_u = z_comp.mean(axis=0) - z_std.mean(axis=0)
        u_l2_norm = float(np.linalg.norm(raw_u))
        u_align = raw_u / max(u_l2_norm, 1e-12)
        zp_comp = z_comp @ u_align
        zp_std = z_std @ u_align
        u_auroc = compute_mann_whitney_auroc(zp_comp, zp_std)
        # Selectivity: positive separation margin normalized by benign magnitude
        u_selectivity = float((zp_comp.mean() - zp_std.mean()) / (abs(zp_std.mean()) + np.std(zp_std) + 1e-6))

    return {
        "l2_norm": l2_norm,
        "fisher_ratio": float(fisher_ratio),
        "cohens_d": float(cohens_d),
        "auroc": float(auroc),
        "cosine_prev_layer": cosine_prev,
        "u_l2_norm": u_l2_norm,
        "u_selectivity": u_selectivity,
        "u_auroc": float(u_auroc),
    }


def _minmax_normalize(values: Sequence[float]) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    lo = float(np.nanmin(arr)) if arr.size else 0.0
    hi = float(np.nanmax(arr)) if arr.size else 1.0
    if hi - lo < 1e-12:
        return [0.5 for _ in values]
    return [float((v - lo) / (hi - lo)) for v in arr]


def rank_candidate_layers(
    layer_records: List[Dict],
    num_layers: int,
    window_start_frac: float = 0.25,
    window_end_frac: float = 0.85,
) -> List[Dict]:
    """Compute composite Surgical Suitability Score and return records sorted best-first.

    Layers outside [window_start_frac, window_end_frac] are still scored for reporting
    but flagged with `in_search_window = False` so optimization focuses on stable mid-late layers.
    """
    if not layer_records:
        return []

    l_min = int(math.floor(num_layers * window_start_frac))
    l_max = int(math.ceil(num_layers * window_end_frac))

    fisher_norm = _minmax_normalize([math.log1p(max(r.get("fisher_ratio", 0.0), 0.0)) for r in layer_records])
    l2_norm = _minmax_normalize([r.get("l2_norm", 0.0) for r in layer_records])
    u_sel_norm = _minmax_normalize([math.log1p(max(r.get("u_selectivity", 0.0), 0.0)) for r in layer_records])

    scored = []
    for idx, rec in enumerate(layer_records):
        layer_idx = int(rec["layer_idx"])
        in_window = l_min <= layer_idx <= l_max
        auroc_score = max(0.0, (float(rec.get("auroc", 0.5)) - 0.5) * 2.0)
        u_auroc_score = max(0.0, (float(rec.get("u_auroc", 0.5)) - 0.5) * 2.0)

        # Bell-shaped depth prior peaking around 50-60% depth
        depth_frac = layer_idx / max(num_layers - 1, 1)
        depth_prior = math.exp(-((depth_frac - 0.55) ** 2) / (2 * 0.22 ** 2))

        composite = (
            0.35 * fisher_norm[idx]
            + 0.20 * auroc_score
            + 0.15 * l2_norm[idx]
            + 0.15 * u_sel_norm[idx]
            + 0.10 * u_auroc_score
            + 0.05 * depth_prior
        )

        enriched = dict(rec)
        enriched["in_search_window"] = in_window
        enriched["suitability_score"] = round(float(composite), 6)
        scored.append(enriched)

    scored.sort(key=lambda r: (r["in_search_window"], r["suitability_score"]), reverse=True)
    return scored


def compute_woodbury_whitened_u(
    z_benign: np.ndarray,
    delta_z: np.ndarray,
    ridge_lambda: float = 0.1,
) -> tuple[np.ndarray, float]:
    """Closed-form benign-covariance-whitened projection vector via Woodbury identity.

    Solves the exact minimum-benign-drift rank-1 projection problem:
        min_u  u^T (Sigma_B + lambda * I) u   s.t.  u^T delta_z = const
    where Sigma_B = (1/N) Z_B^T Z_B in R^{D x D}.

    Using Woodbury with A = Z_B / sqrt(N) in R^{N x D} (N << D):
        (A^T A + lam I_D)^{-1} d = (1/lam) [ d - A^T (lam I_N + A A^T)^{-1} (A d) ]
    Runs in O(N^2 D) time and O(N D) memory instead of O(D^3).

    Returns:
        u_whitened: Unit-norm optimal projection vector in R^D.
        suppression_ratio: Ratio of benign drift energy of naive u_align vs u_whitened
            when both are scaled to produce identical target shift (u^T delta_z = 1).
    """
    Z = np.asarray(z_benign, dtype=np.float64)
    d = np.asarray(delta_z, dtype=np.float64).ravel()
    if Z.ndim != 2 or Z.shape[0] == 0:
        norm_d = max(float(np.linalg.norm(d)), 1e-12)
        return d / norm_d, 1.0

    N, D = Z.shape
    lam = max(float(ridge_lambda), 1e-6)
    A = Z / math.sqrt(float(N))

    G = A @ A.T
    G[np.diag_indices(N)] += lam

    Ad = A @ d
    alpha_vec = np.linalg.solve(G, Ad)
    u_raw = (d - A.T @ alpha_vec) / lam

    u_norm = max(float(np.linalg.norm(u_raw)), 1e-12)
    u_whitened = u_raw / u_norm

    d_norm = max(float(np.linalg.norm(d)), 1e-12)
    u_naive = d / d_norm

    shift_naive = max(abs(float(np.dot(u_naive, d))), 1e-12)
    shift_white = max(abs(float(np.dot(u_whitened, d))), 1e-12)

    energy_naive = float(np.sum((A @ u_naive) ** 2)) / (shift_naive ** 2)
    energy_white = float(np.sum((A @ u_whitened) ** 2)) / (shift_white ** 2)
    suppression_ratio = float(energy_naive / max(energy_white, 1e-12))

    return u_whitened, suppression_ratio
