"""Pure-stdlib statistical significance and confidence interval utilities (<1ms on CPU, zero external deps)."""

from __future__ import annotations

import math


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    k = max(0, min(int(successes), int(total)))
    n = float(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    lo = max(0.0, min(1.0, center - half))
    hi = max(0.0, min(1.0, center + half))
    return (round(lo, 6), round(hi, 6))


def mcnemar_exact_pvalue(b_base_only: int, c_patch_only: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (b, c).

    Returns 1.0 cleanly when b + c == 0 (avoiding chi-squared 0/0 division).
    """
    b = int(b_base_only)
    c = int(c_patch_only)
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got ({b}, {c})")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided binomial tail: 2 * sum_{i=0}^{min(b,c)} C(n, i) * 0.5^n, clamped to 1.0
    log_half_n = -n * math.log(2.0)
    tail_prob = 0.0
    for i in range(k + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail_prob += math.exp(log_term)
    return round(min(1.0, 2.0 * tail_prob), 8)
