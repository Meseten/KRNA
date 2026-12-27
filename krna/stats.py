"""KRNA / Statistical Significance Testing
========================================
Non-parametric hypothesis testing for benchmark comparisons, implemented with
NumPy only (no SciPy dependency).

The centerpiece is the Wilcoxon rank-sum test (equivalent to the
Mann-Whitney U test), the standard tool in the metaheuristics literature for
comparing two algorithms over multiple independent runs on one problem
(Derrac et al., "A practical tutorial on the use of nonparametric statistical
tests as a methodology for comparing evolutionary and swarm intelligence
algorithms", Swarm and Evolutionary Computation, 2011).

Hypotheses
----------
H0: the two samples come from the same distribution (no difference between
the algorithms). H1 (two-sided): they come from different distributions.

Method
------
``method="auto"`` (default) uses the exact permutation distribution of the
rank sum when the number of subsets is small (at most 20,000), which covers
small samples and small trial counts. Larger samples use the normal
approximation with tie correction and continuity correction, the standard
variant used by ``scipy.stats.mannwhitneyu(method="asymptotic")``::

    U  = min(U1, U2)
    mu = n1 * n2 / 2
    sigma = sqrt(n1 * n2 / 12 * ((n + 1) - sum(t^3 - t) / (n * (n - 1))))
    z  = (|U - mu| - 0.5) / sigma       # continuity correction
    p  = 2 * (1 - Phi(z))              # two-sided

where ``t`` are the tie-group sizes.

Theorem tests and corrections
-----------------------------
* :func:`holm_correct` — Holm step-down family-wise error control.
* :func:`friedman_test` — Friedman test across multiple problems with a
  chi-square p-value and average ranks.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_EXACT_SUBSET_LIMIT = 20_000


def _normal_sf(z: float) -> float:
    """Standard-normal survival function 1 - Phi(z), via math.erfc."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _rank_data(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Return 1-based average ranks and ``sum(t^3 - t)`` tie correction."""
    order = np.argsort(values, kind="stable")
    sorted_vals = values[order]
    ranks_sorted = np.empty(len(values), dtype=np.float64)

    i = 0
    tie_correction = 0.0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks_sorted[i : j + 1] = avg_rank
        group_size = j - i + 1
        if group_size > 1:
            tie_correction += group_size**3 - group_size
        i = j + 1

    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks, tie_correction


@dataclass(frozen=True)
class RankSumResult:
    """Outcome of a two-sided Wilcoxon rank-sum (Mann-Whitney U) test."""

    u_statistic: float
    p_value: float
    n_sample1: int
    n_sample2: int
    alpha: float = 0.05
    z_statistic: float = 0.0
    method: str = "normal"

    @property
    def is_significant(self) -> bool:
        """Whether ``p_value`` is below the test's ``alpha`` threshold."""
        return self.p_value < self.alpha


@dataclass(frozen=True)
class FriedmanResult:
    """Outcome of the Friedman test over multiple problems."""

    chi2_statistic: float
    p_value: float
    degrees_of_freedom: int
    average_ranks: np.ndarray
    alpha: float = 0.05

    @property
    def is_significant(self) -> bool:
        """Whether ``p_value`` is below the test's ``alpha`` threshold."""
        return self.p_value < self.alpha


def _exact_two_sided_p(ranks: np.ndarray, n1: int) -> float:
    """Exact two-sided Mann-Whitney p-value by subset enumeration."""
    n = ranks.size
    n2 = n - n1
    mean_u = n1 * n2 / 2.0
    observed_u1 = float(np.sum(ranks[:n1]) - n1 * (n1 + 1) / 2.0)
    deviation = abs(observed_u1 - mean_u)
    total = 0
    extreme = 0
    all_ranks = list(ranks)
    for subset in itertools.combinations(range(n), n1):
        total += 1
        u1 = sum(all_ranks[i] for i in subset) - n1 * (n1 + 1) / 2.0
        if abs(u1 - mean_u) >= deviation - 1e-9:
            extreme += 1
    return extreme / total


def _rank_sum_core(
    x: np.ndarray, y: np.ndarray
) -> tuple[float, float, float, np.ndarray]:
    """Compute U1, null mean, null sigma, and the ranks of the combined data."""
    n1, n2 = x.size, y.size
    combined = np.concatenate([x, y])
    ranks, tie_correction = _rank_data(combined)
    u1 = float(np.sum(ranks[:n1]) - n1 * (n1 + 1) / 2.0)
    mu = n1 * n2 / 2.0
    n = n1 + n2
    sigma_sq = (n1 * n2 / 12.0) * ((n + 1) - tie_correction / (n * (n - 1)))
    sigma = math.sqrt(sigma_sq) if sigma_sq > 0.0 else 0.0
    return u1, mu, sigma, ranks


def wilcoxon_rank_sum(
    sample1: Sequence[float] | np.ndarray,
    sample2: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
    method: str = "auto",
) -> RankSumResult:
    """Two-sided Wilcoxon rank-sum test (Mann-Whitney U) between two samples.

    Args:
        sample1: Fitness values of algorithm 1 across independent runs.
        sample2: Fitness values of algorithm 2 across independent runs.
        alpha: Significance threshold in ``(0, 1)``.
        method: ``"auto"`` (exact when cheap, else normal approximation),
            ``"normal"`` (continuity-corrected normal approximation), or
            ``"exact"`` (permutation distribution, raising if too large).

    Returns:
        :class:`RankSumResult` with U, p-value, sample sizes, threshold,
        signed z statistic (negative means sample 1 tends lower), and method.

    Raises:
        ValueError: If ``alpha`` is outside ``(0, 1)``, samples are empty,
            non-finite values are present, or the requested exact test exceeds
            the subset limit.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if method not in ("auto", "normal", "exact"):
        raise ValueError(
            f"method must be 'auto', 'normal', or 'exact', got {method!r}"
        )

    x = np.asarray(sample1, dtype=np.float64).ravel()
    y = np.asarray(sample2, dtype=np.float64).ravel()
    if x.size == 0 or y.size == 0:
        raise ValueError("Both samples must contain at least one value")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Both samples must contain only finite values")

    n1, n2 = x.size, y.size
    u1, mu, sigma, ranks = _rank_sum_core(x, y)
    u = min(u1, n1 * n2 - u1)

    n_subsets = math.comb(n1 + n2, n1)
    use_exact = method == "exact" or (
        method == "auto" and n_subsets <= _EXACT_SUBSET_LIMIT
    )
    if method == "exact" and n_subsets > _EXACT_SUBSET_LIMIT:
        raise ValueError(
            f"Exact rank-sum enumeration needs {n_subsets} subsets "
            f"(limit {_EXACT_SUBSET_LIMIT}); use method='normal' or 'auto'"
        )

    if use_exact:
        p_value = _exact_two_sided_p(ranks, n1)
        z_signed = 0.0
        used_method = "exact"
    else:
        if sigma <= 0.0:
            return RankSumResult(
                u_statistic=float(u),
                p_value=1.0,
                n_sample1=int(n1),
                n_sample2=int(n2),
                alpha=float(alpha),
                z_statistic=0.0,
                method="normal",
            )
        z_raw = (u1 - mu) / sigma
        if z_raw > 0.0:
            z_signed = max(0.0, z_raw - 0.5 / sigma)
        else:
            z_signed = min(0.0, z_raw + 0.5 / sigma)
        p_value = 2.0 * _normal_sf(abs(z_signed))
        p_value = float(min(1.0, max(0.0, p_value)))
        used_method = "normal"

    return RankSumResult(
        u_statistic=float(u),
        p_value=float(p_value),
        n_sample1=int(n1),
        n_sample2=int(n2),
        alpha=float(alpha),
        z_statistic=float(z_signed),
        method=used_method,
    )


def _validate_p_values(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1D, got shape {p.shape}")
    if np.any(~np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("p_values must be finite and within [0, 1]")
    return p


def bonferroni_correct(
    p_values: Sequence[float], num_comparisons: int | None = None
) -> np.ndarray:
    """Bonferroni correction controlling the family-wise error rate.

    Args:
        p_values: Raw p-values in ``[0, 1]`` from ``m`` comparisons.
        num_comparisons: Family size ``m``. Defaults to ``len(p_values)``.

    Returns:
        Adjusted p-values (capped at 1.0), in input order.
    """
    p = _validate_p_values(p_values)
    m = num_comparisons if num_comparisons is not None else p.size
    if m < 1:
        raise ValueError("num_comparisons must be >= 1")
    return np.minimum(p * m, 1.0)


def holm_correct(p_values: Sequence[float]) -> np.ndarray:
    """Holm step-down correction controlling the family-wise error rate.

    Holm is uniformly more powerful than Bonferroni while keeping the same
    family-wise error control.

    Args:
        p_values: Raw p-values in ``[0, 1]``.

    Returns:
        Adjusted p-values in input order (monotone, capped at 1.0).
    """
    p = _validate_p_values(p_values)
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    adjusted_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * p[idx]
        running_max = max(running_max, value)
        adjusted_sorted[rank] = min(1.0, running_max)
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted


def cohens_r(
    sample1: Sequence[float] | np.ndarray,
    sample2: Sequence[float] | np.ndarray,
) -> float:
    """Compute effect size ``r = |Z| / sqrt(N)`` for a rank-sum comparison.

    ``|Z|`` is computed directly from the rank-sum statistic (with continuity
    correction), so no p-value inversion is needed. Interpretation (Cohen):
    ~0.1 small, ~0.3 medium, ~0.5 large. The returned value is non-negative.

    Raises:
        ValueError: If either sample is empty, non-finite, or degenerate.
    """
    x = np.asarray(sample1, dtype=np.float64).ravel()
    y = np.asarray(sample2, dtype=np.float64).ravel()
    if x.size == 0 or y.size == 0:
        raise ValueError("Both samples must contain at least one value")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Both samples must contain only finite values")

    u1, mu, sigma, _ranks = _rank_sum_core(x, y)
    if sigma <= 0.0:
        return 0.0
    n = x.size + y.size
    z_mag = max(0.0, abs(u1 - mu) - 0.5) / sigma
    return float(z_mag / math.sqrt(n))


def _gammainc_series(a: float, x: float) -> float:
    """Lower regularized incomplete gamma P(a, x) by series expansion."""
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(300):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-15:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gammaincc_cf(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x) by continued fraction."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x: float, df: int) -> float:
    """Chi-square survival function ``P(X >= x)`` for integer ``df``."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if x <= 0.0:
        return 1.0
    a = df / 2.0
    z = x / 2.0
    if z < a + 1.0:
        return max(0.0, 1.0 - _gammainc_series(a, z))
    return min(1.0, max(0.0, _gammaincc_cf(a, z)))


def friedman_test(
    scores: np.ndarray, alpha: float = 0.05
) -> FriedmanResult:
    """Friedman test for comparing algorithms across multiple problems.

    Args:
        scores: Matrix of shape ``(k_algorithms, n_problems)``. Lower is
            better; each column is ranked independently (1 = best).
        alpha: Significance threshold in ``(0, 1)``.

    Returns:
        :class:`FriedmanResult` with chi-square statistic, p-value, degrees
        of freedom (``k - 1``), and average ranks per algorithm (lower is
        better).

    Raises:
        ValueError: If the matrix is not 2D, has fewer than 2 algorithms,
            has no problems, or contains non-finite values.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    matrix = np.asarray(scores, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"scores must be 2D (k, n), got shape {matrix.shape}")
    k, n = matrix.shape
    if k < 2:
        raise ValueError(f"Friedman test needs at least 2 algorithms, got {k}")
    if n < 1:
        raise ValueError("Friedman test needs at least 1 problem")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("scores must contain only finite values")

    rank_matrix = np.empty_like(matrix)
    for j in range(n):
        rank_matrix[:, j], _ = _rank_data(matrix[:, j])
    average_ranks = np.mean(rank_matrix, axis=1)
    rank_sums = np.sum(rank_matrix, axis=1)
    chi2_stat = (12.0 * n / (k * (k + 1.0))) * float(np.sum(rank_sums**2)) - (
        3.0 * n * (k + 1.0)
    )
    chi2_stat = max(0.0, chi2_stat)
    df = k - 1
    p_value = chi2_sf(chi2_stat, df)
    return FriedmanResult(
        chi2_statistic=float(chi2_stat),
        p_value=float(p_value),
        degrees_of_freedom=int(df),
        average_ranks=average_ranks,
        alpha=float(alpha),
    )
