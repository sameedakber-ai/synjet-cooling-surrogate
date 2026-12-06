"""Pure statistics for the v2 pass: batch means, window tests, mesh differences,
Richardson extrapolation, the heat-budget equilibrium criterion and paired bias.

All functions are side-effect free. Per-cycle series are 1D arrays indexed by
cycle (cycle 1 at index 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class BatchMean:
    """Mean of a window and its batch-means standard error.

    Attributes:
        mean: window mean.
        se: standard error of the mean, sd(batch means) / sqrt(n_batches).
        n_batches: number of batches used.
        batch: cycles per batch.
    """

    mean: float
    se: float
    n_batches: int
    batch: int

    @property
    def se_rel(self) -> float:
        return self.se / abs(self.mean) if self.mean != 0 else math.inf


def batch_means(values: np.ndarray, batch: int) -> BatchMean:
    """Batch-means estimate over a window of per-cycle values.

    The first ``len(values) % batch`` values are dropped so that the batches
    end at the last cycle. Needs at least two batches. The mean reported is
    the mean over the full window.
    """
    v = np.asarray(values, dtype=float)
    if batch < 1:
        raise ValueError("batch must be at least 1")
    nb = len(v) // batch
    if nb < 2:
        raise ValueError(f"need at least two batches of {batch} in {len(v)} values")
    b = v[len(v) - nb * batch :].reshape(nb, batch).mean(axis=1)
    se = float(np.std(b, ddof=1) / math.sqrt(nb))
    return BatchMean(float(v.mean()), se, nb, batch)


def window_rel_change(values: np.ndarray) -> float:
    """Least-squares change across the window divided by its mean:
    slope * (n - 1) / mean (dimensionless, signed)."""
    v = np.asarray(values, dtype=float)
    k = np.arange(len(v), dtype=float)
    slope = np.polyfit(k, v, 1)[0]
    return float(slope * (len(v) - 1) / np.mean(v))


@dataclass(frozen=True)
class RelDiff:
    """Relative difference a / b - 1 of two independent window means and its
    standard error (first-order propagation)."""

    rel: float
    se: float

    @property
    def z(self) -> float:
        return abs(self.rel) / self.se if self.se > 0 else math.inf


def rel_diff(a: BatchMean, b: BatchMean) -> RelDiff:
    """Relative difference of a against the reference b (b the finer level)."""
    r = a.mean / b.mean
    se = abs(r) * math.sqrt(a.se_rel**2 + b.se_rel**2)
    return RelDiff(r - 1.0, se)


@dataclass(frozen=True)
class Richardson:
    """Richardson extrapolation from three levels (coarse, medium, fine).

    ``applicable`` is False unless the two differences have the same sign and
    are non-zero; then ``order`` and ``extrapolated`` are NaN.
    """

    applicable: bool
    order: float
    extrapolated: float
    fine_rel_error: float


def richardson(f_coarse: float, f_medium: float, f_fine: float, ratio: float) -> Richardson:
    """Observed order p = ln(e_cm / e_mf) / ln(ratio) and the extrapolated value
    f_fine + (f_fine - f_medium) / (ratio^p - 1), with e_cm = f_coarse - f_medium
    and e_mf = f_medium - f_fine (monotone change only)."""
    e_cm = f_coarse - f_medium
    e_mf = f_medium - f_fine
    if e_cm == 0 or e_mf == 0 or np.sign(e_cm) != np.sign(e_mf):
        return Richardson(False, math.nan, math.nan, math.nan)
    p = math.log(e_cm / e_mf) / math.log(ratio)
    if p <= 0:  # differences grow under refinement: not in the asymptotic range
        return Richardson(False, p, math.nan, math.nan)
    ext = f_fine + (f_fine - f_medium) / (ratio**p - 1.0)
    return Richardson(True, p, ext, (f_fine - ext) / ext)


def balance_ratios(
    q_in: np.ndarray, q_out: np.ndarray, storage: np.ndarray, end: int, window: int
) -> tuple[float, float, float]:
    """Heat budget over cycles end - window + 1 .. end (1-based, inclusive).

    Returns (|in - out| / in, |stored| / in, |in - out - stored| / in) of the
    window sums.
    """
    if end < window:
        raise ValueError("window starts before cycle 1")
    s = slice(end - window, end)
    qi, qo, st = float(np.sum(q_in[s])), float(np.sum(q_out[s])), float(np.sum(storage[s]))
    return abs(qi - qo) / abs(qi), abs(st) / abs(qi), abs(qi - qo - st) / abs(qi)


def first_equilibrated(
    q_in: np.ndarray,
    q_out: np.ndarray,
    storage: np.ndarray,
    start: int,
    window: int,
    q_tol: float,
    storage_tol: float,
) -> int | None:
    """First cycle n >= start (1-based) at which the budget over the last
    ``window`` cycles satisfies |in - out| / in < q_tol or |stored| / in <
    storage_tol; None if no such cycle in the series."""
    for n in range(max(start, window), len(q_in) + 1):
        r_q, r_s, _ = balance_ratios(q_in, q_out, storage, n, window)
        if r_q < q_tol or r_s < storage_tol:
            return n
    return None


@dataclass(frozen=True)
class PairedBias:
    """Paired log ratios ln(fine / coarse) and tests for a systematic bias.

    Attributes:
        mean: mean log ratio. se: its standard error. p_mean: two-sided t-test
            p-value of mean = 0.
        coef: (4,) OLS coefficients on (1, log10 Re, L0/d, H/d) (inputs centred
            on the box centre). coef_se: their standard errors.
        p_regression: F-test p-value of the three slopes against the mean-only model.
        n: number of pairs.
    """

    mean: float
    se: float
    p_mean: float
    coef: np.ndarray
    coef_se: np.ndarray
    p_regression: float
    n: int

    def systematic(self, alpha: float) -> bool:
        return self.p_mean < alpha or self.p_regression < alpha

    def predict(self, Z: np.ndarray, alpha: float, centre: np.ndarray) -> np.ndarray:
        """Correction ln(fine / coarse) at (m, 3) inputs z = (log10 Re, L0/d, H/d):
        the regression if significant, else the mean if significant, else zero."""
        Z = np.atleast_2d(Z)
        if self.p_regression < alpha:
            A = np.column_stack([np.ones(len(Z)), Z - centre])
            return A @ self.coef
        if self.p_mean < alpha:
            return np.full(len(Z), self.mean)
        return np.zeros(len(Z))


def paired_bias(Z: np.ndarray, log_ratio: np.ndarray, centre: np.ndarray) -> PairedBias:
    """Tests of the paired log ratios against zero and against a linear trend in z."""
    Z = np.atleast_2d(np.asarray(Z, dtype=float))
    y = np.asarray(log_ratio, dtype=float)
    n = len(y)
    mean = float(y.mean())
    se = float(y.std(ddof=1) / math.sqrt(n))
    p_mean = float(2 * stats.t.sf(abs(mean) / se, n - 1)) if se > 0 else 0.0
    A = np.column_stack([np.ones(n), Z - centre])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    dof = n - A.shape[1]
    rss1 = float(resid @ resid)
    rss0 = float(np.sum((y - mean) ** 2))
    s2 = rss1 / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    q = A.shape[1] - 1
    F = ((rss0 - rss1) / q) / s2 if s2 > 0 else math.inf
    p_reg = float(stats.f.sf(F, q, dof))
    return PairedBias(mean, se, p_mean, coef, np.sqrt(np.diag(cov)), p_reg, n)
