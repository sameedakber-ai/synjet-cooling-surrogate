"""Power-law correlation Nu = C Re^a (L0/d)^b (H/d)^c, fitted by least squares in log space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PowerLaw:
    """Fitted correlation.

    Attributes:
        coef: (4,) [ln C, a, b, c].
        cov: (4, 4) covariance of coef.
        sigma: residual standard deviation in ln Nu.
        dof: residual degrees of freedom.
    """

    coef: np.ndarray
    cov: np.ndarray
    sigma: float
    dof: int

    @property
    def C(self) -> float:
        return float(np.exp(self.coef[0]))

    @property
    def exponents(self) -> np.ndarray:
        return self.coef[1:]

    def ci(self, confidence: float) -> np.ndarray:
        """(4, 2) confidence intervals of [ln C, a, b, c] (t distribution)."""
        h = stats.t.ppf(0.5 + confidence / 2, self.dof) * np.sqrt(np.diag(self.cov))
        return np.column_stack([self.coef - h, self.coef + h])

    def predict_log(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean of ln Nu and the predictive standard deviation (parameter and residual)."""
        A = design_matrix(X)
        mean = A @ self.coef
        var = np.einsum("ij,jk,ik->i", A, self.cov, A) + self.sigma**2
        return mean, np.sqrt(var)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log(X)[0])


def design_matrix(X: np.ndarray) -> np.ndarray:
    """(n, 4) [1, ln Re, ln L0/d, ln H/d] from (n, 3) physical inputs."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return np.column_stack([np.ones(len(X)), np.log(X)])


def fit_powerlaw(X: np.ndarray, y: np.ndarray) -> PowerLaw:
    """Ordinary least squares of ln y on [1, ln Re, ln L0/d, ln H/d]."""
    A = design_matrix(X)
    ly = np.log(np.asarray(y, dtype=float))
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    resid = ly - A @ coef
    dof = len(ly) - A.shape[1]
    if dof <= 0:
        raise ValueError("need more points than coefficients")
    sigma2 = float(resid @ resid / dof)
    cov = sigma2 * np.linalg.inv(A.T @ A)
    return PowerLaw(coef=coef, cov=cov, sigma=float(np.sqrt(sigma2)), dof=dof)
