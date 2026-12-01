"""Field surrogate for the local Nusselt profile: PCA (POD) plus one GP per coefficient.

The profiles Nu(x) on a fixed grid, shape (n, m), are centred on their mean
and decomposed by the singular value decomposition. The smallest number of
modes whose cumulative variance fraction reaches ``energy`` is kept. Each
retained coefficient a_k(z) is modelled by an independent GP, so that

    Nu(x; z) = mean(x) + sum_k a_k(z) phi_k(x),
    var Nu(x; z) = sum_k var a_k(z) phi_k(x)^2.

The truncation error is not included in the variance; it is reported
separately as the variance fraction left out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sjc.config import GPConfig
from sjc.surrogates.gp import GP


@dataclass(frozen=True)
class PCA:
    """Principal components of row-wise samples.

    Attributes:
        mean: (m,) sample mean.
        modes: (r, m) orthonormal modes (rows).
        variance_fraction: (min(n, m),) variance fraction of every mode.
        n_keep: number of retained modes.
    """

    mean: np.ndarray
    modes: np.ndarray
    variance_fraction: np.ndarray
    n_keep: int

    @property
    def retained_fraction(self) -> float:
        return float(np.sum(self.variance_fraction[: self.n_keep]))

    def project(self, Y: np.ndarray) -> np.ndarray:
        """(n, r) coefficients of (n, m) samples."""
        return (np.atleast_2d(Y) - self.mean) @ self.modes.T

    def reconstruct(self, A: np.ndarray) -> np.ndarray:
        """(n, m) samples from (n, r) coefficients."""
        return self.mean + np.atleast_2d(A) @ self.modes


def fit_pca(Y: np.ndarray, energy: float) -> PCA:
    """PCA of (n, m) samples keeping the fewest modes with variance fraction >= energy."""
    Y = np.asarray(Y, dtype=float)
    mean = Y.mean(axis=0)
    _, s, Vt = np.linalg.svd(Y - mean, full_matrices=False)
    var = s**2
    frac = var / var.sum() if var.sum() > 0 else np.zeros_like(var)
    n_keep = int(np.searchsorted(np.cumsum(frac), energy - 1e-12) + 1)
    n_keep = min(n_keep, len(frac))
    return PCA(mean=mean, modes=Vt[:n_keep], variance_fraction=frac, n_keep=n_keep)


def relative_l2(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Row-wise ||pred - true|| / ||true|| for (n, m) arrays; shape (n,)."""
    pred, true = np.atleast_2d(pred), np.atleast_2d(true)
    return np.linalg.norm(pred - true, axis=1) / np.linalg.norm(true, axis=1)


class FieldPODGP:
    """PCA of profiles with an independent GP per retained coefficient.

    Args:
        cfg: GP settings. bounds: (d, 2) input box. energy: retained variance fraction.
    """

    def __init__(self, cfg: GPConfig, bounds: np.ndarray, energy: float) -> None:
        self.cfg = cfg
        self.bounds = np.asarray(bounds, dtype=float)
        self.energy = energy
        self.pca: PCA | None = None
        self.gps: list[GP] = []

    def fit(self, Z: np.ndarray, Y: np.ndarray) -> FieldPODGP:
        """Fit to (n, d) inputs and (n, m) profiles."""
        self.pca = fit_pca(Y, self.energy)
        A = self.pca.project(Y)
        self.gps = [GP(self.cfg, self.bounds).fit(Z, A[:, k]) for k in range(self.pca.n_keep)]
        return self

    def predict(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean (n, m) and standard deviation (n, m) of the profile at (n, d) inputs."""
        if self.pca is None:
            raise RuntimeError("not fitted")
        mus, sds = zip(*(gp.predict(Z) for gp in self.gps), strict=True)
        A, S = np.column_stack(mus), np.column_stack(sds)
        mean = self.pca.reconstruct(A)
        sd = np.sqrt((S**2) @ (self.pca.modes**2))
        return mean, sd
