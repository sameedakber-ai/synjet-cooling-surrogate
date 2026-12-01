"""Snapshot proper orthogonal decomposition (method of snapshots, Sirovich 1987).

Snapshots u_j(x), j = 1..n, of a vector field on cells with areas w are
decomposed after removing their mean. With the weighted inner product
<u, v> = sum_cells w (u . v), the temporal correlation matrix is
C_ij = <u'_i, u'_j> / n; its eigenpairs (lambda_k, a_k) give the modal
energies lambda_k and the spatial modes phi_k = sum_j a_kj u'_j / sqrt(n lambda_k),
which are orthonormal in the weighted inner product.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PODResult:
    """Attributes:
    mean: (n_c, n_comp) snapshot mean.
    energy: (r,) modal energies lambda_k (descending), in field units squared times area.
    modes: (r, n_c, n_comp) orthonormal spatial modes.
    coeffs: (n, r) temporal coefficients, u'_j = sum_k coeffs[j, k] phi_k.
    """

    mean: np.ndarray
    energy: np.ndarray
    modes: np.ndarray
    coeffs: np.ndarray

    @property
    def energy_fraction(self) -> np.ndarray:
        return self.energy / self.energy.sum()

    @property
    def cumulative(self) -> np.ndarray:
        return np.cumsum(self.energy_fraction)

    def n_modes_for(self, fraction: float) -> int:
        """Fewest modes whose cumulative energy fraction reaches ``fraction``."""
        return int(np.searchsorted(self.cumulative, fraction - 1e-12) + 1)


def snapshot_pod(U: np.ndarray, weights: np.ndarray, tol: float = 1e-12) -> PODResult:
    """POD of snapshots U with shape (n, n_c, n_comp) and cell weights (n_c,).

    Modes with energy below ``tol`` times the largest are dropped.
    """
    U = np.asarray(U, dtype=float)
    if U.ndim == 2:
        U = U[:, :, None]
    n = U.shape[0]
    mean = U.mean(axis=0)
    F = (U - mean).reshape(n, -1)
    w = np.repeat(np.asarray(weights, dtype=float), U.shape[2])
    C = (F * w) @ F.T / n
    lam, A = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    lam, A = lam[order], A[:, order]
    keep = lam > tol * lam[0]
    lam, A = lam[keep], A[:, keep]
    modes = (A.T @ F) / np.sqrt(n * lam)[:, None]
    coeffs = (F * w) @ modes.T
    return PODResult(
        mean=mean,
        energy=lam,
        modes=modes.reshape(len(lam), *U.shape[1:]),
        coeffs=coeffs,
    )
