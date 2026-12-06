"""Gaussian-process surrogate for one scalar output.

Kernel: constant * Matern(nu = 2.5, one length scale per input) + white noise.
Inputs are scaled with the fixed parameter box (not with training statistics,
so that the scaling does not change as points are added):
u = (x - low) / (high - low), then z = (u - 1/2) / sqrt(1/12), which
standardises a uniform input to zero mean and unit variance. Outputs are
standardised with the training mean and standard deviation.

Hyperparameters are fitted by scikit-learn (maximum marginal likelihood with
L-BFGS-B restarts). Prediction and posterior covariances use the stored
Cholesky factor directly, identical to ``predict`` up to roundoff (tested).
Adapted from the author's ``pcm-heatsink-surrogate`` project.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern, WhiteKernel

from sjc.config import GPConfig

UNIFORM_STD = np.sqrt(1.0 / 12.0)  # standard deviation of U(0, 1)


def scale_inputs(X: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Map (n, d) inputs in SI units to standardised box coordinates; bounds is (d, 2)."""
    u = (np.asarray(X, dtype=float) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    return (u - 0.5) / UNIFORM_STD


def to_unit(X: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Map (n, d) inputs in SI units to the unit box [0, 1]^d."""
    return (np.asarray(X, dtype=float) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])


def from_unit(U: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Inverse of :func:`to_unit`."""
    return bounds[:, 0] + np.asarray(U, dtype=float) * (bounds[:, 1] - bounds[:, 0])


def make_kernel(cfg: GPConfig, d: int) -> Kernel:
    return ConstantKernel(1.0, tuple(cfg.constant_bounds)) * Matern(
        length_scale=np.ones(d), length_scale_bounds=tuple(cfg.length_scale_bounds), nu=cfg.nu
    ) + WhiteKernel(1e-4, tuple(cfg.noise_level_bounds))


@dataclass
class GPState:
    """Fitted state in standardised units.

    Attributes:
        Z: (n, d) standardised training inputs.
        kernel: fitted kernel (signal + white noise).
        L: (n, n) lower Cholesky factor of K(Z, Z) including the noise.
        alpha: (n,) K^-1 y_std.
        y_mean, y_std: output standardisation.
        noise: white-noise variance (standardised units).
        fixed_noise: (n,) per-point noise variance added to the diagonal
            (standardised units; zero for a homoscedastic fit).
    """

    Z: np.ndarray
    kernel: Kernel
    L: np.ndarray
    alpha: np.ndarray
    y_mean: float
    y_std: float
    noise: float
    fixed_noise: np.ndarray | None = None


class GP:
    """Gaussian-process regressor for one output.

    Args:
        cfg: GP settings.
        bounds: (d, 2) input box in SI units, used for input scaling.
    """

    def __init__(self, cfg: GPConfig, bounds: np.ndarray) -> None:
        self.cfg = cfg
        self.bounds = np.asarray(bounds, dtype=float)
        self.state: GPState | None = None

    @property
    def kernel(self) -> Kernel:
        if self.state is None:
            raise RuntimeError("GP is not fitted")
        return self.state.kernel

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        kernel: Kernel | None = None,
        seed: int | None = None,
        noise_var: np.ndarray | None = None,
    ) -> GP:
        """Fit to (n, d) inputs and (n,) outputs.

        With ``kernel`` given, its hyperparameters are kept and only the
        Cholesky factor is recomputed; otherwise they are optimised by maximum
        marginal likelihood with ``cfg.n_restarts`` random restarts.
        ``noise_var`` (n,), in squared output units, is a known per-point noise
        variance added to the kernel diagonal (heteroscedastic fit); the white
        noise term is still fitted on top of it.
        """
        Z = scale_inputs(X, self.bounds)
        y = np.asarray(y, dtype=float)
        y_mean = float(y.mean())
        y_std = float(y.std()) if y.std() > 0 else 1.0
        ys = (y - y_mean) / y_std
        fixed = None if noise_var is None else np.asarray(noise_var, dtype=float) / y_std**2
        if kernel is None:
            gpr = GaussianProcessRegressor(
                kernel=make_kernel(self.cfg, Z.shape[1]),
                alpha=1e-10 if fixed is None else fixed + 1e-10,
                normalize_y=False,
                n_restarts_optimizer=self.cfg.n_restarts,
                random_state=self.cfg.seed if seed is None else seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gpr.fit(Z, ys)
            kernel = gpr.kernel_
        K = kernel(Z)
        K[np.diag_indices_from(K)] += 1e-10 if fixed is None else fixed + 1e-10
        L = np.linalg.cholesky(K)
        alpha = cho_solve((L, True), ys)
        self.state = GPState(
            Z=Z,
            kernel=kernel,
            L=L,
            alpha=alpha,
            y_mean=y_mean,
            y_std=y_std,
            noise=_noise_level(kernel),
            fixed_noise=fixed,
        )
        return self

    def _signal(self, A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
        """Signal covariance (without white noise) between standardised inputs."""
        assert self.state is not None
        k = self.state.kernel
        return k.k1(A, B)  # k1 is constant * Matern, k2 the white noise

    def predict(
        self, X: np.ndarray, include_noise: bool = True, noise_var: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and standard deviation at (m, d) inputs, in output units.

        ``include_noise`` adds the fitted white-noise variance (prediction of a
        new simulator output rather than of the latent function) and, if given,
        the known noise variance ``noise_var`` (m,) at the new inputs, in squared
        output units (heteroscedastic fit).
        """
        if self.state is None:
            raise RuntimeError("GP is not fitted")
        s = self.state
        Zs = scale_inputs(X, self.bounds)
        Ks = self._signal(Zs, s.Z)
        mean = Ks @ s.alpha
        v = solve_triangular(s.L, Ks.T, lower=True)
        var = s.kernel.k1.diag(Zs) - np.einsum("ij,ij->j", v, v)
        if include_noise:
            var = var + s.noise
            if noise_var is not None:
                var = var + np.asarray(noise_var, dtype=float) / s.y_std**2
        var = np.maximum(var, 1e-12)
        return s.y_mean + s.y_std * mean, s.y_std * np.sqrt(var)

    def latent_cov(self, XA: np.ndarray, XB: np.ndarray) -> np.ndarray:
        """Posterior covariance of the latent function between (a, d) and (b, d)
        inputs, in standardised output units; shape (a, b)."""
        if self.state is None:
            raise RuntimeError("GP is not fitted")
        s = self.state
        ZA, ZB = scale_inputs(XA, self.bounds), scale_inputs(XB, self.bounds)
        vA = solve_triangular(s.L, self._signal(s.Z, ZA), lower=True)
        vB = solve_triangular(s.L, self._signal(s.Z, ZB), lower=True)
        return self._signal(ZA, ZB) - vA.T @ vB


def _noise_level(kernel: Kernel) -> float:
    k2 = getattr(kernel, "k2", None)
    if isinstance(k2, WhiteKernel):
        return float(k2.noise_level)
    return 0.0


def length_scales(kernel: Kernel) -> np.ndarray:
    """ARD length scales (standardised input units) of a fitted kernel."""
    return np.atleast_1d(kernel.k1.k2.length_scale).astype(float)


def sample_latent(gp: GP, X: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Joint posterior samples of the latent function at (m, d) inputs; shape (n_samples, m).

    Output units (de-standardised). A jitter of 1e-10 times the mean variance is
    added for the Cholesky factorisation.
    """
    if gp.state is None:
        raise RuntimeError("GP is not fitted")
    mean, _ = gp.predict(X, include_noise=False)
    C = gp.latent_cov(X, X) * gp.state.y_std**2
    jitter = 1e-10 * max(float(np.mean(np.diag(C))), 1e-300)
    L = np.linalg.cholesky(C + jitter * np.eye(len(C)))
    return mean + rng.standard_normal((n_samples, len(C))) @ L.T
