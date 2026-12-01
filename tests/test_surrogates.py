import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor

from sjc.pod import snapshot_pod
from sjc.surrogates.field_pod_gp import FieldPODGP, fit_pca, relative_l2
from sjc.surrogates.gp import GP, sample_latent, scale_inputs
from sjc.surrogates.powerlaw import fit_powerlaw


def test_gp_matches_sklearn(cfg):
    rng = np.random.default_rng(0)
    B = cfg.z_bounds
    Z = B[:, 0] + rng.random((25, 3)) * (B[:, 1] - B[:, 0])
    y = np.sin(3 * Z[:, 0]) + 0.05 * Z[:, 1] - 0.1 * Z[:, 2]
    gp = GP(cfg.gp, B).fit(Z, y)
    sk = GaussianProcessRegressor(kernel=gp.kernel, optimizer=None).fit(
        scale_inputs(Z, B), (y - y.mean()) / y.std()
    )
    Zt = B[:, 0] + rng.random((10, 3)) * (B[:, 1] - B[:, 0])
    m, s = gp.predict(Zt)
    m2, s2 = sk.predict(scale_inputs(Zt, B), return_std=True)
    assert np.allclose(m, y.mean() + y.std() * m2, atol=1e-6)
    assert np.allclose(s, y.std() * s2, atol=1e-6)
    S = sample_latent(gp, Zt, 4000, np.random.default_rng(1))
    m_lat, s_lat = gp.predict(Zt, include_noise=False)
    assert np.allclose(S.mean(axis=0), m_lat, atol=4 * s_lat.max() / np.sqrt(4000) + 1e-9)
    assert np.allclose(S.std(axis=0), s_lat, rtol=0.1, atol=1e-6)


def test_powerlaw_recovers_exponents():
    rng = np.random.default_rng(1)
    X = np.column_stack(
        [10 ** rng.uniform(2, 3, 60), rng.uniform(5, 30, 60), rng.uniform(2, 12, 60)]
    )
    y = 0.4 * X[:, 0] ** 0.55 * X[:, 1] ** 0.12 * X[:, 2] ** -0.3
    pl = fit_powerlaw(X, y * np.exp(0.01 * rng.standard_normal(60)))
    assert np.allclose(pl.exponents, [0.55, 0.12, -0.3], atol=0.02)
    ci = pl.ci(0.95)
    assert np.all((ci[1:, 0] <= [0.55, 0.12, -0.3]) | np.isclose(ci[1:, 0], [0.55, 0.12, -0.3]))
    assert pl.C == pytest.approx(0.4, rel=0.1)


def test_pod_recovers_known_modes():
    n_c = 400
    x = np.linspace(0, 1, n_c)
    w = np.full(n_c, 1.0 / n_c)
    phi1 = np.sin(2 * np.pi * x)
    phi2 = np.sin(4 * np.pi * x)
    phi1 /= np.sqrt(np.sum(w * phi1**2))
    phi2 /= np.sqrt(np.sum(w * phi2**2))
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    U = 3.0 * np.outer(np.cos(t), phi1) + 1.0 * np.outer(np.sin(2 * t), phi2) + 5.0
    pod = snapshot_pod(U, w)
    assert len(pod.energy) == 2
    assert pod.energy_fraction[0] == pytest.approx(9 / 10, rel=1e-6)
    assert abs(np.sum(w * pod.modes[0, :, 0] * phi1)) == pytest.approx(1.0, rel=1e-6)
    assert abs(np.sum(w * pod.modes[1, :, 0] * phi2)) == pytest.approx(1.0, rel=1e-6)
    assert pod.n_modes_for(0.9) == 1 and pod.n_modes_for(0.99) == 2
    rec = pod.mean[:, 0] + pod.coeffs @ pod.modes[:, :, 0]
    assert np.allclose(rec, U, atol=1e-9)


def test_pca_and_field_surrogate(cfg):
    rng = np.random.default_rng(2)
    B = cfg.z_bounds
    Z = B[:, 0] + rng.random((30, 3)) * (B[:, 1] - B[:, 0])
    g = np.linspace(-2, 2, 81)
    Y = (Z[:, :1] * 3) * np.exp(-0.5 * (g / (0.5 + 0.1 * Z[:, 2:3])) ** 2) + 2.0
    pca = fit_pca(Y, 0.99)
    assert pca.retained_fraction >= 0.99
    assert np.allclose(pca.reconstruct(pca.project(Y)), Y, atol=0.2 * Y.std())
    f = FieldPODGP(cfg.gp, B, 0.99).fit(Z[:24], Y[:24])
    mean, sd = f.predict(Z[24:])
    assert np.median(relative_l2(mean, Y[24:])) < 0.05
    assert np.all(sd > 0)
