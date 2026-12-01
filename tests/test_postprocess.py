import numpy as np
import pytest

from sjc.postprocess import (
    actuation_power,
    cycle_means,
    energy_balance,
    mass_balance,
    parse_field_value,
    parse_patch_vector,
    periodic_converged,
    profile_on_grid,
    relative_changes,
    strip_nusselt,
    symmetry_index,
    window_mean,
)
from tests.conftest import FIXTURES


def test_parse_real_outputs():
    t, cols = parse_field_value((FIXTURES / "stripFlux.dat").read_text())
    assert list(cols) == ["areaNormalIntegrate(grad(T))"]
    assert t[0] == 0.0 and np.all(np.diff(t) > 0)
    _, c2 = parse_field_value((FIXTURES / "slotConv.dat").read_text())
    assert set(c2) == {"sum(p)", "sum(magSqr(U))", "sum(T)"}
    g = parse_patch_vector((FIXTURES / "gradTMean_patch").read_text(), "strip")
    c = parse_patch_vector((FIXTURES / "C_patch").read_text(), "strip")
    assert g.shape == c.shape == (48, 3)
    # the strip lies at |x| <= 2 mm on the target wall y = H = 7 mm
    assert np.all(np.abs(c[:, 0]) < 2e-3) and np.allclose(c[:, 1], 7e-3)
    # heat flows from the hot wall into the fluid: dT/dy > 0 below the top wall
    assert np.all(g[:, 1] > 0)
    with pytest.raises(ValueError):
        parse_patch_vector((FIXTURES / "C_patch").read_text(), "nosuchpatch")


def test_cycle_means_of_sinusoid():
    P = 0.01
    t = np.linspace(0, 5 * P, 5001)
    y = 3.0 + 2.0 * np.sin(2 * np.pi * t / P) + 0.1 * t / P
    m = cycle_means(t, y, P, 5)
    assert np.allclose(m, 3.0 + 0.1 * (np.arange(5) + 0.5), atol=1e-6)
    assert window_mean(t, y, P, 2 * P) == pytest.approx(m[1])


def test_periodic_detection():
    v = 10.0 * (1 - 0.5 * 0.5 ** np.arange(1, 20))
    r = relative_changes(v)
    assert r[0] > r[-1]
    n_conv = next(i for i in range(4, 20) if periodic_converged(v[:i], 0.01, 3))
    assert np.all(r[n_conv - 4 : n_conv - 1] < 0.01)
    assert not periodic_converged(v[: n_conv - 1], 0.01, 3)
    assert not periodic_converged(np.array([1.0, 1.0]), 0.01, 3)


def test_mass_balance_sine():
    P, U, A = 0.002, 10.0, 1e-6
    t = np.linspace(0, P, 4001)
    phi = -U * A * np.sin(2 * np.pi * t / P)  # outward flux: blowing first
    mb = mass_balance(t, phi, 0.0, P)
    assert abs(mb.net) / mb.blown < 1e-6
    assert mb.blown == pytest.approx(U * A * P / np.pi, rel=1e-6)


def test_actuation_power_sign():
    t = np.linspace(0, 1, 101)
    # blowing (phi < 0) against p > 0 delivers power to the fluid
    P = actuation_power(t, -np.ones_like(t) * 2.0, np.zeros_like(t), 1.2, 1e-3, 0, 1)
    assert P == pytest.approx(1.2 * 2.0 / 1e-3)


def test_energy_balance_synthetic():
    t = np.linspace(0, 1, 201)
    alpha, T_inf = 2e-5, 300.0
    strip = (t, np.full_like(t, 5.0))  # q_in = alpha * 5
    q_out_adv = 0.8 * alpha * 5.0
    conv = [(t, np.full_like(t, q_out_adv + T_inf * 1e-3))]
    phi = [(t, np.full_like(t, 1e-3))]
    diff = [(t, np.zeros_like(t))]
    T_int = (t, 0.2 * alpha * 5.0 * t)
    eb = energy_balance(alpha, T_inf, 0.0, 1.0, strip, conv, phi, diff, T_int)
    assert eb.rel == pytest.approx(0.2)
    assert eb.rel_closure == pytest.approx(0.0, abs=1e-12)


def test_nusselt_and_profile():
    # uniform gradient G over a strip w: Nu = G d / dT
    assert strip_nusselt(np.array([4e-3 * 1e-3 * 500.0]), 1e-3, 4e-3, 1e-3, 20.0)[0] == (
        pytest.approx(500.0 * 1e-3 / 20.0)
    )
    xf = np.linspace(-1.9, 1.9, 39)
    grid = np.linspace(-2, 2, 81)
    prof = profile_on_grid(xf, np.exp(-(xf**2)), grid)
    assert prof[40] == pytest.approx(1.0, abs=2e-3)
    assert symmetry_index(grid, prof) < 1e-12


def test_window_stats_white_noise_and_drift():
    from sjc.postprocess import window_stats

    rng = np.random.default_rng(3)
    v = 10.0 + 0.5 * rng.standard_normal(400)
    st = window_stats(v)
    assert st.mean == pytest.approx(10.0, abs=0.1)
    assert st.sd == pytest.approx(0.5, rel=0.1)
    assert st.se == pytest.approx(st.sd / np.sqrt(st.n_eff))
    assert abs(st.drift_z) < 3
    drifting = 10.0 + np.linspace(0, 2, 40) + 0.1 * rng.standard_normal(40)
    assert window_stats(drifting).drift_z > 3
