"""Tests of the v2 statistics, the interval integrals and the heteroscedastic GP."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sjc.postprocess import interval_integrals, window_integral
from sjc.surrogates.gp import GP
from sjc.v2stats import (
    BatchMean,
    balance_ratios,
    batch_means,
    first_equilibrated,
    paired_bias,
    rel_diff,
    richardson,
    window_rel_change,
)


def test_batch_means_iid_matches_classical_se():
    rng = np.random.default_rng(1)
    v = rng.normal(10.0, 1.0, 4500)
    bm = batch_means(v, 5)
    assert bm.n_batches == 900
    assert bm.mean == pytest.approx(v.mean())
    assert bm.se == pytest.approx(1.0 / math.sqrt(4500), rel=0.1)


def test_batch_means_drops_leading_values_and_needs_two_batches():
    bm = batch_means(np.array([100.0, 1.0, 1.0, 3.0, 3.0]), 2)
    assert bm.n_batches == 2
    assert bm.se == pytest.approx(1.0)  # batch means 1 and 3
    with pytest.raises(ValueError):
        batch_means(np.ones(3), 2)


def test_window_rel_change_of_a_line():
    v = 10.0 + 0.1 * np.arange(11)  # rises by 1 over the window, mean 10.5
    assert window_rel_change(v) == pytest.approx(1.0 / 10.5)


def test_rel_diff_and_z():
    d = rel_diff(BatchMean(1.1, 0.011, 9, 5), BatchMean(1.0, 0.01, 9, 5))
    assert d.rel == pytest.approx(0.1)
    assert d.se == pytest.approx(1.1 * math.sqrt(0.01**2 + 0.01**2))
    assert d.z == pytest.approx(0.1 / d.se)


def test_richardson_recovers_order_and_limit():
    f = [1.0 + 0.3 * h**2 for h in (1.0, 1 / 1.5, 1 / 2.25)]
    r = richardson(*f, ratio=1.5)
    assert r.applicable
    assert r.order == pytest.approx(2.0)
    assert r.extrapolated == pytest.approx(1.0)
    assert not richardson(1.0, 1.1, 1.05, 1.5).applicable  # oscillatory


def test_balance_ratios_and_first_equilibrated():
    q_in = np.ones(40)
    q_out = np.concatenate([np.full(20, 0.5), np.full(20, 0.99)])
    storage = q_in - q_out
    r_q, r_s, r_c = balance_ratios(q_in, q_out, storage, 40, 10)
    assert r_q == pytest.approx(0.01)
    assert r_s == pytest.approx(0.01)
    assert r_c == pytest.approx(0.0)
    # the 10-cycle window first lies wholly in the balanced part at cycle 30
    assert first_equilibrated(q_in, q_out, storage, 15, 10, 0.03, 0.001) == 30
    assert first_equilibrated(q_in, q_out, storage, 15, 10, 0.001, 0.001) is None


def test_paired_bias_detects_mean_and_trend():
    rng = np.random.default_rng(3)
    Z = rng.uniform(0.0, 1.0, (40, 3))
    centre = np.full(3, 0.5)
    noise = rng.normal(0.0, 0.01, 40)
    flat = paired_bias(Z, noise, centre)
    assert not flat.systematic(0.01)
    shifted = paired_bias(Z, 0.05 + noise, centre)
    assert shifted.p_mean < 1e-6
    trend = paired_bias(Z, 0.2 * (Z[:, 2] - 0.5) + noise, centre)
    assert trend.p_regression < 1e-6
    assert trend.coef[3] == pytest.approx(0.2, abs=0.02)
    pred = trend.predict(np.array([[0.5, 0.5, 1.0]]), 0.05, centre)
    assert pred[0] == pytest.approx(0.1, abs=0.02)


def test_interval_integrals_match_window_integral():
    rng = np.random.default_rng(0)
    t = np.concatenate([[0.0], np.sort(rng.uniform(0, 10, 300)), [10.0]])
    y = np.sin(t) + rng.normal(0, 0.1, t.size)
    e = np.linspace(0.0, 10.0, 8)
    ref = [window_integral(t, y, e[k], e[k + 1]) for k in range(7)]
    assert np.allclose(interval_integrals(t, y, e), ref, atol=1e-12)


def test_gp_known_noise_reduces_to_homoscedastic_with_zero_noise(cfg):
    rng = np.random.default_rng(5)
    X = rng.uniform(cfg.z_bounds[:, 0], cfg.z_bounds[:, 1], (25, 3))
    y = np.sin(X[:, 0]) + 0.1 * X[:, 2]
    a = GP(cfg.gp, cfg.z_bounds).fit(X, y)
    b = GP(cfg.gp, cfg.z_bounds).fit(X, y, kernel=a.kernel, noise_var=np.zeros(25))
    assert np.allclose(a.predict(X[:5])[0], b.predict(X[:5])[0])


def test_gp_known_noise_widens_prediction(cfg):
    rng = np.random.default_rng(6)
    X = rng.uniform(cfg.z_bounds[:, 0], cfg.z_bounds[:, 1], (25, 3))
    y = np.sin(X[:, 0])
    g = GP(cfg.gp, cfg.z_bounds).fit(X, y)
    h = GP(cfg.gp, cfg.z_bounds).fit(X, y, kernel=g.kernel, noise_var=np.full(25, 0.01))
    _, sd0 = g.predict(X[:3], include_noise=False)
    _, sd1 = h.predict(X[:3], include_noise=False)
    assert np.all(sd1 > sd0)  # less trust in the data: wider latent posterior
    _, sd2 = h.predict(X[:3], noise_var=np.full(3, 0.04))
    _, sd3 = h.predict(X[:3])
    assert np.all(sd2**2 - sd3**2 == pytest.approx(0.04))


def _series(n: int, drift_per_cycle: float = 0.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    nu = 8.0 * (1.0 + drift_per_cycle * k) + rng.normal(0, 0.4, n)
    return {
        "key": "test",
        "n_cycles": n,
        "Nu_avg": nu,
        "Nu_0": nu * 1.1,
        "P_star": 6.0 + rng.normal(0, 0.1, n),
    }


def test_mesh_window_end_accepts_a_stationary_run(cfg):
    from sjc.experiments.v2_analysis import mesh_level_stats, mesh_window_end

    s = _series(60)
    assert mesh_window_end(cfg, s) == (60, True)
    st = mesh_level_stats(cfg, s)
    assert st["window"] == [16, 60]
    assert st["Nu_avg"]["n_batches"] == 9
    assert st["Nu_avg"]["mean"] == pytest.approx(np.mean(s["Nu_avg"][15:60]))


def test_mesh_window_end_extends_a_drifting_run(cfg):
    from sjc.experiments.v2_analysis import mesh_window_end

    s = _series(90, drift_per_cycle=-0.004)
    n, ok = mesh_window_end(cfg, s)
    assert n == 90 and not ok  # 0.4% per cycle fails 3% over 45 cycles at every check


def test_mesh_stop_rule_matches_window_end(cfg):
    from sjc.experiments.v2_cfd import mesh_stop

    stop = mesh_stop(cfg)
    s = _series(60)
    assert stop(s)
    assert not stop({**_series(61), "n_cycles": 61})  # only at the planned checkpoints


def test_cycle_records_skip_nul_residue(tmp_path):
    from sjc.simulators.openfoam import CYCLE_RECORDS, _read_cycle_records

    good = '{"cycle": 31, "nu_faces": [1.0, 2.0]}\n'
    (tmp_path / CYCLE_RECORDS).write_bytes(good.encode() + b"\x00" * 50 + b"\n")
    assert _read_cycle_records(tmp_path) == {31: [1.0, 2.0]}
