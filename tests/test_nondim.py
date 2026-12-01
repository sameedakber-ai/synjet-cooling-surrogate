import math

import numpy as np
import pytest

from sjc.nondim import (
    formation_ratio,
    from_z,
    jet_forms,
    stokes,
    strouhal,
    to_dimensional,
    to_dimensionless,
    to_z,
)


@pytest.mark.parametrize("x", [(100.0, 5.0, 2.0), (316.2, 17.5, 7.0), (1000.0, 30.0, 12.0)])
def test_round_trip(x):
    d, nu = 1e-3, 1.562e-5
    dm = to_dimensional(*x, d, nu)
    assert np.allclose(to_dimensionless(dm.U_max, dm.f, dm.H, d, nu), x, rtol=1e-12)
    # stroke length is the integral of U_max sin over the blowing half-period
    t = np.linspace(0, dm.period / 2, 20001)
    L0 = np.trapezoid(dm.U_max * np.sin(2 * np.pi * dm.f * t), t)
    assert L0 == pytest.approx(dm.L0, rel=1e-6)
    assert dm.U0 == pytest.approx(dm.L0 * dm.f)


def test_groups():
    Re, L0 = 400.0, 10.0
    assert strouhal(L0) == pytest.approx(0.1)
    assert stokes(Re, L0) ** 2 == pytest.approx(2 * math.pi * Re / L0)
    # Holman et al. (2005): Re_Ubar / S^2 with Ubar = 2 U0 equals (L0/d) / pi
    assert formation_ratio(Re, L0) == pytest.approx(L0 / math.pi)
    assert jet_forms(Re, 4.0, 1.0) and not jet_forms(Re, 3.0, 1.0)


def test_z_round_trip():
    mask = np.array([True, False, False])
    X = np.array([[100.0, 5.0, 2.0], [1000.0, 30.0, 12.0]])
    Z = to_z(X, mask)
    assert np.allclose(Z[:, 0], [2.0, 3.0])
    assert np.allclose(from_z(Z, mask), X)


def test_rejects_nonpositive():
    with pytest.raises(ValueError):
        to_dimensional(0.0, 5.0, 2.0, 1e-3, 1e-5)
