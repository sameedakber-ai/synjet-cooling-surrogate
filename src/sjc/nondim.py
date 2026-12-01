"""Mapping between the dimensionless inputs and the dimensional case settings.

Conventions (Smith and Glezer 1998):
- The slot exit velocity is u(t) = U_max sin(2 pi f t).
- The stroke length L0 is the fluid column ejected during the blowing half-cycle,
  L0 = integral of u over 0 <= t <= 1/(2f) = U_max / (pi f).
- The velocity scale U0 = L0 f = U_max / pi is the stroke length per period
  (the blowing displacement averaged over the full cycle).
- Re = U0 d / nu, L0/d = U0 / (f d), H/d = jet-to-wall spacing / slot width.

Derived groups:
- Strouhal number Sr = f d / U0 = d / L0.
- Stokes number S = sqrt(2 pi f d^2 / nu) = sqrt(2 pi Re / (L0/d)).

Formation criterion (Holman et al. 2005, Eqs. 1 to 8): a jet forms if
1/Sr = Re_U / S^2 > K, where Re_U = U_bar d / nu uses the exit velocity
averaged over the blowing half-cycle, U_bar = 2 U0, and Sr = omega d / U_bar.
For a slot (2D) jet K is about 1 (0.16 for axisymmetric jets). With the
definitions above, Re_U / S^2 = (L0/d) / pi, so the criterion is L0/d > pi K.

All functions are pure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Dimensional:
    """Dimensional settings of one case.

    Attributes:
        U0: velocity scale U_max / pi, m/s.
        U_max: peak slot velocity, m/s.
        f: actuation frequency, Hz.
        period: 1 / f, s.
        H: jet-to-wall spacing, m.
        L0: stroke length, m.
    """

    U0: float
    U_max: float
    f: float
    period: float
    H: float
    L0: float


def to_dimensional(Re: float, L0_d: float, H_d: float, d: float, nu: float) -> Dimensional:
    """Dimensional settings from (Re, L0/d, H/d); d in m, nu in m^2/s."""
    if min(Re, L0_d, H_d, d, nu) <= 0:
        raise ValueError("all inputs must be positive")
    U0 = Re * nu / d
    f = U0 / (L0_d * d)
    return Dimensional(U0=U0, U_max=math.pi * U0, f=f, period=1.0 / f, H=H_d * d, L0=L0_d * d)


def to_dimensionless(U_max: float, f: float, H: float, d: float, nu: float) -> tuple[float, ...]:
    """(Re, L0/d, H/d) from the peak velocity (m/s), frequency (Hz) and spacing (m)."""
    U0 = U_max / math.pi
    return (U0 * d / nu, U0 / (f * d), H / d)


def strouhal(L0_d: float) -> float:
    """Sr = f d / U0 = 1 / (L0/d)."""
    return 1.0 / L0_d


def stokes(Re: float, L0_d: float) -> float:
    """S = sqrt(2 pi f d^2 / nu) = sqrt(2 pi Re / (L0/d))."""
    return math.sqrt(2.0 * math.pi * Re / L0_d)


def formation_ratio(Re: float, L0_d: float) -> float:
    """Holman et al. (2005) ratio Re_U / S^2 with Re_U = 2 Re; equals (L0/d) / pi."""
    return 2.0 * Re / stokes(Re, L0_d) ** 2


def jet_forms(Re: float, L0_d: float, K: float) -> bool:
    """Holman et al. (2005) criterion Re_U / S^2 > K (Re_U = 2 Re)."""
    return formation_ratio(Re, L0_d) > K


def to_z(X: np.ndarray, log_mask: np.ndarray) -> np.ndarray:
    """Surrogate inputs: (n, 3) physical (Re, L0/d, H/d) to (log10 Re, L0/d, H/d)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return np.where(log_mask, np.log10(X), X)


def from_z(Z: np.ndarray, log_mask: np.ndarray) -> np.ndarray:
    """Inverse of :func:`to_z`."""
    Z = np.atleast_2d(np.asarray(Z, dtype=float))
    return np.where(log_mask, 10.0**Z, Z)


def power_star(P_hyd: float, rho: float, U0: float, d: float) -> float:
    """P* = P_hyd / (rho U0^3 d); P_hyd in W per metre of span."""
    return P_hyd / (rho * U0**3 * d)


def nusselt(q: float, d: float, k: float, dT: float) -> float:
    """Nu = q d / (k dT); q in W/m^2 into the fluid, dT = T_h - T_inf in K."""
    return q * d / (k * dT)
