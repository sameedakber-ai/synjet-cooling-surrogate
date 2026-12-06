"""Parsing of OpenFOAM output and the pure post-processing of a run.

Covers periodic-state detection, cycle averages, the Nusselt numbers, the
hydrodynamic actuation power, and the mass and energy balances. All functions
are pure: they take text or arrays and return arrays or small records. The
parsers are adapted from the author's ``pcm-heatsink-surrogate`` project.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _numeric_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        rows.append(s.split())
    return rows


def parse_field_value(text: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Parse a ``volFieldValue.dat`` or ``surfaceFieldValue.dat`` file.

    Returns:
        times: (n,) s.
        columns: mapping from column header (e.g. ``volAverage(T)``) to (n,) values.
    """
    header: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("# Time"):
            header = line.lstrip("#").split()
    if header is None:
        raise ValueError("field-value file has no '# Time' header")
    rows = _numeric_rows(text)
    data = np.array([[float(v) for v in r] for r in rows], dtype=float).reshape(-1, len(header))
    times = data[:, 0]
    cols = {name: data[:, i] for i, name in enumerate(header) if i > 0}
    return dedupe_restarts(times, cols)


def dedupe_restarts(
    times: np.ndarray, cols: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Keep the last occurrence of any repeated time and sort by time."""
    order = np.argsort(times, kind="stable")
    t_sorted = times[order]
    keep = np.ones(len(t_sorted), dtype=bool)
    keep[:-1] = t_sorted[1:] != t_sorted[:-1]
    idx = order[keep]
    return times[idx], {k: v[idx] for k, v in cols.items()}


def merge_segments(
    segments: Sequence[tuple[np.ndarray, dict[str, np.ndarray]]],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Concatenate series written by successive restarts and drop repeated times.

    A restart from time t0 writes a new output directory whose first row repeats
    t0; the later segment wins.
    """
    if not segments:
        raise ValueError("no segments to merge")
    keys = segments[0][1].keys()
    t = np.concatenate([s[0] for s in segments])
    cols = {k: np.concatenate([s[1][k] for s in segments]) for k in keys}
    return dedupe_restarts(t, cols)


def parse_scalar_field(text: str) -> np.ndarray:
    """Parse the internalField of an ASCII OpenFOAM volScalarField; returns (n_cells,).

    Handles both ``uniform`` and ``nonuniform List<scalar>`` forms (the uniform
    form returns a length-1 array).
    """
    m = re.search(r"internalField\s+uniform\s+([^;]+);", text)
    if m:
        return np.array([float(m.group(1))])
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", text)
    if not m:
        raise ValueError("could not find internalField")
    n = int(m.group(1))
    body = text[m.end() :]
    vals = np.array(body[: body.index(")")].split(), dtype=float)
    if len(vals) != n:
        raise ValueError(f"expected {n} values, found {len(vals)}")
    return vals


def parse_vector_field(text: str) -> np.ndarray:
    """Parse the internalField of an ASCII volVectorField; returns (n_cells, 3)."""
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", text)
    if not m:
        raise ValueError("could not find a nonuniform vector internalField")
    n = int(m.group(1))
    body = text[m.end() :]
    vecs = re.findall(r"\(([^()]+)\)", body[: body.index("\n)")])
    arr = np.array([v.split() for v in vecs[:n]], dtype=float)
    if arr.shape != (n, 3):
        raise ValueError(f"expected ({n}, 3) values, found {arr.shape}")
    return arr


def parse_patch_vector(text: str, patch: str) -> np.ndarray:
    """Patch face values of an ASCII vector field file; returns (n_faces, 3).

    Reads the ``value`` entry of ``boundaryField/<patch>`` in either the
    ``uniform`` (returned as one row) or ``nonuniform List<vector>`` form.
    """
    m = re.search(r"\n\s*" + re.escape(patch) + r"\s*\n\s*\{", text)
    if not m:
        raise ValueError(f"patch {patch!r} not found")
    body = text[m.end() :]
    end = body.index("\n    }")
    body = body[:end]
    u = re.search(r"value\s+uniform\s+\(([^)]*)\)", body)
    if u:
        return np.array([u.group(1).split()], dtype=float)
    nm = re.search(r"value\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", body)
    if not nm:
        raise ValueError(f"patch {patch!r} has no vector value list")
    n = int(nm.group(1))
    vecs = re.findall(r"\(([^()]+)\)", body[nm.end() :])
    arr = np.array([v.split() for v in vecs[:n]], dtype=float)
    if arr.shape != (n, 3):
        raise ValueError(f"expected ({n}, 3) values, found {arr.shape}")
    return arr


# ---------------------------------------------------------------- cycles


def window_integral(t: np.ndarray, y: np.ndarray, t0: float, t1: float) -> float:
    """Trapezoidal integral of y(t) over [t0, t1], interpolating at the ends."""
    if t1 <= t0:
        raise ValueError("need t1 > t0")
    tol = 1e-9 * (t1 - t0)  # written times carry 12 significant digits
    if t0 < t[0] - tol or t1 > t[-1] + tol:
        raise ValueError(f"window [{t0}, {t1}] outside the series [{t[0]}, {t[-1]}]")
    inside = (t > t0) & (t < t1)
    tt = np.concatenate([[t0], t[inside], [t1]])
    yy = np.concatenate([[np.interp(t0, t, y)], y[inside], [np.interp(t1, t, y)]])
    return float(np.sum(0.5 * (yy[1:] + yy[:-1]) * np.diff(tt)))


def interval_integrals(t: np.ndarray, y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Trapezoidal integrals of y(t) over consecutive intervals [edges[k], edges[k + 1]].

    Equal to :func:`window_integral` on each interval (linear interpolation at
    the interval ends), computed from one cumulative integral, so the cost is
    linear in the series length. Returns shape (len(edges) - 1,).
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    e = np.asarray(edges, dtype=float)
    tol = 1e-9 * float(np.min(np.diff(e)))
    if e[0] < t[0] - tol or e[-1] > t[-1] + tol:
        raise ValueError(f"intervals [{e[0]}, {e[-1]}] outside the series [{t[0]}, {t[-1]}]")
    F = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])
    i = np.clip(np.searchsorted(t, e, side="right") - 1, 0, len(t) - 2)
    ye = np.interp(e, t, y)
    Fe = F[i] + 0.5 * (y[i] + ye) * (e - t[i])
    return np.diff(Fe)


def window_mean(t: np.ndarray, y: np.ndarray, t0: float, t1: float) -> float:
    """Time-weighted mean of y over [t0, t1]."""
    return window_integral(t, y, t0, t1) / (t1 - t0)


def cycle_means(t: np.ndarray, y: np.ndarray, period: float, n_cycles: int) -> np.ndarray:
    """(n_cycles,) time-weighted mean of y over each cycle [k P, (k + 1) P]."""
    return np.array([window_mean(t, y, k * period, (k + 1) * period) for k in range(n_cycles)])


def relative_changes(values: np.ndarray) -> np.ndarray:
    """(n - 1,) |v_k - v_(k-1)| / |v_k| of successive cycle values."""
    v = np.asarray(values, dtype=float)
    return np.abs(np.diff(v)) / np.maximum(np.abs(v[1:]), 1e-300)


def periodic_converged(values: np.ndarray, tol: float, n_consecutive: int) -> bool:
    """True if the last ``n_consecutive`` successive relative changes are all below tol."""
    r = relative_changes(values)
    return len(r) >= n_consecutive and bool(np.all(r[-n_consecutive:] < tol))


# ---------------------------------------------------------------- outputs


def strip_nusselt(
    flux_integral: np.ndarray, depth: float, width: float, d: float, dT: float
) -> np.ndarray:
    """Strip-averaged Nu from the integral of grad(T) . dS over the strip.

    Args:
        flux_integral: integral of grad(T) . S over the strip patch, K m (S outward).
        depth: mesh extrusion depth, m. width: strip width w, m. d: slot width, m.
        dT: T_h - T_inf, K.
    Returns:
        Nu = (mean wall-normal temperature gradient) d / dT, same shape as the input.
    """
    return np.asarray(flux_integral) / (depth * width) * d / dT


def profile_on_grid(x_faces: np.ndarray, nu_faces: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Interpolate face values of local Nu to a fixed grid (held constant beyond the
    outermost face centres)."""
    order = np.argsort(x_faces)
    return np.interp(grid, np.asarray(x_faces)[order], np.asarray(nu_faces)[order])


def actuation_power(
    t: np.ndarray,
    sum_phi_p: np.ndarray,
    sum_phi_u2: np.ndarray,
    rho: float,
    depth: float,
    t0: float,
    t1: float,
) -> float:
    """Time-averaged power delivered to the fluid at the slot-channel inlet, W/m.

    P_hyd = -(rho / depth) <sum_f phi_f (p_f + |U_f|^2 / 2)>, with kinematic
    pressure p (m^2/s^2) and face fluxes phi (m^3/s) positive out of the domain,
    so that blowing (phi < 0) against a positive pressure costs power.
    """
    y = -(rho / depth) * (np.asarray(sum_phi_p) + 0.5 * np.asarray(sum_phi_u2))
    return window_mean(t, y, t0, t1)


@dataclass(frozen=True)
class MassBalance:
    """Net and blown volume through the slot inlet over one window, m^3 (case depth)."""

    net: float
    blown: float

    @property
    def rel(self) -> float:
        """|net| / blown volume (the stroke volume)."""
        return abs(self.net) / self.blown


def mass_balance(t: np.ndarray, sum_phi: np.ndarray, t0: float, t1: float) -> MassBalance:
    """Net flux and blown volume through the slot inlet over [t0, t1]."""
    phi = np.asarray(sum_phi, dtype=float)
    net = window_integral(t, phi, t0, t1)
    blown = window_integral(t, np.maximum(-phi, 0.0), t0, t1)
    return MassBalance(net=net, blown=blown)


@dataclass(frozen=True)
class EnergyBalance:
    """Heat budget of the passive temperature over one window, in K m^3 (case depth).

    Multiply by rho cp to obtain J. ``q_in`` enters through the strip, ``q_out``
    leaves through the open boundaries (slot inlet and the lateral sides,
    advection relative to T_inf plus diffusion), ``storage`` is the change of the
    integral of T over the domain.
    """

    q_in: float
    q_out: float
    storage: float

    @property
    def rel(self) -> float:
        """|q_in - q_out| / q_in."""
        return abs(self.q_in - self.q_out) / abs(self.q_in)

    @property
    def rel_closure(self) -> float:
        """|q_in - q_out - storage| / q_in (zero up to discretisation error)."""
        return abs(self.q_in - self.q_out - self.storage) / abs(self.q_in)


def energy_balance(
    alpha: float,
    T_inf: float,
    t0: float,
    t1: float,
    strip: tuple[np.ndarray, np.ndarray],
    open_conv: Sequence[tuple[np.ndarray, np.ndarray]],
    open_phi: Sequence[tuple[np.ndarray, np.ndarray]],
    open_diff: Sequence[tuple[np.ndarray, np.ndarray]],
    t_int: tuple[np.ndarray, np.ndarray],
) -> EnergyBalance:
    """Cycle heat budget from function-object series, each given as (t, values).

    Args:
        alpha: thermal diffusivity, m^2/s. T_inf: ambient temperature, K.
        strip: integral of grad(T) . S over the strip (K m).
        open_conv: per open boundary, sum of phi T (K m^3/s).
        open_phi: per open boundary, sum of phi (m^3/s).
        open_diff: per open boundary, integral of grad(T) . S (K m).
        t_int: volume integral of T (K m^3).
    """
    q_in = alpha * window_integral(*strip, t0, t1)
    q_out = 0.0
    for (tc, c), (tp, p), (td, g) in zip(open_conv, open_phi, open_diff, strict=True):
        q_out += window_integral(tc, c, t0, t1) - T_inf * window_integral(tp, p, t0, t1)
        q_out -= alpha * window_integral(td, g, t0, t1)
    tt, Ti = t_int
    storage = float(np.interp(t1, tt, Ti) - np.interp(t0, tt, Ti))
    return EnergyBalance(q_in=q_in, q_out=q_out, storage=storage)


def symmetry_index(x: np.ndarray, nu: np.ndarray) -> float:
    """max |Nu(x) - Nu(-x)| / mean Nu over a profile on a grid symmetric about x = 0."""
    x = np.asarray(x)
    nu = np.asarray(nu)
    if not np.allclose(x, -x[::-1]):
        raise ValueError("grid must be symmetric about 0")
    return float(np.max(np.abs(nu - nu[::-1])) / np.mean(np.abs(nu)))


@dataclass(frozen=True)
class WindowStats:
    """Statistics of per-cycle values over an averaging window.

    Attributes:
        mean: window mean. sd: cycle-to-cycle standard deviation (ddof 1).
        rho1: lag-1 autocorrelation of the residuals about the two half-window
            means (clipped at 0).
        n_eff: effective number of independent cycles n (1 - rho1) / (1 + rho1).
        se: standard error of the mean, sd / sqrt(n_eff).
        drift_z: difference of the means of the two window halves divided by its
            standard error, computed from the pooled within-half scatter and
            inflated by sqrt((1 + rho1) / (1 - rho1)) for autocorrelation.
    """

    mean: float
    sd: float
    rho1: float
    n_eff: float
    se: float
    drift_z: float


def window_stats(values: np.ndarray) -> WindowStats:
    """Mean, scatter and a half-window drift statistic of per-cycle values (n >= 4)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 4:
        raise ValueError("need at least 4 cycles")
    sd = float(np.std(v, ddof=1))
    h = n // 2
    # residuals about each half's mean, so that a drift does not inflate rho1
    dv = np.concatenate([v[:h] - v[:h].mean(), v[h:] - v[h:].mean()])
    denom = float(np.sum(dv**2))
    rho1 = max(0.0, float(np.sum(dv[1:] * dv[:-1]) / denom)) if denom > 0 else 0.0
    factor = (1.0 - rho1) / (1.0 + rho1)
    n_eff = max(1.0, n * factor)
    se = sd / np.sqrt(n_eff)
    sd_w = float(np.sqrt(denom / (n - 2)))  # pooled within-half scatter
    se_diff = sd_w * np.sqrt(1.0 / h + 1.0 / (n - h)) / np.sqrt(max(factor, 1.0 / n))
    drift = float(v[h:].mean() - v[:h].mean())
    drift_z = drift / se_diff if se_diff > 0 else 0.0
    return WindowStats(float(v.mean()), sd, rho1, float(n_eff), float(se), float(drift_z))


def trend_per_cycle(values: np.ndarray) -> float:
    """Least-squares slope of per-cycle values divided by their mean (1/cycle)."""
    v = np.asarray(values, dtype=float)
    k = np.arange(len(v), dtype=float)
    slope = np.polyfit(k, v, 1)[0]
    return float(slope / np.mean(v))


def run_usable(periodic: bool, trend: float, tolerance: float) -> bool:
    """A run is used if it met the periodic criterion, or if the trend of its
    cycle-mean strip Nu over the averaging window is below the same tolerance
    per cycle (the analogue of the periodic criterion for an aperiodic series)."""
    return bool(periodic or abs(trend) < tolerance)
