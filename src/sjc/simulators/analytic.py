"""Analytic stand-in backend for tests (never used for reported results).

A smooth, cheap function of (Re, L0/d, H/d) with the same output structure as
the CFD backend: a Gaussian-shaped Nu(x) profile whose peak and width depend
on the inputs, a strip average computed from that profile, and a power
coefficient. It also produces a geometric approach to a periodic state so
that the convergence logic is exercised.
"""

from __future__ import annotations

import time

import numpy as np

from sjc.cache import ResultCache, canonical_x, hash_payload
from sjc.config import Config, to_dict
from sjc.nondim import formation_ratio, jet_forms, stokes
from sjc.postprocess import periodic_converged
from sjc.simulators.base import SimResult

BACKEND_VERSION = 1


def analytic_profile(x: tuple[float, ...], grid: np.ndarray) -> np.ndarray:
    """Nu(x) on ``grid`` (in d) for x = (Re, L0/d, H/d)."""
    Re, L0, H = x
    peak = 0.6 * Re**0.5 * L0**0.1 * H**-0.25
    width = 0.8 + 0.15 * H + 0.02 * L0
    return peak * (0.35 + 0.65 * np.exp(-0.5 * (grid / width) ** 2))


def analytic_power(x: tuple[float, ...]) -> float:
    """P* for x = (Re, L0/d, H/d)."""
    Re, L0, H = x
    return 3.0 + 40.0 / Re**0.5 + 0.02 * L0 + 0.3 / H


class AnalyticSimulator:
    """Analytic backend with the CFD result layout; results are cached like CFD runs."""

    name = "analytic"

    def __init__(self, cfg: Config, cache: ResultCache) -> None:
        self.cfg = cfg
        self.cache = cache

    def cache_key(self, x: np.ndarray | tuple[float, ...]) -> str:
        return hash_payload(
            {
                "backend": self.name,
                "version": BACKEND_VERSION,
                "x": canonical_x(x),
                "geometry": to_dict(self.cfg.geometry),
                "periodic": to_dict(self.cfg.periodic),
            }
        )

    def run(self, x: np.ndarray | tuple[float, ...], snapshots: bool = False) -> SimResult:
        x = tuple(canonical_x(x))
        key = self.cache_key(x)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        t0 = time.perf_counter()
        g, pc = self.cfg.geometry, self.cfg.periodic
        half = g.strip_width_d / 2
        grid = np.linspace(-half, half, g.n_profile)
        prof = analytic_profile(x, grid)
        nu_avg = float(np.trapezoid(prof, grid) / (grid[-1] - grid[0]))
        cycles: list[float] = []
        converged = False
        n = 0
        for n in range(1, pc.max_cycles + 1):
            cycles.append(nu_avg * (1.0 - 0.5 * 0.6**n))
            if n >= pc.min_cycles and periodic_converged(
                np.array(cycles), pc.tolerance, pc.n_consecutive
            ):
                converged = True
                break
        Re, L0, _ = x
        result = SimResult(
            x=x,
            Nu_avg=float(np.mean(cycles[-pc.average_last :])),
            Nu_0=float(np.interp(0.0, grid, prof)),
            P_star=analytic_power(x),
            profile_x=grid,
            Nu_profile=prof,
            converged=converged,
            n_cycles=n,
            cycle_nu=np.array(cycles),
            wall_time=time.perf_counter() - t0,
            backend=self.name,
            key=key,
            extra={
                "mass_rel": 0.0,
                "energy_rel": 0.0,
                "energy_rel_closure": 0.0,
                "formation_ratio": formation_ratio(Re, L0),
                "jet_forms": jet_forms(Re, L0, self.cfg.formation.K),
                "strouhal": 1.0 / L0,
                "stokes": stokes(Re, L0),
                "symmetry_index": 0.0,
                "n_cells": 0,
            },
        )
        self.cache.put(result)
        return result
