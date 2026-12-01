"""Simulator protocol and the result record shared by all backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

SCALAR_OUTPUTS = ("Nu_avg", "Nu_0", "P_star")


@dataclass
class SimResult:
    """Parsed outputs of one synthetic-jet impingement simulation.

    Attributes:
        x: (Re, L0/d, H/d).
        Nu_avg: cycle- and strip-averaged Nusselt number (based on d and T_h - T_inf).
        Nu_0: cycle-averaged stagnation (x = 0) Nusselt number.
        P_star: time-averaged hydrodynamic actuation power P_hyd / (rho U0^3 d).
        profile_x: (n_profile,) strip coordinate x/d of the Nu(x) grid.
        Nu_profile: (n_profile,) cycle-averaged local Nusselt number on that grid.
        converged: True if the result is usable: either the periodic criterion was met
            (``extra["regime"] == "periodic"``), or the run reached the cycle cap and
            its averaging window shows no significant drift (statistically stationary).
        n_cycles: number of cycles simulated.
        cycle_nu: (n_cycles,) cycle-mean strip Nusselt number of each cycle.
        wall_time: simulator wall-clock time, s.
        backend: name of the backend.
        key: cache key (empty if uncached).
        extra: diagnostics (balances, formation, mesh size, symmetry, ...).
    """

    x: tuple[float, ...]
    Nu_avg: float
    Nu_0: float
    P_star: float
    profile_x: np.ndarray
    Nu_profile: np.ndarray
    converged: bool
    n_cycles: int
    cycle_nu: np.ndarray
    wall_time: float
    backend: str
    key: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def output(self, name: str) -> float:
        if name not in SCALAR_OUTPUTS:
            raise KeyError(f"unknown output {name!r}")
        return float(getattr(self, name))

    def to_json(self) -> dict[str, Any]:
        return {
            "x": list(self.x),
            "Nu_avg": self.Nu_avg,
            "Nu_0": self.Nu_0,
            "P_star": self.P_star,
            "profile_x": np.asarray(self.profile_x).tolist(),
            "Nu_profile": np.asarray(self.Nu_profile).tolist(),
            "converged": self.converged,
            "n_cycles": self.n_cycles,
            "cycle_nu": np.asarray(self.cycle_nu).tolist(),
            "wall_time": self.wall_time,
            "backend": self.backend,
            "key": self.key,
            "extra": self.extra,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> SimResult:
        return cls(
            x=tuple(float(v) for v in d["x"]),
            Nu_avg=float(d["Nu_avg"]),
            Nu_0=float(d["Nu_0"]),
            P_star=float(d["P_star"]),
            profile_x=np.asarray(d["profile_x"], dtype=float),
            Nu_profile=np.asarray(d["Nu_profile"], dtype=float),
            converged=bool(d["converged"]),
            n_cycles=int(d["n_cycles"]),
            cycle_nu=np.asarray(d["cycle_nu"], dtype=float),
            wall_time=float(d["wall_time"]),
            backend=d["backend"],
            key=d.get("key", ""),
            extra=dict(d.get("extra", {})),
        )


class Simulator(Protocol):
    """A backend that maps x = (Re, L0/d, H/d) to a :class:`SimResult`."""

    name: str

    def run(self, x: np.ndarray | tuple[float, ...]) -> SimResult: ...

    def cache_key(self, x: np.ndarray | tuple[float, ...]) -> str: ...
