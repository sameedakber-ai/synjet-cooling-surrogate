"""E5: Sobol indices of Nu_avg and P* on the GP means over the design box
(uniform in log10 Re, L0/d, H/d)."""

from __future__ import annotations

from typing import Any

import numpy as np

from sjc.config import Config
from sjc.experiments.common import Y_COLS, Paths, load_runs, write_json
from sjc.experiments.e1_surrogates import fit_scalar_gps, train_splits
from sjc.sensitivity import sobol_indices


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    gps = fit_scalar_gps(cfg, load_runs(paths, train_splits(cfg)))
    names = ["log10 Re", "L0/d", "H/d"]
    out: dict[str, Any] = {}
    for y in ("Nu_avg", "P_star"):
        assert y in Y_COLS
        gp = gps[y]
        out[y] = sobol_indices(
            lambda Z, g=gp: np.exp(g.predict(Z, include_noise=False)[0]),
            names,
            cfg.z_bounds,
            cfg.sensitivity.n_base,
            cfg.sensitivity.n_bootstrap,
            cfg.seed,
        )
    write_json(paths.result("e5", "e5.json"), out)
    return out
