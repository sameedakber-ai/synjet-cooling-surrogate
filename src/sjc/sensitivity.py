"""Variance-based (Sobol) global sensitivity of a surrogate with SALib."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample


def sobol_indices(
    f: Callable[[np.ndarray], np.ndarray],
    names: list[str],
    bounds: np.ndarray,
    n_base: int,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """First-order (S1) and total (ST) indices of f over a uniform box.

    Uses the Saltelli scheme (``SALib.sample.sobol``, n_base (2 d + 2) points)
    and returns S1, ST and their bootstrap 95% confidence half-widths, each a
    list in the order of ``names``.
    """
    problem = {"num_vars": len(names), "names": names, "bounds": np.asarray(bounds).tolist()}
    X = sobol_sample.sample(problem, n_base, calc_second_order=False, seed=seed)
    Y = np.asarray(f(X), dtype=float)
    res = sobol_analyze.analyze(
        problem, Y, calc_second_order=False, num_resamples=n_bootstrap, seed=seed
    )
    return {
        "names": names,
        "S1": res["S1"].tolist(),
        "S1_conf": res["S1_conf"].tolist(),
        "ST": res["ST"].tolist(),
        "ST_conf": res["ST_conf"].tolist(),
        "n_evaluations": len(X),
    }
