"""E4: multi-objective design of cooling against actuation power.

Two fronts are computed on a dense grid over (log10 Re, L0/d, H/d) with the
GP means:

(a) maximise Nu_avg and minimise P* = P_hyd / (rho U0^3 d), as specified;
(b) maximise Nu_avg and minimise Pi = P* Re^3 = P_hyd d / (rho nu^3), the
    actuation power made dimensionless with fluid properties and d only, so
    that it is proportional to the dimensional power for a fixed fluid and slot.
    P* hides the U0^3 growth of the power with Re; Pi does not. Both fronts
    were specified before any campaign result was seen (docs/DECISIONS.md).

Uncertainty: candidates that could be non-dominated within 3 standard
deviations are screened from the grid, ``pareto.n_samples`` joint posterior
samples of both latent GPs are drawn at the candidates, and the fraction of
samples in which a candidate is non-dominated is its probability of being
Pareto-optimal.

Check: ``pareto.n_checks`` points spread along each mean front are run with
fresh CFD. Gate: CFD Nu_avg and P* each lie within the GP 95% predictive
interval or within ``pareto.rel_tol`` of the GP median.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from sjc.config import Config
from sjc.experiments.common import Paths, load_runs, results_frame, run_points, write_json
from sjc.experiments.e1_surrogates import fit_scalar_gps, train_splits
from sjc.nondim import from_z, to_z
from sjc.pareto import pareto_mask, pareto_probability, screen_candidates, spread_along_front
from sjc.simulators.base import SimResult
from sjc.surrogates.gp import sample_latent

log = logging.getLogger(__name__)
LN10 = float(np.log(10.0))
MAX_CANDIDATES = 2000


def grid(cfg: Config) -> np.ndarray:
    """(n^3, 3) dense grid in surrogate inputs z."""
    axes = [np.linspace(lo, hi, cfg.pareto.grid_per_dim) for lo, hi in cfg.z_bounds]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def objectives(ln_nu: np.ndarray, ln_p: np.ndarray, z_re: np.ndarray, kind: str) -> np.ndarray:
    """(…, 2) objectives to minimise: (-ln Nu, ln P*) or (-ln Nu, ln Pi)."""
    second = ln_p if kind == "a" else ln_p + 3.0 * LN10 * z_re
    return np.stack([-ln_nu, second], axis=-1)


def front(cfg: Config, gps: dict[str, Any], Zg: np.ndarray, kind: str, seed: int) -> dict[str, Any]:
    g_nu, g_p = gps["Nu_avg"], gps["P_star"]
    mu_nu, sd_nu = g_nu.predict(Zg, include_noise=False)
    mu_p, sd_p = g_p.predict(Zg, include_noise=False)
    F = objectives(mu_nu, mu_p, Zg[:, 0], kind)
    S = np.column_stack([sd_nu, sd_p])
    mean_front = np.flatnonzero(pareto_mask(F))
    cand = screen_candidates(F, S, 3.0, MAX_CANDIDATES)
    cand = np.union1d(cand, mean_front)
    rng = np.random.default_rng(seed)
    s_nu = sample_latent(g_nu, Zg[cand], cfg.pareto.n_samples, rng)
    s_p = sample_latent(g_p, Zg[cand], cfg.pareto.n_samples, rng)
    prob = pareto_probability(objectives(s_nu, s_p, Zg[cand, 0], kind))
    order = np.argsort(F[mean_front, 0])
    mf = mean_front[order]
    picks = mf[spread_along_front(F[mf], cfg.pareto.n_checks)]
    X = from_z(Zg, cfg.log_mask)
    band = cand[prob >= cfg.pareto.near_front_prob]
    return {
        "kind": kind,
        "n_grid": len(Zg),
        "n_candidates": len(cand),
        "front_x": X[mf].tolist(),
        "front_nu": np.exp(mu_nu[mf]).tolist(),
        "front_p": np.exp(mu_p[mf]).tolist(),
        "band_x": X[band].tolist(),
        "band_nu": np.exp(mu_nu[band]).tolist(),
        "band_p": np.exp(mu_p[band]).tolist(),
        "band_prob": prob[np.isin(cand, band)].tolist(),
        "front_prob": prob[np.searchsorted(cand, mf)].tolist(),
        "check_idx": picks.tolist(),
        "check_x": X[picks].tolist(),
    }


def check(
    cfg: Config, gps: dict[str, Any], X: np.ndarray, res: list[SimResult | None]
) -> dict[str, Any]:
    """Compare CFD results at the check points with the GP intervals."""
    q = stats.norm.ppf(0.5 + cfg.pareto.interval / 2)

    Z = to_z(X, cfg.log_mask)
    rows = []
    for i, r in enumerate(res):
        row: dict[str, Any] = {"x": X[i].tolist()}
        for y in ("Nu_avg", "P_star"):
            mu, sd = gps[y].predict(Z[i : i + 1])
            med, lo, hi = np.exp(mu[0]), np.exp(mu[0] - q * sd[0]), np.exp(mu[0] + q * sd[0])
            row[f"{y}_gp"], row[f"{y}_lo"], row[f"{y}_hi"] = med, lo, hi
            if r is None:
                row[f"{y}_cfd"], row[f"{y}_ok"] = None, False
                continue
            v = r.output(y)
            row[f"{y}_cfd"] = v
            row[f"{y}_rel"] = abs(v - med) / med
            row[f"{y}_ok"] = bool(lo <= v <= hi or abs(v - med) / med <= cfg.pareto.rel_tol)
        row["converged"] = None if r is None else r.converged
        row["ok"] = row["Nu_avg_ok"] and row["P_star_ok"]
        rows.append(row)
    return {"rows": rows, "pass": all(r["ok"] for r in rows)}


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    gps = fit_scalar_gps(cfg, load_runs(paths, train_splits(cfg)))
    Zg = grid(cfg)
    out: dict[str, Any] = {
        kind: front(cfg, gps, Zg, kind, cfg.seed + (0 if kind == "a" else 1)) for kind in "ab"
    }
    # all check points in one parallel batch
    X_all = np.vstack([np.array(out[k]["check_x"]) for k in "ab"])
    res_all = run_points(cfg, paths, X_all)
    n = cfg.pareto.n_checks
    frames = []
    for i, kind in enumerate("ab"):
        X, res = X_all[i * n : (i + 1) * n], res_all[i * n : (i + 1) * n]
        frames.append(results_frame(res, X, f"check_{kind}", cfg))
        out[kind]["check"] = check(cfg, gps, X, res)
    pd.concat(frames, ignore_index=True).to_csv(paths.table("runs_checks.csv"), index=False)
    for kind in "ab":
        f = out[kind]
        log.info(
            "E4 front %s: %d front points, check pass=%s",
            kind,
            len(f["front_x"]),
            f["check"]["pass"],
        )
    write_json(paths.result("e4", "e4.json"), out)
    return out
