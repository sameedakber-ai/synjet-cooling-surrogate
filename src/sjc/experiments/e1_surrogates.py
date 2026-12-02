"""E1: scalar GPs and the POD-GP field surrogate, validated on the holdout design.

Scalar outputs are modelled in log space (log Nu_avg, log Nu_0, log P*) with
the inputs z = (log10 Re, L0/d, H/d). Holdout R^2 is computed on the original
scale with the back-transformed predictive median exp(mean); 90% intervals
are the log-space intervals transformed back (coverage is invariant).

If a gate fails, ``design.n_add`` points are added at the maximum total
predictive variance over a Sobol candidate set (greedy, with the kernel
hyperparameters held fixed and the selected points added with their
predicted means, which leaves the variance exact), the CFD is run there and
the models are refitted; at most ``design.max_add_rounds`` times. The holdout
values are never used for fitting or for choosing points.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from sjc.config import Config
from sjc.experiments.common import (
    Y_COLS,
    Paths,
    load_results,
    load_runs,
    results_frame,
    run_points,
    sobol_design,
    write_json,
    zs,
)
from sjc.nondim import to_z
from sjc.surrogates.field_pod_gp import FieldPODGP, relative_l2
from sjc.surrogates.gp import GP, length_scales

log = logging.getLogger(__name__)


def train_splits(cfg: Config, rounds: int | None = None) -> tuple[str, ...]:
    """Splits of the training set after ``rounds`` addition rounds (all by default)."""
    n = cfg.design.max_add_rounds if rounds is None else rounds
    return ("train", *(f"added{k + 1}" for k in range(n)))


def fit_scalar_gps(cfg: Config, df: pd.DataFrame) -> dict[str, GP]:
    """One GP per scalar output, fitted to the log of the output."""
    Z = zs(cfg, df)
    return {y: GP(cfg.gp, cfg.z_bounds).fit(Z, np.log(df[y].to_numpy())) for y in Y_COLS}


def profiles(cfg: Config, paths: Paths, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Grid (m,) in d and the (n, m) Nu(x) profiles of the runs of a table."""
    res = load_results(cfg, paths, df)
    return res[0].profile_x, np.array([r.Nu_profile for r in res])


def fit_field(cfg: Config, paths: Paths, df: pd.DataFrame) -> FieldPODGP:
    _, Y = profiles(cfg, paths, df)
    return FieldPODGP(cfg.gp, cfg.z_bounds, cfg.field_pod.energy).fit(zs(cfg, df), Y)


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2))


SE_COLS = {"Nu_avg": "Nu_avg_se_rel", "Nu_0": "Nu_0_se_rel", "P_star": "P_hyd_se_rel"}


def r2_noise_ceiling(y: np.ndarray, se_rel: np.ndarray) -> float:
    """Post hoc: the expected R^2 of a perfect predictor of the long-time mean,
    given each test value's own sampling standard error (relative)."""
    se = np.nan_to_num(np.asarray(se_rel, dtype=float)) * y
    return float(1.0 - np.sum(se**2) / np.sum((y - np.mean(y)) ** 2))


def scalar_metrics(cfg: Config, gp: GP, Z: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """R^2, RMSE (original scale) and interval coverage of one GP on test points."""
    mu, sd = gp.predict(Z)
    q = stats.norm.ppf(0.5 + cfg.targets.coverage_nominal / 2)
    ly = np.log(y)
    inside = np.abs(ly - mu) <= q * sd
    pred = np.exp(mu)
    return {
        "r2": r2(y, pred),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "max_rel_err": float(np.max(np.abs(pred - y) / y)),
        "coverage": float(np.mean(inside)),
        "n": len(y),
        "y": y.tolist(),
        "pred": pred.tolist(),
        "lo": np.exp(mu - q * sd).tolist(),
        "hi": np.exp(mu + q * sd).tolist(),
        "length_scales": length_scales(gp.kernel).tolist(),
        "noise": float(gp.state.noise) if gp.state else None,
    }


def evaluate(cfg: Config, paths: Paths, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    gps = fit_scalar_gps(cfg, train)
    Zt = zs(cfg, test)
    scal = {y: scalar_metrics(cfg, gps[y], Zt, test[y].to_numpy()) for y in Y_COLS}
    for y in Y_COLS:
        if SE_COLS[y] in test:
            scal[y]["r2_noise_ceiling_post_hoc"] = r2_noise_ceiling(
                test[y].to_numpy(), test[SE_COLS[y]].to_numpy()
            )
            scal[y]["median_se_rel"] = float(np.nanmedian(test[SE_COLS[y]].to_numpy()))
    field = fit_field(cfg, paths, train)
    grid, Yt = profiles(cfg, paths, test)
    mean, sd = field.predict(Zt)
    err = relative_l2(mean, Yt)
    assert field.pca is not None
    t = cfg.targets
    lo_c, hi_c = t.coverage_range
    gates = {
        **{f"r2_{y}": scal[y]["r2"] >= t.holdout_r2 for y in Y_COLS},
        **{f"coverage_{y}": lo_c <= scal[y]["coverage"] <= hi_c for y in Y_COLS},
        "field_rel_l2": float(np.median(err)) <= t.field_rel_l2_median,
    }
    return {
        "n_train": len(train),
        "n_test": len(test),
        "scalars": scal,
        "field": {
            "n_modes": field.pca.n_keep,
            "variance_fraction": field.pca.variance_fraction.tolist(),
            "retained": field.pca.retained_fraction,
            "rel_l2": err.tolist(),
            "rel_l2_median": float(np.median(err)),
            "rel_l2_max": float(np.max(err)),
            "grid": grid.tolist(),
            "modes": field.pca.modes.tolist(),
            "mean_profile": field.pca.mean.tolist(),
            "test_pred": mean.tolist(),
            "test_sd": sd.tolist(),
            "test_true": Yt.tolist(),
        },
        "gates": gates,
        "pass": all(gates.values()),
    }


def select_max_variance(
    cfg: Config, gps: dict[str, GP], train: pd.DataFrame, n: int, seed: int
) -> np.ndarray:
    """Greedy batch of n physical points with the largest summed standardised
    predictive variance (latent) over a Sobol candidate set.

    After each pick the point is appended to every GP with its predicted mean
    and the hyperparameters fixed, so the next variance accounts for it.
    """
    X_cand = sobol_design(cfg, cfg.design.n_candidates, seed)
    Zc = to_z(X_cand, cfg.log_mask)
    Z = zs(cfg, train)
    Y = {name: np.log(train[name].to_numpy()) for name in gps}
    work = dict(gps)
    picked: list[int] = []
    for _ in range(n):
        total = np.zeros(len(Zc))
        for g in work.values():
            assert g.state is not None
            total += (g.predict(Zc, include_noise=False)[1] / g.state.y_std) ** 2
        total[picked] = -np.inf
        i = int(np.argmax(total))
        picked.append(i)
        Z = np.vstack([Z, Zc[i]])
        for name, g in work.items():
            assert g.state is not None
            mu, _ = g.predict(Zc[i : i + 1], include_noise=False)
            Y[name] = np.concatenate([Y[name], mu])
            work[name] = GP(cfg.gp, cfg.z_bounds).fit(Z, Y[name], kernel=g.state.kernel)
    return X_cand[picked]


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    rounds = []
    holdout = load_runs(paths, ("holdout",))
    for k in range(cfg.design.max_add_rounds + 1):
        # round k uses only the points added in earlier rounds, so that a rerun
        # repeats the same selections (and finds their CFD results in the cache)
        train = load_runs(paths, train_splits(cfg, k))
        ev = evaluate(cfg, paths, train, holdout)
        rounds.append({"round": k, "n_train": len(train), "gates": ev["gates"], "pass": ev["pass"]})
        log.info("E1 round %d: n_train=%d pass=%s", k, len(train), ev["pass"])
        if ev["pass"] or k == cfg.design.max_add_rounds:
            break
        split = f"added{k + 1}"
        X_new = select_max_variance(
            cfg,
            fit_scalar_gps(cfg, train),
            train,
            cfg.design.n_add,
            cfg.design.seed_train + 100 + k,
        )
        res = run_points(cfg, paths, X_new)
        new = results_frame(res, X_new, split, cfg)
        p = paths.table("runs_added.csv")
        old = pd.read_csv(p) if p.exists() else None
        old = old[old["split"] != split] if old is not None else None
        pd.concat([old, new] if old is not None else [new], ignore_index=True).to_csv(
            p, index=False
        )
    # cost of one surrogate evaluation (three scalar GPs and the field) against CFD
    gps = fit_scalar_gps(cfg, train)
    field = fit_field(cfg, paths, train)
    z = zs(cfg, holdout.iloc[:1])
    t0 = time.perf_counter()
    n_rep = 200
    for _ in range(n_rep):
        for g in gps.values():
            g.predict(z)
        field.predict(z)
    t_eval = (time.perf_counter() - t0) / n_rep
    cfd = load_runs(paths, ("train", "holdout"))["wall_time"].to_numpy()
    out = {
        **ev,
        "rounds": rounds,
        "n_added": int(len(train) - (load_runs(paths, ("train",)).shape[0])),
        "surrogate_eval_s": t_eval,
        "cfd_median_s": float(np.median(cfd)),
        "speedup": float(np.median(cfd) / t_eval),
        "holdout_x": holdout[["Re", "L0_d", "H_d"]].to_numpy().tolist(),
        "z_holdout": zs(cfg, holdout).tolist(),
    }
    write_json(paths.result("e1", "e1.json"), out)
    return out
