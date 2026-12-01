"""E3: leave-one-condition-out extrapolation.

For each split, the GP (log Nu_avg) and the power law are fitted to the
training-design runs on one side of a threshold and tested on the other.
Reported: RMSE of Nu_avg for both models, the GP 90% coverage, and the ratio
of the mean GP predictive standard deviation (log space) on the test region
to that at the training points. No pass or fail: this is a finding.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from sjc.config import Config
from sjc.experiments.common import Paths, load_runs, write_json, zs
from sjc.experiments.e1_surrogates import train_splits
from sjc.surrogates.gp import GP
from sjc.surrogates.powerlaw import fit_powerlaw

X_COLS = ["Re", "L0_d", "H_d"]


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    pool = load_runs(paths, train_splits(cfg))
    q = stats.norm.ppf(0.5 + cfg.generalize.coverage / 2)
    out = []
    for sp in cfg.generalize.splits:
        test_mask = pool[sp.param].to_numpy() > sp.threshold
        tr, te = pool[~test_mask], pool[test_mask]
        y_tr, y_te = tr["Nu_avg"].to_numpy(), te["Nu_avg"].to_numpy()
        gp = GP(cfg.gp, cfg.z_bounds).fit(zs(cfg, tr), np.log(y_tr))
        mu, sd = gp.predict(zs(cfg, te))
        _, sd_tr = gp.predict(zs(cfg, tr))
        pl = fit_powerlaw(tr[X_COLS].to_numpy(), y_tr)
        pl_mu, pl_sd = pl.predict_log(te[X_COLS].to_numpy())
        gp_pred, pl_pred = np.exp(mu), np.exp(pl_mu)
        out.append(
            {
                "name": sp.name,
                "param": sp.param,
                "threshold": sp.threshold,
                "n_train": len(tr),
                "n_test": len(te),
                "gp_rmse": float(np.sqrt(np.mean((y_te - gp_pred) ** 2))),
                "pl_rmse": float(np.sqrt(np.mean((y_te - pl_pred) ** 2))),
                "gp_mape": float(np.mean(np.abs(gp_pred - y_te) / y_te)),
                "pl_mape": float(np.mean(np.abs(pl_pred - y_te) / y_te)),
                "gp_coverage": float(np.mean(np.abs(np.log(y_te) - mu) <= q * sd)),
                "pl_coverage": float(np.mean(np.abs(np.log(y_te) - pl_mu) <= q * pl_sd)),
                "sd_ratio": float(np.mean(sd) / np.mean(sd_tr)),
                "test_x": te[X_COLS].to_numpy().tolist(),
                "test_y": y_te.tolist(),
                "gp_pred": gp_pred.tolist(),
                "gp_lo": np.exp(mu - q * sd).tolist(),
                "gp_hi": np.exp(mu + q * sd).tolist(),
                "pl_pred": pl_pred.tolist(),
                "pl_exponents": pl.exponents.tolist(),
            }
        )
    res = {"splits": out, "coverage_nominal": cfg.generalize.coverage}
    write_json(paths.result("e3", "e3.json"), res)
    return res
