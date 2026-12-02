"""E2: interpretability.

1. Snapshot POD of the phase-resolved velocity field of the representative
   runs: cumulative energy against mode number, modes for 90% and 99%, and the
   leading mode shapes (saved for the figures).
2. The PCA of the Nu(x) profiles (from the E1 field surrogate).
3. A power-law correlation Nu_avg = C Re^a (L0/d)^b (H/d)^c fitted to the
   training runs, with confidence intervals and the holdout R^2, compared
   with the GP on the same holdout.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from sjc.config import Config
from sjc.experiments.common import Paths, load_runs, make_sim, read_json, write_json
from sjc.experiments.e1_surrogates import r2, train_splits
from sjc.pod import snapshot_pod
from sjc.surrogates.powerlaw import fit_powerlaw

log = logging.getLogger(__name__)


def flow_pod(cfg: Config, paths: Paths) -> dict[str, Any]:
    """POD of the velocity snapshots of each representative run."""
    if paths.backend != "openfoam":
        return {"runs": []}
    sim = make_sim(cfg, paths)
    runs, modes_out = [], {}
    for label, x in zip(cfg.snapshots.labels, cfg.snapshots.designs, strict=True):
        path = sim.snapshot_path(sim.cache_key(tuple(x)))
        z = np.load(path)
        pod = snapshot_pod(z["U"], z["area"])
        k = cfg.flow_pod.n_modes_plot
        d, H = cfg.geometry.d, x[2] * cfg.geometry.d
        xy = z["xy"]
        regions = {  # post hoc: where each mode's energy lies
            "slot": xy[:, 1] < 0,
            "jet_axis": (np.abs(xy[:, 0]) < d) & (xy[:, 1] > 0),
            "near_target_wall": xy[:, 1] > H - 1.5 * d,
        }
        w = z["area"][None, :] * np.sum(pod.modes[:k] ** 2, axis=2)
        region_fraction = {
            name: (w[:, m].sum(axis=1) / w.sum(axis=1)).tolist() for name, m in regions.items()
        }
        spectra = np.abs(np.fft.rfft(pod.coeffs[np.argsort(z["phases"]), :k], axis=0))
        harmonic = (np.argmax(spectra[1:], axis=0) + 1).tolist()
        runs.append(
            {
                "label": label,
                "x": list(x),
                "n_snapshots": int(z["U"].shape[0]),
                "n_cells": int(z["U"].shape[1]),
                "energy_fraction": pod.energy_fraction.tolist(),
                "cumulative": pod.cumulative.tolist(),
                "n_modes": {f"{e:g}": pod.n_modes_for(e) for e in cfg.flow_pod.energies},
                "coeffs": pod.coeffs[:, :k].tolist(),
                "region_fraction_post_hoc": region_fraction,
                "dominant_harmonic": harmonic,
                "phases": z["phases"].tolist(),
            }
        )
        modes_out[f"modes_{len(runs) - 1}"] = pod.modes[:k].astype(np.float32)
        modes_out[f"mean_{len(runs) - 1}"] = pod.mean.astype(np.float32)
        modes_out[f"xy_{len(runs) - 1}"] = z["xy"]
    out = paths.result("e2", "pod_modes.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **modes_out)
    return {"runs": runs}


def powerlaw(cfg: Config, paths: Paths) -> dict[str, Any]:
    train = load_runs(paths, train_splits(cfg))
    hold = load_runs(paths, ("holdout",))
    X, y = train[["Re", "L0_d", "H_d"]].to_numpy(), train["Nu_avg"].to_numpy()
    pl = fit_powerlaw(X, y)
    Xh, yh = hold[["Re", "L0_d", "H_d"]].to_numpy(), hold["Nu_avg"].to_numpy()
    pred_h = pl.predict(Xh)
    ci = pl.ci(cfg.powerlaw.confidence)
    e1p = paths.result("e1", "e1.json")
    gp_r2 = read_json(e1p)["scalars"]["Nu_avg"]["r2"] if e1p.exists() else None
    return {
        "C": pl.C,
        "exponents": dict(zip(["Re", "L0_d", "H_d"], pl.exponents.tolist(), strict=True)),
        "ci": {name: ci[i + 1].tolist() for i, name in enumerate(["Re", "L0_d", "H_d"])},
        "lnC_ci": ci[0].tolist(),
        "sigma_ln": pl.sigma,
        "dof": pl.dof,
        "train_r2": r2(y, pl.predict(X)),
        "holdout_r2": r2(yh, pred_h),
        "holdout_rmse": float(np.sqrt(np.mean((yh - pred_h) ** 2))),
        "holdout_pred": pred_h.tolist(),
        "gp_holdout_r2": gp_r2,
        "re_reference": cfg.powerlaw.re_reference_exponent,
        "re_reference_in_ci": bool(ci[1, 0] <= cfg.powerlaw.re_reference_exponent <= ci[1, 1]),
        "n_train": len(train),
    }


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    out = {"flow_pod": flow_pod(cfg, paths), "powerlaw": powerlaw(cfg, paths)}
    e1p = paths.result("e1", "e1.json")
    if e1p.exists():
        f = read_json(e1p)["field"]
        out["field_pca"] = {
            "n_modes": f["n_modes"],
            "variance_fraction": f["variance_fraction"],
            "retained": f["retained"],
        }
        out["field_modes"] = {"grid": f["grid"], "modes": f["modes"], "mean": f["mean_profile"]}
    write_json(paths.result("e2", "e2.json"), out)
    return out
