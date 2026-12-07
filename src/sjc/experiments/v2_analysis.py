"""v2 analyses: mesh error against cycle-to-cycle noise, box-wide mesh bias,
thermal equilibrium of the gap, and heteroscedastic GPs.

Reads only the cached v1 results, the cached medium-mesh runs and the stored
v2 per-cycle series (``data/processed/v2/series``); no CFD is started here.
Writes ``results/v2/v2.json``. The plan and all thresholds were fixed before
any v2 run (docs/DECISIONS.md, "v2 plan"; ``configs/default.yaml``, ``v2``).
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from sjc.cache import ResultCache
from sjc.config import Config
from sjc.experiments.common import (
    X_COLS,
    Y_COLS,
    Paths,
    load_results,
    load_runs,
    read_json,
    write_json,
    zs,
)
from sjc.experiments.e1_surrogates import r2, r2_noise_ceiling, train_splits
from sjc.experiments.e4_pareto import grid, objectives
from sjc.experiments.v2_cfd import (
    _check_points,
    _sim,
    bias_points,
    equilibrium_points,
    load_series,
    mesh_stop,
    mesh_target,
)
from sjc.nondim import from_z, to_z
from sjc.pareto import pareto_mask, pareto_probability, screen_candidates
from sjc.postprocess import trend_per_cycle
from sjc.simulators.base import SimResult
from sjc.surrogates.field_pod_gp import FieldPODGP, relative_l2
from sjc.surrogates.gp import GP, length_scales, sample_latent
from sjc.surrogates.powerlaw import fit_powerlaw
from sjc.v2stats import (
    BatchMean,
    balance_ratios,
    batch_means,
    first_equilibrated,
    paired_bias,
    rel_diff,
    richardson,
    window_rel_change,
)

log = logging.getLogger(__name__)
SERIES_OF = {"Nu_avg": "Nu_avg", "Nu_0": "Nu_0", "P_star": "P_star"}
MAX_CANDIDATES = 2000


# ------------------------------------------------------------------ helpers
def _cache(paths: Paths) -> ResultCache:
    return ResultCache(paths.cache)


def _result(cfg: Config, paths: Paths, x: tuple[float, ...], mesh: str) -> SimResult | None:
    sim = _sim(cfg, paths, mesh)
    return sim.cache.get(sim.cache_key(x))


def _key(cfg: Config, paths: Paths, x: tuple[float, ...], mesh: str) -> str:
    return _sim(cfg, paths, mesh).cache_key(x)


def v1_cycle_values(r: SimResult) -> dict[str, np.ndarray]:
    """Per-cycle values of the v1 averaging window: Nu_avg, Nu_0 and P* (P* from
    P_hyd, which differs from it by a constant factor per run)."""
    n = int(r.extra["n_average_cycles"])
    p = np.asarray(r.extra["cycle_P_hyd"], dtype=float)
    return {
        "Nu_avg": np.asarray(r.cycle_nu, dtype=float)[-n:],
        "Nu_0": np.asarray(r.extra["cycle_Nu_0"], dtype=float),
        "P_star": p * r.P_star / np.mean(p),
    }


def v1_batch(r: SimResult, name: str, batch: int) -> BatchMean:
    """Batch-means estimate of a v1 window: ``batch`` cycles per batch for the
    15-cycle stationary windows, single cycles for the 5-cycle periodic windows."""
    v = v1_cycle_values(r)[name]
    b = batch if len(v) // batch >= 5 else 1
    return batch_means(v, b)


def _bm_dict(bm: BatchMean) -> dict[str, float]:
    return {"mean": bm.mean, "se": bm.se, "se_rel": bm.se_rel, "n_batches": bm.n_batches}


# ------------------------------------------------------------- 1. mesh study
def mesh_window_end(cfg: Config, s: dict[str, Any]) -> tuple[int, bool]:
    """Last cycle of the mesh-study window and whether its drift test passed
    (the first of n_cycles, n_cycles + extend, ... that passes, else the last)."""
    ms = cfg.v2.mesh_study
    stop = mesh_stop(cfg)
    n_have = int(s["n_cycles"])
    for n in range(ms.n_cycles, mesh_target(cfg) + 1, ms.extend_cycles):
        if n > n_have:
            break
        sub = {**s, "n_cycles": n, "Nu_avg": s["Nu_avg"][:n]}
        if stop(sub):
            return n, True
    n_last = min(n_have, mesh_target(cfg))
    return n_last, False


def mesh_level_stats(cfg: Config, s: dict[str, Any]) -> dict[str, Any]:
    ms = cfg.v2.mesh_study
    n_end, drift_ok = mesh_window_end(cfg, s)
    w = slice(n_end - ms.window, n_end)
    out: dict[str, Any] = {
        "n_cycles": n_end,
        "window": [n_end - ms.window + 1, n_end],
        "drift_ok": drift_ok,
        "window_rel_change": window_rel_change(s["Nu_avg"][w]),
        "n_cells": s.get("n_cells"),
        "complete": n_end >= ms.n_cycles,
    }
    for name in Y_COLS:
        v = s[SERIES_OF[name]][w]
        ok = np.isfinite(v)
        if not ok.all():
            # Nu_0 of cycles whose strip profile was not kept (an interrupted
            # fine-mesh run, docs/DECISIONS.md): only the window's later cycles
            first = int(np.argmax(ok))
            if not ok[first:].all():
                raise ValueError(f"gaps in {name} inside the window of {s['key']}")
            v = v[first:]
        out[name] = _bm_dict(batch_means(v, ms.batch))
        out[name]["n_cycles"] = len(v)
    return out


def mesh_study(cfg: Config, paths: Paths) -> dict[str, Any]:
    ms = cfg.v2.mesh_study
    t = cfg.targets
    target = {"Nu_avg": t.mesh_nu_avg_rel, "Nu_0": t.mesh_nu0_rel, "P_star": t.mesh_p_rel}
    points = []
    for p, label in zip(ms.points, ms.labels, strict=True):
        x = tuple(p)
        lv: dict[str, Any] = {}
        for level in ms.levels:
            s = load_series(paths, _key(cfg, paths, x, level))
            if s is None or int(s["n_cycles"]) < ms.n_cycles:
                lv[level] = None
                continue
            lv[level] = mesh_level_stats(cfg, s)
            r = _result(cfg, paths, x, level)
            if r is not None:
                lv[level]["v1_protocol"] = {y: r.output(y) for y in Y_COLS}
                lv[level]["v1_protocol_cycles"] = r.n_cycles
        pairs: dict[str, Any] = {}
        # adjacent levels as planned; coarse against fine added after seeing
        # the fine-mesh results (post hoc): the production mesh's total error
        # against the finest level
        compare = [*zip(ms.levels[:-1], ms.levels[1:], strict=True), (ms.levels[0], ms.levels[-1])]
        for a, b in compare:
            if lv.get(a) is None or lv.get(b) is None or f"{a}_vs_{b}" in pairs:
                continue
            row = {}
            for y in Y_COLS:
                ba = BatchMean(lv[a][y]["mean"], lv[a][y]["se"], lv[a][y]["n_batches"], ms.batch)
                bb = BatchMean(lv[b][y]["mean"], lv[b][y]["se"], lv[b][y]["n_batches"], ms.batch)
                d = rel_diff(ba, bb)
                row[y] = {
                    "rel": d.rel,
                    "se": d.se,
                    "z": d.z,
                    "resolved": d.z > cfg.v2.z_resolved,
                    "target": target[y],
                    "within_target": abs(d.rel) < target[y],
                }
            if lv[a]["window"] != lv[b]["window"]:
                row["post_hoc_same_window"] = same_window_pairs(cfg, paths, x, a, b)
            row["post_hoc"] = (a, b) == (ms.levels[0], ms.levels[-1]) and len(ms.levels) > 2
            pairs[f"{a}_vs_{b}"] = row
        rich = {}
        if all(lv.get(level) is not None for level in ms.levels):
            for y in Y_COLS:
                f = [lv[level][y]["mean"] for level in ms.levels]
                rr = richardson(f[0], f[1], f[2], ms.refinement_ratio)
                rich[y] = {
                    "applicable": rr.applicable,
                    "order": rr.order,
                    "extrapolated": rr.extrapolated,
                    "fine_rel_error": rr.fine_rel_error,
                    "coarse_rel_error": (f[0] - rr.extrapolated) / rr.extrapolated
                    if rr.applicable
                    else math.nan,
                }
        cm = pairs.get(f"{ms.levels[0]}_vs_{ms.levels[1]}")
        gate = None
        if cm is not None:  # v1 gate on the long-window point estimates, unchanged
            gate = {y: abs(cm[y]["rel"]) < target[y] for y in Y_COLS}
        points.append(
            {
                "x": list(x),
                "label": label,
                "levels": lv,
                "pairs": pairs,
                "richardson": rich,
                "v1_gate_long_window": gate,
            }
        )
    return {"points": points, "levels": ms.levels}


def same_window_pairs(
    cfg: Config, paths: Paths, x: tuple[float, ...], a: str, b: str
) -> list[dict[str, Any]]:
    """Post hoc: levels a and b compared over identical cycle windows (the
    planned window cycles 16 to 60, and the last 45 cycles both runs have),
    for runs whose planned windows differ because one was extended."""
    ms = cfg.v2.mesh_study
    sa = load_series(paths, _key(cfg, paths, x, a))
    sb = load_series(paths, _key(cfg, paths, x, b))
    assert sa is not None and sb is not None
    n = min(int(sa["n_cycles"]), int(sb["n_cycles"]))
    ends = sorted({ms.n_cycles, n})
    out = []
    for end in ends:
        w = slice(end - ms.window, end)
        row: dict[str, Any] = {"window": [end - ms.window + 1, end]}
        for y in Y_COLS:
            va_, vb_ = sa[SERIES_OF[y]][w], sb[SERIES_OF[y]][w]
            keep = np.isfinite(va_) & np.isfinite(vb_)
            d = rel_diff(batch_means(va_[keep], ms.batch), batch_means(vb_[keep], ms.batch))
            row[y] = {"rel": d.rel, "se": d.se, "z": d.z, "resolved": d.z > cfg.v2.z_resolved}
        row["drift"] = {
            a: window_rel_change(sa["Nu_avg"][w]),
            b: window_rel_change(sb["Nu_avg"][w]),
        }
        out.append(row)
    return out


# ----------------------------------------------------------- 1b. mesh bias
def _box_centre(cfg: Config) -> np.ndarray:
    return cfg.z_bounds.mean(axis=1)


def mesh_bias(cfg: Config, paths: Paths) -> dict[str, Any]:
    """Paired medium / coarse log ratios at the bias points (v1 protocol on both)."""
    level, alpha = cfg.v2.bias.level, cfg.v2.bias.p_value
    rows = []
    for x in bias_points(cfg, paths):
        c = _result(cfg, paths, x, cfg.mesh.production)
        m = _result(cfg, paths, x, level)
        if c is None or m is None:
            rows.append({"x": list(x), "available": False})
            continue
        row: dict[str, Any] = {"x": list(x), "available": True}
        for y in Y_COLS:
            sc = v1_batch(c, y, cfg.v2.hetero.batch).se_rel
            sm = v1_batch(m, y, cfg.v2.hetero.batch).se_rel
            row[y] = {
                "coarse": c.output(y),
                "medium": m.output(y),
                "log_ratio": math.log(m.output(y) / c.output(y)),
                "se": math.hypot(sc, sm),
            }
        row["regime_coarse"] = c.extra.get("regime")
        row["regime_medium"] = m.extra.get("regime")
        row["check_point"] = any(np.allclose(x, p, rtol=1e-9) for p in _check_points(paths))
        rows.append(row)
    ok = [r for r in rows if r["available"]]
    tests: dict[str, Any] = {}
    if len(ok) >= 6:
        Z = to_z(np.array([r["x"] for r in ok]), cfg.log_mask)
        for y in Y_COLS:
            pb = paired_bias(Z, np.array([r[y]["log_ratio"] for r in ok]), _box_centre(cfg))
            tests[y] = {
                "mean_log_ratio": pb.mean,
                "mean_rel": math.expm1(pb.mean),
                "se": pb.se,
                "p_mean": pb.p_mean,
                "coef": pb.coef.tolist(),
                "coef_se": pb.coef_se.tolist(),
                "p_regression": pb.p_regression,
                "systematic": pb.systematic(alpha),
                "model": "regression"
                if pb.p_regression < alpha
                else ("mean" if pb.p_mean < alpha else "none"),
                "n": pb.n,
                "rms_rel": float(np.sqrt(np.mean([r[y]["log_ratio"] ** 2 for r in ok]))),
                "max_abs_rel": float(np.max([abs(math.expm1(r[y]["log_ratio"])) for r in ok])),
            }
    return {"rows": rows, "n_available": len(ok), "n_planned": len(rows), "tests": tests}


def bias_correction(cfg: Config, paths: Paths, bias: dict[str, Any]) -> dict[str, Any] | None:
    """Correction functions ln(medium / coarse)(z) per output, or None if no
    output shows a systematic bias."""
    tests = bias.get("tests", {})
    if not tests or not any(t["systematic"] for t in tests.values()):
        return None
    ok = [r for r in bias["rows"] if r["available"]]
    Z = to_z(np.array([r["x"] for r in ok]), cfg.log_mask)
    out = {}
    for y in Y_COLS:
        out[y] = paired_bias(Z, np.array([r[y]["log_ratio"] for r in ok]), _box_centre(cfg))
    return out


# ------------------------------------------------------------ 2. equilibrium
def equilibrium(cfg: Config, paths: Paths) -> dict[str, Any]:
    eq = cfg.v2.equilibrium
    rows = []
    for x in equilibrium_points(cfg, paths):
        r = _result(cfg, paths, x, cfg.mesh.production)
        s = load_series(paths, _key(cfg, paths, x, cfg.mesh.production))
        row: dict[str, Any] = {"x": list(x), "available": s is not None and r is not None}
        if not row["available"]:
            rows.append(row)
            continue
        assert r is not None and s is not None
        n_v1 = int(s["n_v1"])
        n_eq = first_equilibrated(
            s["q_in"], s["q_out"], s["storage"], n_v1, eq.window, eq.q_balance_rel, eq.storage_rel
        )
        n_have = int(s["n_cycles"])
        status = "equilibrated" if n_eq is not None else "not equilibrated"
        if n_eq is not None and n_eq == max(n_v1, eq.window):
            status = "balanced at v1"
        if n_eq is None:
            if n_have >= eq.max_cycles:
                status += " (cap)"
            elif s.get("interrupted"):
                status += " (interrupted)"
            else:
                status += " (stopped by budget)"
        n_end = n_eq if n_eq is not None else n_have
        imb_v1 = 1.0 - r.extra["energy_q_out"] / r.extra["energy_q_in"]
        r_q, r_s, r_c = balance_ratios(s["q_in"], s["q_out"], s["storage"], n_end, eq.window)
        row.update(
            n_v1=n_v1,
            n_end=n_end,
            status=status,
            imbalance_v1=imb_v1,
            imbalance_end=r_q,
            storage_end=r_s,
            closure_end=r_c,
            closure_ok=r_c < eq.closure_rel,
            trend_end=trend_per_cycle(s["Nu_avg"][n_end - eq.window : n_end]),
            regime_v1=r.extra.get("regime"),
        )
        run_q = [
            balance_ratios(s["q_in"], s["q_out"], s["storage"], n, eq.window)[0]
            for n in range(eq.window, n_have + 1)
        ]
        row["trace"] = {
            "cycle": list(range(eq.window, n_have + 1)),
            "imbalance": run_q,
            "nu_rel": (s["Nu_avg"] / r.Nu_avg).tolist(),
        }
        w = slice(n_end - eq.window, n_end)
        for y in Y_COLS:
            v1 = r.output(y)
            se_v1 = v1_batch(r, y, eq.batch).se_rel
            if status == "balanced at v1":
                val, se_eq = v1, se_v1
            else:
                vals = s[SERIES_OF[y]][w]
                ok_v = np.isfinite(vals)
                if not ok_v.all():
                    # Nu_0 of cycles before the last v1 cycle is not kept: a run
                    # balanced a few cycles after its v1 end uses the later cycles
                    first = int(np.argmax(ok_v))
                    if not ok_v[first:].all():
                        raise ValueError(f"gaps in {y} inside the window of {s['key']}")
                    vals = vals[first:]
                bm = batch_means(vals, eq.batch)
                val, se_eq = bm.mean, bm.se_rel
            drift = val / v1 - 1.0
            row[y] = {
                "v1": v1,
                "end": val,
                "drift": drift,
                "se": abs(1.0 + drift) * math.hypot(se_v1, se_eq) if drift != 0 else se_v1,
            }
        rows.append(row)
    ok = [r for r in rows if r["available"]]
    max_drift = {y: max((abs(r[y]["drift"]) for r in ok), default=math.nan) for y in Y_COLS}
    material = bool(ok) and max_drift["Nu_avg"] > eq.drift_material
    return {
        "rows": rows,
        "n_available": len(ok),
        "n_planned": len(rows),
        "max_abs_drift": max_drift,
        "material": material,
        "closure_all_ok": all(r["closure_ok"] for r in ok) if ok else None,
        "n_equilibrated": sum(r["status"] in ("equilibrated", "balanced at v1") for r in ok),
    }


def equilibration_model(eqr: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Slope b of ln(y_eq / y_v1) = b * imbalance_v1 through the origin, per output,
    with its standard error and the residual scatter."""
    ok = [r for r in eqr["rows"] if r["available"]]
    imb = np.array([r["imbalance_v1"] for r in ok])
    out = {}
    for y in Y_COLS:
        ly = np.log1p(np.array([r[y]["drift"] for r in ok]))
        b = float(imb @ ly / (imb @ imb))
        res = ly - b * imb
        dof = max(len(ly) - 1, 1)
        s2 = float(res @ res) / dof
        out[y] = {
            "slope": b,
            "slope_se": math.sqrt(s2 / float(imb @ imb)),
            "resid_sd": math.sqrt(s2),
            "r2": 1.0 - float(res @ res) / float(np.sum((ly - ly.mean()) ** 2))
            if np.ptp(ly) > 0
            else math.nan,
            "n": len(ly),
        }
    return out


# ------------------------------------------------------- targets and refits
def target_tables(cfg: Config, paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_runs(paths, train_splits(cfg)), load_runs(paths, ("holdout",))


def imbalance(cfg: Config, paths: Paths, df: pd.DataFrame) -> np.ndarray:
    """(n,) signed v1 heat imbalance (in - out) / in of the runs of a table."""
    res = load_results(cfg, paths, df)
    return np.array([1.0 - r.extra["energy_q_out"] / r.extra["energy_q_in"] for r in res])


def correct_targets(
    cfg: Config,
    paths: Paths,
    df: pd.DataFrame,
    eq_model: dict[str, dict[str, float]] | None = None,
    bias: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Corrected copy of a run table and the (n,) factor applied to Nu_avg (used
    to scale the Nu(x) profiles)."""
    out = df.copy()
    lnf = {y: np.zeros(len(df)) for y in Y_COLS}
    if eq_model is not None:
        imb = imbalance(cfg, paths, df)
        for y in Y_COLS:
            lnf[y] += eq_model[y]["slope"] * imb
    if bias is not None:
        Z = zs(cfg, df)
        for y in Y_COLS:
            lnf[y] += bias[y].predict(Z, cfg.v2.bias.p_value, _box_centre(cfg))
    for y in Y_COLS:
        out[y] = df[y].to_numpy() * np.exp(lnf[y])
    return out, np.exp(lnf["Nu_avg"])


def run_se(cfg: Config, paths: Paths, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """(n,) batch-means relative standard error per output, floored."""
    res = load_results(cfg, paths, df)
    h = cfg.v2.hetero
    return {
        y: np.maximum([v1_batch(r, y, h.batch).se_rel for r in res], h.se_floor_rel) for y in Y_COLS
    }


class HeteroModel:
    """Main GP on ln y with a fixed per-point noise from a second GP on ln(se^2)."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.noise_gp: GP | None = None
        self.gp: GP | None = None

    def fit(self, Z: np.ndarray, y: np.ndarray, se_rel: np.ndarray) -> HeteroModel:
        gcfg = dataclasses.replace(
            self.cfg.gp, noise_level_bounds=list(self.cfg.v2.hetero.noise_gp_noise_bounds)
        )
        self.noise_gp = GP(gcfg, self.cfg.z_bounds).fit(Z, np.log(se_rel**2))
        nv = self.noise_var(Z)
        self.gp = GP(self.cfg.gp, self.cfg.z_bounds).fit(Z, np.log(y), noise_var=nv)
        return self

    def noise_var(self, Z: np.ndarray) -> np.ndarray:
        assert self.noise_gp is not None
        return np.exp(self.noise_gp.predict(Z, include_noise=False)[0])

    def predict(self, Z: np.ndarray, include_noise: bool = True) -> tuple[np.ndarray, np.ndarray]:
        assert self.gp is not None
        nv = self.noise_var(Z) if include_noise else None
        return self.gp.predict(Z, include_noise=include_noise, noise_var=nv)


def fit_models(
    cfg: Config, train: pd.DataFrame, hetero_se: dict[str, np.ndarray] | None = None
) -> dict[str, Any]:
    """Scalar models on ln y: homoscedastic GPs, or HeteroModel with the given se."""
    Z = zs(cfg, train)
    if hetero_se is None:
        return {y: GP(cfg.gp, cfg.z_bounds).fit(Z, np.log(train[y].to_numpy())) for y in Y_COLS}
    return {y: HeteroModel(cfg).fit(Z, train[y].to_numpy(), hetero_se[y]) for y in Y_COLS}


def _latent_gp(m: Any) -> GP:
    return m.gp if isinstance(m, HeteroModel) else m


def scalar_eval(cfg: Config, models: dict[str, Any], test: pd.DataFrame) -> dict[str, Any]:
    q = stats.norm.ppf(0.5 + cfg.targets.coverage_nominal / 2)
    Zt = zs(cfg, test)
    out = {}
    for y in Y_COLS:
        mu, sd = models[y].predict(Zt)
        yt = test[y].to_numpy()
        g = _latent_gp(models[y])
        out[y] = {
            "r2": r2(yt, np.exp(mu)),
            "coverage": float(np.mean(np.abs(np.log(yt) - mu) <= q * sd)),
            "mean_pred_sd": float(np.mean(sd)),
            "white_noise_sd": float(math.sqrt(g.state.noise) * g.state.y_std) if g.state else None,
            "length_scales": length_scales(g.kernel).tolist(),
        }
    return out


def field_eval(
    cfg: Config,
    paths: Paths,
    train: pd.DataFrame,
    test: pd.DataFrame,
    f_train: np.ndarray,
    f_test: np.ndarray,
) -> float:
    """Median relative L2 error of the POD-GP Nu(x) surrogate, with each profile
    scaled by the factor applied to its Nu_avg."""
    rt, rs = load_results(cfg, paths, train), load_results(cfg, paths, test)
    Yt = np.array([r.Nu_profile for r in rt]) * f_train[:, None]
    Ys = np.array([r.Nu_profile for r in rs]) * f_test[:, None]
    field = FieldPODGP(cfg.gp, cfg.z_bounds, cfg.field_pod.energy).fit(zs(cfg, train), Yt)
    mean, _ = field.predict(zs(cfg, test))
    return float(np.median(relative_l2(mean, Ys)))


def fronts(
    cfg: Config, models: dict[str, Any], cand_union: dict[str, np.ndarray] | None = None
) -> dict[str, Any]:
    """Pareto fronts (a) and (b) with P(Pareto); returns per-front summaries and
    the candidate probabilities (for map comparisons)."""
    Zg = grid(cfg)
    g_nu, g_p = _latent_gp(models["Nu_avg"]), _latent_gp(models["P_star"])
    mu_nu, sd_nu = g_nu.predict(Zg, include_noise=False)
    mu_p, sd_p = g_p.predict(Zg, include_noise=False)
    X = from_z(Zg, cfg.log_mask)
    out: dict[str, Any] = {}
    for kind in "ab":
        F = objectives(mu_nu, mu_p, Zg[:, 0], kind)
        S = np.column_stack([sd_nu, sd_p])
        mf = np.flatnonzero(pareto_mask(F))
        cand = np.union1d(screen_candidates(F, S, 3.0, MAX_CANDIDATES), mf)
        if cand_union is not None:
            cand = np.union1d(cand, cand_union[kind])
        rng = np.random.default_rng(cfg.seed + (0 if kind == "a" else 1))
        s_nu = sample_latent(g_nu, Zg[cand], cfg.pareto.n_samples, rng)
        s_p = sample_latent(g_p, Zg[cand], cfg.pareto.n_samples, rng)
        prob = pareto_probability(objectives(s_nu, s_p, Zg[cand, 0], kind))
        likely = cand[prob >= 0.5]
        Xl = X[likely] if len(likely) else X[mf]
        out[kind] = {
            "n_front": len(mf),
            "n_likely": len(likely),
            "likely_H_d_median": float(np.median(Xl[:, 2])),
            "likely_L0_d_median": float(np.median(Xl[:, 1])),
            "likely_Re_range": [float(Xl[:, 0].min()), float(Xl[:, 0].max())],
            "front_x": X[mf].tolist(),
            "cand": cand.tolist(),
            "prob": prob.tolist(),
        }
    out["H_d_optimum"] = spacing_optimum(cfg, mu_nu, Zg)
    return out


def spacing_optimum(cfg: Config, mu_nu: np.ndarray, Zg: np.ndarray) -> dict[str, float]:
    """H/d maximising the GP mean of Nu_avg on each (Re, L0/d <= 18) grid line:
    median and quartiles over the lines (definition fixed in the v2 plan)."""
    n = cfg.pareto.grid_per_dim
    M = mu_nu.reshape(n, n, n)
    H = Zg[:, 2].reshape(n, n, n)
    L = Zg[:, 1].reshape(n, n, n)
    best = np.take_along_axis(H, M.argmax(axis=2)[..., None], axis=2)[..., 0]
    keep = L[:, :, 0] <= 18.0
    v = best[keep]
    return {
        "median": float(np.median(v)),
        "q25": float(np.quantile(v, 0.25)),
        "q75": float(np.quantile(v, 0.75)),
        "n_lines": int(v.size),
    }


def prob_change(fa: dict[str, Any], fb: dict[str, Any]) -> dict[str, float]:
    """Largest and mean absolute change of P(Pareto) over the candidates both
    analyses evaluated (the union is evaluated by passing ``cand_union``)."""
    out = {}
    for kind in "ab":
        ca, pa = np.array(fa[kind]["cand"]), np.array(fa[kind]["prob"])
        cb, pb = np.array(fb[kind]["cand"]), np.array(fb[kind]["prob"])
        common, ia, ib = np.intersect1d(ca, cb, return_indices=True)
        d = np.abs(pa[ia] - pb[ib])
        out[kind] = {
            "max_abs": float(d.max()) if d.size else math.nan,
            "mean_abs": float(d.mean()) if d.size else math.nan,
            "n_common": int(common.size),
            "n_flip_likely": int(np.sum((pa[ia] >= 0.5) != (pb[ib] >= 0.5))),
        }
    return out


def powerlaw_exponents(train: pd.DataFrame) -> dict[str, Any]:
    pl = fit_powerlaw(train[X_COLS].to_numpy(), train["Nu_avg"].to_numpy())
    ci = pl.ci(0.95)
    return {
        "exponents": pl.exponents.tolist(),
        "re_ci": ci[1].tolist(),
        "C": pl.C,
    }


def check_gate(
    cfg: Config, models: dict[str, Any], refs: list[tuple[list[float], dict[str, float]]]
) -> dict[str, Any]:
    """E4 check gate against reference CFD values: inside the 95% predictive
    interval or within ``pareto.rel_tol`` of the median, for Nu_avg and P*."""
    q = stats.norm.ppf(0.5 + cfg.pareto.interval / 2)
    rows = []
    for x, ref in refs:
        z = to_z(np.array([x]), cfg.log_mask)
        row: dict[str, Any] = {"x": x}
        for y in ("Nu_avg", "P_star"):
            mu, sd = models[y].predict(z)
            med, lo, hi = math.exp(mu[0]), math.exp(mu[0] - q * sd[0]), math.exp(mu[0] + q * sd[0])
            v = ref[y]
            row[y] = {"gp": med, "lo": lo, "hi": hi, "cfd": v}
            row[f"{y}_ok"] = bool(lo <= v <= hi or abs(v - med) / med <= cfg.pareto.rel_tol)
        row["ok"] = row["Nu_avg_ok"] and row["P_star_ok"]
        rows.append(row)
    return {"rows": rows, "n_ok": sum(r["ok"] for r in rows), "n": len(rows)}


def check_refs(
    cfg: Config, paths: Paths, kind: str, source: dict[tuple, dict[str, float]] | None
) -> list:
    """(x, reference values) for the E4 check points of front ``kind``: v1 CFD,
    or values from ``source`` keyed by rounded x."""
    e4 = read_json(paths.result("e4", "e4.json"))
    refs = []
    for row in e4[kind]["check"]["rows"]:
        x = row["x"]
        if source is None:
            refs.append((x, {"Nu_avg": row["Nu_avg_cfd"], "P_star": row["P_star_cfd"]}))
        else:
            k = tuple(round(v, 6) for v in x)
            if k in source:
                refs.append((x, source[k]))
    return refs


def variant(
    cfg: Config,
    paths: Paths,
    name: str,
    train: pd.DataFrame,
    hold: pd.DataFrame,
    f_train: np.ndarray,
    f_hold: np.ndarray,
    check_source: dict[tuple, dict[str, float]] | None,
    hetero_se: dict[str, np.ndarray] | None = None,
    cand_union: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """E1 scalar and field metrics, E1 gates, fronts, spacing optimum, power law
    and E4 check gates for one set of training targets and one model type."""
    models = fit_models(cfg, train, hetero_se)
    t = cfg.targets
    sc = scalar_eval(cfg, models, hold)
    for y in Y_COLS:
        se_col = {"Nu_avg": "Nu_avg_se_rel", "Nu_0": "Nu_0_se_rel", "P_star": "P_hyd_se_rel"}[y]
        sc[y]["r2_noise_ceiling"] = r2_noise_ceiling(hold[y].to_numpy(), hold[se_col].to_numpy())
    field = field_eval(cfg, paths, train, hold, f_train, f_hold)
    lo_c, hi_c = t.coverage_range
    gates = {
        **{f"r2_{y}": sc[y]["r2"] >= t.holdout_r2 for y in Y_COLS},
        **{f"coverage_{y}": lo_c <= sc[y]["coverage"] <= hi_c for y in Y_COLS},
        "field_rel_l2": field <= t.field_rel_l2_median,
    }
    fr = fronts(cfg, models, cand_union)
    checks = {k: check_gate(cfg, models, check_refs(cfg, paths, k, check_source)) for k in "ab"}
    return {
        "name": name,
        "n_train": len(train),
        "scalars": sc,
        "field_rel_l2_median": field,
        "gates": gates,
        "fronts": fr,
        "checks": checks,
        "powerlaw": powerlaw_exponents(train),
    }


def _strip_fronts(v: dict[str, Any]) -> dict[str, Any]:
    """Drop the per-candidate arrays before writing (kept in the npz)."""
    out = dict(v)
    out["fronts"] = {
        k: (
            {kk: vv for kk, vv in f.items() if kk not in ("cand", "prob")}
            if isinstance(f, dict)
            else f
        )
        for k, f in v["fronts"].items()
    }
    return out


# ---------------------------------------------------------------------- run
def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    out: dict[str, Any] = {}
    out["mesh"] = mesh_study(cfg, paths)
    bias = mesh_bias(cfg, paths)
    out["bias"] = bias
    eqr = equilibrium(cfg, paths)
    out["equilibrium"] = eqr

    train, hold = target_tables(cfg, paths)
    one_t, one_h = np.ones(len(train)), np.ones(len(hold))
    variants: dict[str, dict[str, Any]] = {}
    v1 = variant(cfg, paths, "v1", train, hold, one_t, one_h, None)
    variants["v1"] = v1
    union = {k: np.array(v1["fronts"][k]["cand"]) for k in "ab"}

    # mesh bias: corrected targets; check references are the medium-mesh runs
    corr = bias_correction(cfg, paths, bias)
    out["bias"]["corrected"] = corr is not None
    if corr is not None:
        tc, fc_t = correct_targets(cfg, paths, train, bias=corr)
        hc, fc_h = correct_targets(cfg, paths, hold, bias=corr)
        src = {}
        for r in bias["rows"]:
            if r["available"] and r["check_point"]:
                src[tuple(round(v, 6) for v in r["x"])] = {y: r[y]["medium"] for y in Y_COLS}
        variants["mesh_corrected"] = variant(
            cfg, paths, "mesh_corrected", tc, hc, fc_t, fc_h, src, cand_union=union
        )

    # equilibrium: corrected targets if the drift is material; check references
    # are the equilibrated values at the check points
    if eqr["material"]:
        model = equilibration_model(eqr)
        out["equilibrium"]["model"] = model
        te, fe_t = correct_targets(cfg, paths, train, eq_model=model)
        he, fe_h = correct_targets(cfg, paths, hold, eq_model=model)
        src = {
            tuple(round(v, 6) for v in r["x"]): {y: r[y]["end"] for y in Y_COLS}
            for r in eqr["rows"]
            if r["available"]
        }
        variants["equilibrium_corrected"] = variant(
            cfg, paths, "equilibrium_corrected", te, he, fe_t, fe_h, src, cand_union=union
        )

    # heteroscedastic GPs on the v1 targets
    se_t = run_se(cfg, paths, train)
    variants["hetero"] = variant(
        cfg, paths, "hetero", train, hold, one_t, one_h, None, hetero_se=se_t, cand_union=union
    )
    hm = fit_models(cfg, train, se_t)
    Zt = zs(cfg, train)
    out["hetero_noise"] = {
        y: {
            "train_se_rel_median": float(np.median(se_t[y])),
            "train_se_rel_max": float(np.max(se_t[y])),
            "train_se_rel": se_t[y].tolist(),
            "smoothed_se_rel": np.sqrt(hm[y].noise_var(Zt)).tolist(),
        }
        for y in Y_COLS
    }
    out["hetero_noise"]["train_x"] = train[X_COLS].to_numpy().tolist()
    for y in Y_COLS:
        ng = hm[y].noise_gp
        assert ng is not None and ng.state is not None
        out["hetero_noise"][y]["noise_gp_white_fraction"] = float(ng.state.noise)
        out["hetero_noise"][y]["noise_gp_length_scales"] = length_scales(ng.kernel).tolist()
    out["prob_change"] = {
        name: prob_change(v1["fronts"], v["fronts"]) for name, v in variants.items() if name != "v1"
    }
    maps = paths.result("v2", "pareto_maps.npz")
    maps.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        maps,
        **{
            f"{name}_{k}_{a}": np.asarray(v["fronts"][k][a])
            for name, v in variants.items()
            for k in "ab"
            for a in ("cand", "prob")
        },
    )
    out["variants"] = {name: _strip_fronts(v) for name, v in variants.items()}
    write_json(paths.result("v2", "v2.json"), out)
    return out
