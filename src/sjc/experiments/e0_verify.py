"""E0: verification before the campaign.

1. Thermal setup: fully developed laminar flow between isothermal plates,
   Nu_Dh against 7.54 (within ``targets.channel_nu_rel``).
2. Mesh and time step at the mid-range point: three meshes at the coarser
   time-step limit, and the two coarser meshes at the finer limit. The chosen
   setting is the cheapest whose change to the next finer one is below the
   targets for Nu_avg, Nu_0 and P*.
3. Conservation: net slot mass flux over a cycle against the stroke volume,
   and strip heat input against the heat leaving through the open boundaries.
4. Corners and centre of the design box at the production setting: runtime,
   periodic convergence, jet formation, and the trend of Nu_avg with Re.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import numpy as np

from sjc.config import Config
from sjc.experiments.common import Paths, make_sim, run_points, usable, write_json
from sjc.postprocess import trend_per_cycle
from sjc.runner import Job, run_jobs
from sjc.simulators.base import SimResult
from sjc.simulators.openfoam import CaseVariant, run_channel

log = logging.getLogger(__name__)
METRICS = ("Nu_avg", "Nu_0", "P_star")


def rel_change(a: SimResult, b: SimResult) -> dict[str, float]:
    """|a - b| / |b| for each metric (b is the finer setting)."""
    return {m: abs(a.output(m) - b.output(m)) / abs(b.output(m)) for m in METRICS}


def passes(change: dict[str, float], cfg: Config) -> bool:
    t = cfg.targets
    return (
        change["Nu_avg"] < t.mesh_nu_avg_rel
        and change["Nu_0"] < t.mesh_nu0_rel
        and change["P_star"] < t.mesh_p_rel
    )


def summarise(r: SimResult | None, cfg: Config) -> dict[str, Any] | None:
    if r is None:
        return None
    e = r.extra
    return {
        "x": list(r.x),
        "Nu_avg": r.Nu_avg,
        "Nu_0": r.Nu_0,
        "P_star": r.P_star,
        "converged": usable(r, cfg),
        "trend": e.get("Nu_avg_trend_per_cycle")
        if "Nu_avg_trend_per_cycle" in e
        else (
            trend_per_cycle(r.cycle_nu[-int(e["n_average_cycles"]) :])
            if "n_average_cycles" in e
            else 0.0
        ),
        "n_cycles": r.n_cycles,
        "cycle_nu": np.asarray(r.cycle_nu).tolist(),
        "wall_time": r.wall_time,
        "mass_rel": e.get("mass_rel"),
        "energy_rel": e.get("energy_rel"),
        "energy_rel_closure": e.get("energy_rel_closure"),
        "formation_ratio": e.get("formation_ratio"),
        "jet_forms": e.get("jet_forms"),
        "symmetry_index": e.get("symmetry_index"),
        "regime": e.get("regime"),
        "se_rel": {k: e.get(f"{k}_se_rel") for k in ("Nu_avg", "Nu_0", "P_hyd")},
        "cycle_sd_rel": e.get("Nu_avg_cycle_sd_rel"),
        "drift_z": e.get("Nu_avg_drift_z"),
        "n_cells": e.get("n_cells"),
        "steps_per_cycle": e.get("steps_per_cycle_last"),
        "key": r.key,
    }


def mesh_settings(cfg: Config) -> list[tuple[str, str]]:
    """All meshes at the coarser time-step level, and all but the finest mesh at
    the finer level."""
    v = cfg.verification
    t_coarse, t_fine = v.time_levels
    return [(m, t_coarse) for m in v.mesh_levels] + [(m, t_fine) for m in v.mesh_levels[:-1]]


def corner_points(cfg: Config) -> list[list[float]]:
    v = cfg.verification
    pts = [list(p) for p in itertools.product(v.corner_re, v.corner_l0, v.corner_h)]
    return [*pts, list(v.mid_point)]


def prefetch(cfg: Config, paths: Paths) -> None:
    """Run every E0 case in one parallel batch (the costliest first); later steps
    read them from the cache. Duplicate cases (same cache key) are run once."""
    jobs, seen = [], set()
    cands = [
        (make_sim(cfg, paths, CaseVariant(m, t)), tuple(pt))
        for pt in (cfg.verification.mid_point, cfg.verification.periodic_point)
        for m, t in mesh_settings(cfg)
    ]
    cands.sort(
        key=lambda c: (
            -cfg.mesh.levels[c[0].variant.mesh].n_slot
            / cfg.time.levels[c[0].variant.time].max_courant
            if hasattr(c[0], "variant")
            else 0
        )
    )
    cands += [(make_sim(cfg, paths), tuple(p)) for p in corner_points(cfg)]
    for sim, x in cands:
        k = sim.cache_key(x)
        if k not in seen:
            seen.add(k)
            jobs.append(Job(sim, x))
    run_jobs(jobs, cfg.openfoam.n_workers, cfg.openfoam.max_retries, paths.runs / "logs")


def mesh_study(cfg: Config, paths: Paths, point: list[float]) -> dict[str, Any]:
    v = cfg.verification
    x = np.array([point])
    t_coarse, t_fine = v.time_levels
    settings = mesh_settings(cfg)
    sims = [make_sim(cfg, paths, CaseVariant(m, t)) for m, t in settings]
    out = run_jobs(
        [Job(sim, tuple(x[0])) for sim in sims],
        cfg.openfoam.n_workers,
        cfg.openfoam.max_retries,
        paths.runs / "logs",
    )
    res: dict[tuple[str, str], SimResult | None] = dict(zip(settings, out.results, strict=True))
    rows = []
    for (m, t), r in res.items():
        s = summarise(r, cfg)
        rows.append({"mesh": m, "time": t, "n_slot": cfg.mesh.levels[m].n_slot, **(s or {})})
    mesh_changes = []
    for coarse, fine in itertools.pairwise(v.mesh_levels):
        a, b = res[(coarse, t_coarse)], res[(fine, t_coarse)]
        if a is None or b is None:
            mesh_changes.append({"coarse": coarse, "fine": fine, "change": None, "pass": False})
            continue
        ch = rel_change(a, b)
        mesh_changes.append({"coarse": coarse, "fine": fine, "change": ch, "pass": passes(ch, cfg)})
    chosen_mesh = next((c["coarse"] for c in mesh_changes if c["pass"]), v.mesh_levels[-1])
    time_change = None
    time_pass = False
    # time-step check on the chosen mesh if it was run at both levels, else on
    # the production mesh
    tm = chosen_mesh if (chosen_mesh, t_fine) in res else cfg.mesh.production
    if (tm, t_fine) in res and res[(tm, t_fine)] and res[(tm, t_coarse)]:
        time_change = rel_change(res[(tm, t_coarse)], res[(tm, t_fine)])
        time_pass = passes(time_change, cfg)
    chosen_time = t_coarse if time_pass else t_fine
    mesh_ok = any(c["pass"] for c in mesh_changes)
    return {
        "point": list(point),
        "rows": rows,
        "mesh_changes": mesh_changes,
        "time_change": time_change,
        "time_mesh": tm,
        "time_pass": time_pass,
        "chosen_mesh": chosen_mesh,
        "chosen_time": chosen_time,
        "pass": bool(mesh_ok and time_pass),
        "matches_production": (
            chosen_mesh == cfg.mesh.production and chosen_time == cfg.time.production
        ),
    }


def corners(cfg: Config, paths: Paths) -> dict[str, Any]:
    v = cfg.verification
    pts = corner_points(cfg)
    results = run_points(cfg, paths, np.array(pts))
    rows = [
        summarise(r, cfg) or {"x": p, "failed": True} for p, r in zip(pts, results, strict=True)
    ]
    trend = []
    for L0, H in itertools.product(v.corner_l0, v.corner_h):
        lo = next((r for r in rows if r["x"] == [v.corner_re[0], L0, H] and "Nu_avg" in r), None)
        hi = next((r for r in rows if r["x"] == [v.corner_re[1], L0, H] and "Nu_avg" in r), None)
        if lo is None or hi is None:
            trend.append({"L0_d": L0, "H_d": H, "increases": None})
            continue
        trend.append(
            {
                "L0_d": L0,
                "H_d": H,
                "Nu_low_Re": lo["Nu_avg"],
                "Nu_high_Re": hi["Nu_avg"],
                "increases": hi["Nu_avg"] > lo["Nu_avg"],
            }
        )
    ok = [r for r in rows if "Nu_avg" in r]
    t = cfg.targets
    return {
        "rows": rows,
        "trend": trend,
        "all_converged": all(r["converged"] for r in ok) and len(ok) == len(rows),
        "all_form": all(bool(r["jet_forms"]) for r in ok),
        "monotone_re": all(tr["increases"] for tr in trend),
        "max_wall_s": max((r["wall_time"] for r in ok), default=float("nan")),
        "runtime_pass": all(r["wall_time"] <= t.run_wall_s for r in ok),
        "max_mass_rel": max((r["mass_rel"] for r in ok), default=float("nan")),
        "max_energy_rel": max((r["energy_rel"] for r in ok), default=float("nan")),
        "mass_pass": all(r["mass_rel"] < t.mass_rel for r in ok),
        "energy_pass": all(r["energy_rel"] < t.energy_rel for r in ok),
    }


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    out: dict[str, Any] = {"backend": paths.backend}
    if paths.backend == "openfoam":
        ch = run_channel(cfg, paths.repo, paths.runs / "channel", paths.channel_cache)
        ch["pass"] = max(ch["rel_err"]) < cfg.targets.channel_nu_rel
        out["channel"] = ch
    else:
        out["channel"] = None
    prefetch(cfg, paths)
    out["mesh"] = mesh_study(cfg, paths, cfg.verification.mid_point)
    # post hoc (docs/DECISIONS.md): the same study at a point where the flow is
    # periodic, free of the sampling noise of the aperiodic mid point; it sets
    # the production choice
    out["mesh_periodic"] = mesh_study(cfg, paths, cfg.verification.periodic_point)
    out["chosen_mesh"] = out["mesh_periodic"]["chosen_mesh"]
    out["chosen_time"] = out["mesh_periodic"]["chosen_time"]
    out["matches_production"] = out["mesh_periodic"]["matches_production"]
    out["corners"] = corners(cfg, paths)
    write_json(paths.result("e0", "e0.json"), out)
    log.info(
        "E0: chosen %s/%s, mesh study pass=%s, corners converged=%s, monotone=%s",
        out["mesh"]["chosen_mesh"],
        out["mesh"]["chosen_time"],
        out["mesh"]["pass"],
        out["corners"]["all_converged"],
        out["corners"]["monotone_re"],
    )
    return out
