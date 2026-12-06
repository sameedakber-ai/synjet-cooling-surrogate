"""v2 CFD: the three-mesh study, the medium-mesh bias reruns and the equilibrium
continuations, run in that priority order under a wall-time budget.

Every job either continues a finished v1-protocol run (``SynJetSimulator.extend``)
and stores its per-cycle series in ``data/processed/v2/series/<key>.json``, or
runs the v1 protocol on another mesh (cached like any v1 run). A manifest,
``data/processed/v2/cfd_manifest.json``, records each job's status and wall
time; jobs already recorded are not run again, so a fresh clone with the
committed data repeats nothing. See docs/DECISIONS.md, "v2 plan".
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sjc.config import Config
from sjc.experiments.common import Paths, read_json, write_json
from sjc.simulators.openfoam import CaseVariant, SynJetSimulator
from sjc.v2stats import first_equilibrated, window_rel_change

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class V2Job:
    """One v2 CFD job.

    Attributes:
        section: "mesh", "bias" or "equilibrium".
        label: short description for logs and the manifest.
        x: (Re, L0/d, H/d).
        mesh: mesh level.
        kind: "series" (continue and store the per-cycle series) or "run"
            (v1 protocol on this mesh).
    """

    section: str
    label: str
    x: tuple[float, ...]
    mesh: str
    kind: str


def v2_dir(paths: Paths) -> Path:
    return paths.processed / "v2"


def series_path(paths: Paths, key: str) -> Path:
    return v2_dir(paths) / "series" / f"{key}.json"


def load_series(paths: Paths, key: str) -> dict[str, Any] | None:
    """Stored per-cycle series of a run (arrays as numpy), or None."""
    p = series_path(paths, key)
    if not p.exists():
        return None
    s = read_json(p)
    for k in ("Nu_avg", "Nu_0", "P_hyd", "P_star", "q_in", "q_out", "storage"):
        s[k] = np.array([np.nan if v is None else v for v in s[k]], dtype=float)
    return s


def mesh_stop(cfg: Config) -> Callable[[dict[str, Any]], bool]:
    """Stop rule of the mesh-study runs: at n_cycles, then every extend_cycles,
    accept when the Nu_avg window passes the drift test (cap set by n_target)."""
    ms = cfg.v2.mesh_study

    def stop(s: dict[str, Any]) -> bool:
        n = int(s["n_cycles"])
        if n < ms.n_cycles or (n - ms.n_cycles) % ms.extend_cycles:
            return False
        return abs(window_rel_change(s["Nu_avg"][n - ms.window : n])) < ms.window_drift_max

    return stop


def mesh_target(cfg: Config) -> int:
    ms = cfg.v2.mesh_study
    return ms.n_cycles + ms.max_extends * ms.extend_cycles


def equilibrium_stop(cfg: Config) -> Callable[[dict[str, Any]], bool]:
    """Stop rule of the continuations: the heat budget over the last ``window``
    cycles is balanced (docs/DECISIONS.md, v2 plan, section 2)."""
    eq = cfg.v2.equilibrium

    def stop(s: dict[str, Any]) -> bool:
        return (
            first_equilibrated(
                s["q_in"],
                s["q_out"],
                s["storage"],
                int(s["n_v1"]),
                eq.window,
                eq.q_balance_rel,
                eq.storage_rel,
            )
            is not None
        )

    return stop


def corner_points(cfg: Config) -> list[tuple[float, ...]]:
    v = cfg.verification
    pts = [(r, s, h) for r in v.corner_re for s in v.corner_l0 for h in v.corner_h]
    return [*pts, tuple(v.mid_point)]


def _check_points(paths: Paths) -> list[tuple[float, ...]]:
    """Distinct E4 check points, in the order of the check table."""
    df = pd.read_csv(paths.table("runs_checks.csv"))
    out: list[tuple[float, ...]] = []
    for _, r in df.iterrows():
        x = (float(r["Re"]), float(r["L0_d"]), float(r["H_d"]))
        if not any(np.allclose(x, y, rtol=1e-9) for y in out):
            out.append(x)
    return out


def sobol_points(cfg: Config, paths: Paths) -> list[tuple[float, ...]]:
    """First ``bias.n_sobol`` usable points of the training design, by design index."""
    df = pd.read_csv(paths.table("runs.csv"))
    tr = df[(df["split"] == "train") & df["ok"].astype(bool) & df["converged"].astype(bool)]
    tr = tr.sort_values("index").head(cfg.v2.bias.n_sobol)
    return [(float(r.Re), float(r.L0_d), float(r.H_d)) for r in tr.itertuples()]


def bias_points(cfg: Config, paths: Paths) -> list[tuple[float, ...]]:
    """E4 check points followed by the Sobol points (distinct)."""
    out = _check_points(paths)
    for x in sobol_points(cfg, paths):
        if not any(np.allclose(x, y, rtol=1e-9) for y in out):
            out.append(x)
    return out


def equilibrium_points(cfg: Config, paths: Paths) -> list[tuple[float, ...]]:
    """E0 corners and centre, then the E4 check points (distinct)."""
    out = corner_points(cfg)
    for x in _check_points(paths):
        if not any(np.allclose(x, y, rtol=1e-9) for y in out):
            out.append(x)
    return out


def build_jobs(cfg: Config, paths: Paths) -> list[V2Job]:
    """All v2 jobs in run order.

    The plan put the whole mesh study first. Because other jobs on the machine
    slowed every run about threefold, the finest level was moved to the end by
    the author's decision (docs/DECISIONS.md, v2 execution notes): the coarse
    and medium long windows, the medium bias reruns and the equilibrium
    continuations run first, the fine-mesh runs last.
    """
    ms = cfg.v2.mesh_study
    finest = ms.levels[-1]
    mesh = [
        V2Job("mesh", f"{lvl} {lab}", tuple(p), lvl, "series")
        for lvl in reversed(ms.levels)
        for p, lab in zip(ms.points, ms.labels, strict=True)
    ]
    jobs = [j for j in mesh if j.mesh != finest]
    in_mesh = [(j.x, j.mesh) for j in mesh]
    jobs += [  # a point already run on this level in the mesh study is not repeated
        V2Job("bias", "medium rerun", x, cfg.v2.bias.level, "run")
        for x in bias_points(cfg, paths)
        if not any(np.allclose(x, y, rtol=1e-9) and m == cfg.v2.bias.level for y, m in in_mesh)
    ]
    jobs += [
        V2Job("equilibrium", "continuation", x, cfg.mesh.production, "series")
        for x in equilibrium_points(cfg, paths)
    ]
    jobs += [j for j in mesh if j.mesh == finest]
    return jobs


class _Budget:
    """Wall-clock budget shared by the workers; the start time is persisted."""

    def __init__(self, path: Path, hours: float) -> None:
        self.path = path
        state = read_json(path) if path.exists() else {}
        self.start = float(state.get("start", time.time()))
        self.hours = hours
        write_json(path, {"start": self.start, "hours": hours})

    @property
    def deadline(self) -> float:
        return self.start + 3600.0 * self.hours

    def exhausted(self) -> bool:
        return time.time() >= self.deadline


def run(cfg: Config, paths: Paths, retry_failed: bool = False) -> dict[str, Any]:
    """Run every v2 job not yet in the manifest, in priority order."""
    out_dir = v2_dir(paths)
    manifest_path = out_dir / "cfd_manifest.json"
    manifest: dict[str, Any] = read_json(manifest_path) if manifest_path.exists() else {}
    jobs = build_jobs(cfg, paths)
    pending = []
    for j in jobs:
        rec = manifest.get(_job_id(cfg, paths, j))
        if rec is None or (retry_failed and rec["status"] == "failed"):
            pending.append(j)
    if not pending:
        log.info("v2 CFD: all %d jobs recorded in the manifest", len(jobs))
        return manifest
    budget = _Budget(out_dir / "cfd_budget.json", cfg.v2.cfd_budget_h)
    cfg_run = dataclasses.replace(
        cfg, openfoam=dataclasses.replace(cfg.openfoam, timeout_s=cfg.v2.run_timeout_s)
    )
    locks: dict[str, threading.Lock] = {}
    mlock = threading.Lock()

    def save(job_id: str, rec: dict[str, Any]) -> None:
        with mlock:
            manifest[job_id] = rec
            write_json(manifest_path, manifest)

    def work(j: V2Job) -> None:
        sim = _sim(cfg_run, paths, j.mesh)
        key = sim.cache_key(j.x)
        job_id = f"{j.section}:{key}"
        lock = locks.setdefault(key, threading.Lock())
        rec: dict[str, Any] = {"section": j.section, "label": j.label, "x": list(j.x)}
        rec.update(mesh=j.mesh, key=key)
        with lock:
            if budget.exhausted():
                save(job_id, {**rec, "status": "not started (budget)"})
                log.warning("budget exhausted: %s %s not started", j.section, j.x)
                return
            t0 = time.time()
            new_base = sim.cache.get(key) is None
            try:
                if j.kind == "run":
                    r = sim.run(j.x)
                    rec.update(n_cycles=r.n_cycles)
                else:
                    target = (
                        mesh_target(cfg) if j.section == "mesh" else cfg.v2.equilibrium.max_cycles
                    )
                    stop = mesh_stop(cfg) if j.section == "mesh" else equilibrium_stop(cfg)
                    finest = j.section == "mesh" and j.mesh == cfg.v2.mesh_study.levels[-1]
                    s = sim.extend(
                        j.x, target, stop, deadline=budget.deadline, resume_partial=finest
                    )
                    write_json(series_path(paths, key), s)
                    rec.update(n_cycles=s["n_cycles"], budget_stop=bool(s.get("budget_stop")))
                status = "done"
            except Exception as exc:  # recorded, not raised: the batch continues
                log.exception("v2 job failed: %s %s", j.section, j.x)
                status, rec["error"] = "failed", str(exc)
            wall = time.time() - t0
            save(job_id, {**rec, "status": status, "wall_s": wall, "new_base_run": new_base})
            log.info("v2 %s %s %s: %s in %.0f s", j.section, j.mesh, list(j.x), status, wall)

    with ThreadPoolExecutor(max_workers=cfg.v2.n_workers) as pool:
        list(pool.map(work, pending))
    return manifest


def _sim(cfg: Config, paths: Paths, mesh: str) -> SynJetSimulator:
    from sjc.cache import ResultCache

    return SynJetSimulator(
        cfg,
        paths.repo,
        paths.runs / "synjet",
        ResultCache(paths.cache),
        CaseVariant(mesh=mesh),
        snapshot_dir=paths.snapshots,
    )


def _job_id(cfg: Config, paths: Paths, j: V2Job) -> str:
    return f"{j.section}:{_sim(cfg, paths, j.mesh).cache_key(j.x)}"


def salvage(
    cfg: Config, paths: Paths, x: tuple[float, ...], mesh: str, n_cycles: int, reason: str
) -> dict[str, Any]:
    """Store the series of a continuation that cannot be resumed, up to ``n_cycles``.

    Used when the run's last saved state was lost (for example an unclean host
    shutdown during a write): the per-cycle series up to the last cycle that
    finished before the interruption is kept, marked ``interrupted``, and the
    run is reported as such, never as equilibrated. Raw run files are not
    changed. Returns the stored series (arrays as lists).
    """
    sim = _sim(cfg, paths, mesh)
    s = sim.cycle_series(x, n_cycles)
    for k in ("Nu_avg", "P_star", "q_in", "q_out", "storage"):
        if not np.all(np.isfinite(np.asarray(s[k], dtype=float))):
            raise ValueError(f"{k} is not finite over cycles 1..{n_cycles}")
    s["interrupted"] = reason
    write_json(series_path(paths, s["key"]), s)
    return s


def finalise(paths: Paths) -> list[str]:
    """Close the v2 CFD record once the driver has exited.

    Records the end of the CFD stage in ``cfd_budget.json`` (the time the
    driver last wrote the manifest) and marks in the manifest the failed jobs
    whose series were salvaged. Call only while no driver is running (the
    driver rewrites the manifest). Returns the job ids changed.
    """
    mp = v2_dir(paths) / "cfd_manifest.json"
    bp = v2_dir(paths) / "cfd_budget.json"
    budget = read_json(bp)
    if "end" not in budget:
        budget["end"] = mp.stat().st_mtime
        write_json(bp, budget)
    m = read_json(mp)
    changed = []
    for job_id, rec in m.items():
        p = series_path(paths, rec["key"])
        if rec["status"] != "failed" or not p.exists():
            continue
        s = read_json(p)
        if s.get("interrupted"):
            rec.update(status="interrupted", n_cycles=s["n_cycles"], interrupted=s["interrupted"])
            changed.append(job_id)
    write_json(mp, m)
    return changed


def status_table(paths: Paths) -> str:
    """Plain-text summary of the manifest (for progress checks)."""
    p = v2_dir(paths) / "cfd_manifest.json"
    if not p.exists():
        return "no manifest"
    m = json.loads(p.read_text())
    lines = [
        f"{r['section']:12s} {r['mesh']:7s} {r['status']:24s} {r.get('n_cycles', '')!s:>4s} "
        f"{r.get('wall_s', 0) / 3600:5.2f} h {r['x']}"
        for r in m.values()
    ]
    return "\n".join(lines)
