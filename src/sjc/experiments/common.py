"""Shared paths, backend factory, designs, the run table and JSON output for the experiments."""

from __future__ import annotations

import json
import logging
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import qmc

from sjc.cache import ResultCache
from sjc.config import Config
from sjc.nondim import from_z, to_z
from sjc.postprocess import run_usable, trend_per_cycle
from sjc.runner import Job, run_jobs
from sjc.simulators.analytic import AnalyticSimulator
from sjc.simulators.base import SimResult
from sjc.simulators.openfoam import CaseVariant, SynJetSimulator
from sjc.surrogates.gp import from_unit

log = logging.getLogger(__name__)

BACKENDS = ("openfoam", "analytic")
X_COLS = ["Re", "L0_d", "H_d"]
Y_COLS = ["Nu_avg", "Nu_0", "P_star"]


@dataclass(frozen=True)
class Paths:
    """Repository layout. ``backend`` separates analytic test output from CFD output."""

    repo: Path
    backend: str = "openfoam"

    @property
    def processed(self) -> Path:
        return self.repo / "data" / "processed"

    @property
    def cache(self) -> Path:
        return self.processed / "cache" / self.backend

    @property
    def channel_cache(self) -> Path:
        return self.processed / "cache" / "channel"

    @property
    def snapshots(self) -> Path:
        return self.processed / "snapshots"

    @property
    def runs(self) -> Path:
        return self.repo / "runs"

    @property
    def results(self) -> Path:
        return self.repo / "results"

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    def result(self, exp: str, name: str) -> Path:
        """Per-experiment result file; analytic-backend files get a suffix."""
        stem, ext = name.rsplit(".", 1)
        suffix = "" if self.backend == "openfoam" else f"_{self.backend}"
        return self.results / exp / f"{stem}{suffix}.{ext}"

    def table(self, name: str) -> Path:
        stem, ext = name.rsplit(".", 1)
        suffix = "" if self.backend == "openfoam" else f"_{self.backend}"
        return self.processed / f"{stem}{suffix}.{ext}"


def make_sim(cfg: Config, paths: Paths, variant: CaseVariant | None = None) -> Any:
    """Simulator for the configured backend (the analytic one ignores the variant)."""
    if paths.backend == "openfoam":
        return SynJetSimulator(
            cfg,
            paths.repo,
            paths.runs / "synjet",
            ResultCache(paths.cache),
            variant,
            snapshot_dir=paths.snapshots,
        )
    if paths.backend == "analytic":
        return AnalyticSimulator(cfg, ResultCache(paths.cache))
    raise ValueError(f"unknown backend {paths.backend!r}")


def run_points(
    cfg: Config, paths: Paths, X: np.ndarray, variant: CaseVariant | None = None
) -> list[SimResult | None]:
    """Run (or load) every row of an (n, 3) physical input array, in parallel."""
    sim = make_sim(cfg, paths, variant)
    jobs = [Job(sim, tuple(map(float, row))) for row in np.atleast_2d(X)]
    out = run_jobs(jobs, cfg.openfoam.n_workers, cfg.openfoam.max_retries, paths.runs / "logs")
    for f in out.failures:
        log.error("run failed: %s", f)
    return out.results


def sobol_design(cfg: Config, n: int, seed: int) -> np.ndarray:
    """First n points of a scrambled Sobol sequence over the surrogate box
    (log10 Re, L0/d, H/d), returned as (n, 3) physical inputs (Re, L0/d, H/d)."""
    s = qmc.Sobol(d=3, scramble=True, seed=seed)
    m = math.ceil(math.log2(max(n, 2)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # n not a power of two
        U = s.random_base2(m)[:n]
    return from_z(from_unit(U, cfg.z_bounds), cfg.log_mask)


def zs(cfg: Config, df: pd.DataFrame) -> np.ndarray:
    """(n, 3) surrogate inputs of a run table."""
    return to_z(df[X_COLS].to_numpy(), cfg.log_mask)


def usable(r: SimResult, cfg: Config) -> bool:
    """Usability recomputed from the stored cycle series (see ``postprocess.run_usable``)."""
    e = r.extra
    if "regime" not in e:  # analytic backend
        return r.converged
    n_avg = int(e["n_average_cycles"])
    return run_usable(
        e["regime"] == "periodic", trend_per_cycle(r.cycle_nu[-n_avg:]), cfg.periodic.tolerance
    )


def results_frame(
    results: list[SimResult | None], X: np.ndarray, split: str, cfg: Config
) -> pd.DataFrame:
    """One row per design point with inputs, outputs and run diagnostics."""
    rows = []
    for i, (x, r) in enumerate(zip(np.atleast_2d(X), results, strict=True)):
        row: dict[str, Any] = {"split": split, "index": i, "Re": x[0], "L0_d": x[1], "H_d": x[2]}
        if r is None:
            row.update(ok=False, converged=False)
        else:
            e = r.extra
            row.update(
                ok=True,
                converged=usable(r, cfg),
                trend=(
                    trend_per_cycle(r.cycle_nu[-int(e["n_average_cycles"]) :])
                    if "n_average_cycles" in e
                    else 0.0
                ),
                Nu_avg=r.Nu_avg,
                Nu_0=r.Nu_0,
                P_star=r.P_star,
                n_cycles=r.n_cycles,
                wall_time=r.wall_time,
                mass_rel=e.get("mass_rel", math.nan),
                energy_rel=e.get("energy_rel", math.nan),
                energy_rel_closure=e.get("energy_rel_closure", math.nan),
                formation_ratio=e.get("formation_ratio", math.nan),
                jet_forms=e.get("jet_forms", None),
                symmetry_index=e.get("symmetry_index", math.nan),
                regime=e.get("regime", ""),
                Nu_avg_se_rel=e.get("Nu_avg_se_rel", math.nan),
                Nu_avg_cycle_sd_rel=e.get("Nu_avg_cycle_sd_rel", math.nan),
                Nu_0_se_rel=e.get("Nu_0_se_rel", math.nan),
                P_hyd_se_rel=e.get("P_hyd_se_rel", math.nan),
                Nu_avg_drift_z=e.get("Nu_avg_drift_z", math.nan),
                n_cells=e.get("n_cells", 0),
                key=r.key,
            )
        rows.append(row)
    return pd.DataFrame(rows)


def load_results(cfg: Config, paths: Paths, df: pd.DataFrame) -> list[SimResult]:
    """Cached results of the rows of a run table (by key)."""
    cache = ResultCache(paths.cache)
    out = []
    for key in df["key"]:
        r = cache.get(str(key))
        if r is None:
            raise FileNotFoundError(f"cached result {key} missing")
        out.append(r)
    return out


def _default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def _clean(obj: Any) -> Any:
    """Replace non-finite floats by None so that the JSON is standard."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    return obj


def write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2, default=_default) + "\n")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


RUN_TABLES = ("runs.csv", "runs_added.csv", "runs_checks.csv")


def load_runs(paths: Paths, splits: tuple[str, ...], converged_only: bool = True) -> pd.DataFrame:
    """Runs of the given splits from the campaign, E1-addition and E4-check tables."""
    frames = [pd.read_csv(paths.table(n)) for n in RUN_TABLES if paths.table(n).exists()]
    df = pd.concat(frames, ignore_index=True)
    keep = df["split"].isin(splits)
    if converged_only:
        keep &= df["ok"].astype(bool) & df["converged"].astype(bool)
    return df[keep].reset_index(drop=True)
