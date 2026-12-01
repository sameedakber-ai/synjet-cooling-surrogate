"""CFD campaign: the Sobol training design, the holdout design, and the
representative runs with phase-resolved snapshots."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd

from sjc.config import Config
from sjc.experiments.common import Paths, make_sim, results_frame, sobol_design, write_json
from sjc.runner import Job, run_jobs

log = logging.getLogger(__name__)


def designs(cfg: Config) -> dict[str, np.ndarray]:
    """(n, 3) physical inputs of each split."""
    d = cfg.design
    return {
        "train": sobol_design(cfg, d.n_train, d.seed_train),
        "holdout": sobol_design(cfg, d.n_holdout, d.seed_holdout),
        "snapshot": np.array(cfg.snapshots.designs, dtype=float),
    }


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    sim = make_sim(cfg, paths)
    D = designs(cfg)
    jobs = []
    for split, X in D.items():
        jobs += [Job(sim, tuple(map(float, x)), snapshots=split == "snapshot") for x in X]
    t0 = time.perf_counter()
    out = run_jobs(jobs, cfg.openfoam.n_workers, cfg.openfoam.max_retries, paths.runs / "logs")
    wall = time.perf_counter() - t0
    frames, i = [], 0
    for split, X in D.items():
        frames.append(results_frame(out.results[i : i + len(X)], X, split, cfg))
        i += len(X)
    df = pd.concat(frames, ignore_index=True)
    paths.table("runs.csv").parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.table("runs.csv"), index=False)
    ok = df[df["ok"]]
    summary = {
        "n_runs": len(df),
        "n_failed": int((~df["ok"]).sum()),
        "n_not_converged": int((df["ok"] & ~df["converged"].astype(bool)).sum()),
        "by_split": {
            s: {
                "n": int((df["split"] == s).sum()),
                "converged": int(((df["split"] == s) & df["converged"].astype(bool)).sum()),
            }
            for s in D
        },
        "sum_run_wall_s": float(ok["wall_time"].sum()),
        "max_run_wall_s": float(ok["wall_time"].max()),
        "median_run_wall_s": float(ok["wall_time"].median()),
        "this_call_wall_s": wall,
        "n_workers": cfg.openfoam.n_workers,
        "failures": out.failures,
    }
    write_json(paths.result("campaign", "campaign.json"), summary)
    log.info(
        "campaign: %d runs, %d failed, %d not converged",
        len(df),
        summary["n_failed"],
        summary["n_not_converged"],
    )
    return summary
