"""Parallel, resumable execution of simulation batches.

Each OpenFOAM run is a chain of external serial processes, so a thread pool is
enough to keep ``n_workers`` solver processes busy; the Python threads only
wait on them. A failed run is retried ``max_retries`` times and then recorded
as failed. Adapted from the author's ``pcm-heatsink-surrogate`` project.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sjc.simulators.base import SimResult

log = logging.getLogger(__name__)


@dataclass
class BatchOutcome:
    """Results of a batch, in input order (None where a run failed)."""

    results: list[SimResult | None]
    failures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def success_fraction(self) -> float:
        n = len(self.results)
        return 1.0 if n == 0 else sum(r is not None for r in self.results) / n

    def ok(self) -> list[SimResult]:
        return [r for r in self.results if r is not None]


def _run_one(
    sim: Any, x: np.ndarray, retries: int, run_log_dir: Path | None, snapshots: bool = False
) -> SimResult:
    key = sim.cache_key(x)
    handler: logging.Handler | None = None
    if run_log_dir is not None:
        d = run_log_dir / key
        d.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(d / "sjc.log")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        tid = threading.get_ident()
        handler.addFilter(lambda rec: rec.thread == tid)
        logging.getLogger("sjc").addHandler(handler)
    try:
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return sim.run(x, snapshots=True) if snapshots else sim.run(x)
            except Exception as exc:
                last = exc
                log.warning("run %s attempt %d failed: %s", key, attempt + 1, exc)
        assert last is not None
        raise last
    finally:
        if handler is not None:
            logging.getLogger("sjc").removeHandler(handler)
            handler.close()


@dataclass(frozen=True)
class Job:
    """One simulation request: a backend, an input vector (Re, L0/d, H/d), and
    whether phase-resolved snapshots are wanted."""

    sim: Any
    x: tuple[float, ...]
    snapshots: bool = False


def run_jobs(
    jobs: Sequence[Job],
    n_workers: int,
    retries: int,
    run_log_dir: Path | None = None,
) -> BatchOutcome:
    """Run jobs concurrently on ``n_workers``; results are returned in input order.

    Cache hits return immediately. Failures are collected, not raised; callers
    apply their own success gate to ``BatchOutcome.success_fraction``.
    """
    results: list[SimResult | None] = [None] * len(jobs)
    failures: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as pool:
        futs = {
            pool.submit(_run_one, j.sim, np.asarray(j.x), retries, run_log_dir, j.snapshots): i
            for i, j in enumerate(jobs)
        }
        for done, fut in enumerate(as_completed(futs), start=1):
            i = futs[fut]
            j = jobs[i]
            try:
                r = fut.result()
                results[i] = r
                log.info(
                    "[%d/%d] x=%s done: Nu_avg=%.3f P*=%.4g converged=%s cycles=%d wall=%.0fs",
                    done,
                    len(jobs),
                    list(j.x),
                    r.Nu_avg,
                    r.P_star,
                    r.converged,
                    r.n_cycles,
                    r.wall_time,
                )
            except Exception as exc:
                path = getattr(exc, "log_path", None)
                failures.append({"index": i, "x": list(j.x), "error": str(exc), "log": str(path)})
                log.error("[%d/%d] x=%s FAILED: %s", done, len(jobs), list(j.x), exc)
    return BatchOutcome(results=results, failures=failures)


def run_batch(
    sim: Any,
    xs: Sequence[Sequence[float]] | np.ndarray,
    n_workers: int,
    retries: int,
    run_log_dir: Path | None = None,
) -> BatchOutcome:
    """Run one backend at every row of an (n, 3) input array."""
    arr = np.atleast_2d(np.asarray(xs, dtype=float))
    jobs = [Job(sim, tuple(map(float, row))) for row in arr]
    return run_jobs(jobs, n_workers, retries, run_log_dir)
