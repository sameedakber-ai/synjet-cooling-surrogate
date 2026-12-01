"""Two-objective Pareto analysis: non-dominated sets, posterior probability of
Pareto-optimality, and selection of points spread along a front.

Objectives are given as (n, 2) arrays to be minimised (negate a quantity that
is maximised).
"""

from __future__ import annotations

import numpy as np


def pareto_mask(F: np.ndarray) -> np.ndarray:
    """(n,) True for the non-dominated rows of an (n, 2) array (both minimised).

    A row is dominated if another row is no worse in both objectives and
    strictly better in one. Sort by the first objective (ties by the second)
    and sweep, keeping rows whose second objective improves on all before it.
    """
    F = np.asarray(F, dtype=float)
    order = np.lexsort((F[:, 1], F[:, 0]))
    mask = np.zeros(len(F), dtype=bool)
    best = np.inf
    for i in order:
        if F[i, 1] < best:
            mask[i] = True
            best = F[i, 1]
    return mask


def pareto_probability(samples: np.ndarray) -> np.ndarray:
    """Fraction of posterior samples in which each point is non-dominated.

    Args:
        samples: (n_samples, n, 2) objective samples (both minimised).
    Returns:
        (n,) probability of Pareto-optimality.
    """
    return np.mean([pareto_mask(s) for s in samples], axis=0)


def screen_candidates(
    mean: np.ndarray, sd: np.ndarray, k: float, max_n: int | None = None
) -> np.ndarray:
    """Indices of points that could be non-dominated within k standard deviations.

    A point is kept unless its optimistic objectives (mean - k sd) are dominated
    by the pessimistic objectives (mean + k sd) of some other point. With
    ``max_n``, the kept points with the smallest optimistic distance to the
    pessimistic front are returned first.
    """
    lo = mean - k * sd
    hi = mean + k * sd
    order = np.argsort(hi[:, 0])
    run_min = np.minimum.accumulate(hi[order, 1])
    # smallest pessimistic second objective among points whose pessimistic first
    # objective is <= the optimistic first objective of point i
    pos = np.searchsorted(hi[order, 0], lo[:, 0], side="right") - 1
    bound = np.where(pos >= 0, run_min[np.clip(pos, 0, None)], np.inf)
    keep = lo[:, 1] < bound
    idx = np.flatnonzero(keep)
    if max_n is not None and len(idx) > max_n:
        margin = (bound - lo[:, 1])[idx]
        idx = idx[np.argsort(-margin)[:max_n]]
    return np.sort(idx)


def spread_along_front(F: np.ndarray, n: int) -> np.ndarray:
    """Indices of n points of a front, equally spaced in normalised arc length.

    Args:
        F: (m, 2) objectives of the front points (any order).
    """
    F = np.asarray(F, dtype=float)
    order = np.argsort(F[:, 0])
    G = (F[order] - F.min(axis=0)) / np.where(np.ptp(F, axis=0) > 0, np.ptp(F, axis=0), 1.0)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=1))])
    targets = np.linspace(0.0, s[-1], n)
    picks: list[int] = []
    for t in targets:
        for j in np.argsort(np.abs(s - t)):
            if int(order[j]) not in picks:
                picks.append(int(order[j]))
                break
    return np.array(picks)
