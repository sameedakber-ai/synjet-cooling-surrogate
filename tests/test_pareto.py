import numpy as np

from sjc.pareto import pareto_mask, pareto_probability, screen_candidates, spread_along_front


def zdt1(n_grid: int):
    """Analytic two-objective problem: f1 = x1, f2 = g (1 - sqrt(f1 / g)), g = 1 + 9 x2.
    The Pareto set is x2 = 0."""
    x1, x2 = np.meshgrid(np.linspace(0, 1, n_grid), np.linspace(0, 1, n_grid), indexing="ij")
    x1, x2 = x1.ravel(), x2.ravel()
    g = 1 + 9 * x2
    return np.column_stack([x1, g * (1 - np.sqrt(x1 / g))]), x2


def test_pareto_mask_analytic():
    F, x2 = zdt1(41)
    m = pareto_mask(F)
    assert np.all(x2[m] == 0)
    assert m.sum() == 41


def test_pareto_mask_ties_and_duplicates():
    F = np.array([[0, 1], [0, 1], [1, 0], [1, 1], [0.5, 0.5]])
    m = pareto_mask(F)
    assert m[2] and m[4] and not m[3]
    assert m[0] + m[1] == 1


def test_probability_and_screening():
    F, x2 = zdt1(21)
    S = np.full_like(F, 1e-9)
    assert np.allclose(pareto_probability(F[None]), pareto_mask(F))
    keep = screen_candidates(F, S, 3.0)
    assert set(np.flatnonzero(pareto_mask(F))) <= set(keep)
    assert len(keep) < len(F)
    rng = np.random.default_rng(0)
    samples = F[None] + 0.02 * rng.standard_normal((100, *F.shape))
    p = pareto_probability(samples)
    assert p[x2 == 0].mean() > p[x2 > 0.2].mean()


def test_spread_along_front():
    f1 = np.linspace(0, 1, 101)
    F = np.column_stack([f1, 1 - np.sqrt(f1)])
    idx = spread_along_front(F, 4)
    assert len(set(idx.tolist())) == 4
    assert 0 in idx and 100 in idx
