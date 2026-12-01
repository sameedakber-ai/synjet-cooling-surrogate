from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from sjc.config import Config, load_config

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(REPO / "configs" / "default.yaml")


@pytest.fixture(scope="session")
def fast_cfg(cfg: Config) -> Config:
    """Smaller numbers for the end-to-end test on the analytic backend."""
    return dataclasses.replace(
        cfg,
        design=dataclasses.replace(cfg.design, n_train=24, n_holdout=8, n_candidates=256),
        gp=dataclasses.replace(cfg.gp, n_restarts=2),
        pareto=dataclasses.replace(cfg.pareto, grid_per_dim=15, n_samples=50),
        sensitivity=dataclasses.replace(cfg.sensitivity, n_base=256, n_bootstrap=20),
        openfoam=dataclasses.replace(cfg.openfoam, n_workers=1),
    )
