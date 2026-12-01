"""End-to-end run of the campaign and E1 to E5 on the analytic backend."""

import time

import numpy as np

from sjc import report
from sjc.experiments import (
    campaign,
    e0_verify,
    e1_surrogates,
    e2_interpret,
    e3_generalize,
    e4_pareto,
    e5_sensitivity,
)
from sjc.experiments.common import Paths, load_runs


def test_pipeline_analytic(fast_cfg, tmp_path):
    t0 = time.perf_counter()
    paths = Paths(tmp_path, "analytic")
    e0 = e0_verify.run(fast_cfg, paths)
    assert e0["corners"]["all_converged"] and e0["corners"]["monotone_re"]
    c = campaign.run(fast_cfg, paths)
    assert c["n_failed"] == 0 and c["n_not_converged"] == 0
    df = load_runs(paths, ("train", "holdout"))
    assert len(df) == fast_cfg.design.n_train + fast_cfg.design.n_holdout
    e1 = e1_surrogates.run(fast_cfg, paths)
    assert e1["scalars"]["Nu_avg"]["r2"] > 0.95
    assert e1["field"]["rel_l2_median"] < 0.05
    e2 = e2_interpret.run(fast_cfg, paths)
    # analytic Nu_avg grows as Re^0.5 (L0/d)^0.1 (H/d)^-0.25 at the peak
    assert abs(e2["powerlaw"]["exponents"]["Re"] - 0.5) < 0.05
    e3 = e3_generalize.run(fast_cfg, paths)
    assert len(e3["splits"]) == 2
    e4 = e4_pareto.run(fast_cfg, paths)
    for kind in ("a", "b"):
        f = e4[kind]
        assert len(f["check_x"]) == fast_cfg.pareto.n_checks
        assert np.all(np.array(f["front_prob"]) >= 0)
        assert f["check"]["pass"]
    e5 = e5_sensitivity.run(fast_cfg, paths)
    assert np.argmax(e5["Nu_avg"]["ST"]) == 0  # Re dominates the analytic Nu
    s = report.run(fast_cfg, paths)
    assert {g["status"] for g in s["gates"]} <= {"pass", "FAIL", "n/a"}
    assert (tmp_path / "results" / "figures" / "fig7_pareto.png").exists()
    assert (tmp_path / "results" / "summary_analytic.json").exists()
    assert time.perf_counter() - t0 < 120
