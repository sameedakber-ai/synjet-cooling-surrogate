import re

import numpy as np

from sjc.mesh import graded, n_cells, plan_mesh, two_sided
from sjc.simulators.openfoam import (
    CaseVariant,
    channel_context,
    render_case,
    synjet_context,
)
from tests.conftest import REPO


def test_graded_segments_respect_growth():
    segs = graded(8e-3, 5e-5, 2e-4, 1.1)
    assert sum(s.length for s in segs) == np.float64(8e-3) or np.isclose(
        sum(s.length for s in segs), 8e-3
    )
    for s in segs:
        if s.n > 1:
            assert s.expansion ** (1 / (s.n - 1)) <= 1.1 + 1e-9


def test_two_sided_fits_short_gap():
    segs = two_sided(2e-3, 8e-5, 1.6e-4, 2e-5, 1.1)
    assert np.isclose(sum(s.length for s in segs), 2e-3)
    assert n_cells(segs) > 10


def test_mesh_plan_symmetric(cfg):
    p = plan_mesh(cfg, 7.0, 18)
    nx = [n_cells(list(s)) for s in p.x_segments]
    assert nx == nx[::-1]
    assert p.x_segments[3][0].n == 18
    assert np.isclose(p.delta0, cfg.geometry.d / 18)


def test_render_synjet(cfg, tmp_path):
    ctx = synjet_context(cfg, (316.2, 17.5, 7.0), CaseVariant())
    files = render_case(REPO / "cases" / "synjet_template", tmp_path, ctx)
    assert len(files) == 9
    bm = (tmp_path / "system" / "blockMeshDict").read_text()
    assert bm.count("hex (") == 8
    for patch in ("slotInlet", "slotWalls", "orificePlate", "strip", "targetWall", "left", "right"):
        assert re.search(rf"^\s+{patch}\s*$", bm, flags=re.M)
    u = (tmp_path / "0" / "U").read_text()
    assert f"{ctx['U_max']:.10g}" in u and "sine" in u
    cd = (tmp_path / "system" / "controlDict").read_text()
    assert "scalarTransport" in cd and "{{" not in cd


def test_render_channel(cfg, tmp_path):
    ctx = channel_context(cfg)
    render_case(REPO / "cases" / "channel_nu_template", tmp_path, ctx)
    u = (tmp_path / "0" / "U").read_text()
    assert "fixedProfile" in u
    # parabolic profile integrates to the mean velocity
    y = np.linspace(0, ctx["gap"], 2001)
    prof = ctx["poly_a1"] * y + ctx["poly_a2"] * y**2
    assert np.isclose(np.trapezoid(prof, y) / ctx["gap"], ctx["U_mean"], rtol=1e-6)


def test_cache_key_depends_on_variant(cfg, tmp_path):
    from sjc.cache import ResultCache
    from sjc.simulators.openfoam import SynJetSimulator

    a = SynJetSimulator(cfg, REPO, tmp_path, ResultCache(tmp_path))
    b = SynJetSimulator(cfg, REPO, tmp_path, ResultCache(tmp_path), CaseVariant(mesh="fine"))
    c = SynJetSimulator(
        cfg, REPO, tmp_path, ResultCache(tmp_path), CaseVariant(cfg.mesh.production)
    )
    x = (316.2, 17.5, 7.0)
    assert a.cache_key(x) != b.cache_key(x)
    assert a.cache_key(x) == c.cache_key(x)
