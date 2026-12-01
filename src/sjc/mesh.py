"""Block-structured mesh of the 2D synthetic-jet impingement domain (pure functions).

Coordinates: x lateral, y along the jet axis. The orifice plate lies at y = 0,
the slot channel occupies |x| <= d/2, -L_s <= y <= 0, and the target wall lies
at y = H. The domain spans |x| <= W. Seven blocks span the gap, with edges at
x = +-d/2, +-x_i (the strip edge) and +-x_m; one block fills the slot channel.

Every direction is a chain of segments, each either uniform or geometric with
a cell-to-cell ratio no larger than ``growth``. Segments are written to
blockMesh as multi-grading entries ``(length cells expansion)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from sjc.config import Config


@dataclass(frozen=True)
class Segment:
    """One graded segment: length in m, number of cells, expansion (last / first cell)."""

    length: float
    n: int
    expansion: float

    def reversed(self) -> Segment:
        return Segment(self.length, self.n, 1.0 / self.expansion)


def growth_length(a: float, b: float, q: float) -> tuple[float, int]:
    """Length (m) and cell count to grow from cell size a to b with ratio q.

    The cells are a, a q, ..., up to the last one below b.
    """
    if b <= a * (1 + 1e-12):
        return 0.0, 0
    k = max(1, math.ceil(math.log(b / a) / math.log(q)))
    return a * (q**k - 1.0) / (q - 1.0), k


def graded(length: float, a: float, b: float, q: float) -> list[Segment]:
    """Segments that start at cell size a, grow with ratio q up to b, then stay at b.

    If ``length`` is too short to reach b, the growth stops where the length runs out.
    """
    if length <= 0:
        raise ValueError("segment length must be positive")
    L_grow, k = growth_length(a, b, q)
    if L_grow >= length or k == 0:
        if k == 0:
            n = max(1, round(length / a))
            return [Segment(length, n, 1.0)]
        n = max(1, math.ceil(math.log(1.0 + length * (q - 1.0) / a) / math.log(q)))
        return [Segment(length, n, q ** max(n - 1, 0))]
    segs = [Segment(L_grow, k, q ** (k - 1))]
    rest = length - L_grow
    n_rest = max(1, round(rest / b))
    segs.append(Segment(rest, n_rest, 1.0))
    return segs


def two_sided(length: float, a: float, peak: float, c: float, q: float) -> list[Segment]:
    """Segments that grow from a at the start to at most ``peak``, then shrink to c at the end.

    The peak is reduced (bisection) until both growth zones fit in ``length``.
    """
    lo, hi = max(a, c), peak
    if growth_length(a, hi, q)[0] + growth_length(c, hi, q)[0] > length:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if growth_length(a, mid, q)[0] + growth_length(c, mid, q)[0] > length:
                hi = mid
            else:
                lo = mid
        peak = lo
    La, ka = growth_length(a, peak, q)
    Lc, kc = growth_length(c, peak, q)
    segs: list[Segment] = []
    if ka:
        segs.append(Segment(La, ka, q ** (ka - 1)))
    rest = length - La - Lc
    if rest > 1e-12 * length:
        segs.append(Segment(rest, max(1, round(rest / peak)), 1.0))
    if kc:
        segs.append(Segment(Lc, kc, q ** (kc - 1)).reversed())
    return segs


def n_cells(segs: list[Segment]) -> int:
    return sum(s.n for s in segs)


def grading_entry(segs: list[Segment]) -> str:
    """blockMesh multi-grading text for one direction."""
    if len(segs) == 1:
        return f"{segs[0].expansion:.10g}"
    inner = " ".join(f"({s.length:.10g} {s.n} {s.expansion:.10g})" for s in segs)
    return f"({inner})"


@dataclass(frozen=True)
class MeshPlan:
    """Cell distribution of the domain.

    Attributes:
        x_edges: (8,) block edges in x, m.
        x_segments: per x-block (7) list of segments, left to right.
        gap_segments: y segments of the gap, from the orifice plate to the target wall.
        slot_segments: y segments of the slot channel.
        delta0: core cell size d / n_slot, m.
    """

    x_edges: tuple[float, ...]
    x_segments: tuple[tuple[Segment, ...], ...]
    gap_segments: tuple[Segment, ...]
    slot_segments: tuple[Segment, ...]
    delta0: float

    @property
    def n_cells(self) -> int:
        nx = sum(n_cells(list(s)) for s in self.x_segments)
        return nx * n_cells(list(self.gap_segments)) + self.x_segments[3][0].n * n_cells(
            list(self.slot_segments)
        )

    @property
    def min_cell(self) -> float:
        return min(min(_first_last(list(s))) for s in (*self.x_segments, self.gap_segments))


def _first_last(segs: list[Segment]) -> tuple[float, float]:
    def first(s: Segment) -> float:
        if s.n == 1 or abs(s.expansion - 1.0) < 1e-12:
            return s.length / s.n
        q = s.expansion ** (1.0 / (s.n - 1))
        return s.length * (q - 1.0) / (q**s.n - 1.0)

    return first(segs[0]), first(segs[-1].reversed())


def plan_mesh(cfg: Config, H_d: float, n_slot: int) -> MeshPlan:
    """Mesh plan for spacing H = H_d d with n_slot cells across the slot."""
    g, m = cfg.geometry, cfg.mesh
    d = g.d
    D0 = d / n_slot
    q = m.growth
    x_i, x_m, W = m.inner_d * d, m.middle_d * d, g.half_width_d * d
    centre = [Segment(d, n_slot, 1.0)]
    inner = [Segment(x_i - d / 2, max(1, round((x_i - d / 2) / D0)), 1.0)]
    middle = graded(x_m - x_i, D0, m.middle_max_cell * D0, q)
    a_out = _first_last(middle)[1]
    outer = graded(W - x_m, a_out, m.outer_max_cell_d * d, q)
    right = [inner, middle, outer]
    left = [[s.reversed() for s in reversed(seg)] for seg in reversed(right)]
    x_segments = tuple(tuple(s) for s in [*left, centre, *right])
    x_edges = (-W, -x_m, -x_i, -d / 2, d / 2, x_i, x_m, W)
    gap = two_sided(H_d * d, m.plate_cell * D0, m.gap_max_cell * D0, m.wall_cell * D0, q)
    L_s = g.slot_length_d * d
    slot = [Segment(L_s, max(1, round(L_s / (m.slot_cell * D0))), 1.0)]
    return MeshPlan(x_edges, x_segments, tuple(gap), tuple(slot), D0)


def block_mesh_context(cfg: Config, H_d: float, n_slot: int) -> dict[str, Any]:
    """Template values for ``system/blockMeshDict``.

    Vertices 0..7 lie on y = 0 at the x edges, 8..15 on y = H, 16 and 17 at
    the bottom of the slot channel (x = -d/2 and x = +d/2); the same 18 points
    at z = depth follow with an offset of 18.
    """
    plan = plan_mesh(cfg, H_d, n_slot)
    d = cfg.geometry.d
    H = H_d * d
    L_s = cfg.geometry.slot_length_d * d
    pts = [(x, 0.0) for x in plan.x_edges] + [(x, H) for x in plan.x_edges]
    pts += [(-d / 2, -L_s), (d / 2, -L_s)]
    ny_gap = n_cells(list(plan.gap_segments))
    blocks = []
    for i, segs in enumerate(plan.x_segments):
        v = [i, i + 1, i + 9, i + 8]
        blocks.append(
            {
                "v": v,
                "nx": n_cells(list(segs)),
                "ny": ny_gap,
                "gx": grading_entry(list(segs)),
                "gy": grading_entry(list(plan.gap_segments)),
            }
        )
    blocks.append(
        {
            "v": [16, 17, 4, 3],
            "nx": plan.x_segments[3][0].n,
            "ny": n_cells(list(plan.slot_segments)),
            "gx": "1",
            "gy": grading_entry(list(plan.slot_segments)),
        }
    )
    return {
        "vertices": [(x, y) for x, y in pts],
        "n_vertices": len(pts),
        "depth": cfg.geometry.depth,
        "blocks": blocks,
        "n_cells": plan.n_cells,
        "delta0": plan.delta0,
        "min_cell": plan.min_cell,
    }
