"""OpenFOAM backend: render a case from a Jinja2 template, run it, parse the output.

Supported version: OpenFOAM 12 (openfoam.org). The flow is solved by
``foamRun -solver incompressibleFluid`` (laminar, PISO); temperature is a passive
scalar solved after every time step by the ``scalarTransport`` function object
with constant diffusivity nu / Pr. The wall heat flux is the patch integral of
grad(T) . S (the normal component of the patch gradient is the patch snGrad).
See docs/DECISIONS.md for the choice of this formulation.

The case is advanced one actuation period per solver call. After each call
the strip heat flux is parsed and the per-cycle mean of grad(T) on the strip
(written by ``fieldAverage`` with ``restartOnRestart``) is stored. The run stops
when the cycle-mean strip Nusselt number has changed by less than the
tolerance over the required number of consecutive cycles (after the minimum
number of cycles), or at the cycle cap.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jinja2
import numpy as np

from sjc.cache import ResultCache, canonical_x, hash_files, hash_payload
from sjc.config import KELVIN_OFFSET, Config, to_dict
from sjc.mesh import block_mesh_context
from sjc.nondim import formation_ratio, jet_forms, power_star, stokes, to_dimensional
from sjc.postprocess import (
    actuation_power,
    cycle_means,
    energy_balance,
    interval_integrals,
    mass_balance,
    merge_segments,
    parse_field_value,
    parse_patch_vector,
    parse_scalar_field,
    parse_vector_field,
    periodic_converged,
    profile_on_grid,
    run_usable,
    strip_nusselt,
    symmetry_index,
    trend_per_cycle,
    window_stats,
)
from sjc.simulators.base import SimResult

log = logging.getLogger(__name__)

SEGMENT_LOG = "log.segment"
SUMMARY_LOG = "log.summary"
DONE_MARKER = "sjc_done.json"
CYCLE_RECORDS = "sjc_v2_cycles.jsonl"  # per-cycle strip profiles of v2 continuations
BACKEND_VERSION = 2  # bump when parsing or the run protocol changes
STRIP, SLOT, OPEN = "strip", "slotInlet", ("left", "right")


class SimulationError(RuntimeError):
    """A CFD run failed; ``log_path`` points to the solver log."""

    def __init__(self, message: str, log_path: Path) -> None:
        super().__init__(f"{message} (log: {log_path})")
        self.log_path = log_path


@dataclass(frozen=True)
class CaseVariant:
    """Options that change the case without changing x.

    Attributes:
        mesh: mesh level name (None: production level).
        time: time-step level name (None: production level).
    """

    mesh: str | None = None
    time: str | None = None

    def key_dict(self) -> dict[str, Any]:
        return asdict(self)


def template_files(template_dir: Path) -> list[Path]:
    return sorted(p for p in template_dir.rglob("*") if p.is_file())


def render_case(template_dir: Path, out_dir: Path, context: dict[str, Any]) -> list[Path]:
    """Render every file of ``template_dir`` into ``out_dir`` (undefined variables raise)."""
    env = jinja2.Environment(
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    written = []
    for src in template_files(template_dir):
        dest = out_dir / src.relative_to(template_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(env.from_string(src.read_text()).render(**context))
        written.append(dest)
    return written


def synjet_context(
    cfg: Config, x: np.ndarray | tuple[float, ...], variant: CaseVariant
) -> dict[str, Any]:
    """All template values for one case (pure function); x = (Re, L0/d, H/d)."""
    Re, L0_d, H_d = (float(v) for v in x)
    f, g, tm = cfg.fluid, cfg.geometry, cfg.time
    dm = to_dimensional(Re, L0_d, H_d, g.d, f.nu)
    level = cfg.mesh.levels[variant.mesh or cfg.mesh.production]
    tl = tm.levels[variant.time or tm.production]
    ctx: dict[str, Any] = block_mesh_context(cfg, H_d, level.n_slot)
    T_inf = f.T_inf_C + KELVIN_OFFSET
    ctx.update(
        end_time=dm.period,
        initial_delta_t=tm.initial_delta_t_cycles * dm.period,
        max_delta_t=tm.max_delta_t_cycles * dm.period,
        max_courant=tl.max_courant,
        write_interval=dm.period,
        n_correctors=tm.n_correctors,
        n_non_orth=tm.n_non_orth,
        nu=f.nu,
        alpha=f.diffusivity,
        U_max=dm.U_max,
        frequency=dm.f,
        T_inf=T_inf,
        T_h=T_inf + f.dT_strip,
        period=dm.period,
        U0=dm.U0,
    )
    return ctx


def _bash(cmd: str, cfg: Config, cwd: Path, timeout: float) -> subprocess.CompletedProcess:
    """Run ``cmd`` in an OpenFOAM environment, in its own process group.

    On timeout the whole group is killed, so that no solver process outlives
    its driver.
    """
    full = (
        f"source {cfg.openfoam.bashrc} && "
        f'[ "$WM_PROJECT_VERSION" = "{cfg.openfoam.expected_version}" ] && {cmd}'
    )
    proc = subprocess.Popen(
        ["bash", "-c", full],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def _time_dirs(case: Path) -> dict[float, Path]:
    out = {}
    for p in case.iterdir():
        if not p.is_dir():
            continue
        try:
            out[float(p.name)] = p
        except ValueError:
            continue
    return out


def read_series(pp: Path, fo: str, name: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Merge ``pp/<fo>/<t0>/<name>`` over all restart segments (numeric order)."""
    dirs = sorted((p for p in (pp / fo).iterdir() if p.is_dir()), key=lambda p: float(p.name))
    segs = [parse_field_value((d / name).read_text()) for d in dirs if (d / name).exists()]
    if not segs:
        raise FileNotFoundError(f"no {name} under {pp / fo}")
    return merge_segments(segs)


def _read_cycle_records(run_dir: Path) -> dict[int, list[float]]:
    """Strip profiles (Nu on the strip faces) of continued cycles, by cycle number."""
    p = Path(run_dir) / CYCLE_RECORDS
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        # an unclean host shutdown can leave a line of NUL bytes; it holds no record
        if line.strip("\x00 \t"):
            r = json.loads(line)
            out[int(r["cycle"])] = r["nu_faces"]
    return out


def _drop_interrupted_segments(pp: Path, latest: float, period: float) -> list[Path]:
    """Remove function-object output directories that start at or after ``latest``.

    Each solver call writes its series into ``<fo>/<start time>/``. A call that
    started at the last whole cycle and was interrupted left data beyond the
    saved state; continuing from that state would interleave two histories.
    """
    removed = []
    if not pp.exists():
        return removed
    for fo in pp.iterdir():
        if not fo.is_dir():
            continue
        for seg in fo.iterdir():
            try:
                t0 = float(seg.name)
            except ValueError:
                continue
            if seg.is_dir() and t0 >= latest - 1e-9 * period:
                shutil.rmtree(seg)
                removed.append(seg)
    return removed


def _one(series: tuple[np.ndarray, dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    t, cols = series
    (v,) = cols.values()
    return t, v


def _col(series: tuple[np.ndarray, dict[str, np.ndarray]], prefix: str) -> np.ndarray:
    _t, cols = series
    return next(v for k, v in cols.items() if k.startswith(prefix))


def _segment_stats(text: str) -> dict[str, Any]:
    co = [float(v) for v in re.findall(r"Courant Number mean: \S+ max: (\S+)", text)]
    return {
        "n_steps": len(re.findall(r"^Time = ", text, flags=re.M)),
        "max_courant": max(co) if co else math.nan,
        "build": (m.group(1) if (m := re.search(r"Build\s*:\s*(\S+)", text)) else "unknown"),
        "exec_s": float(ex[-1]) if (ex := re.findall(r"ExecutionTime = (\S+)", text)) else 0.0,
    }


class SynJetSimulator:
    """Runs the synthetic-jet impingement case with OpenFOAM and caches parsed results.

    Args:
        cfg: configuration.
        repo_root: repository root (templates are read from ``cases/``).
        runs_dir: where raw run directories ``<key>/`` are created.
        cache: parsed-result cache.
        variant: mesh and time-step options.
        snapshot_dir: where phase-resolved snapshot ``.npz`` files are written.
    """

    name = "openfoam"

    def __init__(
        self,
        cfg: Config,
        repo_root: Path,
        runs_dir: Path,
        cache: ResultCache,
        variant: CaseVariant | None = None,
        snapshot_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.repo_root = Path(repo_root)
        self.runs_dir = Path(runs_dir)
        self.cache = cache
        v = variant or CaseVariant()
        # explicit level names, so that the production setting has one cache key
        self.variant = CaseVariant(
            mesh=v.mesh or cfg.mesh.production, time=v.time or cfg.time.production
        )
        self.snapshot_dir = snapshot_dir

    @property
    def template_dir(self) -> Path:
        return self.repo_root / "cases" / "synjet_template"

    def cache_key(self, x: np.ndarray | tuple[float, ...]) -> str:
        x = canonical_x(x)
        payload = {
            "backend": self.name,
            "backend_version": BACKEND_VERSION,
            "openfoam_version": self.cfg.openfoam.expected_version,
            "variant": self.variant.key_dict(),
            "x": x,
            "context": synjet_context(self.cfg, x, self.variant),
            "templates": hash_files(template_files(self.template_dir)),
            "periodic": to_dict(self.cfg.periodic),
            "geometry": to_dict(self.cfg.geometry),
        }
        return hash_payload(payload)

    def snapshot_path(self, key: str) -> Path:
        if self.snapshot_dir is None:
            raise ValueError("snapshot_dir is not set")
        return self.snapshot_dir / f"{key}.npz"

    # ---- side effects ---------------------------------------------------
    def run(self, x: np.ndarray | tuple[float, ...], snapshots: bool = False) -> SimResult:
        """Return the cached result or run the case. Raises SimulationError on failure.

        With ``snapshots``, one further cycle is run after the periodic state is
        reached and 32 phases of it are saved (the result itself is not changed).
        """
        x = tuple(canonical_x(x))
        key = self.cache_key(x)
        run_dir = self.runs_dir / key
        hit = self.cache.get(key)
        if hit is not None and (not snapshots or self.snapshot_path(key).exists()):
            return hit
        if hit is not None and (run_dir / DONE_MARKER).exists():
            self._snapshot_cycle(run_dir, key, x, hit.n_cycles)
            return hit
        result = self._execute(x, key, run_dir)
        self.cache.put(result)
        if snapshots:
            self._snapshot_cycle(run_dir, key, x, result.n_cycles)
        return result

    def _execute(self, x: tuple[float, ...], key: str, run_dir: Path) -> SimResult:
        cfg = self.cfg
        pc = cfg.periodic
        if run_dir.exists():
            for old in run_dir.iterdir():  # clear a previous attempt, keep the driver log
                if old.name == "sjc.log":
                    continue
                shutil.rmtree(old) if old.is_dir() else old.unlink()
        run_dir.mkdir(parents=True, exist_ok=True)
        ctx = synjet_context(cfg, x, self.variant)
        P = ctx["period"]
        render_case(self.template_dir, run_dir, ctx)
        t_start = time.perf_counter()
        proc = _bash(
            "blockMesh > log.blockMesh 2>&1 && checkMesh > log.checkMesh 2>&1 && "
            "foamPostProcess -func writeCellCentres -time 0 > log.cellCentres 2>&1",
            cfg,
            run_dir,
            cfg.openfoam.timeout_s,
        )
        if proc.returncode != 0:
            raise SimulationError("meshing failed", run_dir / "log.blockMesh")
        strip_xy = parse_patch_vector((run_dir / "0" / "C").read_text(), STRIP)[:, :2]
        x_faces = strip_xy[:, 0] / cfg.geometry.d
        profiles: list[np.ndarray] = []
        stats: list[dict[str, Any]] = []
        cycle_nu = np.zeros(0)
        converged = False
        n = 0
        for n in range(1, pc.stationary_max_cycles + 1):
            self._set_control(run_dir, end=n * P)
            remaining = cfg.openfoam.timeout_s - (time.perf_counter() - t_start)
            if remaining <= 0:
                raise SimulationError("timeout", run_dir / SEGMENT_LOG)
            try:
                proc = _bash(f"foamRun > {SEGMENT_LOG} 2>&1", cfg, run_dir, remaining)
            except subprocess.TimeoutExpired as exc:
                raise SimulationError("timeout", run_dir / SEGMENT_LOG) from exc
            if proc.returncode != 0:
                raise SimulationError(f"exit code {proc.returncode}", run_dir / SEGMENT_LOG)
            seg = _segment_stats((run_dir / SEGMENT_LOG).read_text())
            stats.append(seg)
            with (run_dir / SUMMARY_LOG).open("a") as fh:
                fh.write(json.dumps({"cycle": n, **seg}) + "\n")
            dirs = _time_dirs(run_dir)
            latest = max(dirs)
            if abs(latest - n * P) > 1e-6 * P:
                raise SimulationError(f"last write at {latest} s, expected {n * P}", run_dir)
            g = parse_patch_vector((dirs[latest] / "grad(T)Mean").read_text(), STRIP)
            profiles.append(g[:, 1] * cfg.geometry.d / cfg.fluid.dT_strip)
            t_s, flux = _one(
                read_series(run_dir / "postProcessing", "stripFlux", "surfaceFieldValue.dat")
            )
            nu_t = self._strip_nu(flux)
            cycle_nu = cycle_means(t_s, nu_t, P, n)
            for t, p in dirs.items():  # keep 0 and the latest cycle only
                if 0.0 < t < latest - 1e-9 * P:
                    shutil.rmtree(p)
            converged = n >= pc.min_cycles and periodic_converged(
                cycle_nu, pc.tolerance, pc.n_consecutive
            )
            if converged:
                break
        wall = time.perf_counter() - t_start
        (run_dir / DONE_MARKER).write_text(json.dumps({"n_cycles": n, "converged": converged}))
        return self._parse(
            run_dir, x, key, ctx, n, converged, wall, cycle_nu, profiles, x_faces, stats
        )

    def _strip_nu(self, flux: np.ndarray) -> np.ndarray:
        g = self.cfg.geometry
        return strip_nusselt(flux, g.depth, g.strip_width_d * g.d, g.d, self.cfg.fluid.dT_strip)

    @staticmethod
    def _set_control(run_dir: Path, end: float, write_interval: float | None = None) -> None:
        p = run_dir / "system/controlDict"
        text = re.sub(r"^endTime\s+[^;]+;", f"endTime         {end!r};", p.read_text(), flags=re.M)
        if write_interval is not None:
            text = re.sub(
                r"^writeInterval\s+[^;]+;",
                f"writeInterval   {write_interval!r};",
                text,
                flags=re.M,
            )
        p.write_text(text)

    def _parse(
        self,
        run_dir: Path,
        x: tuple[float, ...],
        key: str,
        ctx: dict[str, Any],
        n_cycles: int,
        converged: bool,
        wall: float,
        cycle_nu: np.ndarray,
        profiles: list[np.ndarray],
        x_faces: np.ndarray,
        stats: list[dict[str, Any]],
    ) -> SimResult:
        cfg = self.cfg
        g, f, pc = cfg.geometry, cfg.fluid, cfg.periodic
        P = ctx["period"]
        # periodic runs: the last average_last cycles; otherwise the run reached the
        # cycle cap and is treated as statistically stationary over a longer window
        n_avg = min(pc.average_last if converged else pc.stationary_average, n_cycles)
        t0, t1 = (n_cycles - n_avg) * P, n_cycles * P
        pp = run_dir / "postProcessing"
        t_s, flux = _one(read_series(pp, "stripFlux", "surfaceFieldValue.dat"))
        Nu_avg = float(np.mean(cycle_nu[-n_avg:]))
        nu_faces = np.mean(profiles[-n_avg:], axis=0)
        half = g.strip_width_d / 2
        grid = np.linspace(-half, half, g.n_profile)
        Nu_profile = profile_on_grid(x_faces, nu_faces, grid)
        Nu_0 = float(np.interp(0.0, np.sort(x_faces), nu_faces[np.argsort(x_faces)]))

        slot_conv = read_series(pp, "slotConv", "surfaceFieldValue.dat")
        t_c = slot_conv[0]
        P_hyd = actuation_power(
            t_c,
            _col(slot_conv, "sum(p)"),
            _col(slot_conv, "sum(magSqr(U))"),
            f.rho,
            g.depth,
            t0,
            t1,
        )
        cyc_p = np.array(
            [
                actuation_power(
                    t_c,
                    _col(slot_conv, "sum(p)"),
                    _col(slot_conv, "sum(magSqr(U))"),
                    f.rho,
                    g.depth,
                    k * P,
                    (k + 1) * P,
                )
                for k in range(n_cycles - n_avg, n_cycles)
            ]
        )
        order = np.argsort(x_faces)
        cyc_nu0 = np.array([np.interp(0.0, x_faces[order], pr[order]) for pr in profiles[-n_avg:]])
        regime = "periodic" if converged else "aperiodic"
        st = {
            name: window_stats(v)
            for name, v in (
                ("Nu_avg", cycle_nu[-n_avg:]),
                ("Nu_0", cyc_nu0),
                ("P_hyd", cyc_p),
            )
        }
        trend = trend_per_cycle(cycle_nu[-n_avg:])
        usable = run_usable(converged, trend, pc.tolerance)
        slot_phi = _one(read_series(pp, "slotPhi", "surfaceFieldValue.dat"))
        mb = mass_balance(*slot_phi, t1 - P, t1)
        open_conv = read_series(pp, "openConv", "surfaceFieldValue.dat")
        eb = energy_balance(
            f.diffusivity,
            ctx["T_inf"],
            t0,
            t1,
            strip=(t_s, flux),
            open_conv=[(t_c, _col(slot_conv, "sum(T)")), (open_conv[0], _col(open_conv, "sum(T)"))],
            open_phi=[slot_phi, _one(read_series(pp, "openPhi", "surfaceFieldValue.dat"))],
            open_diff=[
                _one(read_series(pp, "slotDiff", "surfaceFieldValue.dat")),
                _one(read_series(pp, "openDiff", "surfaceFieldValue.dat")),
            ],
            t_int=_one(read_series(pp, "Tint", "volFieldValue.dat")),
        )
        Re, L0_d, _ = x
        stroke_nominal = ctx["U_max"] * g.d * g.depth / (math.pi * ctx["frequency"])
        extra = {
            "P_hyd_W_per_m": P_hyd,
            "mass_net_m3": mb.net,
            "mass_blown_m3": mb.blown,
            "mass_stroke_nominal_m3": stroke_nominal,
            "mass_rel": mb.rel,
            "energy_q_in": eb.q_in,
            "energy_q_out": eb.q_out,
            "energy_storage": eb.storage,
            "energy_rel": eb.rel,
            "energy_rel_closure": eb.rel_closure,
            "heat_W_per_m": eb.q_in * f.rho * f.cp / ((t1 - t0) * g.depth),
            "formation_ratio": formation_ratio(Re, L0_d),
            "jet_forms": jet_forms(Re, L0_d, cfg.formation.K),
            "strouhal": 1.0 / L0_d,
            "stokes": stokes(Re, L0_d),
            "symmetry_index": symmetry_index(grid, Nu_profile),
            "n_cells": ctx["n_cells"],
            "n_steps": int(sum(s["n_steps"] for s in stats)),
            "steps_per_cycle_last": int(stats[-1]["n_steps"]),
            "max_courant_observed": max(s["max_courant"] for s in stats),
            "solver_exec_s": float(sum(s["exec_s"] for s in stats)),
            "openfoam_build": stats[-1]["build"],
            "variant": asdict(self.variant),
            "period_s": P,
            "U0_m_per_s": ctx["U0"],
            "n_average_cycles": n_avg,
            "regime": regime,
            "periodic": converged,
            "stationary_ok": usable,
            **{f"{k}_cycle_sd_rel": v.sd / abs(v.mean) for k, v in st.items()},
            **{f"{k}_se_rel": v.se / abs(v.mean) for k, v in st.items()},
            **{f"{k}_drift_z": v.drift_z for k, v in st.items()},
            "Nu_avg_rho1": st["Nu_avg"].rho1,
            "Nu_avg_trend_per_cycle": trend,
            "significant_drift": abs(st["Nu_avg"].drift_z) > pc.drift_z_max,
            "cycle_P_hyd": cyc_p.tolist(),
            "cycle_Nu_0": cyc_nu0.tolist(),
            "x_faces_d": x_faces.tolist(),
            "nu_faces": nu_faces.tolist(),
        }
        return SimResult(
            x=tuple(float(v) for v in x),
            Nu_avg=Nu_avg,
            Nu_0=Nu_0,
            P_star=power_star(P_hyd, f.rho, ctx["U0"], g.d),
            profile_x=grid,
            Nu_profile=Nu_profile,
            converged=usable,
            n_cycles=n_cycles,
            cycle_nu=cycle_nu,
            wall_time=wall,
            backend=self.name,
            key=key,
            extra=extra,
        )

    # ---- v2: continuation of a finished run --------------------------------
    def cycle_series(self, x: tuple[float, ...], n_cycles: int) -> dict[str, Any]:
        """Per-cycle outputs of cycles 1..n_cycles from the run's function-object series.

        Returns arrays of shape (n_cycles,): ``Nu_avg`` (strip), ``P_hyd`` (W/m),
        ``P_star``, ``q_in``, ``q_out`` and ``storage`` (K m^3, see
        ``postprocess.EnergyBalance``), and ``Nu_0`` (NaN for cycles whose
        strip profile was not kept: v1 cycles before the averaging window).
        """
        cfg = self.cfg
        g, f = cfg.geometry, cfg.fluid
        x = tuple(canonical_x(x))
        key = self.cache_key(x)
        run_dir = self.runs_dir / key
        ctx = synjet_context(cfg, x, self.variant)
        P = ctx["period"]
        pp = run_dir / "postProcessing"
        edges = P * np.arange(n_cycles + 1)
        t_s, flux = _one(read_series(pp, "stripFlux", "surfaceFieldValue.dat"))
        nu = interval_integrals(t_s, self._strip_nu(flux), edges) / P
        slot_conv = read_series(pp, "slotConv", "surfaceFieldValue.dat")
        t_c = slot_conv[0]
        # same integrand as postprocess.actuation_power
        w = -(f.rho / g.depth) * (
            _col(slot_conv, "sum(p)") + 0.5 * _col(slot_conv, "sum(magSqr(U))")
        )
        p_hyd = interval_integrals(t_c, w, edges) / P
        open_conv = read_series(pp, "openConv", "surfaceFieldValue.dat")
        T_inf = ctx["T_inf"]
        alpha = f.diffusivity
        q_in = alpha * interval_integrals(t_s, flux, edges)
        q_out = np.zeros(n_cycles)
        for conv, phi, diff in (
            (
                (t_c, _col(slot_conv, "sum(T)")),
                _one(read_series(pp, "slotPhi", "surfaceFieldValue.dat")),
                _one(read_series(pp, "slotDiff", "surfaceFieldValue.dat")),
            ),
            (
                (open_conv[0], _col(open_conv, "sum(T)")),
                _one(read_series(pp, "openPhi", "surfaceFieldValue.dat")),
                _one(read_series(pp, "openDiff", "surfaceFieldValue.dat")),
            ),
        ):
            q_out += interval_integrals(*conv, edges) - T_inf * interval_integrals(*phi, edges)
            q_out -= alpha * interval_integrals(*diff, edges)
        t_i, T_i = _one(read_series(pp, "Tint", "volFieldValue.dat"))
        storage = np.diff(np.interp(edges, t_i, T_i))
        nu0 = np.full(n_cycles, np.nan)
        base = self.cache.get(key)
        if base is not None and "cycle_Nu_0" in base.extra:
            v1 = np.asarray(base.extra["cycle_Nu_0"], dtype=float)
            nu0[base.n_cycles - len(v1) : base.n_cycles] = v1
        strip_xy = parse_patch_vector((run_dir / "0" / "C").read_text(), STRIP)
        x_faces = strip_xy[:, 0] / g.d
        order = np.argsort(x_faces)
        for c, prof in _read_cycle_records(run_dir).items():
            if 1 <= c <= n_cycles:
                nu0[c - 1] = float(np.interp(0.0, x_faces[order], np.asarray(prof)[order]))
        return {
            "x": list(x),
            "key": key,
            "variant": asdict(self.variant),
            "n_cycles": n_cycles,
            "n_v1": base.n_cycles if base is not None else 0,
            "period_s": P,
            "Nu_avg": nu,
            "Nu_0": nu0,
            "P_hyd": p_hyd,
            "P_star": np.array([power_star(v, f.rho, ctx["U0"], g.d) for v in p_hyd]),
            "q_in": q_in,
            "q_out": q_out,
            "storage": storage,
            "n_cells": ctx["n_cells"],
        }

    def extend(
        self,
        x: np.ndarray | tuple[float, ...],
        n_target: int,
        stop: Callable[[dict[str, Any]], bool] | None = None,
        deadline: float | None = None,
        resume_partial: bool = False,
    ) -> dict[str, Any]:
        """Continue a finished run, one period per solver call, to ``n_target`` cycles
        or until ``stop(series)`` is true; return :meth:`cycle_series`.

        The v1 result (``run``) is computed first if it is not cached. The raw run
        directory must exist. The strip profile of every new cycle is appended to
        ``sjc_v2_cycles.jsonl`` in the run directory; the cached v1 result is not
        changed. Phase directories left by a snapshot cycle are removed and the
        write interval is reset to one period. No new cycle is started after
        ``deadline`` (epoch seconds); the series then has ``budget_stop`` set.

        With ``resume_partial``, a run whose v1-protocol stage was interrupted
        (no cached result, but whole cycles on disk) is continued from its last
        whole cycle without a v1 result; the strip profiles of its earlier
        cycles were not kept, so their Nu_0 is NaN. Function-object output of an
        interrupted solver call (a segment that started at the last whole cycle)
        is removed before continuing.
        """
        cfg = self.cfg
        x = tuple(canonical_x(x))
        key = self.cache_key(x)
        run_dir = self.runs_dir / key
        partial = (
            resume_partial
            and self.cache.get(key) is None
            and run_dir.exists()
            and any(t > 0 for t in _time_dirs(run_dir))
        )
        base = None if partial else self.run(x)
        if not partial and not (run_dir / DONE_MARKER).exists():
            raise SimulationError("raw run directory missing; cannot continue", run_dir)
        P = synjet_context(cfg, x, self.variant)["period"]
        timeout = cfg.openfoam.timeout_s
        dirs = _time_dirs(run_dir)
        latest = max(dirs)
        n = round(latest / P)
        if abs(latest - n * P) > 1e-6 * P or (base is not None and n < base.n_cycles):
            raise SimulationError(f"latest time {latest} s is not a whole cycle", run_dir)
        for t, d in dirs.items():
            if 0.0 < t < latest - 1e-9 * P:
                shutil.rmtree(d)
        _drop_interrupted_segments(run_dir / "postProcessing", latest, P)
        self._set_control(run_dir, end=n * P, write_interval=P)
        records = _read_cycle_records(run_dir)
        if n not in records:
            self._append_record(run_dir, n, dirs[latest])
        series = self.cycle_series(x, n)
        t_start = time.perf_counter()
        budget_stop = False
        while n < n_target and not (stop is not None and stop(series)):
            if deadline is not None and time.time() >= deadline:
                budget_stop = True
                break
            n += 1
            self._set_control(run_dir, end=n * P, write_interval=P)
            remaining = timeout - (time.perf_counter() - t_start)
            if remaining <= 0:
                raise SimulationError("timeout", run_dir / SEGMENT_LOG)
            try:
                proc = _bash(f"foamRun > {SEGMENT_LOG} 2>&1", cfg, run_dir, remaining)
            except subprocess.TimeoutExpired as exc:
                raise SimulationError("timeout", run_dir / SEGMENT_LOG) from exc
            if proc.returncode != 0:
                raise SimulationError(f"exit code {proc.returncode}", run_dir / SEGMENT_LOG)
            seg = _segment_stats((run_dir / SEGMENT_LOG).read_text())
            with (run_dir / SUMMARY_LOG).open("a") as fh:
                fh.write(json.dumps({"cycle": n, "v2": True, **seg}) + "\n")
            dirs = _time_dirs(run_dir)
            latest = max(dirs)
            if abs(latest - n * P) > 1e-6 * P:
                raise SimulationError(f"last write at {latest} s, expected {n * P}", run_dir)
            self._append_record(run_dir, n, dirs[latest])
            for t, d in dirs.items():
                if 0.0 < t < latest - 1e-9 * P:
                    shutil.rmtree(d)
            series = self.cycle_series(x, n)
            log.info("%s cycle %d: Nu_avg %.3f", key, n, series["Nu_avg"][-1])
        series["extend_wall_s"] = time.perf_counter() - t_start
        series["budget_stop"] = budget_stop
        return series

    def _append_record(self, run_dir: Path, cycle: int, time_dir: Path) -> None:
        g = parse_patch_vector((time_dir / "grad(T)Mean").read_text(), STRIP)
        prof = g[:, 1] * self.cfg.geometry.d / self.cfg.fluid.dT_strip
        with (run_dir / CYCLE_RECORDS).open("a") as fh:
            fh.write(json.dumps({"cycle": cycle, "nu_faces": prof.tolist()}) + "\n")

    def _snapshot_cycle(self, run_dir: Path, key: str, x: tuple[float, ...], n_cycles: int) -> Path:
        """Run one more cycle writing ``n_phase`` fields; save U, T and vorticity.

        Writes ``<key>.npz`` with: phases (n_t,) in [0, 1), xy (n_c, 2) cell
        centres in m, area (n_c,) cell areas in m^2 (volume / depth), U (n_t, n_c, 2)
        in m/s, T (n_t, n_c) in K, omega (n_t, n_c) z-vorticity in 1/s, restricted
        to |x| <= flow_pod.window_d[0] d.
        """
        cfg = self.cfg
        P = synjet_context(cfg, x, self.variant)["period"]
        n_ph = cfg.periodic.n_phase
        t0 = n_cycles * P
        self._set_control(run_dir, end=(n_cycles + 1) * P, write_interval=P / n_ph)
        proc = _bash("foamRun > log.snapshot 2>&1", cfg, run_dir, cfg.openfoam.timeout_s)
        if proc.returncode != 0:
            raise SimulationError("snapshot cycle failed", run_dir / "log.snapshot")
        dirs = {t: p for t, p in _time_dirs(run_dir).items() if t > t0 + 1e-9 * P}
        times = sorted(dirs)
        proc = _bash(
            "foamPostProcess -func vorticity > log.vorticity 2>&1 && "
            f"foamPostProcess -func writeCellVolumes -time {times[0]!r} > log.volumes 2>&1",
            cfg,
            run_dir,
            cfg.openfoam.timeout_s,
        )
        if proc.returncode != 0:
            raise SimulationError("vorticity failed", run_dir / "log.vorticity")
        xy = parse_vector_field((run_dir / "0" / "C").read_text())[:, :2]
        vol = parse_scalar_field((dirs[times[0]] / "Vc").read_text())
        keep = np.abs(xy[:, 0]) <= cfg.flow_pod.window_d[0] * cfg.geometry.d
        U, T, W = [], [], []
        for t in times:
            dd = dirs[t]
            U.append(parse_vector_field((dd / "U").read_text())[keep, :2])
            T.append(parse_scalar_field((dd / "T").read_text())[keep])
            W.append(parse_vector_field((dd / "vorticity").read_text())[keep, 2])
        out = self.snapshot_path(key)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            phases=((np.array(times) - t0) / P) % 1.0,
            xy=xy[keep].astype(np.float32),
            area=(vol[keep] / cfg.geometry.depth).astype(np.float32),
            U=np.array(U, dtype=np.float32),
            T=np.array(T, dtype=np.float32),
            omega=np.array(W, dtype=np.float32),
        )
        return out


# ---------------------------------------------------------------- channel


def channel_context(cfg: Config) -> dict[str, Any]:
    """Template values for the E0 parallel-plate channel (pure function).

    Plates at y = 0 and y = G, inlet at x = 0 with the fully developed
    parabolic profile u = 6 U_m (y/G)(1 - y/G) and T = T_inf, both walls at T_h.
    """
    c, f, g = cfg.channel, cfg.fluid, cfg.geometry
    G = c.gap_d * g.d
    U_m = c.re_dh * f.nu / (2.0 * G)
    L = c.length_gap * G
    T_inf = f.T_inf_C + KELVIN_OFFSET
    return {
        "gap": G,
        "length": L,
        "depth": g.depth,
        "n_across": c.n_across,
        "n_along": c.n_along,
        "U_mean": U_m,
        "poly_a1": 6.0 * U_m / G,
        "poly_a2": -6.0 * U_m / G**2,
        "nu": f.nu,
        "alpha": f.diffusivity,
        "T_inf": T_inf,
        "T_h": T_inf + f.dT_strip,
        "end_time": c.end_flow_times * L / U_m,
        "max_courant": cfg.time.levels[cfg.time.production].max_courant,
        "write_interval": c.end_flow_times * L / U_m,
        "n_correctors": cfg.time.n_correctors,
        "n_non_orth": cfg.time.n_non_orth,
    }


def channel_nusselt(
    xy: np.ndarray,
    U: np.ndarray,
    T: np.ndarray,
    wall_xy: np.ndarray,
    wall_grad: np.ndarray,
    x_check: float,
    G: float,
    T_w: float,
) -> dict[str, float]:
    """Local Nu_Dh at axial station x_check from the cell fields (pure function).

    Bulk temperature T_b = sum(u T dy) / sum(u dy) over the cell column nearest
    x_check; wall flux from the mean of grad(T) . n on the lower-wall faces
    nearest x_check (outward normal -y). Nu = q Dh / (k (T_w - T_b)) with q / k
    the wall-normal gradient and Dh = 2 G.
    """
    xs = np.unique(np.round(xy[:, 0], 12))
    xc = xs[np.argmin(np.abs(xs - x_check))]
    col = np.isclose(xy[:, 0], xc, rtol=0, atol=1e-12)
    order = np.argsort(xy[col, 1])
    y = xy[col, 1][order]
    u = U[col, 0][order]
    Tc = T[col][order]
    edges = np.concatenate([[0.0], 0.5 * (y[1:] + y[:-1]), [G]])
    dy = np.diff(edges)
    T_b = float(np.sum(u * Tc * dy) / np.sum(u * dy))
    lower = wall_xy[:, 1] < 0.5 * G
    wx = wall_xy[lower, 0]
    face = np.argmin(np.abs(wx - xc))
    dTdn = float(-wall_grad[lower][face, 1])  # outward normal of the lower wall is -y
    return {"x": float(xc), "T_b": T_b, "nu": dTdn * 2.0 * G / (T_w - T_b)}


def run_channel(cfg: Config, repo_root: Path, runs_dir: Path, cache_dir: Path) -> dict[str, Any]:
    """Run (or load from cache) the E0 channel case; return Nu_Dh at the check stations."""
    tpl = Path(repo_root) / "cases" / "channel_nu_template"
    ctx = channel_context(cfg)
    key = hash_payload(
        {
            "backend": "openfoam-channel",
            "backend_version": BACKEND_VERSION,
            "context": ctx,
            "templates": hash_files(template_files(tpl)),
            "check": cfg.channel.check_x_gap,
        }
    )
    hit = Path(cache_dir) / f"{key}.json"
    if hit.exists():
        return json.loads(hit.read_text())
    run_dir = Path(runs_dir) / key
    if run_dir.exists():
        shutil.rmtree(run_dir)
    render_case(tpl, run_dir, ctx)
    t_start = time.perf_counter()
    proc = _bash(
        "blockMesh > log.blockMesh 2>&1 && foamRun > log.foamRun 2>&1 && "
        "foamPostProcess -func writeCellCentres -latestTime > log.cellCentres 2>&1",
        cfg,
        run_dir,
        cfg.openfoam.timeout_s,
    )
    wall = time.perf_counter() - t_start
    if proc.returncode != 0:
        raise SimulationError(f"exit code {proc.returncode}", run_dir / "log.foamRun")
    last = _time_dirs(run_dir)[max(_time_dirs(run_dir))]
    xy = parse_vector_field((last / "C").read_text())[:, :2]
    U = parse_vector_field((last / "U").read_text())[:, :2]
    T = parse_scalar_field((last / "T").read_text())
    walls_xy = parse_patch_vector((last / "C").read_text(), "walls")[:, :2]
    walls_g = parse_patch_vector((last / "grad(T)").read_text(), "walls")[:, :2]
    stations = [
        channel_nusselt(xy, U, T, walls_xy, walls_g, xg * ctx["gap"], ctx["gap"], ctx["T_h"])
        for xg in cfg.channel.check_x_gap
    ]
    pp = run_dir / "postProcessing"
    _t_w, wflux = _one(read_series(pp, "wallFlux", "surfaceFieldValue.dat"))
    _, conv = _one(read_series(pp, "openConv", "surfaceFieldValue.dat"))
    _, diff = _one(read_series(pp, "openDiff", "surfaceFieldValue.dat"))
    q_wall = ctx["alpha"] * wflux[-1]
    q_adv = conv[-1] - ctx["alpha"] * diff[-1]
    out = {
        "key": key,
        "stations": stations,
        "nu_exact": cfg.channel.nu_exact,
        "rel_err": [abs(s["nu"] - cfg.channel.nu_exact) / cfg.channel.nu_exact for s in stations],
        "wall_heat": q_wall,
        "advected_heat": q_adv,
        "energy_rel": abs(q_wall - q_adv) / abs(q_wall),
        "re_dh": cfg.channel.re_dh,
        "peclet_dh": cfg.channel.re_dh * cfg.fluid.prandtl,
        "n_across": cfg.channel.n_across,
        "n_along": cfg.channel.n_along,
        "wall_time": wall,
        "openfoam_build": _segment_stats((run_dir / "log.foamRun").read_text())["build"],
    }
    hit.parent.mkdir(parents=True, exist_ok=True)
    hit.write_text(json.dumps(out, indent=1))
    return out
