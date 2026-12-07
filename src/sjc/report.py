"""Figures, ``results/summary.json`` and the generated documents.

``README.md`` and ``docs/RESULTS_SUMMARY.md`` are rendered from Jinja2
templates in ``docs/templates/`` with ``results/summary.json`` as the only
source of numbers. ``check_docs`` re-renders both and fails if either file
differs, and scans the templates for numbers typed outside placeholders.
Adapted from the author's ``pcm-heatsink-surrogate`` project.
"""

from __future__ import annotations

import logging
import math
import re
from itertools import pairwise
from pathlib import Path
from typing import Any

import jinja2
import numpy as np
from scipy.stats import spearmanr

from sjc import plotting
from sjc.config import KELVIN_OFFSET, Config, to_dict
from sjc.experiments.common import Paths, load_runs, make_sim, read_json, write_json
from sjc.experiments.e4_pareto import grid
from sjc.nondim import from_z, to_dimensional

log = logging.getLogger(__name__)

SPACING_SPLIT = 6.0  # H/d dividing small and large spacing in the post hoc regime statistics
TEMPLATES = {"README.md": "README.md.j2", "docs/RESULTS_SUMMARY.md": "RESULTS_SUMMARY.md.j2"}


def _maybe(path: Path) -> Any:
    return read_json(path) if path.exists() else None


def gate(id_: str, name: str, target: str, value: str, passed: bool | None) -> dict[str, Any]:
    status = "n/a" if passed is None else ("pass" if passed else "FAIL")
    return {"id": id_, "name": name, "target": target, "value": value, "status": status}


def _pct(v: float | None, nd: int = 1) -> str:
    return "n/a" if v is None or not math.isfinite(v) else f"{100 * v:.{nd}f}%"


def build_summary(cfg: Config, paths: Paths) -> dict[str, Any]:
    e0 = _maybe(paths.result("e0", "e0.json"))
    camp = _maybe(paths.result("campaign", "campaign.json"))
    e1 = _maybe(paths.result("e1", "e1.json"))
    e2 = _maybe(paths.result("e2", "e2.json"))
    e3 = _maybe(paths.result("e3", "e3.json"))
    e4 = _maybe(paths.result("e4", "e4.json"))
    e5 = _maybe(paths.result("e5", "e5.json"))
    t = cfg.targets
    s: dict[str, Any] = {
        "setup": {
            "d_mm": cfg.geometry.d * 1e3,
            "half_width_d": cfg.geometry.half_width_d,
            "slot_length_d": cfg.geometry.slot_length_d,
            "strip_width_d": cfg.geometry.strip_width_d,
            "dT": cfg.fluid.dT_strip,
            "prandtl": cfg.fluid.prandtl,
            "bounds": {p.name: [p.low, p.high] for p in cfg.parameters},
            "n_train": cfg.design.n_train,
            "n_holdout": cfg.design.n_holdout,
            "mesh": cfg.mesh.production,
            "n_slot": cfg.mesh.levels[cfg.mesh.production].n_slot,
            "max_courant": cfg.time.levels[cfg.time.production].max_courant,
            "n_workers": cfg.openfoam.n_workers,
        },
        "targets": to_dict(t),
    }
    gates: list[dict[str, Any]] = []
    if e0:
        ch, m, c = e0.get("channel"), e0["mesh"], e0["corners"]
        if ch:
            gates.append(
                gate(
                    "E0",
                    "channel Nu_Dh vs 7.54",
                    f"< {_pct(t.channel_nu_rel, 0)}",
                    _pct(max(ch["rel_err"]), 3),
                    ch["pass"],
                )
            )
        studies = [("mid point", m)]
        if e0.get("mesh_periodic"):
            studies.append(("periodic point, post hoc", e0["mesh_periodic"]))
        prod = cfg.mesh.production
        limits = {"Nu_avg": t.mesh_nu_avg_rel, "Nu_0": t.mesh_nu0_rel, "P_star": t.mesh_p_rel}
        for label, st in studies:
            pair = next((x for x in st["mesh_changes"] if x["coarse"] == prod), None)
            if pair and pair["change"]:
                for y, nm in (("Nu_avg", "Nu_avg"), ("Nu_0", "Nu_0"), ("P_star", "P*")):
                    gates.append(
                        gate(
                            "E0",
                            f"{label}: mesh {pair['coarse']} vs {pair['fine']}, {nm}",
                            f"< {_pct(limits[y], 0)}",
                            _pct(pair["change"][y], 2),
                            pair["change"][y] < limits[y],
                        )
                    )
            if st["time_change"]:
                tc = st["time_change"]
                for y, nm in (("Nu_avg", "Nu_avg"), ("Nu_0", "Nu_0"), ("P_star", "P*")):
                    gates.append(
                        gate(
                            "E0",
                            f"{label}: Co 0.5 vs 0.25, {nm}",
                            f"< {_pct(limits[y], 0)}",
                            _pct(tc[y], 2),
                            tc[y] < limits[y],
                        )
                    )
        gates.append(
            gate(
                "E0",
                "slot net mass flux / stroke volume (worst run)",
                f"< {_pct(t.mass_rel, 1)}",
                _pct(c["max_mass_rel"], 4),
                c["mass_pass"],
            )
        )
        gates.append(
            gate(
                "E0",
                "strip heat in vs open-boundary heat out (worst run)",
                f"< {_pct(t.energy_rel, 0)}",
                _pct(c["max_energy_rel"], 2),
                c["energy_pass"],
            )
        )
        gates.append(
            gate(
                "E0",
                "corners: usable (periodic, or trend < 1% per cycle)",
                "all 9",
                f"{sum(r.get('converged', False) for r in c['rows'])} of {len(c['rows'])}",
                c["all_converged"],
            )
        )
        gates.append(
            gate(
                "E0",
                "corners: jet formation (Holman)",
                "all",
                "all" if c["all_form"] else "not all",
                c["all_form"],
            )
        )
        gates.append(
            gate(
                "E0",
                "corners: Nu_avg increases with Re",
                "4 of 4",
                f"{sum(bool(x['increases']) for x in c['trend'])} of {len(c['trend'])}",
                c["monotone_re"],
            )
        )
        gates.append(
            gate(
                "E0",
                "corners: run wall time",
                f"<= {t.run_wall_s / 60:.0f} min",
                f"max {c['max_wall_s'] / 60:.1f} min",
                c["runtime_pass"],
            )
        )
        s["e0"] = e0
    if camp:
        gates.append(
            gate(
                "CFD",
                "campaign runs excluded (trend test)",
                "reported",
                f"{camp['n_not_converged']} of {camp['n_runs']}",
                None,
            )
        )
        s["campaign"] = camp
    if e1:
        for y, nm in (("Nu_avg", "Nu_avg"), ("Nu_0", "Nu_0"), ("P_star", "P*")):
            sc = e1["scalars"][y]
            gates.append(
                gate(
                    "E1",
                    f"holdout R2 {nm}",
                    f">= {t.holdout_r2:g}",
                    f"{sc['r2']:.3f}",
                    e1["gates"][f"r2_{y}"],
                )
            )
        for y, nm in (("Nu_avg", "Nu_avg"), ("Nu_0", "Nu_0"), ("P_star", "P*")):
            sc = e1["scalars"][y]
            lo, hi = t.coverage_range
            gates.append(
                gate(
                    "E1",
                    f"90% coverage {nm} ({e1['n_test']} points, coarse)",
                    f"{_pct(lo, 0)} to {_pct(hi, 0)}",
                    _pct(sc["coverage"], 0),
                    e1["gates"][f"coverage_{y}"],
                )
            )
        gates.append(
            gate(
                "E1",
                "Nu(x) median relative L2 error",
                f"<= {_pct(t.field_rel_l2_median, 0)}",
                _pct(e1["field"]["rel_l2_median"], 2),
                e1["gates"]["field_rel_l2"],
            )
        )
        s["e1"] = {k: v for k, v in e1.items() if k not in ("field",)}
        s["e1"]["field"] = {
            k: e1["field"][k] for k in ("n_modes", "retained", "rel_l2_median", "rel_l2_max")
        }
    if e2:
        s["e2"] = {
            "flow_pod": [
                {
                    k: r[k]
                    for k in (
                        "label",
                        "x",
                        "n_modes",
                        "energy_fraction",
                        "region_fraction_post_hoc",
                        "dominant_harmonic",
                    )
                }
                for r in e2["flow_pod"]["runs"]
            ],
            "powerlaw": e2["powerlaw"],
            "field_pca": e2.get("field_pca"),
        }
    if e3:
        s["e3"] = {
            "splits": [
                {k: v for k, v in sp.items() if not isinstance(v, list) or k == "pl_exponents"}
                for sp in e3["splits"]
            ]
        }
    if e4:
        s["e4"] = {}
        for kind in ("a", "b"):
            f = e4[kind]
            gates.append(
                gate(
                    "E4",
                    f"front ({kind}) CFD checks within GP 95% or 5%",
                    "4 of 4",
                    f"{sum(r['ok'] for r in f['check']['rows'])} of {len(f['check']['rows'])}",
                    f["check"]["pass"],
                )
            )
            s["e4"][kind] = {
                "n_front": len(f["front_x"]),
                "n_candidates": f["n_candidates"],
                "check": f["check"]["rows"],
                "pass": f["check"]["pass"],
                "front_summary": _front_summary(f),
            }
    if e5:
        s["e5"] = e5
    s["gates"] = gates
    return s


def _front_summary(f: dict[str, Any]) -> dict[str, Any]:
    """Ranges of the inputs on the mean front and on its likely part (P >= 0.5)."""
    X = np.array(f["front_x"])
    p = np.array(f["front_prob"])
    likely = X[p >= 0.5] if np.any(p >= 0.5) else X
    return {
        "Re": [float(X[:, 0].min()), float(X[:, 0].max())],
        "L0_d": [float(X[:, 1].min()), float(X[:, 1].max())],
        "H_d": [float(X[:, 2].min()), float(X[:, 2].max())],
        "likely_H_d_median": float(np.median(likely[:, 2])),
        "likely_L0_d_median": float(np.median(likely[:, 1])),
        "n_likely": int(np.sum(p >= 0.5)),
    }


def regime_stats(paths: Paths) -> dict[str, Any] | None:
    """Flow regime and run diagnostics over all campaign, added and check runs."""
    try:
        df = load_runs(
            paths,
            ("train", "holdout", "snapshot", "added1", "added2", "check_a", "check_b"),
            converged_only=False,
        )
    except (FileNotFoundError, ValueError):
        return None
    df = df[df["ok"].astype(bool)].drop_duplicates("key")  # E4 checks may repeat runs
    ap = df[df["regime"] == "aperiodic"]
    used = df[df["converged"].astype(bool)]
    design = df[df["split"].isin(["train", "holdout", "added1", "added2"])]
    rho, pval = spearmanr(design["H_d"], design["symmetry_index"])
    small = design["H_d"] < SPACING_SPLIT
    return {
        "n_runs": len(df),
        "n_periodic": int((df["regime"] == "periodic").sum()),
        "n_aperiodic": len(ap),
        "n_excluded": int(len(df) - len(used)),
        "aperiodic_cycle_sd_median": float(ap["Nu_avg_cycle_sd_rel"].median()),
        "aperiodic_cycle_sd_max": float(ap["Nu_avg_cycle_sd_rel"].max()),
        "aperiodic_se_median": float(ap["Nu_avg_se_rel"].median()),
        "p_se_median": float(ap["P_hyd_se_rel"].median()),
        "trend_abs_median": float(used["trend"].abs().median()),
        "energy_rel_median": float(df["energy_rel"].median()),
        "energy_rel_max": float(df["energy_rel"].max()),
        "n_energy_pass": int((df["energy_rel"] < 0.03).sum()),
        "mass_rel_max": float(df["mass_rel"].max()),
        "formation_ratio_min": float(df["formation_ratio"].min()),
        "symmetry_index_median": float(df["symmetry_index"].median()),
        "periodic_H_d_median": float(df.loc[df["regime"] == "periodic", "H_d"].median()),
        "aperiodic_H_d_median": float(ap["H_d"].median()),
        "n_periodic_H_le_3": int(((df["regime"] == "periodic") & (df["H_d"] <= 3)).sum()),
        "n_H_le_3": int((df["H_d"] <= 3).sum()),
        "p_star_min": float(used["P_star"].min()),
        "p_star_max": float(used["P_star"].max()),
        # post hoc: asymmetry and scatter against spacing (design runs)
        "spacing_split": SPACING_SPLIT,
        "symmetry_spearman_rho": float(rho),
        "symmetry_spearman_p": float(pval),
        "cycle_sd_median_small_H": float(design.loc[small, "Nu_avg_cycle_sd_rel"].median()),
        "cycle_sd_median_large_H": float(design.loc[~small, "Nu_avg_cycle_sd_rel"].median()),
    }


def runtime_table(paths: Paths) -> list[dict[str, Any]]:
    """Measured wall times of the CFD runs by split."""
    try:
        df = load_runs(
            paths,
            ("train", "holdout", "snapshot", "added1", "added2", "check_a", "check_b"),
            converged_only=False,
        )
    except (FileNotFoundError, ValueError):
        return []
    df = df[df["ok"].astype(bool)]
    rows = []
    for split, g in df.groupby("split", sort=False):
        w = g["wall_time"].to_numpy() / 60
        rows.append(
            {
                "split": split,
                "n": len(g),
                "median_min": float(np.median(w)),
                "max_min": float(np.max(w)),
                "total_h": float(np.sum(w) / 60),
            }
        )
    return rows


def _snapshots(cfg: Config, paths: Paths) -> list[dict[str, Any]]:
    sim = make_sim(cfg, paths)
    out = []
    for label, x in zip(cfg.snapshots.labels, cfg.snapshots.designs, strict=True):
        p = sim.snapshot_path(sim.cache_key(tuple(x)))
        if not p.exists():
            continue
        z = np.load(p)
        dm = to_dimensional(*x, cfg.geometry.d, cfg.fluid.nu)
        out.append(
            {
                "label": f"{label} (Re {x[0]:g})",
                "xy": z["xy"],
                "phases": z["phases"],
                "omega": z["omega"],
                "T": z["T"],
                "U0": dm.U0,
                "f": dm.f,
                "T_inf": cfg.fluid.T_inf_C + KELVIN_OFFSET,
                "dT": cfg.fluid.dT_strip,
            }
        )
    return out


def make_figures(cfg: Config, paths: Paths) -> list[Path]:
    plotting.style()
    out, dpi = paths.figures, cfg.plotting.dpi
    made: list[Path] = []
    setup = {
        "half_width_d": cfg.geometry.half_width_d,
        "slot_length_d": cfg.geometry.slot_length_d,
        "strip_width_d": cfg.geometry.strip_width_d,
    }
    made += plotting.fig_schematic(setup, out, dpi)
    if paths.backend == "openfoam":
        snaps = _snapshots(cfg, paths)
        if snaps:
            made += plotting.fig_snapshots(
                snaps, cfg.geometry.d, cfg.plotting.n_snapshot_phases, out, dpi
            )
    if (e0 := _maybe(paths.result("e0", "e0.json"))) is not None:
        made += plotting.fig_verification(e0, to_dict(cfg.targets), cfg.mesh.production, out, dpi)
    if (e1 := _maybe(paths.result("e1", "e1.json"))) is not None:
        made += plotting.fig_surrogates(e1, out, dpi)
    if (e2 := _maybe(paths.result("e2", "e2.json"))) is not None:
        mp = paths.result("e2", "pod_modes.npz")
        modes = dict(np.load(mp)) if mp.exists() else None
        made += plotting.fig_interpret(
            e2, modes, cfg.geometry.d, cfg.flow_pod.n_modes_plot, out, dpi
        )
    if (e3 := _maybe(paths.result("e3", "e3.json"))) is not None:
        made += plotting.fig_generalization(e3, out, dpi)
    if (e4 := _maybe(paths.result("e4", "e4.json"))) is not None:
        made += plotting.fig_pareto(e4, out, dpi)
    if (e5 := _maybe(paths.result("e5", "e5.json"))) is not None:
        made += plotting.fig_sensitivity(e5, out, dpi)
    if (v2 := _maybe(paths.result("v2", "v2.json"))) is not None:
        n_slot = {k: v.n_slot for k, v in cfg.mesh.levels.items()}
        made += plotting.fig_v2_mesh(
            v2["mesh"], n_slot, out, dpi, cfg.v2.mesh_study.richardson_min_order
        )
        made += plotting.fig_v2_bias(v2["bias"], out, dpi)
        made += plotting.fig_v2_equilibrium(v2["equilibrium"], out, dpi)
        maps = dict(np.load(paths.result("v2", "pareto_maps.npz")))
        Xg = from_z(grid(cfg), cfg.log_mask)
        made += plotting.fig_v2_hetero(v2["hetero_noise"], Xg, maps, out, dpi)
    return made


def _env() -> jinja2.Environment:
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(
            str(Path(__file__).resolve().parents[2] / "docs" / "templates")
        ),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )

    def fmt(spec: str):
        return lambda v: "n/a" if v is None or not math.isfinite(v) else format(v, spec)

    env.filters["f0"] = fmt(".0f")
    env.filters["f1"] = fmt(".1f")
    env.filters["f2"] = fmt(".2f")
    env.filters["f3"] = fmt(".3f")
    env.filters["g"] = fmt("g")
    env.filters["g3"] = fmt(".3g")
    env.filters["g4"] = fmt(".4g")
    env.filters["pct"] = lambda v: _pct(v, 0)
    env.filters["pct1"] = lambda v: _pct(v, 1)
    env.filters["pct2"] = lambda v: _pct(v, 2)
    env.filters["sci"] = fmt(".1e")
    return env


def render_docs(repo: Path, s: dict[str, Any]) -> dict[str, str]:
    """Rendered text of each generated document (path relative to the repo)."""
    env = _env()
    tdir = repo / "docs" / "templates"
    out = {}
    for rel, tpl in TEMPLATES.items():
        if (tdir / tpl).exists():
            out[rel] = env.get_template(tpl).render(s=_none_to_nan(s))
    return out


def _none_to_nan(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _none_to_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_none_to_nan(v) for v in obj]
    if obj is None:
        return float("nan")
    return obj


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    s = build_summary(cfg, paths)
    s["runtime_table"] = runtime_table(paths)
    s["regimes"] = regime_stats(paths)
    if paths.backend == "openfoam":
        s["v2"] = v2_block(cfg, paths)
    made = make_figures(cfg, paths)
    s["figures"] = sorted(p.name for p in made)
    summary_path = paths.results / (
        "summary.json" if paths.backend == "openfoam" else f"summary_{paths.backend}.json"
    )
    write_json(summary_path, s)
    if paths.backend == "openfoam":
        for rel, text in render_docs(paths.repo, read_json(summary_path)).items():
            (paths.repo / rel).write_text(text)
    return s


# Result-like numbers typed into a template outside a placeholder: decimals,
# percentages, and numbers followed by a unit.
NUM_RE = re.compile(r"(?<![\w.^])\d+\.\d+|(?<![\w.^])\d+(?:\.\d+)?\s*(?:%|K\b|min\b|h\b)")


# Fixed method constants that may be typed in the templates: interval and
# energy levels, the probability threshold for the likely part of a front, the
# near-wall band of the POD region split, and the reference channel value.
ALLOWED_NUMBERS = {"90%", "95%", "99%", "0.5", "1.5", "7.54"}


def check_docs(paths: Paths) -> list[str]:
    """Problems found; empty if the generated documents match results/summary.json."""
    problems = []
    sp = paths.results / "summary.json"
    if not sp.exists():
        return ["results/summary.json does not exist; run `make report` first"]
    s = read_json(sp)
    for rel, text in render_docs(paths.repo, s).items():
        p = paths.repo / rel
        if not p.exists():
            problems.append(f"{rel} is missing")
        elif p.read_text() != text:
            problems.append(f"{rel} differs from its rendering with results/summary.json")
    tdir = paths.repo / "docs" / "templates"
    for tpl in TEMPLATES.values():
        tp = tdir / tpl
        if not tp.exists():
            continue
        body = tp.read_text().split("## References")[0]
        stripped = re.sub(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", " ", body, flags=re.S)
        stripped = re.sub(r"\]\([^)]*\)", "]", stripped)  # link targets
        stripped = re.sub(r"`[^`]*`", " ", stripped)  # code spans
        for line in stripped.splitlines():
            for m in NUM_RE.finditer(line):
                if m.group().strip() in ALLOWED_NUMBERS:
                    continue
                problems.append(
                    f"{tpl}: number '{m.group()}' typed outside a placeholder: {line.strip()[:90]}"
                )
    return problems


# ---------------------------------------------------------------- v2 summary
V2_NAMES = {"Nu_avg": "Nu_avg", "Nu_0": "Nu_0", "P_star": "P*"}


def _pm(rel: float | None, se: float | None) -> str:
    if rel is None or se is None or not math.isfinite(rel):
        return "n/a"
    return f"{100 * abs(rel):.2f}% +- {100 * se:.2f}%"


def v2_block(cfg: Config, paths: Paths) -> dict[str, Any] | None:
    """v1 gates with their v2 values, the new v2 checks, and the v2 numbers used
    in the README (from results/v2/v2.json and results/v1/summary.json)."""
    v2 = _maybe(paths.result("v2", "v2.json"))
    v1s = _maybe(paths.results / "v1" / "summary.json")
    if v2 is None or v1s is None:
        return None
    t = cfg.targets
    limits = {"Nu_avg": t.mesh_nu_avg_rel, "Nu_0": t.mesh_nu0_rel, "P_star": t.mesh_p_rel}
    mesh = {p["label"]: p for p in v2["mesh"]["points"]}
    lv = cfg.v2.mesh_study.levels
    cm_key = f"{lv[0]}_vs_{lv[1]}"
    eq = v2["equilibrium"]
    variants = v2["variants"]
    corrected = variants.get("equilibrium_corrected")
    rows = []
    for g in v1s["gates"]:
        name = g["name"]
        v2_val, basis, status = "not rerun", "unchanged", g["status"]
        for label, prefix in (
            (cfg.v2.mesh_study.labels[0], "mid point: mesh"),
            (cfg.v2.mesh_study.labels[1], "periodic point, post hoc: mesh"),
        ):
            if name.startswith(prefix):
                y = next(k for k, nm in V2_NAMES.items() if name.endswith(", " + nm))
                pair = mesh.get(label, {}).get("pairs", {}).get(cm_key)
                if pair:
                    v2_val = _pm(pair[y]["rel"], pair[y]["se"])
                    basis = "45-cycle windows, +- 1 standard error"
                    status = "pass" if abs(pair[y]["rel"]) < limits[y] else "FAIL"
                else:
                    v2_val, basis, status = "pending", "not run (budget)", "n/a"
        if name.startswith("strip heat in vs open-boundary heat out"):
            corner_rows = _corner_rows(cfg, eq)
            if corner_rows:
                worst = max(r["imbalance_end"] for r in corner_rows)
                v2_val = _pct(worst, 2)
                basis = f"after continuation, worst of {len(corner_rows)} E0 runs"
                status = "pass" if worst < t.energy_rel else "FAIL"
        if name.startswith("corners: usable") and _corner_rows(cfg, eq):
            cr = _corner_rows(cfg, eq)
            n_ok = sum(abs(r["trend_end"]) < cfg.periodic.tolerance for r in cr)
            v2_val, basis = f"{n_ok} of {len(cr)}", "trend test on the final 15-cycle window"
            status = "pass" if n_ok == len(cr) else "FAIL"
        if name.startswith("corners: Nu_avg increases with Re") and _corner_rows(cfg, eq):
            n_up, n_pairs = _re_monotone(cfg, _corner_rows(cfg, eq))
            if n_pairs:
                v2_val, basis = f"{n_up} of {n_pairs}", "equilibrated values"
                status = "pass" if n_up == n_pairs else "FAIL"
        if corrected is not None and g["id"] in ("E1", "E4"):
            v2_val, status = _v2_e1e4(name, corrected, t)
            basis = "equilibration-corrected targets"
        rows.append(
            {
                "id": g["id"],
                "name": name,
                "target": g["target"],
                "v1": g["value"],
                "v1_status": g["status"],
                "v2": v2_val,
                "v2_status": status,
                "basis": basis,
            }
        )
    return {
        "gates": rows,
        "new_checks": _v2_new_checks(cfg, v2),
        "settings": _v2_settings(cfg),
        "cfd": _v2_cfd(paths),
        "mesh": v2["mesh"],
        "bias": {k: v for k, v in v2["bias"].items() if k != "rows"}
        | {"re_exponent_shift": _re_shift(v2["bias"]["tests"])},
        "bias_rows": v2["bias"]["rows"],
        "equilibrium": {k: v for k, v in eq.items() if k != "rows"},
        "equilibrium_rows": [{k: v for k, v in r.items() if k != "trace"} for r in eq["rows"]],
        "variants": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("fronts",)}
            | {"fronts": {f: _front_brief(v["fronts"][f]) for f in ("a", "b")}}
            | {"H_d_optimum": v["fronts"]["H_d_optimum"]}
            for k, v in variants.items()
        },
        "prob_change": v2["prob_change"],
        "hetero_noise": {k: v for k, v in v2["hetero_noise"].items() if k in V2_NAMES},
    }


def _front_brief(f: dict[str, Any]) -> dict[str, Any]:
    return {k: f[k] for k in ("n_front", "n_likely", "likely_H_d_median", "likely_L0_d_median")}


def _corner_rows(cfg: Config, eq: dict[str, Any]) -> list[dict[str, Any]]:
    from sjc.experiments.v2_cfd import corner_points

    pts = corner_points(cfg)
    out = []
    for r in eq["rows"]:
        if r.get("available") and any(np.allclose(r["x"], p, rtol=1e-9) for p in pts):
            out.append(r)
    return out


def _re_monotone(cfg: Config, rows: list[dict[str, Any]]) -> tuple[int, int]:
    v = cfg.verification
    lo, hi = min(v.corner_re), max(v.corner_re)
    n_up = n = 0
    for s in v.corner_l0:
        for h in v.corner_h:
            a = next((r for r in rows if np.allclose(r["x"], (lo, s, h), rtol=1e-9)), None)
            b = next((r for r in rows if np.allclose(r["x"], (hi, s, h), rtol=1e-9)), None)
            if a and b:
                n += 1
                n_up += b["Nu_avg"]["end"] > a["Nu_avg"]["end"]
    return n_up, n


def _v2_e1e4(name: str, var: dict[str, Any], t: Any) -> tuple[str, str]:
    sc = var["scalars"]
    for y, nm in V2_NAMES.items():
        if name == f"holdout R2 {nm}":
            v = sc[y]["r2"]
            return f"{v:.3f}", "pass" if v >= t.holdout_r2 else "FAIL"
        if name.startswith(f"90% coverage {nm} "):
            v = sc[y]["coverage"]
            lo, hi = t.coverage_range
            return _pct(v, 0), "pass" if lo <= v <= hi else "FAIL"
    if name.startswith("Nu(x) median"):
        v = var["field_rel_l2_median"]
        return _pct(v, 2), "pass" if v <= t.field_rel_l2_median else "FAIL"
    for k in ("a", "b"):
        if name.startswith(f"front ({k})"):
            c = var["checks"][k]
            return f"{c['n_ok']} of {c['n']}", "pass" if c["n_ok"] == c["n"] else "FAIL"
    return "n/a", "n/a"


def _v2_settings(cfg: Config) -> dict[str, Any]:
    v = cfg.v2
    return {
        "budget_h": v.cfd_budget_h,
        "z_resolved": v.z_resolved,
        "mesh_window": v.mesh_study.window,
        "mesh_batch": v.mesh_study.batch,
        "mesh_n_cycles": v.mesh_study.n_cycles,
        "mesh_max_cycles": v.mesh_study.n_cycles
        + v.mesh_study.max_extends * v.mesh_study.extend_cycles,
        "window_drift_max": v.mesh_study.window_drift_max,
        "richardson_min_order": v.mesh_study.richardson_min_order,
        "refinement_ratio": v.mesh_study.refinement_ratio,
        "n_sobol": v.bias.n_sobol,
        "p_value": v.bias.p_value,
        "eq_window": v.equilibrium.window,
        "eq_batch": v.equilibrium.batch,
        "q_balance_rel": v.equilibrium.q_balance_rel,
        "storage_rel": v.equilibrium.storage_rel,
        "max_cycles": v.equilibrium.max_cycles,
        "drift_material": v.equilibrium.drift_material,
        "closure_rel": v.equilibrium.closure_rel,
    }


def _v2_cfd(paths: Paths) -> dict[str, Any]:
    """CFD wall time used against the budget, and the jobs that did not finish."""
    d = paths.processed / "v2"
    m = read_json(d / "cfd_manifest.json")
    b = read_json(d / "cfd_budget.json")
    end = b.get("end", (d / "cfd_manifest.json").stat().st_mtime)
    # not capped: a solver call started before the deadline finishes after it
    used_h = (end - b["start"]) / 3600.0
    by_status: dict[str, int] = {}
    for r in m.values():
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    unfinished = [
        {
            "section": r["section"],
            "label": r["label"],
            "x": r["x"],
            "mesh": r["mesh"],
            "status": r["status"],
            "n_cycles": r.get("n_cycles"),
        }
        for r in m.values()
        if r["status"] != "done" or r.get("budget_stop")
    ]
    return {
        "used_h": used_h,
        "budget_h": b["hours"],
        "closed": "end" in b,
        "job_hours": sum(r.get("wall_s", 0.0) for r in m.values()) / 3600.0,
        "n_jobs": len(m),
        "by_status": by_status,
        "unfinished": unfinished,
    }


def _v2_new_checks(cfg: Config, v2: dict[str, Any]) -> list[dict[str, Any]]:
    """New v2 checks (they do not replace any v1 gate)."""
    v = cfg.v2
    out = []
    eq = v2["equilibrium"]
    ok = [r for r in eq["rows"] if r.get("available")]
    if ok:
        worst = max(r["closure_end"] for r in ok)
        out.append(
            {
                "name": f"heat budget with stored heat, abs(in - out - stored) / in "
                f"(worst of {len(ok)} continued runs)",
                "target": f"< {_pct(v.equilibrium.closure_rel, 0)}",
                "value": _pct(worst, 2),
                "status": "pass" if worst < v.equilibrium.closure_rel else "FAIL",
            }
        )
        n_eq = eq["n_equilibrated"]
        out.append(
            {
                "name": f"thermal equilibrium reached within {v.equilibrium.max_cycles} cycles",
                "target": f"all {len(ok)}",
                "value": f"{n_eq} of {len(ok)}",
                "status": "pass" if n_eq == len(ok) else "FAIL",
            }
        )
        out.append(
            {
                "name": "Nu_avg drift from the v1 value (largest of the continued runs)",
                "target": f"material if > {_pct(v.equilibrium.drift_material, 0)}",
                "value": _pct(eq["max_abs_drift"]["Nu_avg"], 1),
                "status": "material" if eq["material"] else "not material",
            }
        )
    levels = [lv for p in v2["mesh"]["points"] for lv in p["levels"].values() if lv is not None]
    if levels:
        n_ok = sum(bool(lv["drift_ok"]) for lv in levels)
        out.append(
            {
                "name": f"mesh-study windows pass the drift test "
                f"(< {_pct(v.mesh_study.window_drift_max, 0)} over {v.mesh_study.window} cycles)",
                "target": f"all {len(levels)}",
                "value": f"{n_ok} of {len(levels)}",
                "status": "pass" if n_ok == len(levels) else "FAIL",
            }
        )
    lv = v.mesh_study.levels
    for p in v2["mesh"]["points"]:
        for a, b in pairwise(lv):
            pair = p["pairs"].get(f"{a}_vs_{b}")
            if not pair:
                continue
            zs = ", ".join(f"{V2_NAMES[y]} {pair[y]['z']:.1f}" for y in V2_NAMES)
            res = [V2_NAMES[y] for y in V2_NAMES if pair[y]["resolved"]]
            out.append(
                {
                    "name": f"{p['label']}: {a} vs {b} difference resolved "
                    f"(abs(difference) > {v.z_resolved:g} s.e.)",
                    "target": "reported",
                    "value": f"z: {zs}",
                    "status": ", ".join(res) + " resolved" if res else "none resolved",
                }
            )
    bt = v2["bias"]["tests"]
    if bt:
        ps = ", ".join(
            f"{V2_NAMES[y]} {bt[y]['p_mean']:.3f} / {bt[y]['p_regression']:.3f}" for y in V2_NAMES
        )
        sysm = [V2_NAMES[y] for y in V2_NAMES if bt[y]["systematic"]]
        out.append(
            {
                "name": f"coarse-to-medium bias systematic over the box "
                f"({bt['Nu_avg']['n']} paired runs; p of mean / of linear trend)",
                "target": f"p < {v.bias.p_value:g}",
                "value": ps,
                "status": ", ".join(sysm) + " systematic" if sysm else "not systematic",
            }
        )
    return out


def _re_shift(tests: dict[str, Any]) -> dict[str, float] | None:
    """Change of the power-law Re exponent of Nu_avg implied by the linear trend
    of ln(medium / coarse) in z1 = log10 Re: slope / ln 10, with its s.e."""
    t = tests.get("Nu_avg")
    if not t:
        return None
    return {"value": t["coef"][1] / math.log(10.0), "se": t["coef_se"][1] / math.log(10.0)}
