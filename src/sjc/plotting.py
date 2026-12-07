"""Figures. One style, a colour-blind-safe categorical palette, PNG (200 dpi) and PDF.

Style and palette follow the author's ``pcm-heatsink-surrogate`` project. Every
figure carries a footer stating where its data come from. Figure functions take
plain data (the experiment JSON files) and write ``<name>.png`` and ``<name>.pdf``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.tri import Triangulation

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cc2"
CATEGORICAL = (BLUE, ORANGE, AQUA, YELLOW, PURPLE)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
WALL, HOT, OPEN = "#a9aeb6", "#d1495b", "#2a78d6"
NOTE = "Simulation data: OpenFOAM 12, 2D laminar synthetic jet, passive-scalar temperature."
OUT_NAMES = {"Nu_avg": "Nu_avg", "Nu_0": "Nu_0", "P_star": "P*"}


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(
    fig: plt.Figure, out: Path, name: str, dpi: int, note: str = NOTE, footer_y: float = -0.02
) -> list[Path]:
    """Add the provenance footer and write ``name``.png and ``name``.pdf into ``out``."""
    if note:
        fig.text(0.01, footer_y, note, fontsize=7, color=MUTED, ha="left", va="top")
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=dpi, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(paths[1], bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return paths


# ---------------------------------------------------------------- Figure 1


def fig_schematic(setup: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    """Domain, boundary conditions and the dimensionless inputs (to scale for H/d = 7)."""
    W, Ls, w, H = setup["half_width_d"], setup["slot_length_d"], setup["strip_width_d"], 7.0
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    ax.grid(False)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-W, 0), 2 * W, H, fc="#f4f6f8", ec="none"))
    ax.add_patch(Rectangle((-0.5, -Ls), 1, Ls, fc="#f4f6f8", ec="none"))
    lw = 2.2
    ax.plot([-W, -0.5, -0.5], [0, 0, -Ls], color=WALL, lw=lw)
    ax.plot([W, 0.5, 0.5], [0, 0, -Ls], color=WALL, lw=lw)
    ax.plot([-W, W], [H, H], color=WALL, lw=lw)
    ax.plot([-w / 2, w / 2], [H, H], color=HOT, lw=4)
    ax.plot([-W, -W], [0, H], color=OPEN, lw=lw, ls="--")
    ax.plot([W, W], [0, H], color=OPEN, lw=lw, ls="--")
    ax.plot([-0.5, 0.5], [-Ls, -Ls], color=ORANGE, lw=3)
    for xx in (-0.25, 0.0, 0.25):
        ax.annotate(
            "",
            (xx, -Ls + 1.6),
            (xx, -Ls + 0.1),
            arrowprops={"arrowstyle": "<->", "color": ORANGE, "lw": 0.9},
        )
    fs = 7.5
    ax.text(
        1.2,
        -Ls + 0.1,
        "inlet: u(t) = U_max sin(2 pi f t), T = T_inf when blowing;\nslot channel 5d long, d wide",
        fontsize=fs,
        color=ORANGE,
        va="bottom",
    )
    ax.text(
        0,
        H + 0.45,
        f"heated strip, T_h = T_inf + 20 K, width w = {w:g}d",
        ha="center",
        fontsize=fs,
        color=HOT,
    )
    ax.text(
        W - 0.5, H + 0.45, "target wall (adiabatic, no slip)", ha="right", fontsize=fs, color=MUTED
    )
    ax.text(
        -W + 0.5,
        -0.75,
        "orifice plate (adiabatic, no slip)",
        ha="left",
        fontsize=fs,
        color=MUTED,
    )
    ax.text(
        -W - 0.5,
        H / 2,
        "open: p0 = 0,\nT = T_inf inflow",
        ha="right",
        va="center",
        fontsize=fs,
        color=OPEN,
    )
    ax.text(
        W + 0.5,
        H / 2,
        "open: p0 = 0,\nT = T_inf inflow",
        ha="left",
        va="center",
        fontsize=fs,
        color=OPEN,
    )
    ax.annotate("", (3.5, 0), (3.5, H), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.8})
    ax.text(3.8, H / 2, "H", va="center", fontsize=8)
    ax.annotate("", (0, -2.2), (W, -2.2), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.8})
    ax.text(W / 2, -2.0, f"{W:g}d from the axis (both sides)", ha="center", va="bottom", fontsize=7)
    ax.text(
        -W,
        -Ls - 0.8,
        "Re = U0 d / nu,   L0/d = U0 / (f d),   H/d,   with U0 = U_max / pi = L0 f "
        "(stroke length per period).   Sr = d / L0,   S = (2 pi f d^2 / nu)^(1/2).",
        fontsize=8,
        va="top",
    )
    ax.set_xlim(-W - 6, W + 6)
    ax.set_ylim(-Ls - 1.6, H + 1.3)
    ax.set_title("Computational domain (2D, full width, drawn for H/d = 7; lengths in d)")
    return save(fig, out, "fig1_schematic", dpi, note="Schematic.")


# ---------------------------------------------------------------- Figure 2


def _tri(xy: np.ndarray, d: float) -> Triangulation:
    """Delaunay triangulation of cell centres (in d), with the triangles that
    bridge the solid region beside the slot channel (y < 0, |x| > 1/2) masked."""
    x, y = xy[:, 0] / d, xy[:, 1] / d
    tri = Triangulation(x, y)
    xc = x[tri.triangles].mean(axis=1)
    yc = y[tri.triangles].mean(axis=1)
    tri.set_mask((yc < 0) & (np.abs(xc) > 0.5))
    return tri


def fig_snapshots(
    snaps: list[dict[str, Any]], d: float, n_phase: int, out: Path, dpi: int
) -> list[Path]:
    """Vorticity and temperature at n_phase phases for each representative run."""
    n_runs = len(snaps)
    fig, axes = plt.subplots(
        2 * n_runs,
        n_phase,
        figsize=(2.5 * n_phase, 1.35 * 2 * n_runs),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for i, s in enumerate(snaps):
        xy, ph = s["xy"], s["phases"]
        tri = _tri(xy, d)
        idx = [int(np.argmin(np.abs(ph - p))) for p in np.arange(n_phase) / n_phase]
        wscale = s["U0"] / d
        gap = xy[:, 1] > 0
        lim = float(np.percentile(np.abs(s["omega"][:, gap]) / wscale, 99))
        cv = ct = None
        for j, k in enumerate(idx):
            ax = axes[2 * i, j]
            om = s["omega"][k] / wscale
            cv = ax.tricontourf(
                tri,
                np.clip(om, -lim, lim),
                levels=np.linspace(-lim, lim, 21),
                cmap="RdBu_r",
                extend="both",
            )
            ax.set_title(f"{s['label']}, phase {ph[k]:.2f}", fontsize=7.5)
            ax2 = axes[2 * i + 1, j]
            th = (s["T"][k] - s["T_inf"]) / s["dT"]
            ct = ax2.tricontourf(
                tri,
                np.clip(th, 0, None),
                levels=np.linspace(0, 0.3, 13),
                cmap="inferno",
                extend="max",
            )
            for a in (ax, ax2):
                a.set_aspect("equal")
                a.grid(False)
        axes[2 * i, 0].set_ylabel("omega d/U0\ny/d", fontsize=7.5)
        axes[2 * i + 1, 0].set_ylabel("(T-T_inf)/dT\ny/d", fontsize=7.5)
        fig.colorbar(cv, ax=axes[2 * i, :].tolist(), shrink=0.9, pad=0.01)
        fig.colorbar(ct, ax=axes[2 * i + 1, :].tolist(), shrink=0.9, pad=0.01)
    for a in axes[-1]:
        a.set_xlabel("x/d")
    fig.suptitle(
        "Phase-resolved vorticity (rows 1, 3, 5) and temperature (rows 2, 4, 6) in one cycle "
        "of the periodic or stationary state; phase 0 is the start of blowing",
        fontsize=9,
    )
    return save(fig, out, "fig2_snapshots", dpi)


# ---------------------------------------------------------------- Figure 3


def _mesh_table(ax: Any, st: dict[str, Any], title: str) -> None:
    ax.axis("off")
    cell = [
        [
            r["mesh"],
            f"Co 0.{r['time'][3:]}",
            f"{r.get('n_cells', 0)}",
            r.get("regime", ""),
            f"{r.get('Nu_avg', np.nan):.3f}",
            f"{r.get('Nu_0', np.nan):.3f}",
            f"{r.get('P_star', np.nan):.3f}",
            f"{r.get('wall_time', np.nan) / 60:.0f}",
        ]
        for r in st["rows"]
    ]
    tb = ax.table(
        cellText=cell,
        colLabels=["mesh", "Co", "cells", "regime", "Nu_avg", "Nu_0", "P*", "min"],
        loc="center",
        cellLoc="center",
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(7)
    tb.scale(1, 1.25)
    ax.set_title(title, fontsize=8.5)


def fig_verification(
    e0: dict[str, Any], targets: dict[str, Any], production: str, out: Path, dpi: int
) -> list[Path]:
    """Channel Nu check, the two mesh and time-step tables, and cycle convergence."""
    fig = plt.figure(figsize=(10.5, 7.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.6], hspace=0.55, wspace=0.25)
    ax = fig.add_subplot(gs[0:2, 0])
    ch = e0.get("channel")
    if ch:
        xs = [s["x"] / ch["stations"][0]["x"] * 10 for s in ch["stations"]]
        band = ch["nu_exact"] * targets["channel_nu_rel"]
        ax.axhspan(
            ch["nu_exact"] - band,
            ch["nu_exact"] + band,
            color=GRID,
            zorder=0,
            label=f"+-{100 * targets['channel_nu_rel']:.0f}% band",
        )
        ax.axhline(ch["nu_exact"], color=INK, lw=1, label=f"exact {ch['nu_exact']:.3f}")
        ax.plot(xs, [s["nu"] for s in ch["stations"]], "o", color=BLUE, ms=7, label="computed")
        ax.set_xlim(5, 20)
        ax.set_ylim(ch["nu_exact"] - 2 * band, ch["nu_exact"] + 2 * band)
        ax.set_xlabel("distance from the inlet, gaps")
        ax.set_ylabel("Nu_Dh")
        ax.legend(fontsize=7)
        ax.set_title("Channel check (isothermal plates)", fontsize=8.5)
    m, mp = e0["mesh"], e0.get("mesh_periodic")
    _mesh_table(
        fig.add_subplot(gs[0, 1]),
        m,
        f"Specified mid point (Re, L0/d, H/d) = {tuple(m['point'])}: aperiodic",
    )
    if mp:
        _mesh_table(
            fig.add_subplot(gs[1, 1]),
            mp,
            f"Periodic point {tuple(mp['point'])} (post hoc); production mesh: {production}",
        )
    ax = fig.add_subplot(gs[2, :])
    for k, r in enumerate(e0["corners"]["rows"]):
        if "cycle_nu" not in r:
            continue
        c = np.asarray(r["cycle_nu"])
        lab = f"Re {r['x'][0]:g}, L0/d {r['x'][1]:g}, H/d {r['x'][2]:g}"
        ax.plot(np.arange(1, len(c) + 1), c, color=plt.cm.viridis(k / 9), lw=1.2, label=lab)
    ax.set_xlabel("cycle")
    ax.set_ylabel("cycle-mean strip Nu")
    ax.set_yscale("log")
    _plain_log(ax)
    ax.set_title("Cycle history of the strip Nusselt number (corners and centre)")
    ax.legend(ncol=3, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    return save(fig, out, "fig3_verification", dpi, footer_y=-0.06)


def _plain_log(ax: Any, axis: str = "y") -> None:
    """Log axis with plain decimal tick labels."""
    from matplotlib.ticker import FuncFormatter, LogLocator

    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(FuncFormatter(lambda v, _: ""))


# ---------------------------------------------------------------- Figure 4


def fig_surrogates(e1: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    """Holdout parity for the scalar GPs and Nu(x) for three holdout runs."""
    fig = plt.figure(figsize=(10.5, 6.4))
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.32)
    for i, y in enumerate(("Nu_avg", "Nu_0", "P_star")):
        s = e1["scalars"][y]
        ax = fig.add_subplot(gs[0, i])
        yt, yp = np.array(s["y"]), np.array(s["pred"])
        lo, hi = np.array(s["lo"]), np.array(s["hi"])
        ax.errorbar(
            yt, yp, yerr=[yp - lo, hi - yp], fmt="o", ms=4, color=BLUE, ecolor=GRID, elinewidth=2
        )
        lim = [min(yt.min(), lo.min()) * 0.95, max(yt.max(), hi.max()) * 1.05]
        ax.plot(lim, lim, color=MUTED, lw=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(f"CFD {OUT_NAMES[y]}")
        ax.set_ylabel(f"GP {OUT_NAMES[y]}")
        ax.set_title(f"{OUT_NAMES[y]}: R2 = {s['r2']:.3f}, 90% cov. {100 * s['coverage']:.0f}%")
    f = e1["field"]
    g = np.array(f["grid"])
    err = np.array(f["rel_l2"])
    picks = [int(np.argmin(err)), int(np.argsort(err)[len(err) // 2]), int(np.argmax(err))]
    names = ["best", "median", "worst"]
    for j, (k, nm) in enumerate(zip(picks, names, strict=True)):
        ax = fig.add_subplot(gs[1, j])
        mu, sd = np.array(f["test_pred"][k]), np.array(f["test_sd"][k])
        ax.fill_between(g, mu - 1.645 * sd, mu + 1.645 * sd, color=GRID, label="GP 90%")
        ax.plot(g, mu, color=BLUE, label="POD-GP mean")
        ax.plot(g, f["test_true"][k], color=INK, lw=1, ls="--", label="CFD")
        x = e1["holdout_x"][k]
        ax.set_title(
            f"{nm}: Re {x[0]:.0f}, L0/d {x[1]:.1f}, H/d {x[2]:.1f}; err {100 * err[k]:.1f}%",
            fontsize=8,
        )
        ax.set_xlabel("x/d")
        if j == 0:
            ax.set_ylabel("Nu(x)")
            ax.legend(fontsize=7)
    fig.suptitle(
        f"Holdout validation ({e1['n_test']} runs; trained on {e1['n_train']}); "
        f"Nu(x) surrogate with {f['n_modes']} POD modes",
        fontsize=9,
    )
    return save(fig, out, "fig4_surrogates", dpi)


# ---------------------------------------------------------------- Figure 5


def fig_interpret(
    e2: dict[str, Any],
    modes: dict[str, np.ndarray] | None,
    d: float,
    n_modes: int,
    out: Path,
    dpi: int,
) -> list[Path]:
    """POD energy, the first mode shapes of the mid-Re run, Nu(x) PCA and the power law."""
    fig = plt.figure(figsize=(10.5, 7.6))
    gs = fig.add_gridspec(3, n_modes, height_ratios=[1, 0.8, 1], hspace=0.6, wspace=0.3)
    runs = e2["flow_pod"]["runs"]
    ax = fig.add_subplot(gs[0, : n_modes // 2])
    for i, r in enumerate(runs):
        c = np.array(r["cumulative"])
        ax.plot(
            np.arange(1, len(c) + 1),
            c,
            "o-",
            ms=3,
            color=CATEGORICAL[i],
            label=f"{r['label']} (Re {r['x'][0]:g})",
        )
    for e in (0.9, 0.99):
        ax.axhline(e, color=MUTED, lw=0.7, ls=":")
    ax.set_xlabel("number of modes")
    ax.set_ylabel("cumulative energy fraction")
    ax.set_title("Flow POD: phase-resolved velocity, 32 snapshots")
    ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[0, n_modes // 2 :])
    pl = e2["powerlaw"]
    names = ["Re", "L0_d", "H_d"]
    vals = [pl["exponents"][n] for n in names]
    cis = np.array([pl["ci"][n] for n in names])
    ax.errorbar(
        range(3),
        vals,
        yerr=[np.array(vals) - cis[:, 0], cis[:, 1] - np.array(vals)],
        fmt="o",
        color=BLUE,
        capsize=4,
    )
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.axhline(pl["re_reference"], xmin=0.02, xmax=0.3, color=ORANGE, lw=1, ls="--")
    ax.text(
        0.15, pl["re_reference"], " laminar stagnation 0.5", color=ORANGE, fontsize=7, va="bottom"
    )
    ax.set_xticks(range(3), ["a (Re)", "b (L0/d)", "c (H/d)"])
    ax.set_title(
        f"Power law Nu_avg = C Re^a (L0/d)^b (H/d)^c, 95% CI; holdout R2 {pl['holdout_r2']:.3f}",
        fontsize=8.5,
    )
    if modes is not None and runs:
        mid = 1 if len(runs) > 1 else 0
        xy = modes[f"xy_{mid}"]
        tri = _tri(xy, d)
        ef = runs[mid]["energy_fraction"]
        for k in range(min(n_modes, modes[f"modes_{mid}"].shape[0])):
            ax = fig.add_subplot(gs[1, k])
            m = modes[f"modes_{mid}"][k]
            mag = np.hypot(m[:, 0], m[:, 1])
            vm = float(np.max(np.abs(m[:, 1])))
            ax.tricontourf(tri, m[:, 1], levels=np.linspace(-vm, vm, 21), cmap="RdBu_r")
            sel = np.linspace(0, len(xy) - 1, 400).astype(int)
            ax.quiver(
                xy[sel, 0] / d,
                xy[sel, 1] / d,
                m[sel, 0] / mag.max(),
                m[sel, 1] / mag.max(),
                scale=18,
                width=0.004,
                color=INK,
            )
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_title(f"mode {k + 1} ({100 * ef[k]:.1f}%), {runs[mid]['label']}", fontsize=8)
            ax.set_xlabel("x/d")
            if k == 0:
                ax.set_ylabel("y/d")
    if "field_pca" in e2:
        ax = fig.add_subplot(gs[2, : n_modes // 2])
        vf = np.array(e2["field_pca"]["variance_fraction"])
        ax.bar(np.arange(1, min(len(vf), 10) + 1), vf[:10], color=AQUA)
        ax.set_xlabel("Nu(x) PCA mode")
        ax.set_ylabel("variance fraction")
        ax.set_title(
            f"Nu(x) profiles: {e2['field_pca']['n_modes']} modes keep "
            f"{100 * e2['field_pca']['retained']:.2f}% of the variance",
            fontsize=8.5,
        )
    if "field_modes" in e2:
        ax = fig.add_subplot(gs[2, n_modes // 2 :])
        g = np.array(e2["field_modes"]["grid"])
        for k, m in enumerate(e2["field_modes"]["modes"][:3]):
            ax.plot(g, m, color=CATEGORICAL[k], label=f"mode {k + 1}")
        ax.set_xlabel("x/d")
        ax.set_title("Nu(x) PCA mode shapes", fontsize=8.5)
        ax.legend(fontsize=7)
    fig.suptitle(
        "Mode shapes: colour is the axial (y) velocity component, arrows the in-plane direction",
        fontsize=8.5,
    )
    return save(fig, out, "fig5_interpretation", dpi)


# ---------------------------------------------------------------- Figure 6


def fig_generalization(e3: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    """Extrapolation error and coverage for the GP and the power law."""
    sp = e3["splits"]
    fig, axes = plt.subplots(1, 1 + len(sp), figsize=(10.5, 3.6))
    ax = axes[0]
    x = np.arange(len(sp))
    ax.bar(x - 0.18, [s["gp_rmse"] for s in sp], 0.36, color=BLUE, label="GP")
    ax.bar(x + 0.18, [s["pl_rmse"] for s in sp], 0.36, color=ORANGE, label="power law")
    for i, s in enumerate(sp):
        ax.text(
            i - 0.18,
            s["gp_rmse"],
            f"cov {100 * s['gp_coverage']:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_xticks(x, [f"{s['param']} > {s['threshold']:g}" for s in sp])
    ax.set_ylabel("RMSE of Nu_avg on the held-out region")
    ax.set_title("Extrapolation error (GP 90% coverage)")
    ax.legend()
    for ax, s in zip(axes[1:], sp, strict=True):
        y = np.array(s["test_y"])
        gp, lo, hi = np.array(s["gp_pred"]), np.array(s["gp_lo"]), np.array(s["gp_hi"])
        ax.errorbar(
            y,
            gp,
            yerr=[gp - lo, hi - gp],
            fmt="o",
            ms=4,
            color=BLUE,
            ecolor=GRID,
            elinewidth=2,
            label="GP, 90%",
        )
        ax.plot(y, s["pl_pred"], "s", ms=4, color=ORANGE, label="power law")
        lim = [min(y.min(), lo.min()) * 0.95, max(y.max(), hi.max()) * 1.05]
        ax.plot(lim, lim, color=MUTED, lw=0.8)
        ax.set_xlabel("CFD Nu_avg")
        ax.set_ylabel("predicted Nu_avg")
        ax.set_title(
            f"train {s['param']} <= {s['threshold']:g} ({s['n_train']}), test > ({s['n_test']})",
            fontsize=8.5,
        )
        ax.legend(fontsize=7)
    fig.tight_layout()
    return save(fig, out, "fig6_generalization", dpi)


# ---------------------------------------------------------------- Figure 7


def fig_pareto(e4: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    """Pareto fronts with the probability-of-optimality band and the CFD checks."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    for ax, kind, xlab in zip(
        axes,
        ("a", "b"),
        ("P* = P_hyd / (rho U0^3 d)", "Pi = P* Re^3 = P_hyd d / (rho nu^3)"),
        strict=True,
    ):
        f = e4[kind]
        bx = np.array(f["band_x"])
        scale = (lambda X: np.ones(len(X))) if kind == "a" else (lambda X: X[:, 0] ** 3)
        if len(bx):
            sc = ax.scatter(
                np.array(f["band_p"]) * scale(bx),
                f["band_nu"],
                c=f["band_prob"],
                cmap="viridis",
                vmin=0,
                vmax=1,
                s=9,
                alpha=0.8,
            )
            fig.colorbar(sc, ax=ax, label="P(Pareto-optimal)", shrink=0.85)
        fx = np.array(f["front_x"])
        order = np.argsort(np.array(f["front_p"]) * scale(fx))
        ax.plot(
            (np.array(f["front_p"]) * scale(fx))[order],
            np.array(f["front_nu"])[order],
            color=INK,
            lw=1.2,
            label="GP-mean front",
        )
        for r in f["check"]["rows"]:
            x = np.array([r["x"]])
            s = scale(x)[0]
            gp_p = r["P_star_gp"] * s
            ax.errorbar(
                gp_p,
                r["Nu_avg_gp"],
                xerr=[[gp_p - r["P_star_lo"] * s], [r["P_star_hi"] * s - gp_p]],
                yerr=[[r["Nu_avg_gp"] - r["Nu_avg_lo"]], [r["Nu_avg_hi"] - r["Nu_avg_gp"]]],
                fmt="none",
                ecolor=MUTED,
                lw=1,
            )
            if r.get("Nu_avg_cfd") is not None:
                ax.plot(
                    r["P_star_cfd"] * s,
                    r["Nu_avg_cfd"],
                    "D",
                    ms=6,
                    mfc=ORANGE if r["ok"] else "white",
                    mec=ORANGE,
                )
            ax.annotate(
                f"Re {r['x'][0]:.0f}\nL0/d {r['x'][1]:.1f}\nH/d {r['x'][2]:.1f}",
                (gp_p, r["Nu_avg_gp"]),
                (6, -4),
                textcoords="offset points",
                fontsize=6.5,
            )
        ax.plot([], [], "D", mfc=ORANGE, mec=ORANGE, label="CFD check (within gate)")
        ax.plot([], [], "D", mfc="white", mec=ORANGE, label="CFD check (outside gate)")
        ax.set_xscale("log")
        if kind == "a":
            _plain_log(ax, "x")
        ax.set_xlabel(xlab)
        ax.set_ylabel("Nu_avg")
        title = (
            "(a) specified: Nu_avg against P*"
            if kind == "a"
            else ("(b) Nu_avg against dimensional power (fixed fluid and d)")
        )
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return save(fig, out, "fig7_pareto", dpi)


# ---------------------------------------------------------------- Figure 8


def fig_sensitivity(e5: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), sharey=True)
    for ax, y in zip(axes, ("Nu_avg", "P_star"), strict=True):
        s = e5[y]
        x = np.arange(len(s["names"]))
        ax.bar(x - 0.18, s["S1"], 0.36, yerr=s["S1_conf"], color=BLUE, label="S1", capsize=3)
        ax.bar(x + 0.18, s["ST"], 0.36, yerr=s["ST_conf"], color=ORANGE, label="ST", capsize=3)
        ax.set_xticks(x, s["names"])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Sobol indices of {OUT_NAMES[y]} (GP mean)")
        ax.legend()
    fig.tight_layout()
    return save(fig, out, "fig8_sensitivity", dpi)


# ---------------------------------------------------------------- v2 figures

V2_NOTE = NOTE + " v2 pass (docs/DECISIONS.md, v2 plan)."


def fig_v2_mesh(
    mesh: dict[str, Any], n_slot: dict[str, int], out: Path, dpi: int, min_order: float
) -> list[Path]:
    """Three-mesh study: 45-cycle window means with 2 batch-means standard errors,
    the v1-protocol values, and the Richardson extrapolation where applicable
    with an observed order of at least ``min_order``."""
    pts = mesh["points"]
    fig, axes = plt.subplots(3, len(pts), figsize=(3.4 * len(pts), 7.4), squeeze=False)
    for j, p in enumerate(pts):
        for i, y in enumerate(("Nu_avg", "Nu_0", "P_star")):
            ax = axes[i, j]
            xs, ms, es, v1 = [], [], [], []
            for level in mesh["levels"]:
                st = p["levels"].get(level)
                if st is None:
                    continue
                xs.append(n_slot[level])
                ms.append(st[y]["mean"])
                es.append(2 * st[y]["se"])
                v1.append(st.get("v1_protocol", {}).get(y, np.nan))
            if xs:
                ax.errorbar(
                    xs, ms, yerr=es, fmt="o-", color=BLUE, capsize=3, label="45-cycle window, 2 se"
                )
                ax.plot(xs, v1, "s", mfc="white", mec=MUTED, label="v1 protocol (15 or 5 cycles)")
            rr = p["richardson"].get(y)
            if rr and rr["applicable"] and rr["order"] >= min_order:
                ax.axhline(
                    rr["extrapolated"],
                    color=ORANGE,
                    ls="--",
                    lw=1,
                    label="Richardson extrapolation",
                )
            ax.set_xticks(list(n_slot.values()))
            if i == 0:
                ax.set_title(
                    f"{p['label']}\nRe {p['x'][0]:.0f}, L0/d {p['x'][1]:.1f}, H/d {p['x'][2]:.1f}",
                    fontsize=8.5,
                )
            if j == 0:
                ax.set_ylabel(OUT_NAMES[y])
            if i == 2:
                ax.set_xlabel("cells across the slot")
    labelled: dict[str, Any] = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            labelled.setdefault(lab, h)
    fig.legend(
        labelled.values(),
        labelled.keys(),
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save(fig, out, "fig9_v2_mesh", dpi, V2_NOTE)


def fig_v2_bias(bias: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    """Medium against coarse mesh at the bias points, against each input."""
    rows = [r for r in bias["rows"] if r["available"]]
    fig, axes = plt.subplots(3, 3, figsize=(10.0, 7.4), squeeze=False)
    if rows:
        X = np.array([r["x"] for r in rows])
        chk = np.array([r["check_point"] for r in rows])
        cols = [np.log10(X[:, 0]), X[:, 1], X[:, 2]]
        for i, y in enumerate(("Nu_avg", "Nu_0", "P_star")):
            rel = np.array([math_expm1(r[y]["log_ratio"]) for r in rows])
            se = np.array([r[y]["se"] for r in rows])
            for j, (c, lab) in enumerate(zip(cols, ("log10 Re", "L0/d", "H/d"), strict=True)):
                ax = axes[i, j]
                ax.axhline(0, color=MUTED, lw=0.8)
                for m, mk, col, name in (
                    (~chk, "o", BLUE, "Sobol point"),
                    (chk, "D", ORANGE, "E4 check point"),
                ):
                    ax.errorbar(
                        c[m],
                        100 * rel[m],
                        yerr=200 * se[m],
                        fmt=mk,
                        color=col,
                        ms=4,
                        capsize=2,
                        label=name,
                    )
                if i == 2:
                    ax.set_xlabel(lab)
                if j == 0:
                    ax.set_ylabel(f"{OUT_NAMES[y]}: medium / coarse - 1, %")
        axes[0, 0].legend(fontsize=7)
    fig.suptitle(
        "Mesh bias over the box (v1 protocol on both meshes; bars: 2 standard errors)", fontsize=9
    )
    fig.tight_layout()
    return save(fig, out, "fig10_v2_bias", dpi, V2_NOTE)


def math_expm1(v: float) -> float:
    return float(np.expm1(v))


def fig_v2_equilibrium(eq: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    """Heat imbalance against cycles, and the drift of Nu_avg and P* from the v1
    value to the equilibrated value against H/d (colour: Re)."""
    rows = [r for r in eq["rows"] if r["available"]]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9))
    ax = axes[0]
    for r in rows:
        tr = r["trace"]
        ax.plot(tr["cycle"], 100 * np.array(tr["imbalance"]), lw=1, color=BLUE, alpha=0.6)
        ax.plot(r["n_end"], 100 * r["imbalance_end"], "o", ms=3, color=ORANGE)
    ax.axhline(3, color=MUTED, ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("cycle")
    ax.set_ylabel("|in - out| / in over the last 15 cycles, %")
    ax.set_title("Heat budget of the gap")
    if rows:
        X = np.array([r["x"] for r in rows])
        for ax, y in zip(axes[1:], ("Nu_avg", "P_star"), strict=True):
            d = 100 * np.array([r[y]["drift"] for r in rows])
            e = 200 * np.array([r[y]["se"] for r in rows])
            ax.errorbar(X[:, 2], d, yerr=e, fmt="none", ecolor=GRID, lw=1)
            sc = ax.scatter(
                X[:, 2],
                d,
                c=np.log10(X[:, 0]),
                cmap="viridis",
                vmin=2,
                vmax=3,
                s=28,
                marker="o",
                edgecolors=INK,
                linewidths=0.4,
            )
            capped = np.array(
                ["equilibrated" not in r["status"] and "balanced" not in r["status"] for r in rows]
            )
            ax.scatter(
                X[capped, 2],
                d[capped],
                s=70,
                facecolors="none",
                edgecolors=ORANGE,
                label="not equilibrated",
            )
            ax.axhline(0, color=MUTED, lw=0.8)
            ax.set_xlabel("H/d")
            ax.set_ylabel(f"{OUT_NAMES[y]}: equilibrated / v1 - 1, %")
            ax.set_title(f"Drift of {OUT_NAMES[y]} (bars: 2 se)")
        fig.colorbar(sc, ax=axes[2], label="log10 Re")
        axes[1].legend(fontsize=7)
    fig.tight_layout()
    return save(fig, out, "fig11_v2_equilibrium", dpi, V2_NOTE)


def fig_v2_hetero(
    noise: dict[str, Any], Xg: np.ndarray, maps: dict[str, np.ndarray], out: Path, dpi: int
) -> list[Path]:
    """Per-run standard errors with the smoothed noise model, and the likely part
    of front (b) for the homoscedastic and heteroscedastic GPs."""
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9))
    ax = axes[0]
    X = np.array(noise["train_x"])
    for y, col in zip(("Nu_avg", "Nu_0", "P_star"), (BLUE, ORANGE, AQUA), strict=True):
        ax.scatter(
            X[:, 2],
            100 * np.array(noise[y]["train_se_rel"]),
            s=12,
            color=col,
            label=f"{OUT_NAMES[y]} (run)",
        )
        ax.scatter(
            X[:, 2],
            100 * np.array(noise[y]["smoothed_se_rel"]),
            s=12,
            marker="x",
            color=col,
            alpha=0.7,
        )
    ax.set_yscale("log")
    ax.set_xlabel("H/d")
    ax.set_ylabel("standard error of the window mean, %")
    ax.set_title("Run noise (dots) and noise GP (crosses)")
    ax.legend(fontsize=6.5)
    for ax, name, title in zip(
        axes[1:], ("v1", "hetero"), ("homoscedastic GP (v1)", "heteroscedastic GP"), strict=True
    ):
        cand, prob = maps[f"{name}_b_cand"].astype(int), maps[f"{name}_b_prob"]
        keep = prob >= 0.05
        sc = ax.scatter(
            Xg[cand[keep], 2], Xg[cand[keep], 1], c=prob[keep], cmap="viridis", vmin=0, vmax=1, s=10
        )
        ax.set_xlabel("H/d")
        ax.set_ylabel("L0/d")
        ax.set_xlim(1.5, 12.5)
        ax.set_ylim(4, 31)
        ax.set_title(f"Front (b), P(Pareto) >= 0.05: {title}", fontsize=8.5)
    fig.colorbar(sc, ax=axes[2], label="P(Pareto-optimal)")
    fig.tight_layout()
    return save(fig, out, "fig12_v2_hetero", dpi, V2_NOTE)
