"""Command-line interface: one command per experiment (see the Makefile)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import typer

from sjc.config import load_config
from sjc.experiments.common import BACKENDS, Paths

app = typer.Typer(add_completion=False, help="Synthetic-jet impingement cooling surrogates.")

REPO = Path(__file__).resolve().parents[2]
CONFIG = typer.Option(REPO / "configs" / "default.yaml", "--config", help="YAML configuration.")
BACKEND = typer.Option("openfoam", "--backend", help=f"one of {BACKENDS}")


def _setup(config: Path, backend: str) -> tuple:
    if backend not in BACKENDS:
        raise typer.BadParameter(f"backend must be one of {BACKENDS}")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)  # reproducible linear algebra
    return load_config(config), Paths(REPO, backend)


@app.command()
def verify(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """E0: channel Nusselt check, mesh and time step, conservation, corners."""
    from sjc.experiments import e0_verify

    e0_verify.run(*_setup(config, backend))


@app.command()
def campaign(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """CFD design, holdout and snapshot runs."""
    from sjc.experiments import campaign as c

    c.run(*_setup(config, backend))


@app.command()
def surrogates(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """E1: scalar GPs and the field surrogate on the holdout."""
    from sjc.experiments import e1_surrogates

    e1_surrogates.run(*_setup(config, backend))


@app.command()
def interpret(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """E2: flow POD and the power-law correlation."""
    from sjc.experiments import e2_interpret

    e2_interpret.run(*_setup(config, backend))


@app.command()
def generalize(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """E3: leave-one-condition-out extrapolation."""
    from sjc.experiments import e3_generalize

    e3_generalize.run(*_setup(config, backend))


@app.command()
def pareto(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """E4: Pareto fronts with posterior uncertainty and CFD checks."""
    from sjc.experiments import e4_pareto

    e4_pareto.run(*_setup(config, backend))


@app.command()
def sensitivity(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """E5: Sobol indices on the GPs."""
    from sjc.experiments import e5_sensitivity

    e5_sensitivity.run(*_setup(config, backend))


@app.command()
def report(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """Figures, results/summary.json and the generated documents."""
    from sjc import report as rep

    rep.run(*_setup(config, backend))


@app.command("check-docs")
def check_docs(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """Fail if README or RESULTS_SUMMARY disagree with results/summary.json."""
    from sjc import report as rep

    _, paths = _setup(config, backend)
    problems = rep.check_docs(paths)
    for p in problems:
        typer.echo(p, err=True)
    if problems:
        sys.exit(1)
    typer.echo("documents match results/summary.json")


if __name__ == "__main__":
    app()


@app.command("v2-cfd")
def v2_cfd_cmd(config: Path = CONFIG, retry_failed: bool = False) -> None:
    """v2 CFD: mesh study, medium-mesh bias reruns, equilibrium continuations."""
    from sjc.experiments import v2_cfd

    v2_cfd.run(*_setup(config, "openfoam"), retry_failed=retry_failed)


@app.command("v2-status")
def v2_status_cmd() -> None:
    """Print the v2 CFD manifest."""
    from sjc.experiments import v2_cfd

    print(v2_cfd.status_table(Paths(REPO, "openfoam")))


@app.command("v2-salvage")
def v2_salvage_cmd(
    re_: float = typer.Option(..., "--re"),
    l0_d: float = typer.Option(..., "--l0-d"),
    h_d: float = typer.Option(..., "--h-d"),
    mesh: str = typer.Option(...),
    n_cycles: int = typer.Option(...),
    reason: str = typer.Option(...),
    config: Path = CONFIG,
) -> None:
    """Store the series of a continuation whose saved state was lost, up to n_cycles."""
    from sjc.experiments import v2_cfd

    cfg, paths = _setup(config, "openfoam")
    s = v2_cfd.salvage(cfg, paths, (re_, l0_d, h_d), mesh, n_cycles, reason)
    print(f"{s['key']}: {s['n_cycles']} cycles stored")


@app.command("v2-record-salvaged")
def v2_record_salvaged_cmd() -> None:
    """Mark salvaged jobs in the manifest (only while no v2 driver runs)."""
    from sjc.experiments import v2_cfd

    print(v2_cfd.record_salvaged(Paths(REPO, "openfoam")))


@app.command("v2-analyse")
def v2_analyse_cmd(config: Path = CONFIG) -> None:
    """v2 analyses: mesh study and bias, equilibrium, heteroscedastic GPs (no CFD)."""
    from sjc.experiments import v2_analysis

    v2_analysis.run(*_setup(config, "openfoam"))
