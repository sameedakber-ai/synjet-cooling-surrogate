"""Typed configuration loaded from YAML.

Every number used by the pipeline is defined in ``configs/default.yaml`` and
reaches the code through the dataclasses below. Unknown or missing keys raise
an error so that a typo in the YAML cannot silently fall back to a default.
Adapted from the loader of the author's ``pcm-heatsink-surrogate`` project.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

KELVIN_OFFSET = 273.15  # physical constant, K
PARAM_NAMES = ("Re", "L0_d", "H_d")


@dataclass(frozen=True)
class FluidConfig:
    nu: float
    rho: float
    cp: float
    prandtl: float
    T_inf_C: float
    dT_strip: float

    @property
    def conductivity(self) -> float:
        """Thermal conductivity rho cp nu / Pr, W/(m K)."""
        return self.rho * self.cp * self.nu / self.prandtl

    @property
    def diffusivity(self) -> float:
        """Thermal diffusivity nu / Pr, m^2/s."""
        return self.nu / self.prandtl


@dataclass(frozen=True)
class GeometryConfig:
    d: float
    slot_length_d: float
    half_width_d: float
    strip_width_d: float
    depth: float
    n_profile: int


@dataclass(frozen=True)
class ParameterConfig:
    name: str
    low: float
    high: float
    log: bool


@dataclass(frozen=True)
class FormationConfig:
    K: float


@dataclass(frozen=True)
class MeshLevel:
    n_slot: int


@dataclass(frozen=True)
class MeshConfig:
    production: str
    levels: dict[str, MeshLevel]
    inner_d: float
    middle_d: float
    middle_max_cell: float
    outer_max_cell_d: float
    gap_max_cell: float
    wall_cell: float
    plate_cell: float
    slot_cell: float
    growth: float


@dataclass(frozen=True)
class TimeLevel:
    max_courant: float


@dataclass(frozen=True)
class TimeConfig:
    production: str
    levels: dict[str, TimeLevel]
    initial_delta_t_cycles: float
    max_delta_t_cycles: float
    n_correctors: int
    n_non_orth: int


@dataclass(frozen=True)
class PeriodicConfig:
    tolerance: float
    n_consecutive: int
    min_cycles: int
    max_cycles: int
    average_last: int
    n_phase: int
    snapshot_writes_per_cycle: int
    stationary_max_cycles: int
    stationary_average: int
    drift_z_max: float


@dataclass(frozen=True)
class OpenFOAMConfig:
    bashrc: str
    expected_version: str
    n_workers: int
    max_retries: int
    timeout_s: float


@dataclass(frozen=True)
class ChannelConfig:
    gap_d: float
    length_gap: float
    re_dh: float
    n_across: int
    n_along: int
    check_x_gap: list[float]
    nu_exact: float
    end_flow_times: float


@dataclass(frozen=True)
class VerificationConfig:
    mid_point: list[float]
    periodic_point: list[float]
    mesh_levels: list[str]
    time_levels: list[str]
    corner_re: list[float]
    corner_l0: list[float]
    corner_h: list[float]


@dataclass(frozen=True)
class SnapshotConfig:
    designs: list[list[float]]
    labels: list[str]


@dataclass(frozen=True)
class DesignConfig:
    n_train: int
    n_holdout: int
    seed_train: int
    seed_holdout: int
    n_add: int
    max_add_rounds: int
    n_candidates: int


@dataclass(frozen=True)
class GPConfig:
    nu: float
    n_restarts: int
    constant_bounds: list[float]
    length_scale_bounds: list[float]
    noise_level_bounds: list[float]
    seed: int


@dataclass(frozen=True)
class FieldPODConfig:
    energy: float


@dataclass(frozen=True)
class FlowPODConfig:
    energies: list[float]
    n_modes_plot: int
    window_d: list[float]


@dataclass(frozen=True)
class PowerLawConfig:
    confidence: float
    re_reference_exponent: float


@dataclass(frozen=True)
class SplitConfig:
    name: str
    param: str
    threshold: float


@dataclass(frozen=True)
class GeneralizeConfig:
    splits: list[SplitConfig]
    coverage: float


@dataclass(frozen=True)
class ParetoConfig:
    grid_per_dim: int
    n_samples: int
    near_front_prob: float
    n_checks: int
    interval: float
    rel_tol: float


@dataclass(frozen=True)
class SensitivityConfig:
    n_base: int
    n_bootstrap: int


@dataclass(frozen=True)
class PlottingConfig:
    dpi: int
    n_snapshot_phases: int


@dataclass(frozen=True)
class TargetsConfig:
    channel_nu_rel: float
    mesh_nu_avg_rel: float
    mesh_nu0_rel: float
    mesh_p_rel: float
    mass_rel: float
    energy_rel: float
    run_wall_s: float
    campaign_wall_h: float
    holdout_r2: float
    field_rel_l2_median: float
    coverage_nominal: float
    coverage_range: list[float]
    pareto_check_interval: float
    pareto_check_rel: float


@dataclass(frozen=True)
class MeshStudyV2Config:
    points: list[list[float]]
    labels: list[str]
    levels: list[str]
    refinement_ratio: float
    n_cycles: int
    window: int
    batch: int
    window_drift_max: float
    extend_cycles: int
    max_extends: int
    richardson_min_order: float


@dataclass(frozen=True)
class BiasV2Config:
    level: str
    n_sobol: int
    p_value: float


@dataclass(frozen=True)
class EquilibriumV2Config:
    window: int
    q_balance_rel: float
    storage_rel: float
    max_cycles: int
    batch: int
    drift_material: float
    closure_rel: float


@dataclass(frozen=True)
class HeteroV2Config:
    batch: int
    se_floor_rel: float
    noise_gp_noise_bounds: list[float]


@dataclass(frozen=True)
class V2Config:
    """Second pass (docs/DECISIONS.md, "v2 plan"); fixed before any v2 run."""

    cfd_budget_h: float
    n_workers: int
    run_timeout_s: float
    z_resolved: float
    mesh_study: MeshStudyV2Config
    bias: BiasV2Config
    equilibrium: EquilibriumV2Config
    hetero: HeteroV2Config


@dataclass(frozen=True)
class Config:
    seed: int
    fluid: FluidConfig
    geometry: GeometryConfig
    parameters: list[ParameterConfig]
    formation: FormationConfig
    mesh: MeshConfig
    time: TimeConfig
    periodic: PeriodicConfig
    openfoam: OpenFOAMConfig
    channel: ChannelConfig
    verification: VerificationConfig
    snapshots: SnapshotConfig
    design: DesignConfig
    gp: GPConfig
    field_pod: FieldPODConfig
    flow_pod: FlowPODConfig
    powerlaw: PowerLawConfig
    generalize: GeneralizeConfig
    pareto: ParetoConfig
    sensitivity: SensitivityConfig
    plotting: PlottingConfig
    targets: TargetsConfig
    v2: V2Config
    source: str = field(default="", compare=False)

    @property
    def param_names(self) -> list[str]:
        return [p.name for p in self.parameters]

    @property
    def bounds(self) -> np.ndarray:
        """(3, 2) box of the physical inputs (Re, L0/d, H/d)."""
        return np.array([[p.low, p.high] for p in self.parameters])

    @property
    def z_bounds(self) -> np.ndarray:
        """(3, 2) box of the surrogate inputs z = (log10 Re, L0/d, H/d)."""
        return np.array(
            [
                [np.log10(p.low), np.log10(p.high)] if p.log else [p.low, p.high]
                for p in self.parameters
            ]
        )

    @property
    def log_mask(self) -> np.ndarray:
        """(3,) True where the surrogate input is the base-10 logarithm."""
        return np.array([p.log for p in self.parameters])


def _build(tp: Any, value: Any, path: str) -> Any:
    """Recursively convert plain YAML data into the annotated type ``tp``."""
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected a mapping, got {type(value).__name__}")
        hints = typing.get_type_hints(tp)
        fields_ = {f.name: f for f in dataclasses.fields(tp) if f.init and f.name != "source"}
        unknown = set(value) - set(fields_)
        if unknown:
            raise KeyError(f"{path}: unknown keys {sorted(unknown)}")
        missing = [n for n in fields_ if n not in value]
        if missing:
            raise KeyError(f"{path}: missing keys {missing}")
        return tp(**{n: _build(hints[n], value[n], f"{path}.{n}") for n in fields_})
    if origin is list:
        (item_tp,) = typing.get_args(tp)
        if not isinstance(value, list):
            raise TypeError(f"{path}: expected a list")
        return [_build(item_tp, v, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        _, val_tp = typing.get_args(tp)
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected a mapping")
        return {str(k): _build(val_tp, v, f"{path}.{k}") for k, v in value.items()}
    if origin in (typing.Union, types.UnionType):
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{path}: expected an integer, got {value!r}")
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise TypeError(f"{path}: expected true/false, got {value!r}")
        return value
    if tp is str:
        return str(value)
    return value


def validate(cfg: Config) -> None:
    """Raise ValueError if the configuration is physically or logically inconsistent."""
    errors: list[str] = []
    if tuple(cfg.param_names) != PARAM_NAMES:
        errors.append(f"parameters must be {PARAM_NAMES} in this order")
    for p in cfg.parameters:
        if not p.high > p.low > 0:
            errors.append(f"parameter {p.name}: need high > low > 0")
    if cfg.mesh.production not in cfg.mesh.levels:
        errors.append("mesh.production must be one of mesh.levels")
    if cfg.time.production not in cfg.time.levels:
        errors.append("time.production must be one of time.levels")
    pc = cfg.periodic
    if not 2 <= pc.min_cycles <= pc.max_cycles:
        errors.append("periodic: need 2 <= min_cycles <= max_cycles")
    if not 1 <= pc.average_last <= pc.min_cycles:
        errors.append("periodic: need 1 <= average_last <= min_cycles")
    if not pc.min_cycles <= pc.stationary_max_cycles <= pc.max_cycles:
        errors.append("periodic: need min_cycles <= stationary_max_cycles <= max_cycles")
    if not 4 <= pc.stationary_average < pc.stationary_max_cycles:
        errors.append("periodic: need 4 <= stationary_average < stationary_max_cycles")
    if pc.n_consecutive < 1:
        errors.append("periodic.n_consecutive must be at least 1")
    g = cfg.geometry
    if g.strip_width_d / 2 != cfg.mesh.inner_d:
        errors.append("mesh.inner_d must equal the strip half-width (block edge at the strip edge)")
    if not 0.5 < cfg.mesh.inner_d < cfg.mesh.middle_d < g.half_width_d:
        errors.append("need 1/2 < mesh.inner_d < mesh.middle_d < half_width_d")
    if g.n_profile < 3 or g.n_profile % 2 == 0:
        errors.append("geometry.n_profile must be odd and at least 3 (x = 0 on the grid)")
    for name in cfg.verification.mesh_levels:
        if name not in cfg.mesh.levels:
            errors.append(f"verification.mesh_levels: unknown level {name}")
    for name in cfg.verification.time_levels:
        if name not in cfg.time.levels:
            errors.append(f"verification.time_levels: unknown level {name}")
    for x in [*cfg.snapshots.designs, cfg.verification.mid_point]:
        if len(x) != len(PARAM_NAMES):
            errors.append(f"design point {x} must have {len(PARAM_NAMES)} entries")
    if len(cfg.snapshots.labels) != len(cfg.snapshots.designs):
        errors.append("snapshots.labels must match snapshots.designs")
    for s in cfg.generalize.splits:
        if s.param not in PARAM_NAMES:
            errors.append(f"generalize split {s.name}: unknown parameter {s.param}")
    lo, hi = cfg.targets.coverage_range
    if not 0 < lo < hi <= 1:
        errors.append("targets.coverage_range must be 0 < low < high <= 1")
    ms = cfg.v2.mesh_study
    for name in [*ms.levels, cfg.v2.bias.level]:
        if name not in cfg.mesh.levels:
            errors.append(f"v2: unknown mesh level {name}")
    if len(ms.labels) != len(ms.points):
        errors.append("v2.mesh_study.labels must match points")
    if not ms.batch <= ms.window <= ms.n_cycles:
        errors.append("v2.mesh_study: need batch <= window <= n_cycles")
    if errors:
        raise ValueError("invalid configuration:\n  " + "\n  ".join(errors))


def load_config(path: str | Path) -> Config:
    """Load, type-check and validate a YAML configuration file."""
    path = Path(path)
    with path.open() as fh:
        raw = yaml.safe_load(fh)
    cfg = _build(Config, raw, "config")
    cfg = dataclasses.replace(cfg, source=str(path))
    validate(cfg)
    return cfg


def to_dict(obj: Any) -> Any:
    """Convert a (nested) config dataclass back to plain Python data."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj) if f.compare}
    if isinstance(obj, list | tuple):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj
