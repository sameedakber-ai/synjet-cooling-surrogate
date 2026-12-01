# CLAUDE.md: rules for this repository

## Purpose
A small, working proof of concept on synthetic-jet impingement cooling:
1. A verified 2D unsteady CFD model (OpenFOAM 12) of a synthetic jet impinging
   on a heated wall, run to a periodic state.
2. Surrogates (Gaussian processes) for cooling and actuation cost over the
   dimensionless parameters (Re, L0/d, H/d), with uncertainty and holdout
   validation.
3. Interpretability: POD of the flow, a reduced representation of the local
   Nusselt profile, and a fitted power-law correlation compared with the GP
   inside and outside the training range.
4. A multi-objective Pareto front of cooling against actuation power, with
   uncertainty, and selected points checked by fresh CFD.

Audience: experimental and computational fluid dynamicists. They value physical
interpretation, correct non-dimensionalisation, verification and honest
limits. A 2D simulation of a synthetic jet is a strong simplification above a
few hundred Reynolds number; say so plainly.

## Content rules
- A neutral technical project. No mention of the author's personal plans or
  of why the repository exists; no people named except cited authors.
- Related work is cited neutrally; critique nobody.
- Never copy or digitise figures or data from publications.

## Non-negotiables
1. Honesty over success. Never fabricate, smooth or hand-edit results. A failed
   criterion is reported with its numbers. Targets are frozen in
   `configs/default.yaml` before the campaign; the freezing commit is recorded
   in `docs/DECISIONS.md`. Analyses added after seeing results are labelled
   post hoc.
2. No untested code ships. Untested backends (Fluent, lattice Boltzmann, 3D
   LES) appear only as future work.
3. Git: the user's own identity. No Co-Authored-By trailers, no "Generated
   with" lines, no AI attribution in commits, PRs or code comments. Small
   conventional commits.
4. The GitHub repo is created private. The user makes it public.
5. Reproducibility: `make all` from a clean clone. Seeds fixed, versions
   pinned. Parsed CFD results are committed, so a clone needs no OpenFOAM.
6. Docs: plain, precise, short. No hype, no em dashes, SI units, dimensionless
   groups defined where first used.
7. Every number lives in `configs/default.yaml`. Every default taken or
   deviation from the brief is logged in `docs/DECISIONS.md`.

## Engineering rules
- Pure functions where possible; side effects only in `simulators/`,
  `runner.py`, `cache.py`, `cli.py` and the experiment drivers.
- Type hints; docstrings state units and array shapes.
- The analytic backend is for tests only, never for reported results.
- `ruff check`, `ruff format --check` and `pytest` clean.
