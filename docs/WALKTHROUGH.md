# Walkthrough

A guided reading of the code, in the order the data flow through it. Read
`docs/METHODS.md` first for the physics and `docs/DECISIONS.md` for the
choices behind each step.

## 1. One number in, one case out

- `configs/default.yaml` holds every number. `src/sjc/config.py` loads it into
  frozen dataclasses and rejects unknown or missing keys.
- `src/sjc/nondim.py` maps x = (Re, L0/d, H/d) to the dimensional case:
  U0 = Re nu / d, U_max = pi U0, f = U0 / (L0/d d), H = (H/d) d. It also holds
  Sr, S, the Holman formation ratio (L0/d) / pi, and the surrogate input
  z = (log10 Re, L0/d, H/d). Tested as a round trip in `tests/test_nondim.py`.
- `src/sjc/mesh.py` turns H/d and the mesh level into blockMesh blocks and
  graded segments (pure functions, tested for growth ratio and symmetry).
- `cases/synjet_template/` is the Jinja2-templated OpenFOAM case. The parts to
  read are `0/U` (the sine inlet), `0/T` (strip at T_h, open boundaries at
  T_inf on inflow) and `system/controlDict` (the passive-scalar transport and
  the function objects that produce every output series).

## 2. Running a case

`src/sjc/simulators/openfoam.py`, class `SynJetSimulator`:

1. `synjet_context` collects all template values (pure).
2. `cache_key` hashes the context, template files, protocol settings and the
   backend version, so any change that could alter a result changes the key.
3. `_execute` renders the case, meshes it, then loops one period per
   `foamRun` call. After each period it reads the strip flux series, forms the
   cycle means of Nu, stores the per-cycle mean of grad(T) on the strip, prunes
   old time directories, and tests the periodic criterion
   (`postprocess.periodic_converged`).
4. `_parse` turns the function-object series into the outputs: Nu_avg and the
   Nu(x) profile over the last five cycles, P_hyd from the slot-inlet sums,
   and the mass and energy balances (`postprocess.mass_balance`,
   `postprocess.energy_balance`).
5. `_snapshot_cycle` (representative runs only) runs one further cycle with
   32 writes and stores U, T and vorticity near the jet.

`src/sjc/postprocess.py` holds every formula as a pure function, each tested
on synthetic signals in `tests/test_postprocess.py`, and the parsers, tested
on real output in `tests/fixtures/`.

`src/sjc/runner.py` runs batches in a thread pool (each worker waits on one
serial OpenFOAM process), with retries and per-run logs. `src/sjc/cache.py`
stores each parsed result as `data/processed/cache/openfoam/<key>.json`; these
files are committed, so every later step runs without OpenFOAM.

## 3. Experiments

Each file in `src/sjc/experiments/` writes one JSON file under `results/`.

- `e0_verify.py`: the channel check (`run_channel` and `channel_nusselt` in
  the simulator module), the mesh and time-step study with its selection
  rule, and the corner runs.
- `campaign.py`: the Sobol training and holdout designs and the snapshot runs;
  writes `data/processed/runs.csv`.
- `e1_surrogates.py`: `fit_scalar_gps` (GPs on log outputs, in
  `surrogates/gp.py`), the POD-GP field model (`surrogates/field_pod_gp.py`),
  the holdout metrics and gates, and the variance-based point additions.
- `e2_interpret.py`: snapshot POD (`pod.py`) and the power law
  (`surrogates/powerlaw.py`).
- `e3_generalize.py`: the two leave-one-condition-out splits.
- `e4_pareto.py`: the dense grid, the two fronts, candidate screening, joint
  posterior samples (`gp.sample_latent`), the probability of
  Pareto-optimality (`pareto.py`) and the CFD checks.
- `e5_sensitivity.py`: Sobol indices with SALib (`sensitivity.py`).

## 4. Report

`src/sjc/report.py` collects every JSON into `results/summary.json`, draws the
figures (`plotting.py`), and renders `README.md` and
`docs/RESULTS_SUMMARY.md` from the templates in `docs/templates/`. Numbers
appear in those documents only through template placeholders;
`sjc check-docs` re-renders both and fails on any difference, and flags any
number typed into a template by hand.

## 5. Tests

`make test` runs everything without OpenFOAM. `tests/test_integration.py`
runs the whole chain (E0 to E5 and the report) on `simulators/analytic.py`,
a cheap analytic stand-in with the same result layout. The analytic backend
exists only for tests; no reported number comes from it.
