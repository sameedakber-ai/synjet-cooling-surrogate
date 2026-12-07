# Decisions and deviations

Every default taken where the specification left a choice, and every deviation
from it, is listed here with the reason. Entries are in the order they were made.

## Setup

- **Reused code.** Modules were copied and adapted (no cross-repository
  dependency) from the author's earlier projects `pcm-heatsink-surrogate` and
  `pcm-bayescal`: the typed YAML configuration loader, the content-addressed
  result cache, the thread-pool runner with retries and per-run logs, the
  OpenFOAM function-object parsers, the Gaussian-process wrapper, the Sobol
  sensitivity wrapper, the plotting style, and the template-rendered README with
  its consistency check.
- **Cores.** The machine has 2 physical cores (4 hardware threads, Intel
  i7-6820HQ, 15 GB RAM). The default of physical cores minus one would leave a
  single core; 3 concurrent serial runs were used instead, by the author's choice.
- **Git and GitHub.** Commits use the author's configured git identity. The
  repository is created private under the authenticated GitHub account.

## Solver and formulation

- **OpenFOAM version.** OpenFOAM 12 (openfoam.org), build `12-86e126a7bc4d`,
  installed at `/opt/openfoam12`. Keywords were checked against the installed
  sources: `scalarTransport` (`src/functionObjects/solvers`), the `grad`
  function object and `gaussGrad::correctBoundaryConditions` (the normal
  component of the patch gradient equals the patch snGrad), `surfaceFieldValue`
  operations `sum` with `weightField` and `areaNormalIntegrate`, `fieldAverage`
  with `restartOnRestart`, `fixedProfile` with the `polynomial` Function1
  (coefficients in increasing order of exponent), and the `sine` Function1.
- **Solver choice: incompressible flow with temperature as a passive scalar**
  (`foamRun -solver incompressibleFluid`, laminar, plus the `scalarTransport`
  function object with constant diffusivity nu / Pr), instead of the preferred
  `foamRun -solver fluid`. Reason: the energy equation of the `fluid` module
  (`applications/modules/fluid/thermophysicalPredictor.C`) always contains the
  kinetic-energy terms ddt(rho K) + div(phi K) and has no viscous-dissipation
  term. At Re = 1000 with d = 1 mm in air the peak slot velocity is about
  47 m/s, so the Eckert number U_max^2 / (cp dT) is about 0.11 for dT = 20 K.
  The computed Nu would then depend on Ec as well as on (Re, L0/d, H/d, Pr),
  which breaks the three-parameter non-dimensional description, and the
  kinetic-energy terms without dissipation are not a consistent model of
  viscous heating either. The passive-scalar formulation is exactly the
  constant-property, Ec -> 0 problem. It passed the same E0 checks, including
  the channel-flow Nusselt check (see E0 results). The wall heat flux is taken
  from the patch integral of grad(T) . S, which uses the same snGrad as a
  `wallHeatFlux` evaluation would.
- **Restarts.** The solver is advanced one period per call (`startFrom
  latestTime`), which lets the driver test the periodic criterion after each
  cycle and lets `fieldAverage` (with `restartOnRestart`) produce exact
  per-cycle means of grad(T). Old-time fields (`U_0`, `phi_0`, `T_0`) are
  written, so the second-order `backward` scheme restarts without loss of order.
- **Numerics.** PISO (one outer corrector, two pressure correctors),
  `backward` time scheme, `linearUpwind` convection for U and T, Gauss linear
  gradients, adaptive time step with a maximum Courant number (E0 time-step
  levels 0.5 and 0.25) and a cap of 1/400 of the period. Tolerances: p 1e-6
  (relTol 0.05, final 0), U 1e-7, T 1e-8. The tolerances were loosened from a
  first draft (p 1e-7, U 1e-9, T 1e-10) after a timing test showed 20% lower
  cost; their effect is covered by the conservation checks.
- **Air properties** at 25 degC: nu = 1.562e-5 m^2/s, rho = 1.184 kg/m^3,
  cp = 1007 J/(kg K), Pr = 0.71 as specified, so k = rho cp nu / Pr. Because
  T is a passive scalar, Nu and P* do not depend on rho, cp or k.

## Non-dimensional definitions

- **U0.** The specification describes U0 as "the time-averaged blowing velocity
  over the ejection half-cycle" but gives U0 = U_max / pi. These disagree: the
  average over the ejection half-cycle is 2 U_max / pi. The formula was used:
  U0 = U_max / pi = L0 f, the stroke length per period (Smith and Glezer 1998).
  Then L0 = U_max / (pi f) is exactly the blown column length and L0/d = U0 / (f d).
- **Formation criterion.** Holman et al. (2005), AIAA J. 43(10) 2110-2116,
  Eqs. 1 to 8, checked against the full text: a jet forms if
  1/Sr = Re_Ubar / S^2 > K, where Re_Ubar uses Ubar, the exit velocity averaged
  over the blowing half-cycle (Ubar = 2 U0), S = sqrt(omega d^2 / nu), and
  d is the slot width for 2D jets. K is about 1 for 2D jets (0.16 for
  axisymmetric jets); K = 1 is used. With these definitions
  Re_Ubar / S^2 = (L0/d) / pi, so the criterion is L0/d > pi, and every point of
  the box (L0/d >= 5) satisfies it. Using U0 instead of Ubar would halve the
  ratio; this was avoided.
- **Actuation power.** P_hyd = -(rho / depth) <sum over slot-inlet faces of
  phi (p + |U|^2 / 2)>, with kinematic pressure p, face flux phi positive out of
  the domain, and the average taken over the averaging window. It is the net
  rate of work done on the fluid by the prescribed inlet (pressure work plus
  kinetic-energy flux). P* = P_hyd / (rho U0^3 d).
- **Pressure reference.** The lateral boundaries are at total pressure 0
  (ambient). Because the net slot flux over a cycle is zero to within 1e-6 of
  the stroke volume, a constant pressure offset does not change P_hyd.

## Outputs

- **Nu(x) grid over the heated strip only.** The specification asks for Nu(x)
  over |x| <= 10d. The target wall outside the strip (|x| > 2d) is adiabatic,
  so the local Nusselt number there is zero by definition. The 81-point grid
  therefore spans the strip, |x| <= 2d (spacing d/20). Face values are
  interpolated linearly; the two grid points at the strip edges take the value
  of the outermost face centre (half a cell inside the edge), so the
  leading-edge singularity of an isothermal strip is not represented.
- **Nu_0** is the cycle-averaged local Nusselt number interpolated to x = 0.
- **Periodic criterion.** "Changes by less than 1% over 3 consecutive cycles"
  is read as: the last three successive relative changes of the cycle-mean
  strip Nusselt number are each below 1%, with at least 15 and at most 60
  cycles. Outputs are averaged over the last 5 cycles.
- **Energy balance.** Heat entering through the strip against heat leaving
  through all open boundaries (slot inlet and lateral sides; advection relative
  to T_inf plus diffusion), over the averaging window, as specified. The
  closure including the change of stored heat is reported as well.
- **Snapshots.** After the periodic state is reached, the three representative
  runs are continued for one further cycle, and its 32 phases are written. The
  scalar results of these runs are those of the averaging window, not of the
  snapshot cycle. Snapshots are stored for |x| <= 8d only (the flow-POD window).
- **Representative runs:** Re = 125, 316.2 and 800 at L0/d = 17.5, H/d = 7
  (the box centre in L0/d and H/d). The mid-range point of E0 is the box
  centre in (log10 Re, L0/d, H/d), Re = 316.2.

## Mesh

- Block-structured, seven blocks across the gap and one in the slot channel,
  with block edges at x = +-d/2, +-2d (strip edges) and +-10d. Sizes scale with
  n_slot, the number of cells across the slot: uniform cells d/n_slot for
  |x| <= 2d, growth (ratio at most 1.1) to 4 d/n_slot by |x| = 10d and to 0.6d
  at |x| = 20d; in the gap d/n_slot at the orifice plate, at most 2 d/n_slot in
  the core, and 0.25 d/n_slot at the target wall. Levels: coarse 12, medium 18,
  fine 27 cells across the slot (ratio 1.5).
- **E0 study layout.** The three meshes are run at the coarser time-step level
  (Co 0.5), and the coarse and medium meshes also at Co 0.25. The fine mesh at
  Co 0.25 was not run: its estimated cost (about 4 to 5 hours) is out of
  proportion to the budget, and it is needed only if the fine mesh were chosen.

## Surrogates and analyses

- Scalar GPs model log Nu_avg, log Nu_0 and log P* on z = (log10 Re, L0/d, H/d),
  with inputs scaled by the fixed box. Holdout R^2 is computed on the original
  scale with the back-transformed median exp(mean); interval coverage is
  computed in log space (identical after the monotone transform).
- Coverage is gated for each scalar separately (12 holdout points each); the
  estimate is coarse (one point is 8.3 percentage points).
- **Adding points.** The batch of 8 points maximises the summed standardised
  latent variance of the three scalar GPs over 4096 Sobol candidates, picked
  greedily with each pick appended at its predicted mean and fixed
  hyperparameters (the variance does not depend on the values).
- **E3** uses the training-design runs only (including any added points), split
  by the condition; the holdout runs are not used.
- **E4, two fronts, fixed before the campaign.** The specified front, Nu_avg
  against P*, is computed and checked as specified. P* = P_hyd / (rho U0^3 d)
  removes the U0^3 growth of power with Re, so at fixed fluid and slot width a
  low P* can still mean a large dimensional power. A second front, Nu_avg
  against Pi = P* Re^3 = P_hyd d / (rho nu^3), which is proportional to the
  dimensional power for a fixed fluid and slot, is computed and checked the
  same way (4 more CFD runs). Both use the same two GPs (log Pi = log P* +
  3 ln(10) log10 Re exactly).
- **E4 candidates.** The 41^3 grid is screened to points that could be
  non-dominated within three standard deviations (at most 2000, plus the mean
  front); the joint posterior samples are drawn at these candidates only.
- **E4 check intervals** use the GP predictive distribution including the
  fitted noise.
- **References.** "Rasmussen and Williams (2006)" is read as the book
  *Gaussian Processes for Machine Learning* (MIT Press); no synthetic-jet paper
  by these authors was found.

## Frozen targets

- The targets block of `configs/default.yaml` was fixed in commit `e84dca9`
  (the values specified, unchanged since). The pipeline was committed in
  `2d425e8` before any campaign run.

## Run protocol: aperiodic flow (deviation, decided from E0 evidence, before the campaign)

- **Observation.** The first E0 runs at the box centre (Re = 316.2, L0/d = 17.5,
  H/d = 7) did not approach a periodic state. Their cycle-mean strip Nusselt
  numbers are in `data/processed/exploration/aperiodic_mid_point.json`: on the
  coarse mesh, 21 cycles between 5.6 and 8.8 with about 10% cycle-to-cycle
  scatter and intermittent dips; on the medium mesh, swings of up to 26%
  between successive cycles; at Co 0.25, swings of 1% to 8%. The strip heat
  flux was 15% higher on one side than the other after 6 cycles: the jet
  deflects and the deflection changes from cycle to cycle. Three short probes
  on the coarse mesh (not part of the results) showed the same behaviour at
  Re = 125 and Re = 1000 (H/d = 7), while Re = 316.2 at H/d = 2 became strictly
  periodic (changes below 0.1% per cycle after 15 cycles). The aperiodicity
  therefore covers most of the box and is not a high-Re effect only.
- **Consequence.** With the specified criterion (1% over 3 consecutive cycles,
  cap 60), most runs would reach the cap and be excluded, leaving too few runs
  for the surrogates, at about 60 cycles each.
- **Change.** The specified periodic test is kept and applied after every cycle
  from cycle 15; runs that pass it stop and are averaged over the last 5
  cycles, as specified (`regime = periodic`). Runs that have not passed it by
  cycle 30 are treated as statistically stationary (`regime = aperiodic`): the
  outputs are averaged over the last 15 cycles, and the cycle-to-cycle standard
  deviation, the lag-1 autocorrelation and the standard error of the window
  mean are reported for Nu_avg, Nu_0 and P_hyd. Such a run is used if the
  least-squares trend of its cycle-mean strip Nu over the window is below the
  specified tolerance, 1% per cycle (the analogue of the specified criterion
  for a noisy series); otherwise it is excluded and counted. The cap of 30
  cycles (instead of 60) and the 15-cycle window are a compromise between the
  standard error (about 2% to 3% for a 10% cycle-to-cycle scatter) and the
  budget.
- **First version of the inclusion test, replaced before the campaign.** The
  first implementation excluded a run if the means of the two window halves
  differed by more than 2.5 standard errors. The probe at Re = 125 showed why
  this is unsuitable: a period-2 oscillation (alternate cycles about 5% apart)
  on a slow downward drift of about 0.4% per cycle, caused by the slow warming
  of the confined gap (the jet re-ingests warmed fluid near the slot during
  suction; heat leaves only through the lateral boundaries 20d away). A
  significance test excludes such low-noise runs even when the drift is far
  below the specified tolerance. The significance statistic is still reported
  (`significant_drift`). The E0 runs started under the first version were not
  rerun: the inclusion decision is recomputed from the stored cycle series.
- **Slow thermal equilibration.** For the same reason, the strip heat input and
  the heat leaving through the open boundaries need many more cycles to balance
  than the strip Nusselt number needs to settle (24% imbalance after 25 cycles
  at Re = 125, 10% at H/d = 2). The energy-balance gate is evaluated as
  specified and its failures are reported; the closure including stored heat
  confirms that the discrete budget is consistent.
- **Interpretation for the surrogates.** The window-mean scatter of aperiodic
  runs is genuine sampling noise; the GP white-noise term absorbs it, so the
  fitted noise level measures it.
- **Mesh study.** The E0 mesh and time-step differences are compared with the
  standard errors of the window means; with a 2% to 3% standard error per run,
  differences of the size of the 3% targets cannot be resolved. The gates are
  still applied to the point estimates as specified.

## Downscaling

- Step 1 (coarsen the mesh): the campaign uses the coarse level (12 cells
  across the slot), subject to the E0 comparison with the medium level.
- Step 2 (Re upper bound 500) was not applied: the cost per cycle does not
  depend on Re (steps per cycle scale with (L0/d) n_slot / Co), and the probe at
  Re = 125 was aperiodic too, so a lower Re bound would not reduce the cost.
- Step 3 applied: 32 training and 10 holdout runs instead of 40 and 12.
- **Fine mesh not run.** The fine level (27 cells across the slot) costs about
  6 minutes per cycle here (3 hours per run at 30 cycles). It is needed only if
  the medium level were chosen; with the coarse level chosen, the comparison
  required (chosen against the next finer) is coarse against medium. The study
  therefore has two meshes, not three, and the time-step comparison is made on
  the coarse mesh.

## E0 mesh and time step: periodic-point repeat (post hoc)

- **Observation.** At the specified mid point the flow is aperiodic, and each
  run's 15-cycle window mean carries a standard error of about 2% to 3% (Nu_avg,
  P*) and 3% to 4% (Nu_0). The first comparison of Co 0.5 and Co 0.25 on the
  coarse mesh gave differences of 2.2% (Nu_avg), 3.2% (Nu_0) and 9.5% (P*),
  about 2.3 standard errors for P*. Such a comparison cannot separate
  discretisation error from sampling noise at the size of the targets.
- **Addition (post hoc, decided after seeing these numbers).** The same study
  (coarse and medium mesh at Co 0.5, coarse mesh at Co 0.25) is repeated at
  Re = 316.2, L0/d = 17.5, H/d = 2, where a probe showed a strictly periodic
  state. The specified mid-point gates are still evaluated and reported as
  specified. The production setting is chosen by the specified rule applied to
  the periodic point, where the differences are free of sampling noise. Both
  are reported; the limitation that the periodic point has a small spacing
  (H/d = 2) is stated with the results.

## Production mesh: coarse, by the author's decision

- At the periodic point (Re = 316.2, L0/d = 17.5, H/d = 2), coarse against
  medium mesh at Co 0.5: Nu_avg 1.4%, Nu_0 9.7%, P* 1.8%. Coarse mesh, Co 0.5
  against Co 0.25: Nu_avg 0.03%, Nu_0 1.2%, P* 0.2%. The coarse mesh therefore
  fails the Nu_0 target (5%) and passes the others; the time step passes.
- The specified rule (cheapest setting that passes) would select the medium
  mesh. Its cost per run is 1.6 to 2.7 times that of the coarse mesh, which
  would put the campaign alone at about 11 to 17 hours, and the medium mesh
  itself could not be checked (the fine mesh was not run). The author chose the
  coarse mesh for the campaign. Consequence, stated with the results: Nu_avg and
  P* are verified to within the targets at the periodic point; Nu_0 carries a
  mesh error of the order of 10%, and conclusions about Nu_0 are qualified
  accordingly.

## Results-stage notes

- **E1 additions.** Both addition rounds ran (16 points, 14 usable); the gates
  for Nu_0, P* and the Nu(x) field still failed and are reported as failures.
- **E1 reruns.** A rerun of E1 after the additions first used all added points
  in round 0 and began selecting new points; it was stopped before any result
  was written. Fixed: round k uses only the points added in earlier rounds, so
  a rerun repeats the same selections (verified identical) and reads their CFD
  from the cache.
- **E4 checks.** The eight check points are run in one batch. Point
  (Re, L0/d, H/d) = (1000, 8.75, 4.75) lies on both fronts and is run once;
  point (100, 30, 2) on front (b) coincides with an E0 corner and reuses that
  run. Neither had been used to fit the GPs.
- **Post hoc analyses** (labelled in the README and METHODS): the
  periodic-point mesh and time-step study; the E1 R^2 noise ceiling; the
  regime statistics against spacing; the location and frequency of the
  flow-POD mode energy.
- **Stretch options** (conjugate source, lumped actuator model) were not
  attempted: the core gates did not all pass and the compute budget was spent.
- **Budget.** The 12 hour target for the campaign was exceeded: the sum of all
  CFD run times (E0, campaign, additions and checks) is 31.2 hours on 3
  concurrent workers, and runs were also paused while the machine slept
  overnight.

## v2 plan (fixed before any v2 run)

The plan and the `v2` block of `configs/default.yaml` were committed in
`475da78`, before any v2 run.

v1 is tagged `v1`; its summary is kept as `results/v1/summary.json`. Two v1
failures motivate a second pass: the mesh comparison at the mid point
(coarse against medium: Nu_avg 4.97%, Nu_0 6.42%, P* 5.78%, with the coarse
level used for production), and the strip heat input against the heat leaving
the open boundaries (worst run 100%, median 14%). Every v1 gate and target is
kept unchanged and is reported again; v2 adds new checks, each labelled as
new, and never replaces a v1 gate. All v2 settings are in the `v2` block of
`configs/default.yaml`. Cached v1 runs are reused: a v1 run is extended by
restarting from its last state (its raw run directory is kept on disk), and
the v1 parsed result is not changed.

**Budget and order.** At most 24 hours of wall time for all v2 CFD, on 3
concurrent serial runs, in this order: (1) the three-mesh study at three
points, (2) the medium-mesh reruns for the box-wide bias, (3) the equilibrium
continuations. If the budget runs out, the remaining runs are not started and
the questions they would answer are reported as unanswered. Section 3
(heteroscedastic GPs) needs no CFD.

**1. Mesh error against cycle-to-cycle noise.**
- Points: the v1 mid point (316.2, 17.5, 7), the v1 periodic check point
  (316.2, 17.5, 2), and campaign training run 7 (311.9, 18.64, 11.41), an
  aperiodic run at large spacing with Re and L0/d close to the mid point.
- Meshes: coarse, medium and fine (12, 18 and 27 cells across the slot,
  ratio 1.5), Co 0.5. Existing v1 runs (coarse and medium at the first two
  points, coarse at the third) are extended; the others are run with the v1
  protocol and then extended.
- Window: each run is taken to 60 cycles and averaged over the last 45. The
  window is accepted if the least-squares change across it, relative to its
  mean, is below 3% (the smallest mesh target); otherwise the run is extended
  by 15 cycles, at most twice, and the window stays the last 45 cycles.
- Standard error of each window mean by batch means: 9 batches of 5 cycles,
  se = sd(batch means) / sqrt(9). The standard error of a relative difference
  between two independent runs combines both.
- Reported for coarse against medium and medium against fine: the relative
  difference, its standard error, and whether it is resolved (more than 2
  standard errors). Where the three levels change monotonically
  (coarse - medium and medium - fine of the same sign), Richardson
  extrapolation gives the observed order p = ln(e_cm / e_mf) / ln(1.5) and the
  extrapolated value; otherwise it is not applied.
- The v1 gate (point estimates against the 3%, 5% and 3% targets) is
  re-evaluated unchanged on the long windows and reported next to the v1 value.
  New check: whether each coarse-against-medium difference that exceeds its
  target is resolved.
- Box-wide bias: the medium mesh, with the v1 protocol (up to 30 cycles,
  15-cycle window), at the E4 check points (8 checks, 7 distinct points: one
  point lies on both fronts) and at the first 8 points of the training Sobol
  design (seed 11; all 8 are usable v1 runs, and point 7 is the large-spacing
  mesh-study point, whose medium run is shared). For each output the log ratio
  medium / coarse is paired by point. The bias is called systematic if its
  mean differs from zero (t-test, p < 0.05) or if a linear regression of the
  log ratio on (log10 Re, L0/d, H/d) is significant (F-test, p < 0.05). If
  systematic, the correction is the regression if significant, else the
  mean; it is applied to every training and holdout target, the GPs are
  refitted, and the fronts, the spacing optimum and the power law are
  recomputed and compared with v1.
- Conclusions examined for mesh robustness: the likely part of front (b)
  (P(Pareto) >= 0.5) with median H/d 5.8 and L0/d 11.2; the spacing optimum,
  defined here (new, as v1 stated it only in words) as the median over the
  (Re, L0/d <= 18) grid lines of the H/d that maximises the GP mean of
  Nu_avg; and the power-law Re exponent 0.538.

**2. Thermal equilibrium of the gap.**
- Runs: the 9 E0 corner and centre runs and the E4 check points (15 distinct
  runs; the check point (100, 30, 2) is also an E0 corner).
- Each run is continued from its last state, one cycle at a time, until over
  the last 15 cycles |in - out| / in < 3% or |stored| / in < 1% (in: strip heat
  input, out: heat leaving through the slot inlet and lateral boundaries,
  stored: change of the heat content of the domain), with a cap of 150 cycles
  in total. A run that already meets the criterion over its last 15 v1 cycles
  is not continued and its drift is zero by definition.
- Equilibrated values: Nu_avg, Nu_0 and P* averaged over the last 15 cycles,
  standard error by batch means (5 batches of 3 cycles). Drift: equilibrated
  over v1 value minus 1, reported against Re and H/d with its standard error.
- New check (not replacing the v1 energy gate): the budget including stored
  heat, |in - out - stored| / in < 3% over the window.
- If |drift of Nu_avg| > 3% at any of these runs, an equilibration model is
  fitted on them: ln(y_eq / y_v1) = b * imbalance, through the origin, where
  imbalance = (in - out) / in over the v1 averaging window (available for
  every v1 run), one slope per output. It corrects every training and holdout
  target; E1 and E4 are evaluated once more with the corrected targets, and
  both versions are reported. Runs that reach the cap are included and
  flagged.

**3. Aperiodicity in the surrogates (no CFD).**
- Each run's relative standard error of the window mean by batch means
  (15-cycle windows: 5 batches of 3 cycles; 5-cycle periodic windows: the
  cycle values), floored at 0.1%. A second GP models ln(se^2) over the inputs;
  its mean gives each training point a fixed noise variance (in log-output
  units), added to the diagonal of the main GP, which keeps a white-noise term
  for residual misfit. Predictions for new runs add the second GP's noise at
  the new input.
- Reported against the homoscedastic v1 GPs: holdout R^2, 90% coverage, the
  fitted white noise, and the P(Pareto) maps of both fronts (number of likely
  points, their median H/d and L0/d, largest change of probability).
- R^2 of Nu_0 and P* against the noise ceiling, for both GPs.

**Bookkeeping.** v1 results stay in `results/`; v2 results go to `results/v2/`
and to new tables in `data/processed/v2/`. The README gets a v1 to v2 table.
Analyses added after seeing v2 results are labelled post hoc.

## v2 execution notes

- **Window drift test.** The mesh-study drift test is applied to the cycle-mean
  strip Nusselt number, Nu_avg, as the v1 trend test was.
- **Noise GP bound (post hoc, before any v2 CFD result).** A first fit of the
  ln(se^2) GP, with the white-noise bounds of the scalar GPs (at most 0.1 of
  the standardised output variance), interpolated the per-run estimates
  instead of smoothing them: with 5 batches, ln(se^2) of one run scatters by
  about 0.7 about its expectation, more than that bound allows. The noise GP
  alone uses an upper bound of 1.0 (`v2.hetero.noise_gp_noise_bounds`). This
  was decided after seeing the first fit of Section 3, and is labelled post
  hoc.
- **Shared machine.** During the v2 CFD, other jobs outside this project used
  about three of the four hardware threads for at least the first hours, so
  each solver process received about a third of a core, and the v2 runs took
  about three times longer per cycle than the v1 runs. The 24-hour budget is
  wall time and was not extended for this.
- **Run order changed (author's decision).** At the speed seen in the first
  minutes, the three fine-mesh runs, first in the planned order, would have
  used the whole budget and left the medium bias reruns and the equilibrium
  continuations unrun. The author chose to run the fine-mesh runs last: the
  coarse and medium long windows at the three points first (they show whether
  the v1 coarse-medium difference is resolved against the noise), then the
  medium bias reruns, then the equilibrium continuations, then the fine mesh
  (needed only for the Richardson extrapolation). The decision took effect
  4.5 hours into the budget; by then the fine-mesh runs had reached 19, 42 and
  12 cycles (mid point, periodic point, large spacing). They were stopped,
  not discarded, and are continued from their last whole cycle when their
  turn comes. The budget clock was not reset.
- **Interrupted runs.** Output that an interrupted solver call wrote beyond
  the last saved cycle is removed before a run is continued. The mid-point
  and large-spacing fine-mesh runs were interrupted during their v1-protocol
  stage, which keeps the strip profile of the latest cycle only, so Nu_0 is
  missing for their cycles before 19 and 12; for the mid-point fine run the
  Nu_0 window therefore holds 42 of the 45 cycles (cycles 19 to 60). Nu_avg
  and P* come from the function-object series and are complete. These two
  runs have no v1-protocol result.
- **Large-spacing point: same-window comparison (post hoc).** The medium-mesh
  run at (311.9, 18.6, 11.4) failed the window drift test at 60, 75 and 90
  cycles (its strip Nusselt number keeps falling slowly), so its planned
  window is cycles 46 to 90 while the coarse run's is 16 to 60. Comparing
  different windows mixes the drift into the mesh difference. After seeing
  this, the coarse run at that point was also continued to 90 cycles
  (outside the queue, about 20 minutes), and both meshes are additionally
  compared over identical windows (cycles 16 to 60 and 46 to 90). The planned
  comparison is reported as planned; the same-window comparisons are
  labelled post hoc.
- **Host restart.** At about 23:11 on 2026-12-06, 15.6 hours into the budget,
  the host (a WSL virtual machine) restarted and stopped the driver. The two
  equilibrium continuations in progress, at (446.7, 10.6, 6.0) and
  (188.4, 13.1, 6.25), were writing a cycle at that moment; the files of that
  write were left empty, and the previous cycle had already been removed, so
  neither run can be continued. Rerunning both from the start would have
  taken the processor time the fine-mesh runs need. Instead their per-cycle
  series up to the last cycle that finished before the restart (84 and 64
  cycles; heat closure 0.1% over the last cycles, as in the other runs) is
  stored with an `interrupted` flag (`sjc v2-salvage`), and they are reported
  as "not equilibrated (interrupted)". Raw run files were not edited; a line
  of NUL bytes that the restart left at the end of one run's cycle record is
  skipped when read. The fine-mesh runs, paused at their last saved cycle,
  were unaffected and were continued. The 27 minutes without a driver count
  against the budget.
- **Nu_0 over a short continuation.** The continuation at (100, 30, 2), whose
  v1 run was periodic after 15 cycles, balanced at cycle 21, so its 15-cycle
  window starts before the end of the v1 stage, where only the last cycle's
  strip profile was kept. Its equilibrated Nu_0 is the mean of the cycles of
  the window that have a profile (15 to 21); Nu_avg and P* use the whole
  window. This was found when the first analysis run stopped on the missing
  values; the rule is the one already used for the interrupted fine-mesh
  runs, and it changes only this run's Nu_0.
- **Host sleep.** The solver call for cycle 76 of the large-spacing fine-mesh
  run started at 08:12 on 2026-12-07 and was frozen with the host for about
  1.8 hours (OpenFOAM reports 104 s of processor time against 6504 s of wall
  time at 10:00). This counts against the budget, which ended at about 10:01;
  the run stopped by budget after that cycle.
- **Fine-mesh comparisons (post hoc).** After the fine-mesh results were seen,
  two things were added. The coarse mesh is also compared directly with the
  fine mesh, because the medium-to-fine differences at the aperiodic points
  did not shrink, so the planned adjacent pairs alone understate the error of
  the production mesh. The README quotes a Richardson extrapolated value only
  where the observed order is at least
  `v2.mesh_study.richardson_min_order` (1): at the periodic point Nu_avg
  changes by almost the same amount at both refinements (observed order
  0.05), and the extrapolation would give Nu_avg 11.4 against 6.74 to 6.92
  on the three meshes, which reflects the method breaking down, not a mesh
  error. All values,
  including that one, are listed in `docs/RESULTS_SUMMARY.md`.
- **CFD time used.** The last solver call started before the deadline and
  finished at 10:07:51 on 2026-12-07, so 24.1 of the 24 budget hours were
  used; the reported figure is not capped at the budget.
