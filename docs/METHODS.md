# Methods

All numbers used by the code are in `configs/default.yaml`. Every choice not
fixed by the specification, and every deviation, is in `docs/DECISIONS.md`.

## 1. Problem

A two-dimensional (planar) synthetic jet issues from a slot of width d = 1 mm
in an orifice plate and impinges on a parallel target wall a distance H away.
A strip of width w = 4d on the target wall, centred under the slot, is held at
T_h = T_inf + 20 K; the rest of the target wall, the orifice plate and the
slot walls are adiabatic. The domain spans |x| <= 20d; its lateral ends are
open to ambient air at total pressure zero and T_inf = 25 degC.

The actuator cavity and diaphragm are not modelled. A uniform velocity
u(t) = U_max sin(2 pi f t) normal to the inlet is prescribed at the bottom of
a slot channel of length 5d, so the net mass flux over a cycle is zero.

### Dimensionless groups

- U0 = U_max / pi = L0 f, the stroke length per period, with L0 = U_max / (pi f)
  the fluid column blown out per cycle (Smith and Glezer 1998).
- Reynolds number Re = U0 d / nu, in [100, 1000].
- Dimensionless stroke length L0/d = U0 / (f d), in [5, 30].
- Jet-to-wall spacing H/d, in [2, 12].
- Derived: Strouhal number Sr = f d / U0 = d / L0, and Stokes number
  S = (2 pi f d^2 / nu)^(1/2) = (2 pi Re / (L0/d))^(1/2).
- Prandtl number Pr = nu / alpha = 0.71 (air), held fixed.

**Formation criterion.** Holman et al. (2005) give 1/Sr = Re_Ubar / S^2 > K,
with Ubar = 2 U0 the exit velocity averaged over the blowing half-cycle and
K about 1 for slot jets. In the variables above this is L0/d > pi K. The
whole box satisfies it; the ratio is reported for every run.

### Outputs

- Nu_avg: cycle- and strip-averaged Nusselt number, Nu = q d / (k (T_h - T_inf)),
  with q the wall heat flux into the fluid.
- Nu_0: cycle-averaged local Nusselt number at x = 0.
- Nu(x): cycle-averaged local Nusselt number on 81 points over the strip,
  |x| <= 2d (zero by definition on the adiabatic wall outside the strip).
- P_hyd: time-averaged power per unit span delivered to the fluid at the slot
  inlet, P_hyd = -integral of (p + rho |u|^2 / 2) u . n dA, with n the outward
  normal; P* = P_hyd / (rho U0^3 d).

## 2. CFD model

OpenFOAM 12, `foamRun -solver incompressibleFluid`, laminar, constant
properties. Temperature is a passive scalar, solved after each time step by
the `scalarTransport` function object with diffusivity nu / Pr. This is the
constant-property problem with negligible viscous heating (Eckert number
Ec -> 0). It was preferred to the compressible `fluid` solver, whose energy
equation contains kinetic-energy terms without viscous dissipation, which at
Re = 1000 (Ec about 0.1) would make Nu depend on Ec.

Discretisation: second-order backward time stepping, PISO with two pressure
correctors, linear-upwind convection for velocity and temperature, central
differences elsewhere, adaptive time step at a maximum Courant number
(0.5 or 0.25).

Mesh: block-structured, symmetric about x = 0, with uniform cells of size
d/n_slot across the slot and the strip (|x| <= 2d), geometric growth (ratio at
most 1.1) outward, and refinement to 0.25 d/n_slot at the target wall
(`src/sjc/mesh.py`). Levels n_slot = 12, 18, 27.

Wall heat flux: the strip integral of grad(T) . S, whose normal component is
the patch snGrad. The local profile uses the per-cycle mean of the same field
(`fieldAverage`), averaged over the last five cycles.

Run protocol (`src/sjc/simulators/openfoam.py`): the solver is advanced one
period per call. After each call the cycle-mean strip Nusselt number is
computed. The run stops when its last three successive relative changes are
each below 1%, after at least 15 cycles (`periodic` regime); outputs are then
averaged over the last five cycles. Most of the box turned out to be
aperiodic in 2D, so runs that have not met this test by cycle 30 are treated
as statistically stationary (`aperiodic` regime): outputs are averaged over the
last 15 cycles, with the cycle-to-cycle standard deviation, lag-1
autocorrelation and standard error of the mean reported. Such a run is used if
the least-squares trend of the cycle-mean strip Nusselt number over its window
is below 1% per cycle, and excluded otherwise (docs/DECISIONS.md).

## 3. Verification (E0)

1. **Thermal setup.** Fully developed laminar flow between parallel
   isothermal plates (parabolic inlet profile, Re_Dh = 200, Peclet 142, both
   walls at T_h). Nu_Dh = q Dh / (k (T_w - T_b)) at 10 and 15 gaps from the
   inlet, against 7.541 (Shah and London 1978). Same solver, scalar transport
   and flux extraction as the jet case.
2. **Mesh and time step** at the box centre (Re = 316.2, L0/d = 17.5,
   H/d = 7): coarse and medium meshes at Co 0.5 and the coarse mesh at
   Co 0.25, against targets of 3% (Nu_avg), 5% (Nu_0) and 3% (P*). Because the
   flow is aperiodic there, the same study was repeated (post hoc) at
   Re = 316.2, L0/d = 17.5, H/d = 2, where it is periodic. The campaign used
   the coarse mesh (12 cells across the slot) at Co 0.5; the coarse mesh fails
   the Nu_0 target at the periodic point (docs/DECISIONS.md).
3. **Conservation.** Net slot mass flux over a cycle against the blown volume;
   strip heat input against the heat leaving through the open boundaries over
   the averaging window (the closure including stored heat is also reported).
4. **Corners and centre** of the box: runtime, periodic convergence, jet
   formation, and the trend of Nu_avg with Re at fixed L0/d and H/d.

## 4. Design and surrogates (E1)

32 scrambled Sobol points over (log10 Re, L0/d, H/d) for training and 10 from
a different seed for the holdout (downscaled from 40 and 12 for the compute
budget). Gaussian processes (constant times Matern
5/2 with one length scale per input, plus white noise; maximum marginal
likelihood with restarts) model log Nu_avg, log Nu_0 and log P*. Inputs are
scaled with the fixed box, outputs standardised.

Field surrogate: principal components (POD) of the Nu(x) profiles, keeping the
fewest modes that carry at least 99% of the variance, with one GP per
retained coefficient. Its variance is the sum over modes of the coefficient
variance times the squared mode.

Gates on the holdout: R^2 >= 0.95 for each scalar (original scale), median
relative L2 error of Nu(x) <= 5%, and 90% interval coverage between 75% and
100%. If a gate fails, 8 points are added where the summed predictive variance
is largest and the models refitted, at most twice. Post hoc, the R^2 a perfect
predictor would reach given each holdout run's own sampling error is reported
as a noise ceiling.

## 5. Interpretation (E2)

- Snapshot POD (method of snapshots) of the velocity field over 32 phases of
  one cycle in the periodic state, for three runs (Re = 125, 316.2, 800 at
  L0/d = 17.5, H/d = 7), over |x| <= 8d, with cell areas as weights. Reported:
  energy against mode number, modes for 90% and 99%, and the first four
  modes.
- Power law Nu_avg = C Re^a (L0/d)^b (H/d)^c by least squares in log space on
  the training runs, with t-based 95% intervals of the exponents and the
  holdout R^2. The exponent a is compared with 0.5, the laminar stagnation-flow
  value (Nu ~ Re^(1/2)).

## 6. Generalisation (E3)

Leave-one-condition-out on the training runs: train on H/d <= 8 and test on
H/d > 8; train on Re <= 500 and test on Re > 500. For each: RMSE of the GP and
of the power law on the held-out region, and the GP 90% coverage there.

## 7. Multi-objective design (E4)

GP means on a 41^3 grid over (log10 Re, L0/d, H/d). Front (a): maximise Nu_avg,
minimise P*. Front (b): maximise Nu_avg, minimise Pi = P* Re^3 =
P_hyd d / (rho nu^3), which is proportional to the dimensional power for a
fixed fluid and slot width. For each front, grid points that could be
non-dominated within three standard deviations are kept as candidates, 200
joint posterior samples of the two GPs are drawn there, and the probability
of Pareto-optimality is the fraction of samples in which a candidate is
non-dominated. Four points spread along each mean front are run with CFD (all
eight in one batch; a check point that coincides with an earlier run, such as
an E0 corner, reuses its cached result, which was never used for fitting). Gate: CFD Nu_avg and P* each inside the GP 95% predictive interval or
within 5% of the GP median.

## 8. Sensitivity (E5)

Sobol first-order (S1) and total (ST) indices of Nu_avg and P* (GP means), over
the box with log10 Re uniform, by the Saltelli scheme in SALib with
N = 4096 base samples and bootstrap confidence intervals.

## 9. Post hoc analyses

Added after seeing results and labelled as such where they are reported:
the periodic-point repeat of the mesh and time-step study; the R^2 noise
ceiling of E1; the regime statistics against spacing (Spearman correlation of
the profile asymmetry with H/d, cycle-to-cycle scatter below and above
H/d = 6); and the location (slot, jet axis, near target wall) and dominant
frequency of the energy of each flow-POD mode.

## 10. Second pass (v2)

The v2 pass answers the two v1 failures that matter most for a reader: the
mesh comparison at the mid point and the heat balance of the gap. It reuses
every v1 run; a v1 run is continued from its last saved cycle, and its v1
result is kept unchanged. All settings are in the `v2` block of
`configs/default.yaml`, fixed before any v2 run (docs/DECISIONS.md, "v2 plan").
Every v1 gate is re-reported with its v1 target; new checks are labelled new.

**Mesh error against cycle-to-cycle noise.** At the mid point
(316.2, 17.5, 7), the periodic point (316.2, 17.5, 2) and a large-spacing
aperiodic point (311.9, 18.6, 11.4), runs on the coarse, medium and fine
meshes (12, 18 and 27 cells across the slot) are taken to 60 cycles and
averaged over the last 45. A window is accepted if the least-squares change of
Nu_avg across it is below 3% of its mean, else the run is extended by 15
cycles (at most twice). The standard error of a window mean is estimated by
batch means: 9 batches of 5 cycles, se = sd(batch means) / 3. Two meshes are
compared by the relative difference of their window means and its standard
error; a difference is resolved if it exceeds 2 standard errors. Where the
three levels change monotonically, Richardson extrapolation gives the observed
order p = ln(e_cm / e_mf) / ln(1.5) and the mesh-converged value; it is not
applied where the differences grow under refinement (p <= 0). Post hoc, the
coarse mesh is also compared directly with the fine mesh, and the README
quotes an extrapolated value only where p is at least 1.

**Mesh bias over the box.** The medium mesh is run with the v1 protocol at
the E4 check points and at the first 8 points of the training design, and
paired with the coarse v1 runs. The log ratio medium / coarse is tested against
zero (t-test) and against a linear trend in (log10 Re, L0/d, H/d) (F-test),
each at the 5% level. If either is significant, the fitted correction is
applied to every training and holdout target and the GPs, fronts, spacing
optimum and power law are recomputed.

**Thermal equilibrium.** The E0 corner and centre runs and the E4 check runs
are continued until, over the last 15 cycles, the strip heat input and the
heat leaving the open boundaries agree within 3%, or the change of stored heat
is below 1% of the input, with a cap of 150 cycles. The equilibrated outputs
are 15-cycle means (batch means, 5 batches of 3 cycles), and the drift is
their ratio to the v1 value. A new check requires the budget including stored
heat, in - out - stored, to close within 3% of the input. If Nu_avg drifts by
more than 3% at any of these runs, the drift is modelled as
ln(y_eq / y_v1) = b (in - out) / in, with the v1 imbalance of each run, and the
corrected targets are used to evaluate E1 and E4 once more. A run that
balances within a few cycles after its v1 end has its Nu_0 mean taken over the
cycles of the window for which the strip profile was kept (the v1 protocol
keeps it for the last cycle only). A run that cannot be continued because its
saved state was lost is reported with the cycles it completed, as "not
equilibrated (interrupted)".

**Heteroscedastic GPs.** Each run's relative standard error is estimated by
batch means over its v1 window (5 batches of 3 cycles for the 15-cycle
windows; single cycles for the 5-cycle periodic windows), floored at 0.1%. A
GP on ln(se^2) smooths these estimates; its mean gives each training point a
fixed noise variance in the log-output GP, which keeps a fitted white-noise
term for the remaining misfit. A prediction for a new run adds the smoothed
noise at the new input.

**Spacing optimum.** For each grid line of fixed Re and L0/d <= 18 of the E4
grid, the H/d that maximises the GP mean of Nu_avg; reported as the median and
quartiles over the lines (a definition added in v2; v1 stated the optimum in
words).
