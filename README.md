# Synthetic-jet impingement cooling: interpretable surrogates and multi-objective design

A 2D unsteady CFD model (OpenFOAM 12) of a synthetic jet cooling an isothermal
heated strip, run over the dimensionless box Re, L0/d, H/d, with Gaussian-process
and power-law surrogates for cooling and actuation power, POD of the flow and of
the Nusselt profile, and a Pareto front of cooling against power checked by
fresh CFD. Every number below is generated from `results/summary.json`.

## Motivation

A synthetic jet is formed from the surrounding fluid by an oscillating
diaphragm, so it adds momentum with zero net mass flux; aimed at a hot spot it
gives localised cooling without ducting. At fixed geometry its behaviour is set
by a few dimensionless groups: the Reynolds number Re = U0 d / nu, the stroke
length L0/d (the inverse Strouhal number) and the jet-to-wall spacing H/d.
Each operating point needs an unsteady simulation run to a periodic (or
statistically stationary) state, so a design search needs surrogates. For the
surrogates to be useful in design they must state their uncertainty, be tested
outside their training data, and be read against the flow physics rather than
used as black boxes.

## Headline result

![Pareto fronts](results/figures/fig7_pareto.png)

Cooling (strip-averaged Nusselt number) against actuation power, with the
probability that each design is Pareto-optimal under the GP posterior and the
fresh CFD checks. (a) uses P* = P_hyd / (rho U0^3 d) as specified; (b) uses
Pi = P* Re^3 = P_hyd d / (rho nu^3), which is proportional to the dimensional
power for a fixed fluid and slot width.

### Gates

| Exp. | Check | Target | Value | Status |
|---|---|---|---|---|
| E0 | channel Nu_Dh vs 7.54 | < 2% | 0.006% | pass |
| E0 | mid point: mesh coarse vs medium, Nu_avg | < 3% | 4.97% | FAIL |
| E0 | mid point: mesh coarse vs medium, Nu_0 | < 5% | 6.42% | FAIL |
| E0 | mid point: mesh coarse vs medium, P* | < 3% | 5.78% | FAIL |
| E0 | mid point: Co 0.5 vs 0.25, Nu_avg | < 3% | 2.17% | pass |
| E0 | mid point: Co 0.5 vs 0.25, Nu_0 | < 5% | 3.17% | pass |
| E0 | mid point: Co 0.5 vs 0.25, P* | < 3% | 9.53% | FAIL |
| E0 | periodic point, post hoc: mesh coarse vs medium, Nu_avg | < 3% | 1.38% | pass |
| E0 | periodic point, post hoc: mesh coarse vs medium, Nu_0 | < 5% | 9.68% | FAIL |
| E0 | periodic point, post hoc: mesh coarse vs medium, P* | < 3% | 1.83% | pass |
| E0 | periodic point, post hoc: Co 0.5 vs 0.25, Nu_avg | < 3% | 0.03% | pass |
| E0 | periodic point, post hoc: Co 0.5 vs 0.25, Nu_0 | < 5% | 1.20% | pass |
| E0 | periodic point, post hoc: Co 0.5 vs 0.25, P* | < 3% | 0.21% | pass |
| E0 | slot net mass flux / stroke volume (worst run) | < 0.1% | 0.0007% | pass |
| E0 | strip heat in vs open-boundary heat out (worst run) | < 3% | 100.00% | FAIL |
| E0 | corners: usable (periodic, or trend < 1% per cycle) | all 9 | 7 of 9 | FAIL |
| E0 | corners: jet formation (Holman) | all | all | pass |
| E0 | corners: Nu_avg increases with Re | 4 of 4 | 4 of 4 | pass |
| E0 | corners: run wall time | <= 25 min | max 62.7 min | FAIL |
| CFD | campaign runs excluded (trend test) | reported | 4 of 45 | n/a |
| E1 | holdout R2 Nu_avg | >= 0.95 | 0.968 | pass |
| E1 | holdout R2 Nu_0 | >= 0.95 | 0.884 | FAIL |
| E1 | holdout R2 P* | >= 0.95 | 0.779 | FAIL |
| E1 | 90% coverage Nu_avg (8 points, coarse) | 75% to 100% | 75% | pass |
| E1 | 90% coverage Nu_0 (8 points, coarse) | 75% to 100% | 100% | pass |
| E1 | 90% coverage P* (8 points, coarse) | 75% to 100% | 75% | pass |
| E1 | Nu(x) median relative L2 error | <= 5% | 5.72% | FAIL |
| E4 | front (a) CFD checks within GP 95% or 5% | 4 of 4 | 3 of 4 | FAIL |
| E4 | front (b) CFD checks within GP 95% or 5% | 4 of 4 | 3 of 4 | FAIL |

## Findings

1. **The confined 2D jet is mostly aperiodic.** 46 of 68 runs did not
   reach a periodic state within thirty cycles. Their cycle-mean strip Nusselt
   number scatters from cycle to cycle by a median 8% (up to
   26%), which leaves a median standard error of
   2.3% on a fifteen-cycle mean. The periodic runs sit at small
   spacing (median H/d 4.0, against 7.9 for the aperiodic
   runs; 8 of the 12 runs with H/d <= 3 are periodic). In the snapshots
   (Figure 2) the jet column and its vortex pair deflect sideways from cycle to
   cycle and interact with two large counter-rotating cells that fill the gap.
   Post hoc: the left-right asymmetry of the Nu(x) profile grows with spacing
   (Spearman rank correlation 0.34, p = 0.009), and the
   cycle-to-cycle scatter has a median of 1.4% for H/d below 6
   against 9.3% above.
   This is a property of the 2D model (see Limitations); it set the run
   protocol and limits the accuracy of every surrogate below.
2. **The gap warms slowly, and the jet re-ingests warm fluid.** Over the
   averaging window the heat leaving through the open boundaries matched the
   strip input within 3% in only 9 of 68 runs (median mismatch
   14%); the discrete budget closes once the stored heat is counted. At
   low Re the whole gap fills with fluid at about a fifth of the strip excess
   temperature, and the fluid drawn into the slot during suction is warm
   (Figure 2). Mass is conserved to 5.9e-06 of the stroke volume.
3. **Surrogates.** On the holdout (8 runs; 44 training runs after adding
   14 at the largest predictive variance) the GP reaches R^2 = 0.968
   for Nu_avg, 0.884 for Nu_0 and 0.779 for P*; only Nu_avg meets
   the 0.95 target. The 90% intervals cover 75%, 100% and
   75% of the holdout points. Post hoc: given each holdout run's
   own sampling error, a perfect predictor would score R^2 of about
   0.996 for P*, so the shortfall is model error, not holdout noise.
   P* varies only between 4.6 and 10.5 over the box, so errors of
   a few per cent cost much R^2; Nu_0 also carries the mesh error of the
   stagnation point. One surrogate evaluation takes 1.1e-03 s against a
   median CFD run of 19 min (a ratio of 1.0e+06).
4. **The Nusselt profile is low-dimensional.** 4 POD modes keep
   99.59% of the variance of the Nu(x) profiles. Mode 1 is close to a
   uniform shift (the strip mean), mode 2 a centre-peaked shape, mode 3 the
   strip-edge behaviour. The POD-GP field surrogate has a median relative L2
   error of 5.7% on the holdout (target 5%; largest 22%).
5. **The flow is low-dimensional within a cycle.** Snapshot POD of the velocity
   over one cycle needs 3 to 4 modes for 90% of the fluctuation energy and
   11 to 15 for 99% (Re = 125 to 800). Reading of the first four modes
   (post hoc, from where their energy lies and their dominant frequency):
   mode 1 oscillates at the actuation frequency and carries 42% to
   65% of its energy in the slot channel: it is the blowing and suction
   itself. Mode 2, also at the actuation frequency, has little energy in the
   slot and is spread over the gap, with up to 22% within 1.5d of the
   target wall: the response of the recirculation cells and the wall flow to
   each stroke. Modes 3 and 4 oscillate at twice the actuation frequency; at
   Re = 125 they hold 44% and 26% of their energy within d of the axis,
   which is the signature of the vortex pair convected along the axis, while
   at Re = 800 this falls to 10%, consistent with a deflected, wandering
   jet column. One cycle of an aperiodic flow is a short record, so these
   counts describe the phase-resolved structure, not the cycle-to-cycle
   variability.
6. **Power law.** Nu_avg = 0.337 Re^0.538 (L0/d)^0.004 (H/d)^-0.035, with
   95% intervals [0.485, 0.590], [-0.068, 0.076] and
   [-0.108, 0.037]. The Re exponent is consistent with the laminar
   stagnation-flow value 1/2 (boundary-layer thickness scaling as Re^(-1/2));
   the stroke length and spacing exponents are not distinguishable from zero,
   because their effect is not monotone (finding 8). Holdout R^2 is 0.899 for
   the power law against 0.968 for the GP.
7. **Extrapolation.** Trained on H/d <= 8 and tested on H/d > 8, the GP's mean
   absolute relative error is 11% against 28% for the power law;
   its predictive standard deviation grows 19-fold outside the data and its
   90% intervals cover 100% of the test points. Trained on Re <= 500 and
   tested above, the errors are 6% and 12%, coverage
   100%. The GP's uncertainty grows honestly; the power law cannot
   represent the non-monotone spacing effect and errs most when extrapolating in H/d.
8. **Pareto fronts and the cooling-per-power region.** Against P* (front a),
   every non-dominated design lies at the largest Re of the box, because P*
   falls and Nu rises with Re; P* hides the U0^3 growth of the power. Against
   the dimensional power Pi = P* Re^3 (front b), the front spans the whole Re
   range and its likely part (probability of optimality >= 0.5, 129 grid points)
   has a median H/d of 5.8 and L0/d of 11.2: at any power
   level, the best cooling comes from moderate spacing and moderate stroke
   length, with Re setting the power. In the GP, Nu_avg at fixed Re and
   L0/d up to about 18 rises from H/d = 2 to a maximum near H/d = 4 to 6 and
   falls beyond, while P* changes little. A cautious reading, tied to the E2
   evidence: at small spacing the confined gap is short and the jet re-ingests
   warm fluid, so no potential-core-like advantage appears at small H/d; at
   large spacing the jet column and vortex pair deflect and wander (aperiodic
   regime, larger left-right asymmetry, finding 1), which spreads the
   impingement and lowers the strip average. Between the two, the vortex pair
   still arrives on the axis (modes 3 and 4 in finding 5) with the gap long
   enough to limit re-ingestion. These are interpretations of correlations in
   a 2D model, not tested mechanisms. CFD checks: Nu_avg was inside the GP 95% interval at all
   8 check points; P* missed the interval (and the 5% band) at one point of each
   front, so the specified gate (all four points) fails on both fronts.
9. **Sensitivity.** Re dominates both outputs (total Sobol index
   0.92 for Nu_avg, 0.86 for P*). For Nu_avg, H/d is second
   (ST 0.10, S1 0.06) and L0/d acts mainly through interactions; for P*,
   L0/d and H/d have similar totals (0.14 and 0.11).

## What was done

See `docs/METHODS.md` for the full description and `docs/DECISIONS.md` for every
choice and deviation. In short:

- **CFD.** 2D planar, full domain |x| <= 20d, slot width
  d = 1 mm, slot channel 5d long with a
  prescribed sinusoidal inlet velocity, heated strip 4d wide at
  20 K above ambient, open lateral boundaries. Laminar incompressible flow
  with temperature as a passive scalar (constant properties, Pr = 0.71).
  Production mesh: 12 cells across the slot; maximum Courant number
  0.5.
- **Run protocol.** One actuation period per solver call; stop when the
  cycle-mean strip Nusselt number changes by less than the specified tolerance
  over three cycles, otherwise treat the run as statistically stationary and
  average over a longer window (the flow is aperiodic over much of the box).
- **Verification (E0)** against the laminar channel value Nu_Dh = 7.54, a mesh and
  time-step study, mass and heat balances, and the corners of the box.
- **Surrogates (E1)**: GPs on log Nu_avg, log Nu_0 and log P*, and a POD-GP model of
  the local Nusselt profile, validated on a separate holdout design.
- **Interpretation (E2)**: snapshot POD of the velocity field and a power-law
  correlation. **Generalisation (E3)**: leave-one-condition-out tests.
  **Design (E4)**: Pareto fronts with posterior probability of optimality and CFD
  checks. **Sensitivity (E5)**: Sobol indices.

## Reproduce

Prerequisites: Linux and `uv` (it installs Python `3.11`); OpenFOAM `12`
(openfoam.org) only to rerun CFD cases that are not in the committed cache.

```bash
make test      # unit and integration tests, no OpenFOAM
make report    # figures, results/summary.json, README and RESULTS_SUMMARY
make all       # E0 to E5 and the report; parsed CFD results are cached
```

Parsed CFD results are committed under `data/processed/`, so `make all` on a
fresh clone reproduces every number and figure without OpenFOAM (checked from a
clean clone with OpenFOAM disabled); only the measured surrogate evaluation
time changes from run to run. Measured CFD
wall times (3 concurrent serial runs on a 2-core, 4-thread laptop CPU):

| Split | Runs | Median, min | Max, min | Total, h |
|---|---|---|---|---|
| train | 32 | 20.8 | 49.7 | 11.7 |
| holdout | 10 | 20.0 | 37.8 | 3.5 |
| snapshot | 3 | 21.7 | 25.7 | 1.1 |
| added1 | 8 | 12.2 | 65.6 | 3.2 |
| added2 | 8 | 17.0 | 56.9 | 3.6 |
| check_a | 4 | 17.2 | 28.2 | 1.3 |
| check_b | 4 | 14.1 | 16.8 | 1.0 |

## Limitations

- **2D planar flow.** Real synthetic jets above a few hundred Reynolds number
  are three-dimensional and become turbulent; 2D vortex pairs are more coherent
  and interact more strongly with the walls than vortex rings or 3D structures
  do. The cycle-to-cycle variability found here is a property of the 2D model
  and should not be taken as a quantitative prediction of 3D behaviour. Above
  roughly Re = 300 the Nusselt numbers are those of a 2D idealisation.
- **Aperiodic flow and the run protocol.** 5 of the
  9 E0 corner and centre runs, and most campaign runs, never reached a periodic
  state. Their outputs are 15-cycle window means with sampling standard errors
  of a few per cent, which limits the attainable holdout accuracy, mostly for
  P* and Nu_0. The specified periodic criterion was replaced for such runs by a
  trend test with the same tolerance (docs/DECISIONS.md).
- **Thermal equilibrium of the confined gap.** Heat leaves the domain only
  through the lateral boundaries 20d away, and the jet re-ingests warmed
  fluid near the slot during suction. Within the simulated cycles the strip heat
  input and the heat leaving the open boundaries did not balance (worst E0 run:
  100%), and slow downward trends of Nu remain in some runs. The
  reported Nusselt numbers are therefore those reached within at most thirty
  cycles, not those of a fully equilibrated gap; the long-time values are
  likely somewhat lower where re-ingestion matters.
- **Prescribed slot velocity.** A uniform sinusoidal velocity is imposed at the
  bottom of a slot channel 5d long; the cavity, diaphragm and their
  dynamics are not modelled.
- **Isothermal strip,** not a conjugate source with spreading in a solid.
- **Constant properties** and negligible viscous heating (passive-scalar
  temperature).
- **P_hyd is a hydrodynamic proxy:** the net rate of work done on the fluid at
  the slot-channel inlet, not electrical power, and blind to actuator losses.
- **Mesh checked at two points, one of them noise-free,** and with two levels only: Nu_avg and P* passed
  at the periodic check point, Nu_0 did not (coarse against medium mesh); the
  production mesh is the coarse level by a budget decision.
- **A three-parameter box** at fixed slot geometry, Prandtl number, strip width
  and domain width.

## Next steps

- 3D large-eddy simulation at selected points of the front, to measure how much
  of the 2D cycle-to-cycle variability and of the Nusselt numbers survive in 3D.
- Conjugate heat sources (a spreader and a heat-flux boundary) instead of an
  isothermal strip, reporting the peak source temperature.
- Crossflow and multiple jets.
- A lumped-element actuator model (diaphragm, cavity compliance, orifice
  inertance and losses) mapping drive amplitude and frequency to U_max, to show
  which part of the (Re, L0/d) box an actuator can reach and to relate P_hyd to
  electrical power.
- Experimental data (PIV for the velocity field and its POD, IR thermography
  for Nu(x)) in the same surrogate framework, with the GP noise term separating
  measurement and cycle-to-cycle scatter.
- Closed-loop control of the actuation using the reduced-order description.

## References

- Berkooz, G., Holmes, P. and Lumley, J. L. (1993). The proper orthogonal decomposition in the analysis of turbulent flows. *Annual Review of Fluid Mechanics* 25, 539-575. doi:10.1146/annurev.fl.25.010193.002543
- Glezer, A. and Amitay, M. (2002). Synthetic jets. *Annual Review of Fluid Mechanics* 34, 503-529. doi:10.1146/annurev.fluid.34.090501.094913
- Holman, R., Utturkar, Y., Mittal, R., Smith, B. L. and Cattafesta, L. (2005). Formation criterion for synthetic jets. *AIAA Journal* 43(10), 2110-2116. doi:10.2514/1.12033
- Pavlova, A. and Amitay, M. (2006). Electronic cooling using synthetic jet impingement. *Journal of Heat Transfer* 128(9), 897-907. doi:10.1115/1.2241889
- Persoons, T., McGuinn, A. and Murray, D. B. (2011). A general correlation for the stagnation point Nusselt number of an axisymmetric impinging synthetic jet. *International Journal of Heat and Mass Transfer* 54(17-18), 3900-3908. doi:10.1016/j.ijheatmasstransfer.2011.04.037
- Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. doi:10.7551/mitpress/3206.001.0001
- Saltelli, A., Annoni, P., Azzini, I., Campolongo, F., Ratto, M. and Tarantola, S. (2010). Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index. *Computer Physics Communications* 181(2), 259-270. doi:10.1016/j.cpc.2009.09.018
- Shah, R. K. and London, A. L. (1978). *Laminar Flow Forced Convection in Ducts*. Academic Press. doi:10.1016/C2013-0-06152-X
- Smith, B. L. and Glezer, A. (1998). The formation and evolution of synthetic jets. *Physics of Fluids* 10(9), 2281-2297. doi:10.1063/1.869828
- Sobol', I. M. (2001). Global sensitivity indices for nonlinear mathematical models and their Monte Carlo estimates. *Mathematics and Computers in Simulation* 55(1-3), 271-280. doi:10.1016/S0378-4754(00)00270-6
- Akber, S., DeGroot, C. T. and Siddiqui, K. (2023). Numerical investigation of thermo-fluid behaviour in a channel with PCM-filled columns. *International Journal of Thermal Sciences* 191, 108354. doi:10.1016/j.ijthermalsci.2023.108354

<!-- Acknowledgements and tooling note: to be written by the author -->
