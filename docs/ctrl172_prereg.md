# CTRL-172 pre-registration: cross-simulator transfer (Crazyflow cf21B_500)

**STATUS: DRAFT for review by the `experiment-design` specialist. Not frozen. No scoring run may start before it is
signed.** Design and decisions: `docs/ctrl172_cross_sim_check.md` (D1-D7 approved by Luiz 20/12/2026; §8 =
implementation status). Spec: `experiments/controller/ctrl172_crossflow.yaml`. Runner:
`python -m wnn.control_bench.crossflow.score`.

## 1. Question

Does the WNN controller's standing survive a change of simulator, i.e. a plant implemented and identified by another
lab, flown without retraining? The classical rivals have no training, so their home→foreign change measures pure plant
mismatch. That change is the yardstick for the WNN's change.

Claim scope: cross-implementation and cross-parameter transfer on the same vehicle class, in simulation. It is not
sim-to-real evidence (cross-sim doc §6 risk 5).

## 2. Frozen inputs (to be filled at sign-off)

| item | value |
|---|---|
| Crazyflow | commit `9e85b645e20def1cce7c7da840e8bd6d2fe4b487` (crazyflow 0.4.0), `cf21B_500`, `Dynamics.first_principles`, `Control.rotor_vel`, default integrator, `freq` = 1000 Hz, CPU |
| our code | branch `ctrl172-crossflow` at the sign-off commit, controller ABI 109 (after the DWC rebase: the rebased commit) |
| bridge rules | D3: our rate loop decides pass/fail; D4: nominal-mass collective anchor (already the base run's and the rivals' TEST setting); D5: `rpm = pwm'·rpm_max` after the '+'→X remix, their thrust curve untouched; D6: all-in applied relative to THEIR nominal parameters (mass, J / torque scale, per-motor curves × wear, rotor dynamics × T_nom/T_ep, pwm floor); our sensors and latency in both simulators (disclosed) |
| home gate | must pass on the sign-off commit: cargo `ctrl172_flight_stack_tests` + `tests/test_ctrl172_flight_stack.py` (bit-exact) + `tests/test_ctrl172_crazyflow_signs.py` |

## 3. Cells, controllers, tasks, episodes

- **Cells.** X1 = `all` on Crazyflow; H1 = `all` on our plant, through the same stack, so H1 equals the standard
  all-in read bit for bit; X0s = `nom` on Crazyflow, 10 units. Report-only: X0 (truth sensors) if Luiz adds the cell,
  H2 (`cf21B_crazyflow` preset at home), arm B (their Mellinger body-rate loop), their Mellinger outside anchor.
- **Controllers.** WNN TWTMMG s1-s5; THE comparator MPCOF eq-info TUNED + alt-I pi (`mpcofB88`); MPCOF row A; PID;
  LQI; the MLP head; SF-PPO. **Open for experiment-design:** the paper plan (CTRL-167) moves to n = 30 fresh seeds.
  Decide whether CTRL-172 flies n = 5 (the adopted base's seeds) now and n = 30 when that set exists, or waits.
- **Tasks.** hold 10 s; figure-8 T = 15 / 5.5 / 3.5 s, 1 s ramp + 4 laps (the standard track read).
- **Episodes.** The 35 TEST units × 100 episodes for X1 / H1 (identical episodes and draws in both: paired); X0s
  10 units × 100.

## 4. Metrics (all Rust reductions; Python only aggregates)

The standard columns: hold succ % and err / steady / pos; per-T trk succ % at the frozen bars 5.25 / 8.63 /
17.14°, RMSE xy. They are built from the run records (`episode_scores`, `track_sinks`, `fail_flat`, `lit_flat`) by
the existing summarisers (`wnn.control.tracking.summarize_sink`, `scoring/lit.py`). The table builder must
reproduce the standard all-in numbers from the H1 records before any X1 number is read (gate G-H1).

## 5. Pass criteria (from cross-sim doc §5.5; thresholds and inference to be set by experiment-design)

- **P1 (no simulator overfit).** On X1 vs H1, the WNN's change in hold succ % and in each T's trk succ % is no worse
  than the worse of PID's and MPCOF B88's changes, on at least 4 of 5 seeds. err and pos are read on the whole vector.
- **P2 (ranking preserved).** The WNN's standing against PID, LQI, MLP and MPCOF B88 on the standard columns keeps
  its home direction.
- **P3 (no new failure mode).** No crash class appears in X1 that is absent in H1, for example an altitude runaway
  from the anchor deficit (their hover thrust at our nominal pwm is about 10.8 % short).
- A FAIL is reported as a finding, never dropped. Report-only cells are context and never enter P1-P3.

**For experiment-design to decide:** the paired-difference statistic and its unit (seed vs unit), whether "no worse"
needs a tolerance, whether P2 needs a test or a sign count, and the multiplicity across 4 tasks × several columns.

## 6. Known confounds and how they are handled

1. **Rotor lag.** Their identified τ of 57-62 ms sits at or beyond our training range. Any T = 3.5 loss is
   checked against H2 first.
2. **T/W floor.** `all` floors T/W on OUR thrust. On their plant some accepted episodes fall below 1.44. The draft
   keeps the paired episodes and discloses the count. Decision pending with Luiz (cross-sim doc §8.6).
3. **Wear mapping.** Our per-motor wear follows '+' motor order. On X, motor j gets factor j.
4. **Sensors are ours in both simulators.** Their sim has no sensor model. Disclosed in the paper.
5. **Same lab family.** Crazyflow and its parameters come from UTIAS/learnsyslab. This is an independent
   implementation, not an independent physics.

## 7. Stopping and reporting

The matrix is flown once. No re-run after reading X1 except for a crash that the home gate proves is a bridge bug;
such a fix is logged with the commit, and the whole cell is re-flown. Report: the standard arms table per cell with
the MPCOF reference row, every controller's absolute numbers side by side (no deltas only), P1-P3 verdicts and the
raw record paths.
