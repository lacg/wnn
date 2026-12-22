# CTRL-172 pre-registration: cross-simulator transfer (Crazyflow cf21B_500)

**STATUS: FROZEN v3, 21/12/2026 (Luiz's rulings 07:10 EST, §9).** v3 = DRAFT v2 (all 12 must-fix items of the
experiment-design review, `docs/ctrl172_prereg_review.md`, M1-M12) + δ fixed + the rulings of §9 + the report-only
cells Luiz approved (§3.1). From this version on, the criteria (§4-§5), the margin, the primary cells, the tasks, the
episodes and the bridge rules D3-D6 do not change; a change is a new version (anti-contamination rule 2). Design and decisions: `docs/ctrl172_cross_sim_check.md` (D1-D7 approved by Luiz 20/12/2026; §8 =
implementation status). Spec: `experiments/controller/ctrl172_crossflow.yaml`. Runner:
`python -m wnn.control_bench.crossflow.score`; gates `crossflow.gh1` and `score --determinism`.

The items Luiz ruled on at the freeze (δ, §5.1; the pilot order, §3.2; the T/W read, §5.2) are recorded in §9.

## 1. Question and scope

Does the WNN controller keep its standing when it is flown, without retraining, on a plant implemented and
identified by another lab? The classical rivals were never trained, so their home→foreign change measures pure plant
mismatch. THE comparator's change is the yardstick for the WNN's change.

What the claim covers, and what it does not:
- It covers **cross-implementation and cross-parameter transfer on the same vehicle class, in simulation**: an
  independent implementation and identification of the same vehicle. It is not sim-to-real evidence (cross-sim doc
  §6 risk 5).
- It **does not cover the sensing model**. Our sensor, noise and latency model is present in both X1 and H1. CTRL-172
  therefore says nothing about artefacts of our sensing model. The report-only X0 / H0 pair (§3.1) is a sensing-OOD
  observation, not evidence on this point.
- The MPCOF row (B88) is **TUNED on our simulator** (CTRL-88 weights, observer gain, model lag). That is legitimate
  for the yardstick, but a model-based rival with our nominal model inside is, by construction, the most
  plant-sensitive row. The paper says so.
- Both MLP rows (`mlptrc5`, `mlptrsfr`) are paired with `l2bnmp_mocap_tr`, the TR base, and fly that run's argv, not
  TWTMMG's. This matches the standard table. The paper says so.

## 2. Frozen inputs (filled at the freeze)

| item | value |
|---|---|
| Crazyflow | commit `9e85b645e20def1cce7c7da840e8bd6d2fe4b487` (crazyflow 0.4.0), `cf21B_500`, `Dynamics.first_principles`, `Control.rotor_vel`, default integrator, `freq` = 1000 Hz, jax on CPU |
| our code | branch `ctrl172-crossflow`, controller ABI 110. The **criteria** freeze at the commit that sets FROZEN v3. The **flown commit** is the one the gates (§7 steps 1-3) pass on, after the rebase onto main (ABI 107 dedupe → 108-109 DWC + its Metal twin → 110 Crazyflow); it is written into every `<out>/gates/*.yaml` and appended here before the first pilot unit flies. Code added between the two may only add report-only cells, gates and readers: the primary H1 / X1 records must be unchanged, which the flown-commit gates check |
| bridge rules, frozen (M11) | **D3**: our rate loop decides pass/fail. **D4**: nominal-mass collective anchor (already the base run's and the rivals' TEST setting). **D5**: `rpm = pwm'·rpm_max` after the '+'→X remix (`PlusToXRemix`); their thrust curve untouched; their pwm floor = our `pwm_min`. **D6**: the all-in perturbations are applied relative to THEIR nominal parameters: mass × m_ep/m_nom, J × inertia / torque scale, per-motor `rpm2thrust` / `rpm2torque` × wear, rotor dynamics × T_nom/T_ep (lag up and down), disturbance torque rotated to world. Our sensors and latency in both simulators. None of D3-D6 may change after any X1 record exists. |
| scoring position sensor | `ALLIN_POS_SENSOR=mocap` (the standard all-in read, cache suffix `+pos-mocap-087307d6`); the clean cells X0 / H0 drop it |
| T/W census | `experiments/controller/ctrl172_tw_census.yaml` (§6.2), computed before any controller flew |
| δ | **1.0 pp on every task** (§5.1; Luiz 21/12/2026) |
| flown commit (appended 21/12/2026 before the first pilot unit) | `23cbc3d535f75fa46424af4a602dc38c99e6c631` on main (launch 15:10 EST, controller ABI 113, amendment A1; = 5f6200254 + gh1 `--jobs`, a gate-runner change only: the G-H1a cells run in a pool of 10, every gate re-run on this commit). Earlier launches flew gates only, no matrix unit: 09:38 on `5f6200254` (serial gates, 34 of 76 cells PASS; stopped 15:03 to run the gates in parallel, Luiz ~15:05; its markers kept in `<out>/gates_seq_5f6200254`), 08:39 on `10ba02046` (stopped to hold XB1), 08:58 on `9b5b7ab07` (XB1 held; stopped to switch to A1's arm B). ABI 113 lineage gate PASS vs main's ABI 112 on TWTMMG s1 (logs/controller/ctrl172/gate_abi113_ref112); ABI 110 vs 109 PASS before it (gate_abi110_ref109). The pilot re-runs, on this commit, G-H1a / G-B88 (gh1), the arm-B gate (tests/test_ctrl172_arm_b_pid_lqi.py; the LQI rate identity = cargo ctrl172_lqi_rate_tests, 857 passed on it) and the M10 determinism unit before any matrix unit; every record and gate marker carries the commit (`score.commit()`) |
| home gate | must pass on the freeze commit: cargo `ctrl172_flight_stack_tests`; `tests/test_ctrl172_flight_stack.py` (bit-exact, mocap); `tests/test_ctrl172_crazyflow_signs.py` |

## 3. Cells, controllers, tasks, episodes, seeds

### 3.1 Cells

| cell | stress cell | plant | units × eps | role |
|---|---|---|---|---|
| **H1** | `all` | ours, through the stack | 35 × 100 | PRIMARY home read (== the standard all-in read, gates G-H1a/b) |
| **X1** | `all` | Crazyflow | 35 × 100 | PRIMARY foreign read; identical episodes and draws as H1 (paired) |
| H0s | `nom` | ours | 10 × 100 | report-only: X0s's home twin |
| X0s | `nom` | Crazyflow | 10 × 100 | report-only: their nominal plant, our nominal sensing + latency |
| H0 | `nom`, clean | ours | 10 × 100 | report-only: X0's home twin |
| X0 | `nom`, clean | Crazyflow | 10 × 100 | report-only: their simulator as shipped |

- **Clean** (`stack_call.clean_ec`) = no W2 disturbance at all (no sensor noise, bias walk, dropout, observation
  delay, gust, torque bias or wear), truth position, zero control latency. It is applied to `nom`.
- Truth sensing is outside the WNN's training distribution (trained with noise and latency). An X0 / H0 result in
  either direction is a sensing-OOD observation, not evidence about the plant.
- **X0s reconciled (M9).** It is 10 TEST units × 100 episodes = 1000 episodes. The design text's "a single nominal
  unit, 1000 episodes" (cross-sim doc §5.4) is superseded: 10 units spread the 1000 episodes over 10 airframe draws,
  and the first 10 units are the same in H0s, X0s, H0 and X0.
- **Report-only cells approved at the freeze (Luiz, §9), fixed now, all 35 TEST units × 100 episodes:**

  | cell | stress cell | plant | sensing | role |
  |---|---|---|---|---|
  | H1p | `all`, physics only | ours | truth (no sensor noise, bias walk, dropout, obs delay; truth position; zero control latency) | the perfect-sensing home twin |
  | X1p | `all`, physics only | Crazyflow | as H1p | separates physics from sensing: X1p − H1p is the plant change with sensing removed, (X1 − H1) − (X1p − H1p) the sensing × plant interaction |
  | H2 | `all` | ours, airframe `cf21B_crazyflow` (their identified parameters at our model structure) | ours | decomposition: H1 → H2 = parameter mismatch, H2 → X1 = model structure and implementation |
  | XB1 | `all` | Crazyflow, arm B: our outer policy's body-rate + collective setpoint → THEIR Mellinger rate loop | ours | does the outer policy survive a foreign inner loop it was never trained over |
  | XM0 / XM1p | `nom` clean / `all` physics only | Crazyflow, THEIR Mellinger (`Control.state`) on our reference | truth (their controller reads the state) | outside anchor: the simulator authors' own controller |

  - "Physics only" keeps every plant draw of `all` (mass, inertia, torque scale, wear, rotor lag, gust, τ-bias,
    the T/W floor) and the identical episode draws, and drops only the sensing model.
  - H1p, X1p and H2 fly every controller. XB1 flies the controllers that emit a body-rate + collective setpoint
    (CTBR): the WNN, the MLP heads, MPCOF A / B88. XM0 / XM1p have one row (Mellinger, no seeds).
  - *Erratum (21/12/2026, before any data, found while building):* the freeze text listed PID and LQI for XB1. In the
    flight stack both are motor-level (no CTBR setpoint to hand over), so they cannot fly arm B as built. They are
    dropped from XB1; exporting the PID cascade's internal rate setpoint is raised for Luiz, not done silently.
  - *Erratum 2 (21/12/2026 ~08:40, before any XB1 data):* Luiz asked for PID and LQI on arm B without an export;
    flight-dynamics found a route for each (PID = the C2 cascade rival's body-rate setpoint, bit-equal to the motor-level
    PID row; LQI = the diagonal-gain identity ω_sp = −(k_att·e + k_int·∫e)/k_rate). They are being built with an arm-A
    identity gate and RETURN to XB1 once that gate passes. **XB1 is HELD** (flies nothing) until Luiz rules on amendment
    A1 (§10); every other cell flies as frozen.
  - For Mellinger only succ %, pos and RMSE xy are read: err / steady are defined against our controllers' own
    attitude setpoint, which Mellinger does not expose.
- **Report-only cells (H0s, X0s, H0, X0, H1p, X1p, H2, XB1, XM0, XM1p) never enter P1-P3, and can never be promoted
  to primary after any data are seen.**

### 3.2 Controllers and seeds

- Controllers:
  - WNN TWTMMG (`l2bnmp_mocap_trpl2h5otb10twtmmg`);
  - THE comparator, MPCOF eq-info TUNED + alt-I pi (`mpcofB88`);
  - MPCOF row A, PID, LQI;
  - the standard MLP head `mlptrc5` (2 × 555) and SF-PPO `mlptrsfr` (final checkpoint), s1-s5.
  - `mlptrsfa` (SF DAgger) is not flown: its payloads are not on disk, and SF-PPO is the stronger SimpleFlight
    rival.
- **Pilot, EXPLORATORY: s1-s5.** TWTMMG s1-s5 are the selection seeds: TWTMMG was adopted on their home numbers, so
  H1 carries a winner's curse. Every pilot table is labelled EXPLORATORY, and its P1 verdict is PROVISIONAL.
- **Confirmatory: the n = 30 fresh seed set** of the paper plan (CTRL-167; fresh base from s1 with its own tag
  token). Its P1 verdict is THE verdict. An n = 10 intermediate read may be reported as provisional under the same
  rules.
- **Anti-contamination rules (verbatim from the review, binding):**
  1. **Freeze first.** Freeze the prereg (criteria, margins, bridge commit, spec) before the pilot. The pilot is
     scored under the frozen rules and labelled EXPLORATORY in every table.
  2. **No changes on pilot evidence.** No bridge, criterion, margin, cell or task change may be justified by pilot
     X1 numbers. A change after the pilot means a new prereg version, and the pilot is then reported as run under
     v1.
  3. **No pooling.** Pilot seeds are never pooled into the n = 30 read.
  4. **No selection.** Crazyflow is a TEST environment only. No CTRL-172 number (pilot or final) may inform which
     arms enter the paper, any HP, any adoption ruling or any stage-select. The paper's arm set is chosen before
     the confirmatory CTRL-172 read, and that order is recorded.
  5. **Seed-major interleave.** Round s = every trained arm at seed s; the untrained rivals fly in round 1. The
     spec lists the controllers in that order.
- **Order (Luiz 21/12/2026, §9):** the EXPLORATORY pilot s1-s5 on the current base flies now (after the freeze, once
  a heavy-runner slot is free); the paper's numbers come later from the paper set's fresh seeds (CTRL-167), so the
  pilot cannot influence the final read.

### 3.3 Tasks and episodes

- Hold 10 s; figure-8 at T = 15 / 5.5 / 3.5 s, 1 s ramp + 4 laps (the standard track read; trk bars 5.25 / 8.63 /
  17.14°).
- The 35 TEST units × 100 episodes, identical episodes and draws in every cell of a pair.

## 4. Metrics (all Rust reductions; Python only aggregates)

- **The four primary columns (succ %, absolute pp):**
  - hold LIT succ % = 100·(1 − Σ track_fail / episodes);
  - figure-8 succ % at T = 15, 5.5, 3.5 (`success_pct`).
- **Secondary columns** (read on the whole vector, never in a verdict): err, steady, pos, RMSE xy, the relative
  change X1/H1 beside each absolute change, and the **steady altitude error per controller** (`alt_steady`: the
  signed tail-window z − z_target, m). The last one reports the D4 nominal-anchor hover deficit, about 10.8 % short on
  their plant. Controllers with an altitude integral (B88 with alt-I pi; the WNN's TRPL2 teacher law) absorb it.
  PID and LQI do not, so P2 against them is read beside this column.
- **Sources.** Every number comes from the run records: `episode_scores` (trace_score.rs), `track_sinks`,
  `fail_flat`, `lit_flat`, `foreign_tw`, `crash`, `alt_steady`, `terminal`. The existing summarisers build them
  (`wnn.control.tracking.summarize_sink`, `scoring/lit.py`).
- **H1 == the standard table** by construction (G-H1a + G-H1b, §7). The table builder must still reproduce the
  standard all-in numbers from the H1 records before any X1 record is unsealed.

## 5. Pass criteria

### 5.1 P1: no simulator overfit (PRIMARY)

For each task t ∈ {hold10, T15, T5.5, T3.5} and each WNN seed s:

    DiD(s, t) = [succ_WNN,s(X1) − succ_WNN,s(H1)] − [succ_B88(X1) − succ_B88(H1)]     (pp, 35 TEST units, all-in)

- **Yardstick:** B88 alone (THE comparator). PID, LQI, MPCOF A and the learned rivals are secondary context.
- **Unit of inference:** the seed.
- **Per-seed CI (diagnostic):** a paired cluster bootstrap over the 35 TEST units: resample units with replacement,
  keeping each unit's X1 and H1 rows (WNN and B88) together. 10 000 resamples, percentile 95 %.
- **Across seeds:** mean DiD with its one-sided 95 % t lower bound, LB_t = mean − t(0.95, n−1)·SD/√n.
- **PASS(t) iff LB_t > −δ.**
- **P1 = PASS on all four tasks.** This is an intersection-union test, so no multiplicity correction applies.
- **Pilot (n = 5):** report the DiD per seed, the bootstrap CIs, LB_t (t(0.95, 4) = 2.132) and the sign count
  (DiD ≥ −δ on ≥ 4 of 5 seeds), all labelled PROVISIONAL.
- **n = 30:** LB_t (t(0.95, 29) = 1.699) is the verdict.

**δ = 1.0 pp on every task (FROZEN, Luiz 21/12/2026).** It is fixed from existing HOME data only (no Crazyflow number). The data are
TWTMMG s1-s5, all-in, mocap, the standard caches:

| task | s1 | s2 | s3 | s4 | s5 | mean | SD (between seeds) | max − min |
|---|---|---|---|---|---|---|---|---|
| hold LIT succ % | 100 | 100 | 99.69 | 100 | 99.34 | 99.806 | 0.292 | 0.66 |
| fig-8 T15 succ % | 100 | 100 | 100 | 99.9 | 99.9 | 99.960 | 0.055 | 0.10 |
| fig-8 T5.5 succ % | 99.9 | 100 | 100 | 99.9 | 100 | 99.960 | 0.055 | 0.10 |
| fig-8 T3.5 succ % | 99.43 | 99.90 | 99.80 | 99.17 | 99.26 | 99.511 | 0.325 | 0.73 |

Derivation:
- The home between-seed SD sits on a ceiling (succ % ≈ 99.5-100), so taken per task it would give margins of
  0.05-0.3 pp. Those are smaller than the seed-to-seed spread one retraining already produces, and smaller than one
  bad unit (1 unit = 100 episodes; 1 episode = 0.029 pp of 3500).
- δ is therefore one number for all four tasks: **≥ 3 × the largest home between-seed SD (3 × 0.325 = 0.975), rounded
  up to 1.0 pp.** It also exceeds the largest home max − min spread (0.73 pp). "Non-inferior" then means: the WNN
  loses at most 1 pp of succ % more than B88 does, which is smaller than any difference the standard table treats
  as a ruling.
- **Power, from home data only:** at n = 30, one-sided α = 0.05 and 80 % power, a true DiD of 0 passes when
  δ ≥ 0.454·σ_DiD, i.e. while σ_DiD ≤ 2.2 pp. σ_DiD cannot be estimated without X1. If the pilot shows σ_DiD > 2.2
  pp, that is reported beside the confirmatory verdict, and δ does not move (anti-contamination rule 2).

### 5.2 P1 secondary: the foreign T/W ≥ 1.44 subset

- The same DiD and LB_t, restricted to the episodes whose foreign T/W is ≥ 1.44 (§6.2), with the SAME episodes
  removed from H1, for every controller.
- This keeps the pairing: it is a paired subset, not a resample. The subset is identical for every controller,
  because T/W does not depend on the controller (checked, §6.2).
- **Interpretation rule, fixed now:**

  | primary P1 | subset P1 | reading |
  |---|---|---|
  | PASS | any | the claim holds |
  | FAIL | PASS | the loss sits in the extrapolated T/W region (outside the training support). Reported as such; it is NOT a pass |
  | FAIL | FAIL | a simulator-transfer finding |

### 5.3 P2: ranking preserved

- **Rivals:** B88, PID, LQI, MLP (`mlptrc5`), SF-PPO (`mlptrsfr`).
- **Columns:** the four succ % columns (primary), plus err and pos.
- **Gap:** for a (rival, column) pair, the gap per WNN seed is WNN − rival. For the trained rivals, seed s is paired
  with seed s. The seed-level gap gets a paired cluster bootstrap over units, as in §5.1, averaged over seeds.
- **Tested pairs:** only those whose **home gap is resolved**, i.e. the H1 CI excludes 0. Pairs not resolved at home
  are reported, not tested.
- **A resolved pair FAILS only if the X1 gap has the opposite sign AND its CI excludes 0.** A sign change inside the
  CI is "not preserved, unresolved": neither a fail nor a pass.
- P2 is descriptive at n = 5, and needs n ≥ 10 per trained arm before anything is ranked.

### 5.4 P3: no new failure mode

- **Taxonomy (fixed, `crossflow/crash_classes.py`).** An episode crashed iff it ended before its horizon. Each crash
  is classed once from the terminal truth state, in this order:
  1. `nonfinite`;
  2. `alt_up` (z − z_target > +1 m);
  3. `alt_down` (z − z_target < −1 m);
  4. `attitude` (tilt ≥ 90°);
  5. `other`.
- **A class is NEW for a controller** when, in X1, it holds ≥ 1 % of episodes AND ≥ 10 episodes (WNN: mean over
  seeds), against 0 in H1.
- **Attribution:** a new class that B88 or PID also shows in X1 (same thresholds) is a plant or bridge property (for
  example the D4 anchor deficit). It is reported, but it does not fail P3 for the WNN.
- **P3 FAILS** iff the WNN has a new class that neither B88 nor PID shows.

### 5.5 Reporting rules

- A FAIL is reported as a finding, never dropped.
- H2 is diagnostic only: a P1 fail is never "rescued" by attributing it to parameters.
- Report-only cells never enter P1-P3 (§3.1).

## 6. Known confounds

1. **Rotor lag.** Their identified τ of 57-62 ms sits at or beyond our training range. A T = 3.5 loss is described
   with H2 when it exists. It is diagnostic only (§5.5).
2. **T/W floor (M8).** `all` floors T/W at 1.44 on OUR thrust. Their nominal T/W is 1.879 against our 2.075, so
   our floor maps to 1.304 on their plant.
   - The census (`crossflow/tw_census.py`, before any controller flew) uses equal-thrust T/W, the floor's own
     definition: 4 × their thrust_max × the weakest motor's wear / (their mass × m_ep/m_nom × g).
   - **Result: 840 of the 3500 X1 episodes (24.00 %) fall below 1.44 on their plant.** Minimum 1.304; all 35 units
     are affected, 14-33 episodes per unit.
   - The draws are identical across TWTMMG s1, `mlptrc5_s1`, PID and B88, on hold and figure-8 T = 3.5 (unit 1,
     checked).
   - The primary keeps the paired episodes. The §5.2 subset is the pre-registered secondary.
   - Each record carries `foreign_tw` per episode.
3. **Nominal-anchor hover deficit (D4).** About 10.8 % short on their plant. The handicap differs by controller.
   Reported as `alt_steady` per controller (§4).
4. **Wear mapping.** Our per-motor wear follows the '+' motor order. On X, motor j gets factor j.
5. **Sensors are ours in both simulators.** See the scope note in §1.
6. **Same lab family.** Crazyflow and its parameters come from UTIAS/learnsyslab. This is an independent
   implementation and identification, not an independent physics.

## 7. Run order, gates, stopping

The steps run in this order on the frozen commit:

1. **Home gate** (§2) passes.
2. **M10 determinism (foreign).** `score --determinism X1 <TWTMMG s1> fig8_T3.5 99990101` flies one full unit (100
   episodes) twice through fresh stacks and plants. Every record field must be identical. On pass, it writes
   `<out>/gates/determinism.yaml`.
3. **G-H1a** (`crossflow.gh1`). The production scorer re-scores every H1 row on the frozen commit, and the result
   must match the standard caches bit for bit:
   - hold: the npz per-unit array, every column;
   - figure-8: every track-yaml field except timing and wheel stamps.

   A pass writes `<out>/gates/GH1a__<k>__<task>.yaml` (with the flown commit). For mpcofB88, G-H1a IS **G-B88**
   (`crossflow/gb88.py`): the cargo probe re-run on the flown commit reproduces the standard B88 cache (hold: every
   field of the all-in `mpcofBt+ai-pi` summary; figure-8: the track `mpcofB` cache), AND the Python-built B88 call's
   per-step trace equals the probe's B88 trace bit for bit on TEST units 1, 18 and 35, episodes 0-7.
   G-H1b runs on every cell the production scorer itself flies (H1, H1p, H0s, H0); H2's rescaled plant has no scorer
   twin. Their Mellinger (XM0 / XM1p) is measured through the pid call's stack, so pid's markers gate it.
4. **The matrix** (`score`). For each (controller, task), in seed-major controller order:
   - the HOME cells first (H1, H0s, H0);
   - every H1 batch must pass **G-H1b**: the stack's per-step trace == the production scorer's own trace of the same
     episodes, bit for bit;
   - then the FOREIGN cells (X1, X0s, X0). The runner refuses them without that pair's G-H1a marker and the
     determinism marker.
   - The H1 read is the re-flown records, never the caches.
5. **Sealing.** Foreign records are written under `<out>/sealed/`. `score --unseal` moves them only when every record
   of the matrix exists. No X1 number is read before that, and `--units N` partial runs stay sealed.
6. **Bug rule (M11).** Any bug fix after any X1 record is read re-flies EVERY controller in EVERY cell. The pre-fix
   result is kept and reported in an appendix. D3-D6 never change after X1 is read.
7. **Flown once.** Each cell is flown once per seed set. There is no re-run on results.

**Disclosure of what was already seen (M12).** Before these criteria were written, plumbing smokes on TEST unit 1
(4 episodes, hold 3 s and figure-8 T = 5.5 one lap) were flown and read on both plants for TWTMMG s1, the MLP head,
SF-PPO, PID, LQI, MPCOF A and B88:
- the first under truth position sensing (`crossflow_runs/ctrl172_smoke_all.yaml`);
- the second, on 20/12, under mocap (`crossflow_runs/ctrl172_smoke_all_mocap.yaml`);
- scratch runner pilots (4 episodes, hold10, unit 1) for PID, LQI and TWTMMG s1.

In the mocap smoke:
- TWTMMG s1 held its error: hold 0.81 → 0.84°, figure-8 3.39 → 3.38°.
- B88 degraded more: hold 1.02 → 2.46°, figure-8 3.40 → 4.59°.
- Nothing diverged on Crazyflow.

This is weak information (4 episodes, one unit). It is disclosed because it was seen before the criteria were set.

## 8. Report

- The standard arms table per cell: absolute values side by side, MPCOF reference row on top, every controller and
  every seed, pilot tables labelled EXPLORATORY.
- The P1 DiD table with n, the per-seed bootstrap CIs, LB_t and δ; the §5.2 subset table.
- P2 per tested pair; P3 class counts per controller.
- The T/W stratum counts, `alt_steady` per controller, and the raw record paths.

## 9. Rulings at the freeze (Luiz, 21/12/2026 07:10 EST)

1. **δ = 1.0 pp** non-inferiority margin against B88, the same on every task: AGREED (§5.1).
2. **T/W floor share** (840 of 3500 X1 episodes below 1.44 on Crazyflow's plant; nominal T/W 1.879 against our
   2.075): AGREED as designed. The main read keeps every episode, paired; the pre-registered second read is over
   the episodes at or above the floor (§5.2); the count is reported.
3. Earlier decisions, all recommendations approved:
   1. keep the same episodes so the comparison with home stays paired; report how many fall below the floor;
   2. add the perfect-sensing, zero-sensor-delay cell to separate physics from sensing (H1p / X1p, §3.1);
   3. MLP rows = `mlptrc5` and `mlptrsfr`, s1-s5 (`logs/controller/ctrl108/data`, `ctrl110/data`);
   4. a small EXPLORATORY pilot s1-s5 on the current base now; the paper's numbers later from the paper set's
      fresh seeds, so the pilot cannot influence the final read (§3.2).
4. "We need all": every report-only read of §3.1 (H2, arm B, their Mellinger, the perfect-sensing cell) is built
   and flown with the pilot.

## 10. Amendment A1 — FROZEN 21/12/2026 (Luiz approved ~09:10 EST: "awesome, good suggestion")

Dated amendment to FROZEN v3; the prereg is now **v3 + A1**. Frozen before any arm-B (XB1) data existed: XB1 was held
(spec `hold:`) from the finding until this ruling, and no XB1 unit had flown.

**Finding (flight-dynamics, 21/12/2026).** Crazyflow's `body_rate2force_torque` is not a pure rate loop: it keeps an
attitude term (desired attitude `rpy_des = (0, 0, yaw)`, kR / kw = 3.5 s⁻¹, eR ≈ 2θ), so the loop settles at
ω ≈ ω_sp − 7θ rad/s — a hidden level-seeking attitude controller under every arm-B row. It is not neutral between rows:
it pulls toward level, which fights a policy that commands a tilt on purpose, and the WNN (whose outer policy carries
the attitude itself) is hurt most.

**Amendment (as approved).**
1. **XB1 (the arm-B row)** flies Crazyflow's body-rate loop with the attitude terms zeroed, **kR = ki_m = 0** (their
   docstring's pure body-rate configuration): the outer policy alone closes attitude. Every other body-rate gain
   (kw, kd_omega, int_err_max, limits) stays as shipped. Plant kind `crazyflow_rate`.
2. **XB1s** = the same arm B over the loop **as shipped** (attitude terms on), a labelled sensitivity row with the same
   controllers, units and episodes. Plant kind `crazyflow_rate_shipped`. **XB1s − XB1 is reported as the leveller's
   effect**, per controller, paired on the same episodes.
3. **PID and LQI return to XB1 and XB1s** (§3.1 erratum 2), through their own rate decisions, no export and no change
   to either law: PID = the C2 cascade rival at hold 1 (its body-rate setpoint; bit-equal to the motor-level PID row,
   `abi38_tests::c2_rival_hold1_equals_the_pid_row`); LQI = ω_sp = −K_ω⁻¹·K_rest·z_rest (lag off: −(k_att·e +
   k_int·∫e)/k_rate; the 12-state lag-aware law: z_rest = [∫e, e, ua]). Each record names the law that flew
   (`rival_law`, e.g. `lqi lag12`). **Gate before they fly:** the arm-A identity — the motor-level LQI torque equals
   its ω_sp through a pure-P rate loop of gain K_ω to float rounding (cargo `ctrl172_lqi_rate_tests`), and the PID
   arm-B call flies the motor-level PID row bit for bit on our plant (`tests/test_ctrl172_arm_b_pid_lqi.py`).
4. Nothing else moves: P1–P3, δ, the H / X cells, the units, the seeds and the sealing are as frozen in v3. XB1 and
   XB1s are report-only and never enter P1–P3. They fly in the pilot on the commit whose gates (§7, re-run on it)
   pass; that commit is appended to §2.

## 11. Amendment A2 — 22/12/2026 (Luiz approved ~08:05 EST: "ok, fix the angle formula, re-score, then switch to gpu")

The prereg is now **v3 + A1 + A2**. No foreign result had been read: every X record of the CPU pilot is still sealed.

1. **Controller ABI 117 (CTRL-176).** The scorers read small attitude errors low (PID on hover, steady, 0.070° for a true
   0.082°). The angle is now exact, every controller's hover error is read against the same exact reference, and the tilt
   clamp is 40° for every controller (the rivals had 30° on hover; Luiz approved both the same morning). On the flights
   compared (7 controllers, hover and T = 3.5 s) only the attitude error moved: every position, tracking error and crash is
   the same.
2. **G-H1a's reference** is the ABI-117 re-score in `logs/controller/ctrl176` (`scripts/ctrl176_rescore.sh`), not the older
   standard caches (ABI ≤ 113), which ABI ≥ 114 cannot reproduce bit for bit (CTRL-173 made CPU and GPU arithmetic equal).
   The old caches are kept, and every old → new difference is reported.
3. **The matrix flies on the GPU (CTRL-175)**: `score.py --backend metal` for the trained controllers, the Rust CPU twin
   for B88, MPCOF A, PID and LQI, the per-step loop for Crazyflow's Mellinger. CPU twin and Metal are bit-identical.
   Against the real Crazyflow the port differs by rounding; over whole flights that flipped 0 of the success verdicts of
   TWTMMG, SF-PPO, PID and LQI, and 21 of 500 (net 1) of the MLP's at T = 3.5 s.
4. **G-H1b becomes a check per cell**: the first 4 episodes of the first unit of every home cell must equal the per-step
   loop, which is itself held to the production scorer's trace. Before, every unit was checked.
5. **A new output folder**, `crossflow_runs/ctrl172_gpu`. The stopped CPU pilot (ABI 113, 140 of 844 cells) stays in
   `crossflow_runs/ctrl172`, sealed, and is never mixed in.
6. P1–P3, δ, the cells, the units, the seeds and the sealing do not change.
7. **Flown commit** (appended 22/12/2026 09:55 EST, during the gates and before any matrix unit):
   `a9d0a0c244322e4ccbbb883b147ba76c6c726960` on main, controller ABI 117, launched 09:49 EST. Every gate (G-H1a / G-B88, the
   arm-B and GPU tests, the determinism unit) is re-run on it; every marker and record carries it.
8. **Two home cells on the per-step loop** (22/12/2026, results still sealed): the CPU twin's home gate stopped the rivals lane at
   (H1, mpcofA, fig8_T15) on `alt_steady` alone: 2.0e-5 m apart, a rounding gap (f32 sum against f64) over a tolerance of 1.8e-5 m;
   scores, terminal states and crash classes were identical. Of the 80 home rival cells, (H2, pid, fig8_T15) is the only other one
   over it. The tolerance is NOT changed: these two cells fly the reference per-step loop (records say `backend: python`), the rest
   stays on the CPU twin under the same gate (`scripts/ctrl172_rivals_resume.sh`).
   **CTRL-178 (22/12/2026, for the groups flown after its merge):** the per-step loop now sums `alt_steady` in f32 like both
   kernels, and the gate compares it exactly, with no tolerance. Both cells then agree bit for bit. No flown record changes.

## 12. Amendment A3 — 22/12/2026 (Luiz ~12:50 EST: fly TWTMMW2 now, "AND let's also add the DWC B1 and B2 as well on the pilot, so we can compare")

The prereg is now **v3 + A1 + A2 + A3**. **The pilot's results had been read when this was written.** The additions below are
therefore exploratory by construction; P1-P3, δ, the cells, the units and the tasks do not change.

1. **Three arms join the pilot, s1-s5 each:** TWTMMW2 (`l2bnmp_mocap_trpl2h5otb10twtmmw2`, CTRL-161, the contender, already
   trained), DWC B1 (`mlpdwcpb1`, DAgger) and DWC B2 (`mlpdwcpb2`, SAC at the paper's 1M steps). The DWC recipes and the B1
   grid rule are CTRL-168's, unchanged; here they are paired with TWTMMG s1-s5 because the paper set's fresh runs do not exist.
2. **P1, P2 and P3 are read once per WNN arm.** Two recipes are never pooled. The DWC arms are rivals (P2 rows), not P1 arms.
3. **No sealing any more** (Luiz ~13:00 EST: "let's just have the experiment and update the results right away"). Records are
   readable as they land and the tables are rebuilt after every seed, here and in the paper set's read. §3.2's other rules stand:
   no recipe, margin, cell or adoption changes on these numbers, and pilot seeds are never pooled with the fresh seeds.
4. **The pilot's B1 grid pick is not the paper set's.** The paper-set DWC flies its own grid on its own s1-s3 (CTRL-168 D3).
5. **Controller ABI 118.** 28 units of the first flight were re-flown on it and matched in every field (CTRL-177). Gates per
   group: its reference re-scored on our simulator, G-H1a, the determinism unit.
6. **Correction to §5.2's wording.** T/W 1.44 is the TEST cell's floor, not the limit of TWTMMG's training: training reaches
   T/W 1.20, and about 11 % of its episodes are below 1.44. The subset read itself is unchanged.
