# CTRL-88 — tune the MPCOF rival on VAL, report it once on TEST; then the tuned MPCOF as the WNN's teacher (prereg)

**Status: FROZEN (Luiz 01/12/2026). Nothing has been run for this document before this commit.** The freeze commit is the one that set this line (see `git log -- docs/ctrl88_mpcof_tuning_prereg.md`). No VAL number for CTRL-88 existed before it.

**Decisions at freeze (Luiz 01/12):** D0 = APPROVED as written (knobs, 160-config grid, VAL set 1761778187..1761778206, §1.3 rule) with **C2 steady +0.010° and C3 pos +0.005 m KEPT**. D2 = **(a) ratio κ = T_d / 0.20** carried to the privileged teacher. D1 = **YES**: after TEST the tuned row B becomes THE comparator row (untuned stays as history). D3 = **all-in 10 s mocap per cell** (the current standard): BOTH the untuned and the tuned rows A/B/C are re-scored on the CTRL-83 panel cells under 10 s mocap; the published 2 s perfect-sensing panel stays as history only. The 0.648° in the story was measured on TEST units (CTRL-83 fd_check); the paper says so.

Frozen at commit: `<none yet>`

## 0. Story and what changed since it was written

Story (Luiz, 28/11): the CTRL-83 lag-oddity check showed that MPCOF's fixed weights are overdamped and not err-optimal
even in range. Design lag 0.10 s on the 0.20 s plant gave 0.648° against 0.691° at the nominal design. A properly tuned
rival is a stronger baseline, and reviewers distrust weak baselines. (1) Tune MPCOF on VAL units only, with a small grid
declared in advance and a selection metric fixed in advance, freeze it, report it once on the 35 TEST units, and re-score
the CTRL-83 stress panel rows A/B/C with the tuned rival. (2) Separately: the tuned MPCOF as the WNN's DAgger teacher is
a LEVER, flown as its own arm against the current base under rules A-D. PID stays the stock firmware cascade. LQI is out
of scope.

These changes since 28/11 replace the story's numbers and conditions:

- **THE standard experiment is "all-in" at 10 s.** It flies 35 CF2.1 TEST units × 100 episodes, with every
  perturbation drawn in each episode (`logs/controller/ctrl83/allin.py`, `allin_pos.py`,
  `scripts/ctrl_seed_table.py --experiment all-in`).
- **Since 01/12 the standard sensing is LAB MOCAP** (`--pos-sensor mocap` = `PRESETS['mocap']`, controller ABI 75,
  CTRL-100, `docs/position_sensor_params_sources.md`).
- **The current mocap reference rows** (TEST, all-in 10 s mocap, ABI 75, cache
  `ctrl83/data/mpcof{A,B}__all+pos-mocap-087307d6__10s.json`):

| row | stable % | err ° | steady ° | pos m | fails /3500 |
|---|---|---|---|---|---|
| B MPCOF eq-info (est-fed + bias comp) — THE comparator | 100.00 | 0.438 | 0.314 | 0.350 | 0 |
| A MPCOF est-fed | 100.00 | 0.606 | 0.309 | 0.347 | 0 |
| C MPCOF oracle-fed (bound / label law) | 100.00 | 0.420 | 0.291 | 0.350 | 0 |

  The row C values come from the same probe log (`mpcofB__all+pos-mocap-087307d6__10s.probe.json.log`).
- **Base = l2bnmp** (l2bnm + `--teacher-privileged --teacher-drop-infeasible`; CTRL-99, adopted 30/11). It is now
  retrained under mocap: `C-S2-d_wposx2_a75_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_full_s{1..5}` (all
  done). Its all-in 10 s mocap TEST values, the control for part 2:

| l2bnmp_mocap | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|
| err ° | 0.693 | 0.760 | 0.732 | 0.748 | 0.954 |
| steady ° | 0.519 | 0.537 | 0.536 | 0.521 | 0.890 |
| pos m | 0.221 | 0.195 | 0.254 | 0.184 | 0.189 |
| fails /3500 | 0 | 0 | 0 | 0 | 0 |

**The story's 0.648° / 0.691° came from a TEST look, and from a different regime.** `ctrl83/fd_check/sweep.py`
(commit 1d7e4bf8, 28/11) scored the design-lag override on the 35 TEST units. The setup was 2 s episodes, perfect
sensing, and the pre-Amendment nominal regime (`load_run("wnn_s1")`), not cell `all`. Logs are in `/tmp/ctrl83_fd/`. On
the 0.20 plant, design lag 0.30 / 0.25 / 0.20 / 0.15 / 0.10 gave row B err 0.788 / 0.734 / 0.691 / 0.662 / 0.648 with
steady flat (0.163-0.168). That look motivates the knob list. It does not set the grid or the winner: both are set
below by derivation and chosen on VAL. The CTRL-88 TEST read is a fresh regime (10 s, `all`, mocap) that the lag check
never scored. Even so, the paper text must say that a diagnostic TEST look at one knob preceded this tuning.

Vocabulary is per CLAUDE.md. **VAL** = tuning: it is never reported and never placed beside a TEST number without its
label. **TEST** = the report, touched once.

---

## PART 1 — tune the MPCOF rival on VAL, freeze, report once on TEST

### 1.1 The knobs (where they live, what they are now, why this range)

The rival law is `CtbrMpcOf`: the MPCOF outer decision held 10 ticks over the firmware rate PID. Rows A, B and C are the
same law with different feeds (est-fed / est-fed + bias comp / oracle-fed).

| knob | file:line | current | real parameter or hard-coded? | grid (VAL) |
|---|---|---|---|---|
| design lag T_d (the lag the planner AND the observer's measured-force twin are built on) | `controller/design_model.rs:33` (`DesignModel.motor_lag_s`), Python `src/wnn/control/training.py:516` (`EpisodeConfig.model_motor_lag_s`), set to 0.20 by `logs/controller/ctrl83/cells.py:143` for cell `all`; fixture key `model_motor_lag_s` read at `controller/rival_probe_tests.rs:175-183` | 0.20 s (nominal; D1) | **REAL** (scorer kwarg since ABI 66; fixture-carried) | 0.05, 0.10, 0.15, **0.20**, 0.25 |
| q_att (stage weight on θ, rad⁻²) | `controller/ctbr_mpcof.rs:46` (`CTBR_MPC_WEIGHTS`), used at `ctbr_mpcof.rs:272` (`planner_index`); struct `ctbr_axis_mpc.rs:172-177` | 100 | **HARD-CODED const** (all three axes) | 50, **100**, 200, 400 |
| q_rate (stage weight on ω) | same const, `ctbr_mpcof.rs:46` | 0.5 | **HARD-CODED const** | 0.125, 0.25, **0.5**, 1.0 |
| r (stage weight on the setpoint) | same const, `ctbr_mpcof.rs:46` | 1.0 | hard-coded; **NOT a knob** (see below) | fixed at 1.0 |
| d-hat observer gain l (per 1 kHz tick, τ = 1 ms / l) | `controller/ctbr_mpcof.rs:48` (`CTBR_MPC_L_GAIN`), stored at `cascade_dhat.rs:55/78`, applied `cascade_dhat.rs:146`; probe setter `cascade_dhat.rs:110`, `rival_probe.rs:147` (`with_observer_gain`) | 0.02 | const; **probe override already exists** (stage −1, 14/11) | **0.02**, 0.05 |
| horizon N | `ctbr_mpcof.rs:44` | 20 outer steps | const | **not tuned** |
| setpoint bound | `ctbr_mpcof.rs:42` | [4.2, 4.2, 2.0] rad/s | const | **not tuned** |

(All `controller/` paths are under `src/wnn/ram/strategies/accelerator/`.)

Justification per knob:

- **r is redundant.** The box QP's minimiser is invariant to a positive scaling of the whole cost. That covers the stage
  weights and the DARE terminal cost, which scales with them, while the box is unchanged. So only q_att/r and q_rate/r
  matter. Fixing r = 1 removes a dimension at no loss.
- **q_att, q_rate: a factor-of-2 ladder around the shipped point.** In Bryson's-rule terms the shipped weights mean
  "0.1 rad of attitude error ≈ 1.41 rad/s of rate ≈ 1 rad/s of setpoint". The lag check's physics reading was "the
  design lag acts as a rate-damping knob; the plan is overdamped" (commit 1d7e4bf8, `fd_check/lin.py` margins).
  - q_rate runs ×¼..×2 (more steps on the less-damped side).
  - q_att runs ×½..×4 (more steps on the stiffer side).
  - Each keeps one step on the conservative side, so the grid can find "the shipped point is already right".
  - The three axes share one weight set, as shipped. Per-axis weights are out of scope: yaw has about 11× less authority
    and was the axis the stage −1 sweep hurt.
- **T_d: 0.05-0.25 s in 0.05 steps.** Cell `all` draws the plant lag T_e ~ U(0.16, 0.24) s per episode, and the
  nominal is 0.20.
  - Below the plant lag the plan assumes a faster actuator, which means less effective rate damping. The lag check found
    err improving monotonically down to 0.10 on the old regime, and 0.10 was its lowest point, so 0.05 extends one step
    past it.
  - 0.25 is one step on the conservative side, just above the all-in maximum of 0.24.
  - T_d moves the planner model and the observer's measured-force twin together. That is how the D1 override already
    works (`dagger_train.rs:1412` `AirframeRs::designed` → `CtbrMpcOf::new`, `ctbr_mpcof.rs:96-117`). Nothing new is
    invented.
- **l: {0.02, 0.05}.** This rests on the stage −1 VAL read (`docs/ctrl_indi_teacher_spec.md` §11.1: 2 s, perfect
  sensing, other VAL units):
  - l = 0.05 had the best err in both feeds (est −0.117°, oracle −0.065°).
  - Slower settings (0.005 and 0.01) were worse everywhere.
  - Faster settings (≥ 0.1) worsened yaw steadily.
  - Only the TEACHER's observer instance moves. The student's d̂ feature and its Metal twin keep the const
    (`cascade_dhat.rs:109`, `metal_controller.rs:1523`).
- **The horizon and the setpoint bound are not tuned.**
  - The terminal cost is the DARE solution of the same model, so N only affects how constraints are handled.
  - The bound is the student's encoder range (`evaluator.py CTBR_DEFAULT_RATE_MAX`). A rival planning beyond it would be
    planning for an output the student cannot emit, and a teacher doing so would emit labels the student clips.

**Grid = 5 (T_d) × 4 (q_att) × 4 (q_rate) × 2 (l) = 160 configurations, full factorial.** Exactly one of them is the
shipped point (0.20 / 100 / 0.5 / 0.02).

### 1.2 The VAL unit set (disjoint from TEST, documented)

The runs' own stage-select VAL units are `seeds.val + 0..19` from the base seed (`src/wnn/control/val_units.py`): s1
163226054.., s2 1029590071.., s3 1445929998.., s4 595226712.., s5 651847209.., s10 4127123022... **None of them is
used here**, for two reasons:
- s1's set (163226054..073) was already used for the stage −1 sweep (14/11).
- Part 2 trains WNN arms whose stage-select reads s1-s5's VAL units, and the teacher should not be tuned on the units
  that pick its own student.

**CTRL-88 VAL set = 20 units 1761778187..1761778206.** This is `val_unit_seeds(resolve_seed_set(base=31337088).val, 20)`,
a fresh base seed named after the story. Checked read-only on 01/12 with `val_units._pools` at K = 5:
- 0 pool-seed overlap with the 35 TEST units 99990101..99990135;
- 0 with its own train/test seeds (2129572321 / 3272970868);
- 0 with the train / test / VAL pools of base seeds 31337001..31337010 (every flown seed s1-s10);
- none in the report-only range 99990101..99990400.

The harness re-asserts all of this at launch through `checked_val_unit_seeds`, and the Rust loader refuses any test unit
(`rival_probe_tests.rs:134-135`, `allow_test = false`).

**VAL regime = THE standard, VAL units substituted.** Cell `all` (Amendment 5, T/W floor 1.44 with the FLOOR_POOL
resampling), 10 s, `ALLIN_POS_SENSOR=mocap`, 100 episodes per unit (2000 per configuration). The fixture is built by
`ctrl93/rowb_long.py write_fixture`, the TEST row-B builder, with the unit list as the only change. The episode draw is
`HoldoutDraw(seed=unit, eval_folds=5)`, as for TEST.

### 1.3 Selection rule (fixed here, applied mechanically)

Every configuration is flown as **row B** (est-fed + bias comp = the comparator) on the 20 VAL units. Row C
(oracle-fed, the label-law view) is also flown per configuration as a **diagnostic only**. It never selects.

- **Metric:** VAL err ° of row B (mean over units, as allin.py computes it).
- **Constraints**, each against the shipped configuration's row B on the same VAL fixture:
  - **C1 fails** — fails ≤ shipped fails. Stable is floored from fails, so this is also "stable no worse".
  - **C2 steady** (proposed, Luiz to confirm or drop at freeze) — steady ≤ shipped steady + 0.010°.
  - **C3 pos** (proposed, Luiz to confirm or drop at freeze) — pos ≤ shipped pos + 0.005 m. This is the same allowance
    as spec §10.3.
  - Rationale for C2/C3: Luiz judges the whole vector. Without them a pure-err pick could buy err with hold or position.
    The allowances are small fixed numbers because VAL here is deterministic (the same 2000 episodes for every
    configuration).
- **Winner:** the lowest-err configuration among those passing C1-C3, provided its err is strictly below the shipped
  err. If none is, **part 1 closes "the shipped MPCOF is already VAL-optimal on this grid"**, no TEST scoring happens
  for CTRL-88, and the untuned rows stay the comparator.
- **Ties:** configurations within 0.005° err of the minimum count as tied. Among tied configurations, pick in this order:
  1. lower steady;
  2. then fewer knobs changed from shipped;
  3. then the smaller Σ|log₂(knob/shipped)|;
  4. then lower pos.
- **Edge rule:** if the winner sits on a grid edge (T_d = 0.05, q_att = 400, q_rate = 0.125, or l = 0.05 when 0.05 is
  the faster edge), the grid is **not** extended in this pass. The winner is frozen as found and the edge is reported.
  Extending it would need an amendment, still VAL-only, before TEST.
- **Diagnostics printed with the grid (never select):**
  - per-unit better/worse counts of the winner vs shipped (20 units);
  - per-axis hold means (the probe's `axes` split);
  - the row C table;
  - the VAL row A of the winner.
  - Optimism caveat: the winner is a max over 160 configurations on 20 units, so its VAL err is optimistic by
    construction. The TEST read is the only number that leaves the lab.

### 1.4 What is frozen before TEST

Before TEST is scored, `logs/controller/ctrl88/frozen.json` is committed. It holds:
- the winning (T_d, q_att, q_rate, l);
- the VAL table hash;
- the commit hash of the Rust source that scored it;
- the VAL set;
- this doc's freeze hash.

After that commit, no knob, grid, rule or row is changed. TEST is scored exactly once per cell, and no configuration
other than "shipped" and "frozen winner" is ever flown on a TEST unit.

### 1.5 What is scored on TEST (once)

Rows **A, B and C are all re-scored with the frozen knobs**. The knobs belong to the law, not to the feed, so the tuned
law is one object and its three feeds are three views of it. Row B is the headline comparator. Row A (est-fed) is
**not separately tuned**: tuning it on its own would be a second selection, and A is a context row. It gets B's frozen
knobs because the knobs apply to it identically (`CtbrMpcOf` is the same struct in A and B; bias comp only shifts B's
attitude reference, `rival_probe.rs:250`). Row C is the bound and label-law view, produced by the same probe pass at no
extra cost.

1. **Headline.** All-in 10 s mocap, 35 TEST units × 100 episodes. One probe pass prints untuned A/B/C (the control,
   which must reproduce the cached `mpcofB` 0.438 / 0.314 / 0.350 / 0 and `mpcofA` 0.606 / 0.309 / 0.347 / 0 in the
   same pass, else exit 2) and tuned A/B/C.
2. **The CTRL-83 stress panel**, diagnostic, as the story asks. These are the 14 panel cells of
   `docs/ctrl83_stress_panel_abi66.txt` (nom, wear30, mass25, lag30, lag10, noise2, wear25, wear40, mass35, lag40,
   noise3, pay25, pay50, drop20). **Per D3 (Luiz, at freeze) they are scored under all-in 10 s mocap per cell** (the
   current standard), not the panel's original 2 s perfect-sensing definition. Untuned and tuned A/B/C are scored in
   the same pass on the current build; the untuned rows are re-scored rather than copied. The published 2 s
   perfect-sensing panel stays as history only.
   - The tuned T_d replaces the design value in every cell. On the lag cells the plant changes while the design stays at
     T_d (D1 semantics).
   - Since 28/11 the one-factor cells are diagnostic and never reported as a robustness number. That stays true.
3. **The untuned rows stay in every table as history**, labelled "MPCOF eq-info (untuned, shipped weights)". The tuned
   row is labelled "MPCOF eq-info (tuned on VAL, CTRL-88)".
   - **Decision D1 for Luiz after TEST:** does the tuned row B replace the untuned one as THE comparator in
     `ctrl_seed_table.py` and the paper? (Recommended: yes if tuned B is lower-err on TEST. Then "vs MPCOF" sentences use
     the tuned row, and the untuned row stays as a context line.)

### 1.6 Code needed for part 1 (no wheel, no install, no ABI change)

Everything lives on the opt-in probe path, which is never on a shipped path (`rival_probe.rs:11-13`). The installed
wheel is untouched, and `self_check` (`rival_probe_tests.rs:427`) keeps tying the cargo build to it.

- **R1 (Rust, `ram_controller` source, probe-only): MPC weights override.**
  - A `weights: AxisWeights` field on `CtbrMpcOf`, defaulting to `CTBR_MPC_WEIGHTS`. It is used in `planner_index`
    (`ctbr_mpcof.rs:272`) in place of the const, and a setter clears `planners`.
  - `Teacher::set_ctbr_mpc_weights` beside `set_ctbr_observer_gain` (`optimal.rs:1815` and `:2454`).
  - `RivalProbe::with_mpc_weights`, applied in `RivalProbe::arm` (`rival_probe.rs:215`) next to the observer gain.
  - Pin: a probe with the shipped weights is bit-identical to the unprobed scorer (pattern of
    `observer_gain_override_reaches_the_teacher_and_only_when_asked`, `rival_probe_tests.rs:71`).
- **R2 (Rust test): two `#[ignore]` tests.**
  - `ctrl88_val_grid` reads `WNN_CTRL88_VAL_FIXTURE` (20 units, `allow_test = false`), runs `self_check`, flies the 160
    configurations as rows B and C, and prints one parseable line per configuration. T_d is a per-configuration override
    of the fixture key `model_motor_lag_s`; l uses the existing `with_observer_gain`.
  - `ctrl88_test_once` reads `WNN_CTRL88_TEST_FIXTURE` (the 35 TEST units asserted, like `rival_probe_tests.rs:607`) and
    the frozen knobs from `frozen.json`, and prints untuned and tuned A/B/C.
- **R3 (harness, `logs/controller/ctrl88/`).**
  - `fix88.py` (the VAL / TEST / panel fixture writer, reusing `rowb_long.write_fixture` with a unit list).
  - `grid88.py` (runs R2, parses the lines, applies §1.3 and writes the VAL table + `frozen.json` candidate).
  - `test88.py` (TEST, once; refuses to run without a committed `frozen.json`).
  - Gate G0: `fix88.py` pointed at the 35 TEST units writes files byte-identical to the cached TEST row-B fixture
    `ctrl93/data/fixtures/all+pos-mocap-087307d6_10s`. This proves the same builder without scoring a TEST unit.

### 1.7 Cost and when it runs

- **Timing basis:** the cached mocap row-B probe flew three rows × 3500 episodes in 11.1 s at RAYON 3, about 3.7 s per
  row per 3500 episodes. All-in `mpcofA` took 11.9 s. A VAL configuration is 2000 episodes.
- **VAL:** 160 configurations × 2 rows = 320 row-scorings. Budgeted conservatively at the story's ~12 s per controller,
  that is ≈ 64 min; the measured rate suggests ≈ 7-10 min. Add the cargo build (≈ 1-5 min) and the fixture (≈ 5 min).
  **Budget ≤ 1.5 h wall.**
- **TEST:** the headline is one probe pass (≈ 30 s plus the fixture). The panel is 15 cells × (fixture + two passes of
  about 10 s), ≈ 30 min. **Budget ≤ 1 h.**
- **Resources:** CPU only, `nice -n 15`, `RAYON_NUM_THREADS=3`, a few hundred MB RSS. (As implemented, 01/12: `nice -n
  10`, `RAYON_NUM_THREADS=6`, private `CARGO_TARGET_DIR=/Volumes/20260401-WDBlack-SN850X-2TB/cargo-target-ctrl88`, per
  the coordinator. The VAL test also flies row A per configuration, as a diagnostic, so the §1.3 "VAL row A of the
  winner" comes from the same pass: 480 row-scorings, none of A / C selects.)
  - It runs in the single controller slot: never beside a controller GA run, and never against the IDS worker for
    memory.
  - No running process, worker, dashboard or DB is touched.

---

## PART 2 — the tuned MPCOF as the WNN's DAgger teacher (a lever arm)

Part 2 runs only if part 1 produced a frozen winner other than the shipped point, and only after TEST part 1 is in, so
the arm's teacher is the frozen law and nothing is chosen after seeing a student.

### 2.1 Hypothesis

Does a DAgger label law with VAL-tuned MPC weights / observer gain / design lag train a better student than the shipped
weights, with everything else held at l2bnmp_mocap?

The prior is weak, and the reason is on record. In `docs/ctrl_indi_teacher_spec.md` §11.4.4 the label source was already
about 0.6° ahead of the student in steady, so the student is not label-limited there. On the all-in mocap TEST read the
l2bnmp_mocap student's err (0.69-0.95 over s1-s5) sits well above row C (0.420). A null result is the expected outcome and is informative.

**Model-free compliance** (memory `feedback_no_observer_no_mpcof_levers`). The student's inputs, encoding, size,
fitness and scorers are unchanged. No MPCOF quantity becomes a WNN input. Only the weights of the label law it already
imitates change (`--teacher mpcof` is in every base recipe). Luiz's story text names this lever explicitly.

### 2.2 Arm and recipe

Arm **l2bnmpt_mocap** ("t" = tuned teacher), seeds s1-s5. Tag
`C-S2-d_wposx2_a76_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmpt_mocap_full_sN`.

Recipe = the FLOWN `..._a75_..._gt_l2bnmp_mocap_full_sN` argv (deduped by `ctrl48/rebuild_argv.py argv`), with only:
- (a) the two save paths renamed to the new tag;
- (b) the frozen knobs appended as the new flags of §2.4, e.g. `--teacher-mpc-weights <q_att> <q_rate>
  --teacher-obs-gain <l> --teacher-design-lag-scale <κ>`. Only the knobs that differ from shipped are passed; a flag at
  its shipped value is omitted.

Everything else stays the same: seed, 35 TEST units, ctbr, `--select-tail p99`, `--val-units 20`, `--num-eval-folds 5`,
the six mocap sensor flags, and `--teacher-privileged --teacher-drop-infeasible`. The driver asserts the token diff, the
units, the seed, ABI 76, and that the resolved config equals the control's apart from the teacher-tuning keys.

**Decision D2 for Luiz: how the design lag reaches the privileged teacher.** The base's teacher is privileged. On every
training episode `arm_privileged` rebuilds the planner and the observer twin on the episode's TRUE lag
(`ctbr_mpcof.rs:185-199`, `privileged.rs:347-363`), so an absolute T_d would be overwritten. Options:
- **(a) recommended:** transfer T_d as the ratio κ = T_d / 0.20, applied to the true lag inside `arm_privileged` (to the
  planner and the twin, the same pair the rival's D1 override moves). The teacher keeps "knows the true plant" and
  applies the same damping bias the VAL tuning found. κ = 1 is bit-identical.
- **(b):** transfer only (q_att, q_rate, l). The privileged teacher keeps the true lag.
- The choice must be fixed at freeze, before part 1's VAL is scored. If the VAL winner has T_d = 0.20, the choice is moot
  and (a) = (b).

**Scope** (mirrors `--teacher-privileged`): the tuning changes the DAgger labels only. The MEMORY recorder's reference
driver keeps the normal teacher (`src/wnn/control/ga_memory.py:117-125`), so the address universe is recorded exactly
as for the control. The rivals, the TEST / VAL / GA scorers and the student's own d̂ feature (if any) are unchanged.

### 2.3 Read (rules A-D, paired by seed with l2bnmp_mocap sN, all-in 10 s mocap TEST)

These are the CTRL-95/98/99 rules, with majority = more than half the seeds (3 of 5). l2bnmpt_mocap is **not adopted**
if:
- (A) its err is not lower than l2bnmp_mocap's on a majority;
- (B) its steady is higher on a majority;
- (C) its total fails exceed the control's by more than 5 % (pass when both have 0, or the candidate has fewer);
- (D) it has more fails on a majority.

The whole vector (stable floored from fails / err / steady / pos / pos over non-failed / fails) is shown as values, with
MPCOF eq-info as THE comparator row. That row is the tuned one if D1 = yes, and the untuned one stays as history. Pos is
not in A-D, but a pos loss counts as "worse elsewhere". Cells and minutes are tie-breakers only. Luiz decides on the
whole vector. Table: `scripts/ctrl_seed_table.py --experiment all-in --pos-sensor mocap`, with the arm added to
`ctrl83/cells.py` `EXTRA_WNN`.

### 2.4 Code needed for part 2 — **WHEEL CHANGE (controller ABI 75 → 76)**

This is a `ram_controller` change only. It rebuilds swap-free with `maturin develop --release -m controller/Cargo.toml`.
The IDS worker wheel is untouched. Install at controller idle.

- **Rust**
  - `CtbrMpcOf` gets the R1 weights field plus a `design_lag_scale: f64` (default 1.0), used in `arm_privileged`
    (`ctbr_mpcof.rs:190`) on `plant.actuator.design_lag_s()` and on the twin set at `:195`.
  - The observer gain goes through the existing `set_observer_gain` (`cascade_dhat.rs:110`).
  - `RewardGatedConfigPacked` (`dagger_train.rs:457` region: field, constructor `:622/:725`, validation `:767`) gets
    `teacher_tuning: Option<TeacherTuning { q_att, q_rate, l_gain, design_lag_scale }>`. None means ABI-75 bit-identical.
    Validation: it needs mpcof (id 4), ctbr and positive finite values; it refuses `expert_drives`, as privileged does.
  - It is applied in the training hosts where the teacher is armed per episode (`privileged.rs:347`
    `arm_training_episode`, and the DAgger host that calls it). The recorder path is not touched.
- **Python**
  - Flags in `src/wnn/control/phased_ga.py` beside `--teacher-privileged` (`:3478`).
  - An `EpisodeConfig` field plus a `teacher_tuning_kwargs()` beside `teacher_priv_kwargs()`
    (`src/wnn/control/training.py:593-625`), emitted only when on.
  - The recorder strip in `ga_memory.py:122-124` is extended to the new key.
  - A provenance suffix (`provenance.py:116`).
  - The `_accel.py` flag-off comment block (`:237`).
- **Pins and gates before any flight**
  - The cargo flag-off pin: `teacher_tuning = None` gives a bit-identical label stream to ABI 75.
  - A tuning equal to the shipped constants (κ = 1) is also bit-identical.
  - The full `cargo test -p ram_controller --lib --no-default-features` must pass.
  - ABI 76 flag-off reproduces the l2bnmp_mocap_s1 all-in mocap cache exactly. That is the condition for pairing with the
    ABI-75 control, as CTRL-99 did for ABI 74; otherwise an a76 control re-flies first.
  - A pre-wheel review (`pre-deploy-wheel-review`) runs before the install.
- **Pre-flight sanity (VAL, not a gate on the hypothesis):** the tuned privileged teacher, flown as a controller through
  `score_classical_baseline(teacher_privileged=True, …)` on the CTRL-88 VAL set, must have fails ≤ the shipped
  privileged teacher's. A teacher that crashes more is not flown.

### 2.5 Cost

The l2bnmp_mocap s1-s5 runs took 47-63 min each (C100Q, 01/12), so 5 runs ≈ 5 h serial in the one controller slot, plus
≈ 1 min of all-in scoring per END. The wheel work is ≈ half a day of code plus review.

---

## 3. Decisions for Luiz at freeze

- **D0. Freeze.** Approve the knob list, the 160-configuration grid, the VAL set 1761778187..1761778206 and the §1.3
  rule, including whether C2 (steady +0.010°) and C3 (pos +0.005 m) stay.
- **D1 (after TEST).** Does the tuned row B become THE comparator? (§1.5)
- **D2 (at freeze).** How T_d reaches the privileged teacher: (a) ratio κ, recommended, or (b) weights and gain only.
  (§2.2)
- **D3 (DECIDED at freeze: all-in 10 s mocap per cell).** The options were the panel's own 2 s perfect-sensing
  definition (comparable with the published panel) or all-in 10 s mocap per cell (more current, but no published row to
  sit beside).

## 4. Out of scope

- LQI.
- Re-deriving PID (it stays the stock firmware cascade).
- Per-axis weights.
- Horizon and setpoint-bound tuning.
- Any MPCOF part as a WNN input.
- The onboard Flow-deck sensing (stress for final winners only).
- The 50 s endurance horizon.
