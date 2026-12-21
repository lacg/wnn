# CTRL-170: teacher-free HOLD probes P2 (R3) and P1 (route 1), preregistration DRAFT

Status: **DRAFT, not frozen** (20/12/2026). Nothing has been launched. It freezes only when Luiz says "freeze".
Plane: CTRL-170. Design: `docs/ctrl170_teacher_free_design.md` (Luiz ruled 20/12/2026: build R3 and route 1).
Code: branch `ctrl170-teacher-free`, controller ABI 103 (default = ABI 102 bit-identical, pinned in
`controller/ctrl170_flag_off_pins.rs` on the ABI-102 tree). The branch is not merged and no wheel is installed, so
**the wheel has to be built and installed (swap-free, controller only) after C164X has launched and before the first
probe**.

## 1. Question and claims

- **P2 (R3, Rank 2).** Does moving the exploration noise from 256 cell coins to one antithetic coin per output bank
  give the per-cell credit SNR that R2 lacked? Does that produce a flying HOLD controller with no teacher and no
  gradients?
- **P1 (route 1, Rank 1).** Does one step of rollout policy improvement per round, with the student as its own
  teacher, produce a flying HOLD controller? Each step branches from student-visited states on common random numbers
  and writes through the DAgger output writer.

These are feasibility probes: n = 1 seed, VAL only. A PASS opens an n = 3 read. It is not a paper result. A FAIL is a
result. The arm is not re-tuned on VAL.

## 2. What is fixed for every probe

| item | value |
|---|---|
| seed | **s1 only** (seed sets start at s1) |
| memory | **QUAD_WEIGHTED + `--output-decode antagonist` first** (`r3q`, then `rpiq`). BINARY (`r3b`, `rpib`) flies only after its QUAD sibling passes |
| shape | the frozen base shape: sn = 0, the paired run's grid point (256 output neurons = 4 banks × 64 levels, 24 bits), fresh RF connections from the train seed, EMPTY memory |
| pairing | the CTRL-147 base `l2bnmp_mocap_trpl2h5otb10` sN argv (`run_setup.BASE_ARM`), the same as R2L-Q, so R2L-Q is a comparable reference row |
| regime | **HOLD**: the base argv plus `--track-hold-frac 1.0` (every TRAIN episode is a hold), with `--track-eval-T` dropped (VAL / TEST pools fly holds: "unset = hold episodes", `tracking.py`). All-in perturbations come from the base argv. TRAIN episodes are 5 s. `--track fig8` stays on, so the tracking rows and the feature layout are the base shape's |
| ladder | calibration regime `self`, flown on the base TRAIN **mix**, then frozen. On holds alone the tracking rows have zero spread: `refuse_constant_track_rows` refuses that, and `--drop-constant-features` would silently change the shape |
| teacher | `--teacher none`. The run executes inside `TeacherFreeGuard`, under `TEACHER_NONE` in Rust (every teacher builder panics). Guard counter = 0 is pinned by `ctrl170_r3_teacher_guard_counts_nothing` and `ctrl170_rpi_teacher_guard_counts_nothing` |
| selection | the FINAL memory at the declared budget (CTRL-110 rule). No checkpoint picking |
| reads | **VAL only**: the paired run's 20 stage-select units × its test episodes (the CPU scorer). **TEST is untouched** until an n = 3 read is ruled |
| resources | one controller run at a time, `nice -n 15`, `--threads 2`. IDS keeps priority. Never alongside a second heavy runner |

## 3. The gate (HOLD gate, `control_bench/teacher_free/hold_gate.py`)

All three must hold on VAL:

- **(a)** VAL mean SimpleFlight return per episode > the EMPTY controller's mean + 3 SD. EMPTY = same connections,
  same ladder, no cells, scored on 5 IC replicates of the VAL units: replicate 0 = the units, r > 0 = fresh IC seeds
  disjoint from TEST and from the train/test seeds. Mean and sample SD are taken over the replicates.
- **(b)** VAL succ ≥ 80 %. succ is the fraction of VAL episodes that never lose track (lost = diverged or > 1 m from the
  hold setpoint, `track_fail.rs` D7).
- **(c)** VAL hold position error median ≤ 0.5 m. This is the median over the 20 VAL units of each unit's mean position
  error, the same statistic as the design's R2L-Q row (0.55 / 0.38 m).
- err° and stable % are **reported, labelled "teacher-referenced", and never gated** (AttErrRef is the classical
  position loop's tilt with yaw pinned to 0; design §0 fact 1).

Command (after training, or with `--artifact PATH`):
`nice -n 15 python -m wnn.control_bench.teacher_free.val_gate --arm r3q --seed 1 --threads 2`
(`--gate` defaults to `hold` for the CTRL-170 arms). The output is `logs/controller/ctrl170/data/ctrl170<arm>_s1__val_gate.yaml`.

**Reference rows (never targets).** EMPTY is computed inside the gate. **Open item:** R2L-Q s1 and the DAgger base
re-scored on the HOLD VAL cell. Both artifacts carry their own ladder, which differs from a CTRL-170 run's self
ladder, so `val_gate --artifact` refuses them by design. A reference-scoring path (the artifact's own argv, ladder and
connections, plus the HOLD overrides) is **not built yet**. It is needed before the table is read, not before launch.

## 4. The probes, declared values and observables

### P2: `r3q` (R3, perturbation writes): flies FIRST

| knob | declared | source |
|---|---|---|
| iterations (budget) | **5 000** | design §3 P2 |
| twin pairs per iteration | 32 (64 episodes) | R2 |
| bank perturbation δ | **0.0625 raw decode units** (1/16 of a bank's span = 4 of 64 levels) | design §3 |
| commit | \|z\| = \|S\|/√Q ≥ 3 after ≥ 100 visited iterations; D8 cap 1 % of visited cells ranked by \|z\| | R2 prereg §2 |
| credit | γ 0.99, w = clamp(round(4\|A\|/sd), 0, 8), antithetic twin advantage | R / R2 |
| diagnostics | split-half every 100 iterations (\|z_half\| ≥ 2); per-bank E − I asymmetry on the same rows | R2 prereg §4 |

Command: `nice -n 15 python -m wnn.control_bench.teacher_free.rw_train --arm r3q --seed 1 --iterations 5000 --threads 2`
(or `val_gate --arm r3q --seed 1`, which trains at the declared budget and gates).

**Observables that say it is working** (TRAIN side; they never stop the run, and VAL is read only at the budget):
split-half held-out z ≥ 3 with agreement ≥ 0.55 by about iteration 1 000 (R2 needed 20 000); per-bank E − I asymmetry
growing away from 0 (R / R2 memories read about 0: diagnosis §1); the greedy return curve on fixed TRAIN draws.

**Expected wall time:** about 20-40 min at 2 threads (design §3). Basis: ≤ 5 000 × 64 episodes × ≤ 500 decisions
≈ 1.6e8 decisions at R2's measured ~9e4 decisions/s; early episodes are short. This is not yet measured on this code.

### P1: `rpiq` (route 1, rollout policy improvement): flies after P2's gate

| knob | declared | source |
|---|---|---|
| rounds (budget) | **20** | design §3 P1 |
| branch points per round | 2 000 (a uniform decision of a greedy TRAIN flight each) | design §3 P1 |
| δ | 0.0625 raw decode units | design §3 P1 |
| hold W / horizon H | **10 / 50 decisions** | design §3 P1 |
| K_draw | 2 (the second future re-keys the per-step noise; a label needs both draws to agree) | design Rank 1 |
| dead band ε_R | 0 (the CRN comparison is deterministic; K_draw = 2 is the noise guard) | declared here |
| banks written | **only the branched bank** (`write_all_banks = false`) | declared here, §6 |
| writer | the DAgger output writer: QUAD = the nudge (QUAD has no vote writer; the design's `vote:0.1` applies to `rpib`) | `output_visit_write.rs` |
| label rounds | each round writes only its own labels (no cross-round tally) | design risk "stale labels" |

Command: `nice -n 15 python -m wnn.control_bench.teacher_free.rpi_train --arm rpiq --seed 1 --rounds 20 --threads 2`
(or `val_gate --arm rpiq --seed 1`).

**Observables that say it is working:** label acceptance rate (labels / branched points) per round; **label sign
agreement across the 2 CRN draws ≥ 0.7**; cells changed; the round's own greedy return; the greedy curve on fixed
TRAIN draws.

**Expected wall time:** about 15-40 min at 2 threads (design §3). Basis: per point a greedy pass (≤ 500 decisions),
a replay to t* (mean ≈ half), and 2 draws × 3 branches × ≤ 50 decisions, so ≈ 1e3 decisions per point. That gives
2e6 per round and 4e7 in total, plus one controller clone per branch (8 per point). This is not yet measured on this
code.

## 5. Facts found while building (they affect the reading)

1. **The R3 twins carry identical evidence.** Both twins fly the same coin with opposite signs, so the eligibility and
   the twin advantage both flip. Counting the two episodes as two samples inflated z by √2, so the "z ≥ 3" commit would
   really have run at about 2.1. **Fixed before any run:** `IterationEvidence::from_signed` folds one sample per pair.
   The toy null test caught it (`core/learn/perturb_tests.rs`).
2. **Route 1 pays a smoothness tax at the branch.** SimpleFlight's `r_smooth = 2·exp(−‖Δa‖)` has a kink at Δa = 0.
   A branch that holds a bank for W < H decisions pays two action jumps (onset and release), about 2·‖Δa‖ each. On the
   test student (8-32 levels, EMPTY memory, no weather) k = 0 won almost every comparison with W < H; with W = H (one
   jump) improvements appeared. This is part of the reward (Q^π(s, a′) includes it), not a bug. It may hold the
   declared P1's acceptance rate low, and the acceptance-rate observable shows it. See §6 Q1.
3. δ has to be at least one decode step (δ · levels ≥ 1), otherwise no cell receives evidence or a label. Both trainers
   refuse a smaller δ. The declared δ = 1/16 is 4 steps at 64 levels.

## 6. Open questions for Luiz (must be settled before the freeze)

- **Q1 (P1 hold).** Should P1 keep the design's W = 10 / H = 50, or fly W = H = 50 (one jump)? Alternatively, declare
  a TRAIN-side switch now: if the acceptance rate over rounds 1-2 is < 5 %, the pre-declared `rpiq` W = H flies
  instead. The rule is TRAIN-only, so it does not touch VAL.
- **Q2 (P1 banks).** Should P1 write only the branched bank (declared), or all banks, as the design's "plus the other
  banks' current commands" says? Voting the other banks toward their own decode carries no improvement evidence. Under
  the nudge it pulls non-thermometer cells toward the current decode's thermometer, which is consolidation, not
  learning. `--write-all-banks` exists for the ablation.
- **Q3 (reference rows).** Should the reference-scoring path for R2L-Q / DAgger base on the HOLD VAL cell (§3 open item)
  be built now, or after P2?
- **Q4 (order).** Should P2 fly before P1 (declared here, the design's recommendation), or the reverse?

## 7. What is NOT built (deliberately)

- Rank 4 CEM (`advantage = elite`) flag on R3: not in the 20/12 ruling. It would be one flag on the same trainer.
- Rank 3 value bank, Rank 5 connectivity GA around a teacher-free inner trainer, and route 1 as phased_ga's Lamarckian
  inner trainer (design (iv)): only after a probe passes.
- A teacher id for the self-rollout label at the DAgger label site (design (iii)). The label source is a standalone
  module, `self_rollout_label.rs`, that writes through the SAME output write rule (`output_visit_write.rs`). No teacher
  object, id or bank slot is involved, so it cannot alias a real teacher, and the guard counter stays 0 by
  construction.
