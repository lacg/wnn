# CTRL-170: teacher-free HOLD probes P2 (R3) and P1 (route 1), preregistration

**Status: FROZEN** (20/12/2026 evening, Luiz's rulings on Q1-Q4 folded in, §6). Nothing had flown when it froze.
Plane: CTRL-170. Design: `docs/ctrl170_teacher_free_design.md` (Luiz ruled 20/12/2026: build R3 and route 1).
Code: branch `ctrl170-teacher-free`, rebased onto `ctrl171-dedupe` (controller **ABI 107** = CTRL-170's ABI 103 +
CTRL-171's dedupe 104-107). The CTRL-170 flag-off identity pins (`controller/ctrl170_flag_off_pins.rs`, taken on the
ABI-102 tree) still hold on ABI 107. Launch: the driver spec `experiments/controller/ctrl170.toml` (kind
`teacher_free`), the ABI-107 wheel from an UNPACKED site (`WNN_CTRL_SITE`), so the live venv keeps the ABI the
phased_ga queues fly.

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
| memory | QUAD_WEIGHTED + `--output-decode antagonist` and BINARY + vote fly **together as paired arms** (Luiz 20/12), QUAD first in the queue: `r3q`, `r3b`, then `rpiq`, `rpib` |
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

**Reference rows (never targets, never gates; Q3: built, they fly FIRST in the queue).** EMPTY is computed inside the
gate. `python -m wnn.control_bench.teacher_free.ref_score --ref r2lq|base --seed 1` scores, on the same HOLD VAL cell
and by the same code (`score_units`, `score_empties`, the HOLD-gate numbers labelled REFERENCE):
- **R2L-Q s1** (CTRL-147, the 100k-iteration artifact): the CTRL-147 run rebuilt with its episodes on the HOLD cell,
  flown with the artifact's OWN stored ladder; the connections are drawn from the train seed exactly as CTRL-147 built
  them (checked: it refuses otherwise). ABI fact: since ABI 106 (CTRL-171's shared quantile cut rule) a re-fitted
  self ladder spreads degenerate tied cuts by about 1e-10 (s1: 27 of 370 cuts, all formerly 0.0, max 9e-10), so a
  CTRL-170 run's ladder is not bit-identical to CTRL-147's; the scorer logs the count and uses the stored one.
- **DAgger base s1** (the pairing, teacher-trained): its own spec, genome and published ladder; only the episodes move
  to the HOLD cell.

Output: `logs/controller/ctrl170/data/ref_<r2lq|base>_s1__hold_val.yaml`.

**Known risk, raised before launch (not a rule change).** On a 1-unit, 2-episode plumbing smoke, R2L-Q already met all
three HOLD criteria (return far above EMPTY, succ 100 %, pos 0.13 m) — so did the DAgger base. A smoke is not a
result, but if the full R2L-Q reference row also passes, the HOLD gate does not separate R3 / route 1 from what CTRL-147
already had. The gate stays as declared; the reference rows fly first so their full numbers are on the table before any
probe is read, and Luiz decides then whether a probe PASS needs more (e.g. beating R2L-Q on return / pos) for the n = 3
read.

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
| hold W / horizon H | **10 / 50 decisions**, with the HOLD SWITCH below | design §3 P1; switch: Luiz 20/12 (Q1) |
| HOLD SWITCH | after round 2, if the pooled label acceptance of rounds 1-2 (labels / branched points) is **< 5 %**, rounds 3-20 hold the bank for the whole horizon (**W = H = 50**: one action jump). Fires at most once; rounds 1-2 stay written; budget stays 20 rounds; logged and recorded per round. TRAIN-only | Luiz 20/12 (Q1) |
| K_draw | 2 (the second future re-keys the per-step noise; a label needs both draws to agree) | design Rank 1 |
| dead band ε_R | 0 (the CRN comparison is deterministic; K_draw = 2 is the noise guard) | declared here |
| banks written | **only the branched bank** (`write_all_banks = false`) | Luiz 20/12 (Q2) |
| writer | the DAgger output writer: QUAD = the nudge (QUAD has no vote writer); `rpib` = the CTRL-46 vote round at share 0.1 (the design's `vote:0.1`) | `output_visit_write.rs` |
| label rounds | each round writes only its own labels (no cross-round tally) | design risk "stale labels" |

Command: `val_gate --arm rpiq --seed 1 --threads 2` (trains with `rpi_train` at the declared budget, then gates).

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
   declared P1's acceptance rate low; the HOLD SWITCH (§4, Q1) is the declared answer.
3. δ has to be at least one decode step (δ · levels ≥ 1), otherwise no cell receives evidence or a label. Both trainers
   refuse a smaller δ. The declared δ = 1/16 is 4 steps at 64 levels.

## 6. Luiz's rulings (20/12/2026 evening) on the open questions

- **Q1 (P1 hold):** W = 10 / H = 50 as designed, with the train-side HOLD SWITCH to W = H = 50 if the acceptance over
  rounds 1-2 is under 5 % (§4).
- **Q2 (P1 banks):** only the branched bank is written. `--write-all-banks` stays available for a later ablation; it is
  not flown here.
- **Q3 (reference rows):** built now (`ref_score.py`); R2L-Q s1 and the DAgger base s1 fly first in the queue (§3).
- **Q4 (order):** P2 (R3) before P1 (route 1). QUAD and BINARY of each probe fly as paired arms.

## 7. What is NOT built (deliberately)

- Rank 4 CEM (`advantage = elite`) flag on R3: not in the 20/12 ruling. It would be one flag on the same trainer.
- Rank 3 value bank, Rank 5 connectivity GA around a teacher-free inner trainer, and route 1 as phased_ga's Lamarckian
  inner trainer (design (iv)): only after a probe passes.
- A teacher id for the self-rollout label at the DAgger label site (design (iii)). The label source is a standalone
  module, `self_rollout_label.rs`, that writes through the SAME output write rule (`output_visit_write.rs`). No teacher
  object, id or bank slot is involved, so it cannot alias a real teacher, and the guard counter stays 0 by
  construction.
