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

## 8. Erratum E1 and declared deviation: the R3-Q adapter was defective (21/12/2026)

**Status of this section:** added after the freeze. §1-§7 are unchanged. **Luiz approved it on 21/12/2026 (~08:20 EST):** the fix goes
in as an erratum, and R3-Q is **re-flown after the fix as a declared deviation**. The original R3-Q FAIL (succ 5.7 %, pos median
4.120 m, `logs/controller/ctrl170/ctrl170r3q_s1.out`) stays on record. It measured a defective QUAD adapter, not rule R3. Fix
commit: `53d622856` (branch `ctrl170-r3q-fix`, fast-forwarded into main with the driver spec `9d146df04`; controller
**ABI 112**; 110 = CTRL-172, 111 = CTRL-173). R3-B, RPI-Q/B and
the reference rows are unaffected: BINARY R3, R2/R2L and route 1 are bit-identical to ABI 109 (pins below).

### E1.1 The defect, verified by replay

- **Eligibility (`controller/reward_writes.rs` `bank_eligibility`).** The cells were credited through the boolean antagonist
  target, e = σ·(target(d+δ) − target(d−δ)). That target assumes untouched cells are FALSE (`core/bank_decode.rs`
  `antagonist_target`). QUAD's untouched cell is WEAK_FALSE (0.25), and a bank with both halves lit (E = I = TRUE) also
  decodes to 0.5. As a result, only the cells within ±δ·L = ±4 levels of the greedy decode's thermometer boundary got evidence.
  With the decode pinned near neutral, those were levels 0-7, and they were already saturated.
- **Saturated re-pass (`core/learn/evidence_commit.rs`).** `committed` counted cells that passed the z test even when they
  were already at their commit value. Evidence resets only on a real change (`evidence_ledger.rs settle`), so a saturated cell
  passed again in every later iteration. This applies to both modes and inflated the count only: the cells written were right.
- **Logging.** R3 reads no eps (`reward_bank.rs` passes eps 0), yet the header and rows printed the R/R2 eps schedule. The
  BINARY "E-I asym" was always +0.000, because a BINARY memory exports only its TRUE cells, so the written-cell mean is 1.0
  in both halves.
- **Replay (21/12, s1, the ABI-107 site and tree a318f561d, nice 15, 2 threads, 1 500 it).** The replay reproduced the flown
  run exactly: at it 500, greedy 637.93 with committed 191 and changed 1, as in the flown log. Written cells never passed level 7
  in either half (E 860, I 701 cells at it 1 500). Their TRUE fraction rose from 0.60/0.71 (it 500) to 0.70/0.78 (it 1 500).
  `changed` was ≤ 1 per iteration from it 300 on, while `committed` climbed to 557 (all saturated). Greedy return stayed at
  649, with every episode lost (lost 100 %). The flown 5 000-it memory has the same shape: 2 752 cells, max level 7 in both
  halves, 77-83 % TRUE.

### E1.2 The fix (ABI 112)

1. **QUAD eligibility from cell weights** (`movable_eligibility`; `ram_core::learn::can_move`, which reads
   `neuron_memory::cell_to_weight`). Each bank's E cells are credited +σ and its I cells −σ. A cell is credited only if one
   commit can still move it that way, so cells saturated in that direction get 0. When the perturbed decode is clamped (the coin
   moved nothing), the whole bank gets 0. Why this option: the antagonist decode is linear in every cell weight
   (∂d/∂w = ±1/levels at every level), so the coin's directional evidence belongs to every movable cell. The other option was
   to place the window at the weight position ΣE − ΣI. That reduces to the shipped rule, because d already is that weight
   position. The replay above is the evidence against it. BINARY keeps the window, which is the set of 1-bit flips that
   realises the shift from a thermometer state, and stays bit-identical.
2. **`saturated` reported separately.** Passing cells already at their commit value are counted `saturated` (stats, dict and
   log). `committed` now counts passing cells that would change. Old committed = committed + saturated, and the pins hash
   that sum. No cell or ledger value moves.
3. **What a QUAD intermediate step does to the evidence** (`ram_core::learn::StepEvidence`, a typed field of
   `EvidenceParams`; Python `RewardWriteConfig.step_evidence`, CLI `--step-evidence`). There are two values:
   - `reset` (the default) is the declared R2 rule: every change drops S, Q and n.
   - `keep` lets an intermediate lattice step keep the accumulator. A step that reaches the end of the lattice still resets.
   Both are defensible a priori, so both are available. **Proposal: `reset` stays the rule.** In the exploratory s1 runs below,
   `keep` climbed and then collapsed: greedy 4 441 at it 400, then 740 at it 700 with every episode lost. It ended at greedy 937.87 with
   every episode lost (it 5 000; TRAIN-side only, VAL not scored). That is the predicted overshoot, from old evidence pushing a
   cell across the whole lattice in consecutive iterations. `reset` climbed
   monotonically. BINARY is unaffected, because every BINARY change reaches the end of its lattice.
4. **Logs.** R3's eps shows as `n/a` in the header and rows (history: eps null). The E-I asym diagnostic is logged for QUAD
   only.
5. **Flag-off identity.** `controller/ctrl170_r3q_fix_pins.rs` holds three digests: BINARY R3 (memory, ledger and statistics
   over 4 iterations) and route 1 QUAD and BINARY-vote (3 rounds). All three were taken on main e0622ccb5 BEFORE any edit.
   `ctrl170_flag_off_pins.rs` (R2 both modes, DAgger, greedy flight) holds unchanged; its R2 digest hashes
   committed + saturated, and the pinned value was not re-pinned. New tests: `core/learn/r3q_fix_tests.rs` (can_move ≡ the
   commit lattice; saturated count; reset vs keep; moot on BINARY) and `ctrl170_r3_tests.rs`
   `ctrl170_r3q_movable_eligibility_skips_saturated_cells` / `ctrl170_r3q_untrained_quad_credits_every_level`.

### E1.3 Exploratory confirmation (NOT a result: the official number is the re-flight below)

R3-Q s1 used the fixed code, the same budget (5 000 it), the HOLD VAL cell and `val_gate`, with `step_evidence reset`. The run
used the scratch ABI-112 site at nice 15 with 2 threads and wrote nothing to `logs/`.

| | flown (defective) | fixed, `reset` (exploratory) |
|---|---|---|
| HOLD gate | FAIL | PASS |
| VAL succ | 5.7 % | 99.9 % |
| VAL pos median | 4.120 m | 0.113 m |
| VAL sf_return | 1 285.25 | 5 441.95 |
| greedy return on the TRAIN draws (it 5 000) | 654.49 | 5 453.25 |
| written cells (E / I), max level | 1 485 / 1 267, level 7 | 7 807 / 7 803, level 31 (76 % / 79 % past level 7) |
| `changed` | 0-2 per it after it 300 | 349 (it 100), 148 (200), 23 (300), then 0-28, falling to 0 by it 5 000 |

The EMPTY bar is 884.87 (5 replicates, identical to the flown run's). In the fixed run, err 25.35° and stable 7.3 % are
teacher-referenced and not gated.

### E1.4 Declared deviation: the R3-Q re-flight

Approved by Luiz on 21/12/2026. One official re-flight:

- **What flies:** R3-Q s1 on the same HOLD VAL cell with the same declared budget (5 000 it), the same knobs as §4, and
  `step_evidence reset`. It runs through the CTRL-170 driver from main after the fix is merged (spec
  `experiments/controller/ctrl170_e1.toml`, log tag `C170E`, run `ctrl170r3qe1_s1`). Its artifacts go under
  `logs/controller/ctrl170/data/e1/`, so the flown defective artifact is kept.
- **Reference row:** right after it, R2L-B, the BINARY twin of the R2L-Q reference (CTRL-147 r2lb s1, 100k it), is scored on
  the same HOLD VAL cell (`ref_score --ref r2lb`).
- **Scoring:** CPU while IDS flow 7775 runs (the driver's child env sets `WNN_CONTROLLER_GPU_EVAL=0`). One controller run at a
  time.
- **Reporting:** the re-flight's verdict is reported as "R3-Q (erratum E1 re-flight)" next to the original FAIL, never in
  place of it.

## 9. The n = 3 read of R3 (added 23/12/2026, before any s2 / s3 run; Luiz approved it the same evening)

- **What flies:** R3-Q and R3-B on s2 and s3, exactly as the s1 runs on ABI 118 (§8 E1.4 and the R3-B re-flight): 5 000 it,
  `step_evidence reset`, the HOLD VAL cell, the HOLD gate of §3. Spec `experiments/controller/ctrl170_n3.toml`, log tag
  `C170N`. s1-s3 pool into the n = 3 row.
- **Rule, per arm:** the arm holds at n = 3 if **every one of its three seeds passes the HOLD gate**. No re-tuning on VAL.
- **Then:** an arm that holds is read **once** on TEST (hold, the 35 TEST units x 100 episodes, all three seeds), and a
  figure-8 probe gets its own section here before it flies. An arm that does not hold is reported and not read on TEST.
- **Attitude diagnostic** (`teacher_free/attitude_split.py`, never a gate): s1 on VAL, whole-episode degrees.

| row (s1, VAL) | err | tilt | heading | heading, hold window |
|---|---|---|---|---|
| R3-Q | 26.78 | 3.22 | 25.14 | 41.82 |
| R3-B | 25.95 | 2.15 | 25.12 | 41.84 |
| R2L-Q | 25.84 | 2.18 | 25.02 | 41.69 |
| R2L-B | 25.60 | 1.26 | 25.19 | 41.96 |
| DAgger base | 1.31 | 1.10 | 0.52 | 0.22 |

  The large err of the teacher-free arms is heading. The SimpleFlight reward pays position, uprightness and a low yaw
  rate, and does not contain the heading (`controller/sf_reward.rs`). A heading term in the reward would be a new arm with its
  own declaration, not a change to this read.

## 10. The heading arm (added 23/12/2026, before any of its runs; replaces §9's queue)

**Luiz, 23/12/2026 evening:** the arm with the heading in the reward flies first, and the plain R3 does not fly s2 / s3. If the
heading improves it, the heading arm goes to n = 3. §9's plain queue was disarmed before any run; its diagnostic stands.

- **The change, training reward only:** SimpleFlight's reward + 5·e^(−d) · w · e^(−|ψ|), ψ = the heading error in rad (target
  heading 0), **w = 1** (`--heading-weight 1`, `controller/sf_reward.rs` `heading_reward`). It has the position term's own
  shape, gated by position like the uprightness and spin terms. Near the setpoint 10° of heading costs about what 0.1 m
  costs. w is declared, not tuned.
- **What does not change:** memory, ladder, connections, coins, commit rule, 5 000 it, the HOLD VAL cell, the HOLD gate. VAL
  sf_return stays SimpleFlight's (no heading term), so it compares with the plain rows. Weight 0 is bit-identical to the
  plain R3.
- **What flies:** R3-Q and R3-B, s1, VAL only. Spec `experiments/controller/ctrl170_heading.toml`, log tag `C170H`.
- **Rule, against the plain s1 run of the same arm:** the heading **improves** an arm if VAL err goes down and stable % goes
  up while the HOLD gate still passes. succ, pos, sf_return and the tilt / heading split are reported beside it.
- **Then:** if at least one arm improves, both fly s2 and s3 (QUAD and BINARY stay paired) at the same weight, and an arm
  holds at n = 3 if every seed passes the HOLD gate. TEST is read once, only for an arm that holds.
- **Where the code lives:** the config and trainer are in `control_bench/teacher_free/heading_reward_*.py`, because
  `src/wnn/control` is pinned while the paper set flies. They move into `wnn.control` with the next ABI after it.

### 10.1 The s1 read (23/12/2026 21:33 EST; HOLD VAL cell, tuning numbers, never reported)

| arm | reward | succ % | pos median (m) | sf_return | err (°) | tilt (°) | heading (°) | stable % |
|---|---|---|---|---|---|---|---|---|
| R3-Q | plain | 99.8 | 0.112 | 5442.5 | 26.78 | 3.22 | 25.14 | 6.6 |
| R3-Q | + heading | 100.0 | 0.122 | 5393.1 | 10.66 | 3.39 | 8.80 | 22.4 |
| R3-B | plain | 94.5 | 0.241 | 4952.2 | 25.95 | 2.15 | 25.12 | 10.1 |
| R3-B | + heading | 96.5 | 0.214 | 5008.9 | 25.28 | 2.08 | 24.52 | 9.6 |

Rule: **R3-Q improves** (err down, stable % up, gate passes). **R3-B does not** (err down, stable % down, gate passes). One arm
is enough, so both fly s2 and s3 at the same weight: `experiments/controller/ctrl170_heading_n3.toml`.

### 10.2 The n = 3 read and the TEST plan (23/12/2026 23:30 EST, written before any TEST episode of these arms)

HOLD VAL cell, heading arm (w = 1), tuning numbers:

| arm | seed | succ % | pos median (m) | sf_return | err (°) | tilt (°) | heading (°) | stable % | HOLD gate |
|---|---|---|---|---|---|---|---|---|---|
| R3-Q | s1 | 100.0 | 0.122 | 5393.1 | 10.66 | 3.39 | 8.80 | 22.4 | PASS |
| R3-Q | s2 | 100.0 | 0.119 | 5412.5 | 3.86 | 2.85 | 1.89 | 87.2 | PASS |
| R3-Q | s3 | 99.6 | 0.111 | 5438.5 | 11.82 | 3.42 | 9.78 | 43.9 | PASS |
| R3-B | s1 | 96.5 | 0.214 | 5008.9 | 25.28 | 2.08 | 24.52 | 9.6 | PASS |
| R3-B | s2 | 99.9 | 0.166 | 5204.0 | 24.55 | 2.96 | 23.56 | 8.1 | PASS |
| R3-B | s3 | 99.4 | 0.148 | 5282.9 | 24.98 | 2.69 | 24.00 | 7.1 | PASS |

Both arms hold at n = 3 (every seed passes the gate), so both are read **once** on TEST: the standard all-in hold (10 s, every
perturbation, mocap position sensor, 35 TEST units x 100 episodes), all three seeds, the final memories above, no choice left.
Reader `control_bench/teacher_free/test_read.py`: the standard scorer (`scoring/long_score.py`) with the teacher-free controller
supplied in place of a winner file; it refuses a second read. Checks before the read, no TEST episode of these arms: the DAgger
base under the HOLD argv gives the rows of its own argv bit for bit (s1, s2, s3), and the R3-Q memory flies on VAL units.
No figure-8 read: it needs its own section first.

### 10.3 The TEST read (23/12/2026 23:28 EST, commit 21d18ff62, ABI 118; read once)

Standard all-in hold, 10 s, mocap, 35 TEST units x 100 episodes per seed. Files: `logs/controller/ctrl170/data/test/`.

| arm | stable % | err ° | heading ° | pos m (every episode) | succ % | pos m (succ episodes) | tilt ° (succ episodes) |
|---|---|---|---|---|---|---|---|
| R3-Q s1 | 49.25 | 12.91 | 11.18 | 0.514 | 93.66 | 0.103 | 2.44 |
| R3-Q s2 | 95.17 | 6.67 | 5.17 | 0.497 | 95.54 | 0.076 | 1.87 |
| R3-Q s3 | 39.60 | 19.22 | 17.96 | 0.244 | 98.97 | 0.094 | 2.26 |
| R3-Q mean | 61.34 | 12.93 | 11.44 | 0.418 | 96.06 | 0.091 | 2.19 |
| R3-B s1 | 4.68 | 47.36 | 46.47 | 2.801 | 62.77 | 0.144 | 1.76 |
| R3-B s2 | 4.02 | 47.92 | 46.79 | 1.192 | 79.11 | 0.159 | 3.21 |
| R3-B s3 | 4.48 | 48.24 | 46.87 | 2.998 | 79.74 | 0.126 | 2.54 |
| R3-B mean | 4.40 | 47.84 | 46.71 | 2.330 | 73.88 | 0.143 | 2.56 |

R3-Q keeps the setpoint on 96.06 % of the TEST episodes with about 16.6 k written cells and no teacher; its heading is held on one seed
of three (s2). R3-B loses the setpoint on a quarter of the episodes and never holds its heading. Both are below their VAL numbers;
the TEST episodes are longer (10 s) and carry the TEST units and perturbation cell, and the cause of the drop is not measured here.

## 11. The start-heading arm (added 24/12/2026, before any of its runs)

**Luiz, 24/12/2026 morning:** find out why the heading varies between seeds, VAL only, and whether stability can be improved.

### 11.1 The diagnosis (heading arm of section 10, HOLD VAL cell, 20 units per seed, no TEST episode)

- **It is a runaway of some units, not a general wobble.** Tilt is 2.9 to 3.4 deg on every seed. In the hold window R3-Q's heading
  is within about 2 deg on most units and 5 to 54 deg on the others: more than 5 deg on 10, 1 and 10 of 20 units (s1, s2, s3).
- **The wiring is not the cause.** All 64 yaw neurons read yaw_err, yaw_err_i and gyro_z on every seed, with near-equal wire counts.
- **The yaw memory is one-sided or empty.** Sweeping yaw_err (integral on the same side, the rest at hover) through the trained
  memories: s2 commands yaw on both sides up to about 13 deg, s1 is weak on its negative side, s3 on its positive side; beyond about
  30 deg every seed commands almost nothing. R3-B s1's yaw bank commands almost nothing anywhere (s2, s3 not swept).
- **The runaways go to the weak side:** all 10 of s3's, 8 of s1's 10 (signed heading per unit; one s1 unit goes 52 deg the other way).
- **Training rarely shows a large heading error:** its episodes start within +-5 deg, so which side is learned is left to chance.
- **The horizon is not the cause of the VAL to TEST drop:** on VAL, 30 episodes per unit, R3-Q at 10 s against 5 s has stable
  50.0 / 99.5 / 50.3 against 22.0 / 87.7 / 43.8 %.

### 11.2 The arm

- **The change:** the TRAINING episodes start with a heading drawn within **+-30 deg** instead of +-5 (`--start-yaw-deg 30`). 30 deg is
  declared, not tuned: it is the evaluator's own default start range and lies inside the yaw_err ladder (outer cuts +-40 to 44 deg).
- **What does not change:** the heading term (w = 1), memory, ladder, connections, coins, commit rule, 5 000 it, the HOLD VAL cell (its
  episodes start within +-5 deg) and the HOLD gate. Option off = the heading arm, iteration for iteration (checked over 60).
- **What flies:** R3-Q and R3-B, s1 to s3, VAL only. Specs `experiments/controller/ctrl170_start_yaw.toml`
  (R3-Q) and `ctrl170_start_yaw_b.toml` (R3-B, right after), log tag `C170Y`. All three
  seeds at once, because the effect under test is the spread between seeds.
- **Rule, against section 10's runs of the same arm, seed by seed:** the start heading **improves** an arm if the 3-seed mean VAL err
  goes down and mean stable % goes up, neither is worse on more than one seed, and every seed passes the HOLD gate. succ, pos, the
  tilt / heading split and the number of units above 5 deg of heading in the hold window are reported beside it.
- **Risk:** the wide start spends evidence on heading, so succ or pos may get worse. Reported, not gated beyond the HOLD gate.
- **TEST:** not read here. The heading arm's TEST read (10.3) stands as read; a TEST read of this arm needs its own section and Luiz's word.

### 11.3 R3-Q read (24/12/2026, VAL only): the wide start does NOT improve; it makes heading worse on every seed

| seed | training start | stable % | err deg | tilt deg | heading deg | heading, hold window deg | units above 5 deg (of 20) | succ % | pos m |
|---|---|---|---|---|---|---|---|---|---|
| s1 | +-5 deg | 22.45 | 10.66 | 3.39 | 8.80 | 9.85 | 10.0 | 99.95 | 0.123 |
| s1 | +-30 deg | 6.50 | 16.01 | 3.79 | 14.03 | 21.05 | 17.0 | 99.95 | 0.121 |
| s2 | +-5 deg | 87.25 | 3.86 | 2.85 | 1.89 | 0.84 | 1.0 | 99.95 | 0.120 |
| s2 | +-30 deg | 5.00 | 19.74 | 3.56 | 17.98 | 28.49 | 19.0 | 99.95 | 0.125 |
| s3 | +-5 deg | 43.95 | 11.82 | 3.42 | 9.78 | 12.29 | 10.0 | 99.55 | 0.115 |
| s3 | +-30 deg | 16.25 | 14.71 | 4.07 | 12.47 | 18.01 | 8.0 | 99.05 | 0.111 |
| mean | +-5 deg | 51.22 | 8.78 | 3.22 | 6.82 | 7.66 | 7.0 | 99.82 | 0.119 |
| mean | +-30 deg | 9.25 | 16.82 | 3.81 | 14.83 | 22.52 | 14.7 | 99.65 | 0.119 |

- **Verdict by the rule of 11.2:** not improved: err is higher and stable lower on 3 of 3 seeds. Every seed still passes the HOLD gate.
- **What the memories show (same sweep as 11.1):** the wide start did not teach both sides. s1 and s2 lost most of the command they
  had at about 4 deg, on both sides; s3 is still one-sided (now weak above about 14 deg on its positive side). Beyond +-50 deg all stay near
  zero. The yaw bank did not grow (stored cells 1765 / 1323 / 2015 against 1647 / 2286 / 2449).
- **Reading (a hypothesis, not tested):** the same budget is spread over more headings, so each one gets less evidence.
- **R3-B** still flies as declared (its pair); it cannot change the R3-Q verdict.

### 11.4 R3-B read (24/12/2026, VAL only): not improved, about the same

| seed | arm | stable % | err deg | tilt deg | heading deg | heading, hold window deg | units above 5 deg (of 20) | succ % | pos m |
|---|---|---|---|---|---|---|---|---|---|
| s1 | +-5 deg | 9.60 | 25.28 | 2.08 | 24.52 | 40.73 | 18.0 | 96.45 | 0.235 |
| s1 | +-30 deg | 9.60 | 25.91 | 2.46 | 25.09 | 41.82 | 18.0 | 97.25 | 0.211 |
| s2 | +-5 deg | 8.10 | 24.55 | 2.96 | 23.56 | 39.25 | 19.0 | 99.90 | 0.172 |
| s2 | +-30 deg | 8.90 | 24.49 | 2.62 | 23.62 | 39.40 | 19.0 | 100.00 | 0.156 |
| s3 | +-5 deg | 7.10 | 24.98 | 2.69 | 24.00 | 40.09 | 19.0 | 99.40 | 0.214 |
| s3 | +-30 deg | 8.95 | 24.79 | 2.19 | 24.05 | 40.16 | 19.0 | 99.25 | 0.247 |
| mean | +-5 deg | 8.27 | 24.94 | 2.58 | 24.03 | 40.02 | 18.7 | 98.58 | 0.207 |
| mean | +-30 deg | 9.15 | 25.07 | 2.42 | 24.25 | 40.46 | 18.7 | 98.83 | 0.205 |

- **Verdict by the rule of 11.2:** not improved: mean stable is up 0.9 points, but mean err is not down (25.07 against 24.94 deg). Every
  seed passes the HOLD gate. Heading still runs away on 18 to 19 of 20 units with either start.
- **The start-heading arm is closed:** not improved on R3-Q (11.3) or R3-B.

## 12. Heading weight 3 (added 24/12/2026, before any of its runs; Luiz: yes, 24/12)

- **Hypothesis:** the yaw memory is short of evidence, so a stronger heading term in the training reward teaches it to correct on both
  sides and fewer units run away.
- **The change:** `--heading-weight 3` instead of 1. The start heading is back at +-5 deg (section 11 did not improve). Memory, ladder,
  connections, coins, commit rule, 5 000 it, the HOLD VAL cell and the HOLD gate do not change. 3 is declared, not tuned.
- **What flies:** R3-Q s1 to s3, then R3-B s1 to s3, VAL only. Specs `experiments/controller/ctrl170_heading_w3.toml` and
  `ctrl170_heading_w3_b.toml`, log tag `C170W`.
- **Rule:** that of 11.2, against section 10's w = 1 runs of the same arm, seed by seed: improved = the 3-seed mean VAL err goes down and
  mean stable % goes up, neither is worse on more than one seed, and every seed passes the HOLD gate. succ, pos, the tilt / heading
  split and the number of units above 5 deg are reported beside it.
- **Not comparable across weights:** the training return (the weight is in it). The VAL sf_return has no heading term and stays comparable.
- **Risk:** position or tilt may get worse, because heading takes a larger share of the reward.
- **TEST:** not read here; a TEST read needs its own section and Luiz's word.

### 12.1 R3-Q read (24/12/2026, VAL only): IMPROVED on 3 of 3 seeds

| seed | arm | stable % | err deg | tilt deg | heading deg | heading, hold window deg | units above 5 deg (of 20) | succ % | pos m |
|---|---|---|---|---|---|---|---|---|---|
| s1 | w = 1 | 22.45 | 10.66 | 3.39 | 8.80 | 9.85 | 10.0 | 99.95 | 0.123 |
| s1 | w = 3 | 96.70 | 3.19 | 2.90 | 0.84 | 0.42 | 0.0 | 100.00 | 0.113 |
| s2 | w = 1 | 87.25 | 3.86 | 2.85 | 1.89 | 0.84 | 1.0 | 99.95 | 0.120 |
| s2 | w = 3 | 96.65 | 3.38 | 2.99 | 1.09 | 0.50 | 0.0 | 100.00 | 0.121 |
| s3 | w = 1 | 43.95 | 11.82 | 3.42 | 9.78 | 12.29 | 10.0 | 99.55 | 0.115 |
| s3 | w = 3 | 94.00 | 5.02 | 2.89 | 2.73 | 4.27 | 1.0 | 99.95 | 0.103 |
| mean | w = 1 | 51.22 | 8.78 | 3.22 | 6.82 | 7.66 | 7.0 | 99.82 | 0.119 |
| mean | w = 3 | 95.78 | 3.86 | 2.93 | 1.55 | 1.73 | 0.3 | 99.98 | 0.113 |

- **Verdict by the rule of 11.2:** improved: mean err 3.86 against 8.78 deg and mean stable 95.78 against 51.22 %, both better on 3 of 3
  seeds, and every seed passes the HOLD gate.
- **Where the gain is:** heading, 1.55 against 6.82 deg. The declared risk did not show in the means: tilt 2.93 against 3.22 deg, pos
  0.113 against 0.119 m, succ 99.98 against 99.82 %. Seed by seed, s2's tilt is 0.14 deg higher and its pos 0.001 m higher.
- **What is left:** one unit of 60 is still above 5 deg (s3; against 21 of 60).
- **What the memories show (same sweep as 11.1):** at about 4 deg, with the integral on the same side, all three seeds now command yaw on
  both sides (positive side 0.270 / 0.112 / 0.251 against 0.074 / 0.178 / 0.020). It is not even further out: at about 13 deg s2 and s3
  are weak on their positive side (-0.010 and 0.048), and beyond about 50 deg all stay near zero. So a unit pushed far out may still not
  come back; the gain is that fewer units get that far.
- VAL numbers, for tuning only. **R3-B** flies next as declared.

### 12.2 R3-B read (24/12/2026, VAL only): improved by the rule, but one seed carries it

| seed | arm | stable % | err deg | tilt deg | heading deg | heading, hold window deg | units above 5 deg (of 20) | succ % | pos m |
|---|---|---|---|---|---|---|---|---|---|
| s1 | w = 1 | 9.60 | 25.28 | 2.08 | 24.52 | 40.73 | 18.0 | 96.45 | 0.235 |
| s1 | w = 3 | 8.50 | 25.95 | 2.72 | 24.97 | 41.62 | 18.0 | 95.25 | 0.242 |
| s2 | w = 1 | 8.10 | 24.55 | 2.96 | 23.56 | 39.25 | 19.0 | 99.90 | 0.172 |
| s2 | w = 3 | 67.50 | 7.37 | 2.50 | 5.90 | 7.72 | 6.0 | 99.90 | 0.161 |
| s3 | w = 1 | 7.10 | 24.98 | 2.69 | 24.00 | 40.09 | 19.0 | 99.40 | 0.214 |
| s3 | w = 3 | 8.00 | 24.87 | 2.66 | 23.91 | 39.94 | 19.0 | 99.10 | 0.212 |
| mean | w = 1 | 8.27 | 24.94 | 2.58 | 24.03 | 40.02 | 18.7 | 98.58 | 0.207 |
| mean | w = 3 | 28.00 | 19.40 | 2.62 | 18.26 | 29.76 | 14.3 | 98.08 | 0.205 |

- **Verdict by the rule of 11.2:** improved: mean err 19.40 against 24.94 deg, mean stable 28.00 against 8.27 %; s1 is a little worse on both, s2 and
  s3 are better, and every seed passes the HOLD gate.
- **It is s2 alone:** stable 67.50 against 8.10 %. s3 moves by 0.9 points and 0.1 deg, s1 by -1.1 points and +0.7 deg: both still run away on 18 to 19
  of 20 units. Two of three BINARY seeds do not learn heading at weight 3.
- **What the memories show (same sweep as 11.1):** s2's yaw memory now commands on both sides at about 4 deg (-0.146 / +0.093, integral on the same
  side; about 0 at weight 1). Those of s1 and s3 stay almost empty (at most 0.03 there).
- succ 98.08 against 98.58 %, pos 0.205 against 0.207 m, tilt 2.62 against 2.58 deg: about the same.
- Both arms hold at n = 3, so both are read on TEST (section 13).

## 13. The one TEST read of heading weight 3 (added 24/12/2026 10:22 EST, before any TEST episode of these arms; Luiz: yes, 24/12)

- **State when written:** R3-Q read on VAL (12.1, improved); R3-B s1 seen on VAL (stable 8.5 %, err 25.95 deg), s2 finished but not looked at,
  s3 training. No weight 3 memory has flown a TEST episode.
- **What is read:** R3-Q and R3-B stay paired, as in section 10. An arm is read if it holds at n = 3 (every seed passes the HOLD gate), improved
  or not. All three seeds, the final memories in `logs/controller/ctrl170/data/heading_w3/`, no choice left.
- **When:** after R3-B s3 has ended and its VAL read is recorded in 12.2, all seeds together.
- **The cell:** that of 10.2, unchanged: the standard all-in hold (10 s, every perturbation, mocap position sensor, 35 TEST units x 100
  episodes), reader `control_bench/teacher_free/test_read.py`, output `logs/controller/ctrl170/data/test/ctrl170r3{q,b}w_s*`. It refuses a second read.
- **What is reported:** the table of 10.3, with the weight 1 TEST rows beside it, per seed and mean, whatever the result.
- **What it answers:** does the VAL gain carry over to TEST? It does for an arm if its 3-seed mean stable % is above and mean err below weight
  1's TEST means (R3-Q 61.34 % and 12.93 deg; R3-B 4.40 % and 47.84 deg), neither worse on more than one seed.
- **What it does not do:** the weight was chosen on VAL and does not change on this read; no tuning follows from TEST numbers.
- **Expected (R3-Q):** succ and err worse than on VAL, as at weight 1 (succ 99.82 % on VAL, 96.06 % on TEST; err 8.78 and 12.93 deg). The two cells
  differ: TEST episodes are 10 s, not 5 s, on the TEST units.
- **Checks before the read:** the DAgger base under the HOLD argv equals its own argv bit for bit, and the weight 3 memories fly on VAL units.
  Both done 24/12 10:22 EST: base s1 IDENTICAL (2 units); R3-Q s1 to s3 fly (2 VAL units each).
- No figure-8 read: it needs its own section first.

### 13.1 The TEST read (24/12/2026 10:34 EST, commit ffa91d5d2, ABI 118; read once)

Standard all-in hold, 10 s, mocap, 35 TEST units x 100 episodes per seed. Files: `logs/controller/ctrl170/data/test/ctrl170r3{q,b}w_s*`. The w = 1
rows are those of 10.3 (means here are means of the three seeds, which moves two of 10.3's rounded means slightly).

| arm | weight | stable % | err deg | heading deg | pos m (every episode) | succ % | pos m (succ episodes) | tilt deg (succ episodes) | units with mean heading above 5 deg (of 35) |
|---|---|---|---|---|---|---|---|---|---|
| R3-Q s1 | 1 | 49.25 | 12.91 | 11.18 | 0.514 | 93.66 | 0.103 | 2.44 | 14 |
| R3-Q s1 | 3 | 99.82 | 2.39 | 0.80 | 0.385 | 99.29 | 0.086 | 2.05 | 0 |
| R3-Q s2 | 1 | 95.17 | 6.67 | 5.17 | 0.497 | 95.54 | 0.076 | 1.87 | 2 |
| R3-Q s2 | 3 | 99.80 | 2.56 | 0.97 | 0.319 | 99.37 | 0.082 | 2.14 | 0 |
| R3-Q s3 | 1 | 39.60 | 19.22 | 17.96 | 0.244 | 98.97 | 0.094 | 2.26 | 21 |
| R3-Q s3 | 3 | 94.54 | 5.74 | 4.05 | 0.199 | 98.46 | 0.069 | 2.15 | 4 |
| **R3-Q mean** | 1 | 61.34 | 12.93 | 11.44 | 0.418 | 96.06 | 0.091 | 2.19 | 12.3 |
| **R3-Q mean** | 3 | 98.05 | 3.56 | 1.94 | 0.301 | 99.04 | 0.079 | 2.11 | 1.3 |
| R3-B s1 | 1 | 4.68 | 47.36 | 46.47 | 2.801 | 62.77 | 0.144 | 1.76 | 33 |
| R3-B s1 | 3 | 3.91 | 48.01 | 46.78 | 2.806 | 61.26 | 0.147 | 2.49 | 33 |
| R3-B s2 | 1 | 4.02 | 47.92 | 46.79 | 1.192 | 79.11 | 0.159 | 3.21 | 33 |
| R3-B s2 | 3 | 52.65 | 11.58 | 10.28 | 1.002 | 91.31 | 0.127 | 2.32 | 15 |
| R3-B s3 | 1 | 4.48 | 48.24 | 46.87 | 2.998 | 79.74 | 0.126 | 2.54 | 33 |
| R3-B s3 | 3 | 4.51 | 48.22 | 46.68 | 2.864 | 77.14 | 0.127 | 2.35 | 33 |
| **R3-B mean** | 1 | 4.39 | 47.84 | 46.71 | 2.330 | 73.88 | 0.143 | 2.50 | 33.0 |
| **R3-B mean** | 3 | 20.36 | 35.93 | 34.58 | 2.224 | 76.57 | 0.134 | 2.39 | 27.0 |

- **R3-Q: the VAL gain carries over,** stable and err better on 3 of 3 seeds. succ is better on s1 and s2 and 0.5 points lower on s3.
- **R3-B: it carries over by the rule, through s2 alone,** as on VAL. s1 and s3 do not hold their heading at either weight.
- **What is left on R3-Q:** pos over every episode (0.301 m) is far above pos over the succ episodes (0.079 m), so the 1 % of episodes that lose
  the setpoint go far. s3 still has 4 of 35 units with a heading error above 5 deg.
- n = 3. The cell is the one of the standard all-in table, so the rows can stand beside it; that table has other seed counts.

## 14. Figure-8 probe of R3-Q at heading weight 3 (added 24/12/2026, before any figure-8 episode of these arms; Luiz: yes, 24/12)

- **Question:** can a memory trained only on HOLD episodes follow a moving reference? The paper arms are judged on the figure-8 too; R3-Q has only
  been read on hold.
- **What is read:** the final R3-Q weight 3 memories, s1 to s3 (`logs/controller/ctrl170/data/heading_w3/`), as they are. Nothing is trained.
- **The cell:** the paper arms' figure-8 (`scoring/track.py`): 2 m x 1 m, T = 15 / 5.5 / 3.5 s, 1 s ramp + 4 laps, every perturbation, mocap position
  sensor, 100 episodes per unit, but on each run's **20 VAL units**, not the TEST units. Reader
  `control_bench/teacher_free/track_read.py`, output `logs/controller/ctrl170/data/track_w3/`.
- **Beside it, on the same units:** the paired teacher-trained base run sN (it was trained on the figure-8). It gives the scale; it is not a rival here.
- **Reported:** succ %, RMSExy, RMSE3, err and trk-stbl % per seed and mean, for the three periods, whatever the result.
- **Rule:** R3-Q **tracks** at a period if its 3-seed mean succ is at least 90 % and no seed is below 80 %.
- **TEST:** not read here. If R3-Q tracks at T = 15 and 5.5 s, a TEST read is proposed to Luiz in its own section.
- **R3-B** is not flown: two of its three seeds do not hold their heading (13.1).
- **Expected:** worse than the base at every period, most at 3.5 s: training never showed it a moving reference.
- **Check before the read:** the base under the HOLD argv flies the same figure-8 as under its own argv, bit for bit (24/12, s1, 1 VAL unit, three
  periods: IDENTICAL).

### 14.1 The probe read (24/12/2026 19:21 EST, VAL only): R3-Q does not track at any period

| arm | T s | succ % s1 / s2 / s3 | succ % mean | RMSExy m (succ episodes) | RMSE3 m (succ episodes) | err deg | trk-stbl % |
|---|---|---|---|---|---|---|---|
| R3-Q w = 3 | 15 | 43.55 / 63.55 / 61.70 | 56.27 | 0.179 | 0.210 | 18.13 | 58.10 |
| base (teacher-trained) | 15 | 98.60 / 100.00 / 98.45 | 99.02 | 0.167 | 0.176 | 1.77 | 99.97 |
| R3-Q w = 3 | 5.5 | 0.00 / 0.00 / 0.00 | 0.00 | none | none | 55.81 | 0.00 |
| base (teacher-trained) | 5.5 | 95.75 / 99.75 / 96.80 | 97.43 | 0.240 | 0.252 | 3.17 | 99.85 |
| R3-Q w = 3 | 3.5 | 0.00 / 0.00 / 0.00 | 0.00 | none | none | 63.60 | 0.00 |
| base (teacher-trained) | 3.5 | 94.25 / 98.70 / 96.95 | 96.63 | 0.286 | 0.300 | 8.11 | 99.45 |

- **Verdict by the rule of section 14:** does not track at 15, 5.5 or 3.5 s. No TEST read is proposed.
- At 15 s the episodes that do not lose the figure fly it about as closely as the base (RMSExy 0.179 against 0.167 m); at 5.5 and 3.5 s every
  episode loses it.
- **What it says:** the hold result (13.1) does not carry over to a moving reference. The memory never saw one in training. Whether the same
  rule can learn the figure-8 when trained on it is a separate question, not answered here.

## 15. Why BINARY's yaw memory stays empty (diagnosis, 24/12/2026; Luiz: yes, 24/12; no new arm)

R3-B at heading weight 3, s1 to s3, trained again exactly as flown (final cells identical to the flown memories on 3 of 3 seeds), with the
stored output cells saved every 50 iterations. Scripts and snapshots: `logs/controller/ctrl170/data/diag/yaw_replay/`.

| seed | yaw cells at it 500 | 1000 | 2000 | 3000 | 4000 | 5000 | yaw neurons used (of 64) at 5000 | cells per other bank at 5000 | VAL stable % (12.2) |
|---|---|---|---|---|---|---|---|---|---|
| s1 | 8 | 11 | 24 | 40 | 52 | 64 | 10 | 1318 to 1596 | 8.50 |
| s2 | 11 | 19 | 48 | 85 | 239 | 408 | 55 | 1531 to 1794 | 67.50 |
| s3 | 7 | 14 | 25 | 36 | 44 | 57 | 14 | 1628 to 1699 | 8.00 |

- **It is not erased, it does not start.** Of the yaw cells ever gained, 1 of 65, 0 of 408 and 1 of 58 were lost again.
- **Where the few cells are:** 95 % (s1) and 88 % (s3) of the yaw neurons' stored cells sit in the first 4 levels of each half. On s2, 25 %.
- **The likely cause is the BINARY credit rule** (`reward_writes.rs` `window_eligibility`): a decision credits only the levels within +-delta (4 of 64)
  of the bank's present command, so an untrained bank can learn on 8 of its 64 neurons, and the next levels open only after the first are filled
  for that input. QUAD credits every cell that can still move, all 64 at the start (its own window defect was fixed in erratum E1); its yaw bank
  holds 3481 to 4093 cells at weight 3.
- **Why yaw and not the other banks (a reading, not tested):** the same window applies to all four; thrust, roll and pitch decide whether the drone
  survives, so their evidence is strong enough to climb the levels. The heading evidence is weak.
- **s2 fits this:** its yaw bank stayed small until about iteration 2500, passed level 6, then grew to 408 cells. s1 and s3 were still
  growing slowly when the 5 000 iterations ended.
- **What is not shown:** that changing the rule repairs it. That needs an arm of its own, with its own section and Luiz's word.

## 16. BINARY credit on the whole bank (added 24/12/2026, before any of its runs; Luiz: yes, 24/12)

- **Hypothesis:** BINARY's yaw memory does not start because a decision credits only 8 of a bank's 64 cells (section 15). Credit all 64 and it starts
  on every seed, so heading is held.
- **The change:** `--binary-credit bank` (`controller/binary_credit.rs`): every cell of the bank is credited with the coin, E one way and I the other.
  The heading weight stays 3. Memory, ladder, connections, coins, commit rule, 5 000 it, the HOLD VAL cell and the HOLD gate do not change. The
  rule applies to all four banks, not to yaw alone.
- **Not quite QUAD's rule, on purpose:** QUAD skips a cell that cannot move further. An unwritten BINARY cell can only move up, so skipping would
  credit it on one side of the coin only, and the z test needs both (a cell visited in good moments would fill whatever the coin said). So every
  cell is credited both ways; one already at its commit value is not written.
- **What flies:** R3-B s1 to s3, VAL only. Spec `experiments/controller/ctrl170_binary_credit.toml`, log tag `C170B`, wheel `wnn7/site118_credit`.
- **Rule:** that of 11.2, against 12.2's w = 3 runs, seed by seed: improved = the 3-seed mean VAL err goes down and mean stable % goes up, neither is
  worse on more than one seed, and every seed passes the HOLD gate. Beside it: succ, pos, steady err, the tilt / heading split, units above 5 deg, and
  the yaw neurons used (of 64) per seed.
- **The hypothesis itself holds** only if the yaw bank uses at least 32 of its 64 neurons on all three seeds AND no seed stays below 50 % stable.
- **Risk:** many cells flip on the same evidence, so the command may be coarser (err, steady err and tilt would show it); more cells are stored.
- **Seen before this section was written:** the option-off check (400 it: the new wheel gives the flown wheel's memories cell for cell, R3-B and R3-Q s1)
  and one 400-iteration training of s1 with the option on, to see that it runs: 49 yaw neurons used against 4, greedy training flights lost 0 % against 97 %.
  No VAL or TEST episode.
- **TEST:** not read here; a TEST read needs its own section and Luiz's word.

### 16.1 The read (24/12/2026 23:41 EST, VAL only): IMPROVED on 3 of 3 seeds, and the hypothesis holds

"8 of 64" = the flown credit window (12.2's w = 3 runs), "whole bank" = this section. Same VAL units, same training budget. Files:
`logs/controller/ctrl170/data/binary_credit/` and `.../split_binary_credit/`. Steady err = the whole attitude error over the hold window.

| seed | credit | stable % | err deg | steady err deg | tilt deg | heading deg | heading, hold window deg | units above 5 deg of heading, hold window (of 20) | succ % | pos m | yaw neurons used (of 64) | TRUE cells |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1 | 8 of 64 | 8.50 | 25.95 | 41.73 | 2.72 | 24.97 | 41.62 | 18 | 95.25 | 0.242 | 10 | 4572 |
| s1 | whole bank | 98.20 | 2.95 | 0.97 | 2.67 | 0.79 | 0.43 | 0 | 100.00 | 0.114 | 64 | 8066 |
| s2 | 8 of 64 | 67.50 | 7.37 | 8.25 | 2.50 | 5.90 | 7.72 | 6 | 99.90 | 0.161 | 55 | 5413 |
| s2 | whole bank | 96.25 | 3.18 | 1.11 | 2.89 | 0.88 | 0.45 | 0 | 100.00 | 0.127 | 64 | 9105 |
| s3 | 8 of 64 | 8.00 | 24.87 | 40.09 | 2.66 | 23.91 | 39.94 | 19 | 99.10 | 0.212 | 14 | 5017 |
| s3 | whole bank | 98.70 | 2.88 | 0.75 | 2.55 | 0.84 | 0.43 | 0 | 100.00 | 0.100 | 64 | 8522 |
| mean | 8 of 64 | 28.00 | 19.40 | 30.03 | 2.62 | 18.26 | 29.76 | 14.3 | 98.08 | 0.205 | 26.3 | 5001 |
| mean | whole bank | 97.72 | 3.00 | 0.95 | 2.71 | 0.84 | 0.44 | 0.0 | 100.00 | 0.114 | 64.0 | 8564 |

- **Verdict by the rule:** improved: err and stable are better on 3 of 3 seeds, and every seed passes the HOLD gate.
- **The hypothesis holds:** all 64 yaw neurons are used on all three seeds (bar: 32) and the lowest seed is 96.25 % stable (bar: 50 %).
- **The other banks fill too:** all 64 neurons on every bank and seed, where the window used 32 to 60 on the first three. pos is better on 3 of 3
  seeds, so part of the gain may not be yaw; this arm changes all four banks at once and cannot split it.
- **The declared risk:** the mean tilt is 0.08 deg higher, from s2 alone (2.89 against 2.50); s1 and s3 are lower. Stored cells go up by about 1.7 times.
- **Beside R3-Q at weight 3 (12.1, VAL means):** stable 97.72 against 95.78 %, err 3.00 against 3.86 deg, pos 0.114 against 0.113 m. BINARY is now at
  QUAD's level; R3-Q s3 (94.00 %, 5.02 deg) makes most of the difference, so at n = 3 this is not a claim that BINARY is better.
- VAL numbers, for tuning only; HOLD only, no figure-8 flown. TEST not read.

## 17. The one TEST read of the whole-bank BINARY credit (added 25/12/2026 11:42 EST, before any TEST episode of this arm; Luiz: yes, 25/12)

- **State when written:** the arm is read on VAL (16.1, improved on 3 of 3 seeds, every seed passes the HOLD gate). No memory of it has flown a TEST episode.
- **What is read:** R3-B with `--binary-credit bank` at heading weight 3, s1 to s3, the final memories in `logs/controller/ctrl170/data/binary_credit/`,
  no choice left. R3-Q does not change with this option, so its TEST read is that of 13.1.
- **The cell:** that of 10.2 and 13, unchanged: the standard all-in hold (10 s, every perturbation, mocap position sensor, 35 TEST units x 100
  episodes), reader `control_bench/teacher_free/test_read.py`, wheel `wnn7/site118_credit`, output
  `logs/controller/ctrl170/data/test/ctrl170r3bc_s*`. It refuses a second read.
- **What is reported:** the columns of 13.1, per seed and mean, beside R3-B and R3-Q at weight 3 from 13.1, whatever the result. R3-Q (weight 3) and
  R3-B (whole bank) also get a row each in the standard all-in table (Luiz, 25/12), as teacher-free arms, n = 3.
- **What it answers:** does the VAL gain carry over to TEST? It does if the 3-seed mean stable % is above and mean err below R3-B's TEST means with
  the 8 of 64 window (20.36 % and 35.93 deg), neither worse on more than one seed.
- **What it does not do:** the credit rule was chosen on VAL and does not change on this read; no tuning follows from TEST numbers. BINARY against
  QUAD at n = 3 is shown, not claimed.
- **Expected:** stable and err close to VAL (R3-Q at weight 3: 95.78 % and 3.86 deg on VAL, 98.05 % and 3.56 deg on TEST), and succ a little below
  VAL's 100 % (R3-Q: 99.04 % on TEST), because a TEST episode is 10 s, not 5 s.
- **Checks before the read:** on this wheel the DAgger base under the HOLD argv equals its own argv bit for bit (s1, 2 units: IDENTICAL), and the three
  memories fly on VAL units (2 each). Both done 25/12 11:42 EST.
- No figure-8 read: it needs its own section first.

### 17.1 The TEST read (25/12/2026 11:44 EST, commit 65ef3ba07, ABI 118; read once): the VAL gain carries over on 3 of 3 seeds

Standard all-in hold, 10 s, mocap, 35 TEST units x 100 episodes per seed. Files: `logs/controller/ctrl170/data/test/ctrl170r3bc_s*`. "8 of 64" and R3-Q
are the weight 3 rows of 13.1; steady err (the whole attitude error over the hold window) is added from the same files.

| arm | credit | stable % | err deg | steady err deg | heading deg | pos m (every episode) | succ % | pos m (succ episodes) | tilt deg (succ episodes) | units with mean heading above 5 deg (of 35) |
|---|---|---|---|---|---|---|---|---|---|---|
| R3-B s1 | 8 of 64 | 3.91 | 48.01 | 74.02 | 46.78 | 2.806 | 61.26 | 0.147 | 2.49 | 33 |
| R3-B s1 | whole bank | 99.48 | 2.90 | 1.99 | 0.86 | 0.257 | 99.14 | 0.100 | 2.51 | 0 |
| R3-B s2 | 8 of 64 | 52.65 | 11.58 | 15.17 | 10.28 | 1.002 | 91.31 | 0.127 | 2.32 | 15 |
| R3-B s2 | whole bank | 99.05 | 3.14 | 2.25 | 0.95 | 0.275 | 99.54 | 0.116 | 2.71 | 0 |
| R3-B s3 | 8 of 64 | 4.51 | 48.22 | 74.16 | 46.68 | 2.864 | 77.14 | 0.127 | 2.35 | 33 |
| R3-B s3 | whole bank | 99.17 | 2.71 | 1.67 | 0.81 | 0.600 | 99.11 | 0.074 | 2.25 | 0 |
| **R3-B mean** | 8 of 64 | 20.36 | 35.93 | 54.45 | 34.58 | 2.224 | 76.57 | 0.134 | 2.39 | 27.0 |
| **R3-B mean** | whole bank | 99.23 | 2.92 | 1.97 | 0.87 | 0.377 | 99.27 | 0.097 | 2.49 | 0.0 |
| R3-Q s1 | QUAD | 99.82 | 2.39 | 1.14 | 0.80 | 0.385 | 99.29 | 0.086 | 2.05 | 0 |
| R3-Q s2 | QUAD | 99.80 | 2.56 | 1.38 | 0.97 | 0.319 | 99.37 | 0.082 | 2.14 | 0 |
| R3-Q s3 | QUAD | 94.54 | 5.74 | 7.27 | 4.05 | 0.199 | 98.46 | 0.069 | 2.15 | 4 |
| **R3-Q mean** | QUAD | 98.05 | 3.56 | 3.26 | 1.94 | 0.301 | 99.04 | 0.079 | 2.11 | 1.3 |

- **Verdict by the rule of 17:** it carries over: mean stable 99.23 against 20.36 %, mean err 2.92 against 35.93 deg, both better on 3 of 3 seeds.
- **Heading is held on every unit of every seed** (0 of 35 above 5 deg, against 27.0). succ and pos are better on 3 of 3 seeds too; tilt is 0.10 deg higher.
- **Beside R3-Q:** the BINARY mean is ahead on stable, err and heading, through R3-Q s3 alone; on s1 and s2 QUAD is ahead on stable and err. QUAD is
  ahead on pos and tilt over the succ episodes on every seed. At n = 3 this is not a claim that either is better.
- **What is left:** 0.73 % of episodes lose the setpoint and then go far, so pos over every episode (0.377 m) is far above pos over the succ episodes
  (0.097 m), as for R3-Q (0.96 %, 0.301 and 0.079 m).
- n = 3, HOLD only, no figure-8 flown on TEST. Both arms now have a row in the standard all-in table (`tables/teacher_free_rows.py`).

## 18. Training on holds and figure-8s (added 25/12/2026 12:53 EST, before any of its runs; Luiz: yes, 25/12)

- **Question:** can the same reward rule, with no teacher, learn to follow a moving reference when it is trained on one, and does it keep the hold?
  Trained on holds only, R3-Q does not track (14.1).
- **The change:** `--train-mix base`: the TRAINING episodes are drawn from the paired base run's own mix instead of holds only: 25 % holds, 75 %
  figure-8s, period 3.5 to 20 s (30 % of them drawn from 3.5 to 4.5 s), 25 % of episodes ramping from hover. It is the mix the paired
  teacher-trained base run flew, not a tuned one. On s1, one number of the 101 in the packed training setup changes: the hold share, 1.0 to 0.25.
- **What does not change:** heading weight 3 (R3-B: credit on the whole bank), memory, ladder, connections, coins, commit rule, 5 000 it, 5 s episodes,
  the HOLD VAL cell and the HOLD gate. No teacher.
- **What flies:** R3-Q s1 to s3, then R3-B s1 to s3, VAL only. Specs `experiments/controller/ctrl170_train_mix_{q,b}.toml`, log tag `C170M`, wheel
  `wnn7/site118_credit`, output `logs/controller/ctrl170/data/train_mix/`.
- **Two reads per arm, both on the 20 VAL units:** (1) the HOLD gate cell of every arm so far; (2) the figure-8 of section 14, reader
  `teacher_free/track_read.py`, T = 15 / 5.5 / 3.5 s, output `logs/controller/ctrl170/data/track_mix/`.
- **Beside them:** the hold-only runs of the same arm and seed (12.1, 16.1, 14.1) and the teacher-trained base (14.1). R3-B with the whole bank
  has no figure-8 read, so its three hold-only memories are flown on the same VAL figure-8 first (`.../data/track_binary_credit/`); nothing is trained for that.
- **Rules, per arm:**
  - It **tracks** at a period by section 14's rule: 3-seed mean succ at least 90 % and no seed below 80 %.
  - It **learned from the figure-8s** if mean succ at T = 15 and at 5.5 s is above the hold-only runs' and no seed is worse at either.
  - It **keeps the hold** if every seed passes the HOLD gate, mean stable is at least 90 % and no seed is below 80 %.
- **Expected:** it learns something at 15 s; 5.5 and 3.5 s are open. The hold gets a little worse: it has a quarter of the hold episodes.
- **Risk:** the same 5 000 it now cover a wider task. If the training curve still rises at the end, a fail says "not at this budget", not "cannot"; a
  longer budget would be its own section.
- **Seen before this section was written:** a 150-iteration training of R3-B s1 with the option on, to see that it runs (452 cells written, every greedy
  training flight still lost); and that the option off gives the committed code's memory cell for cell (R3-Q and R3-B s1, 300 it). No VAL or TEST episode.
- **TEST:** not read here. If an arm tracks at 15 and 5.5 s and keeps the hold, a TEST read is proposed to Luiz in its own section.

### 18.1 The hold-only reference on the VAL figure-8 (25/12/2026 12:58 EST, before any run of section 18): neither arm tracks

| arm (trained on holds only) | T s | succ % s1 / s2 / s3 | succ % mean | RMSExy m (succ episodes) | RMSE3 m (succ episodes) | err deg | trk-stbl % |
|---|---|---|---|---|---|---|---|
| R3-B, whole bank | 15 | 43.80 / 54.15 / 62.60 | 53.52 | 0.167 | 0.216 | 16.34 | 58.63 |
| R3-Q w = 3 (14.1) | 15 | 43.55 / 63.55 / 61.70 | 56.27 | 0.179 | 0.210 | 18.13 | 58.10 |
| R3-B, whole bank | 5.5 | 0.00 / 0.00 / 0.00 | 0.00 | none | none | 55.05 | 0.00 |
| R3-Q w = 3 (14.1) | 5.5 | 0.00 / 0.00 / 0.00 | 0.00 | none | none | 55.81 | 0.00 |
| R3-B, whole bank | 3.5 | 0.00 / 0.00 / 0.00 | 0.00 | none | none | 62.85 | 0.00 |
| R3-Q w = 3 (14.1) | 3.5 | 0.00 / 0.00 / 0.00 | 0.00 | none | none | 63.60 | 0.00 |

- These are the numbers the "learned from the figure-8s" rule compares with. R3-B is like R3-Q: about half the episodes at 15 s, none at 5.5 and 3.5 s.

### 18.2 R3-Q read (25/12/2026 15:33 EST, VAL only): it learns from the figure-8s, does not reach the "tracks" bar, and loses the hold's heading

VAL figure-8:

| trained on | T s | succ % s1 / s2 / s3 | succ % mean | RMSExy m (succ episodes) | RMSE3 m (succ episodes) | err deg | trk-stbl % |
|---|---|---|---|---|---|---|---|
| mixed | 15 | 89.35 / 98.40 / 78.90 | 88.88 | 0.083 | 0.093 | 17.20 | 51.82 |
| hold only | 15 | 43.55 / 63.55 / 61.70 | 56.27 | 0.179 | 0.210 | 18.13 | 58.10 |
| mixed | 5.5 | 87.80 / 91.65 / 78.50 | 85.98 | 0.106 | 0.121 | 19.52 | 58.88 |
| hold only | 5.5 | 0.00 / 0.00 / 0.00 | 0.00 | none | none | 55.81 | 0.00 |
| mixed | 3.5 | 10.75 / 24.75 / 0.05 | 11.85 | 0.378 | 0.408 | 45.11 | 0.00 |
| hold only | 3.5 | 0.00 / 0.00 / 0.00 | 0.00 | none | none | 63.60 | 0.00 |

VAL hold cell (split by `attitude_split.py`):

| seed | trained on | stable % | err deg | tilt deg | heading deg | heading, hold window deg | units above 5 deg (of 20) | succ % | pos m |
|---|---|---|---|---|---|---|---|---|---|
| s1 | hold only | 96.70 | 3.19 | 2.90 | 0.84 | 0.42 | 0.0 | 100.00 | 0.113 |
| s1 | mixed | 38.80 | 7.98 | 3.60 | 5.87 | 7.37 | 13.0 | 99.45 | 0.135 |
| s2 | hold only | 96.65 | 3.38 | 2.99 | 1.09 | 0.50 | 0.0 | 100.00 | 0.121 |
| s2 | mixed | 33.65 | 6.82 | 3.98 | 4.50 | 4.00 | 13.0 | 100.00 | 0.134 |
| s3 | hold only | 94.00 | 5.02 | 2.89 | 2.73 | 4.27 | 1.0 | 99.95 | 0.103 |
| s3 | mixed | 17.50 | 14.04 | 3.92 | 12.14 | 17.25 | 18.0 | 97.80 | 0.134 |
| mean | hold only | 95.78 | 3.86 | 2.93 | 1.55 | 1.73 | 0.3 | 99.98 | 0.113 |
| mean | mixed | 29.98 | 9.61 | 3.83 | 7.50 | 9.54 | 14.7 | 99.08 | 0.134 |

- **Tracks? No, by the rule.** Mean succ 88.88 % at 15 s and 85.98 % at 5.5 s, against at least 90 %, and s3 is below 80 % at both. At 3.5 s: 11.85 %.
- **Learned from the figure-8s? Yes.** Better at 15 and 5.5 s on 3 of 3 seeds.
- **Keeps the hold? No.** Every seed passes the HOLD gate, but mean stable is far below 90 %. The loss is mostly heading; position and succ move little.
- **Budget:** the training curve still rises at 5 000 it on all three seeds (greedy return from it 4000 to 5000: 5020 to 5160, 4759 to 4852, 4534 to
  4883). As declared, this says "not at this budget", not "cannot".
- TEST not read. R3-B flies next as declared.

### 18.3 R3-B read (25/12/2026 16:22 EST, VAL only): it TRACKS at 15 and 5.5 s, and does not keep the hold

VAL figure-8:

| trained on | T s | succ % s1 / s2 / s3 | succ % mean | RMSExy m (succ episodes) | RMSE3 m (succ episodes) | err deg | trk-stbl % |
|---|---|---|---|---|---|---|---|
| mixed | 15 | 98.45 / 99.80 / 94.35 | 97.53 | 0.073 | 0.083 | 7.79 | 50.08 |
| hold only | 15 | 43.80 / 54.15 / 62.60 | 53.52 | 0.167 | 0.216 | 16.34 | 58.63 |
| mixed | 5.5 | 88.20 / 98.00 / 93.70 | 93.30 | 0.097 | 0.110 | 11.93 | 71.58 |
| hold only | 5.5 | 0.00 / 0.00 / 0.00 | 0.00 | none | none | 55.05 | 0.00 |
| mixed | 3.5 | 48.15 / 40.10 / 6.15 | 31.47 | 0.205 | 0.244 | 34.20 | 27.67 |
| hold only | 3.5 | 0.00 / 0.00 / 0.00 | 0.00 | none | none | 62.85 | 0.00 |

VAL hold cell (split by `attitude_split.py`):

| seed | trained on | stable % | err deg | tilt deg | heading deg | heading, hold window deg | units above 5 deg (of 20) | succ % | pos m |
|---|---|---|---|---|---|---|---|---|---|
| s1 | hold only | 98.20 | 2.95 | 2.67 | 0.79 | 0.43 | 0.0 | 100.00 | 0.114 |
| s1 | mixed | 9.95 | 9.26 | 8.20 | 3.03 | 2.43 | 20.0 | 100.00 | 0.134 |
| s2 | hold only | 96.25 | 3.18 | 2.89 | 0.88 | 0.45 | 0.0 | 100.00 | 0.127 |
| s2 | mixed | 94.25 | 3.42 | 2.84 | 1.34 | 1.06 | 0.0 | 100.00 | 0.128 |
| s3 | hold only | 98.70 | 2.88 | 2.55 | 0.84 | 0.43 | 0.0 | 100.00 | 0.100 |
| s3 | mixed | 51.75 | 8.60 | 3.54 | 6.63 | 8.71 | 10.0 | 97.75 | 0.127 |
| mean | hold only | 97.72 | 3.00 | 2.71 | 0.84 | 0.44 | 0.0 | 100.00 | 0.114 |
| mean | mixed | 51.98 | 7.09 | 4.86 | 3.66 | 4.07 | 10.0 | 99.25 | 0.130 |

- **Tracks? Yes at 15 s and at 5.5 s** (mean 97.53 and 93.30 %, lowest seed 94.35 and 88.20 %). No at 3.5 s (31.47 %).
- **Learned from the figure-8s? Yes**, better on 3 of 3 seeds at both periods.
- **Keeps the hold? No.** Every seed passes the HOLD gate, but mean stable is 51.98 % and two seeds are below 80 %. The cause differs: s1 is tilt
  (8.20 deg, on all 20 units), s3 is heading. s2 keeps the hold (94.25 %) and tracks at both periods: one memory can do both.
- **Budget:** from it 4000 to 5000 the greedy training return still rises on s1 (5105 to 5181) and s3 (5026 to 5159) and is flat on s2 (4868 to 4866).
- **TEST:** by the declared rule no TEST read is proposed, since the hold is not kept. R3-B against R3-Q (18.2) is not a declared comparison; on these
  three seeds R3-B's mean succ is higher at all three periods.

## 19. The mixed training for 15 000 iterations (added 25/12/2026 16:46 EST, before any of its runs; Luiz: yes, 25/12)

- **Question:** does more training bring the hold back, and does R3-Q then track? In section 18 the training return was still rising on 5 of 6 seeds at
  5 000 it; the one flat seed (R3-B s2) is the one that both tracks and keeps the hold.
- **The change:** 15 000 it instead of 5 000. Everything else is section 18's: the mix (25 % holds), heading weight 3, whole-bank credit on
  R3-B, memory, ladder, connections, coins, commit rule. From scratch, s1 to s3, both arms. The length is one choice, not a sweep. The FINAL memory is read, never a better earlier one.
- **What flies:** specs `experiments/controller/ctrl170_long_{b1,q1,b2,q2,b3,q3}.toml` in that order, launcher `scripts/ctrl170_long.sh`, log tag `C170L`,
  wheel `wnn7/site118_credit`, output `logs/controller/ctrl170/data/{train_mix_15k,track_mix_15k,split_train_mix_15k}/`. One run per paper run, so the paper set is not held up.
- **Check:** same seed and same code, so the training log of each run must repeat the 5 000 it run's lines up to it 5 000. If it does not, the comparison is not clean and 19.1 says so.
- **Reads, VAL only, as in 18:** the HOLD gate cell (with the tilt / heading split) and the figure-8 at T = 15 / 5.5 / 3.5 s, beside the hold-only and the 5 000 it runs.
- **Rules, per arm:**
  - **Tracks** at a period: 3-seed mean succ at least 90 %, no seed below 80 % (section 14).
  - **Keeps the hold:** every seed passes the HOLD gate, mean stable at least 90 %, no seed below 80 % (section 18).
  - **More training helped the hold:** stable is higher on every seed that was below 80 % at 5 000 it, and R3-B s2 stays at or above 80 %.
- **Expected:** the hold improves on both arms; whether it reaches 90 % is open. T = 3.5 s improves and stays below the bar.
- **If the hold still fails:** more iterations are not the answer, and the next thing to try is a larger hold share, in its own section.
- **TEST:** not read. If an arm tracks at 15 and 5.5 s and keeps the hold, a TEST read is proposed to Luiz in its own section.

### 19.1 The read (26/12/2026 04:10 EST, VAL only): R3-Q TRACKS at 15 and 5.5 s and KEEPS THE HOLD; R3-B tracks, and misses the hold rule on one seed

All six runs ended with rc = 0 on ABI 118. **Check:** every run repeats its 5 000 it run's training log up to it 5 000 (50 of 50 lines identical on all six), so the
comparison is clean and only the length differs.

**R3-Q, VAL figure-8:**

| it | T s | succ % s1 / s2 / s3 | succ % mean | RMSExy m (succ episodes) | RMSE3 m (succ episodes) | err deg | trk-stbl % |
|---|---|---|---|---|---|---|---|
| 15 000 | 15 | 99.90 / 99.25 / 99.65 | 99.60 | 0.072 | 0.080 | 2.71 | 99.52 |
| 5 000 | 15 | 89.35 / 98.40 / 78.90 | 88.88 | 0.083 | 0.093 | 17.20 | 51.82 |
| 15 000 | 5.5 | 99.70 / 98.85 / 99.70 | 99.42 | 0.077 | 0.088 | 6.35 | 99.58 |
| 5 000 | 5.5 | 87.80 / 91.65 / 78.50 | 85.98 | 0.106 | 0.121 | 19.52 | 58.88 |
| 15 000 | 3.5 | 97.25 / 95.35 / 79.60 | 90.73 | 0.115 | 0.137 | 16.62 | 86.78 |
| 5 000 | 3.5 | 10.75 / 24.75 / 0.05 | 11.85 | 0.378 | 0.408 | 45.11 | 0.00 |

**R3-Q, VAL hold cell** (split by `attitude_split.py`):

| seed | it | stable % | err deg | tilt deg | heading deg | heading, hold window deg | units above 5 deg (of 20) | succ % | pos m |
|---|---|---|---|---|---|---|---|---|---|
| s1 | 5 000 | 38.80 | 7.98 | 3.60 | 5.87 | 7.37 | 13.0 | 99.45 | 0.135 |
| s1 | 15 000 | 92.80 | 3.52 | 3.28 | 0.80 | 0.45 | 0.0 | 100.00 | 0.112 |
| s2 | 5 000 | 33.65 | 6.82 | 3.98 | 4.50 | 4.00 | 13.0 | 100.00 | 0.134 |
| s2 | 15 000 | 91.40 | 3.63 | 3.42 | 0.82 | 0.43 | 0.0 | 100.00 | 0.113 |
| s3 | 5 000 | 17.50 | 14.04 | 3.92 | 12.14 | 17.25 | 18.0 | 97.80 | 0.134 |
| s3 | 15 000 | 92.80 | 3.65 | 3.39 | 0.88 | 0.47 | 0.0 | 100.00 | 0.098 |
| mean | 5 000 | 29.98 | 9.61 | 3.83 | 7.50 | 9.54 | 14.7 | 99.08 | 0.134 |
| mean | 15 000 | 92.33 | 3.60 | 3.36 | 0.83 | 0.45 | 0.0 | 100.00 | 0.108 |

**R3-B, VAL figure-8:**

| it | T s | succ % s1 / s2 / s3 | succ % mean | RMSExy m (succ episodes) | RMSE3 m (succ episodes) | err deg | trk-stbl % |
|---|---|---|---|---|---|---|---|
| 15 000 | 15 | 99.60 / 99.90 / 99.30 | 99.60 | 0.071 | 0.078 | 3.56 | 97.42 |
| 5 000 | 15 | 98.45 / 99.80 / 94.35 | 97.53 | 0.073 | 0.083 | 7.79 | 50.08 |
| 15 000 | 5.5 | 99.65 / 99.70 / 99.30 | 99.55 | 0.075 | 0.086 | 6.32 | 99.60 |
| 5 000 | 5.5 | 88.20 / 98.00 / 93.70 | 93.30 | 0.097 | 0.110 | 11.93 | 71.58 |
| 15 000 | 3.5 | 93.75 / 90.90 / 76.00 | 86.88 | 0.114 | 0.133 | 16.33 | 86.92 |
| 5 000 | 3.5 | 48.15 / 40.10 / 6.15 | 31.47 | 0.205 | 0.244 | 34.20 | 27.67 |

**R3-B, VAL hold cell** (split by `attitude_split.py`):

| seed | it | stable % | err deg | tilt deg | heading deg | heading, hold window deg | units above 5 deg (of 20) | succ % | pos m |
|---|---|---|---|---|---|---|---|---|---|
| s1 | 5 000 | 9.95 | 9.26 | 8.20 | 3.03 | 2.43 | 20.0 | 100.00 | 0.134 |
| s1 | 15 000 | 64.65 | 4.64 | 4.45 | 0.89 | 0.52 | 2.0 | 100.00 | 0.114 |
| s2 | 5 000 | 94.25 | 3.42 | 2.84 | 1.34 | 1.06 | 0.0 | 100.00 | 0.128 |
| s2 | 15 000 | 95.30 | 3.33 | 3.11 | 0.79 | 0.51 | 0.0 | 100.00 | 0.113 |
| s3 | 5 000 | 51.75 | 8.60 | 3.54 | 6.63 | 8.71 | 10.0 | 97.75 | 0.127 |
| s3 | 15 000 | 94.70 | 3.63 | 3.33 | 0.94 | 0.57 | 0.0 | 100.00 | 0.096 |
| mean | 5 000 | 51.98 | 7.09 | 4.86 | 3.66 | 4.07 | 10.0 | 99.25 | 0.130 |
| mean | 15 000 | 84.88 | 3.87 | 3.63 | 0.87 | 0.53 | 0.7 | 100.00 | 0.108 |

**Verdicts, by the rules above:**

| rule | R3-Q | R3-B |
|---|---|---|
| tracks at 15 s | **yes** (mean 99.60 %, lowest seed 99.25 %) | **yes** (99.60 %, 99.30 %) |
| tracks at 5.5 s | **yes** (99.42 %, 98.85 %) | **yes** (99.55 %, 99.30 %) |
| tracks at 3.5 s | no (90.73 %, but s3 is 79.60 %, under the 80 % floor) | no (86.88 %, s3 76.00 %) |
| keeps the hold | **yes** (gate 3 of 3, mean stable 92.33 %, lowest seed 91.40 %) | **no** (gate 3 of 3, but mean stable 84.88 % and s1 64.65 %) |
| more training helped the hold | **yes** (3 of 3 seeds) | **yes** (s1 and s3 up, s2 stays at 95.30 %) |

- **The heading error the mix had brought is gone:** in the hold cell its mean falls from 7.50 to 0.83 deg on R3-Q and from 3.66 to 0.87 deg on R3-B. On R3-Q that was
  the main cause of the lost hold; on R3-B s1 the cause was tilt, which falls from 8.20 to 4.45 deg.
- **Beside the hold-only memories (18.1 to 18.3):** hold stable was 95.78 % (R3-Q) and 97.72 % (R3-B), so the mix still costs R3-Q about 3 points of hold, and buys the
  figure-8: 56.27 to 99.60 % at 15 s and 0 to 99.42 % at 5.5 s. This compares 5 000 it (hold only) with 15 000 it (mixed), so length and task differ together.
- **What is left on R3-B is one seed's tilt:** s1 still flies the hold at 4.45 deg of tilt (the other two: 3.11 and 3.33), with 2 of 20 units above 5 deg.
- **T = 3.5 s** went up a lot on both arms (R3-Q 11.85 to 90.73 %, R3-B 31.47 to 86.88 %) and stays below the bar, as expected; on R3-Q one seed misses the floor by 0.40 points.
- **R3-Q against R3-B** is not a declared comparison. R3-B is worse on the hold on one seed of three; with n = 3 this does not say that BINARY is worse in general.
- **TEST: not read.** R3-Q meets the condition, so a TEST read of R3-Q (hold cell and figure-8) is proposed to Luiz, in its own section, before any TEST episode.
- **R3-B:** the declared next step where the hold still fails is a larger hold share, in its own section. Not started; it needs Luiz's word.

## 20. The TEST figure-8 read of the hold-only memories, as a baseline (added 25/12/2026 17:11 EST, before any TEST figure-8 episode of these arms; Luiz: yes, 25/12)

- **Why now:** R3-Q and R3-B have a hold row in the standard all-in table and no row in the figure-8 table. Section 14 proposed no TEST read because
  R3-Q does not track on VAL; Luiz asks for it as the baseline that the mixed training (18, 19) is later compared with.
- **State when written:** both arms are read on the VAL figure-8 (14.1, 18.1) and neither tracks. No teacher-free memory has flown a TEST figure-8.
- **What is read:** the same six memories as the all-in rows (13.1, 17.1), no choice left: R3-Q at heading weight 3 (`data/heading_w3/ctrl170r3q_s{1,2,3}.npz`)
  and R3-B with whole-bank credit (`data/binary_credit/ctrl170r3b_s{1,2,3}.npz`), trained on holds only.
- **The cell:** the paper arms' figure-8 (`scoring/track.py`): 2 m x 1 m, T = 15 / 5.5 / 3.5 s, 1 s ramp + 4 laps, every perturbation, mocap position
  sensor, 35 TEST units x 100 episodes. Reader `control_bench/teacher_free/track_test_read.py`, wheel `wnn7/site118_credit` (ABI 118), output
  `logs/controller/ctrl170/data/test/ctrl170r3{qw,bc}_s*__track_*`. It refuses a second read.
- **What is reported:** every column of the figure-8 table, per seed and mean, for the three periods, whatever the result. Both arms get a row in the
  standard figure-8 table, labelled hold only, n = 3.
- **Rule:** none is decided here; the "tracks" bar of 14 (mean succ at least 90 %, no seed below 80 %) is printed beside the numbers.
- **Expected:** as on VAL: succ about 55 % at 15 s and 0 % at 5.5 and 3.5 s.
- **What it does not do:** it changes nothing in section 19, whose arms, rules and VAL reads stay as declared; no tuning follows from TEST numbers.
- **Check before the read:** the reader re-flies the stored VAL reads of R3-Q s1 and R3-B s1 at T = 3.5 s (20 units each): IDENTICAL in every field (25/12/2026 17:11 EST).

### 20.1 The TEST read (25/12/2026 17:18 EST, commit 327da2a51, ABI 118; read once): as on VAL, neither hold-only arm tracks

35 TEST units x 100 episodes per seed and period, mocap. Files: `logs/controller/ctrl170/data/test/ctrl170r3{qw,bc}_s*__track_*`.

| arm (hold only) | T s | succ % s1 / s2 / s3 | succ % mean | VAL succ % mean | RMSExy m (succ episodes) | RMSExyz m (succ episodes) | err deg | steady err deg | trk-stbl % |
|---|---|---|---|---|---|---|---|---|---|
| R3-Q | 15 | 41.29 / 62.00 / 61.23 | 54.84 | 56.27 | 0.179 | 0.211 | 18.52 | 23.69 | 57.41 |
| R3-B | 15 | 42.26 / 55.37 / 63.89 | 53.84 | 53.52 | 0.167 | 0.217 | 16.90 | 22.17 | 57.91 |
| R3-Q | 5.5 | 0.00 / 0.00 / 0.00 | 0.00 | 0.00 | none | none | 59.13 | 72.85 | 0.00 |
| R3-B | 5.5 | 0.00 / 0.00 / 0.00 | 0.00 | 0.00 | none | none | 55.65 | 67.38 | 0.00 |
| R3-Q | 3.5 | 0.00 / 0.00 / 0.00 | 0.00 | 0.00 | none | none | 66.32 | 82.02 | 0.00 |
| R3-B | 3.5 | 0.00 / 0.00 / 0.00 | 0.00 | 0.00 | none | none | 63.01 | 76.64 | 0.00 |

- **Against the bar of section 14** (mean succ at least 90 %, no seed below 80 %): not reached at any period, by either arm, as expected.
- **TEST agrees with VAL:** within 1.5 points of succ at 15 s, and 0 % at 5.5 and 3.5 s on every seed.
- **This is the baseline** for the mixed training: hold-only memories fly about half of the slow figure-8s and none of the faster ones. n = 3, no claim
  between R3-Q and R3-B.
- Both arms now have a row in the standard figure-8 table (`tables/track_read.py`), labelled hold only.

## 21. The one TEST read of the 15 000 it mixed training (added 26/12/2026 14:16 EST, before any TEST episode of these arms; Luiz: yes to both arms, 26/12)

- **State when written:** both arms are read on VAL (19.1). R3-Q tracks at 15 and 5.5 s and keeps the hold, so it meets section 19's condition for a TEST
  read. R3-B tracks and misses the hold rule on s1; it is read too because Luiz asks for both rows, not because it met the condition.
- **What is read:** the six final memories of section 19, no choice left: `logs/controller/ctrl170/data/train_mix_15k/ctrl170r3{q,b}_s{1,2,3}.npz`.
- **The cells:** the standard all-in hold (section 13: 10 s) and the paper arms' figure-8 (section 20: T = 15 / 5.5 / 3.5 s), every perturbation, mocap,
  35 TEST units x 100 episodes. Readers `test_read.py` and `track_test_read.py`, wheel `wnn7/site118_credit` (ABI 118), output
  `logs/controller/ctrl170/data/test/ctrl170r3{ql,bl}_s*`. They refuse a second read.
- **What is reported:** every column of both standard tables, per seed and mean, whatever the result. Each arm gets a "15k" row in the standard tables,
  n = 3; the hold-only 5 000 it rows stay beside them.
- **Rules, those of 19 applied to TEST:** *tracks* at a period = mean succ at least 90 %, no seed below 80 %; *keeps the hold* = mean stable at
  least 90 %, no seed below 80 % (the HOLD gate is a VAL rule and is not repeated).
- **Expected:** close to VAL. Hold stable a little higher, because a TEST episode is 10 s, not 5 s (as in 13.1 and 17.1).
- **What it does not do:** the 15k and the hold-only rows differ in both length and task, so their difference is not credited to either. No tuning follows from TEST
  numbers: if a larger hold share is tried on R3-B, the reason is 19.1 (VAL) and it gets its own section. QUAD against BINARY at n = 3 is shown, not claimed.
- **Checks before the read** (26/12/2026 14:16 EST, VAL only): the base under the HOLD argv equals its own argv (IDENTICAL); all six memories fly on 2 VAL units; the
  figure-8 reader re-flies the stored VAL reads of R3-Q s1 and R3-B s1 at T = 3.5 s: IDENTICAL in every field.

### 21.1 The TEST read (26/12/2026 14:24 EST, commit 995ee70e9, ABI 118; read once): VAL carries over; R3-Q tracks and keeps the hold, R3-B tracks and misses the hold on s1

35 TEST units x 100 episodes per seed and cell, mocap. Files: `logs/controller/ctrl170/data/test/ctrl170r3{ql,bl}_s*`.

**Hold, 10 s:**

| arm | stable % s1 / s2 / s3 | stable % mean | VAL stable % mean | succ % s1 / s2 / s3 | succ % mean | err deg | heading deg | steady err deg | pos m (every episode) | pos m (succ episodes) | tilt deg (succ episodes) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R3-Q 15k | 99.40 / 99.37 / 99.43 | 99.40 | 92.33 | 99.54 / 99.46 / 99.71 | 99.57 | 2.75 | 0.78 | 1.43 | 0.265 | 0.076 | 2.47 |
| R3-B 15k | 78.00 / 99.11 / 98.66 | 91.92 | 84.88 | 99.54 / 99.94 / 99.14 | 99.54 | 3.57 | 0.92 | 2.54 | 0.268 | 0.079 | 3.26 |

**Figure-8:**

| arm | T s | succ % s1 / s2 / s3 | succ % mean | VAL succ % mean | RMSExy m (succ episodes) | RMSExyz m (succ episodes) | err deg | steady err deg | trk-stbl % |
|---|---|---|---|---|---|---|---|---|---|
| R3-Q 15k | 15 | 99.40 / 98.91 / 99.77 | 99.36 | 99.60 | 0.072 | 0.080 | 2.79 | 2.79 | 99.38 |
| R3-B 15k | 15 | 98.66 / 99.54 / 99.26 | 99.15 | 99.60 | 0.070 | 0.078 | 3.62 | 3.59 | 97.11 |
| R3-Q 15k | 5.5 | 98.89 / 96.94 / 99.63 | 98.49 | 99.42 | 0.076 | 0.088 | 6.51 | 6.55 | 98.86 |
| R3-B 15k | 5.5 | 98.71 / 98.40 / 99.23 | 98.78 | 99.55 | 0.076 | 0.087 | 6.44 | 6.30 | 99.18 |
| R3-Q 15k | 3.5 | 95.20 / 94.91 / 77.43 | 89.18 | 90.73 | 0.113 | 0.135 | 16.89 | 17.08 | 85.54 |
| R3-B 15k | 3.5 | 93.17 / 89.06 / 75.57 | 85.93 | 86.88 | 0.112 | 0.131 | 16.68 | 18.45 | 85.69 |

**Verdicts by the rules of 21:**

| rule | R3-Q 15k | R3-B 15k |
|---|---|---|
| tracks at 15 s | **yes** | **yes** |
| tracks at 5.5 s | **yes** | **yes** |
| tracks at 3.5 s | no (mean 89.18 %, s3 77.43 %) | no (mean 85.93 %, s3 75.57 %) |
| keeps the hold | **yes** (mean 99.40 %, lowest seed 99.37 %) | **no** (mean 91.92 %, but s1 78.00 % is under the 80 % floor) |

- **Every verdict is the one of VAL (19.1).** Figure-8 succ is within 1.6 points of VAL at every period; hold stable is about 7 points higher, as expected for 10 s episodes.
- **Heading is held:** no unit of any seed has a mean heading error above 5 deg. R3-B s1's lost hold is tilt, as on VAL.
- **Position over every episode** (0.27 m) stays far above position over the succ episodes (0.08 m): the 0.4 to 0.5 % of episodes that lose the setpoint go far.
- **Inheritance:** no teacher, random receptive-field wiring from the train seed, empty memory and a self-flown ladder. The SHAPE (256 neurons, 24 bits, the
  inputs) is the frozen base's, which was found on teacher-trained runs; the estimator and the classical rate loop stay. A paper must say so.
- n = 3 on the seeds of this story, not the paper set's fresh seeds. Both arms have a "15k" row in the standard all-in and figure-8 tables.

## 22. Training on lighter and heavier aircraft (CTRL-184; added 26/12/2026 15:42 EST, before any of its runs; Luiz: yes, 26/12)

- **Why:** the 26/12 gap diagnosis on VAL. Training flies mass 0.85 to 1.15 of nominal; the standard cell goes down to 0.62. Every lost hold it traced was a light aircraft climbing
  away, and with the mass floored at 0.85 the hold losses went to 0; at T = 3.5 s they went from 586 to 217 of 6 000 (R3-Q).
- **The change:** `--train-mass-jitter 0.38` (the paper arms' own training spread) instead of the paired run's 0.15. TRAINING episodes and the learning curve only; the ladder,
  connections, VAL and TEST do not move. Everything else is section 19's: `--heading-weight 3`, `--train-mix base`, `--binary-credit bank` on R3-B, s1 to s3, both arms, from scratch.
- **Length, with patience (CTRL-186; Luiz, 26/12):** `--iterations 25000` is a cap. `--patience 6`: the run stops after 6 checks of 500 it without 0.2 % more greedy return (mean of the
  last 5 curve points, TRAIN draws; the GA's own EarlyStoppingTracker). `--compare-at 15000`: the memory at it 15 000 is saved, and patience cannot stop a run before it.
  Chosen on the six logs of section 19 (in sample): four runs would have stopped at 13 000 to 14 000 it, giving up at most 0.28 % of return, and the two that still improved would have gone on.
- **The comparison is the memory at 15 000 it** against section 19's memory of the same seed: only the training mass differs. The final memory is read beside it, to see what the extra iterations buy.
- **Reads, VAL only:** the all-in hold (`hold_read.py`: 10 s, every perturbation; val_gate's own cell flies mass +-15 % and cannot show this) and the figure-8 at T = 15 / 5.5 / 3.5 s.
- **Reference, read before any run:** all-in hold, lost of 2 000, s1 / s2 / s3: R3-Q 4 / 4 / 3 (succ 99.82 %), R3-B 4 / 1 / 16 (99.65 %). Figure-8: section 19.1.
- **Rules, per arm, at 15 000 it:**
  - **Fixes the lost holds:** no seed loses more holds than its reference, and the three together lose at most half.
  - **Helps the fast figure-8:** succ at T = 3.5 s is higher on 3 of 3 seeds.
  - **Costs nothing that matters:** succ at 15 and 5.5 s stays at least 98 % on every seed, and hold stable falls by at most 3 points on the 3-seed mean.
  - Taken into R3 when the first and the third hold; Luiz reads the whole vector and rules.
- **Expected:** lost holds close to 0 on both arms; T = 3.5 s better, still short of MPCOF. The possible cost: a wider task on the same memory may loosen the hold.
- **Checks done:** without the new flags, R3-Q s1 repeats its section 19 log line for line at it 100 and 200.
- **What flies:** `experiments/controller/ctrl184_mass_{q,b}.toml`, one run per arm at a time, launcher `scripts/ctrl184_mass.sh`, log tags C184Q / C184B, wheel `wnn7/site118_credit`,
  output `logs/controller/ctrl184/data/`. **TEST: not read.**

- **How the reads are shown (Luiz, 26/12: the respective standard tables, no new layout):** `scripts/ctrl_seed_table.py --experiment all-in|track --pos-sensor mocap --split val`: the
  standard tables on the VAL reads, with the classical rows flown on the same VAL units (`scoring/val_reference.py`; on the TEST units it reproduces MPCOF's published losses, 0 / 0 / 5 / 18,
  positions within 1 mm, err about 1 % lower). MPCOF on VAL: hold succ 100, err 0.421 deg; figure-8 succ 100 / 100 / 99.9.

### 22.1 Result (26/12/2026, VAL; written before any CTRL-185 run)

At 15 000 it, s1 / s2 / s3, against section 19's memory of the same seed:

| arm | lost holds of 2 000 | hold stable % | succ T = 15 s | succ T = 5.5 s | succ T = 3.5 s |
|---|---|---|---|---|---|
| R3-Q reference | 4 / 4 / 3 | 99.95 / 99.50 / 99.75 | 99.90 / 99.25 / 99.65 | 99.70 / 98.85 / 99.70 | 97.25 / 95.35 / 79.60 |
| R3-Q mass +-38 % | 0 / 0 / 0 | 99.30 / 94.95 / 99.55 | 100 / 99.85 / 100 | 100 / 96.15 / 100 | 97.60 / 94.45 / 79.50 |
| R3-B reference | 4 / 1 / 16 | 75.95 / 98.85 / 98.60 | 99.60 / 99.90 / 99.30 | 99.65 / 99.70 / 99.30 | 93.75 / 90.90 / 76.00 |
| R3-B mass +-38 % | 0 / 0 / 0 | 78.20 / 98.40 / 99.85 | 100 / 100 / 99.90 | 100 / 100 / 99.90 | 99.65 / 97.05 / 80.10 |

- **R3-B: all three rules hold.** Taken as its recipe for section 23. **ADOPTED for R3-B (Luiz, 26/12/2026): mass +-38 % is part of its recipe from here on.**
- **R3-Q: only the first holds.** T = 3.5 s is better on 1 of 3 seeds, and s2 falls below 98 % at T = 5.5 s. Section 23 flies it on section 19's recipe.
- **Both arms:** no hold lost on any seed (reference 11 and 21 of 6 000). The diagnosis of the lost holds was right.
- **The final memories (patience; more iterations than the reference, so not a like-for-like comparison):** R3-Q stopped at 15 000 / 22 000 / 15 500 it: T = 3.5 s 97.60 / 99.85 / 81.60, T = 5.5 s 100 on every seed,
  hold stable 99.30 / 99.70 / 99.00. R3-B 15 000 / 16 000 / 15 000 it: 99.65 / 98.00 / 80.10. R3-Q s2's dip at 15 000 it was gone at 22 000. To know what length alone buys, the reference would need the same patience.
- **Open:** s3 stays near 80 % at T = 3.5 s on both arms and under both masses, so its limit there is not the aircraft mass.
- **Operations:** the reads of s1 started 37 min late and R3-Q s3's were started by hand (the driver wrote no finished marker; fixed). The numbers are not affected.

## 23. Paying R3 for a calm roll and pitch (CTRL-185; added 26/12/2026, before any of its runs; Luiz: yes, and ahead of the DWC 16k, 26/12)

- **Why:** in the last part of a hold R3 still shakes (tilt 2.5 to 3.3 deg on VAL, MPCOF 0.36) and nothing in the training reward pays for stopping: the attitude part of the reward changes by
  almost nothing at these angles.
- **The change:** `--rate-weight 1 --rate-half 0.3`: the training reward gains `5 e^(-d) * 1 * 2^(-|roll/pitch rate| / 0.3 rad/s)`. The curve is the GA fitness's own (one definition,
  `ram_core::half_life_shape`, used by both). It is gated by position like the other terms, and it needs no teacher. TRAINING only; the learning curve, VAL and TEST do not move.
- **Values, chosen on a flight of the reference R3-Q s1 (VAL, before any run):** its rate in holds is 0.34 rad/s rms, so half pay sits at its present shake; at T = 3.5 s (1.83 rad/s) the term pays
  about 15 % of its maximum and hardly pulls. A half of 0.2 pays only 22 % of the maximum on training holds (0.3: 33 %). One setting, not a sweep.
- **Parent, per arm:** section 22's recipe if the arm passes the first and the third rule there, else section 19's. Everything else is the parent's; the comparison is at 15 000 it, same seed.
  Both arms, s1 to s3, same length and patience as section 22. **By 22.1:** R3-B flies on section 22's recipe (mass +-38 %), R3-Q on section 19's (mass +-15 %).
- **Rules, per arm, at 15 000 it:**
  - **Calms the hold:** hold tilt (succ episodes) and steady err are lower than the parent's on 3 of 3 seeds.
  - **Costs nothing that matters:** hold lost episodes, three seeds together, do not rise; succ at 15 and 5.5 s stays at least 98 % on every seed; succ at 3.5 s falls by at most 1 point on the mean.
  - Taken into R3 when both hold; Luiz reads the whole vector and rules.
- **A known limit:** the teacher-trained base s1 has MORE of this rate in the same holds (0.40 rad/s rms, R3-Q s1 0.34). Part of it can be the answer to noise and disturbances, or common to this
  controller design, so this term may win less than the gap to MPCOF suggests.
- **Checks done:** GA fitness bit-identical after the split (2 000 pools); with the weight at 0, R3-Q and R3-B s1 repeat their logs at it 100 and 200; 330 + 905 Rust tests. Wheel `wnn7/site118_rate`,
  branch `ctrl185-rate-reward`, merged into main before the first seed and after CTRL-184's last one (its later seeds import the live tree). **TEST: not read.**
- **What flies:** `experiments/controller/ctrl185_rate_{q,b}.toml`, launcher `scripts/ctrl185_rate.sh`, log tags C185Q / C185B, output `logs/controller/ctrl185/data/`. When both queues end, the launcher
  releases the DWC 16k (CTRL-181).

### 23.1 Result (26/12/2026 20:40 EST, VAL; section 25 was written after s1 and s2, before s3): not taken, on either arm

At 15 000 it, s1 / s2 / s3, against the parent's memory of the same seed:

| arm | steady err (deg) | hold tilt, succ (deg) | lost holds of 2 000 | succ T = 15 s | succ T = 5.5 s | succ T = 3.5 s |
|---|---|---|---|---|---|---|
| R3-Q parent | 1.136 / 1.521 / 1.394 | 2.338 / 2.639 / 2.445 | 4 / 4 / 3 | 99.90 / 99.25 / 99.65 | 99.70 / 98.85 / 99.70 | 97.25 / 95.35 / 79.60 |
| R3-Q calm | 0.651 / 0.746 / 2.819 | 1.644 / 1.654 / 1.657 | 4 / 4 / 30 | 99.85 / 99.70 / 98.40 | 99.70 / 99.05 / 97.85 | 89.20 / 88.40 / 55.20 |
| R3-B parent | 3.583 / 1.898 / 1.919 | 4.201 / 2.782 / 2.713 | 0 / 0 / 0 | 100 / 100 / 99.90 | 100 / 100 / 99.90 | 99.65 / 97.05 / 80.10 |
| R3-B calm | 0.633 / 0.850 / 0.924 | 1.562 / 1.608 / 1.536 | 0 / 0 / 0 | 100 / 99.90 / 99.90 | 100 / 99.55 / 99.70 | 74.95 / 92.60 / 46.85 |

- **R3-B calms the hold on 3 of 3 seeds and fails the cost rule:** the mean at T = 3.5 s falls from 92.27 to 71.47 %.
- **R3-Q fails both:** s3's steady err rises, its lost holds go from 3 to 30, its T = 5.5 s is below 98 %, and the mean at T = 3.5 s falls from 90.73 to 77.60 %. s3's final memory (19 000 it) holds well again
  (steady 0.608, 2 lost) and still has 59.30 % at T = 3.5 s.
- **Diagnosis:** section 25. It came from s1 and s2; s3 shows the same loss at T = 3.5 s, larger.

## 24. R3-Q's reference with the same patience (CTRL-186; added 26/12/2026, before any of its runs; Luiz: yes, 26/12)

- **Why:** in 22.1, R3-Q on mass +-38 % misses its rules at 15 000 it, but its final memories (15 000 / 22 000 / 15 500 it) are better: succ at T = 3.5 s 97.60 / 99.85 / 81.60, at T = 5.5 s 100 on every seed.
  The reference stopped at 15 000 it by order, so that gain mixes the wider mass with the extra training.
- **The runs:** section 19's R3-Q recipe (mass +-15 %) with CTRL-184's length rule and nothing else: cap 25 000 it, `--patience 6`, `--compare-at 15000`; s1 to s3, from scratch, wheel `wnn7/site118_credit`.
- **Check:** the memory at 15 000 it must equal section 19's of the same seed, cell for cell. If it does not, the comparison stops there. A seed that stops at 15 000 it is the reference itself.
- **The comparison:** final memory against final memory of the same seed, mass +-15 % (these) against mass +-38 % (CTRL-184's, already read and known when this was written). VAL only: all-in hold, figure-8 at 15 / 5.5 / 3.5 s.
- **Rules, for mass +-38 % on R3-Q with patience (section 22's, on the final memories):**
  - **Fixes the lost holds:** no seed loses more holds than these runs, and the three together lose at most half. If these runs lose none either, the wider mass has shown nothing here.
  - **Helps the fast figure-8:** succ at T = 3.5 s is higher on 3 of 3 seeds.
  - **Costs nothing that matters:** succ at 15 and 5.5 s at least 98 % on every seed, hold stable at most 3 points lower on the mean.
  - Taken into R3-Q when the first and the third hold; Luiz reads the whole vector and rules.
- **What length alone buys** is these final memories against section 19's, same seed: reported beside it, no rule.
- **What flies:** `experiments/controller/ctrl186_patience_q.toml`, launcher `scripts/ctrl186_patience.sh`, log tag C186Q, output `logs/controller/ctrl186/data/`. It starts when the first CTRL-185 queue ends (two runs in the
  air at most). The DWC 16k (CTRL-181) starts when CTRL-185 and these runs are done, no longer after CTRL-185 alone. **TEST: not read.**

### 24.1 Result (26/12/2026 22:41 EST, VAL): mass +-38 % passes on R3-Q with patience

Final memory against final memory, s1 / s2 / s3. The memories at 15 000 it equal section 19's cell for cell on 3 of 3 seeds; s1 and s3 stopped there, s2 at 16 500 it.

| R3-Q with patience | lost holds of 2 000 | hold stable % | steady err (deg) | succ T = 15 s | succ T = 5.5 s | succ T = 3.5 s |
|---|---|---|---|---|---|---|
| mass +-15 % (these runs) | 4 / 3 / 3 | 99.95 / 99.85 / 99.75 | 1.136 / 1.404 / 1.394 | 99.90 / 99.65 / 99.65 | 99.70 / 99.15 / 99.70 | 97.25 / 95.80 / 79.60 |
| mass +-38 % (CTRL-184) | 0 / 0 / 0 | 99.30 / 99.70 / 99.00 | 1.634 / 1.341 / 1.509 | 100 / 100 / 100 | 100 / 100 / 100 | 97.60 / 99.85 / 81.60 |

- **Lost holds:** 10 to 0, holds. **T = 3.5 s:** higher on 3 of 3, holds. **Costs:** 100 % at 15 and 5.5 s, stable 0.5 points lower on the mean, holds.
- **Against it:** at T = 3.5 s the mean RMSExy is larger (0.113 to 0.138 m) and trk-stbl lower (87.15 to 79.81 %). Luiz reads the whole vector and rules.
- **Length alone** changes one seed, s2: 95.35 to 95.80 % at T = 3.5 s.

## 25. Calm measured against the rate the path needs (CTRL-187; added 26/12/2026, before any of its runs; Luiz: yes, and ahead of the DWC 16k, 26/12)

- **Why:** CTRL-185's term calms the hold but pays for a low ABSOLUTE roll/pitch rate. On two seeds (s1, s2; VAL) succ at T = 3.5 s fell 97.25 / 95.35 to 89.20 / 88.40 (R3-Q) and 99.65 / 97.05 to 74.95 / 92.60 (R3-B).
  That figure needs 1.38 rad/s on average. Replayed on VAL traces, the term pays MPCOF 0.112 of 1 there and the calm memories 0.327 / 0.283, which glide and then snap (95th percentile of the rate 3.9 / 4.4 rad/s, MPCOF 2.2).
- **The change, one:** `--rate-against path`: the same weight (1), half (0.3 rad/s), curve and position gate, but the rate is |dz/dt - dz_path/dt|: z = the aircraft's thrust axis, z_path = the direction of a_ref + g of the
  target path (controller/path_rate.rs). Geometry of the target only: no controller, gain, drag or teacher. On a hold it equals CTRL-185's term bit for bit.
- **Replay, before any run:** at T = 3.5 s this pays MPCOF 0.461, the R3 memories without calm 0.170 to 0.206, the calm ones 0.152 / 0.145. A replay ranks flights already flown; it does not show what training will find.
- **Parents and lengths: CTRL-185's.** R3-B on mass +-38 % (adopted), R3-Q on section 19's recipe (mass +-15 %, whatever CTRL-186 finds); patience 6, cap 25 000 it, compare at 15 000 it; s1 to s3, both arms.
- **Rules, per arm, at 15 000 it, against the parent without calm (section 23's, unchanged):**
  - **Calms the hold:** hold tilt (succ episodes) and steady err are lower than the parent's on 3 of 3 seeds.
  - **Costs nothing that matters:** hold lost episodes, three seeds together, do not rise; succ at 15 and 5.5 s at least 98 % on every seed; succ at 3.5 s falls by at most 1 point on the mean.
  - Taken into R3 when both hold; Luiz reads the whole vector and rules. CTRL-185's runs are shown beside it.
- **Expected:** the hold as calm as CTRL-185's; T = 3.5 s back to the parent's level or better. **A known limit:** closing a position error also needs rotation the path does not ask for, and the term charges for it.
- **Checks done:** the path's rate equals the derivative of the f64 path definition (three periods, ramp included); an aircraft turning exactly as the path needs costs nothing at any attitude and heading; on a hold both
  terms pay the same bits; with the default (`rest`) R3-Q and R3-B s1 repeat CTRL-185's logs at it 100 and 200. Wheel `wnn7/site118_path`, ABI 118.
- **What flies:** `experiments/controller/ctrl187_path_{q,b}.toml`, launcher `scripts/ctrl187_path.sh`, log tags C187Q / C187B, output `logs/controller/ctrl187/data/`. R3-B starts when CTRL-185 is done, R3-Q when CTRL-186
  is done (two runs in the air at most); then the launcher releases the DWC 16k (CTRL-181). CTRL-186 flies from a frozen copy of main (`/Users/lacg/wnn-ctrl186`, commit eda52e2a2). **TEST: not read.**

### 25.1 Result, R3-B (26/12/2026 22:33 EST, VAL): passes every rule

All three seeds stopped at 15 000 it, so the final memory is the compared one. s1 / s2 / s3:

| R3-B on mass +-38 % | steady err (deg) | hold tilt, succ (deg) | lost holds of 2 000 | succ T = 15 s | succ T = 5.5 s | succ T = 3.5 s |
|---|---|---|---|---|---|---|
| parent (CTRL-184) | 3.583 / 1.898 / 1.919 | 4.201 / 2.782 / 2.713 | 0 / 0 / 0 | 100 / 100 / 99.90 | 100 / 100 / 99.90 | 99.65 / 97.05 / 80.10 |
| calm against zero (CTRL-185) | 0.633 / 0.850 / 0.924 | 1.562 / 1.608 / 1.536 | 0 / 0 / 0 | 100 / 99.90 / 99.90 | 100 / 99.55 / 99.70 | 74.95 / 92.60 / 46.85 |
| calm against the path (these) | 0.828 / 0.672 / 0.684 | 1.643 / 1.653 / 1.461 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 99.50 / 99.20 / 93.20 |

- **Calms the hold:** 3 of 3 on both measures. **Costs nothing that matters:** no lost hold, 100 % at 15 and 5.5 s, and T = 3.5 s rises from 92.27 to 97.30 % on the mean.
- **Against it:** the hold position error is 6 to 10 mm larger on every seed (mean 0.079 to 0.087 m). Luiz reads the whole vector and rules. R3-Q: flying.

### 25.2 Result, R3-Q (27/12/2026 00:53 EST, VAL): calms the hold and repairs T = 3.5 s, but misses the lost-hold rule by 3 episodes

At 15 000 it, s1 / s2 / s3 (they stopped at 15 500 / 16 500 / 15 000 it):

| R3-Q on mass +-15 % | steady err (deg) | hold tilt, succ (deg) | lost holds of 2 000 | succ T = 15 s | succ T = 5.5 s | succ T = 3.5 s |
|---|---|---|---|---|---|---|
| parent (section 19) | 1.136 / 1.521 / 1.394 | 2.338 / 2.639 / 2.445 | 4 / 4 / 3 | 99.95 / 99.25 / 99.65 | 99.70 / 98.85 / 99.70 | 97.25 / 95.35 / 79.60 |
| calm against the path (these) | 0.726 / 0.807 / 0.675 | 1.680 / 1.664 / 1.540 | 4 / 7 / 3 | 99.35 / 99.75 / 99.70 | 99.45 / 99.20 / 99.65 | 97.35 / 94.30 / 95.00 |

- **Calms the hold:** 3 of 3 on both measures. **T = 3.5 s:** mean 90.73 to 95.55 %, nearly all of it from s3; s2 is 1.05 points lower. At least 98 % at 15 and 5.5 s on every seed.
- **The rule it misses:** lost holds, three seeds together, rise from 11 to 14 of 6 000, all on s2. By the rule as written it does NOT pass. Three episodes in 6 000 are too few to call a real loss; that reading is for Luiz.
- **Also against it:** the hold position error of the succ episodes is 14 to 17 mm larger on every seed. The final memories read the same (lost 13, T = 3.5 s mean 95.53 %; CTRL-186's 10 and 90.88 %).

## 26. R3-Q with both changes: mass +-38 % and the calm term against the path (CTRL-189; added 26/12/2026, before any of its runs)

- **Why:** by 24.1 mass +-38 % passes on R3-Q with patience, and by 25.1 the corrected calm term passes on R3-B, whose recipe already has that mass. Section 25 flies R3-Q on mass +-15 % by its own rule, so this combination would be
  missing. Flown overnight on Andrew's recommendation, in the slot the R3-B queue left free; Luiz has not ruled on 24.1 or 25.1.
- **The runs:** CTRL-184's R3-Q recipe + `--rate-weight 1 --rate-half 0.3 --rate-against path`, nothing else; patience 6, cap 25 000 it, `--compare-at 15000`, s1 to s3, wheel `wnn7/site118_path`.
- **The comparison:** final memory against CTRL-184's R3-Q final memory of the same seed, because that recipe passes only with patience. The 15 000 it memories and section 25's R3-Q runs are shown beside it, no rule.
- **Rules: section 25's two,** on the final memories: the hold is calmer (tilt and steady err) on 3 of 3 seeds; no more lost holds, at least 98 % at 15 and 5.5 s on every seed, T = 3.5 s at most 1 point lower on the mean.
- **Expected:** a calm hold and T = 3.5 s above 93.02 % (the parent's mean).
- **What flies:** `experiments/controller/ctrl189_both_q.toml`, launcher `scripts/ctrl189_both.sh`, log tag C189Q, output `logs/controller/ctrl189/data/`. The DWC 16k (CTRL-181) starts when these and section 25's runs are done.
  **TEST: not read.**

### 26.1 Result (27/12/2026 01:00 EST, VAL): NOT passed

Final memories, s1 / s2 / s3 (stopped at 15 000 / 18 500 / 15 000 it):

| R3-Q on mass +-38 %, patience | steady err (deg) | hold tilt, succ (deg) | lost holds of 2 000 | succ T = 15 s | succ T = 5.5 s | succ T = 3.5 s |
|---|---|---|---|---|---|---|
| parent (CTRL-184) | 1.634 / 1.341 / 1.509 | 2.687 / 2.437 / 2.602 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 97.60 / 99.85 / 81.60 |
| with the calm term (these) | 2.185 / 0.627 / 0.726 | 1.600 / 1.590 / 1.638 | 9 / 0 / 0 | 97.65 / 100 / 100 | 96.05 / 100 / 100 | 89.60 / 98.85 / 92.45 |

- **Fails:** steady err is lower on 2 of 3 seeds only, lost holds rise from 0 to 9, and s1 is under 98 % at 15 and 5.5 s. T = 3.5 s passes on the mean (93.02 to 93.63 %), but not above section 25's R3-Q (95.53 %).
- **Read:** s2 and s3 do what R3-B did; s1 is one bad training. Three seeds cannot say how often that happens. For R3-Q the choice is between the calm term alone (25.2) and the wider mass alone (24.1); Luiz rules.

### Rulings (Luiz, 27/12/2026): the calm term against the path is adopted for both arms

- **R3-B:** mass +-38 % + calm against the path (section 25.1). **R3-Q:** calm against the path alone, mass +-15 % (section 25.2; the 3 episodes of 6 000 are not read as a loss). These two are the parents from here on.

## 27. The attitude inputs without the classical position law (CTRL-188; added 27/12/2026, before any of its runs; Luiz: yes, 27/12)

- **Why:** Luiz wants no teacher anywhere. Two inputs still carry one: the roll and pitch errors are measured against the tilt a classical 1 rad/s position law would ask for (`--obs-tilt-ref-err`), and the two attitude integrals add up
  those errors. A reader can say part of the controller was designed by hand.
- **The change, one:** `--tilt-inputs level`: the same four inputs measured against level flight. Number and order of the inputs, the connections of each seed, the fixed cuts near zero, the reward and the training are the parent's.
  The outer cuts of those four inputs are fitted again on the untrained student's own flights, because the signal is smaller (outermost roll error cut 0.90 to 0.22 rad on s1). The position, speed and path-acceleration errors stay, so the
  information the law used is still there; the memory has to combine it itself.
- **Not changed, and still open:** the altitude-error input is the error plus an integral whose weight comes from the classical altitude law (`--alt-integral pi`, k_i = w^3/4). It is a third, weaker trace, found while building this.
- **Parents:** CTRL-187's runs of the same arm and seed, at 15 000 it. Patience 6, cap 25 000 it, `--compare-at 15000`, s1 to s3, both arms, wheel `wnn7/site118_path`.
- **Rules, per arm, against the parent.** Taken when it costs nothing that matters: hold lost episodes, three seeds together, do not rise by more than 3 of 6 000; succ at least 98 % at 15 and 5.5 s on every seed; succ at 3.5 s falls by at most
  1 point on the mean; the mean steady err rises by at most 0.1 deg. Luiz reads the whole vector and rules.
- **Expected:** a harder problem, since one address now has to hold tilt AND position error to know what tilt is right; a loss at T = 3.5 s is the likely cost. A gain would mean the law was holding R3 back.
- **Checks done:** with the default, the ladder equals the one CTRL-187's R3-B memories were trained on (s1 to s3); with `level`, exactly those four inputs move and the connections are identical (s1 to s3).
- **What flies:** `experiments/controller/ctrl188_level_{q,b}.toml`, launcher `scripts/ctrl188_level.sh`, log tags C188Q / C188B, output `logs/controller/ctrl188/data/`, beside the DWC 16k. **TEST: not read.**

### 27.0 What is left between R3-B and MPCOF (diagnosis on VAL, 27/12/2026; CTRL-187's R3-B memories at 15 000 it, no new training)

- **Even or better already:** hold succ 100 / 100 %, succ 100 / 100 % at 15 and 5.5 s, 3-D path error 0.074 / 0.098 / 0.128 m against MPCOF's 0.075 / 0.115 / 0.167 m, hold position 0.087 against 0.149 m.
- **Succ at T = 3.5 s, 97.33 % (these replays) against 99.98 %:** 139 of the 160 lost episodes are s3's; s1 and s2 are at 99.50 and 99.45 %. s3 loses light aircraft (80.4 % succ under 0.7 of nominal mass, 98.5 % above 0.8), 135 of 139
  sideways, and 114 of 139 after 5 s, which a 5 s training episode never shows. Replays of s3 with one factor changed: mass floored at 0.85: 23 lost; no latency and no motor lag: 29; thrust anchor at nominal: 54.
  s3 was the weakest seed before the calm term too (80.10 %).
- **Hold attitude, 1.91 against 0.42 deg:** about 70 % of the gap is in the first 3 s, against the classical law's tilt: R3-B leans 5.9 deg in the first second to go to the target (MPCOF 1.6 deg) and ends closer to it.
  After 8 s the error is 0.72 against 0.30 deg: heading 0.48 against 0.12 deg, tilt 0.37 against 0.13 deg, a 0.4 to 0.6 deg wobble at 1.2 to 1.5 Hz.
- **Attitude on the figure-8 (CORRECTED 27/12 12:30 EST, CTRL-192; the first version left out the air drag):** the err column asks for the tilt a classical law wants 0.15 s ahead, so a drone exactly on the path reads 0.25 / 3.63 / 12.14 deg.
  Against the tilt the path needs at the same moment, drag included (perfect = 0; means of 40 to 120 traced VAL episodes), R3-B s1 to s3: 0.72 to 0.95 deg at T = 15 s, 2.30 to 2.56 at 5.5 s, 3.90 to 4.46 at 3.5 s; MPCOF 0.14 / 0.58 / 2.51.
  Heading: 0.44 to 0.47 / 0.67 to 0.95 / 2.00 to 3.00 against 0.33 / 0.24 / 1.75 deg. So R3-B's tilt gap is real at every period. The full reads are in the standard table (tilt vs path, heading).
- Scripts and outputs: `logs/controller/ctrl170/data/diag/gap_2712`.

### 27.1 Result (27/12/2026 15:00 EST, VAL, s1 to s3 at 15 000 it against CTRL-187's runs): NOT passed, on either arm

- **R3-B:** hold lost episodes 0 against 0 of 6 000 (passes); succ at least 99.9 % at 15 and 5.5 s on every seed (passes); succ at 3.5 s 90.67 against 97.30 % on the mean (80.90 / 94.45 / 96.65 against 99.50 / 99.20 / 93.20), a fall of
  6.6 points (**fails**, 1 allowed); mean steady err 1.264 against 0.728 deg (**fails**, 0.1 allowed). s3 is the one seed whose succ at 3.5 s rose.
- **R3-Q:** hold lost episodes 117 against 14 of 6 000 (**fails**, 3 allowed); succ 89.30 / 98.80 / 94.95 % at 15 s and 79.25 / 97.65 / 94.30 % at 5.5 s (**fails**, 98 on every seed); succ at 3.5 s 81.58 against 95.55 % (**fails**);
  mean steady err 6.792 against 0.736 deg (**fails**).
- **Path error at 3.5 s** more than doubles on both arms, on every seed (3-D RMSE of R3-B 0.321 against 0.128 m on the mean).
- **Reading:** as expected before the runs, the memory loses when it has to combine tilt and position error itself. The law in those four inputs was helping R3, not holding it back. The inputs still carry a classical position law, so the
  paper has to say so, or a replacement that is not taken from a hand-made law has to be found. Which of the two is Luiz's ruling. **TEST: not read.**

## 28. Training on 10 s episodes (CTRL-190; added 27/12/2026, before any of its runs; Luiz: yes, right after CTRL-188, 27/12)

- **Why:** by 27.0, 114 of the 139 episodes R3-B's s3 loses at T = 3.5 s are lost after 5 s, and an R3 training episode lasts 5 s. The memory never practises what comes later (one lap is 3.5 s, the VAL flight has four).
- **The change, one:** `--episode-s 10`. The path references follow the episode length (episode_regime.rs builds them from it). Same iterations and episodes per iteration, so each iteration flies up to twice the time: a gain could come from
  the later part of the flight or from more flown time, and this test does not separate them. The learning-curve episodes that patience reads are 10 s too.
- **Parents:** CTRL-187's runs of the same arm and seed at 15 000 it, inputs unchanged (CTRL-188's change is NOT included, whatever it finds, so that this stays one change). Patience 6, cap 25 000 it, `--compare-at 15000`, s1 to s3,
  both arms, wheel `wnn7/site118_path`.
- **Rules, per arm, against the parent:** helps when the mean succ at T = 3.5 s rises AND no seed falls by more than 1 point there. Costs nothing that matters when hold lost episodes, three seeds together, do not rise by more than 3 of 6 000;
  succ is at least 98 % at 15 and 5.5 s on every seed; and the mean steady err rises by at most 0.1 deg. Taken when both hold; Luiz reads the whole vector and rules.
- **Expected:** most of the change on s3. It should not move the attitude error much.
- **What flies:** `experiments/controller/ctrl190_ten_{q,b}.toml`, launcher `scripts/ctrl190_ten.sh`, log tags C190Q / C190B, output `logs/controller/ctrl190/data/`; each arm starts when its CTRL-188 launcher ends. **TEST: not read.**
- **After it:** CTRL-191, R3 without the classical altitude law in its altitude-error input (Luiz: yes, 27/12, as its own test).

### 28.1 Result (27/12/2026 18:07 EST, VAL, s1 to s3 at 15 000 it against CTRL-187's runs): NOT passed, on either arm

- **R3-B:** succ at 3.5 s 99.70 / 99.60 / 97.25 against 99.50 / 99.20 / 93.20 %, mean 98.85 against 97.30 (helps, no seed falls); hold lost episodes 1 against 0 of 6 000 (passes); succ 100 % at 15 and 5.5 s on every seed (passes);
  mean steady err 1.281 against 0.728 deg (**fails**, 0.1 allowed; 1.246 / 0.696 / 1.900).
- **R3-Q:** succ at 3.5 s 99.35 / 96.85 / 94.90 against 97.35 / 94.30 / 95.00 %, mean 97.03 against 95.55 (helps, the worst seed falls 0.1 point); hold lost episodes 7 against 14 of 6 000 (passes); succ at least 99.2 % at 15 and 5.5 s
  on every seed (passes); mean steady err 0.923 against 0.736 deg (**fails**, 0.1 allowed; 0.703 / 0.991 / 1.075).
- **The columns that came after the rules** (CTRL-193, perfect = 0) agree for R3-B, hold err 0.891 against 0.628 deg, and not for R3-Q, 0.632 against 0.616 deg.
- **Position got worse on both arms:** hold 0.124 against 0.087 m (R3-B) and 0.134 against 0.090 m (R3-Q), RMSE at T = 15 s (x-y) 0.095 against 0.064 m and 0.114 against 0.080 m.
- **Reading:** later practice does lift the fast figure-8, at the price of a looser hover and slow path. By the rules it is not taken; Luiz rules on the whole vector. Recommendation: keep 5 s episodes. **TEST: not read.**

## 29. The figure-8 attitude columns (CTRL-192; Luiz 27/12/2026: fix them so that perfect is 0, and remove the misleading ones)

- **Out of the standard figure-8 table:** trk-stbl %, err, steady (all three rest on the led classical reference). They stay in the stored reads.
- **In:** tilt vs path and heading (`scoring/path_attitude.py`): the angle to the thrust axis the path needs at the scored instant, a(t) + k_d v(t), no position law; every episode, whole flight. The path needs at most 36.7 deg, under the 40 deg clamp, so 0 is reachable.
- **How:** each stored read is flown again with the reference changed, and refused unless its succ, fails and position errors reproduce. TEST: these two columns only, Luiz's word 27/12; no choice is made on them, tuning stays on VAL.
- **Rules of sections 27 and 28 are unchanged** (they were written on steady err before these columns existed; the hold's steady err stays in every stored read; CTRL-193 took it out of the table).
- **Found on the way:** MPCOF's VAL rows flew with a 0.20 s model lag instead of the tuned 0.25 s (`scoring/val_reference.py`). Fixed and flown again; old reads kept in `r3_val/classical/superseded_lag02`. Hold err 0.421 -> 0.425 deg, 3-D path error moves by less than 0.3 mm, succ unchanged. TEST was right.

## 30. The hold attitude columns (CTRL-193; Luiz 27/12/2026: distance from level flight and heading 0 once the drone has arrived)

- **Out of the hold table:** the old stable %, err, steady and the LITERATURE tilt. All four compare the drone with the lean a classical 1 rad/s position law asks for, so an arm that flies to the target faster was charged for it.
- **In** (`scoring/level_attitude.py`), over the last 2 s of the 10 s hold, every episode, perfect = 0: err (angle from level with heading 0), tilt (its roll/pitch part), heading; stable % = did not diverge and err at most 5 deg (the bar of before).
- **How:** each stored read is flown again to 10 s and to 8 s and the last 2 s are the difference; refused unless its lost episodes and position error reproduce and the difference equals the scorer's own window mean. TEST: these columns only
  (Luiz's word covers the columns; no choice is made on them, tuning stays on VAL).
- **Rules of sections 27 and 28 are unchanged:** they read the old steady err from the stored reads (`steady`), never from the table.
- **First values (VAL):** MPCOF err 0.192, tilt 0.125, heading 0.121 deg; CTRL-187 R3-B s1 to s3 err 0.687 / 0.612 / 0.584, tilt 0.445 / 0.357 / 0.308, heading 0.409 / 0.406 / 0.432; stable 100 % for all.

## 31. The altitude-error input without the classical altitude law (CTRL-191; added 27/12/2026, before any of its runs; Luiz: yes, as its own test, 27/12)

- **Why:** Luiz wants no teacher anywhere. The altitude-error input is the error plus an integral whose weight comes from the classical altitude law (`--alt-integral pi`, k_i = w^3/4); apart from the position law in the tilt inputs
  (section 27, Luiz's ruling pending) it is the last teacher-shaped input known.
- **The change, one:** `--alt-inputs plain`: that input is the measured altitude error alone. Number and order of the inputs, the connections of each seed, the reward and the training are the parent's; the cuts of that one input are
  fitted again on the untrained student's own flights. The input loses its memory of past error; the output is a change of the command (delta law), so a constant offset can still be flown away.
- **Parents:** CTRL-187's runs of the same arm and seed at 15 000 it (neither CTRL-188's nor CTRL-190's change is included). Patience 6, cap 25 000 it, `--compare-at 15000`, s1 to s3, both arms, wheel `wnn7/site118_path`.
- **Rules, per arm, against the parent.** Taken when it costs nothing that matters: hold lost episodes, three seeds together, do not rise by more than 3 of 6 000; succ at least 98 % at 15 and 5.5 s on every seed; succ at 3.5 s falls by at
  most 1 point on the mean; the mean hold err rises by at most 0.1 deg (the CTRL-193 column, perfect = 0, not the old steady err); the mean hold position error of the succ episodes rises by at most 0.02 m, since height is
  where this input could cost. Parents: hold err 0.628 (R3-B) and 0.616 deg (R3-Q), position 0.087 and 0.090 m. Luiz reads the whole vector and rules.
- **Expected:** little change, or a small loss in height on light and heavy aircraft, most visible on R3-B (mass +-38 % in training).
- **Checks done (s1 to s3):** with the default, the ladder equals the one CTRL-187's R3-B memories were trained on; with `plain`, only the altitude-error input's cuts move and the connections are identical.
- **What flies:** `experiments/controller/ctrl191_alt_{q,b}.toml`, launcher `scripts/ctrl191_alt.sh`, log tags C191Q / C191B, output `logs/controller/ctrl191/data/`. **TEST: not read.**

### 31.1 Result (27/12/2026 22:05 EST, VAL, s1 to s3 at 15 000 it against CTRL-187's runs): R3-B passes every rule, R3-Q does not

| at 15 000 it, s1 / s2 / s3 | lost holds of 6 000 | succ T = 15 s | succ T = 5.5 s | succ T = 3.5 s | hold err (deg) | hold position, succ (m) |
|---|---|---|---|---|---|---|
| R3-B parent (CTRL-187) | 0 | 100 / 100 / 100 | 100 / 100 / 100 | 99.50 / 99.20 / 93.20 | 0.687 / 0.612 / 0.584 | 0.096 / 0.087 / 0.077 |
| R3-B plain altitude error | 2 | 100 / 100 / 100 | 100 / 100 / 99.90 | 98.65 / 99.70 / 91.20 | 0.827 / 0.674 / 0.583 | 0.123 / 0.104 / 0.072 |
| R3-Q parent (CTRL-187) | 14 | 99.35 / 99.75 / 99.70 | 99.45 / 99.20 / 99.65 | 97.35 / 94.30 / 95.00 | 0.592 / 0.708 / 0.549 | 0.095 / 0.095 / 0.080 |
| R3-Q plain altitude error | 12 | 98.50 / 99.35 / 99.75 | **96.65** / 99.30 / 99.30 | 92.05 / 97.50 / 96.35 | 0.561 / 0.730 / 0.574 | 0.113 / 0.114 / 0.082 |

- **R3-B:** lost holds +2 (3 allowed); T = 3.5 s 96.52 against 97.30 % on the mean (0.78 points, 1 allowed); hold err 0.695 against 0.628 deg (+0.067, 0.1 allowed); hold position 0.100 against 0.087 m (+0.013, 0.02 allowed). Passes.
- **R3-Q:** misses one rule, 98 % at 5.5 s on every seed (s1 96.65 %). The others hold: lost holds -2, T = 3.5 s 95.30 against 95.55 %, hold err 0.622 against 0.616 deg, position 0.103 against 0.090 m.
- **What it costs, on both arms:** height. The x-y RMSE hardly moves, the 3-D one rises: R3-B 0.093 / 0.117 / 0.159 against 0.074 / 0.098 / 0.128 m, R3-Q 0.103 / 0.132 / 0.186 against 0.088 / 0.116 / 0.145 m (T = 15 / 5.5 / 3.5 s).
- **Reading:** passing means the cost is inside the allowance, not that there is none. The rules had no 3-D RMSE line, so Luiz should weigh that loss. **Luiz rules. TEST: not read.**

## 32. A sharper heading reward (CTRL-194; added 27/12/2026 22:05 EST, before any of its runs; recommended to Luiz 27/12, not yet answered: flown so the machine does not idle, VAL only)

- **Why:** the heading term pays 3 e^(-|heading|), half only at 40 deg. At R3's own errors (hold 0.42 deg, T = 3.5 s 2.6 to 3.7 deg) it hardly tells better from good: 1 deg is worth 1.7 % of the term. MPCOF: 0.12 and 1.44 deg.
- **The change, one:** `--heading-half-deg 10`: the same weight and position gate, the curve 2^(-|heading| / 10 deg), the GA fitness's own (ram_core half_life_shape.rs). About four times the slope near 0; the most it can pay does not move.
  10 deg was declared, not tuned. Perfect heading = 0 needs no teacher.
- **Parents:** CTRL-187's runs of the same arm and seed at 15 000 it, with the inputs they had (neither CTRL-188's, CTRL-190's nor CTRL-191's change). Patience 6, cap 25 000 it, `--compare-at 15000`, s1 to s3, both arms, wheel `wnn7/site118_hhalf`, ABI 118.
- **Rules, per arm, against the parent.**
  - **Helps:** the hold heading (CTRL-193 column) and the T = 3.5 s heading (CTRL-192 column) are each lower on the mean and on at least 2 of 3 seeds. Parents, s1 / s2 / s3: hold 0.409 / 0.406 / 0.432 (R3-B) and
    0.367 / 0.516 / 0.416 deg (R3-Q); T = 3.5 s 2.99 / 2.42 / 2.26 and 3.05 / 4.39 / 3.79 deg.
  - **Costs nothing that matters:** lost holds, three seeds together, rise by at most 3 of 6 000; succ at least 98 % at 15 and 5.5 s on every seed; succ at 3.5 s falls by at most 1 point on the mean; the mean hold tilt rises by at most
    0.1 deg (parents 0.370 and 0.340); the mean hold position error of the succ episodes rises by at most 0.02 m; the mean 3-D RMSE at each T rises by at most 0.01 m.
  - Taken when both hold; Luiz reads the whole vector and rules.
- **Expected:** a smaller heading error, most on the fast figure-8. **Known risk:** the reward is one sum, so attention paid to heading can come out of position.
- **Checks done:** without the option the new wheel repeats CTRL-187's logs (both arms, s1) at every logged point to it 500; half 0 trains the same memory bit for bit; hand values of the curve; 53 Rust and 65 Python tests pass.
- **What flies:** `experiments/controller/ctrl194_heading_half_{q,b}.toml`, launcher `scripts/ctrl194_heading_half.sh`, log tags C194Q / C194B, output `logs/controller/ctrl194/data/`. **TEST: not read.**

### 32.1 Result (28/12/2026 01:01 EST, VAL, s1 to s3 at 15 000 it against CTRL-187's runs): not passed on either arm

| at 15 000 it, s1 / s2 / s3 | hold heading (deg) | T = 3.5 s heading (deg) | lost holds of 6 000 | succ T = 3.5 s | hold tilt, mean (deg) | hold position, succ, mean (m) | 3-D RMSE, mean, T = 15 / 5.5 / 3.5 s (m) |
|---|---|---|---|---|---|---|---|
| R3-B parent (CTRL-187) | 0.409 / 0.406 / 0.432 | 2.99 / 2.42 / 2.26 | 0 | 99.50 / 99.20 / 93.20 | 0.370 | 0.087 | 0.074 / 0.098 / 0.128 |
| R3-B heading half at 10 deg | 0.350 / 0.394 / 0.448 | 1.80 / 2.53 / 3.75 | 0 | 99.80 / 98.80 / 93.80 | 0.319 | 0.086 | 0.082 / 0.098 / 0.126 |
| R3-Q parent (CTRL-187) | 0.367 / 0.516 / 0.416 | 3.05 / 4.39 / 3.79 | 14 | 97.35 / 94.30 / 95.00 | 0.340 | 0.090 | 0.088 / 0.116 / 0.145 |
| R3-Q heading half at 10 deg | 0.695 / 0.321 / 0.575 | 2.86 / 1.97 / 5.71 | 16 | 96.85 / 96.95 / 86.35 | 0.337 | 0.092 | 0.092 / 0.115 / 0.140 |

- **R3-B:** costs nothing (every cost rule holds; succ at 3.5 s 97.47 against 97.30 %), but does not help: the hold heading is lower (0.397 against 0.416 deg, 2 of 3 seeds), the T = 3.5 s heading is not (2.69 against 2.56 deg, 1 of 3 seeds).
- **R3-Q:** does not help on the hold (0.530 against 0.433 deg, 1 of 3 seeds; T = 3.5 s 3.51 against 3.74 deg, 2 of 3) and costs succ at 3.5 s (93.38 against 95.55 %, 2.17 points, 1 allowed; s3 86.35 %).
- **Reading:** a four times steeper reward near 0 does not bring the heading closer to 0, so the reward's slope is not shown to be what holds it back. s1 and s2 looked better on the fast figure-8 heading and s3 reversed it, on both arms:
  the seeds differ by more than the effect. Recommended: not taken. Luiz rules. **TEST: not read.**

## 33. Three more seeds of the adopted recipe (CTRL-187, s4 to s6; added 28/12/2026 01:01 EST, before any of these runs; not yet asked of Luiz: flown so the machine does not idle, VAL only)

- **Why:** the tests of sections 27 to 32 are judged on three seeds, and at T = 3.5 s the parent's own seeds spread as widely as the effects being judged (R3-B 93.20 to 99.50 %, R3-Q 94.30 to 97.35 %).
  Three more seeds measure that spread better, and they count toward the seeds a paper needs.
- **What flies:** CTRL-187's recipe unchanged, both arms, seeds 4, 5 and 6, same wheel (`wnn7/site118_path`), patience 6, cap 25 000 it, `--compare-at 15000`. No new mechanism, so there is no pass rule and nothing to adopt.
- **Read:** the all-in hold and the figure-8 on VAL, the 15 000 it and the final memory. Every seed is reported, also a bad one. The paired comparisons of sections 27 to 32 stay on s1 to s3.
- **Pairing:** the paired base run (TRPL2H5OTB10) flew only s1 to s3. Its seeds differ in `--base-seed` (31337000 + N) and the save paths alone, so s4 to s6 take s1's settings with the seed moved (`run_log.seed_argv`).
  Checked: s2 and s3 rebuilt this way equal the flown ones exactly; the 20 VAL units of every seed s1 to s6 are disjoint from each other and from TEST; a 200 it smoke of s4 trains and reads on both arms.
- **Files:** `experiments/controller/ctrl187_more_seeds_{q,b}.toml`, launcher `scripts/ctrl187_more_seeds.sh`, log tags C187Q2 / C187B2, output `logs/controller/ctrl187/data/`. **TEST: not read.**

### 33.1 Result (VAL, 28/12/2026 04:00 EST; 15 000 it memories)

| T = 3.5 s succ % | s1 to s3 (range, mean) | s4 | s5 | s6 | mean s1 to s6 | MPCOF |
|---|---|---|---|---|---|---|
| R3-B | 93.20 to 99.50, 97.30 | 84.15 | 96.45 | 96.75 | 94.9 | 99.9 |
| R3-Q | 94.30 to 97.35, 95.55 | 94.80 | 88.55 | 93.30 | 93.9 | 99.9 |

- **R3-B over six seeds:** hold succ 100.00 %, stable 99.98 %, err 0.644°, tilt 0.390°, heading 0.420°, pos 0.087 m (s1 to s3: 0.628 / 0.370 / 0.416 / 0.087). T = 3.5 s tilt vs path 4.90°, heading 3.21° (4.68, 2.56).
- **R3-Q over six seeds:** hold succ 99.60 %, stable 99.93 %, err 0.660°, tilt 0.384°, heading 0.443°, pos 0.227 m over every episode, 0.092 m over the ones that held (s1 to s3: 0.175, 0.090). T = 3.5 s tilt vs path 4.91°, heading 4.25° (4.66, 3.75).
- **Reading:** the calm hold repeats on every new seed. The fast figure-8 does not: one of three new seeds per arm falls well below the earlier range, so s1 to s3 flattered it by 2.4 points (R3-B) and 1.7 (R3-Q).
  Three-seed tests of sections 27 to 32 cannot resolve an effect of a few points at T = 3.5 s; they stay as written (paired, s1 to s3).

## 34. Three more seeds again (CTRL-187, s7 to s9; added 28/12/2026 03:10 EST, before any of these runs; not yet asked of Luiz: flown so the machine does not idle, VAL only)

- **Why:** section 33's seeds widened the T = 3.5 s spread (R3-B s4 84.15 %, R3-Q s5 88.55 %, both below their arm's s1 to s3 range), so three seeds flattered the recipe. Nine seeds give a steadier mean and spread, and count toward the paper's seeds.
- **What flies:** section 33's recipe, rules and reads unchanged, both arms, seeds 7, 8 and 9. No pass rule, nothing to adopt; every seed is reported.
- **Files:** `experiments/controller/ctrl187_more_seeds_{q,b}_s7.toml`, launcher `scripts/ctrl187_more_seeds.sh {q,b} 7`, log tags C187Q3 / C187B3. **TEST: not read.**

### 34.1 Result: the adopted recipe over nine seeds (VAL, 28/12/2026 05:42 EST; 15 000 it memories)

| T = 3.5 s succ % | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | mean ± SD | MPCOF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R3-B | 99.50 | 99.20 | 93.20 | 84.15 | 96.45 | 96.75 | 99.60 | 96.50 | 94.80 | 95.57 ± 4.80 | 99.9 |
| R3-Q | 97.35 | 94.30 | 95.00 | 94.80 | 88.55 | 93.30 | 94.10 | 77.70 | 90.50 | 91.73 ± 5.86 | 99.9 |

- **R3-B, nine seeds:** hold succ 99.98 %, stable 99.97 %, err 0.691°, tilt 0.406°, heading 0.460°, pos 0.087 m; succ at 15 / 5.5 s 99.97 / 99.91 %; tilt vs path 1.06 / 2.81 / 4.91°, heading 0.54 / 1.03 / 3.44°.
- **R3-Q, nine seeds:** hold succ 99.43 %, stable 99.68 %, err 0.942°, tilt 0.415°, heading 0.716°, pos 0.249 m over every episode (0.092 m over the ones that held); succ at 15 / 5.5 s 99.1 / 98.4 %; tilt vs path 1.11 / 3.06 / 5.32°, heading 0.78 / 1.42 / 5.03°.
- **Reading:** R3-B is the steadier arm and ahead of R3-Q on nearly every column. s1 to s3 flattered both at T = 3.5 s (97.30 and 95.55 %). MPCOF stays ahead there, and on every attitude column.

### 34.2 Does the training reward already prefer MPCOF's flights? (VAL replay, 28/12/2026; nothing trained)

Every term of R3's training reward worked out on recorded flights, R3-B s1 to s3 against MPCOF on the SAME episodes (160 holds, 40 / 80 / 80 figure-8s per seed; episodes R3-B did not lose), before building a path-tilt term.

| reward per decision, mean (R3-B s1 / s2 / s3) | hold | T = 15 s | T = 5.5 s | T = 3.5 s |
|---|---|---|---|---|
| MPCOF | 27.64 | 29.75 | 28.06 | 25.24 to 25.27 |
| R3-B | 28.04 / 28.22 / 28.45 | 28.28 / 28.54 / 28.75 | 26.41 / 26.41 / 26.42 | 23.97 / 24.33 / 24.59 |
| episodes where MPCOF earns more | 40 / 31 / 26 % | 95 / 95 / 92 % | 95 / 96 / 96 % | 90 / 88 / 81 % |

- **On the figure-8 the reward already ranks MPCOF first**, by 1.0 to 1.7 per decision, most of it the calm term (98 % of the episodes). R3-B does not reach what it is already paid for, so there the reward's ranking is not what holds it back.
- **On the hold it ranks R3-B first:** it flies to the target faster and ends closer, and heading, up and spin are paid only near the target.
- A path-tilt term (half at 2°) would rank the two the same way as the calm term does (97 to 100 % of the episodes at every task), so little new is expected from it; CTRL-194 also changed only the reward and did not help.
- **Consequence (recommended, Luiz rules):** path-tilt is not built now; next look is at the learner: what the inputs can tell apart, how finely the memory can command, and how much of the memory is ever written.
- Limits: a sample of flights, only R3-B's three first seeds, and a higher-paid flight existing does not prove the memory can represent it. Script and output: `logs/controller/ctrl170/data/diag/reward_2812`.

## 35. 10 s training episodes on six more seeds (CTRL-190, s4 to s9; added 28/12/2026 05:38 EST, before any of these runs; not yet asked of Luiz: flown so the machine does not idle, VAL only)

- **Why:** 10 s episodes raised the succ at T = 3.5 s on both arms at n = 3 (28.1: 98.85 against 97.30 % and 97.03 against 95.55 %), an effect smaller than the seed spread sections 33 and 34 found (R3-B s4 84.15 %, R3-Q s8 77.70 %).
  CTRL-187 now has s4 to s9, so the same six seeds on 10 s episodes give nine pairs, the weak seeds included. No new code.
- **What flies:** section 28's recipe, wheel and reads unchanged, both arms, seeds 4 to 9, each against CTRL-187's run of the same arm and seed at 15 000 it.
- **Read as (n = 9 pairs; section 28.1's verdict at n = 3 stays as written):** *helps* when the mean succ at T = 3.5 s rises and at least 7 of 9 seeds do not fall. *Costs:* lost holds rise by at most 9 of 18 000; succ at least 98 % at 15 and
  5.5 s on every seed where the parent has it; hold position (succ episodes) and the RMSE at T = 15 s, both worse at n = 3, are reported with their size. Luiz weighs a better fast figure-8 against a looser hover; nothing is taken without that word.
- **Files:** `experiments/controller/ctrl190_more_seeds_{q,b}.toml`, launcher `scripts/ctrl190_more_seeds.sh {q,b}`, log tags C190Q2 / C190B2, output `logs/controller/ctrl190/data/`. **TEST: not read.**

### 35.1 Result (28/12/2026 13:00 EST; TEST, the 35 drones x 100 flights of section 38, all at 15 000 it; n = 9 pairs, mean +- sample SD over seeds): 10 s episodes lift the fast figure-8 on both arms; R3-B pays with a looser hold

Decided on TEST, not VAL as section 35 planned (Luiz, 28/12). Better / worse = seeds of nine where the 10 s run is better / worse than CTRL-187's run of the same seed.

| | R3-B 10 s | R3-B 5 s (CTRL-187) | better / worse | R3-Q 10 s | R3-Q 5 s (CTRL-187) | better / worse |
|---|---|---|---|---|---|---|
| hold succ % | 99.96 +- 0.11 | 99.99 +- 0.01 | 2 / 2 | 99.61 +- 0.23 | 99.39 +- 0.46 | 7 / 1 |
| hold pos m | 0.137 +- 0.037 | 0.089 +- 0.008 | 1 / 8 | 0.295 +- 0.097 | 0.308 +- 0.142 | 4 / 5 |
| succ % T = 15 s | 99.94 +- 0.14 | 99.98 +- 0.04 | 1 / 1 | 99.37 +- 0.37 | 98.93 +- 1.00 | 5 / 3 |
| succ % T = 5.5 s | 99.92 +- 0.18 | 99.94 +- 0.10 | 2 / 2 | 98.97 +- 0.81 | 98.14 +- 1.60 | 8 / 1 |
| **succ % T = 3.5 s** | **98.82 +- 1.13** | 95.73 +- 5.12 | **8 / 1** | **96.84 +- 1.32** | 92.54 +- 5.07 | **9 / 0** |
| RMSExyz m T = 15 s | 0.117 +- 0.038 | 0.076 +- 0.012 | 1 / 8 | 0.107 +- 0.037 | 0.086 +- 0.012 | 3 / 6 |
| RMSExyz m T = 5.5 s | 0.122 +- 0.033 | 0.100 +- 0.010 | 4 / 5 | 0.116 +- 0.022 | 0.110 +- 0.015 | 4 / 5 |
| RMSExyz m T = 3.5 s | 0.131 +- 0.011 | 0.134 +- 0.007 | 5 / 4 | 0.137 +- 0.012 | 0.147 +- 0.013 | 7 / 2 |

- **Verdict by section 35's rule:** *helps* on both arms (the mean at T = 3.5 s rises, and 8 and 9 of 9 seeds do not fall). The weak seeds gain most (R3-B s4 84.46 to 98.31 %, R3-Q s8 79.80 to 97.31 %), so the seed spread at 3.5 s falls by about four times.
- **Costs:** flights lost in the hold, of 31 500: R3-B 2 to 13 (12 of them on s4), R3-Q fewer; within the allowance of section 35 scaled to TEST. Succ at 15 and 5.5 s stays at 98 % or more wherever the parent has it.
  R3-B holds and flies the slow figure-8 less tightly on 8 of 9 seeds.
- **Limit:** the arms are compared on the same TEST drones that choose them, so the gain leans our way until the frozen winner flies the 35 new drones.
- Attitude columns: still being flown. **Not adopted: Luiz weighs the faster figure-8 against the looser hold.**

## 36. What limits the learner: inputs, commands or memory (CTRL-195; added 28/12/2026, before any of its measurements; Luiz: yes, 28/12, instead of a path-tilt reward)

- **Why:** the training reward already ranks MPCOF's fast figure-8 above R3-B's (34.2), so the reward's ranking is not the bottleneck there. Three places are left in the learner. Known when this was written: section 34's results and
  the cuts and wiring of R3-B s1 (printed to build the scripts); no flight had been measured.
- **On what:** CTRL-187's memories at 15 000 it, R3-B and R3-Q, s1 to s9. **Nothing is trained, TEST is not read,** `src/wnn/control` is not touched, everything counts as tuning (VAL).
  The scorer's traces hold no inputs, so (a) and (c) fly each memory on the training simulator with fresh episode seeds, 10 s, all figure-8s at T = 3.5 s or all holds, mass +-38 %. That is NOT the standard VAL cell (no latency or inertia
  spread, for example) and none of its succ numbers is compared with the tables. (b) also uses the VAL traces of 34.2.
- **(a) Inputs:** per input, the share of decisions that fall in each gap between two cuts, and the gap's width against the typical size of that input. Then, held out by episode: how well MPCOF's command at the same moment can be predicted from the
  inputs' real values and from their cuts alone. The difference is what the cuts lose. A diagnosis only: MPCOF's command is never a training target.
- **(b) Commands:** the smallest step of each output, the steps used in flight, and the change MPCOF asks for at the same moments.
- **(c) Memory:** the share of cell reads that hit a written cell, on kept and lost flights; the share of distinct cells read that were written; from the training logs, the share of visited cells per iteration that pass |z| >= 3.
- **Read as:** inputs are the limit if the cuts alone predict clearly worse than the values; commands if the step is not small against the change MPCOF asks for; memory if most reads hit unwritten cells while the cuts carry the information.
  More than one can hold; the largest is named, with what would overturn it, and ONE change is recommended to Luiz (more than three seeds, Luiz's ruling 28/12). Nothing is built from this section.
- **Files:** `logs/controller/ctrl170/data/diag/learner_2812`.

### 36.1 Result (28/12/2026 08:32 EST; n = 9 seeds per arm unless said; mean over seeds): the memory limits R3 most, because the evidence to write it comes too slowly

Match = the share of the variation of MPCOF's command that is reproduced (R2; 1 = all of it, 0 or less = none). Flights: 64 figure-8s at T = 3.5 s and 32 holds per memory. The rebuilt decode equals the flown one exactly on the four memories checked.

| match with MPCOF's command, T = 3.5 s | thrust | roll rate | pitch rate | heading rate |
|---|---|---|---|---|
| predicted from the real input values (R3-B's flights) | 0.76 | 0.97 | 0.97 | 0.76 |
| predicted from R3-B's cuts only | 0.68 | 0.93 | 0.92 | 0.63 |
| what R3-B commands | 0.81 | 0.62 | 0.65 | 0.15 |
| what R3-Q commands (its own flights; its cuts give 0.85 / 0.94 / 0.94 / 0.65) | 0.62 | 0.62 | 0.63 | 0.18 |

- **(a) Inputs: a real but smaller loss.** On the fast figure-8 the cuts lose 0.04 of the match on roll and pitch and 0.13 on heading; R3-B is another 0.31 / 0.28 / 0.48 below what its cuts carry. The wide gaps are there: near level the attitude
  input has one gap from 0.0079 to 0.201 rad (0.45 to 11.5 deg), the rate input one from 0.026 to 0.8 rad/s, the heading input about 7 deg; position has one gap of 0.33 m that holds 69 to 72 % of the figure-8 decisions and 86 to 92 % of the hold's.
  The tilt columns are the most costly ones: their real values alone win back most of the roll and pitch loss (0.93 to 0.96). Ten more cuts per input win back about half or more.
  **On the hold the cuts matter more:** roll / pitch 0.88 / 0.91 from values, 0.76 / 0.78 from cuts, R3-B 0.03 / 0.00. Heading on the hold is the one place where the cuts lose more (0.66 to 0.31) than R3-B then loses itself (0.11), on 8 held-out
  episodes per seed and with a wide spread (SD 0.23).
- **(b) Commands: not the limit.** Smallest step on roll and pitch rate 0.0025 rad/s (R3-B) and 0.0002 (R3-Q); MPCOF changes them by 0.049 (T = 3.5 s) and 0.036 rad/s (hold) per 10 ms (median, VAL traces). Rounding MPCOF's wish to R3-B's
  steps costs 0.023 rad/s, against R3-B's distance to MPCOF of 0.8 rad/s. Thrust is the coarse one: R3-B's step 0.0047 is larger than MPCOF's usual change (0.0018), but its rounding is also about 2 % of the distance. MPCOF's wish is
  out of R3-B's reach in 1 % of the decisions on roll and pitch, 4 % on thrust and heading. R3-B simply asks for too little: 0.20 rad/s of correction where 0.58 to 0.61 is wanted (median).
- **(c) Memory: the limit.** Written cells are 21 % of the reads for R3-B and 34 % for R3-Q (hold 24 and 35 %). Lost flights read fewer than kept ones on 9 of 9 seeds in both arms: 17.8 against 21.2 % (R3-B), 30.2 against 34.9 % (R3-Q), and 14.9 and
  21.7 % in the last second before the loss. Of the 2.1 million cells ever visited, 1.8 % (R3-B) and 3.6 % (R3-Q) are stored. In the last 1 000 it 8.8 % (R3-B) and 5.9 % (R3-Q) of the visited cells pass |z| >= 3; **91 to 94 % do not**.
  Nearly all that pass already hold the right value: R3-B changes 1.2 to 1.4 cells per iteration there, of about 137 000 visited.
  - **For R3-B a low written share is not itself the fault:** an unwritten BINARY cell reads as FALSE, which is often right. So a second check, added after the first results: the same neurons, wiring, cuts and one-bit cells, filled by majority vote
    from what MPCOF asked on 48 of the 64 flights, judged on the other 16. That fill also has 22 % of its reads on, but the right ones: match of the asked output 0.84 / 0.82 on roll / pitch against 0.70 / 0.70 for what R3-B wrote (better on 9 of 9
    seeds), heading 0.43 against 0.26 (8 of 9), thrust worse (0.49 against 0.56). So the memory CAN hold clearly more with today's inputs and commands.
  - On roll and pitch R3-B has 42 % of that fill's TRUE reads, and it depends on how often a cell is read: 27 % in the least read third, 43 %, 55 % in the most read third. That is what too little evidence looks like.
  - Flying on the same way does not fix it: the runs that went past 15 000 it (R3-B s6 to 15 500, R3-Q five seeds, to 15 500 to 19 500) gained at most 0.02 on thrust, 0.03 on heading and 0.005 on roll and pitch.
- **What would overturn this:** (1) more evidence per iteration that neither raises this match nor the succ: then the fault is the credit (one coin per bank, shared by its 64 neurons), not the amount; (2) denser tilt and heading cuts that, on the
  same seeds, gain more than more evidence does: then it was the inputs.
- **Limits:** agreeing with MPCOF is not the same as flying well, MPCOF knows the true plant and other good answers exist; its command is a ruler here, never a target. The states are R3's own, on the training simulator. The ledger is not saved, so
  how close the other cells are to |z| = 3 is not known. MPCOF cannot fly the recorder (it refuses a privileged teacher as pilot), so its own flights come from the VAL traces of 34.2 only, and input gaps on MPCOF's flights were not measured
  per input.
- **Recommended, ONE change (not built, not launched; Luiz rules):** four times the flights per iteration, 128 start conditions instead of 32 (`--n-ics 128`, an existing flag, no new code), R3-B, everything else CTRL-187's recipe at 15 000 it.
  Four times the evidence per iteration doubles each cell's z for the same effect, without lowering the bar of 3. Paired with CTRL-187 on s1 to s9, never on three seeds. Cost: a run trained for about 36 min at 32, so up to about 2.4 h each.
  Second, if that does not help: extra tilt and heading cuts inside the gaps above.
- **Files:** `ana.py`, `agg.py`, `traces.py`, `onebit.py`, `agree.py`, `longer.py`; `out/summary.yaml` and one YAML per memory. **Nothing trained, TEST not read.**

## 37. Four times the flights per iteration (CTRL-196, R3-B, s1 to s9; added 28/12/2026 09:54 EST, before any of its runs; Luiz: yes, 28/12)

- **Why:** by 36.1 the memory limits R3 most: 91 to 94 % of the cells an iteration visits never gather enough evidence to be written, and MPCOF's answers filled into the same cells show they can hold clearly more.
- **The change, one:** `--n-ics 128`, 128 start positions per iteration instead of 32 (256 flights instead of 64, each start is flown twice with opposite coins). R3-B only. The rest is CTRL-187's recipe: 5 s episodes, mass +-38 %, calm against the path,
  heading weight 3, the bar |z| >= 3, patience 6, cap 25 000 it, `--compare-at 15000`, wheel `wnn7/site118_path`. The learning curve that patience reads stays its own 32 fixed episodes.
- **What it tests:** more evidence, not a free gain. At the same 15 000 it a run flies four times the time, and nearly four times the machine time. A gain does not say that 32 start positions flown four times as long would not reach it too
  (36.1 saw almost none from up to 4 500 more it, but nearly all of that was R3-Q).
- **Parents:** CTRL-187's R3-B run of the same seed at 15 000 it, s1 to s9: nine pairs. Theirs: mean succ at T = 3.5 s 95.57 %, the worst seed 84.15 % (34.1).
- **Read as (n = 9 pairs):** *helps* when the mean succ at T = 3.5 s rises AND at least 7 of 9 seeds do not fall. *Costs:* lost holds rise by at most 9 of 18 000; succ at least 98 % at T = 15 and 5.5 s on every seed where the parent has it;
  hold position (succ episodes) and the RMSE at T = 15 s are reported with their size. Luiz reads the whole vector and rules; nothing is taken without that word.
- **After it, either way:** the match with MPCOF's command and the share of visited cells that pass |z| >= 3 are measured again as in 36.1. An iteration also visits more different cells (about 1.7 times as many in a trial on a trained memory), so that
  share is read beside the count of cells. **If neither the match nor the succ rises, the amount of evidence was not the limit and the suspicion moves to the credit sharing** (one coin per bank, shared by its 64 neurons).
- **Files:** `experiments/controller/ctrl196_starts_{a,b}.toml` (a = s1, 3, 5, 7, 9; b = s2, 4, 6, 8), launcher `scripts/ctrl196_starts.sh {a,b}`, attitude columns `scripts/ctrl196_attitude.sh`, log tags C196A / C196B, runs `ctrl196r3bn_s1` to `s9`,
  output `logs/controller/ctrl196/data/`. Each lane starts when a CTRL-190 launcher ends. **TEST: not read.**

### 37.1 Amended before any run (28/12/2026 10:07 EST; Luiz's word, 28/12 about 10:00): an A/B on three seeds, decided on TEST

The nine-seed queue was armed for about two minutes, waiting behind CTRL-190, and ended without starting a training. What follows replaces 37's parents, rules, files and "TEST: not read"; the reason and the change to 128 start positions stand.

- **Arm A, with both hints:** CTRL-187's R3-B recipe and inputs, `--n-ics 128`. **Arm B, without both hints:** A with `--tilt-inputs level` (the lean hint out, as CTRL-188: the roll / pitch errors and their two integrals against level flight, not
  against the tilt a classical position law asks for) and `--alt-inputs plain` (the height integral out, as CTRL-191). Everything else, the attitude-bias prediction input included, stays in both.
- **Why B:** each hint alone cost something at 32 start positions (27.1, 31.1). If the memory was short of evidence, it may do without them at 128. B changes two things at once, so a loss does not say which hint is missed.
- **Seeds:** s1 to s3, A and B of the same seed side by side. Seeds 4 and 5, then 6 to 9, only for an arm that looks good on TEST at n = 3 and only on Luiz's word; they are not queued.
- **Scoring:** the 15 000 it memory gets the standard TEST read (section 38's: hold and figure-8, 35 drones x 100 episodes, then the attitude columns). No VAL read: the training is started without val_gate. The final memory is kept, not read.
- **Read as (TEST, n = 3, 10 500 holds and 10 500 figure-8s per period and arm):** A against CTRL-187's R3-B s1 to s3 on TEST; B against A. Reported: succ at T = 3.5 s and failed holds, seed by seed, then the full row. Luiz rules on the whole row.
  There is no pass mark; three seeds are few against the spread seen between seeds, which is said beside the result.
- **The price, plainly:** arms are now chosen on the TEST drones. The chosen arm's TEST number is therefore no longer an untouched one, and the paper's number for it needs fresh drones that nobody has looked at.
- **Checks done:** the two input changes add up and nothing else moves. On s1 to s3 the lean flag moves the cuts of the roll / pitch errors and their integrals only, the height flag those of the altitude error only, and B's cuts are exactly the two
  put together; input names, wiring and every other setting equal A's. A 200 it trial of B trains, and the TEST reader takes both settings from the saved memory. The untrained greedy flight of s4 is the same at 32 and 128 start positions, so the
  curve patience reads does not depend on them.
- **Files:** `experiments/controller/ctrl196_starts_{a,b}.toml` (one arm each), launcher `scripts/ctrl196_starts.sh {a,b}`, log tags C196A / C196B, runs `ctrl196r3bn_s1` to `s3` (A) and `ctrl196r3bnh_s1` to `s3` (B), memories
  `logs/controller/ctrl196/data/{hints,nohints}/`, reads `logs/controller/ctrl196/data/test/`, attitude columns from `scripts/ctrl170_test_attitude.sh`. Each lane starts when a CTRL-190 launcher ends.

### 37.2 Result (TEST, 28/12/2026 21:12 EST; s1 to s3 at 15 000 it; mean of the three seeds unless said)

| arm | hold succ % | hold pos m | fig-8 succ %, T = 15 / 5.5 / 3.5 s | 3-D RMSE m | succ % at 3.5 s, s1 / s2 / s3 |
|---|---|---|---|---|---|
| CTRL-187, 32 starts, both hints (parent) | 99.99 | 0.094 | 99.97 / 99.93 / 96.13 | 0.073 / 0.098 / 0.128 | 98.60 / 99.09 / 90.71 |
| **128 starts, both hints** | 100.00 | 0.110 | 100.00 / 100.00 / 99.48 | 0.127 / 0.119 / 0.110 | 99.90 / 99.83 / 98.71 |
| 128 starts, no hints | 99.99 | 0.130 | 100.00 / 100.00 / 97.71 | 0.124 / 0.128 / 0.217 | 99.90 / 99.69 / 93.54 |

- **More starts help the fast figure-8** on 3 of 3 seeds, and no hold was lost in 10 500. The price is the slow path: the 3-D RMSE is larger at T = 15 s on 3 of 3 seeds.
- **The hints are still worth having:** without them the drone flies about twice as far from the fast path on 3 of 3 seeds.
- Three seeds, on drones already used to compare arms. Recommended to Luiz: 128 starts with both hints becomes R3-B's base. **Not ruled yet.**

## 38. TEST reads of the R3 contenders (added 28/12/2026 10:03 EST, before any of these reads; Luiz, 28/12: calculate TEST results and use them)

- **What changes:** from now on R3's variants are compared on TEST, the 35 drones the standard tables use, no longer on VAL. This ends the "TEST: not read" of sections 25 to 35 for the memories below. Their VAL results are known, so nothing
  here is a fresh prediction; no memory is trained or changed.
- **The read:** the standard one. All-in hold, 10 s (`test_read.py`), and the figure-8 at T = 15 / 5.5 / 3.5 s (`track_test_read.py`), every perturbation, mocap, 35 TEST units x 100 episodes; then the attitude columns by repeating the same flights
  (`level_attitude.py`, `path_attitude.py`). Each memory is read once; the readers refuse a second read, and a failed read is reported, not repeated.
- **Which memories, in this order:** R3-B at 15 000 it: CTRL-187 s1 to s9, CTRL-191 s1 to s3 (and the final memory of s3, the only one there that differs from its 15 000 it one), CTRL-190 s1 to s6, CTRL-194 s1 to s3. Then R3-Q at 15 000 it: the same
  four stories and seeds. CTRL-190 s7 to s9 of both arms as soon as they are trained. CTRL-188 is not in the list.
- **Amended 28/12/2026 17:00 EST, before these reads:** CTRL-188 joins the list, R3-B then R3-Q, s1 to s3 at 15 000 it, the same four reads and the attitude columns. Luiz asked for its numbers to rule on it, and only TEST numbers are shown.
- **Read as:** the paired comparisons of the stories' own sections, on TEST numbers, the whole row side by side with MPCOF's. n is 3 to 9 seeds, written beside every number. Luiz rules; no variant is taken by this section.
- **The price, plainly:** variants are now chosen on these 35 drones, so the chosen one's TEST number is no longer an untouched one. For the paper it needs fresh drones that nobody looked at.
- **Checks before the first read:** the hold cell equals the published one bit for bit on two units (`--check base`, s1), and a stored figure-8 flight of CTRL-187 R3-B s1 repeats identically (`--check`).
- **Files:** `scripts/ctrl170_test_reads.sh` (three reads at once, one core each, nice 15) and `scripts/ctrl170_test_attitude.sh`; output `logs/controller/<story>/data/test/<registry arm>_s<N>_<15k|final>__...`, logs `logs/controller/ctrl170/test_reads/`.

## 39. Finer cuts on the roll, pitch and heading error inputs (CTRL-198, R3-B, s1 to s3; added 28/12/2026 15:31 EST, before any of its runs; Luiz: build and runs approved, 28/12)

- **Why:** by 36.1 the inputs lose part of what R3-B needs. Near level the roll and pitch error inputs have no cut between 0.45 and 11.5 deg, the heading error none between 0.25 and 7.2 deg: inside those gaps the memory sees one and the
  same input. On 36's recordings (R3-B, s1 to s9) the tilt error is in its gap for 46 to 50 % of the decisions, on the hold and on the fast figure-8, and the heading error for 58 % (hold) and 82 % (figure-8).
- **The change, one:** `--finer-cuts tilt_heading`, ten more cuts for each of the three inputs, five on each side of zero, inside the gap, the same numbers for every seed. In log steps between the two cuts that border the gap:
  - roll and pitch error: +-0.0135, 0.0231, 0.0397, 0.0682, 0.1171 rad (0.77, 1.33, 2.28, 3.91, 6.71 deg);
  - heading error: +-0.0077, 0.0135, 0.0235, 0.0412, 0.0720 rad (0.44, 0.77, 1.35, 2.36, 4.13 deg).
  - An input has room for ten cuts only, so the extra ones sit on a second row that carries the same value, as the outer twins already do. No new input, no teacher, no observer. Every old cut stays.
- **How the number and the places were chosen (36's recordings: the training simulator with fresh episode seeds; no VAL or TEST unit, nothing trained):** 36.1's check was repeated, the same neurons filled by majority vote of what MPCOF asked,
  judged on held-out flights. It is a ruler for what the cells can hold, not a training target. Match, mean of nine seeds:

  | cuts added | fig-8 3.5 s: roll | pitch | heading | hold: roll | pitch | heading | different cells visited, fig-8 / hold |
  |---|---|---|---|---|---|---|---|
  | none (the parent) | 0.836 | 0.824 | 0.425 | 0.595 | 0.600 | 0.559 | 225 000 / 34 400 |
  | roll, pitch | 0.866 | 0.852 | 0.426 | 0.673 | 0.686 | 0.559 | 232 600 / 38 700 |
  | **roll, pitch, heading (flown)** | 0.867 | 0.858 | 0.540 | 0.669 | 0.675 | 0.606 | 245 400 / 42 700 |
  | the same and the heading integral | 0.865 | 0.853 | 0.544 | 0.660 | 0.682 | 0.596 | 257 000 / 43 200 |

  The flown set beats the parent on 9 of 9 seeds in each of the six columns. Cuts on the heading integral add nothing clear and push out more old wires, so it gets none. Thrust does not move. Log steps against even and square-root steps
  (s1 to s6): log is the best on the hold (pitch 0.646 against 0.612 and 0.625), and within 0.013 of the best on the figure-8.
- **What else moves:** 256 neurons and 24 address bits per neuron stay. A neuron can therefore read a new bit only in place of an old one. Starting from the parent's wires, the new bits are let in at the rate a fresh uniform draw would give them:
  90 % of all wires stay. Replaced per neuron, of 24: 0.4 in the thrust bank, 1.7 to 2.1 in roll and pitch, 5.1 to 5.4 in heading. **The heading neurons pay most:** their wires on the yaw rate fall from about 6.8 to 5.1, on the old
  heading cuts from 6.6 to 5.0, on the heading integral from 6.6 to 5.0. The flag that brings the heading row also brings a copy of the integral; no neuron reads it. Untouched: the old cuts, the reward, the training episodes and their seeds.
- **The risk, said before the runs:** finer cuts split the same flights over more cells (9 % more on the figure-8, 24 % more on the hold), and 36.1 found that cells already get too little evidence. If the memory is the only limit, this arm can be no better, or worse.
- **Recipe and parent:** CTRL-190's R3-B, unchanged otherwise: 10 s training episodes, 32 start positions, both hints, mass +-38 %, calm against the path, heading weight 3, patience 6, cap 25 000 it, `--compare-at 15000`, wheel
  `wnn7/site118_path`, `wnn.control` as pinned. Paired with CTRL-190's R3-B of the same seed at 15 000 it, on TEST. The parent, s1 / s2 / s3: succ at T = 3.5 s 99.31 / 99.51 / 96.89 %, failed holds 0 / 0 / 0, hold err 0.80 / 0.61 / 1.39 deg,
  hold pos 0.143 / 0.082 / 0.148 m, tilt vs path at 3.5 s 3.89 / 3.90 / 4.55 deg, heading 2.14 / 2.70 / 2.34 deg.
- **Expected:** tilt vs path, hold err and hold pos better.
- **Read as (TEST, n = 3, 10 500 holds and 10 500 figure-8s per period):** succ at T = 3.5 s and failed holds, seed by seed, then the whole row. No pass mark; Luiz rules. Three seeds are few against the spread between seeds (35.1). Arms are
  chosen on these TEST drones, so the chosen one still needs the 35 new drones (38). No VAL read.
- **Checks done before the runs:** without the flag nothing moves: the set-up of five runs (cuts, wires, every setting) is identical to main's, two short trainings (CTRL-190's recipe, and CTRL-196's arm B at 128 starts) give the same memory cell for
  cell, and a stored CTRL-190 TEST figure-8 read repeats identically. The three second rows equal their input at every flown step. A 200 it trial of the arm trains, and both TEST readers fly its memory.
- **Next possible steps, not part of this:** the position input (one gap of 0.33 m) and the roll / pitch rate input (0.026 to 0.8 rad/s).
- **Files:** `finer_cuts.py`; `experiments/controller/ctrl198_cuts_{a,b}.toml`; launcher `scripts/ctrl198_cuts.sh {a,b}` (a = s1, s3, after CTRL-196's lane a; b = s2, after its lane b; the attitude columns follow each read); log tags C198A / C198B; runs
  `ctrl198r3bf_s1` to `s3`; memories `logs/controller/ctrl198/data/cuts/`, reads `logs/controller/ctrl198/data/test/`; the cut comparison `logs/controller/ctrl198/diag/`.

### 39.1 Result on TEST (complete 28/12/2026; written 29/12/2026; NOT ADOPTED, Luiz 29/12/2026, see 41.1)

s1 / s2 / s3 at 15 000 it, against CTRL-190 of the same seed; figure-8 cells are T = 15 | 5.5 | 3.5 s.

| | hold succ % | hold pos m | succ % | RMSExyz m | tilt vs path deg | heading deg |
|---|---|---|---|---|---|---|
| s1 | 99.83 | 0.165 | 99.86, 99.83, 99.37 | 0.103, 0.087, 0.109 | 0.70, 1.66, 3.80 | 0.42, 0.54, 1.59 |
| s2 | 99.89 | 0.161 | 100, 99.90, 99.74 | 0.098, 0.097, 0.112 | 0.71, 1.92, 3.78 | 0.41, 0.64, 1.63 |
| s3 | 99.86 | 0.132 | 100, 99.86, 97.83 | 0.115, 0.100, 0.116 | 0.67, 1.61, 4.10 | 0.42, 0.48, 1.72 |

- Succ at T = 3.5 s is better on 3 of 3 seeds (99.37 / 99.74 / 97.83 against 99.31 / 99.51 / 96.89 %), and so are tilt vs path (3.80 / 3.78 / 4.10 against 3.89 / 3.90 / 4.55 deg) and heading there (1.59 / 1.63 / 1.72 against 2.14 / 2.70 / 2.34 deg).
- The hold is a little less reliable: 7 of 10 500 flights did not end level, against 0 for the parent's same three seeds. Hold position is worse on s1 and s2, better on s3. The expected better hold did not come.

## 40. Finer cuts with 128 start positions (CTRL-200, R3-B, s1 to s3; added 28/12/2026 16:10 EST, before any run of CTRL-198 or of this; Luiz: queue it after CTRL-198, 28/12)

- **Why:** section 39's risk. Finer cuts split the same flights over more cells, and 36.1 found that cells already get too little evidence. Four times the start positions per iteration give four times the evidence. CTRL-196's first pair (s1)
  shows 128 starts can lift the fast figure-8 on their own.
- **The change, one against CTRL-198:** `--n-ics 128` instead of 32. Everything else is section 39's recipe: the ten finer cuts, 10 s training episodes, both hints, patience 6, cap 25 000 it, `--compare-at 15000`. No new code.
- **It flies whatever CTRL-198 shows,** so the two together answer: cuts alone (198 against 190), then starts on top of the cuts (200 against 198).
- **Compared, same seed, 15 000 it, on TEST:** CTRL-198 (what the starts add) first, then CTRL-190 (both changes together). Against CTRL-196's lane a two things differ, the cuts and the 10 s flights, so that is a comparison of recipes, not of one change.
- **Expected:** tilt vs path, hold err and hold pos better than CTRL-198; succ at T = 3.5 s at least as good.
- **Read as:** as section 39: succ at T = 3.5 s and failed holds, seed by seed, then the whole row. No pass mark; Luiz rules. Three seeds are few against the spread between seeds. No VAL read.
- **Files:** `experiments/controller/ctrl200_cuts_starts_{a,b}.toml`; launcher `scripts/ctrl200_cuts_starts.sh {a,b}` (a = s1, s3, after CTRL-198's lane a; b = s2, after its lane b); log tags C200A / C200B; runs `ctrl200r3bfn_s1` to `s3`;
  memories `logs/controller/ctrl200/data/cuts_starts/`, reads `logs/controller/ctrl200/data/test/`; stop file `logs/controller/ctrl200/stop`.

### 40.1 Result on TEST (complete 29/12/2026 08:09 EST; NOT ADOPTED, Luiz 29/12/2026)

s1 / s2 / s3 at 15 000 it; figure-8 cells are T = 15 | 5.5 | 3.5 s.

| | hold succ % | hold pos m | succ % | RMSExyz m | tilt vs path deg | heading deg |
|---|---|---|---|---|---|---|
| s1 | 99.83 | 0.309 | 99.83, 99.86, 99.71 | 0.145, 0.112, 0.130 | 1.65, 2.47, 4.69 | 0.38, 0.51, 1.26 |
| s2 | 99.63 | 0.331 | 99.83, 99.83, 99.74 | 0.148, 0.132, 0.137 | 1.26, 2.68, 4.95 | 0.40, 0.53, 1.33 |
| s3 | 99.77 | 0.208 | 99.74, 99.63, 99.11 | 0.171, 0.122, 0.132 | 1.48, 2.51, 4.56 | 0.39, 0.98, 2.24 |

- Against CTRL-198 (the same cuts, 32 starts), worse on 3 of 3 seeds: hold position, path error and tilt vs path at every period. Hold tilt 1.94 against 0.72 deg (mean); 26 against 7 of 10 500 holds did not end level.
- Succ at T = 3.5 s is equal or better (99.71 / 99.74 / 99.11 against 99.37 / 99.74 / 97.83 %). Heading there is better on s1 and s2, worse on s3.
- So four times the flights did not fill the extra cells to any use here. Why 128 starts help the plain recipe (CTRL-196) and not this one is not known: this arm also trains on 10 s flights, CTRL-196 does not, so the two are not a clean pair.

## 41. Luiz's rulings on CTRL-188, 190, 191 and 194 (28/12/2026, on the TEST numbers of section 38)

- **CTRL-190, 10 s flights:** R3-Q: ADOPTED (n = 9; succ at 3.5 s 96.84 against 92.54 %, hold err 0.604 against 0.799 deg); new R3-Q runs train on 10 s flights. R3-B: open until CTRL-196 is read (succ at 3.5 s 98.82 against 95.73 %, but a looser
  hold: err 1.023 against 0.667 deg, position 0.137 against 0.089 m).
- **CTRL-191, no height hint:** NOT ADOPTED on either arm (n = 3; 3-D RMSE at 3.5 s 0.156 against 0.127 m on R3-B, 0.180 against 0.143 m on R3-Q). CTRL-196's arm without both hints answers the question.
- **CTRL-194, sharper heading reward:** R3-Q: NOT ADOPTED (succ at 3.5 s 92.58 against 95.19 %). R3-B: not yet; on TEST the fast heading is better on 3 of 3 seeds (1.97 against 2.53 deg) at no visible cost, which VAL did not show (section 32.1).
  To be tried again on top of the winning recipe.
- **CTRL-188, no lean hint:** NOT ADOPTED (Luiz, 28/12, on three R3-B TEST seeds). Succ at 3.5 s 76.49 / 93.80 / 97.26 against 98.60 / 99.09 / 90.71 %, mean 89.18 against 96.13 %: s3 is better, s1 and s2 worse. 3-D RMSE at 3.5 s
  0.357 / 0.291 / 0.315 against 0.136 / 0.126 / 0.121 m, more than twice as large on every seed. R3-Q, read afterwards, says the same:
  succ at 3.5 s 55.89 / 92.29 / 86.37 against 96.11 / 93.71 / 95.74 %, mean 78.18 against 95.19 %; at 5.5 s 86.24 against 98.44 %; at 15 s 92.81 against 99.17 %; 3-D RMSE at 3.5 s 0.334 against 0.143 m.

### 41.1 Rulings of 29/12/2026 (Luiz, on TEST numbers)

- **CTRL-196 arm A (R3-B, 128 start positions, both hints): ADOPTED as the new R3-B base.** New R3-B arms start from it and are paired with it, seed by seed. (n = 3: succ at T = 3.5 s 99.90 / 99.83 / 98.71 against CTRL-187's 98.60 / 99.09 / 90.71 %; no hold lost.)
- **CTRL-200 (finer cuts with 128 starts): NOT ADOPTED.**
- **To be built:** starts tilted up to 60 deg (CTRL-211); finer height cuts, alone (A) and with CTRL-208's sideways cuts (A+B) (CTRL-212). CTRL-208 is B.
- **CTRL-198 (finer tilt and heading cuts, 10 s flights): NOT ADOPTED**, but its steadier flight is wanted. CTRL-216 looks for the cause of its lost holds and flies its cuts on the new base.
- **Rows for the paper, one per kind:** PID + tilt correction, MPCOF tuned, and the geometric controller. The stock firmware PID gets one sentence. Every other read stays stored.
- **The random hover thrust error:** the classical rows are to be flown with it too (CTRL-215).

## 42. More varied drones in training (CTRL-207, R3-B, s1 to s3; added 28/12/2026 22:15 EST, before any of its runs; Luiz: build and runs approved, 28/12)

- **Why:** CTRL-205 flew R3-B on drones that differ from the one it knows (`docs/ctrl205_model_mismatch_prereg.md`, section 9). It does not hold up better than MPCOF in general. Training shows it a mass of x0.62 to 1.38, always the same motor lag
  (0.20 s) and never a command delay. It loses flights on the fast figure-8 from 16 ms of delay, and at x0.5 and x1.6 of the mass in every task.
- **The change, one: the drones of the training flights.** Every flight draws its own drone; the two flights of a pair (opposite coins) fly the same one. In place of `--train-mass-jitter 0.38`:

  | | parent | this arm | flags |
  |---|---|---|---|
  | mass, x nominal | 0.62 to 1.38, even | **0.5 to 1.6, even** | `--train-mass-range 0.5 1.6` |
  | motor lag | 0.20 s | **0.20 to 0.80 s** | `--train-lag-range 0.2 0.8` |
  | command delay | none | **0 to 24 ms, whole physics steps (1 ms)** | `--train-delay-ms 0 24` |
  | lag and delay together | – | **slow motors only with short delays** | `--train-lag-delay-trade` |

- **How the mass is drawn.** The range is not symmetric, so it is one even draw between the two ends, not nominal +- a spread: every mass is equally likely. 69 % of the flights stay in the parent's range, 11 % are lighter and 20 % heavier; the mean
  is x1.05. It takes the place of the parent's one draw, so start, thrust error, path and wear of an episode keep their values.
- **Why these ends.** Mass: the CTRL-205 levels where the parent starts to lose. Lag: 0.80 s is the largest level CTRL-205 flew, 0.20 s the nominal motor. Delay: the parent's losses at T = 3.5 s begin at 16 ms; at 24 ms the tuned PID and geometric rows
  still fly every task, so it can be flown; at 32 ms nobody flies. TEST itself has 8 to 12 ms.
- **Why lag and delay are not drawn independently.** Both use up the same margin of the fixed firmware rate loop, which the controller cannot change. Measured before any run (holds of 10 s for the classical rows, 60 flights per cell; 5 s for the
  parent's three memories, 600 flights per cell; private seeds, neither VAL nor TEST), flights kept, %, at 0 / 8 / 16 / 24 ms of delay:

  | motor lag | PID + tilt correction | PID tuned | Geometric tuned | R3-B, the parent |
  |---|---|---|---|---|
  | 0.20 s | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 99.5 / 99.5 / 98.5 / 91.5 |
  | 0.40 s | 100 / 100 / 0 / 0 | 100 / 98 / 73 / 0 | 100 / 100 / 82 / 0 | 96.7 / 94.8 / 86.7 / 41.7 |
  | 0.60 s | 100 / 100 / 0 / 0 | 58 / 15 / 0 / 0 | 75 / 60 / 0 / 0 | 83.2 / 75.0 / 43.0 / 0 |
  | 0.80 s | 100 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 15 / 0 / 0 / 0 | 59.2 / 33.3 / 2.5 / 0 |

  So slow motors and a long delay together cannot be flown. The pairs are therefore drawn evenly under the straight line from (0.80 s, 0 ms) to (0.20 s, 24 ms): the two even draws stand if they fall under it, otherwise both are mirrored through the
  middle of their ranges. On every tested point of that line at least one controller flies. Of 150 drones drawn this way 94 % are held by at least one of the three classical rows, against 54 % with independent draws. The mean lag becomes 0.40 s,
  the mean delay 8 ms.
- **Can the lightest and the heaviest be flown with R3-B's thrust?** Its thrust command moves at most 0.25 around a start value that is off by up to 10 %; both stay as they are. Worked out over 2 million draws with the motor wear: 1.0 % of the drones
  cannot balance their weight (0.44 % too light, 0.60 % too heavy; none in the parent's range); 3.6 % cannot push up 10 % more than their weight. The first affected masses are x0.63 and x1.35, in the worst wear and thrust error.
- **What was done about the drones that cannot be flown:** the lag and delay corner is left out, as above. The rest, about 6 % by the count over the three classical rows (nearly all lighter than x0.6 or heavier than x1.35), stays in. Such drones exist, both
  flights of a pair fail in the same way, so they give little false credit, and cutting them out would need a rule that knows the drawn mass, wear and thrust error at once. They cost some training flights.
- **What the controller knows:** nothing new. No input is added and no drawn value is given to it: its thrust starts from the nominal mass and its own motor model stays at 0.20 s without delay. No teacher, no observer.
- **What does not move:** the cuts are set on the paired run's own drone, before the change; reward, starts (128), figure-8s, thrust error, motor wear and torque spread stay. The learning curve flies the new drones too, so its return is lower than the
  parent's and patience reads it against itself. How hard the new mix is today: the parent's memories keep 81.8 / 79.3 / 78.7 % of such training flights, against 99.8 / 99.7 / 99.7 % of their own.
- **Parent: CTRL-196 arm A** (section 37.1), same seeds, 15 000 it. Its TEST numbers, s1 / s2 / s3 (35 drones x 100 flights):

  | | hold | T = 15 s | T = 5.5 s | T = 3.5 s |
  |---|---|---|---|---|
  | succ % | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 99.90 / 99.83 / 98.71 |
  | hold pos (succ), or RMSExyz, m | 0.099 / 0.122 / 0.109 | 0.134 / 0.106 / 0.140 | 0.146 / 0.104 / 0.108 | 0.121 / 0.100 / 0.110 |
  | hold err, or tilt vs path, deg | 0.52 / 0.60 / 0.60 | 1.48 / 0.87 / 1.34 | 2.66 / 2.81 / 2.69 | 3.78 / 3.75 / 4.27 |
  | heading, deg | 0.38 / 0.34 / 0.33 | 0.52 / 0.48 / 0.47 | 0.72 / 0.72 / 0.71 | 1.78 / 1.92 / 1.90 |

  And on CTRL-205's levels, succ %, s1 / s2 / s3 (35 drones x 20 flights):

  | level | hold | T = 5.5 s | T = 3.5 s |
  |---|---|---|---|
  | mass x0.5 | 73.7 / 17.9 / 51.9 | 74.3 / 0 / 44.7 | 75.4 / 1.9 / 40.7 |
  | mass x1.6 | 94.6 / 93.9 / 96.3 | 89.3 / 90.6 / 89.6 | 8.3 / 43.9 / 41.3 |
  | lag 0.6 s | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 99.9 / 94.9 |
  | lag 0.8 s | 99.7 / 99.9 / 99.7 | 99.9 / 100 / 99.1 | 97.9 / 97.0 / 53.7 |
  | delay 16 ms | 100 / 100 / 100 | 100 / 100 / 100 | 95.3 / 99.7 / 68.0 |
  | delay 24 ms | 100 / 100 / 99.7 | 100 / 98.4 / 97.7 | 0 / 0 / 0 |
  | everything x1.25 | 99.4 / 99.3 / 99.4 | 99.4 / 98.9 / 99.0 | 96.4 / 95.0 / 89.1 |
  | everything x1.5 | 94.1 / 93.0 / 93.7 | 93.4 / 91.1 / 91.9 | 75.7 / 74.6 / 58.9 |

- **Expected:** on CTRL-205's levels more flights kept at x0.5, x1.6, 0.8 s, 16 and 24 ms and "everything" from x1.25, most at T = 3.5 s. On the standard TEST about the same succ; position and attitude may get a little worse, because one memory must
  serve more drones and 36.1 found that its cells already get too little evidence.
- **Read as (TEST, n = 3, 15 000 it):** first the standard cell (hold, T = 15, 5.5 and 3.5 s), seed by seed, then the whole row, as section 39. Then CTRL-205's whole grid is repeated with these memories (`mismatch/r3_read.py --story ctrl207`, 35
  drones x 20 flights per level; each memory must first repeat its own standard read) against the parent's rows above; mass, lag, delay and everything at once are the levels this arm is about, wear, noise and push only show whether something got worse.
  No pass mark; Luiz rules. No VAL read.
- **Limits:** three seeds, and the parent's own seeds differ a lot at the edges (x0.5 on the hold: 17.9 to 73.7 %). The ranges were chosen after CTRL-205's TEST levels were read, so a gain on those levels is a gain on what was trained for, on
  drones already looked at; a published claim needs the 35 new drones (38). "Flyable" means flown by one of three classical controllers on a hold, not a proof for the rest.
  Two flights of equal seed in this arm and in the parent differ in the drone, so the runs are paired by seed, not flight by flight. The stars in CTRL-205's tables (outside R3-B's training) are the parent's ranges, not this arm's.
- **Checks done before the runs:** without the flags a 200 it training of CTRL-196's recipe gives the same memory cell for cell and the same log as the parent's wheel. Tests: off is the old draw bit for bit; only the drone of an episode moves; the
  three draws are even; every lag and delay pair lies under the line; the two flights of a pair share the drone. A 200 it trial trains and both TEST readers load its memory (nothing of TEST was flown).
- **Files:** `controller/train_mass_range.rs`, `controller/lag_delay_trade.rs`; `experiments/controller/ctrl207_drones_{a,b}.toml`; launcher `scripts/ctrl207_drones.sh {a,b}` (a = s1, s3; b = s2); log tags C207A / C207B; runs `ctrl207r3bv_s1` to `s3`;
  memories `logs/controller/ctrl207/data/varied/`, reads `logs/controller/ctrl207/data/test/`, levels in `logs/controller/ctrl205/data/`; stop file `logs/controller/ctrl207/stop`. Trainings on wheel `wnn7/site207_209` (ABI 118), reads on `wnn7/site118_path`.

## 43. Finer cuts on the sideways position-error inputs (CTRL-208, R3-B, s1 to s3; rewritten 28/12/2026 22:51 EST, before any of its runs; Luiz: finer cuts on the position input, build approved, 28/12)

(A first version of this section, 28/12/2026 22:23 EST, proposed the height input instead. It never flew; what it found is in 43.1.)

- **Why:** the parent flies too far beside the path. Its sideways error (RMSExy) at T = 15 s is 0.129 / 0.101 / 0.139 m on s1 to s3 against MPCOF's 0.058 m; at T = 5.5 s 0.139 / 0.099 / 0.105 against 0.084 m. Its two sideways position-error inputs have no cut
  between, on average, -0.16 and +0.16 m (the edges differ per seed and axis; the gap is 0.33 m wide on average), and one interval holds 93 % of the parent's decisions at T = 15 s and 96 % on the hold. On these two inputs, errors of 0.02 m and 0.10 m look the same.
- **The lean hint does not fill that gap for small errors:** it asks for a lean of (error / 9.81 m) rad, so 77 mm of sideways error moves the roll or pitch error input by 0.45 deg, which is the distance from zero to where that input's own wide gap starts (0.45 to 11.5 deg).
  The parent also settles off the target by an amount that is the same in every flight of a seed (flight means on 36's kind of recording, T = 15 s: 0.09 / 0.09 / 0.12 m), all inside the gap.
- **The change, one:** `--finer-cuts position`, ten more cuts on each of the two sideways position-error inputs, the same numbers for every seed: +-0.0096, 0.0184, 0.0354, 0.0679 and 0.1303 m (log steps, `--obs-mid-twins pos=0.005:0.25`). As in section 39 they sit on second rows with the same
  value. Every old cut stays. No new input, no teacher, no observer, no edit in the pinned `wnn.control` tree.
- **How the places were chosen, from physics and the recordings; MPCOF was not used:**
  - **Inner end:** the position sensor has 1 mm of white noise and reads 10 ms late, which at T = 15 s (0.42 m/s on average) is another 4 mm along the path. 5 mm is therefore the floor, and the first cut, 9.6 mm, stands clear of it.
  - **Outer end:** the last cut, 0.130 m, lies just inside the average edge of the gap, where the old cuts take over.
  - **Between:** log steps, as in section 39, so the drone sees finer the closer it is.
  - **Every new interval is used.** Share of the decisions by distance from zero, x and y together (training simulator, fresh episode seeds; no VAL or TEST drone; before a loss):

    | recording | below 9.6 mm | to 18 | to 35 | to 68 | to 130 | beyond 130 mm | fullest interval, before / after |
    |---|---|---|---|---|---|---|---|
    | parent, T = 15 s (s1 to s3) | 8 % | 7 % | 13 % | 23 % | 30 % | 20 % | 93 / 27 % |
    | parent, hold (s1 to s3) | 9 % | 8 % | 16 % | 34 % | 26 % | 8 % | 96 / 44 % |
    | CTRL-187, hold (s1 to s9) | 22 % | 18 % | 22 % | 20 % | 11 % | 8 % | 89 / 25 % |
    | CTRL-187, T = 3.5 s (s1 to s9) | 6 % | 6 % | 11 % | 19 % | 28 % | 31 % | 70 / 16 % |

    The emptiest single interval (one side of zero) holds 2.5 to 3.8 % of the decisions in every set. Outer ends of 0.2 and 0.3 m and inner ends of 1, 2.5 and 10 mm were compared; 0.2 to 0.3 m differ little, 1 and 2.5 mm put cuts at the noise, and 10 mm leaves 37 % of CTRL-187's hold in one interval.
- **What it displaces:** 256 neurons and 24 address bits per neuron stay, so a new bit comes in only in place of an old one, at the rate a fresh uniform draw would give. Wires replaced per neuron, of 24:

  | bank | s1 | s2 | s3 |
  |---|---|---|---|
  | thrust | 0.20 | 0.30 | 0.34 |
  | roll | 1.44 | 1.97 | 1.53 |
  | pitch | 1.81 | 1.61 | 1.64 |
  | heading | 0.11 | 0.17 | 0.25 |

  96 % of all wires stay. A roll neuron then reads e_y's new row with 1.3 to 1.8 wires and a pitch neuron e_x's with 1.4 to 1.6. The loss is spread thin: no single input loses more than 0.3 wires per neuron. The rows go from 37 to 39. Untouched: the old cuts, the reward, the training episodes and their seeds.
- **Evidence against it, said before the runs:**
  - **The majority-fill check** (39's: the same neurons filled by majority vote of what MPCOF asked, judged on held-out flights, mean of nine seeds; in brackets the seeds better than the parent) shows no gain. The two ranges on either side of the flown one:

    | cuts | fig-8 3.5 s: roll | pitch | hold: roll | pitch | cells visited, fig-8 / hold |
    |---|---|---|---|---|---|
    | the parent | 0.836 | 0.824 | 0.595 | 0.600 | 225 000 / 34 400 |
    | sideways, 0.005 to 0.2 m | 0.833 (2) | 0.822 (3) | 0.581 (2) | 0.600 (5) | 263 800 / 41 600 |
    | sideways, 0.005 to 0.3 m | 0.832 (1) | 0.822 (4) | 0.576 (3) | 0.596 (4) | 262 000 / 41 300 |

    None of the 14 placements tried gains on the figure-8.
  - **Why that does not settle it:** the ruler is MPCOF's command, and MPCOF gets its lean from the sideways error through the same 1 rad/s law as the lean hint. The parent's roll and pitch error inputs already carry that term, so the check gives the sideways inputs almost no credit. R3-B is not trained to
    copy that command: it learns from the reward, which pays for being close to the path.
  - **CTRL-158** (`docs/ctrl158_hold_offset_prereg.md`; the teacher-trained WNN, cuts at 0.011 to 0.043 m) tried the same kind of second rows on two parents, three seeds each. NOT ADOPTED twice. On the second parent hold position and RMSExy at T = 15 s were worse on 3 of 3 seeds, RMSExy at 5.5 and 3.5 s better on
    3 of 3, and the standing offset did not go away. That WNN copied a teacher; R3-B learns from the reward, and here the cuts reach 0.13 m.
  - **Less evidence per cell:** about 17 % more cells on the figure-8 and 21 % more on the hold, and 36.1 found that cells already get too little. If memory is the only limit, this arm can be no better, or worse.
- **Recipe and parent:** CTRL-196's arm A (R3-B, both hints, 128 start positions, 5 s training episodes, mass +-38 %, calm against the path, heading weight 3, patience 6, cap 25 000 it, `--compare-at 15000`), wheel `wnn7/site118_path`, `wnn.control` as pinned.
  CTRL-198's cuts are not in it. Paired with CTRL-196 arm A of the same seed at 15 000 it. The parent on TEST:

  | column | s1 | s2 | s3 | mean |
  |---|---|---|---|---|
  | hold: succ % | 100.00 | 100.00 | 100.00 | 100.00 |
  | hold: stable % | 100.00 | 100.00 | 100.00 | 100.00 |
  | hold: err / tilt / heading, deg | 0.520 / 0.290 / 0.377 | 0.603 / 0.427 / 0.340 | 0.603 / 0.429 / 0.329 | 0.575 / 0.382 / 0.349 |
  | hold: pos, m | 0.099 | 0.122 | 0.109 | 0.110 |
  | T = 15 s: succ % / RMSExyz m | 100.00 / 0.134 | 100.00 / 0.106 | 100.00 / 0.140 | 100.00 / 0.127 |
  | T = 15 s: tilt vs path / heading, deg | 1.48 / 0.52 | 0.87 / 0.48 | 1.34 / 0.47 | 1.23 / 0.49 |
  | T = 5.5 s: succ % / RMSExyz m | 100.00 / 0.145 | 100.00 / 0.104 | 100.00 / 0.108 | 100.00 / 0.119 |
  | T = 5.5 s: tilt vs path / heading, deg | 2.66 / 0.72 | 2.81 / 0.72 | 2.69 / 0.71 | 2.72 / 0.71 |
  | T = 3.5 s: succ % / RMSExyz m | 99.90 / 0.121 | 99.83 / 0.100 | 98.71 / 0.110 | 99.48 / 0.110 |
  | T = 3.5 s: tilt vs path / heading, deg | 3.78 / 1.78 | 3.75 / 1.92 | 4.27 / 1.90 | 3.94 / 1.87 |
  | RMSExy, m: T = 15 s | 0.129 | 0.101 | 0.139 | 0.123 |
  | RMSExy, m: T = 5.5 s | 0.139 | 0.099 | 0.105 | 0.114 |
  | RMSExy, m: T = 3.5 s | 0.105 | 0.089 | 0.103 | 0.099 |

- **Expected:** RMSExy at T = 15 and 5.5 s and hold pos better.
- **Guard:** succ at T = 3.5 s and stable holds not worse.
- **Read as (TEST, n = 3, 10 500 holds and 10 500 figure-8s per period):** the expected columns and the guard, seed by seed, then the whole row. No pass mark; Luiz rules. The hold's succ is already at its ceiling, so it can only show harm. Three seeds are few against the spread between seeds (35.1).
  Arms are chosen on these TEST drones, so the chosen one still needs the 35 new drones (38). No VAL read.
- **Checks done before the runs:** without the flag nothing moves: the set-up of five runs (cuts, wires, every setting) is identical to main's (f96c4b20b), and a 600 it training of the parent's recipe (s1) gives the same 13 186 cells and the same log as main's code (b15f76165).
  CTRL-198's `tilt_heading` set-up is identical to main's too (s1 to s3). CTRL-196's saved cuts and wires equal the set-up's on s1 to s3. The two second rows equal their input at every flown step. A 200 it trial of the arm trains, and both TEST readers fly its memory (one drone from
  outside the TEST set, numbers discarded).
- **Files:** `finer_cuts.py`; `experiments/controller/ctrl208_position_{a,b}.toml`; launcher `scripts/ctrl208_position.sh {a,b}` (a = s1, s3; b = s2; TEST reads and attitude columns after each 15 000 it memory); log tags C208A / C208B; runs `ctrl208r3bq_s1` to `s3`; memories
  `logs/controller/ctrl208/data/position/`, reads `logs/controller/ctrl208/data/test/`; the shares and the ruler `logs/controller/ctrl208/diag/`; stop file `logs/controller/ctrl208/stop`.

### 43.1 The height-error input: a possible later arm, not part of this one (needs its own story and Luiz's word)

- **The finding:** the ten cuts of the height-error input reach +-8 to 11 m, because they were taken from an untrained drone that falls; a flight more than 1 m off is lost, so on the hold only one or two of them are ever crossed. On the majority-fill check, replacing them by +-0.010, 0.0278, 0.0775, 0.2156 and 0.600 m
  raises the thrust match from 0.486 to 0.690 on the fast figure-8 and from 0.092 to 0.447 on the hold, on 9 of 9 seeds both times. Roll, pitch and heading do not move, and no wire has to.
- **The same caution applies:** the input carries the classical height law's integral, and the ruler is again MPCOF's command, which uses such an integral too.
- **Why it is not flown here:** height is not where the parent is weak. Its height error on the figure-8 is already smaller than MPCOF's (T = 15 s: 0.036 / 0.031 / 0.019 against 0.048 m; T = 5.5 s: 0.044 / 0.032 / 0.024 against 0.080 m). The code for it was taken out again; commit 335563e10 has it.
- **Sideways speed:** its cuts are as coarse (77 to 80 % of the hold's decisions in one gap), but the speed-error inputs already have fine cuts near zero, and more cuts add nothing consistent on the same check.

## 44. A reward for the last centimetres (CTRL-209, R3-B, s1 to s3; added 28/12/2026 22:15 EST, before any of its runs; Luiz: build and runs approved, 28/12)

- **Why:** R3-B flies 0.10 to 0.15 m from the path on TEST, the tuned PID 0.017 to 0.042 m. The training reward hardly sees the difference: its position term is 5 e^(-d), so 0.1 m off still earns 90 % of it.
- **The change, one:** `--near-weight 1 --near-half-m 0.08`, a term of the training reward only: 5 e^(-d) x 1 x 2^(-d / 0.08 m), d = the true 3-D distance to the path. On the path it pays 5 per decision, at 0.08 m half of that (times e^(-d)). It is never
  negative and never above 5, so no crash can earn more than flying on.
- **Why half pay at 0.08 m, chosen before any run.** A term of this shape pulls hardest at the distance d when its half point is d x ln 2. The parent's 3-D error on TEST, mean of three seeds, is 0.110 m (hold), 0.127 (T = 15 s), 0.119 (5.5 s) and
  0.110 (3.5 s), about 0.117 m, which gives 0.081 m. There it pays 1.6 of its 5 today; at the tuned PID's error it would pay 3.3 to 4.2. A half point of 0.05 m would pay R3-B 0.9 and pull less where it flies now; 0.10 m pulls almost the same there and less near the path.
- **Why weight 1:** the same size as the position term. All the parent's terms that hang on the distance together change by about 27 per metre at R3-B's error; the new term adds 15 to 17 there, and 41 at the PID's best error, where the others give about 30. So near the
  path the pull becomes 1.6 to 2.4 times as strong, and beyond 0.5 m it is unchanged (the term pays under 0.05).
- **How it meets the other terms:** up, spin, heading and calm are all multiplied by the position term e^(-d), and so is this one. None of them is changed or replaced. The best a decision can earn rises from 32 to 37, so each other term is a
  smaller share of the whole (heading 15 of 37 instead of 15 of 32). The likely price is calm: getting closer needs more tilt changes, and the calm term (up to 5) now stands against up to 5 for being close.
- **Nothing else moves:** the flags are the parent's. The scorers' reward column, the learning curve and patience stay SimpleFlight's return, without this term. No new input, no teacher, no observer (the training reward already uses the true distance).
- **Parent: CTRL-196 arm A**, same seeds, 15 000 it; its TEST numbers per seed are in section 42's first table. The distances again, s1 / s2 / s3, m: hold pos (succ) 0.099 / 0.122 / 0.109; RMSExyz 0.134 / 0.106 / 0.140 (T = 15 s), 0.146 / 0.104 / 0.108 (5.5 s),
  0.121 / 0.100 / 0.110 (3.5 s).
- **Expected:** hold pos and RMSExyz smaller, most at T = 15 s and on the hold; tilt vs path and hold err the same or slightly worse; succ the same.
- **Read as (TEST, n = 3, 15 000 it, 35 drones x 100 flights):** hold pos and RMSExyz seed by seed, with succ at T = 3.5 s and failed holds as the guard, then the whole row. No pass mark; Luiz rules. No VAL read.
- **Limits, said before the runs:**
  - The reward may not be what holds it back. 34.2 found that on the figure-8 the reward already pays MPCOF more, and R3-B does not reach what it is already paid for; CTRL-194 changed only the reward and was not adopted.
  - The inputs may stop it first: on s1 the position input has no cut between -0.13 and 0.20 m sideways, nor between -0.25 and 0.08 m along the path. The tilt-error input, which carries the position too, has cuts up to 0.0079 rad, about 0.08 m, and then
    none before 0.31 rad. So below about 0.08 m the memory can hardly tell distances apart. If this arm does not get closer, finer position cuts are the next thing to try.
  - The position sensor and the estimator have their own error; a term on the true distance cannot remove it. One setting is flown, three seeds; no sweep.
- **Checks done before the runs:** without the flags a 200 it training of CTRL-196's recipe gives the same memory cell for cell and the same log as the parent's wheel; weight 0 gives the same memory in both memory modes. Tests: hand values, bounds, a non-finite
  distance pays nothing, the scorers' episode pays SimpleFlight's reward to the bit. A 200 it trial trains and both TEST readers load its memory (nothing of TEST was flown).
- **Files:** `controller/near_term.rs`, `controller/sf_reward.rs` (`near_reward`); `experiments/controller/ctrl209_near_{a,b}.toml`; launcher `scripts/ctrl209_near.sh {a,b}` (a = s1, s3; b = s2); log tags C209A / C209B; runs `ctrl209r3bc_s1` to `s3`;
  memories `logs/controller/ctrl209/data/near/`, reads `logs/controller/ctrl209/data/test/`; stop file `logs/controller/ctrl209/stop`. Trainings on wheel `wnn7/site207_209` (ABI 118), reads on `wnn7/site118_path`.

## 45. Training starts tilted up to 60 deg (CTRL-211, R3-B, s1 to s3; added 29/12/2026 11:09 EST, before any of its runs; Luiz: to be built, 29/12)

- **Why:** the base does not recover from a strong tilt it never started from. Today every training flight starts with roll and pitch each drawn evenly within +-30 deg, so at most 41.4 deg of tilt in all. CTRL-202's hard start draws each within +-60 deg (up to 75 deg in all) and adds body rates up to +-8 rad/s.
  CTRL-202 flew 20 such flights; the same draw was now flown 1000 times (10 s hold, no TEST drone; the first 20 flights are CTRL-202's own). Flights that stay within 1 m, %, by the tilt at the start:

  | controller | all | below 30 deg (198) | 30 to 42 (183) | 42 to 50 (177) | 50 to 60 (263) | above 60 (179) | CTRL-202's 20 |
  |---|---|---|---|---|---|---|---|
  | the parent s1 | 77.6 | 98.5 | 97.3 | 88.7 | 67.7 | 38.0 | 95 |
  | the parent s2 | 67.6 | 99.0 | 97.3 | 83.1 | 47.1 | 17.3 | 85 |
  | the parent s3 | 73.0 | 99.0 | 98.9 | 84.7 | 55.1 | 32.4 | 90 |
  | MPCOF tuned, true state | 99.3 | 100.0 | 100.0 | 100.0 | 99.2 | 97.2 | |
  | MPCOF tuned, estimator-fed | 98.4 | 100.0 | 100.0 | 100.0 | 97.7 | 94.4 | |

  The parent holds 97 to 99 % up to the edge of its own training starts and falls off beyond it. MPCOF shows that nearly all of these flights can be saved. From the normal start (+-5 deg) all of them keep 1000 of 1000.
- **The change, one:** `--start-tilt-deg 60 --start-tilt-every 4`: one training iteration in four draws roll and pitch each within +-60 deg; the other three stay as they are. Body rates, yaw, position, height, speed, reward and drones are drawn as before. No new input, no teacher, no observer, no new wheel, no edit in the pinned `wnn.control` tree.
- **Why one in four:** in a tilted iteration 75 % of the starts are beyond 30 deg on at least one axis, so 19 % of all training flights are new and 81 % are like today's. On average 96 normal starts per iteration remain; CTRL-187 had 32.
- **Why whole iterations:** each iteration's credit is divided by the spread of its own returns. Mixed into one iteration, the lost tilted flights would raise that spread and shrink the credit of the normal flights.
- **What else moves:** the learning curve and the patience rule still judge normal starts only, so the stop point means what it meant.
- **Evidence against it, said before the runs:**
  - Normal flight gets a quarter fewer iterations, and 36.1 found that cells already get too little evidence. 128 starts were adopted for exactly that.
  - Tilted flights end early and visit cells normal flight hardly uses, so the memory can grow with little evidence per cell.
  - The +-8 rad/s spin of the hard start is not trained. In the training simulator (private seeds, 600 flights of 5 s) the parent keeps 91.5 / 83.8 / 90.8 % at +-60 deg with today's body rates and 80.8 / 75.3 / 79.3 % with +-8 rad/s: tilt does most of the harm, spin adds 8 to 12 points.
- **Recipe and parent:** CTRL-196's arm A (R3-B, both hints, 128 start positions, 5 s training episodes, mass +-38 %, calm against the path, heading weight 3, patience 6, cap 25 000 it, `--compare-at 15000`), wheel `wnn7/site118_path`, `wnn.control` as pinned.
  Paired with CTRL-196 arm A of the same seed at 15 000 it; its TEST numbers per seed are in section 43's last table.
- **Expected:** more of the 1000 hard starts kept than the parent of the same seed, above all beyond 42 deg.
- **Guard:** the standard TEST row not worse: hold succ, stable holds and hold position, succ at T = 3.5 s, tilt vs path and heading.
- **Read as:** two reads per seed. (1) TEST as always (n = 3, 10 500 holds and 10 500 figure-8s per period). (2) The 1000 hard and 1000 normal starts, the same flights for the arm and its parent, on a drone that is not a TEST drone. The launcher flies the parent again and refuses the read if its flights differ from
  CTRL-202's stored ones. 20 flights are too few: the parent has 1 to 3 to gain there. The classical rows get the same 1000 starts. No pass mark; Luiz rules. Three seeds are few against the spread between seeds (35.1). Arms are chosen on these TEST drones, so the chosen one still needs the 35 new drones (38). No VAL read.
- **Checks done before the runs:** without the flags nothing moves: the set-up of 11 runs is identical to main's (d0ce183e2), and 200 it trainings of the CTRL-196 (s1), 207 (s3), 208 (s1) and 209 (s2) recipes give the same cells, wires, cuts, curve and log as main's code; the saved settings only gain the two new entries, empty.
  A 200 it trial of the arm flies 50 tilted iterations, and both TEST readers fly its memory (one drone from outside the TEST set, numbers discarded). The extended start flights repeat CTRL-202's stored ones for the parent s1, both starts.
- **Files:** `heading_reward_config.py`, `heading_reward_trainer.py`, `rw_train.py`; `mcu/ctrl202/` (`start_flights.rs`, `record_ticks.py`, `fly_ticks.py`, `starts_table.py`); `experiments/controller/ctrl211_tilted_{a,b}.toml`; launcher `scripts/ctrl211_tilted.sh {a,b}` (a = s1, s3; b = s2, then the classical rows' starts);
  log tags C211A / C211B; runs `ctrl211r3bu_s1` to `s3`; memories `logs/controller/ctrl211/data/tilted/`, reads `logs/controller/ctrl211/data/test/`, starts `logs/controller/ctrl211/data/starts/`; the flights of the table above `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/ctrl211/`; stop file `logs/controller/ctrl211/stop`.

## 46. Finer cuts on the height-error input, alone and with the sideways ones (CTRL-212, R3-B, s1 to s3 each; added 29/12/2026 11:09 EST, before any of its runs; Luiz: A and A+B to be built, 29/12)

- **Why:** 43.1. The ten cuts of the height-error input reach +-8 to 11 m, because they were taken from an untrained drone that falls. A flight more than 1 m off is lost, so on the hold only one or two of them are ever crossed.
- **The change, one per arm:**
  - **A, `--finer-cuts height`:** the ten cuts of the height-error input are replaced by +-0.010, 0.0278, 0.0775, 0.2156 and 0.600 m, the same for every seed. No wire moves, no row is added.
  - **A+B, `--finer-cuts position_height`:** A's cuts and CTRL-208's ten more cuts on each sideways position-error input (section 43). The wires are exactly CTRL-208's; the rows go from 37 to 39.
  - B alone is CTRL-208, already flying, not repeated. With the parent that makes the four corners: neither, A, B, both.
- **What it displaces:** in A only the old height cuts, so the new ones cannot tell 0.6 m from 5 m; the old ones could. The thrust neurons read this input with 2.8 of their 24 wires, the others with 0.05 to 0.2. In A+B, besides, what CTRL-208 displaces (43).
- **What the check says** (39's: the same neurons filled by majority vote of what MPCOF asked, judged on held-out flights, mean of nine seeds; MPCOF is only the ruler, never a training target; training simulator, no VAL or TEST drone):

  | cuts | thrust match, fig-8 3.5 s / hold | cells visited, fig-8 / hold |
  |---|---|---|
  | the parent | 0.486 / 0.092 | 225 000 / 34 400 |
  | A | 0.690 / 0.447 | 256 000 / 38 700 |
  | height and sideways together (nearest set measured: height 0.020 to 0.600 m) | 0.685 / 0.429 | 296 100 / 45 900 |

  Roll, pitch and heading do not gain. The input carries the classical height law's integral, and so does MPCOF's command, so the ruler flatters this input.
- **Evidence against it, said before the runs:**
  - Height is not where the parent is weak: its height error on the figure-8 is already smaller than MPCOF's (43.1). A better match to MPCOF's thrust need not show on TEST.
  - The cells visited grow by 14 % and 12 % in A, by 32 % and 33 % in A+B, and 36.1 found that cells already get too little evidence.
  - CTRL-198 and CTRL-200, the two arms with more cuts read so far, both lost holds (39.1, 40.1). Those were cuts on tilt and heading.
- **Recipe and parent:** CTRL-196's arm A, as in section 45, same wheel, `wnn.control` as pinned. Paired with CTRL-196 arm A of the same seed at 15 000 it (section 43's last table); A+B also with CTRL-208 and with A of the same seed.
- **Expected:** A: hold position and RMSExyz a little better through the height part, the sideways part (RMSExy), tilt and heading unchanged. A+B: that, and what section 43 expects of the sideways cuts, RMSExy at T = 15 and 5.5 s and hold position better.
- **Guard:** succ at T = 3.5 s, hold succ and stable holds not worse.
- **Read as (TEST, n = 3, 10 500 holds and 10 500 figure-8s per period):** the expected columns and the guard, seed by seed, then the whole row, the four corners side by side. No pass mark; Luiz rules. The hold's succ is at its ceiling, so it can only show harm. Three seeds are few against the spread between seeds (35.1);
  they will not show whether the two sets of cuts help or hinder each other unless the effect is large. Arms are chosen on these TEST drones, so the chosen one still needs the 35 new drones (38). No VAL read.
- **Checks done before the runs:** `position` and `tilt_heading` give the set-up they gave on main, s1 to s3 (section 45's comparison). In A every wire equals the parent's; in A+B every wire equals CTRL-208's. CTRL-196's saved cuts and wires equal the set-up's on s1 to s3. A 200 it trial of each arm trains, and both TEST
  readers fly its memory (one drone from outside the TEST set, numbers discarded).
- **Files:** `finer_cuts.py`; `experiments/controller/ctrl212_{height,both}_{a,b}.toml`; launcher `scripts/ctrl212_cuts.sh {a,b}` (a = s1, s3; b = s2; A first, then A+B; TEST reads and attitude columns after each 15 000 it memory); log tags C212HA / C212HB (A), C212PA / C212PB (A+B); runs `ctrl212r3bz_s1` to `s3` (A),
  `ctrl212r3bqz_s1` to `s3` (A+B); memories `logs/controller/ctrl212/data/height/` and `data/both/`, reads `logs/controller/ctrl212/data/test/`; stop file `logs/controller/ctrl212/stop`.

## 47. The finer tilt and heading cuts on the new base (CTRL-216, R3-B, s1 to s3; added 29/12/2026 11:01 EST, before any of its runs; Luiz: yes, 29/12)

- **Why:** CTRL-198 (39.1) flies steadier than its parent CTRL-190 on 3 of 3 seeds, but it lost holds and was not adopted (41.1). CTRL-198 and CTRL-200 both trained on 10 s flights; the base, CTRL-196 arm A, trains on 5 s flights. Its cuts on that base have never flown.
  Mean of s1 to s3 on TEST:

  | | hold succ % | hold pos m | tilt vs path deg, T = 15 / 5.5 / 3.5 s | heading deg, T = 15 / 5.5 / 3.5 s |
  |---|---|---|---|---|
  | CTRL-190: 10 s flights, 32 starts | 100.00 | 0.124 | 1.15 / 2.72 / 4.11 | 0.51 / 0.83 / 2.39 |
  | CTRL-198: the same and the cuts | 99.86 | 0.153 | 0.69 / 1.73 / 3.89 | 0.42 / 0.55 / 1.65 |
  | CTRL-200: the same, the cuts and 128 starts | 99.74 | 0.283 | 1.46 / 2.55 / 4.73 | 0.39 / 0.67 / 1.61 |
  | CTRL-196 arm A, the parent: 5 s flights, 128 starts | 100.00 | 0.110 | 1.23 / 2.72 / 3.93 | 0.49 / 0.72 / 1.87 |

- **The change, one against CTRL-196 arm A:** `--finer-cuts tilt_heading`, section 39's ten more cuts on each of the roll, pitch and heading error inputs, the same numbers for every seed (0.77 to 6.71 deg and 0.44 to 4.13 deg on each side). No new code, no new input, no teacher, no observer.
- **What else moves:** as in section 39. 256 neurons and 24 address bits stay, so a new bit comes in only in place of an old one. Wires replaced per neuron, of 24, s1 / s2 / s3: thrust 0.33 / 0.42 / 0.48, roll 1.75 / 2.08 / 1.70, pitch 1.67 / 1.66 / 1.73, heading 5.39 / 5.06 / 5.17. Every old cut stays.
- **Evidence against it, said before the runs:**
  - **CTRL-200** has the same cuts and the same 128 starts, on 10 s flights. Against CTRL-198 it was worse on 3 of 3 seeds in hold position, path error and tilt vs path at every period (40.1), and against the base its hold position is 0.283 against 0.110 m.
    Only the length of the training flights separates it from this arm. If that length is not the cause, this arm will look like CTRL-200.
  - **Both flown arms with these cuts lost holds on every seed** (15 and 27 of 10 500 left the 1 m), their parents none. Finer cuts split the same flights over more cells (39: 24 % more on the hold), and 36.1 found that cells already get too little evidence.
- **Recipe and parent:** CTRL-196's arm A (R3-B, both hints, 128 start positions, 5 s training episodes, mass +-38 %, calm against the path, heading weight 3, patience 6, cap 25 000 it, `--compare-at 15000`), wheel `wnn7/site118_path`, `wnn.control` as pinned.
  Paired with CTRL-196 arm A of the same seed at 15 000 it; its TEST numbers per seed are in section 43's last table.
- **Expected:** tilt vs path and heading better than the parent at every figure-8 period.
- **Guard:** hold succ, stable holds and hold position not worse.
- **Read as (TEST, n = 3, 10 500 holds and 10 500 figure-8s per period):** the expected columns and the guard, seed by seed, then the whole row. Against CTRL-200 of the same seed it also says what the 10 s flights did to these cuts. No pass mark; Luiz rules. The parent's hold succ
  is at its ceiling, so it can only show harm. Three seeds are few against the spread between seeds (35.1). Arms are chosen on these TEST drones, so the chosen one still needs the 35 new drones (38). No VAL read.
- **Checks done before the runs:** CTRL-196's saved cuts and wires equal the set-up's on s1 to s3. A 200 it trial of the arm trains, and both TEST readers fly its memory (one drone from outside the TEST set, numbers discarded). The cuts' own checks are section 39's.
- **Files:** `finer_cuts.py` (unchanged); `experiments/controller/ctrl216_cuts_{a,b}.toml`; launcher `scripts/ctrl216_cuts.sh {a,b}` (a = s1, s3; b = s2; TEST reads and attitude columns after each 15 000 it memory); log tags C216A / C216B; runs `ctrl216r3bf_s1` to `s3`;
  memories `logs/controller/ctrl216/data/cuts/`, reads `logs/controller/ctrl216/data/test/`; stop file `logs/controller/ctrl216/stop`.

## 48. The nominal hover command, and no input for its error (CTRL-218, R3-B, s1 to s3; added 29/12/2026, before any of its runs; Luiz: a new base candidate, 29/12)

- **Why:** the parent starts every flight, and measures every thrust command, from an assumed hover command that is wrong by a random amount of up to +-10 % (-19 to +21 % of thrust), and its input `coll_cmd` tells it that command. No real drone knows this error,
  the other controllers never carry it, and mass (+-38 %) and motor wear already cover the thrust errors measured on real drones (`docs/ctrl215_thrust_error_realism.md`).
- **The change, `--hover-command nominal`, two parts of one thing:**
  - **The input goes.** The rows go from 37 to 36; the row's ten cuts go with it. Every other cut stays: the ladder is the parent's own, not fitted again.
  - **The error goes, in training and in the TEST reads.** Every flight assumes the hover command of the nominal mass. Mass +-38 %, wear and everything else stay, and the controller is told none of them.
- **The same training flights as the parent:** the simulator draws the error before the path and the weather, and at exactly 0 it would skip that number and draw other ones. The error is therefore 1e-30, which leaves the hover command the nominal one to the last bit.
- **The wires that read the input** are drawn again by the set-up's own rule for an input no neuron may read (the one it uses for the three constant target rows): evenly from the bits of the neuron's own axis that it does not hold yet. 256 neurons and 24 address bits stay, no bit is left on a constant, and
  no other wire moves. Wires moved per neuron, of 24 (in brackets the bank's total, of 1 536):

  | bank | s1 | s2 | s3 |
  |---|---|---|---|
  | thrust | 2.83 (181) | 2.64 (169) | 2.70 (173) |
  | roll | 0.33 (21) | 0.25 (16) | 0.23 (15) |
  | pitch | 0.22 (14) | 0.17 (11) | 0.20 (13) |
  | heading | 0.17 (11) | 0.16 (10) | 0.16 (10) |

  96.3 to 96.6 % of all wires stay. The thrust neurons' go to the vertical acceleration, the height error, the vertical speed and its wide twin, and the two planned path accelerations, 0.3 to 0.6 wires per neuron each.
- **What else moves:** the thrust neurons see their other inputs 13 % more finely. Flights that differed only in the told command now share their cells, so a cell can get more evidence, which 36.1 found short.
- **No other path gives R3-B the error or the true mass** (read in the code): the hover command is computed from the nominal mass (`--anchor-mass nominal`); the height hint's integral uses the measured height and the nominal mass; the lean hint uses the measured position and speed, the planned path and g;
  the heading input has no hint in it; the set-up has no previous-command and no motor-command input. The training reward reads the true position, attitude and rates, never the mass or the command's error, and is not there in flight.
- **The inputs that remain** (36 rows; "wide twin" = the same value with its own outer cuts):

  | input | from | can a real drone compute it? |
  |---|---|---|
  | body rates x, y, z; wide twins of x, y | gyro | yes |
  | acceleration x, y, z; wide twins of x, y | accelerometer | yes |
  | target roll, pitch, heading | constant 0, no neuron reads them | yes |
  | roll and pitch error, their integrals; wide twins of all four | attitude filter (gyro, accelerometer) against the lean hint | yes; see the start below |
  | heading error and its integral | the same filter's heading | yes, if the start heading is known; see below |
  | height error with the hint's integral | mocap height | yes |
  | vertical speed; wide twin | mocap | yes |
  | position error x, y; speed x, y | mocap | yes |
  | predicted tilt error of the filter, roll and pitch | mocap speed, the filter's own attitude and gains, g | yes |
  | speed error x, y | mocap speed and the planned path | yes |
  | planned path acceleration x, y, 0.15 s ahead | the planned path | yes |

- **One thing a real drone does not have exactly, found and NOT changed:** at the start of each flight the attitude filter, and with it the heading, is set to the TRUE attitude. After that it runs on the sensors alone. A real drone gets the tilt from its filter at rest on the ground and the heading from the mocap or by calling the
  take-off heading zero, each with an error. The classical rows start the same way, so no row gains on another.
- **Evidence against it, said before the runs:**
  - **The error may have been useful practice.** Without it the hover thrust in training is less often far off (in the standard drones' draw the spread falls from 19.7 to 15.7 %, `ctrl215_thrust_error_realism.md` section 3), and nothing replaces it. Hold err and tilt of the parent are a little worse without the error on 3 of 3 seeds.
  - **CTRL-210 leaves little to gain on TEST:** taking the error away from the trained parent moved no column by more than 0.006 m or 0.05 deg on the mean. The reason for this arm is an honest input list, not a better number.
  - **11 to 12 % of the thrust neurons' wires read something else**, so the memory differs from the parent's from the first iteration: seed noise alone will move the columns.
- **Recipe and parent:** CTRL-196's arm A (R3-B, both hints, 128 start positions, 5 s training episodes, mass +-38 %, calm against the path, heading weight 3, patience 6, cap 25 000 it, `--compare-at 15000`), wheel `wnn7/site118_path`, `wnn.control` as pinned.
  Paired with CTRL-196 arm A of the same seed at 15 000 it, **read without the error too** (CTRL-210's reads, already done). The parent on TEST without the error:

  | column | s1 | s2 | s3 | mean |
  |---|---|---|---|---|
  | hold: succ % / stable % | 100.00 / 100.00 | 100.00 / 100.00 | 100.00 / 100.00 | 100.00 / 100.00 |
  | hold: err / tilt / heading, deg | 0.524 / 0.299 / 0.374 | 0.611 / 0.437 / 0.338 | 0.618 / 0.445 / 0.331 | 0.584 / 0.394 / 0.348 |
  | hold: pos, m | 0.100 | 0.124 | 0.111 | 0.112 |
  | T = 15 s: succ % / RMSExyz / RMSExy, m | 100.00 / 0.139 / 0.135 | 100.00 / 0.110 / 0.104 | 100.00 / 0.140 / 0.139 | 100.00 / 0.130 / 0.126 |
  | T = 15 s: tilt vs path / heading, deg | 1.51 / 0.53 | 0.86 / 0.48 | 1.38 / 0.48 | 1.25 / 0.50 |
  | T = 5.5 s: succ % / RMSExyz / RMSExy, m | 100.00 / 0.156 / 0.150 | 100.00 / 0.110 / 0.105 | 100.00 / 0.108 / 0.106 | 100.00 / 0.125 / 0.120 |
  | T = 5.5 s: tilt vs path / heading, deg | 2.74 / 0.72 | 2.82 / 0.71 | 2.74 / 0.72 | 2.77 / 0.72 |
  | T = 3.5 s: succ % / RMSExyz / RMSExy, m | 99.91 / 0.123 / 0.108 | 99.91 / 0.100 / 0.088 | 98.71 / 0.109 / 0.103 | 99.51 / 0.111 / 0.100 |
  | T = 3.5 s: tilt vs path / heading, deg | 3.86 / 1.78 | 3.60 / 1.88 | 4.29 / 1.86 | 3.91 / 1.84 |
- **Expected:** level with the parent: every column inside the spread of its three seeds. If anything moves, height and hold position.
- **Guard:** succ at T = 3.5 s, hold succ and stable holds not worse.
- **Read as (TEST without the hover thrust error, n = 3, 10 500 holds and 10 500 figure-8s per period):** the guard, seed by seed, then the whole row, against the parent's table above. No pass mark; Luiz rules. Level is enough for a new base, because this one has no input a real drone could not have. The hold's succ is at its ceiling, so it can only show harm.
  Three seeds are few against the spread between seeds (35.1), so "level" cannot be proven, only not contradicted. Arms are chosen on these TEST drones, so the chosen one still needs the 35 new drones (38). No VAL read.
- **Checks done before the runs:** without the flag nothing moves: the set-up of nine runs (parent, all four finer-cuts modes, no hints, hold only, R3-Q; cuts, wires, every setting) is identical to main's (47e06a6d3), and 200 it trainings of the parent's recipe (s1, s3) give the same cells, wires,
  cuts, curve and log as main's code; the saved settings only gain the new entry. With it: the path of every flight is the parent's (and is another one at exactly 0), the hover command is one constant, every remaining input reads the values it reads with the row present. A 200 it trial of the arm trains; reader and
  attitude columns run on its memory (one drone from outside the TEST set, numbers discarded). The launcher's order of steps was run with stand-in programs.
- **Files:** `nominal_hover.py`, `run_setup.py`, `heading_reward_config.py`, `rw_train.py`; the reader `mismatch/no_thrust_error_memory.py` (CTRL-210's read for a memory given by its file); `experiments/controller/ctrl218_nominal_hover_{a,b}.toml`; launcher `scripts/ctrl218_nominal_hover.sh {a,b}`
  (a = s1, s3; b = s2; TEST reads and attitude columns after each 15 000 it memory); log tags C218A / C218B; runs `ctrl218r3bo_s1` to `s3`; memories `logs/controller/ctrl218/data/nominal/`, reads `logs/controller/ctrl218/data/test/` (`..._15k__noerr+pos-mocap__10s`, `..._15k__track_noerr+pos-mocap_fig8_T..`);
  stop file `logs/controller/ctrl218/stop`.

## 49. DRAFT, not ready to fly: CTRL-208, 209, 211, 212 and 216 on the next R3-B base (added 29/12/2026, before any of these runs; Luiz, 29/12: they wait for CTRL-219's flight conditions)

- **What is decided:** sections 43 to 47 ask the same five questions again, with the same changes, on a new R3-B base trained on CTRL-219's flight conditions. The same conditions hold in training and on TEST. Each run is paired with that base at the same seed and 15 000 it, not with CTRL-196 and not with CTRL-218.
  The launchers of sections 43 to 47 were stopped before their remaining runs. What they had flown or were flying on the old base (s2 of CTRL-208, 209 and 216) stays stored under its own names and is not mixed with the new runs.
- **The arms, one change each against the new base, in flight order:**

  | story | the change | flags | why | expected | guard |
  |---|---|---|---|---|---|
  | CTRL-208 | ten more cuts on each sideways position-error input | `--finer-cuts position` | 43 | RMSExy at T = 15 and 5.5 s and hold pos better | succ at T = 3.5 s and stable holds not worse |
  | CTRL-216 | ten more cuts on each of the roll, pitch and heading error inputs | `--finer-cuts tilt_heading` | 47 | tilt vs path and heading better at every figure-8 period | hold succ, stable holds and hold pos not worse |
  | CTRL-212 A | the height-error input's ten cuts within 0.6 m | `--finer-cuts height` | 46 | hold pos and RMSExyz a little better through the height part | succ at T = 3.5 s, hold succ and stable holds not worse |
  | CTRL-212 A+B | those and CTRL-208's | `--finer-cuts position_height` | 46 | that, and what CTRL-208 expects | the same |
  | CTRL-211 | one iteration in four from starts tilted up to 60 deg | `--start-tilt-deg 60 --start-tilt-every 4` | 45 | more of the 1000 hard starts kept than the base of the same seed, above all beyond 42 deg | the standard TEST row not worse |
  | CTRL-209 | a reward term for the last centimetres | `--near-weight 1 --near-half-m 0.08` | 44 | hold pos and RMSExyz smaller, most at T = 15 s and on the hold | succ at T = 3.5 s and failed holds |

  CTRL-209 flies last: on the old base its s2 was no closer to the path and less steady.
- **An arm cannot differ from its base by accident:** no flag of the conditions is written in an arm. Its spec is made from the base's own spec file plus the flags above, under a name no earlier run has. A flag the base already has is refused.
- **Read as:** as in sections 43 to 47: the expected columns and the guard, seed by seed, then the whole row, s1 to s3. No pass mark; Luiz rules. No VAL read. Arms are chosen on these TEST drones, so the chosen one still needs the 35 new drones (38).
- **Still open, and needed before the first run:**
  - The settings in `experiments/controller/r3b_arms.toml`: the base's spec, the letters added to the names, the wheel, the TEST reader and the name it gives its files. While one is empty, the specs cannot be written and the launcher refuses to start.
  - The base's TEST numbers per seed, for the table each arm is read against.
  - Whether the numbers of sections 43 to 46 still suit the new conditions. The places of the finer cuts were chosen on recordings of the old ones, and the half point of 0.08 m from the old base's distance to the path. If the base's inputs differ, the wires each arm moves are counted again.
  - CTRL-209: a wheel with both its reward term (`wnn7/site207_209` has it) and the new conditions.
  - CTRL-211: whether its 1000 start flights also take the new conditions. If so, `mcu/ctrl202/` needs a change and a build of its own, and MPCOF's and the PIDs' start flights must be flown again. CTRL-202's stored flights, which the launcher compares with, would no longer apply.
  - A 200 it trial of each arm and of the TEST reader (one drone from outside the TEST set, numbers discarded), and the arms' rows in the tables.
- **Files:** `experiments/controller/r3b_arms.toml` (the settings and the arms); `write_arm_specs.py`, `arm_on_base.py`, `base_settings.py`; launcher `scripts/r3b_arms.sh STORY {a,b}` (a = s1, s3; b = s2; TEST reads and attitude columns after each 15 000 it memory); memories `logs/controller/ctrlSTORY/data/<run name>/`,
  reads `logs/controller/ctrlSTORY/data/test/`; stop file per story `logs/controller/ctrlSTORY/stop`.
