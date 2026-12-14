# CTRL-147 arm R2 — evidence-accumulating reward writes: pre-registration

**Status: FROZEN 12/12/2026 11:05 EST (Luiz: "R2 is a go"), including the four §9 departures.** Nothing below has been run on VAL or TEST. Written 12/12/2026
(training-algorithms specialist). Code: branch `ctrl147-r2` (from `wnn15-learn-plugs-a1` 5ba4afbd1), controller ABI 92 (renumbered to controller ABI 93 at the deploy-1212 merge: WNN-15 a2 holds 92).

Sources: `docs/ctrl147_teacher_free_wnn_design.md` (rulings D1–D8, the R gate FAIL),
`docs/ctrl147_r_failure_diagnosis.md` (per-cell SNR ≈ 0.024 per iteration; tally discarded every iteration; absolute
κ = 8; cap ranked by visits), `docs/wnn15_learning_rule_plugs_design.md` (the rule lives in `ram_core::learn`).

## 0. Arms and hypothesis

Two new arms, one per memory mode: **R2-Q** (QUAD_WEIGHTED + antagonist decode) and **R2-B** (BINARY, antagonist
forced). They are NOT a VAL re-tune of R: the hypothesis changes.

- **R's hypothesis (failed):** one iteration's reward tally carries enough per-cell evidence to commit.
- **R2's hypothesis:** the per-cell evidence is real but weak (SNR ≈ 0.024 per iteration, diagnosis §2); if it is
  **accumulated** across iterations, **centred** so that it has zero mean when a cell does not matter, and committed
  only when it is **significant against its own noise**, reward-only writes produce a controller that passes D4.

## 1. Fixed from arm R (unchanged)

Everything not listed in §2 is arm R as flown at ABI 91: rulings D1 (house inputs incl. `tilt_ref_err`), D2 (ladder =
calibration regime `self`, frozen), D3 (frozen base shape, sn = 0, output layer only; the SAME connections and ladder
as R's seed, `run_setup.py`), D5 (antithetic twin baseline, no critic), D6 (SimpleFlight code reward), D7, D8 (cap
1 % of the cells visited in the iteration), `--teacher none` (TeacherFreeGuard + TEACHER_NONE). Flights: 32 ICs × 2
coin twins × 5 s per iteration, γ = 0.99, advantage A = G − G(twin) normalised by the batch SD, vote weight
w = clamp(round(4·|A|/sd), 0, 8). Exploration: R2-Q ε-floor 0.05 constant; R2-B ε-flip 0.25 → 0.05 linear over the
declared budget. Selection: the FINAL memory at the declared budget (CTRL-110 rule), no checkpoint picking.

## 2. The rule (exact)

### 2.1 Evidence: centred eligibility

For a visit of output cell (j, addr) at decision t of episode e: sw = sign(A_t)·w_t, f = the fired bit, p = the cell's
fire probability under the exploration read of the FROZEN memory (`ExploreRead::fire_prob`: QUAD clamp(weight, ε,
1 − ε); BINARY 1 − ε on a TRUE cell, else ε). The cell's evidence from episode e is

    x_e = Σ_{visits in e} sw · (f − p)        (integer form: x_e = D·F − round(p·D)·W, D = 2^16,
                                               F = Σ sw·f, W = Σ sw; exact, |rounding| ≤ 2^-17 per vote)

**Why centring is mandatory (a change from R, stated up front).** R votes ±w toward (f XOR A<0), i.e. eligibility
(2f − 1), whose mean when the cell has no effect is (2p − 1)·sign(A) ≠ 0 for every p ≠ ½ (QUAD WEAK_TRUE p = 0.75;
BINARY p = 0.95 / 0.05). The twin that survives longer (A > 0) makes more visits, so the visit-weighted sum has a
non-zero mean. Per iteration R discarded it as noise; **accumulated, it becomes a deterministic drift** toward each
cell's current state (self-reinforcing saturation). Order of magnitude on R's data: the ≈ 3 % of visits that fall after
the shorter twin's loss all carry sign(A) = +1 with high w, giving a null drift of ≈ 0.5 × 0.03 × 8 ≈ 0.1 vote per
visit, several times the per-visit signal. The toy test `r2_iteration_thread_invariant_learns_and_null_units_do_not_drift`
reproduces it: on a survival-confounded toy, the null units' uncentred evidence sits at |z| > 6, the centred one at
|z| < 4 (in practice ≈ 0) and the null cells do not move. (f − p) is the A_R-P / REINFORCE score; arm R's ±w is its
special case p = ½.

### 2.2 Persistence: decay and reset

Per cell a ledger keeps S = Σ_e x_e, Q = Σ_e x_e², and n = the iterations that visited it, **summed across iterations
with no decay**. The accumulator (S, Q, n) is **reset to 0 only when a commit CHANGES the cell**.

- No decay: with SNR² ≈ 6e-4 per iteration, any decay with time constant τ caps the reachable z at ≈ 0.024·√τ; reaching
  z = 3 needs τ ≫ 15 000, i.e. no decay within the budget. Non-stationarity from other cells' commits is slow (§2.5:
  a few commits per iteration out of ~54 k visited cells).
- Reset on change: the cell's fire probability moved, so the old evidence was about a different cell; a second step
  (QUAD) or a flip back (BINARY) needs its own fresh evidence. A commit that leaves the cell unchanged (QUAD already
  at TRUE/FALSE, BINARY already at sign(S)) keeps the evidence.
- A cell withheld by the cap keeps its evidence and stays a commit candidate next iteration even if not revisited.

### 2.3 Noise estimate

The noise SD of S is estimated by **√Q, with Q the sum of squared PER-EPISODE evidence x_e** (not per visit: the visits
of one episode share sign(A) and are correlated). Justification: if the cell does not matter, then conditionally on
the advantages and the visit pattern each x_e has mean exactly 0 (centring) and the episodes are conditionally
independent, so Var(S) = E[Q]; z = S/√Q is the self-normalised sum (≈ N(0, 1) for many episodes).

### 2.4 Commit

A cell commits when **n ≥ 100 AND |S| ≥ 3·√Q** (z_commit = 3, min_iters = 100): QUAD one lattice step toward
sign(S) (`quad_step`); BINARY the overwrite to sign(S). κ is not used. The candidates of an iteration are the cells it
visited plus the cells the cap withheld in the previous iteration (any other cell has unchanged S, Q, n and value,
so it cannot newly pass).

Sequential-testing error, simulated (z = 3 checked every iteration from n = 100 on, 20 000 iterations, Gaussian
increments, 4 000 cells per row; `scripts/ctrl147_r2_boundary_sim.py`, seed 1):

| per-iteration SNR δ | crosses by 20 k | sign correct when it crosses | median crossing |
|---|---|---|---|
| 0 (null cell) | 6.8 % | 47 % (coin) | ~1 100 it |
| 0.012 | 24 % | 96 % | ~8 600 it |
| 0.024 (diagnosis) | 77 % | 99.4 % | ~9 000 it |
| 0.05 | 100 % | 99.9 % | ~2 700 it |

The floor n ≥ 100 removes the early lucky crossings (without it the null crossing rate is 9.2 % and the δ = 0.012
sign accuracy 92 %).

### 2.5 D8 cap ranked by |z|

At most floor(0.01 × cells visited this iteration) changes. When the cap binds, the largest **z² = S²/Q** win (not
the largest |S|, which under noise grows like √visits and ranks by visit count), ties by (neuron, address) ascending.
Expected commits are a few per iteration (each cell crosses at most ~once per budget), far below the cap (~540), so
the cap is a safety net, not the selector.

### 2.6 Determinism

Integer evidence (S i64, Q u128), counter-RNG seeds, one commit plan that is a pure function of the ledger: the
thread count and the episode order cannot move the result (unit tests at 1 vs 4 threads, both modes).

## 3. Budget

**Declared budget: 20 000 iterations for both arms, and it IS the VAL gate budget** (there is no short R2 gate: at
300 iterations E[z] ≈ 0.024·√300 ≈ 0.4, so a 300-iteration gate would test nothing). Arithmetic: E[z] = 0.024·√n
reaches 3 at n ≈ 15 600 and 3.4 at 20 000; the simulation gives 77 % of δ = 0.024 cells committed by 20 000 with 99 %
correct signs. Greedy learning curve every 100 iterations (32 fixed TRAIN draws, CRN), the split-half diagnostic every
100 iterations and at the last. Wall time: §8.

## 4. Built-in diagnostic: split-half sign agreement

Each cell's evidence is also kept per **pair half** (even pairs / odd pairs: disjoint, independent episodes; both
twins of a pair in the same half), never reset. Every 100 iterations, over every cell in the ledger:

- a cell is **selected on half h** when that half's |z_h| = |S_h|/√Q_h ≥ 2, and **tested on the other half h'**
  (both directions; a cell can give two tests);
- **agreement** = fraction of tests whose held-out S_h' has the sign of S_h (held-out S = 0 not counted);
- **held-out z** = Σ sign(S_h)·S_h' / √(Σ Q_h') — the held-out evidence in SD units, ≈ N(0, 1) with mean exactly 0 if
  there is no per-cell signal.

Selecting on one half and reading the other keeps the read free of selection bias. The naive read ("agreement among
committed cells") is NOT used: cells selected on the total |S| agree by construction (~0.9 under the null).

**Learning signal present** ⇔ held-out z ≥ 3 **and** agreement ≥ 0.55. The z is the test (calibrated); the agreement is
the effect size (its null value can sit slightly off 0.5 when a held-out half has few, skewed terms). Expectation
under R's per-iteration regime (the diagnosis): ≈ 0.51. If the diagnosis's SNR holds, R2's agreement should climb past
0.7 by ~10 000 iterations. Reported at every diagnostic point; **the pre-registered read is the final one**.
Descriptive only (not a criterion): the per-bank E − I asymmetry of the final memory, computed from the artifact as in
the diagnosis §1.

| gate | signal | reading |
|---|---|---|
| PASS | present | R2 works; n = 3 |
| PASS | absent | pass without per-cell evidence: flagged as suspect, n = 3 still decides |
| FAIL | present | the evidence is real but too slow / too weak for the budget: result logged, no re-tune |
| FAIL | absent | the per-cell credit is too weak even accumulated: the fallback arm (§6) is the next design |

## 5. Gates (D4 on VAL), order, partitions

`val_gate.py`, unchanged criteria, ALL must hold: (a) VAL mean SF return > EMPTY + 3 SD (EMPTY on 5 IC replicates);
(b) VAL track-fail ≤ 50 %; (c) VAL stable ≥ 20 % (teacher-referenced, sanity floor only). 20 VAL units × the paired
base run's test episodes.

1. **R2-Q s1** at 20 000 iterations → gate. 2. **R2-B s1** → gate (sequential: one controller run at a time; IDS keeps
   priority; `nice -n 15`, 2 threads).
3. **n = 3 (s1–s3) only for an arm that passes**; s2, s3 at the same declared budget.
4. **TEST is not touched before the n = 3 read.** A FAIL is a result (logged on the story); z, min_iters, the budget,
   ε and the cap are frozen by this document and are not re-tuned on VAL.

## 6. Fallback (a SEPARATE future arm, not a contingency of R2)

**Bank-level node perturbation (working name R3):** one ±δ exploration coin per bank per decision instead of 256 cell
coins; the credit sign(A)·δ is routed to the bank's cells through the existing `antagonist_target` vote with label
= decode + δ·sign(A). 4 noise sources per decision instead of 256 ≈ 64× the per-cell SNR², and E/I move coherently by
construction. It needs its own design and prereg; it is not triggered automatically by any R2 outcome.

## 7. Implementation (behind flags; defaults OFF)

- `ram_core::learn` (new files only, plus two additive edits): `centered_eligibility.rs`, `episode_evidence.rs`,
  `iteration_evidence.rs`, `cell_evidence.rs`, `evidence_ledger.rs`, `evidence_commit.rs`, `evidence_params.rs`,
  `evidence_stats.rs`, `split_half_agreement.rs`, `evidence_write_rule.rs`, `twin_batch.rs` (R's twins + credit,
  now shared by R and R2), `evidence_tests.rs`; `explore_read.rs` gains `fire_prob`; `reward_write_rule.rs` calls
  `TwinBatch` (identity proven by the pins).
- Controller (ABI 91 → 92, additive): `reward_evidence.rs` (`reward_write_iteration_accumulate` + its core),
  `reward_evidence_ledger.rs` (`RewardEvidenceLedger` pyclass: one ledger per run), `reward_writes.rs`
  `with_reward_env` (R's checks shared), `ctrl147_r2_tests.rs`.
- Python: `RewardWriteConfig` arms `r2q` / `r2b` (`accumulate`, `z_commit` 3, `min_iters` 100, `diag_z` 2,
  `diag_every` 100, 20 000 iterations); `RewardWriteTrainer` holds the ledger; `rw_train.py` flags `--z-commit
  --min-iters --diag-z --diag-every` (unset = the arm's declared value); `val_gate.py` takes the R2 arms and
  defaults the budget per arm.
- Flag-off identity: WNN-15 a1 pins R-Q `0x6865f819df0df217`, R-B `0x34b75e86ef5ba0ad` (1 and 4 threads)
  bit-identical after the change.

## 8. Launch (only after Luiz's go)

From a tree with this branch and the ABI-92 controller wheel importable (`PYTHONPATH=<site>:<tree>/src`):

    nice -n 15 python -m wnn.control_bench.teacher_free.val_gate --arm r2q --seed 1 --threads 2 \
      > logs/controller/ctrl147/ctrl147r2q_s1__val_gate.log 2>&1
    nice -n 15 python -m wnn.control_bench.teacher_free.val_gate --arm r2b --seed 1 --threads 2 \
      > logs/controller/ctrl147/ctrl147r2b_s1__val_gate.log 2>&1

(the budget defaults to the arm's declared 20 000; the trained artifact goes to `logs/controller/ctrl147/data/
ctrl147r2{q,b}_s1.npz`, the verdict to `…__val_gate.json`.)

Wall time per gate (2 threads): the TRAIN-only smoke (R2-Q s1, 300 iterations, 21 s wall) ran at ≈ 0.05 s/it, so
training ≈ 17 min for 20 000 iterations at today's episode lengths (~72 decisions; longer if it learns to fly) plus
200 greedy curve points, plus ≈ 1–3 min of VAL scoring (R's took ~65 s with 100 % early losses): **≈ 20–30 min per
gate**, ≈ 1 h for both. Memory: the ledger held 752 k cells at iteration 300 (+~0.8 k/it, decelerating); expect a
few M cells (~100 B each) by 20 000, i.e. < 1 GB; peak RSS of the smoke was 2.3 GB. Smoke diagnostics (TRAIN, not a
result): ~3–8 commits per iteration once n ≥ 100, cap never bound, split-half agreement 0.50–0.51 through iteration 300
(held-out z 3.3 at 300, agreement below the 0.55 floor).

## 9. Deviations from the brief, flagged for Luiz

1. **Centred eligibility (§2.1)** was not in the brief. Without it accumulation is biased (drift toward each cell's
   current state), and the split-half diagnostic would read the bias as signal. Arm R's ±w vote is the p = ½ case.
2. **Per-episode noise estimate (§2.3)** instead of Σw² per visit: visits within an episode are correlated through
   sign(A), so Σw² underestimates the noise.
3. **min_iters = 100 floor (§2.4):** repeated testing at z = 3 from iteration 1 lets early lucky sums commit.
4. **Diagnostic = select on one half, test on the other (§4)**, plus the held-out z as the calibrated test: agreement
   among committed cells is selection-biased.
5. Declared budget 20 000 (the brief's floor was 15 000): at 15 000 the median signal cell has only just reached z = 3.
