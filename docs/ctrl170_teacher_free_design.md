# CTRL-170: can the RAM WNN controller learn with no teacher and no gradients? (design review)

Status: DESIGN REVIEW ONLY (20/12/2026, training-algorithms specialist). No code, wheel or run was changed or launched.
Plane: CTRL-170. Sibling: CTRL-169 (MuJoCo body path). Reviewer context: Kresse & Lampert 2026 (ICML), DWC trained by
SAC/PPO through surrogate gradients with float critics (`docs/papers/kresse2026_differentiable_weightless_controllers.md`);
Souza, França & Lima 2023 (ESANN), Regression-WiSARD Q-learning, 5 actions, sun tracking
(`docs/papers/souza2023_weightless_qlearning_sun_tracking.md`).

## 0. Short answer

**Yes, and we have already measured it once. The open question is how well it learns, not whether it can.** CTRL-147
(11-12/12/2026) trained the frozen base shape (sn = 0, 256 CTBR output neurons, 24 bits) from an EMPTY memory, using
SimpleFlight's code reward only, under `--teacher none`. `TeacherFreeGuard` blocks every Python teacher entry point, and
Rust panics on `TEACHER_NONE`. Measured on VAL, seed 1 only, TEST never touched:

```
arm (rule)                          budget        VAL sf_return  on-track (succ)  pos mean / median   err (teacher-ref)  verdict
----------------------------------+-------------+--------------+----------------+-------------------+------------------+---------------------
EMPTY memory (5 replicates)        -              810 +- 17      0 %              -                   -                  reference
R-Q / R-B  per-iteration tally     300 it         ~ EMPTY        0 %              -                   -                  FAIL (a)
R2-Q accumulated centred evidence  20 000 it      1621           1.6 %            2.75 / 2.65 m       36.6 deg           FAIL (b)(c)
R2L-Q same rule                    100 000 it     4131           65.2 %           0.55 / 0.38 m       27.0 deg           FAIL (c) only
R2L-B same rule, BINARY            100 000 it     3471           44.1 %           1.16 / 0.93 m       31.2 deg           FAIL (b)(c)
G-Q GA-Memory v2 on sf_return      400 gens       936            0 %              6.43 / 6.18 m       49.5 deg           FAIL (b)(c)
G-B GA-Memory v2 on sf_return      400 gens       1020           0 %              5.99 m              49.7 deg           FAIL (b)(c)
```
Sources: `logs/controller/ctrl147/data/ctrl147*_val_gate.yaml`, `ctrl147g{q,b}_s1__gate.log`, `docs/ctrl147_r2long_prereg.md`.

Three facts in this table matter for CTRL-170:

1. **R2L-Q failed only criterion (c), "stable ≥ 20 %".** `stable` is teacher-referenced: `err ≤ 5°` to `AttErrRef`, the
   classical position loop's tilt with yaw pinned to 0 (CTRL-110 ruling §2). A controller that never saw the teacher and
   does not regulate heading cannot pass it. SF-PPO, the no-teacher MLP, sits at about 36° err for the same reason.
   On the criteria the literature uses (crash and position, CTRL-110 §1), R2L-Q s1 kept 65 % of VAL episodes on track.
   That makes it a gradient-free, teacher-free RAM controller that partly flies, although it was never read at n = 3
   or on TEST. **Recommendation: no teacher-free gate should use (c) again. Report it labelled, but never gate on it.**
2. **The cost was large and the curve was flattening.** One R2L iteration is 64 episodes. At 100 k iterations and
   ~300-450 decisions per episode, that is about 2-3e9 decisions. SF-PPO uses 15 000 × 256 × 32 = 1.2e8 decisions, and
   Kresse's SAC uses 1e6 environment steps. The gain per 10 k iterations fell from +1080 to +88 return
   (R2L Amendment 1). The measured bottleneck is per-cell credit (`docs/ctrl147_r_failure_diagnosis.md` §2): one
   scalar twin advantage is shared by 256 independent coins × T decisions, which gives a per-cell SNR of about 0.024 per
   iteration.
3. **Blind search on memory contents overfits its own evaluation pool.** G-Q's best genome scored 2295 on its
   35-episode CRN search pool. Re-flown on fresh TRAIN draws, it scored 1168 (`diag gen 399` line). It was barely
   above EMPTY on VAL.

The teacher really is a ceiling for imitation here. On the same plant, the no-teacher SF-PPO is about 6× tighter in xy
than TWTM and MPCOF (`docs/ctrl_xyz_precision_gap_sfppo.md` §3: its loop is stiffer, not its alphabet different). That
gives a teacher-free learner real headroom, but only if it gets better credit assignment than R2.

## 1. What the current pipeline gives a teacher-free trainer (inventory)

| piece | where | teacher-free today? |
|---|---|---|
| `--teacher none`, `TEACHER_NONE` panic, `TeacherFreeGuard` (T1-T5) | `controller/teacher_guard.rs`, `wnn/control/teacher_free_guard.py` | yes |
| SimpleFlight code reward, one return rule shared by PPO env / CPU scorer / Metal scorer / trainer | `controller/sf_reward.rs` (3-way parity tests) | yes |
| Student-only flight loop with trace sink (addresses, fired bits, reward per decision) | `controller/reward_writes.rs` `StudentFlight` | yes |
| Stochastic read (QUAD pRAM coin with ε-floor; BINARY ε-flip) | `ram_core::learn::explore_read` | yes |
| Centred eligibility, persistent evidence ledger, z-commit, D8 cap ranked by z, split-half diagnostic, resume codec | `ram_core::learn::{centered_eligibility, evidence_*}`, `controller/reward_evidence*.rs` | yes |
| Self-flown calibration ladder (regime `self`) and student-driven universe recorder | `run_setup.py`, `student_records.rs` | yes |
| GA-Memory v2 (visit-weighted mutation, behaviour-neutral growth, keyed crossover) | `ram_core::learn::memory_ga*`, `mga_train.py` | yes (fitness = sf_return) |
| **phased_ga stage-4 MEMORY** | `phased_ga._run_memory_phase` | **no**: see below |
| DAgger write path (student drives, label → vote toward target level, `--write-rule vote:0.1`, antagonist targets) | `controller/dagger_train.rs` | write path yes; label source = teacher |
| Phased GA connectivity/arch search with Lamarckian write-back | `phased_ga.py` | outer loop yes; its inner trainer is DAgger, and its fitness is teacher-referenced |

**What the GA-memory stage fitness actually uses (the question in the brief).** `_run_memory_phase` scores with
`ControllerEvaluator.score_genomes`: no training, closed-loop GPU rollouts, `fitness = mean_reward` of the house composite
(`fit_weight_err_sq / stable / jerk / mono / steady / effort / alt / pos`, aggregated per `_search_aggregation`).
err, stable and steady are measured against `AttErrRef`, which is the teacher's attitude law. Three other parts of the
stage are teacher-derived too. Its thresholds come from `fit_thresholds_from_pid_rollouts`. Its address universe comes
from `record_address_universe`, which has a teacher as `reference_cfg`. Its population starts from DAgger-written cells
(Lamarckian). So stage 4 writes **no teacher labels**, but it is **teacher-referenced and teacher-seeded**. The
teacher-free version of it is CTRL-147 arm G (sf_return fitness, self ladder, student universe, EMPTY start), and arm G
failed. The pos-only term (`fit_weight_pos`) plus a crash rule would be a teacher-free task fitness, but it is not
wired as a standalone option.

## 2. Routes, ranked

The ranking is by expected chance of reaching a flying HOLD controller per agent-day, given the measured CTRL-147
failure mode, which is credit SNR. Keep that mode in mind for every route: **one RAM output cell is 1/64 of one bank's
decode. A route works only if its learning signal reaches each cell with a direction that is coherent across the E and
I cells of a bank.**

### Rank 1: Rollout policy improvement, written through the DAgger path ("the student is its own teacher")

This route is not in the brief, but it is the strongest route the code supports. It is also the best answer to "the
teacher is the ceiling", because the label comes from a one-step policy-improvement operator applied to the student
itself (approximate policy iteration with rollouts). There is no external controller.

- **How writes are generated.** The student flies a TRAIN draw greedily, exactly like DAgger's student-drives rollout.
  At sampled decision t (state s_t), the flight is cloned into branches, one bank b is chosen (coordinate-wise), and the
  branches hold the bank decode at u_b + δ·k for k ∈ {−1, 0, +1} for W decisions (W ≈ 5-20). After that, all branches
  continue greedily to horizon H (≈ 0.5-1 s, 50-100 decisions, or until a crash). Every branch shares the CRN draw:
  plant, weather, sensor noise and reference. The comparison of branch returns R_k is therefore deterministic and not a
  noisy sample. The label is the bank-b command u_b + δ·argmax_k R_k, plus the other banks' current commands. The label
  is written at the addresses visited at s_t through the **existing** DAgger vote write (`vote:0.1`, antagonist target
  level). Only branch points with max_k R_k − R_0 above a dead band ε_R produce a write. Ties keep the current action.
- **Credit assignment.** The credit is local and paired. Each label is a finite-difference policy-improvement decision
  at one state on one bank, measured with common random numbers. The shared-scalar problem of R2 (256 × T coins per
  advantage) is gone: the whole label goes to the addresses of the one decision that differed. Temporal credit is
  bounded by H, and a crash inside H is the strongest signal. Iterating it gives policy iteration: each round's labels
  are "better than the current policy at s".
- **Sample cost (estimate).** One label costs about 2·H decisions (two side branches; the k = 0 branch can be
  shared). With H = 50-100, that is 100-200 decisions per label. The DAgger base stores about 237 k written cells
  (~925 per neuron), so plan for 2e5-1e6 labels per training. That is 2e7-2e8 decisions, the order of SF-PPO's
  1.2e8. Throughput: R2 measured ~9e4 decisions/s at 2 threads (64 eps × ~72 decisions in 0.05 s). At 8-16 threads,
  1e8 decisions take about 5-20 min per training on CPU.
- **Reuse: about 85-90 %.** It reuses the StudentFlight loop, the DAgger label → vote write rule, the antagonist target,
  `TEACHER_NONE`, sf_reward or a pos+crash return, the self ladder, and the VAL gate. It needs: (i) `#[derive(Clone)]`
  on `AttitudeSim`. Its fields are POD; `Disturbance` is already `Copy`; `SmallRng`, `AltitudeSensing` and
  `WnnController` are already Clone. (ii) A flight snapshot (sim, rng, altitude sensing, controller incl. delta
  accumulator and integrals, SfEpisode). (iii) A label source `SelfRollout` at the teacher-label site, under its own
  teacher id. It must never alias a real teacher, so the guard's counter stays 0. Later, (iv) the same trainer as the
  Lamarckian inner trainer of phased_ga, which yields the whole paper pipeline with no teacher.
- **Risks.**
  - *Myopia.* H bounds what one improvement step sees. Slow drifts (altitude, xy integral) need H ≥ the loop time
    constant. SF-PPO's xy closing rate is K ≈ 4 1/s, so H ≈ 0.5-1 s covers it.
  - *Stale labels under the QUAD vote tally.* A label is "current action + δ", so labels written under an older policy
    point at an older action. The vote tally is a moving majority, and new labels outvote old ones. Option: decay the
    tally per round, or write only from the current round. Both are a flag; both are pinned.
  - *Exploration.* Branching is the exploration, so no coin read is needed. From EMPTY, early episodes are short, and
    the "do not crash" labels dominate, which is correct.
  - *Sim resets.* The route needs the simulator to restore a state. That is standard in vine TRPO and in rollout
    algorithms, and both Kresse's work and ours are sim-trained. But it is a stated assumption that PPO does not need.
    Rank 2 is the reset-free row if a reviewer objects.
  - *Labels from a deterministic comparison can still be overfit to one CRN draw.* Mitigation: K_draw = 2 independent
    plant draws per branch point; write only if both agree in sign.
- **Literature framing (to be verified by paper-scout before any citation).** Classification-based / rollout policy
  iteration: Lagoudakis & Parr, ICML 2003; Lazaric, Ghavamzadeh & Munos, ICML 2010. Bertsekas' rollout algorithm.
  The "vine" sampling scheme of Schulman et al. 2015 (TRPO). The WNN contribution: the classifier is a RAM net written
  by vote, and the connectivity is evolved.

### Rank 2: R3, bank-level perturbation reward writes (reset-free, on-policy)

> **Erratum (21/12/2026, docs/ctrl170_prereg.md §8 E1):** on QUAD, the antagonist-target eligibility credited only saturated
> cells. Since controller ABI 112, the QUAD eligibility credits every cell of the bank that can still move its way (E +σ, I −σ).
> BINARY keeps the target window.

This is the fallback already declared in `docs/ctrl147_r2_prereg.md` §6, but it has never been built.

- **How writes are generated.** The exploration moves from 256 per-cell coins to one perturbation per bank per decision.
  A ±δ coin (antithetic across the twin pair) is added to the greedy bank decode. Credit is routed to the bank's
  visited cells through the antagonist target vote, with label = decode + δ·sign(A). The E and I cells therefore move
  coherently by construction. That is the exact property whose absence §1 of the failure diagnosis showed:
  direction-free memories.
- **Credit assignment.** The CRN twin advantage, as in R2, but with 4 noise sources per decision instead of 256. The
  diagnosis estimates about 64× the per-cell SNR². It keeps R2's ledger: centred evidence, persistent, z ≥ 3 commit,
  cap ranked by z. Centring becomes almost free, because label direction = sign(A·δ) and δ is independent of the
  survival confound in sign(A).
- **Sample cost.** If the 64× holds, R2's median crossing of ~9 000 iterations falls to about 150-300, and R2L's
  100 k-iteration level becomes reachable in about 2-5 k iterations: 64 × ~400 × 3 k ≈ 8e7 decisions, about 10-20 min
  at 2 threads. This is the most uncertain number in this document. The split-half diagnostic measures it directly.
- **Reuse: about 90 %.** It keeps `reward_writes.rs` flights, `twin_batch`, `credit.rs`, the ledger, the gate and the
  resume codec. New: a bank-noise decode (one counter-RNG channel; never renumber the existing ones) and an eligibility
  that writes through `antagonist_target` instead of the fired bit.
- **Risks.**
  - The whole-episode twin advantage is still survival-dominated, about 2 decisions of reward per pair in R. That is
    what Rank 3 fixes.
  - With one δ per bank and the delta-law accumulator (leak 0.7), a perturbation integrates into later commands. That is
    still on-policy and consistent, but it smears credit over about 3 decisions.
  - QUAD vs BINARY: the 1-bit overwrite oscillates near zero evidence. The z-commit already damps it (R2L-B learned,
    but less well).

### Rank 3: RAM actor-critic (a value bank as the baseline)

- **How writes are generated.** The actor is Rank 2. The critic is a fifth output bank, decoded as one scalar like a
  CTBR bank (64 levels), written by the same vote toward the quantised n-step / λ-return target of the state it saw.
  The actor's advantage becomes A_t = G_t^(n) − V(s_t), per decision, with no twin needed. It can be combined with the
  twin for further variance cut.
- **Credit assignment.** Per decision, through the state-dependent baseline. This is exactly the lever the diagnosis
  names (§4: "a RAM critic (D5) remains the larger alternative").
- **The key design choice: use V only as a baseline, never as the bootstrap target of 1-step TD.** With γ = 0.99, one
  step of reward is about 1 % of V's range. A 64-level bank resolves about 1.6 %, so TD(0) errors would sit below the
  quantisation step. As a baseline for an n-step return (n ≈ 25-50), V can be coarse: a wrong baseline adds variance
  but never bias. A critic bank on QUAD cells also avoids a new cell type. Regression WiSARD (sums and counts per
  address) would be a new neuron object.
- **Sample cost.** On top of Rank 2, it is the same flights plus one more bank lookup and write per decision (+~2 %).
  The gain is a variance cut. Expect it to matter once the twin-advantage noise dominates.
- **Reuse: about 80 %.** The bank, decode and vote write all exist. A "value bank" is a **new role for an existing
  neuron type**. CLAUDE.md requires that it be discussed before it is built, as ruling D5 already noted.
- **Risks.** The critic has to track a moving policy (non-stationarity). Return-scale normalisation is needed to map
  returns to levels (a fixed scale declared up front, not tuned on VAL). There is a feedback loop: a bad V gives noisy
  A, and noisy A gives slow learning, but the baseline structure cannot bias the actor.

### Rank 4: Reward-filtered self-imitation / cross-entropy method (the brief's first route)

- **How writes are generated.** Fly N explored episodes, keep the top ρ (e.g. 10-20 %) by return, and write their
  (address → executed action) pairs through the DAgger vote. Iterate. It bootstraps from EMPTY plus exploration with
  no PID. The repo already has a teacher-gated ancestor of this, C1 `reward_gated.py`. C1 gates PID labels by episode
  return and is NOT teacher-free.
- **Credit assignment.** This is REINFORCE with a thresholded advantage A = 1[G > q_ρ]. It throws away the magnitude
  and the sign of the non-elite episodes, so its information per episode is strictly below R2's signed, centred
  evidence. The per-coin form (labels = fired bits) is arm R with a worse SNR, so it should not be built. The bank form
  (labels = executed bank action under bank-level noise) is Rank 2 with the elite filter instead of a signed advantage.
  Under the QUAD vote tally, the stored action converges to the mean elite action per address, which is the CEM mean
  update in table form.
- **Sample cost.** About 2-5× Rank 2 for the same SNR, because of the discarded episodes.
- **Reuse: about 90 %, and it is cheapest as a flag on Rank 2** (`advantage = elite`). It is worth a line in Rank 2's
  ablation, so the paper can say we tried the simplest thing. It is not worth its own arm.
- **Risks.**
  - *Self-imitation lock-in.* Elites are the policy's own actions plus noise. When exploration shrinks, the label
    equals the current action, and learning stops at the first plateau.
  - *Selection on noise.* With short episodes, elite membership is driven by IC luck. Mitigation: rank within CRN
    groups (same IC, different noise), which is the twin idea again.

### Rank 5: GA/ES directly on episode return

- **Memory contents (pure).** Measured and closed: CTRL-147 arm G failed (§0). It started from EMPTY, used
  sf_return fitness, visit-weighted k-cell mutation, the 1/5 rule and growth every 20 generations, at about 8 s per
  generation (8.4e7 decisions for 400 generations). Search fitness 2295 against fresh-draw 1168 means it selected on
  CRN-pool noise. The fitness signal of one k ≈ 5-64-cell mutation (≤ 0.03 % of a bank's mass) is below the noise of a
  35-episode pool. Parameter-space ES with whole-memory antithetic perturbations (SPSA over 2.5e5 cells) has a per-cell
  SNR about 1/√(cells perturbed): worse than R2. **Not recommended.**
- **Connectivity/arch GA with a teacher-free inner trainer.** This is the right place for evolution, and it is
  phased_ga as it stands with the DAgger inner trainer swapped for Rank 1 or 2. Fitness has to change from the
  teacher-referenced composite to a teacher-free task return (sf_return, or pos + crash). Cost = inner training ×
  population × generations: at 5-20 min per inner training, 50 × 30 gens is 125-500 h, which is infeasible at full
  scale. A screen (population 16, 10 gens, inner budget cut 4×) is about 10-30 h. Do it only after a Rank 1 or 2
  arm flies on the frozen base shape. Ruling D3 already said: architecture search only for a winning arm.
- **Reuse: about 95 %** (outer GA, Lamarckian write-back, stage-select). Fitness rewiring is the only real change.

### Rank 6: WiSARD Q-learning / discretised-action value RAMs (Souza 2023)

- **How writes are generated.** One value predictor per discrete action. Write target = r + γ max_a' Q(s', a').
  ε-greedy exploration.
- **Why it ranks last for the quadrotor.**
  - *Action space.* CTBR is 4 banks × 64 levels. The joint space has 64^4 actions. Only a factorised (per-bank,
    action-branching) Q with 5-9 levels per bank is tractable, and per-bank maximisation ignores the coupling of
    thrust and tilt.
  - *The action gap at 100 Hz.* Q-differences between neighbouring actions at one decision are ≪ 1 % of Q's range.
    A 64-level RAM regressor cannot resolve them. Advantage learning or a 10-25 Hz Q decision rate would be needed,
    and the inner rate loop already runs at 500 Hz.
  - *Bootstrapping.* Bootstrapping with function approximation and off-policy targets (the deadly triad) on vote-tally
    cells has no convergence story.
  - *A new neuron object.* Regression WiSARD's real-valued sum/count cells are a new neuron object (needs discussion).
    A QUAD-bank regressor avoids that but is coarse.
- **What Souza actually shows.** 5 actions, slow plant (sun azimuth), single best hyperparameter row, no seeds, 99 % of
  an astronomical model. It is a valid precedent that WiSARD RL is publishable, not evidence that it scales to
  attitude/position control.
- **Reuse: about 50 %.** Flights and reward are reused. The Q-heads, TD targets and ε-greedy decode are new.
- Possibly reasonable on a **discretised Hopper** as a literature-facing row (CTRL-169), not on the drone.

## 3. Minimal first probes

All probes share:

- frozen base shape, seed 1, self ladder, `--teacher none` with guard counter = 0, QUAD_WEIGHTED + antagonist (the
  QUAD arm first; BINARY only if QUAD passes);
- the **HOLD** regime: the paired base argv without the figure-8 TRAIN mix, all-in perturbations, 5 s TRAIN episodes.
  Check `--track` / `--track-hold-frac` semantics before freezing; the default `hold_frac` is 0.25;
- budget declared before launch; final memory at budget (CTRL-110 rule); VAL only; TEST untouched until an n = 3 read.

**HOLD gate (replaces D4; no teacher-referenced criterion):** (a) VAL return > EMPTY + 3 SD; (b) VAL succ (no loss of
track, d ≤ 1 m) ≥ 80 %; (c) VAL hold pos median ≤ 0.5 m. Report err / stable labelled "teacher-referenced", never
gated. Reference rows, never targets: EMPTY, R2L-Q s1 re-scored on the HOLD VAL cell, and the DAgger base on the same
cell.

| probe | arms | budget | wall (est.) | the observable that says it is working |
|---|---|---|---|---|
| P1 Rank 1 | `rpi-q` (H = 50, W = 10, δ = 1/16 bank range) | 20 rounds × 2 000 branch points per round (~4e7 decisions) | 15-40 min at 2 threads | label acceptance rate (fraction of branch points with R_best − R_0 > ε_R), and **label sign agreement across the 2 CRN draws ≥ 0.7**; greedy return curve |
| P2 Rank 2 | `r3q`, plus flag `advantage=elite` as `r3q-cem` (Rank 4) | 5 000 iterations each | 20-40 min each | **split-half held-out z ≥ 3 by ~1 000 iterations** (R2 needed 20 000); per-bank E − I asymmetry growing |
| P3 Rank 3 | `r3q-v` (Rank 2 + value bank) | as P2 | as P2 | advantage variance vs P2 at matched iteration (should drop); held-out z earlier than P2 |
| Hopper (after CTRL-169) | the winner of P1/P2 on Hopper-v5: 11 obs thermometers (B = 63, Kresse §3.1), 3 antagonist banks, sn = 0 | 1e7 env steps declared (10× SAC's 1e6; honest about cost) | depends on the CTRL-169 env loop | return > random + 3 SD, then ≥ 1000 (stands and hops); Kresse DWC-SAC 3.1k is the published bar |

Notes on the Hopper probe:

- Rank 1 needs state restore. MuJoCo supports it natively (copying `MjData`), so it is cheap in CTRL-169 as long as the
  episode loop owns the state.
- Throughput decides feasibility. With a Python per-step WNN call, 1e7 steps take hours. The CTRL-169 loop should batch
  episodes in Rust, or at least run the WNN lookups batched.
- Hopper's healthy bonus makes its return survival-dominated like ours, so the same SNR arguments apply.

## 4. Estimates (agent-days, realistic, controller wheel only, no worker swap)

| item | code + tests + prereg | runs | total |
|---|---|---|---|
| Rank 1 RPI: AttitudeSim Clone + flight snapshot + `SelfRollout` label source + trainer/config + pins (thread invariance, guard = 0, flag-off identity at the DAgger site) | 3-4 | 0.5 (P1 at 2 threads, nice 15) | **3.5-4.5** |
| Rank 2 R3: bank-noise channel + antagonist eligibility in the existing ledger + pins; `advantage=elite` flag (Rank 4) | 1.5-2 | 0.5 (P2, 2 arms) | **2-2.5** |
| Rank 3 value bank (after the design discussion) | 2-3 on top of R3 | 0.5 | **2.5-3.5** |
| Rank 5 connectivity GA with a teacher-free inner trainer (after a P1 or P2 pass) | 2 | 1-2 days of compute (screen) | **3-4** |
| Rank 6 WiSARD-Q (factorised, QUAD-bank regressor) | 4-6 plus a design discussion | 0.5 | **5-7**, low expectation |
| Hopper adapter for the winner (after CTRL-169 lands) | 1-2 | 0.5-1 | **1.5-3** |

All runs fly one at a time, `nice -n 15`, at 2 threads. IDS keeps priority.

## 5. Recommendation

1. Re-rule the gate: drop "stable" as a teacher-free criterion (§0 fact 1), and apply the HOLD gate in §3.
2. Build **Rank 2 (R3) first**. It is the smallest increment (2-2.5 agent-days), it is already pre-declared, it needs no
   resets, and it measures the SNR claim of the diagnosis within an hour. The Rank 4 CEM flag comes almost free with
   it.
3. Build **Rank 1 (RPI) next, or in parallel if capacity allows**. It is the likeliest to reach DAgger-grade flight,
   it reuses the DAgger write path and phased_ga, and it gives the paper its answer to "teacher as ceiling": the
   student, improved by its own rollouts, with a known algorithm class. State the sim-reset assumption.
4. Rank 3 only after Rank 2's split-half data shows that whole-episode advantage noise dominates. Rank 5's connectivity
   GA only around a passing arm. Rank 6 not on the drone.
5. For the paper, the defensible claim today is already available but small (n = 1, VAL): "a RAM WNN trained from
   reward alone, with no gradients and no float networks, learns to stay on track (R2L-Q)". A competitive teacher-free
   row needs Rank 1 or 2 to pass at n = 3 and then a TEST read.
