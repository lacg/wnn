# CTRL-172 preregistration review (experiment-design, 20/12/2026)

Reviewed: `docs/ctrl172_prereg.md` (DRAFT), `docs/ctrl172_cross_sim_check.md` (§5, §7 D1-D7, §8),
`experiments/controller/ctrl172_crossflow.yaml`, `src/wnn/control_bench/crossflow/score.py`,
`src/wnn/control_bench/registry/mlp_ids.py`, `src/wnn/control_bench/tables/constants.py`.
Nothing was run. The prereg itself was not edited.

## Verdict: NOT READY TO FREEZE. Changes required, then sign.

The design is sound: the same frozen controllers, the same episodes, a bit-exact home gate, and untrained
classical rivals as the yardstick for plant mismatch. The bridge work and the home gate are the strongest part.
The criteria are not yet a test, though. P1 to P3 do not say what statistic is computed, on which unit, against
what margin, or how a pass/fail is decided at n = 5 against n = 30. As written, any outcome can be read as a pass
after the fact. The MLP row also flies a superseded head when the standard heads are on disk.

Must-fix before signing (details below):

1. **M1. Make P1 a non-inferiority test with a fixed margin and a named statistic.** Use THE comparator (B88) as the
   yardstick, not "the worse of PID and B88".
2. **M2. Define the P1 decision rule as all four tasks passing.** That is an intersection-union test, so it needs no
   multiplicity correction. Every other column is a named secondary.
3. **M3. Make P2 a real rule.** Test only pairs whose home gap is resolved. Fix the margin for a flip.
4. **M4. Make P3 operational.** Fix the crash taxonomy and a minimum count. Attribute a class to the WNN only if the
   classical rivals do not show it.
5. **M5. Fly the standard MLP head `mlptrc5` and SF-PPO `mlptrsfr` at s1-s5, not `mlptrc_s1` and `mlptrsfr_s1`.**
   The payloads exist (see (e)).
6. **M6. Seed protocol.** The s1-s5 pilot is labelled exploratory and is never pooled. The confirmatory read is the
   n = 30 fresh set. Crazyflow results may never feed selection.
7. **M7. Order and peeking.** Fly H1 and pass G-H1 before any X1 unit. Write X1 to a sealed path until every cell
   of the matrix is complete. Do not read partial X1 (`--units N`) outside the pilot rule.
8. **M8. Record the foreign T/W per episode, and pre-compute the sub-1.44 count before any controller flies.**
   Pre-register the stratified secondary analysis (see (b)).
9. **M9. Pair X0s with a home nominal cell.** Add H0s: `nom` on our plant, the same 10 units and episodes.
   Otherwise X0s has no reference. Reconcile "10 units" (spec and prereg) with "a single nominal unit, 1000
   episodes" (design §5.4).
10. **M10. Determinism check on the foreign side.** Fly one unit twice on Crazyflow (jax CPU) and require
    bit-identical records before the matrix starts. "Flown once" means nothing if a re-fly gives different numbers.
11. **M11. Tighten the bridge-bug rule (§7).** Any post-X1 fix re-flies every controller in every cell. The pre-fix
    result is kept and reported in an appendix. D3-D6 may not change after X1 is read.
12. **M12. Disclose what has already been seen.** The 4-episode smoke on TEST unit 1 was read before the criteria
    were set (B88 degraded more than the WNN there). It is weak information, but say so in the prereg.

---

## (a) Do P1-P3 test the claim, and are they fixed before data?

The claim is that the WNN result is not an artefact of our simulator. Operationally: moving to an independently
implemented and identified plant costs the WNN no more than it costs the controllers that had nothing to overfit,
and the WNN's ordering against the rivals survives. P1 and P2 aim at the right two things. P3 is a useful guard. None
of them is fixed yet.

**P1 as drafted.**
- **"No worse than the worse of PID's and B88's changes" is lenient and data-dependent.** The bar is whichever rival
  happened to degrade more, chosen after the data. Use B88 (THE comparator) as the sole primary yardstick. Report
  PID, LQI and the learned rivals as secondary context.
- **"No worse" has no margin.** Every finite-sample delta is noisy. A WNN that is 0.1 pp worse than B88 on one seed
  fails that seed, while one that is 5 pp better by luck passes it.
- **"At least 4 of 5 seeds" is a sign count with no inferential weight.** P(>= 4/5 | coin) = 6/32 = 0.19. It is
  acceptable as a pilot rule, labelled descriptive, but it is not a confirmatory test and it does not scale to
  n = 30.
- **Bounded scale.** succ % changes are not comparable across controllers at different home levels, because of
  floor and ceiling effects. If a rival sits near 0 % at T = 3.5 at home, its change is about 0 and the WNN's bar
  becomes "no drop at all". Pre-register the scale (absolute pp) and report a relative change (X1/H1) beside it as
  a secondary.

**Recommended P1 (primary).** For each task t in {hold10, T15, T5.5, T3.5} and each WNN seed s:

    DiD(s, t) = [succ_WNN,s(X1) - succ_WNN,s(H1)] - [succ_B88(X1) - succ_B88(H1)]     (pp, TEST units, all-in)

- **Unit of inference = seed.** Seed is the source of training variance, and the claim is about the trained
  controller, not one draw of it. B88 is deterministic given the episodes, so its delta is a constant with only
  episode noise. Episodes and units are shared across cells and controllers (paired), so their noise largely cancels
  in the DiD.
- **Per-seed uncertainty** from a paired cluster bootstrap over the 35 TEST units (resample units, keeping X1 and H1
  rows together). That gives a per-seed CI for diagnostics.
- **Across seeds:** mean DiD with a one-sided 95 % t lower bound. **PASS(t) if the lower bound > -delta_t.**
- **Margin delta_t, fixed before data.** Set it from data that already exist and do not involve Crazyflow: for
  example the between-seed SD of TWTMMG's own all-in succ % on task t (home caches, s1-s5), or a substantive figure
  Luiz rules on. Write the number into the prereg. Never derive it from X1.
- **P1 overall = PASS on all four tasks.** Requiring all four is an intersection-union test, so no multiplicity
  correction applies. err, steady, pos and RMSE xy are secondary and read on the whole vector (house rule). They are
  reported with the same DiD and CI, but they do not enter the verdict.
- **At n = 5 (pilot):** report the DiD, its CI and the 4-of-5 sign count, labelled PROVISIONAL.
- **At n = 30:** the t bound is the verdict.
- **Power check, done now from home data only:** with n = 30, a one-sided alpha of 0.05 and 80 % power, a true
  DiD = 0 is declared non-inferior when delta_t >= roughly 0.46 sigma_DiD, from (1.645 + 0.84)/sqrt(30) · sigma.
  If the home-estimated sigma makes the chosen delta smaller than that, say so before flying.

**P2.** "Keeps its home direction" is undefined where the home gap is near zero, because noise alone flips signs.
- Test only the (rival, column) pairs whose home gap is resolved: the H1 paired-bootstrap CI excludes 0 at the seed
  level. Pairs that are not resolved at home are reported but not tested.
- A resolved pair FAILS if the X1 gap has the opposite sign and its CI excludes 0. A sign change inside the CI is
  "not preserved, unresolved", not a fail and not a pass.
- Fix the columns now: the four succ % columns (primary), plus err and pos.
- Rivals for P2: B88, PID, LQI, MLP (c5) and SF-PPO. The trained rivals must fly s1-s5 (see (e)), or P2 against them
  is n = 1 against n = 5 and ranks nothing.

**P3.** "No crash class in X1 absent in H1" needs three things pinned down.
1. **A taxonomy fixed now** from the existing `fail_flat` reasons: attitude divergence, altitude runaway up, altitude
   runaway down (ground), position divergence, NaN/saturation, and any others.
2. **A count threshold.** With 3500 episodes, one episode of a new class is noise. Suggested rule: >= 1 % of
   episodes, and >= 10 episodes on the WNN mean over seeds, against 0 in H1.
3. **An attribution rule.** If B88 or PID shows the same new class in X1, it is a plant or bridge property (for
   example the D4 anchor deficit), not WNN overfitting. Report it, but it does not fail P3 for the WNN.

**What X1 - H1 does and does not cover.** It is the total effect of the plant change: their parameters plus their
structure and implementation. That is the right primary for the claim. H2 is the decomposition. Pre-commit that H2 is
diagnostic only: a P1 fail is not "rescued" by attributing it to parameters. The claim's wording should stay at
"independent implementation and identification of the same vehicle". Our sensor and latency model is present in
both cells, so CTRL-172 says nothing about sensing-model artefacts. The prereg should state that limit beside §6.4.

## (b) T/W below 1.44: keep the pairing, or resample?

**Keep the pairing.** The builder's recommendation is right for the primary, for two reasons:
- Resampling destroys the X1/H1 pairing that makes the DiD precise.
- Resampling also conditions the foreign episode set on the foreign plant, so X1 and H1 would no longer describe the
  same population of initial conditions and perturbation draws. That is a confound, not a correction.

Disclosure alone is not enough, though. Episodes below 1.44 on their plant lie outside the WNN's training support. A
drop concentrated there is an extrapolation effect, not a simulator artefact, and a reviewer will ask which it is.

Add, pre-registered:
- Record each episode's foreign T/W in the run record. Today `crazyflow_plant.py` does not record it.
- Compute the sub-1.44 count per unit before any controller flies. It depends only on the draws and their
  parameters, not on any controller, so it can be computed and written into the prereg at sign-off.
- **Secondary analysis:** P1 restricted to the episodes with foreign T/W >= 1.44, with the SAME episodes removed from
  H1. That keeps it paired: a paired subset, not a resample. It is the same subset for every controller, because T/W
  does not depend on the controller.
- Interpretation rule, fixed now:
  - primary PASS: the claim holds;
  - primary FAIL but subset PASS: the loss sits in the extrapolated T/W region. Report it as such. It is not a pass.
  - both FAIL: a simulator-transfer finding.

Related confound to disclose: the D4 nominal anchor leaves their hover about 10.8 % short. Controllers with an
altitude integral (B88 with alt-I pi; the WNN's TRPL2 teacher law) absorb it, and those without do not. That is a
bridge-induced handicap that differs by controller. Report the steady altitude error per controller so P2 against PID
and LQI is not misread.

## (c) Is a truth-sensor, no-latency X0 cell needed?

**Not for the claim.** The primary contrast X1 - H1 already holds sensing constant: our sensors and latency in both.
Sensing therefore cannot confound P1-P3. X0 on its own also does not separate sensing from dynamics. That
separation needs the nominal 2 x 2 {truth, our sensing} x {home, Crazyflow}: H0, H0s, X0, X0s.

**Recommendation.** X0 costs 0.25 day and answers a reviewer question CTRL-172 otherwise leaves open: "does it work in
their simulator as shipped, without your noise model?". Fly it as **report-only, with its home twin H0** (`nom`,
truth sensing, zero latency, our plant, the same episodes), so the X0 number has a reference. Pre-state that truth
sensing is out of the WNN's training distribution, which was trained with noise and latency. An X0 result in either
direction is a sensing-OOD observation, not evidence about the plant. X0 and H0 never enter P1-P3.

Independently of X0, X0s needs H0s (M9). As specified, X0s has no home reference.

## (d) Seeds: pilot on TWTMMG s1-s5 now, or wait for the n = 30 fresh set?

**Fly the pilot now. Make the n = 30 fresh set the confirmatory read.**

- **What n the claim needs.** P1 is a seed-level non-inferiority test. At n = 5 the t bound is wide and the sign
  count carries no weight (p = 0.19), so n = 5 can only be PROVISIONAL. n = 30 is enough for margins down to about
  0.46 sigma_DiD (power computation in (a)). P2 needs n >= 10 per trained arm before anything is ranked. The n = 10
  intermediate read (CTRL-167 plan) may be reported as provisional, with the same rules.
- **Why s1-s5 cannot be the final read.** They are the selection seeds. TWTMMG was adopted because of its home
  numbers on them, so H1 carries a winner's curse. Regression to the mean inflates the WNN's X1 - H1 drop
  (conservative for P1) and inflates the home gaps that P2 then tries to preserve (anti-conservative for P2). The
  fresh seeds remove both biases.
- **Keeping the pilot from contaminating the final read:**
  1. **Freeze first.** Freeze the prereg (criteria, margins, bridge commit, spec) before the pilot. The pilot is
     scored under the frozen rules and labelled EXPLORATORY in every table.
  2. **No changes on pilot evidence.** No bridge, criterion, margin, cell or task change may be justified by pilot
     X1 numbers. A change after the pilot means a new prereg version, and the pilot is then reported as run under
     v1.
  3. **No pooling.** Pilot seeds are never pooled into the n = 30 read. Different seed bases cannot be pooled anyway,
     because the fresh base starts at s1 with a distinct tag token (CTRL-167 plan).
  4. **No selection.** Crazyflow is a TEST environment only. No CTRL-172 number (pilot or final) may inform which
     4 arms enter the paper, any HP, any adoption ruling or any stage-select. If it does, Crazyflow becomes a
     validation simulator and the claim is void. Choose the paper's arm set before the confirmatory CTRL-172 read,
     and record that order.
  5. **Interleave the n = 30 read seed-major** (round 1 = every arm at s1, then s2, ...), so an n = 10 read is
     valid.

## (e) The MLP rival row: `mlptrc_s1`

**Problem: it is the wrong head, and the stated reason does not hold.**

- **Wrong head.** `registry/mlp_ids.py`: "(c5) SUPERSEDES (c) as the table row; (c) s1 (2 x 526 ...) stays on disk
  as history". The standard track table's MLP row is `mlptrc5` (2 x 555, `TRACK_MLP_ARMS` in `tables/constants.py`).
  Flying `mlptrc_s1` gives a row that matches no standard table, at n = 1.
- **The payloads exist.** In `/Users/lacg/wnn/logs/controller/ctrl108/data`, `mlptrc5_s1.npz` to `mlptrc5_s5.npz`
  are present. In `/Users/lacg/wnn/logs/controller/ctrl110/data`, `mlptrsfr_s1.npz` to `mlptrsfr_s5.npz` are present.
  Only the `mlptrsfa` (SF DAgger) heads are absent. §8.4 finding 6 should be corrected.
- **Action:** fly `mlptrc5_s1..s5` and `mlptrsfr_s1..s5`. First confirm that the crossflow venv's `BenchPaths` root
  resolves to that logs tree, and add the two heads to the G-H1 bit-exact gate. The Python home gate currently covers
  `mlptrc_s1`, not `mlptrc5`.
- **Disclosure.** Both heads are paired with `l2bnmp_mocap_tr` (the TR base) and fly that run's argv, not TWTMMG's.
  This matches the standard table, but the paper sentence should say it.
- `mlptrsfa` is not needed for CTRL-172. SF-PPO (`mlptrsfr`) is the stronger SimpleFlight rival, and the DAgger
  variant can be added later as report-only if it is restored.

## (f) Leak, best-of-N, forking-path and reporting risks

1. **Partition.** All X1/H1 reads are on the 35 TEST units: correct. No CTRL-172 number may be called validation or
   used for selection (see (d)4). X1 is a test-once read under the train/val/test convention.
2. **H1 from caches.** §8.4 finding 1 allows reading H1 from the existing all-in caches. The caches may predate the
   sign-off commit, the rebase or the scorer build. Re-fly H1 on the frozen commit and require bit-identity with the
   caches as gate G-H1. Do not substitute the caches.
3. **Run order.** `score.py` loops cell-major. With the spec's order, every X1 run flies before any H1 run, which
   invites reading X1 alone. Reorder to H1 first, or interleave (controller, task) with H1 and X1 adjacent. Seal the
   X1 outputs until every cell is complete (M7).
4. **Forking paths in the §7 bug rule.** A fix made after reading X1, in a direction chosen by the results, is the
   classic garden of forking paths. Apply the rule to any bug, not only crashes, and add the M11 conditions.
5. **Best-of-N.** All five (later 30) seeds are reported. No seed and no checkpoint is picked: SF-PPO deploys the
   final checkpoint, as declared. The MPCOF row is TUNED on our simulator, which is legitimate as the yardstick, but
   say so: a model-based rival with our nominal model inside is the most plant-sensitive row by construction.
6. **Report-only cells stay report-only.** Arm B, the Mellinger anchor, H2, X0 and H0 can never be promoted to
   primary after the data. Write that sentence into §5.
7. **Full surface.** Report the full standard arms table per cell (absolute values side by side, MPCOF reference row
   on top). Report the P1 DiD table with N and the CI. Report the T/W stratum counts. Report FAILs as findings (the
   draft already says so).
8. **Determinism** (M10). jax CPU reductions can depend on threading. Check it once before the matrix.

## Summary of changes to the prereg text

- §2: add the T/W sub-1.44 count per unit; add the margins delta_t (numbers); add the H0s/H0 cells; replace the MLP
  ids.
- §3: seeds = s1-s5 EXPLORATORY pilot under the frozen rules, then n = 30 fresh CONFIRMATORY, seed-major interleaved;
  fix X0s episode count; run order H1 -> G-H1 -> X1, X1 sealed.
- §5: replace P1-P3 with the definitions in (a) (B88 yardstick, DiD per seed, unit-cluster bootstrap, t lower bound
  vs -delta_t, all four tasks); add the (b) secondary and its interpretation table; state that report-only cells
  never enter.
- §6: add the D4 anchor handicap by controller; add the sensing-model scope limit.
- §7: bug rule as M11; smoke disclosure as M12; determinism check as M10; "no CTRL-172 number feeds selection".
