# CTRL-84 — MLP baseline under the WNN's own DAgger (prereg, 28/11/2026)

Approved design: Luiz 28/11/2026, option (b) — DAgger with the MLP as the student, same teacher,
same inputs, same scorer as the WNN. Branch `ctrl84-mlp-baseline-r70b`, controller ABI 71 on top of
ABI 70 (69 = the joint-OOD cell; 70 = latency + inertia + the training-only ranges, both merged).
Driver `logs/controller/ctrl84/run_mlp.sh`.

**Amendment r70b (Luiz 28/11, before any cohort training; supersedes r70):**
1. **Base = l2bnm.** Luiz reverted the base to l2bnm on 28/11. l2bnm = l2b + `--anchor-mass nominal`,
   with NO training-spread flags. Tags `C-S2-d_wposx2_a66_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnm_full_sN`,
   seeds 1–3, flown on ABI 66. The MLP trains under exactly l2bnm's conditions. The l2bnm sN argv is
   parsed from its `.out`. `mlp_ids.check_base_train` refuses the parse unless the anchor is `nominal` and
   EVERY training range is unset: wear mag/range, lag range, mass, noise, inertia, latency.
   Training, search, VAL and TEST then all fly the preset: wear ±20 %, lag 0.20 s. The trainer evaluator is
   built `train_spread=True`, as phased_ga's search evaluator is. With no range set this is a no-op:
   `EpisodeConfig.search_disturbance()` returns the preset object and `train_lag_kwargs()` returns `{}`.
2. **Primary read = the all-in experiment at 120 s**, which applies every perturbation at once. It is cell
   `all` of `logs/controller/ctrl83/cells.py` (Amendment 5): 35 TEST units × 100 episodes = 3500 episodes.
   The MLP is scored through the same path as every other row of the standard table:
   - `ctrl83/allin.py score mlp<arm>_sN --horizon 120` calls `ctrl93/long_score.py`.
   - That scorer runs the same `score_controllers_cpu` call as the WNN, through `ControllerEvaluator.score_mlp`.
   - The same gates run: G1, G2 plant identity with the rivals, the G5 T/W floor, and the steps-reached gate.
   - The result is cached at `ctrl83/data/mlp<arm>_sN__all__120s.json`, and
     `scripts/ctrl_seed_table.py --experiment all-in --horizon 120` prints it as the MLP (a) / (b) rows.
   - The in-range TEST row `nom` (2 s, `score_cell.py`) is a reference row only.
3. **Comparator = MPCOF eq-info** (row B, `mpcofB`): the reference row on top of the standard table,
   currently all-in 120 s 100.00 % / 1.158° / 2.426° / 0.330 m / 0 fails (ABI 70, row-A gate ok).
   The MLP is read against it alongside the paired WNN.
4. **Arm (b) is re-derived from l2bnm's TRUE keys: 2 × 574** (r70's 2 × 615 matched l2bnmw).

**Amendment std10 + (c) (Luiz 28/11 ~22:00 EST; (a) / (b) were mid-campaign, unchanged):**
1. **The standard read is all-in at 10 s** (same cell `all`, same 35 TEST units × 100 episodes; only the horizon
   changes). Rationale: Molchanov 2019 (Crazyflie, 10 s hover); the literature spans 5–50 s (Zhang 2022 5 s,
   L1Quad 2023 5 s, RAPTOR 2025 50 s). Every verdict below that says "all-in 120 s" now reads **all-in 10 s**.
   The 120 s caches stay as history (`--horizon 120`), not shown by default. All-in at **50 s** (RAPTOR) is the
   ENDURANCE check, for FINAL WINNERS ONLY, never a normal arm (`--horizon 50`; not scheduled).
   - (a) / (b) keep the 120 s read the in-flight campaign was launched with (`run_mlp.sh` a|b default 120); their
     10 s standard read is a separate `allin.py score mlp{a,b}_sN` (default `--horizon 10`) after the campaign.
   - (c) and anything new score at 10 s directly (`run_mlp.sh` default for every arm but a / b).
2. **New arm (c) = compact-memory matched, EQUAL MEMORY: 2 × 366.** Derived the way (b) was, but against the
   WNN's compact pef64 encoding instead of 4 B per TRUE key: l2bnm s1/s2/s3 `bytes_pef64` = 511,760 / 632,932 /
   593,096 B (`experiments/h743_keys.json`), mean 579,262.7 B → / 4 B = 144,815.7 fp32 params. params(h) =
   h² + 30 h + 4 (24 features, 4 motors) → **2 × 366 = 144,940 params = 579,760 B** (+0.09 %; 2 × 365 =
   144,179, −0.44 %). One size for all seeds.
   - **(b) = matched to the loose 4 B/key size** (1.387 MB ≈ 2.4× the compact one); **(c) = matched to the compact
     size, equal memory.**
   - (c) flies seeds 1–3 AFTER the a/b loop: `logs/controller/ctrl84/after_ab_then_c.sh` waits for
     "CTRL-84 MLP campaign DONE" in ctrl48/runs.log, re-scores (a)/(b) at 10 s, runs `run_mlp.sh c 1..3`, and logs
     "CTRL-84 MLP (c) DONE". Same HP grid, VAL selection, gates and pairing as (a) / (b).
   - The standard table carries a row "MLP (c) 2×366 (= WNN compact size)".

**Amendment r73-fair (28/11, after an independent review; the campaign was stopped and every MLP payload
flown before it is VOID — `logs/controller/ctrl84/void/`; no cohort result existed yet):**
1. **Standardisation is refit, not frozen (the MLP was disadvantaged).** Before: shift/scale were fixed
   once, from fold 0 round 0, where the student is the zero-weight hold policy (round-0 err 32°, 0 %
   stable), so they came from crash states. In the saved heads the integrators roll_i / pitch_i /
   yaw_err_i (features 11/12/14) had std ≈ 48 / 36 / 200, scale 0.021 / 0.028 / 0.005, compressing those
   inputs ~100× once the policy flew. Now (`src/wnn/control/mlp_fitter.py`):
   - shift/scale are refit at EVERY fit on the aggregated TRAINING records (never VAL or TEST);
   - the statistic is robust: shift = median, scale = 1 / (IQR / 1.349). The aggregate always keeps the
     early crash rounds. In a 2-fold smoke (~30 % of kept records from crash rounds) the std of features
     11/12/14 was 15.4 / 12.5 / 72.7, the IQR width 1.9 / 2.0 / 16.8, the flying-state std 2.8 / 2.7 / 10.1.
     The IQR tracks the operating point. A feature with IQR 0 that still varies uses its std; a constant
     feature keeps its previous stats (the 3 `tgt_*` inputs stay at scale 0);
   - each change is folded EXACTLY into the first layer before training continues, so the network's
     function is unchanged at the switch. With z = (x − μ)·s, z' = (x − μ')·s':
     W1' = W1·diag(s / s') and b1' = b1 + W1·(s ⊙ (μ' − μ)). Adam's moments are not remapped (no exact map
     exists once μ moves). The exported head carries the refit shift/scale with the refolded W1/b1;
     `tests/controller_ctrl84_mlp_fitter.py` checks that the head's outputs are identical before and
     after a refit, through a numpy twin of the Rust forward.
   - Smoke scales of features 11/12/14: 0.0205 / 0.0280 / 0.0053 before → 0.428 / 0.483 / 0.056 after.
2. **Data after the best checkpoint is dropped (the MLP was favoured).** The WNN's `restore_cells`
   (dagger_train.rs) drops every cell write made after a fold's best-checkpoint round, and fold k+1 starts
   from those restored cells. The MLP fitter kept the records of the later rounds. Now the fitter snapshots
   its whole state after every round's fit: kept records, weights, Adam state, shift/scale. At a fold's end
   it restores the snapshot of the round the Rust rule kept: first strict maximum of the round fitness
   from −∞, nothing restored when the rule is off or no round qualifies. Records after the best round are
   dropped, and the next fold continues from that state. The trainer asserts that the restored state IS
   the head Rust kept, bit for bit (weights, shift, scale).
3. **Disclosure: "matched size" (b) is generous to the MLP.** (b) is matched to the WNN at 4 B per TRUE
   key (1.385 MB, §Arms). The WNN's compact pef64 encoding of the same l2bnm winners is
   **0.512 / 0.633 / 0.593 MB** (s1–s3, `experiments/h743_keys.json` `bytes_pef64`; mean 0.579 MB). So (b)
   at fp32 is ~2.4× the WNN's most compact form. The paper states this.

r70 (superseded) paired with l2bnmw, i.e. l2bnm + the training spread wear ±30 % / lag U(0.15, 0.30) s.
**This document is written before any cohort training.** The only MLPs flown so far are the smoke runs
(§Smoke). They are shrunk and are not results.

## Question

Is the WNN's in-range and OOD vector within noise of a conventional dense network trained on
exactly the same data, inputs and outputs, and what does each cost per decision?

## What is held equal (the "same information" claim)

| | WNN l2bnm sN | MLP arm (a) / (b), seed N |
|---|---|---|
| inputs | the 24 pre-thermometer features of `compute_features` (Rust, one source of truth), thermometer-encoded | the SAME 24 features, standardised (median / IQR refit at every fit on the aggregated training records, folded exactly into layer 1 — Amendment r73-fair; the 3 constant `tgt_*` inputs get scale 0 — the WNN drops them too) |
| what is learned | per bank (T, p, q, r) the raw decode in [0, 1] — BINARY antagonist vote, 64 levels | per bank the raw decode in [0, 1]: linear output, clamped to [0, 1] at deploy |
| downstream | CTBR alphabet (range 0.25/4.2/4.2/2.0, γ 1/2/2/3), delta law (leak 0.7, δmax 0.6, yaw 0.5), firmware rate PID at 500 Hz, 100 Hz outer loop | identical code (the head replaces only `raw_bank_decode`) |
| training target | the teacher label encoded to that raw decode (`output_target_at`), written as thermometer bits | the same value (`output_target_at`), MSE regression |
| teacher / DAgger | MPCOF, 8 rounds × 24 episodes × 2000 steps, tilt 8°→30°, gate off, best-checkpoint, student flies, 5 fold seeds accumulated (train_seed·100 + k) | identical config object (`ControllerEvaluator.packed_train_config`) and seeds; data AGGREGATED over all rounds and folds; PyTorch fit between rounds; rollouts fly the Rust forward |
| training plant | cf21, L4C, preset wear ±20 % / lag 0.20 s, **nominal-mass anchor**, **no training spread**, specific-force IMU, rotor drag 0.78 | the same (the l2bnm sN argv is parsed from its `.out`; refused unless it parses to nominal anchor + no spread) |
| VAL / TEST plant | preset (`nom`); all-in 120 s for the primary read | the same |
| scorer | `ControllerEvaluator` → Rust `score_controllers_cpu` | the same call (`ControllerEvaluator.score_mlp`), captured and gated by `ctrl93/long_score.py` (all-in) and `ctrl83/score_cell.py` (nom): G1 re-issue, G2 plant identity with the rivals, G5 floor, steps / stress reached |

Input choice: the MLP gets real-valued features, not thermometer bits. The bits are a lossy 16-level
quantisation of these features, so the MLP gets at least the WNN's information. That is the fairer
baseline for the MLP. The paper says: "the same sensor features, before the WNN's input encoding".

Output choice: the MLP regresses the WNN's own decode target; it does not use a softmax over the
65-value alphabet. The WNN's head is an ordinal vote count (0.5 + (ΣE − ΣI)/64), not a categorical
distribution. Regression keeps that ordinality, and the shared downstream decode keeps the alphabet
and scaling identical.

Not equal by construction:
- **Training budget.** The WNN's GA (grid → neurons → memory, Lamarckian) adds more DAgger passes and an
  architecture search on top of one training call. The MLP gets one training call (5 folds × 8 rounds ×
  24 episodes = 960 episodes, ≈192k decision records) plus an HP search on VAL (below).
- **Write rule.** The WNN's vote write rule (share 0.1) has no MLP counterpart. MSE is its dense analogue.
- **Code version.** l2bnm trained on ABI 66; the MLP trains on ABI 71.
  - Every ABI 67–71 addition is default-off: flag-off ⇒ bit-identical, tests pin it.
  - l2bnm's argv sets none of them, and the parse check refuses a spread.
  - The l2bnm all-in scores are ABI 70. The MLP's are ABI 71, which flag-off pins bit-identical to 70.

## Arms

| arm | hidden | params | fp32 bytes | int8 bytes | MAC / decision |
|---|---|---|---|---|---|
| (a) | 2 × 64, ReLU | 6,020 | 24.3 kB | 6.2 kB | 5,912 |
| (b) | 2 × 574, ReLU | 346,700 | 1.387 MB | 347 kB | 345,572 |
| (c) | 2 × 366, ReLU | 144,940 | 0.580 MB | 145 kB | 144,228 |

Bytes include the 2 × 24 standardisation floats: (a) 24,272 B fp32 / 6,212 B int8; (b) 1,386,992 B fp32 /
346,892 B int8; (c) 579,952 B fp32 / 145,132 B int8. MACs include the 24 standardisation multiplies.

**"Matched" for (b) = fp32 weight bytes ≈ the WNN's table bytes.**
- The l2bnm winners hold **296,260 / 386,398 / 356,077 TRUE keys** (s1/s2/s3; `experiments/h743_keys.json`,
  the runs.log / standard-table "cells M (tb)" column 0.296 / 0.386 / 0.356 M; mean 346,245).
- The BINARY tables store only TRUE keys, and the C exporter packs each in ~4 B. CTRL-51 measured
  308,514 keys → 1,247 KB.
- So the WNN's footprint is ≈ 4 B × keys = **1.385 MB** (range 1.185–1.546 MB). `bytes_uint32` in the same
  cache, which includes the per-neuron headers, gives 1.191 / 1.552 / 1.430 MB.
- (b) = 2 × 574 at fp32 is 346,700 params × 4 B = **1.387 MB**: +0.13 % of the mean key count. 2 × 573 would be
  345,523 params (−0.21 %).
- One (b) size for all seeds, not one per seed. Equivalently, the parameter count ≈ the TRUE-key count.
- At int8, (b) would be 4× smaller than the WNN. That is reported as a cost row, not flown.
- **Disclosure (Amendment r73-fair):** the 1.385 MB is the WNN at 4 B per TRUE key. Its compact pef64
  encoding is 0.512 / 0.633 / 0.593 MB (`experiments/h743_keys.json`), so (b) is ~2.4× the WNN's most
  compact form — generous to the MLP.

**"Matched" for (c) = fp32 weight bytes ≈ the WNN's COMPACT pef64 bytes (equal memory; Amendment std10 + (c)).**
- mean `bytes_pef64` 579,262.7 B / 4 B = 144,815.7 params → 2 × 366 = 144,940 (+0.09 %); 2 × 365 = 144,179 (−0.44 %).

## Seeds and pairing

n = 3 now, 5 if l2bnm s4/s5 fly. Seed N is paired with l2bnm sN: the same argv, training conditions,
train seed, fold seeds, VAL units and TEST episodes.
- **l2bnm s4 and s5 do not exist.** The MLP s4/s5 cannot be trained until they fly, because their argv,
  train seed and VAL units come from the paired run.
- s1–s3 can fly now.

## HP grid (VAL only; pre-declared)

lr ∈ {1e-3, 3e-4} × epochs per DAgger round ∈ {4, 16} × weight decay ∈ {0, 1e-4} = 8 configs
(`mlp_baseline.py HP_GRID`, indices 0–7).
- Fixed: Adam, batch 1024, ReLU, MSE.
- The output layer starts at zero weights with bias = the decode neutral, so round 0 flies the empty-WNN
  hold policy.
- Torch seed = 1000·N + config.

Each config is trained and then scored on the paired run's **20 VAL units**: its stage-select units,
100 episodes each, with the TEST evaluator construction.
- **Selection is lexicographic, on VAL only:** fewest fails, then lowest mean err, then lowest steady.
- The selected head is scored ONCE on all-in 120 s and ONCE on `nom`.
- No TEST number feeds any choice.

## Metrics (report)

The whole vector, per seed, paired with l2bnm sN: stable % / err ° / steady ° / pos m / fails (/3500),
on the 35 CF2.1 TEST units 99990101..135 × 100 episodes.
- **PRIMARY: all-in at 120 s.** This is cell `all`, Amendment 5. Every episode draws all of these at once:
  - loss-only wear U(0.64, 1.00) per motor
  - mass ±38 %
  - plant lag T_e ~ U(0.16, 0.24) s
  - sensor noise ×1.2
  - inertia ±20 %
  - latency 8–12 ms
  - a T/W ≥ 1.44 floor, with pool resampling

  Every model stays at the nominal 0.20 s.
  The score comes from `allin.py score mlp<arm>_sN --horizon 120`.
- Reference: the in-range TEST row `nom` at 2 s (`score_cell.py mlp<arm>_sN nom`).
- Readout: `scripts/ctrl_seed_table.py --experiment all-in --horizon 120` gives THE standard table:
  - the MPCOF eq-info ref row on top
  - the WNN l2bnm row per seed
  - the rivals
  - MLP (a) 2×64, MLP (b) 2×574 (= WNN 4 B/key size) and MLP (c) 2×366 (= WNN compact size), per seed with
    their own μ / Σ

## Hypotheses (decision rule, Luiz's usual whole-vector reading)

All verdicts are judged on **all-in 120 s**. The same check on `nom` is reported as a reference row,
not a verdict. The noise yardstick is l2bnm's own seed-to-seed SD on all-in 120 s (s1–s3).
- **H1 (parity at no multiplies):** the WNN is within noise of the MLP. For each of arm (a), (b) and (c),
  on all-in, err and steady differ by less than that SD in mean over the paired seeds, and fails are not
  worse by more than 2 in total.
- **H2 (MLP clearly ahead → feasibility framing):** on all-in, the MLP is better on err OR steady on
  ≥ 2/3 paired seeds (≥ 4/5 at n = 5) by more than that SD, with fails not worse. Then the paper frames
  the WNN as a multiply-free, feasible alternative, not a parity result.
- Each arm is also placed against **MPCOF eq-info** (the comparator row), as values.
- Anything else (mixed, the WNN ahead) is reported as values, without a verdict word.

## Cost table (per decision = one 100 Hz outer-loop step)

| | multiplies | adds | parameter/table bytes read | µs CPU (Rust, M4 Max, release) |
|---|---|---|---|---|
| WNN l2bnm | 0 | ~0 (384 threshold compares, 256 × 24-bit address gathers, vote count) | ≈ 256 neurons × ~11 binary-search probes × 4 B ≈ 11 kB of a 1.4 MB table | 5.99 per 10-tick window (whole controller, 346k random keys) |
| MLP (a) | 5,912 | 6,020 | 24.3 kB | 2.37 forward; 3.16 per window |
| MLP (b) | 345,572 | 346,700 | 1.39 MB | re-measure at 2 × 574 (2 × 576: 260.96 forward; 270.08 per window) |
| MLP (c) | 144,228 | 144,940 | 0.58 MB | not yet measured (2 × 366) |

Measured 28/11 (release, nice 15, the box loaded by the IDS worker).
- The (b) row is re-measured at 2 × 574 by the same bench before the cohort.
- Adds = the dot-product MACs + one bias add per unit (`mlp_payload.cost`).
- The MLP forward is the scalar fma chain that gives CPU/GPU bit parity (no SIMD reordering), so (b)'s µs
  is an upper bound for an optimised GEMV.
- The multiply count and bytes read are layout facts.
- The WNN bench's 346k keys happens to equal l2bnm's mean TRUE-key count.

µs comes from `cargo test --release ... ctrl84_bench -- --ignored --nocapture`. It times the forward alone,
and one whole decision window (features + head or lookup + inner loop) with a 256 × 24-bit WNN holding
346k random keys.

## Cost of the campaign

Estimate per (arm, seed): 8 configs × (training + 20 VAL units × 100 episodes), plus TEST all-in 120 s + nom.
This is scaled from the smoke and the bench. A single controller scores serially, so (b) is forward-bound.
- (a): ≈ 2 min per config, plus all-in 120 s ≈ 60× a 2 s cell (≈ 15–20 min at 1 core, from the WNN's ctrl93
  timings) → ≈ 40 min per seed.
- (b): ≈ 7 min per config (rollouts ~1 min, fits ~3 min on MPS, VAL ~2 min) → ≈ 1 h per seed, plus all-in 120 s.
  The all-in score is forward-bound at ~2× the WNN window, ≈ 30–45 min, so ≈ 1.75 h per seed.
- s1–s3 × 2 arms, run serially at nice 15 ≈ 7 h. The PyTorch fit runs on MPS (or CPU).

## Risks

- **Training budget.** The MLP's DAgger budget is ONE training call. The WNN's lineage got many through the
  GA. If the MLP under-fits, the HP grid's epochs axis is the only lever. A WNN win would then be partly a
  budget effect, and the report says so.
- **Over-fitting.** (b) at 2 × 574 is wide for ~192k records and may over-fit. Weight decay is on the grid,
  and VAL selects.
- **Non-determinism.** MPS kernels are not bitwise deterministic, so the same config may not reproduce
  exactly. The Rust rollout and scorer are deterministic (cargo test).
- **s4/s5** depend on l2bnm s4/s5 flying first.
- **CPU vs Metal.** CPU and Metal scoring of an MLP agree to the CTRL-54 tolerance, not bit for bit, because
  the feature pipeline differs. The forward itself is bit-identical (ReLU). Every report row is CPU.
- **Horizon.** The thermometer thresholds the head never reads are fitted on the nominal 2 s config. This
  matches the WNN's all-in scoring (`long_score.py`).

## Smoke (NOT a result: shrunk, against an UNPACKED ABI-71 wheel, never installed)

28/11, pre-r70:
- Command: `mlp_baseline.py --arm a --seed 1 --hp 0 --rounds 3 --episodes 6 --folds 2 --val-units 2 --val-episodes 20`.
- It trains in 3 s (5,000 records) and selects on VAL.
- `score_cell.py mlpa_s1 nom`: the G1/G2 gates pass, ABI 71, 15 s. Stable 7.1 %, err 9.48°, 3251/3500 fails.
  With ~1/30 of the DAgger budget that is expected; it is a plumbing check only.

Flag-off: `tests/controller_ctrl84_flag_off.py` against the installed ABI-70 wheel (ABI read from the wheel,
not hard-coded).
