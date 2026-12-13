# CTRL-149 A1: the hold attitude limit cycle on TRPL2H5OTB10TWTM — arm "inner cuts" — preregistration (13/12/2026)

**Status: FROZEN 13/12/2026 02:16 EST — Luiz: "Freeze CTRL-149 A1 — yes".** (was READY TO FREEZE earlier on 13/12/2026; its "02:30" stamp was wrong) Luiz said "yes, let's do a1, then a2 and maybe a3" on
12/12/2026 ~21:10 EST. The driver refuses a live start until the status line reads FROZEN.
Plane CTRL-149 (393d9669-d533-4a20-b01f-b81667ec7e44). Spec `experiments/controller/ctrl149.toml` ('C149Q' lines).
Diagnosis: `docs/ctrl_hold_attitude_gap_twtm.md` (flight-dynamics, 12/12, commit 1684f32d4).
A2 / A3 drafts: `docs/ctrl149_a2_a3_drafts.md` (not part of this freeze).

- Base: TRPL2H5OTB10TWTM (`l2bnmp_mocap_trpl2h5otb10twtm`, CTRL-145 2b, ADOPTED 12/12; flown on ABI 89).
- **One new flag, Python only.** `--dense-inner-cuts` (`src/wnn/control/dense_inner_cuts.py`) re-values the FIXED inner
  cuts of two existing dense ladders. The ladder is fitted in Python and handed to Rust as data. So there is no wheel change,
  and the run flies on controller ABI 94 (deploy-1212-med3, the same wheel as CTRL-148). No ABI 96/97 is claimed.
- **Lineage gate.** The `src/wnn/control` tree moves, so the determinism gate must PASS on THIS tree before the first run:
  `python -m wnn.control_bench.experiment experiments/controller/ctrl149.toml --gate`. The gate compares, with the flag
  off, the ABI 89 wheel + the TWTM tree against the ABI 94 wheel + this tree, on TWTM s1.
  - Pre-checked on the Python side: `tests/controller_ctrl149_dense_inner_cuts.py`. With the flag off, the TWTM s1 recipe gives the same 370 thresholds, calibration token, ctbr dict and 300 parsed arguments on the CTRL-148 tree and on this tree.
- **Setup.** n=3, seeds s1..s3, seed-major. Each run is paired with TWTM sN. `--num-eval-folds 5`, no memory stage (as the base).
- **Model-free** (standing rule): the change is to input ladder values only. There is no observer and no MPCOF part.

## Arm A1 "inner cuts" (`trpl2h5otb10twtmc`)

**Flag delta (one lever):**

    --dense-inner-cuts gyro_xy=0.026:0.08:0.25:0.8,tilt=0.2:0.45:1.2

| row (10 cuts, 5 pairs) | TWTM today (+ side) | A1 (+ side) |
|---|---|---|
| gyro_x / gyro_y, rad/s (`--gyro-xy-ladder dense_hold`) | 0.004, 0.013, 0.026, 0.80 \| q ≈ 1.51-1.57 | **0.026, 0.08, 0.25**, 0.80 \| q unchanged (fitted beyond 0.80, as today) |
| roll_err / pitch_err, deg (`--tilt-err-ladder dense`) | 0.08, 0.20, 0.45 \| q ≈ 2.45-2.98, 9.1-10.7 | **0.20, 0.45, 1.2** \| q re-fitted beyond 1.2 (s1 calibration: 2.84 / 10.43 → 3.99 / 11.87) |

Every other row is byte-identical: 33 of the 37 ladders, the same 37 rows and 370 bits, the same feature count and the same state-prefix layout.
The outer twins (`gyro=0.8:4.5`, `att=0.15:0.65`) are separate rows and do not move.

**Hypothesis.** The 1.5-3 Hz roll limit cycle (86 % of the steady-window gap to MPCOF B88) exists because the
roll-rate feedback is relay-like.
- Everything from 0.026 to 0.80 rad/s (1.5-46 deg/s) is ONE gyro bin. The student reads rate as sign-only there.
- The attitude error is coarse in the same way: 0.45-2.8 deg is one bin.
- Splitting those bins should give the loop proportional rate and attitude damping, which shrinks the limit cycle.

**How the values were chosen (train-side data only, never TEST).** The data are the TWTM s1..s3 student's own
observations from the ABI-49 student sampler, flying the TRAINING plant: nominal run config, seed 149, 32 episodes, hover
(first 2 s dropped) and T=3.5. Scripts and data are in `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/data/ctrl149/`
(`obs.py`, `occ.py`, `*.yaml`).

- **gyro_xy:**
  - 0.08 and 0.25 are the geometric trisection of today's wide bin: 0.026·(0.80/0.026)^{1/3} = 0.081 and ^{2/3} = 0.255.
  - On the student's hover samples, 0.08 sits at the |gyro_x| median (0.068-0.084 rad/s) and 0.25 at its p90-p95 (0.22-0.48).
  - The dropped cuts ±0.004 / ±0.013 are 0.4 / 1.2 σ of the gyro noise (0.0107 rad/s). The new dead band ±0.026 is 2.4 σ.
- **tilt:**
  - 1.2 deg is the geometric middle of today's 0.45-2.8 deg bin (1.12), rounded up toward the hover p90 of |roll_err| (0.97-1.50 deg).
  - The cut it replaces is ±0.08 deg.

**Design check** (the same samples; bin occupancy in %, + side merged with − side, s1 / s2 / s3):

| row, hover | widest inner bin today | A1: the bins that split it |
|---|---|---|
| gyro_x | 0.026-0.80: 78.0 / 80.3 / 76.1 | 0.026-0.08 / 0.08-0.25 / 0.25-0.80: 34.5/36.4/7.1 · 29.4/34.9/16.0 · 35.1/35.2/5.8 |
| gyro_y | 0.026-0.80: 63.7 / 56.9 / 59.5 | 44.5/18.8/0.4 · 36.1/17.4/3.4 · 35.7/21.2/2.5 |
| roll_err | 0.45-2.8 deg: 36.9 / 51.5 / 39.3 | 0.45-1.2 / >1.2: 31.0/6.1 · 38.2/15.8 · 32.9/7.0 |
| pitch_err | 0.45-2.8 deg: 23.2 / 55.7 / 40.6 | 22.3/1.0 · 37.8/20.3 · 32.9/7.8 |

**Price, stated before the run:**
- The innermost hover bins widen: gyro below 0.026 (today 3 bins, 19-42 % of hover samples) and tilt below 0.2 deg (today 2 bins, 20-42 %).
- Hold resolution below 1.5 deg/s and 0.2 deg is spent to resolve the 1.5-46 deg/s and 0.45-2.8 deg band where the limit cycle lives.
- At T=3.5 the gyro bins also split: gyro_y's 0.026-0.80 bin (78-84 % of samples) becomes three bins, the widest at 39-45 %. The 1.2-4 deg tilt bin is new.
- T=3.5 tracking could move either way. That is why it is a guarded component of the vector.

**Prediction (n=3, paired vs TWTM sN):**
1. **Mechanism, report-only.** The steady-window (t ≥ 8 s) 1-10 Hz tilt-deviation rms is at least halved on 3/3 seeds. TWTM measures 1.14 deg on TEST units 99990101 + 99990118, eps 0-15. It is measured with the diagnosis decomposition (`gap_hold_scripts/decomp.py` + `trace_hold.py`, preserved in the data dir) on the same pre-named units and episodes. The 1-5 Hz share of steady power and the roll/pitch amplitude ratio drop.
2. **Hold, all-in mocap, 35 TEST units x 100 eps.** steady and err are down on 3/3 seeds. TWTM is at 0.738 / 1.211 / 1.209 steady and 1.053 / 1.468 / 1.509 err. Stable is not worse.
3. **Track (figure-8, all + nom, T=15/5.5/3.5).** T=15 / 5.5 are held. T=3.5 success and RMSExy are not worse beyond seed noise. The CTRL-121 / 128 / 137 bar applies: a T=3.5 loss decides against adopting.
4. **Lag sensitivity, if the read is ambiguous (one-factor cells, report-only).** The lag10 → lag30 steady increment shrinks toward MPCOF's flat ~0.

**Adopt** = consistently better in the expected direction across the seeds, no magnitude bar, judged by Luiz on the whole
vector: the hold all-in + mocap table and the track table, all + nom, T=15/5.5/3.5. n=3 first; n=5 only if ambiguous.

**Would refute the hypothesis:**
- The 1-10 Hz term does not drop, or drops on fewer than 2/3 seeds, while the ladder demonstrably splits the band (satobs occupancy). The limit cycle is then not relay quantization of the inputs. Candidates would be the twin dilution (A2) or selection (A3), or a loop-gain property of the learned table.

## Scoring (same stages as CTRL-148)

`track:all, track:nom, allin, allin_pos, probe, sat, sat_pair, satobs, hold_trace`, mocap, periods 15 / 5.5 / 3.5.
- satobs (`--student-T 3.5,5.5,hold`) gives the occupancy read of the new cuts.
- The mechanism decomposition above is a report-only add-on, run once after the 3 runs end. It is the CTRL-149 mechanism table, not an adoption gate.
- TEST is the report partition only. The cut values were set from training-plant student samples, and nothing in this arm was tuned on TEST.

## Launch notes (for whoever launches; NOT launched by the author)

- Do not start while the box is busy: the CTRL-148 queue, IDS 7752 (never stop or pause IDS) and DEPLOY-1212 (it installs ABI 94 into the shared venv). One controller run at a time. The order is `--dry-run` → `--gate` → freeze → live.
- **Run-worktree winner paths (bug 12/12).** phased_ga runs with cwd = the checkout the driver runs from. A relative `--save-winner logs/controller/ctrl48/...` from a run worktree therefore landed in that worktree's `logs/`, where no scorer reads.
  - Fixed at source on this branch: `arm_argv.anchor_save` anchors every arm save path at the shared controller logs root (`BenchPaths.logs`).
  - It refuses any other relative save path. Training is unaffected, because paths are not inputs to it.
  - Tested in `tests/control_bench_driver_test.py`.
  - The ctrl148-run symlink workaround (`logs/controller/ctrl48 -> /Users/lacg/wnn/logs/controller/ctrl48`) is no longer needed for runs built by this driver. It is harmless to keep it as a belt.

## Amendment 1 — n=5 (Luiz 13/12/2026 ~16:05 EST, after the n=3 read; before any s4/s5 data)

The n=3 read is ambiguous, so the standing rule "n=3 first, n=5 if ambiguous" applies:
- T=3.5 RMSExy is lower on 3/3 seeds (0.259 / 0.235 / 0.270 vs TWTM 0.286 / 0.263 / 0.288), and RMSE3 on 2/3 (s3 tied).
- T=3.5 success is 99.2 / 99.5 / 98.6 vs 99.1 / 99.6 / 99.3. The loss is s3 (49 vs 24 fails).
- Hold err is lower on 2/3 seeds. Hold steady is lower on 1/3. s1 is the outlier: steady 2.23 vs 0.74 deg.
- Mechanism (prediction 1): the 1-10 Hz term is halved on 0/3 seeds. It drops on s3 only (-24 %). It rises ×3.3 on s1 and +23 % on s2.
  The data is in wnn7/data/ctrl149/wobble_1to10hz_1312.yaml.

**Extension:** TWTM has no s4/s5, so BOTH arms fly s4 and s5, seed-major: TWTM s4, TWTMC s4, TWTM s5, TWTMC s5.
- Each run is built from its parent's flown s1 recipe with `--base-seed 31337000+s` (`[parent] seed = 1`).
- TWTM is the flown a89 recipe with no flag delta, on ABI 94. Flag-off determinism vs ABI 89 PASSED on this tree.
- Spec `experiments/controller/ctrl149_n5.toml`. The run lines are tagged 'C149X'.
- Queue: after C151Q, before C152Q (Luiz).

**Unchanged:** the read and the adopt rule are the same as above, now on n=5. They cover the whole vector: hold all-in + mocap, and
track all + nom at T=15/5.5/3.5. Prediction 1 stays report-only. A T=3.5 loss still decides against adopting.
