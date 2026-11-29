# CTRL-91 prereg: two one-flag levers on l2bnmw — roll/pitch integral leak (`l2bnmwi`) and measured rate error (`l2bnmwr`)

Written 28/11/2026, before any CTRL-91 flight (Luiz approved both arms 28/11). Driver
`logs/controller/ctrl91/ab_lev91.sh` (controller ABI 70). Base: l2bnmw (adopted BASE, Luiz 28/11). Yardstick: the
CTRL-83 golden joint-OOD cell `all` (`docs/ctrl83_stress_panel_prereg.md` Amendments 3+4, `ctrl83/cells.py`
`ALL_LEVELS`: wear U(0.64,1.44), mass ±0.38, lag U(0.16,0.24) s, noise ×1.2, inertia ±0.20, latency 8-12 ms).
Model-free only: neither arm adds an observer or an MPCOF part.

## Arms (argv = the flown l2bnmw sN DEDUPED argv + ONLY the arm flag appended; tag `C-S2-d_wposx2_a70_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_<arm>_full_sN`)

```
arm      | flag(s) appended          | what moves (resolver token)                          | what does NOT move
---------+---------------------------+------------------------------------------------------+-----------------------------
l2bnmwi  | --integral-leak 0.9995    | integral_leak 0.99 -> 0.9995 (roll_i, pitch_i)       | yaw integral: l2bnmw already
         |                           |                                                      | pins --yaw-integral-leak 0.9995
l2bnmwr  | --obs-rate-err            | rate-err ON, tau 0.05 s (default), axes roll,pitch,  | everything else
         |                           | yaw (default mask 7): +3 input features              |
```

Everything else is l2bnmw sN byte for byte (anchor nominal, training spread wear ±0.30 + lag U(0.15,0.30), TEST
35 units, VAL stage-select, rule P, `--num-eval-folds 5`, calibration token
`eps:200,regime:flown,ladder:quantile,yaw:dense,tilt:dense,gyroz:dense,gyroxy:dense_hold`). The driver checks the
argv statically (arm argv minus its flag == the l2bnmw argv) and through phased_ga's own resolver (only the lever
token moves; a digest of every other resolved arg is equal).

`--integral-leak` is read by exactly three features (`controller.rs` compute_features and `controller_rollout.metal`):
tilt_i (`--obs-tilt-i`, NOT in l2bnmw), roll_i and pitch_i (`--obs-peraxis-i`). yaw_i_pa / yaw_err_i read
`yaw_integral_leak`, which l2bnmw sets to 0.9995 itself. So the arm is roll/pitch only, with no code change.

## Hypotheses (with mechanism)

- **l2bnmwi.** With leak 0.99 per 1 ms step the roll/pitch "integral" inputs have a ~0.1 s time constant: they are
  a low-passed P term, not an integrator. A worn motor (the golden cell's wear factor reaches 0.64) needs a
  SUSTAINED corrective torque, and the CTBR held roll/pitch command already tracks the imbalance (r 0.82 / 0.86).
  A ~2 s leak (as yaw has had since ARM 3) makes roll_i/pitch_i proportional to the integrated hold error, so the
  memory can address "this unit needs a standing trim" directly. Expected: lower steady and err on `all`, fewer
  wear-driven fails.
- **l2bnmwr.** The firmware rate loop's tracking error e = rate_sp − gyro is a model-free reading of the lag-driven
  transient (the rate loop is behind its setpoint exactly while the rotors lag) and of an unmodelled yaw torque. On
  the golden cell lag reaches 0.24 s and latency 12 ms, where a lag signal should matter more than at nominal.
  Expected: lower err (transient) and lower steady via the yaw hold on `all`.

## Rule (n = 3 per arm, pairs <arm> sN vs l2bnmw sN, N = 1, 2, 3; each arm judged on its own)

**Read ON THE GOLDEN CELL `all`** (35 TEST units × 100 episodes, `ctrl83/data/<k>__all.npz`; the l2bnmw sN rows
already exist on the ABI-70 grid). Luiz's rule: better only if consistently better in the expected direction and
not worse elsewhere, with no magnitude bar. Drop at n=3 if, on `all`:
(A) err is not lower than l2bnmw's on a majority of seeds, or (B) steady is higher on a majority, or
(C) the arm's total fails over the 3 seeds exceed l2bnmw's total by more than 5 % (proportional, as CTRL-90
Amendment 2), or (D) there are more fails than l2bnmw on a majority.
Stable is floored from fails. The whole vector (stable / err / steady / pos / fails) is shown as values.
A survivor goes to n=5 on Luiz's word. The two arms are not compared with each other for adoption.

**In-range TEST (`nom`)** is a REFERENCE row: values next to `all`, no veto in A-D; its job is gate G4 (reproduce
the logged END).

## Readout per END (automatic in the driver, CPU, nice 15)

`run_grid.py --controllers <arm>_sN --cells nom,all --no-row-b` → `L91 STRESS` line in `ctrl48/runs.log`;
`stress_table.py` shows the rows (`ctrl83/cells.py` EXTRA_WNN carries both arms). A readout failure is logged as
`L91 STRESS FAIL` and does not stop the block.

## Risks

- **l2bnmwi — ladder shape, not saturation of fixed cuts.** roll_i / pitch_i are in no fixed-cut family
  (TILT_ERROR_FEATURES = roll_err / pitch_err only), so they keep the plain QUANTILE ladder, refitted from the 200
  flown calibration episodes: the 20× larger magnitude (steady-state gain 1/(1−leak): 100 → 2000) is absorbed by the
  refit, and the out-of-ladder mass stays the construction's ~1/(b+1) per tail. The risk is the distribution's SHAPE:
  with ~2 s memory the initial-transient windup dominates the samples, so the quantile cuts spread over windup
  values and the hold-scale resolution near 0 gets coarser. Windup can also bias the hold for ~2 s after the
  recovery (overshoot): watch steady and the early-episode err. If either loses, the dense-integral ladder (as
  CTRL-79 for yaw) is the follow-up, and that needs code.
- **l2bnmwr — the yaw axis.** CTRL-69 (on N0) flew rate-err on roll,pitch only plus rate-I on yaw; err was slightly
  better and steady worse at nominal, so it was not adopted. This arm uses the brief's plain flag (all three axes,
  no rate-I), so it is not a re-fly of CTRL-69: the CTRL-69 precheck called the yaw rate-err a "copycat
  channel" (N0-driven E50 −0.15). +3 inputs also changes what the grid can fit at equal size. A steady
  loss on `all` would repeat the nominal finding.
- Both arms fly on ABI 70 and pair with l2bnmw on ABI 68 (ABI 70 flag-off == 68, pinned by
  `tests/controller_ctrl87_flag_off.py` / `controller_ctrl83_flag_off.py`), the same convention as CTRL-90.
- The driver asserts ABI 70 and aborts on any other wheel.

## Timing

6 flights (s1: i, r; s2: i, r; s3: i, r; seed-major), one at a time, ~1 h each (l2bnmw s1-s3 took 56-62 min) plus
~1 min of stress scoring per END: ~6.2 h. The driver waits for the CTRL-90 block (`Z90 DONE`, ~3 h after its
16:10 EST start) and for no controller running, then starts by itself. Yields to the IDS worker (one controller run
at a time).

## Amendment 1 (28/11/2026, before any CTRL-91b flight): base reverted to l2bnm; the arms re-fly as `l2bnmi` / `l2bnmr`

Luiz 28/11 reverted the controller base from l2bnmw to **l2bnm** (= l2b + `--anchor-mass nominal`, flown on ABI 66,
tags `C-S2-d_wposx2_a66_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnm_full_sN`, N = 1..3). The l2bnmw-based block
(`ab_lev91.sh`) was stopped and its partial `l2bnmwi` s1 voided (`ctrl48/void/*.stopped_base_reverted_20261128`);
nothing from it is read. The same two levers fly on l2bnm, driver `logs/controller/ctrl91/ab_lev91b.sh` (ABI 70):

```
arm     | flag appended             | what moves (resolver token)                       | what does NOT move
--------+---------------------------+---------------------------------------------------+-----------------------------
l2bnmi  | --integral-leak 0.9995    | integral_leak 0.99 -> 0.9995 (roll_i, pitch_i)    | yaw integral: l2bnm pins
        |                           |                                                   | --yaw-integral-leak 0.9995
l2bnmr  | --obs-rate-err            | rate-err ON, tau 0.05 s, axes roll,pitch,yaw (7)  | everything else
```

Tags `C-S2-d_wposx2_a70_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_<arm>_full_sN`. Argv = the flown l2bnm sN DEDUPED
argv + exactly the arm flag (so the training spread is l2bnm's: wear ±0.20 per episode, lag fixed 0.20 s; no
`--train-*` flag). Cross-ABI (66 → 70): the seven parser keys added since ABI 66 (`--train-motor-asym-mag`,
`--train-motor-asym-range`, `--train-motor-lag-range`, `--train-mass-jitter`, `--train-noise-scale`,
`--train-inertia-jitter`, `--train-latency-range`) must resolve to their flag-off default on both argvs (driver token
`new66 off`, abort otherwise); flag-off == the previous build is pinned by `tests/controller_ctrl87_flag_off.py`
(68 vs 66) and `tests/controller_ctrl89_flag_off.py` (70 vs 69). The driver aborts if anything but the arm token
moves in the resolver digest.

**Read (replaces the l2bnmw pairing above).** Pairs `<arm> sN` vs **l2bnm sN**, N = 1, 2, 3, each arm on its own,
rules A-D on the golden cell `all` (the Amendment-5 cell of `docs/ctrl83_stress_panel_prereg.md`: loss-only wear
U(0.64, 1.00) per motor + mass ±38 % + lag U(0.16, 0.24) s + noise ×1.2 + inertia ±20 % + latency 8-12 ms, T/W
floor 1.44; the l2bnm sN `all` / `nom` rows already exist, ABI 70 grid, `ctrl83/data/l2bnm_sN__{all,nom}.npz`).
Drop at n=3 if, on `all`: (A) err not lower than l2bnm's on a majority of seeds; (B) steady higher on a majority;
(C) the arm's total fails over the 3 seeds exceed l2bnm's total by more than 5 % (proportional: drop if
Σfails_arm > 1.05 × Σfails_l2bnm); (D) more fails than l2bnm on a majority. Stable floored from fails; the whole
vector shown as values. `nom` stays a reference row (gate G4, no veto).

**Comparator.** MPCOF eq-info (row B) is THE comparator row in every table, printed first in each cell; MPCOF
est-fed is labelled "MPCOF est-fed (row A)"; PID firmware and LQI follow. `ctrl83/stress_table.py` defaults to
l2bnm + l2bnmi + l2bnmr (the retired l2b / l2bnmw / l2bnmwz rows only behind `--legacy`).

**Timing.** 6 flights seed-major (s1: i, r; s2: i, r; s3: i, r), ~1 h each (l2bnm s1-s3 ~1 h) + ~1 min of stress
scoring per END: ~6.2 h. Starts as soon as no controller is running; yields to the IDS worker.
