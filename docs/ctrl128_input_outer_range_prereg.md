# CTRL-128 prereg: TRPL2H5O (the input ladders reach the physical range, on the TRPL2H5 tracking base)

**Status: FROZEN (Luiz 06/12/2026 07:05 EST approved the CTRL-127 plan, lever 1: "physical-range ladders ... keep the fine inner cuts, so hover resolution is unchanged ... default OFF"; arm TRPL2H5O = TRPL2H5 + `--input-outer-range abp=2:0.4,pos=2:0.9,vel=2:2.5,ev=2:1.5,ar=2:6.5`, n = 3, paired by seed vs TRPL2H5).**

Plane CTRL-128 (child of CTRL-127) holds the story and the rulings; this file is the driver's prereg pointer.
Spec: `experiments/controller/ctrl127.toml` (arm `trpl2h5o`, interleaved seed-major with CTRL-129's `trpl2h5b10`).

## Base, arm, mechanism

- Base: TRPL2H5 (`l2bnmp_mocap_trpl2h5` = TRPL2 + `--steps 5000`, adopted 05/12 on CTRL-116 n=3).
- Arm: TRPL2H5O (`l2bnmp_mocap_trpl2h5o`) = TRPL2H5 + `--input-outer-range abp=2:0.4,pos=2:0.9,vel=2:2.5,ev=2:1.5,ar=2:6.5`.
  Nothing else changes.
- Mechanism (`src/wnn/control/input_outer_range.py`, Python only, no wheel, no ABI move): on the rows abp_r/abp_p,
  e_x/e_y, v_x/v_y, ev_x/ev_y, ar_x/ar_y, the run's own ladder (the quantile fit, or CTRL-107's fixed ev/ar ladder)
  keeps its 2 innermost cut pairs exactly; the 2 outer cuts of each half are replaced by a geometric pair from the
  outermost kept cut to +-B, the last cut exactly at B. It applies at every fit site (the run's calibration, the
  student refit after GRID, every held-out / VAL / TEST re-fit and the scorers' train-seed fit). Address width,
  bits per feature and every other row are unchanged. Flag off is byte-identical (cross-tree test below).
- B = the measured T=3.5 p99 of |x| on the student's own observations (check (a), max over s1-s3): abp 0.4 rad
  (abp_r p99 0.33/0.39/0.38), pos 0.9 m (e_y 0.94/0.89/0.82; the crash radius is 1 m), vel 2.5 m/s (v_y
  2.06/2.64/2.37), ev 1.5 m/s (ev_y 1.08/1.73/1.28), ar 6.5 m/s^2 (ar_y 6.44, the reference amplitude).

## Hypothesis and expected direction (whole vector)

TRPL2H5's T=3.5 failure is a slow sideways drift (mocap, s1, 35 TEST units: y DC 0.33 -> 0.56 m lap 1 -> last lap
on the failed episodes, 0.32 -> 0.48 m on the survivors; B88 on unit 101 shrinks 0.12 -> 0.08 m) while its feedback
inputs are past their outer cuts on 60-84 % of steps; it flies like MPCOF row A (no bias compensation). A student
that can see the attitude bias and the offset past the old cuts behaves like row B: the drift stops growing.

Expected, paired by seed vs TRPL2H5 sN:
- track T=3.5 (all + nom): succ up, RMSExy down;
- track T=5.5 (all + nom): RMSExy / tail down, succ no worse;
- track T=15 (all + nom): no worse;
- hold all-in 10 s + mocap: err / stable / steady flat (the inner cuts, the hover addresses, are kept);
- mechanism read (satobs stage): the share of T=3.5 student samples past the outermost cut falls from 60-84 % to a
  few % on abp / pos / vel / ev / ar.

Adopt = consistently better in the expected direction across the seeds, no magnitude bar, judged by Luiz on the
whole vector (track table all + nom T=15/5.5/3.5, hold all-in + mocap table). n=3 first; n=5 only if ambiguous.

## Pre-launch checks (06/12/2026, TRPL2H5 s1-s3, sat_probe --student-obs 32, seed 116, training plant)

|x| p99 of the student's own inputs (s1/s2/s3):

| row | outer cut today | T=3.5 | T=5.5 | hover |
|---|---|---|---|---|
| abp_r (rad) | 0.10/0.097/0.091 | 0.33/0.39/0.38 | 0.17/0.18/0.17 | 0.009/0.020/0.013 |
| abp_p (rad) | 0.105/0.10/0.10 | 0.22/0.24/0.22 | 0.11/0.12/0.12 | 0.012/0.014/0.016 |
| e_x (m) | 0.23/0.22/0.23 | 0.46/0.60/0.56 | 0.28/0.34/0.31 | 0.26/0.28/0.29 |
| e_y (m) | 0.22/0.19/0.20 | 0.94/0.89/0.82 | 0.37/0.38/0.36 | 0.34/0.46/0.35 |
| v_x (m/s) | 0.86/0.86/0.81 | 1.69/1.64/1.68 | 1.10/1.13/1.17 | 0.14/0.14/0.15 |
| v_y (m/s) | 0.86/0.82/0.80 | 2.06/2.64/2.37 | 1.11/1.17/1.11 | 0.13/0.15/0.15 |
| ev_x (m/s) | 0.53 | 0.59/0.64/0.59 | 0.26/0.26/0.24 | 0.14/0.14/0.15 |
| ev_y (m/s) | 0.53 | 1.08/1.73/1.28 | 0.34/0.32/0.31 | 0.13/0.15/0.15 |
| ar_x (m/s^2) | 2.42 | 3.22 | 1.30 | 0 |
| ar_y (m/s^2) | 2.42 | 6.44 | 2.61 | 0 |

Hover (hold_frac 1, 10 s, first second dropped) keeps abp and v inside the 2nd cut pair (< 4 % beyond), so their
hover addresses do not move. e_x / e_y use the whole ladder in hover (the 0.5 m start offset; hover p99 0.26-0.46 m),
so on pos the 3rd cut moves from about 0.10-0.13 m to about 0.20-0.26 m: that is the one place hover resolution is
traded for range (measured below).

Design check (the spec applied to each winner's own fitted ladder, the student's raw samples; s1/s2/s3):

| row | hover samples whose code changes | T=3.5 past the outer cut, today -> L1 | T=5.5 today -> L1 |
|---|---|---|---|
| abp_r | 0.00/0.01/0.00 % | 74/79/79 % -> 0.0/0.7/0.3 % | 52/55/59 % -> 0 % |
| abp_p | 0.00/0.01/0.01 % | 62/63/67 % -> 0 % | 7/18/21 % -> 0 % |
| e_x | 10.9/12.0/11.0 % | 36/46/28 % -> 0 % | 6/5/8 % -> 0 % |
| e_y | 20.7/33.7/19.4 % | 84/76/74 % -> 3.1/0.9/0.2 % | 10/17/10 % -> 0 % |
| v_x | 0 % | 60/65/64 % -> 0.0/0.0/0.1 % | 33/37/43 % -> 0 % |
| v_y | 0 % | 63/73/72 % -> 0.0/2.0/0.4 % | 31/38/41 % -> 0 % |
| ev_x | 1.0/0.8/1.2 % | 3/4/2 % -> 0 % | 0 % |
| ev_y | 0.6/1.0/1.6 % | 17/34/14 % -> 0.2/2.0/0.4 % | 0 % |
| ar_x | 0 % | 46 % -> 0 % | 0 % |
| ar_y | 0 % | 76 % -> 0 % | 24 % -> 0 % |

So the hover addresses are unchanged on abp, v, ev and ar (<= 1.6 % of hover samples change code). On pos they
change for 11-34 % of hover samples, all inside the 0.08-0.26 m band of the start-offset recovery: hover already uses
the whole pos ladder, so no outer extension of e_x / e_y can leave it untouched at 8 bits. This is the one stated
trade in L1 and the reason the hold read is part of the vector.

## Design

- s1-s3, seed-major, interleaved with CTRL-129 (L1 s1, L2 s1, L1 s2, ...), ABI 85, lineage mode determinism
  (parent ABI 84, ref_site site84 + ref_src src_trpl2, base TRPL2H5 s1): flag-off ABI 85 + this checkout must
  reproduce the ABI-84 TRPL2H5 tree (`--gate`).
- Flag-off identity: `tests/controller_ctrl128_input_outer_range.py` (cross-tree vs 1ca337f4 on its own ABI-85
  wheel: 224 thresholds, calibration token, ctbr, 284 parsed args equal; flag on moves exactly the 10 named rows,
  each = reach(its flag-off ladder) with the 2 inner pairs byte-identical).
- Read: per run, the standard scoring (track all + nom T=15/5.5/3.5, hold all-in + mocap, fail probes, SAT) plus the
  `satobs` stage (every input row's own observations vs its cuts at T=3.5 / 5.5 / hover, with quantiles).
- Cost: ~3 h per run (TRPL2H5 walls 2.7-3.8 h), 3 runs; peak RSS 8-10 GB; flash: address width unchanged, keys a
  hypothesis (+10-30 %), inside the H743 headroom (TRPL2H5 pef64 1.11-1.34 MB of 2 MB).

## Later (not launched with this prereg)

- L3 = L1 + L2 combined, only if both moved in the expected direction.
- L4 = fast-period share (fastmix 0.3 -> 0.5, low end 3.0) on top of L1, only once this n=3 read exists.
Both get prepared and gated when their prerequisites hold, and wait for Luiz's go-ahead.
