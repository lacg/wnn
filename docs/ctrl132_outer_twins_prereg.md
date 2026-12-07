# CTRL-132 (CTRL-127 L6): TRPL2H5O + outer twins of the attitude-loop rows — preregistration (07/12/2026)

**Status: FROZEN 07/12/2026 ~00:15 EST.** Approved by Luiz 06/12/2026 ~23:20 EST ("let's test #1, #2 and #3", after
reading the CTRL-127 diagnosis that ranked this lever #2). Plane CTRL-132 (child of CTRL-127). Spec
`experiments/controller/ctrl131.toml` (both CTRL-131 and CTRL-132 arms, interleaved seed-major), 'C131Q' lines.

- Base: TRPL2H5O (`l2bnmp_mocap_trpl2h5o`), adopted by Luiz 06/12/2026 at n=3 (CTRL-128).
- Arm TRPL2H5OT (`l2bnmp_mocap_trpl2h5ot`). Arm flags (driver-checked spelling):
  `--obs-outer-twins gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7` and
  `--skip-stages connections,bits,memory`.
- Controller ABI 86, shared with CTRL-131 (one build; flag off = ABI 85 bit for bit — see the CTRL-131 prereg for the
  tests and the lineage determinism gate).

## The input

For every row of the named groups (gyro = gyro_x/gyro_y, att = roll_err/pitch_err, atti = roll_i/pitch_i,
acc = acc_x/acc_y, vz), one more student row `<row>_o` that carries the SAME raw value, appended after the tracking
rows (9 rows; 28 -> 37 features, inside the Metal kernel's 40-feature / 168-float ring capacity). Its ladder is FIXED,
not fitted: 4 cuts per side, log-uniform from the source's outer cut C out to the bound B (`outer_twins.py`):

    m_k = C * (B / C)^(k / 4),  k = 1 .. 4  (the last cut exactly at B), mirrored

so every twin cut lies past the source's outer cut and the source row keeps EVERY cut (hover resolution unchanged; in
hover the twin is one constant code). With bits_per_feature fixed at 8 a cut cannot be added to a row, and moving the
source's outer cuts would cost hover resolution (gyro_x puts 9-25 % of hover samples in its 0.026-0.8 rad/s bin), which
is why the twin and not a wider source ladder. C and B per group (source raw units), C = the source's outer cut on
TRPL2H5O s1-s3, B = the max T=3.5 p99 of the group on s1-s3 (satobs):

| group | rows | C (outer cut) | B (T=3.5 p99) |
|---|---|---|---|
| gyro | gyro_x, gyro_y (rad/s) | 0.8 (fixed dense_hold ladder) | 4.5 (gyro_x p99 4.27-4.55) |
| att | roll_err, pitch_err (rad) | 0.15 (0.127-0.152) | 0.65 (roll_err p99 0.55-0.64) |
| atti | roll_i, pitch_i (integral units) | 11 (9.8-11.6) | 60 (roll_i p99 48.7-58.5) |
| acc | acc_x, acc_y (m/s^2) | 0.67 (0.62-0.67) | 1.7 (p99 1.30-1.72) |
| vz | vz (m/s) | 0.11 (0.106-0.117) | 0.7 (p99 0.41-0.72) |

The twins inherit their source's axis family (receptive fields `axis`). Model-free: copies of rows the student
already reads. Same tracking-rows requirement (raised in the CTRL-131 prereg).

## Why (CTRL-127 diagnosis, 06/12/2026)

After CTRL-128 every row it re-laddered is in range at T=3.5 (0 % past cut), but the attitude-loop rows still clip
(satobs, TRPL2H5O s1 / s2 / s3, T=3.5): gyro_x 53 / 60 / 61 % past +-0.8 rad/s, roll_err 50 / 61 / 66 %,
roll_i 60 / 68 / 73 %, acc_x 57 / 56 / 62 %, acc_y 57 / 62 / 62 %, vz 30 / 40 / 34 % (and 12-17 % even in hold);
pitch 8-39 %. In tracking these thermometers read sign + big/small (gyro_x occupancy: 0-1 % in its middle bins at
T=3.5). Roll (the y axis, the figure's 2w axis) is the bottleneck, and the x fundamental gain is 0.75-0.81 (fundamental
error 0.15-0.20 m) — a tilt-scaling deficit a saturated attitude loop would produce. Source files:
`logs/controller/ctrl116/diag/satobs_l2bnmp_mocap_trpl2h5o_s{1,2,3}.json`,
`logs/controller/ctrl116/diag/gainphase_l2bnmp_mocap_trpl2h5o_s{1,2,3}__all+pos-mocap-087307d6_T3.5.json`.

## The memory stage is dropped

As in CTRL-131 (Luiz 06/12/2026; the evidence that dropping the MEMORY#k candidates leaves TRPL2H5O s1-s3's
headlines unchanged is in `docs/ctrl131_pos_err_xy_i_prereg.md`).

## Hypothesis and expected direction (whole vector)

A student that resolves its attitude loop past the hover cuts can scale tilt and tilt rate with the demand on fast
figures. Expected, paired by seed vs TRPL2H5O sN (mocap, 35 TEST units x 100 eps):
- track T=3.5 (all + nom): x gain toward 1 / RMSExy down, succ up;
- track T=5.5: RMSExy down or flat, succ no worse;
- track T=15: no worse;
- hold all-in 10 s + mocap: flat (the source rows keep every cut); risk: nine more rows dilute the receptive fields
  (CTRL-129 b10 was negative with one more cut pair on EVERY row) — watched, not a veto by itself.

Adopt = consistently better in the expected direction across the seeds, no magnitude bar, judged by Luiz on the whole
vector. n=3 first (s1-s3), n=5 only if ambiguous.

## What will not be claimed

Not an MPCOF-gap closure claim at n=3; a T=3.5 gain with a hold cost is reported as a trade. Retrain-to-retrain
variation is named when one seed carries the result. A twin is not a per-row bits_per_feature: if this arm helps, the
per-row ladder width is the follow-up question, not a conclusion.
