# CTRL-129 prereg: TRPL2H5B10 (one more cut pair per input row, on the TRPL2H5 tracking base)

**Status: FROZEN (Luiz 06/12/2026 07:05 EST approved the CTRL-127 plan, lever 2: "--bits-per-feature 10. No code. First dry-run that the TRPL2H5 recipe accepts it"; arm TRPL2H5B10 = TRPL2H5 + `--bits-per-feature 10`, n = 3, paired by seed vs TRPL2H5).**

Plane CTRL-129 (child of CTRL-127) holds the story and the rulings; this file is the driver's prereg pointer.
Spec: `experiments/controller/ctrl127.toml` (arm `trpl2h5b10`, interleaved seed-major with CTRL-128's `trpl2h5o`).

## Base, arm, mechanism

- Base: TRPL2H5 (`l2bnmp_mocap_trpl2h5` = TRPL2 + `--steps 5000`, adopted 05/12 on CTRL-116 n=3).
- Arm: TRPL2H5B10 (`l2bnmp_mocap_trpl2h5b10`) = TRPL2H5 + `--bits-per-feature 10`. Nothing else changes. No code.
- Mechanism: every input row's thermometer gets 10 cuts instead of 8 (28 rows: 280 input bits instead of 224). The
  address width (grid bits 24) is unchanged; the input POOL each neuron draws from grows by 25 %.
  Dry-run (06/12, the TRPL2H5 s1 argv + `--bits-per-feature 10`, the full ladder fit the run does): accepted, no
  refusal (the yaw-lead and yaw-integral-dense ladders, which need 8, are off in this recipe). The new pair lands:
  - roll_err / pitch_err (dense tilt ladder): +-0.045 rad (2.6 deg), splitting today's 0.45-7.6 deg bin;
    outer cut 0.16 rad (was 0.136);
  - gyro_x / gyro_y (dense_hold): +-1.53 rad/s OUTSIDE today's 0.8 cut, not inside the 0.026-0.8 gap;
  - quantile rows (e, v, abp, ...): one more quantile pair (e.g. abp_r outer 0.12 rad, e_y 0.21-0.25 m);
  - ev / ar (CTRL-107 fixed): r = (B/C)^(1/5): ar 0.1/0.23/0.55/1.28/2.99, ev 0.01/0.029/0.083/0.24/0.69.

## Hypothesis and expected direction (whole vector)

The attitude loop's inputs are coarse exactly where fast figures and the hover tail live: roll_err has one bin from
0.45 to 7.6 deg, and on the all-in hold (TEST unit 99990118, mocap, scorer attitude error) 58-74 % of the TRPL2H5
s1-s3 samples fall in that range. One more cut pair per row gives the attitude loop a finer address there.

Expected, paired by seed vs TRPL2H5 sN:
- hold all-in 10 s + mocap: err / steady down, stable no worse;
- track T=5.5 and T=3.5 (all + nom): succ up / RMSExy down;
- track T=15 (all + nom): no worse.
Risk named in advance: input-pool dilution (ctrl49 F2: more input bits per neuron draw, each less informative).

Adopt = consistently better in the expected direction across the seeds, no magnitude bar, judged by Luiz on the
whole vector (track table all + nom T=15/5.5/3.5, hold all-in + mocap table). n=3 first; n=5 only if ambiguous.

## Pre-launch check (b), the hover one-bin share (06/12/2026)

- All-in hold trace on the base (mocap sensor, the production read; hold_trace with the CTRL-127 sensor fix), TEST
  unit 99990118 (the unit of the earlier TRPL2H5A proxy), scorer attitude error (trace col 35, the magnitude):
  57.6 / 74.0 / 67.1 % (s1/s2/s3) of samples in 0.45-7.6 deg (54.5 / 73.6 / 65.1 % after the first second),
  median 0.52 / 0.71 / 0.61 deg. TRPL2H5A s1 on the same unit: 67.2 %. The 67 % proxy holds on the base.
  (A first pass without ALLIN_POS_SENSOR scored the truth sensor and is discarded: logs/controller/ctrl127/checks/truth_invalid/.)
- The student's own roll_err input in nominal hover (sat_probe --student-obs, training plant, 10 s, first second
  dropped): 14.2 / 18.0 / 17.1 % (s1/s2/s3) in the two 0.45-7.6 deg bins; pitch_err 15.7 / 13.3 / 16.1 %. gyro_x:
  38-48 % in the two 0.026-0.8 rad/s bins (bpf 10 does not split those, see above).
- So the 58-74 % is the attitude-error MAGNITUDE on the stressed TEST cell; on the per-axis input in nominal hover the
  same range holds 13-18 %. Both are stated; the hold read decides. The fast-figure case (roll_err past 7.6 deg on 62-76 % of
  T=3.5 steps, gyro_x past 0.8 rad/s on 60-71 %) is unchanged.

## Design

- s1-s3, seed-major, interleaved with CTRL-128 (L1 s1, L2 s1, L1 s2, ...), ABI 85, lineage determinism (parent ABI
  84, site84 + src_trpl2, base TRPL2H5 s1).
- Read: the standard per-run scoring plus the `satobs` stage (the inputs vs their cuts, T=3.5 / 5.5 / hover).
- Cost: ~3 h per run (TRPL2H5 walls 2.7-3.8 h; the wider input pool adds a little), 3 runs; peak RSS 8-11 GB;
  flash: address width unchanged, keys a hypothesis.
