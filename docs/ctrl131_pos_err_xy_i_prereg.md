# CTRL-131 (CTRL-127 L5): TRPL2H5O + a leaky xy position-error integral input — preregistration (07/12/2026)

**Status: FROZEN 07/12/2026 ~00:15 EST.** Approved by Luiz 06/12/2026 ~23:20 EST ("let's test #1, #2 and #3", after
reading the CTRL-127 diagnosis that ranked this lever #1). Plane CTRL-131 (child of CTRL-127). Spec
`experiments/controller/ctrl131.toml` (both CTRL-131 and CTRL-132 arms, interleaved seed-major), 'C131Q' lines.

- Base: TRPL2H5O (`l2bnmp_mocap_trpl2h5o`), adopted by Luiz 06/12/2026 at n=3 (CTRL-128).
- Arm TRPL2H5OI (`l2bnmp_mocap_trpl2h5oi`). Arm flags (driver-checked spelling):
  `--obs-pos-err-xy-i 0.9995` and `--skip-stages connections,bits,memory`.
- Controller ABI 85 -> 86 (ram_controller only; the IDS worker wheel is untouched). Flag off = ABI 85 bit for bit:
  `cargo test -p ram_controller` 677/677 (flag-off pins, every CPU/GPU parity sweep) plus the new
  `ctrl131_xtail_tests` (CPU == GPU score / split / walk with the rows on; the empty block == the ABI-85 controller),
  and the driver's lineage determinism gate on TRPL2H5O s1 (old = the ABI-85 wheel + the parent's src tree; new = ABI 86
  + this checkout, flag off) before the first run.

## The input

Two student rows after the tracking rows, `e_x_i` and `e_y_i`: a leaky, normalised integral of the student's OWN
measured position error (the e_x / e_y it already reads, mocap-fed), one tick per physical step, reset per episode:

    I <- leak * I + (1 - leak) * e        leak = 0.9995 at 1 kHz  ->  time constant dt / (1 - leak) = 2 s

It is an exponential moving average of e in metres (bounded by max|e|, no wind-up), the quantity a PI law integrates.
It is model-free: no plant model, no disturbance observer, no MPCOF part (rule: no observer, no MPCOF levers). Its
ladder is the run's usual calibration fit (quantile, 200 calibration episodes). Implementation:
`controller/tail_extra.rs` (CPU) and `xt_apply` in `controller_rollout.metal` (FC_XTAIL(13)), same expressions in the
same order under strict FP; the Python layout names the rows (`feature_layout._tail_extra_block`).

Limit, raised (Rule 6b): the rows need the tracking rows (`--obs-vel-err-xy` / `--obs-acc-ref-xy`), because the Metal
kernels count the block into the tracking tail (`trk_n`). A hold-only controller is refused loudly. The proper fix
(an own tail count in every tail-relative slot) is open for discussion; every arm of this story is a tracking arm.

## Why (CTRL-127 diagnosis, 06/12/2026)

On TRPL2H5O the T=3.5 gap to MPCOF eq-info is mostly the surviving episodes' accuracy (RMSExy 0.322-0.500 vs 0.129 m),
and within it a y OFFSET that grows lap over lap on the survivors (gain_phase, 35 TEST units x 16 eps, median:
s1 0.18 -> 0.35 m, s2 0.37 -> 0.40 m, s3 0.17 -> 0.15 m), while the y gain is 0.90-0.95 and the lag within +-18 deg.
B88 MPCOF's offset shrinks on the same unit (0.12 -> 0.08 m). The fails are the tail of the same drift (69-78 % after
2 s). The input outer range (CTRL-128) already made e_y visible past the hover cuts (0 % past cut); what the student
still lacks is the ACCUMULATED error that tells a persistent offset from the figure's own motion. Source files:
`logs/controller/ctrl116/diag/gainphase_l2bnmp_mocap_trpl2h5o_s{1,2,3}__all+pos-mocap-087307d6_T3.5.json`,
`logs/controller/ctrl101/data/failprobe/l2bnmp_mocap_trpl2h5o_s{1,2,3}__all+pos-mocap-087307d6_T3.5.json`.

## The memory stage is dropped (Luiz 06/12/2026: "ok, avoid memory for ctrl then? It's ok with me")

`--skip-stages connections,bits,memory` (the recipe flag; the run's result = the NEURONS stage). Evidence that this does
not confound the pairing: on every C127Q run the memory stage stopped at gen 6/120 with no improvement, and re-running
the stage-select union rank on the printed VAL rows without the MEMORY#k candidates (they duplicate NEURONS#k) gives
the SAME headline on TRPL2H5O s1, s2 and s3 (NEURONS#0, NEURONS#1, NEURONS#0) and on TRPL2H5B10 s1-s3. The reconstruction
reproduces the logged headline on all 9 runs (fit within 0.07 of the printed value, rounding). One exception, disclosed:
TRPL2H5 s1 (the previous base, not a pairing parent here) would have flipped NEURONS#0 -> NEURONS#2. So the parent's
published genomes are what a no-memory TRPL2H5O would have published; the pairing stays honest.

## Hypothesis and expected direction (whole vector)

A student that reads its accumulated position error can cancel the persistent offset the way a PI loop does, so the y
offset stops growing on fast figures. Expected, paired by seed vs TRPL2H5O sN (mocap, 35 TEST units x 100 eps):
- track T=3.5 (all + nom): RMSExy down, succ up (fewer drift fails after 2 s);
- track T=5.5: RMSExy down or flat, succ no worse;
- track T=15: no worse;
- hold all-in 10 s + mocap: pos down or flat (an integral should also remove the hold offset), err / steady flat;
  risk: two more rows dilute the receptive fields (the b10 lesson) — watched, not a veto by itself.

Adopt = consistently better in the expected direction across the seeds, no magnitude bar, judged by Luiz on the whole
vector. n=3 first (s1-s3, the parent's seeds), n=5 only if ambiguous.

## What will not be claimed

Not an MPCOF-gap closure claim at n=3; a T=3.5 gain with a hold cost is reported as a trade. Retrain-to-retrain
variation (the CTRL-129 s2 control showed +50.8 points at T=3.5 from a retrain alone) is named when one seed carries
the result. The arm and the CTRL-132 arm are separate levers on the same base; a combination is a later story.
