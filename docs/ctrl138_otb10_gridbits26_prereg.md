# CTRL-138: TRPL2H5OTB10B26 = TRPL2H5OTB10 + --grid-bits 26 — preregistration (08/12/2026)

**Status: FROZEN 08/12/2026 ~11:50 EST.** Approved by Luiz 08/12/2026 ~11:45 EST ("adopt OTB10, go with 384 neurons and 26b").
Plane CTRL-138 (child of CTRL-127). Spec `experiments/controller/ctrl137.toml` (CTRL-137 and CTRL-138 interleaved
seed-major), tag 'C137Q'.

- Parent: TRPL2H5OTB10 (`l2bnmp_mocap_trpl2h5otb10`, CTRL-136, ADOPTED 08/12 as the tracking base at n=3).
- Arm TRPL2H5OTB10B26 (`l2bnmp_mocap_trpl2h5otb10b26`). Arm flag: `--grid-bits 26` (replaces 24; 256 output neurons kept).
  Everything else = the TRPL2H5OTB10 argv.
- Controller ABI 86, the same `src/wnn/control` tree OTB10 flew (59785b2b) -> lineage mode "tree".
- n=3 (s1-s3), paired vs TRPL2H5OTB10 sN (and TRPL2H5O sN); read in the standard tick table (mocap).

## Hypothesis
Same dilution diagnosis as CTRL-137. CTRL-135 (24 -> 28 bits on OT) bought hold precision on 2/3 seeds but cost T=3.5 on
3/3 (sparser addresses). A half step (26 bits) on the adopted OTB10 base tests whether part of the resolution can be won
back before the sparsity cost shows.

## Expected direction
hold all-in err / steady and tilt down vs OTB10 on the same seed; T=3.5 succ kept near OTB10 (the CTRL-135 risk, watched);
RMSExy (T=15, 5.5) down. Cells up (CTRL-135 at 28 bits was 0.72 M).
Adopt = consistently better in the expected direction across the seeds, judged by Luiz on the whole vector.

## What will not be claimed
Not an MPCOF-gap closure at n=3. The lever's effect is the pairing vs TRPL2H5OTB10 on the same seed; read side by side
with CTRL-137 (width vs neurons as the cure for dilution).
