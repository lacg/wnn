# CTRL-137: TRPL2H5OTB10N384 = TRPL2H5OTB10 + --grid-output-neurons 384 — preregistration (08/12/2026)

**Status: FROZEN 08/12/2026 ~11:50 EST.** Approved by Luiz 08/12/2026 ~11:45 EST ("adopt OTB10, go with 384 neurons and 26b").
Plane CTRL-137 (child of CTRL-127). Spec `experiments/controller/ctrl137.toml` (CTRL-137 and CTRL-138 interleaved
seed-major), tag 'C137Q'.

- Parent: TRPL2H5OTB10 (`l2bnmp_mocap_trpl2h5otb10`, CTRL-136, ADOPTED 08/12 as the tracking base at n=3).
- Arm TRPL2H5OTB10N384 (`l2bnmp_mocap_trpl2h5otb10n384`). Arm flag: `--grid-output-neurons 384` (replaces 256; the
  single GRID point keeps 24 address bits). Everything else = the TRPL2H5OTB10 argv (twins
  `gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7`, `--bits-per-feature 10`,
  `--skip-stages connections,bits,memory`).
- Controller ABI 86, the same `src/wnn/control` tree OTB10 flew (59785b2b) -> lineage mode "tree".
- n=3 (s1-s3), paired vs TRPL2H5OTB10 sN (and TRPL2H5O sN); read in the standard tick table (mocap).

## Hypothesis
The twins spread each neuron's 24 address bits over 37 input rows instead of 28 (OT writes half the cells of
TRPL2H5O), diluting the fine near-zero attitude rows. CTRL-135 (28 bits) won hold precision on 2/3 seeds but lost T=3.5 on
3/3: sparser addresses generalise worse. Twin ablation is not supported: every twinned family passes its inner range at
T=3.5 (roll 63-70 %, roll_i 72-77 %, acc x/y ~60 %, vz 25-54 %, pitch 17-36 %; gyro_y ~10 %), satobs OT s1-s3.
50 % more neurons at the same 24-bit address width should cover the 37 rows (more neurons see each fine row) without
making addresses sparser.

## Expected direction
hold all-in err / steady and tilt down vs OTB10 on the same seed (toward TRPL2H5O 0.864 / 0.511); track RMSExy (T=15, 5.5)
down; T=3.5 succ kept near OTB10. Cells ~1.5x OTB10 (~0.5 M, inside the H743 2 MB flash budget); run time ~1.5x.
Adopt = consistently better in the expected direction across the seeds, judged by Luiz on the whole vector.

## What will not be claimed
Not an MPCOF-gap closure at n=3. The lever's effect is the pairing vs TRPL2H5OTB10 on the same seed.
