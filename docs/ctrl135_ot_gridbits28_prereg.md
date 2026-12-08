# CTRL-135: TRPL2H5OTB28 = TRPL2H5OT + --grid-bits 28 — preregistration (07/12/2026)

**Status: FROZEN 07/12/2026 ~21:40 EST.** Approved by Luiz 07/12/2026 ~21:20 EST (OT gap-closing arms #1 and #2, picked
from the list "what could close the OT gap against MPCOF"; Luiz: "with n=2, I think OT is a go"). Plane CTRL-135 (child of
CTRL-127). Spec `experiments/controller/ctrl135.toml` (CTRL-135 and CTRL-136 interleaved seed-major), tag 'C135Q'.

- Parent: TRPL2H5OT (`l2bnmp_mocap_trpl2h5ot`, CTRL-132; n=2 at freeze, s3 finishing ~22:30 EST).
- Arm TRPL2H5OTB28 (`l2bnmp_mocap_trpl2h5otb28`). Arm flag: `--grid-bits 28` (replaces 24; the single GRID point stays 256 output neurons). Everything else = the TRPL2H5OT argv (twins
  `gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7`, `--skip-stages connections,bits,memory`).
- Controller ABI 86, the same `src/wnn/control` tree TRPL2H5OT flew (59785b2b) -> lineage mode "tree".
- n=3 (s1-s3), paired vs TRPL2H5OT sN and TRPL2H5O sN; read in the standard tick table (mocap) + launch_condition.

## Hypothesis
The twins grow the roll / pitch feature families from 10 to 14 rows (28 -> 37 in total) while each of the 256 neurons keeps 24 address bits (`--receptive-fields axis`, `--rf-cross 0.2`), so the fine near-zero attitude rows get fewer bits per neuron. Evidence: OT writes 15-17 M cells against TRPL2H5O 32-33 M at the same 256 neurons (NEURONS gen lines, s1-s3), and hold all-in err doubles (0.864 -> 1.687 deg, steady 0.511 -> 1.605, n=2). Four more address bits per neuron should give the inner rows their resolution back while the twins keep the range.

## Expected direction
hold all-in err / steady down toward TRPL2H5O (beyond OT on the same seed), tilt down; track T=3.5 succ kept near OT (>= TRPL2H5O); RMSExy at T=15 / 5.5 down vs OT. Risk, watched: a 28-bit address is sparser per cell (fewer writes per address), which could cost generalisation; cells and flash size are reported (OT uses about half of TRPL2H5O cells, so 28 bits should still fit the H743 2 MB budget).
Adopt = consistently better in the expected direction across the seeds, judged by Luiz on the whole vector
(feedback: adopt vs expectation, whole vector).

## What will not be claimed
Not an MPCOF-gap closure at n=3. A gain vs TRPL2H5O alone is the twins' effect; the lever's effect is the pairing vs
TRPL2H5OT on the same seed.
