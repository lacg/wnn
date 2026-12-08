# CTRL-136: TRPL2H5OTB10 = TRPL2H5OT + --bits-per-feature 10 — preregistration (07/12/2026)

**Status: FROZEN 07/12/2026 ~21:40 EST.** Approved by Luiz 07/12/2026 ~21:20 EST (OT gap-closing arms #1 and #2, picked
from the list "what could close the OT gap against MPCOF"; Luiz: "with n=2, I think OT is a go"). Plane CTRL-136 (child of
CTRL-127). Spec `experiments/controller/ctrl135.toml` (CTRL-135 and CTRL-136 interleaved seed-major), tag 'C135Q'.

- Parent: TRPL2H5OT (`l2bnmp_mocap_trpl2h5ot`, CTRL-132; n=2 at freeze, s3 finishing ~22:30 EST).
- Arm TRPL2H5OTB10 (`l2bnmp_mocap_trpl2h5otb10`). Arm flag: `--bits-per-feature 10` (from the default 8; the twin rows use the same width). Everything else = the TRPL2H5OT argv (twins
  `gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7`, `--skip-stages connections,bits,memory`).
- Controller ABI 86, the same `src/wnn/control` tree TRPL2H5OT flew (59785b2b) -> lineage mode "tree".
- n=3 (s1-s3), paired vs TRPL2H5OT sN and TRPL2H5O sN; read in the standard tick table (mocap) + launch_condition.

## Hypothesis
CTRL-129 (TRPL2H5B10 = TRPL2H5 + `--bits-per-feature 10`) improved hold pos (0.154 m) and T=15 RMSExy (0.094 m) but lost T=3.5 (64.1 % vs TRPL2H5O 87.3 %) because the finer ladder saturates on fast figures. The twins now carry the outer range (OT T=3.5 96.1 %, n=2), so a finer inner ladder should give B10 precision without its T=3.5 cost.

## Expected direction
hold all-in err / steady and track RMSExy (T=15, 5.5) down vs OT on the same seed; T=3.5 succ kept near OT. Risk, watched: more input bits per row with the same 24 address bits per neuron can deepen the dilution CTRL-135 targets (the two arms are read side by side for that reason).
Adopt = consistently better in the expected direction across the seeds, judged by Luiz on the whole vector
(feedback: adopt vs expectation, whole vector).

## What will not be claimed
Not an MPCOF-gap closure at n=3. A gain vs TRPL2H5O alone is the twins' effect; the lever's effect is the pairing vs
TRPL2H5OT on the same seed.
