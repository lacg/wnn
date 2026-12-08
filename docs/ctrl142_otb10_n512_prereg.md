# CTRL-142: TRPL2H5OTB10N512 = TRPL2H5OTB10 + --grid-output-neurons 512 — preregistration (08/12/2026)

**Status: FROZEN 08/12/2026 ~17:15 EST.** Approved by Luiz 08/12/2026 ~17:10 EST ("go with both", the overnight queue
after C137Q). Plane CTRL-142 (child of CTRL-127). Spec `experiments/controller/ctrl142.toml` (CTRL-142 and CTRL-143
interleaved seed-major), tag 'C142Q'. Launched by logs/controller/ctrl142/waiter.sh after 'C137Q DONE'.

- Parent: TRPL2H5OTB10 (`l2bnmp_mocap_trpl2h5otb10`, CTRL-136, ADOPTED 08/12 as the tracking base at n=3).
- Arm TRPL2H5OTB10N512 (`l2bnmp_mocap_trpl2h5otb10n512`). Arm flag: `--grid-output-neurons 512` (replaces 256; 24
  address bits kept; `--max-output-neurons 512` already allows it). Everything else = the TRPL2H5OTB10 argv.
- Controller ABI 86, the same `src/wnn/control` tree OTB10 flew (59785b2b) -> lineage mode "tree".
- n=3 (s1-s3), paired vs TRPL2H5OTB10 sN (and CTRL-137 N384 sN); read in the standard tick table (mocap).

## Hypothesis
The outer twins spread each neuron's 24 address bits over 37 rows instead of 28 (dilution). CTRL-137 N384 s1 (the only
read at freeze): hold err 1.051 vs OTB10 s1 1.500, steady 0.788 vs 1.367, T=3.5 succ 92.8 vs 93.1. If more neurons at
the same width are the cure, 512 should push hold err / steady further toward TRPL2H5O (0.864 / 0.511) without the
sparser addresses that cost CTRL-135 (28 bits) its T=3.5 success.

## Expected direction
hold all-in err / steady and tilt down vs OTB10 on the same seed; T=3.5 succ kept near OTB10; RMSExy (T=15, 5.5) not
worse. Cells ~0.5 M (inside the H743 2 MB flash budget); run time ~3 h.
Adopt = consistently better in the expected direction across the seeds, judged by Luiz on the whole vector.

## What will not be claimed
Not an MPCOF-gap closure at n=3. The lever's effect is the pairing vs TRPL2H5OTB10 on the same seed; read beside N384.
