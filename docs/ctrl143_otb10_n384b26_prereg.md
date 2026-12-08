# CTRL-143: TRPL2H5OTB10N384B26 = TRPL2H5OTB10 + --grid-output-neurons 384 --grid-bits 26 — preregistration (08/12/2026)

**Status: FROZEN 08/12/2026 ~17:15 EST.** Approved by Luiz 08/12/2026 ~17:10 EST ("go with both", the overnight queue
after C137Q). Plane CTRL-143 (child of CTRL-127). Spec `experiments/controller/ctrl142.toml` (CTRL-142 and CTRL-143
interleaved seed-major), tag 'C142Q'.

- Parent: TRPL2H5OTB10 (`l2bnmp_mocap_trpl2h5otb10`, CTRL-136, ADOPTED 08/12 as the tracking base at n=3).
- Arm TRPL2H5OTB10N384B26 (`l2bnmp_mocap_trpl2h5otb10n384b26`). Arm flags: `--grid-output-neurons 384` and
  `--grid-bits 26` (replace 256 / 24). Everything else = the TRPL2H5OTB10 argv.
- Controller ABI 86, the same `src/wnn/control` tree OTB10 flew (59785b2b) -> lineage mode "tree".
- n=3 (s1-s3), paired vs TRPL2H5OTB10 sN (and CTRL-137 N384 / CTRL-138 B26 sN); read in the standard tick table (mocap).

## Hypothesis
At freeze (one seed each): CTRL-138 B26 s1 gave the best hold of the OT family (err 0.983 / steady 0.755 vs OTB10 s1
1.500 / 1.367) but lost T=3.5 (88.7 vs 93.1), the CTRL-135 sparsity pattern; CTRL-137 N384 s1 kept T=3.5 (92.8).
More neurons may restore the coverage the sparser 26-bit addresses lose, giving B26's hold precision with N384's
fast-track success.

## Expected direction
hold all-in err / steady and tilt down vs OTB10 on the same seed; T=3.5 succ kept near OTB10 (the risk, watched);
RMSExy (T=15, 5.5) down. Cells ~0.5 M; run time ~2.7 h.
Adopt = consistently better in the expected direction across the seeds, judged by Luiz on the whole vector.

## What will not be claimed
Not an MPCOF-gap closure at n=3. The lever's effect is the pairing vs TRPL2H5OTB10 on the same seed.
