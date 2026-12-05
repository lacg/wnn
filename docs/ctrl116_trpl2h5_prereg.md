# CTRL-116 prereg: TRPL2H5 (5 s train/select horizon on the TRPL2 tracking base)

**Status: FROZEN (Luiz 05/12/2026 ~00:30 EST approved arm TRPL2H5 = TRPL2 + `--steps 5000`, n = 3, paired by seed vs TRPL2).**

Plane CTRL-116 holds the story and rulings; this file is the driver's prereg pointer.

- Approved: Luiz, 05/12/2026 ~00:30 EST (after the CTRL-109 follow-up analysis).
- Arm: TRPL2H5 = TRPL2 (`l2bnmp_mocap_trpl2`) with `--steps 5000` (was 2000). Nothing else changes.
- Hypothesis: 59-89% of the T=3.5 track losses happen after 2 s of figure; DAgger rollouts, fitness folds and VAL all
  stop at 2 s, so nothing trains or selects on them. A 5 s horizon should cut the lap-1/2 lateral losses at T=3.5
  (and T=5.5). Expected direction: track succ at T=3.5 and 5.5 up, survivor RMSExy down; T=15 and hold no worse.
- Design: s1-s3, seed-major, ABI 84, lineage mode tree (b0e987af), paired vs TRPL2 sN (same seed).
- Read: the standard track table (all + nom, T=15/5.5/3.5) and the hold all-in + mocap table, judged by Luiz on
  the whole vector (no magnitude bar). n=3 first; n=5 only if ambiguous.
- Cost: ~2.5 h per run (est.), ~7.5 h total; peak RSS expected 7-16 GB.
