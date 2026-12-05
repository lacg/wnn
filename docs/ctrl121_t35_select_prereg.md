# CTRL-121 prereg: TRPL2H5V (T=3.5-aware stage-select VAL on the TRPL2H5 tracking base)

**Status: FROZEN (Luiz 05/12/2026 ~10:30 EST approved: "adopt TRPL2H5, fly the T=3.5-aware selection next"; arm TRPL2H5V = TRPL2H5 + `--track-val-T 3.5,5.5`, n = 3, paired by seed vs TRPL2H5).**

Plane CTRL-121 holds the story and rulings; this file is the driver's prereg pointer.

- Approved: Luiz, 05/12/2026 ~10:30 EST (after CTRL-116 #0 (c), the VAL-candidate probe).
- Base: TRPL2H5 (`l2bnmp_mocap_trpl2h5` = TRPL2 + `--steps 5000`, adopted 05/12 on CTRL-116 n=3).
- Arm: TRPL2H5V (`l2bnmp_mocap_trpl2h5v`) = TRPL2H5 + `--track-val-T 3.5,5.5`. Nothing else changes.
- Mechanism (wnn.control.val_track_periods, controller ABI 85, Python only): every stage-select VAL unit (20) flies
  the figure-8 at T=3.5 AND T=5.5 (same unit seed = same ICs / weather / wear, so the periods are paired); each
  candidate's VAL fitness columns average over the 40 (unit, period) scores, and the `--select-tail p99` term pools
  all 4000 per-episode rows. SELECTION ONLY: GA-search fitness (randomised TRAIN fold), the DAgger trainer,
  calibration and the in-run TEST blocks are untouched (they never read the VAL period; the in-run TEST blocks keep
  `--track-eval-T 5.5`).
- Hypothesis: CTRL-116 #0 (c) found on every TRPL2 seed a candidate ~2x better at T=3.5 on the same VAL units,
  ranked 3rd-4th by a selector that only saw T=5.5. Selecting on both periods should pick controllers that track
  T=3.5 better. Expected direction: track succ at T=3.5 up (all + nom), with T=15 / T=5.5 and hold no worse.
- Design: s1-s3, seed-major, ABI 85, lineage mode determinism (parent ABI 84, base TRPL2H5 s1), paired vs TRPL2H5 sN
  (same seed; the GA search is identical flag-off, so the pair differs only in which candidate is selected).
- Read: the standard track table (all + nom, T=15/5.5/3.5) and the hold all-in + mocap table, judged by Luiz on the
  whole vector (no magnitude bar). n=3 first; n=5 only if ambiguous.
- Cost: ~3.5 h per run (est.: TRPL2H5 walls 2.8-3.8 h + the doubled VAL leg), ~10.5 h total; peak RSS 7-16 GB.
