# IDS-97: RF-importance connectivity prior on CIC-IoT (P / P48 / Pshuf) — preregistration (11/12/2026)

**Status: FROZEN 11/12/2026 18:50 EST.** Approved by Luiz 11/12/2026 ~18:10 EST ("go with the RF prereg, P48 =
compression"). Plane IDS-97. Sister prereg: `docs/ids97_vs15_cs100_prereg.md`. Code: worker ABI 35, branch
`ids-rf-prior` 9c7178b5 (param `ids_connectivity_prior`; flag-off ids57 equivalence ABI 34 vs 35 BIT-IDENTICAL).
Queue script `scripts/ids97_queue_prior.py` (validated dry run; posts only on a live ABI-35 stack). Deploy:
`logs/ids/ids97_prior/swap_then_queue.sh` swaps the worker at the 7752 boundary (wheel sha 849ac8cf… + the matching
Python patch), commits + merges the branch, then posts the 9 flows FIFO behind 7765-7770. Nothing reordered.

## Arms (same-seed clones of the IDS-95 ciciot E hosts; everything else = the host's stored params)

| arm   | changed keys vs host                                                         | hosts (seed)                                  |
|-------|------------------------------------------------------------------------------|-----------------------------------------------|
| P     | ids_connectivity_prior = rf_importance_train                                 | 7741 (r20421), 7748 (r20422), 7750 (r20423)   |
| P48   | P + bits_grid [48], min_bits 48, max_bits 48                                 | same                                          |
| Pshuf | ids_connectivity_prior = rf_importance_train_shuffled (same weights, permuted) | same                                          |

Queued seed-major (s1 P, P48, Pshuf; s2; s3). Prior definition is fixed (RandomForest 100 trees, random_state = flow
seed, impurity importance, 80 % TRAIN rows only, 1e-7 floor, no tuning knob). Train-wide scope: genomes are shared by
all K folds, so fold k's held-out labels were seen by the RF (documented, stability-checked: fold-drop Spearman
0.965-0.971; RF-seed change 0.873, covered by n=3 flow seeds).

## Hypotheses

- **H-P:** the ciciot gap to RF is a connectivity-search failure (GA wiring near-uniform; RF top-25 bits = 34 % of
  importance get 2.85 % of connections). Drawing every fresh bit from the RF importance raises TEST F1 at no FPR cost.
- **H-Pshuf (control):** the gain is from *which* bits, not from a non-uniform draw: Pshuf does not beat the host.
- **H-P48 (declared COMPRESSION, Luiz 11/12):** with the prior on, 48 bits per neuron gives the host's result at a
  smaller genome. This is an equivalence + size claim, not an improvement claim.

## Reading (TEST, GA best_f1 · margin_val_cal from test_summaries; paired by seed; n=3; absolute pp)

- **P ADOPT** = all 3 seeds dF1 > 0 AND dFPR <= 0 vs the same-seed host. 2/3 or mixed -> n=5 (r20424, r20425).
  <= 1/3 or mean dF1 <= 0 -> NOT ADOPTED.
- **"RF-informed"** is claimed only if P beats Pshuf by the same rule (same seed). If Pshuf also passes, the effect is
  reported as "non-uniform draw", not RF information.
- **P48 "same result at smaller size"** (margins by experiment-design 11/12, scaled to ciciot: host TEST F1 91.37 /
  91.11 / 90.53, FPR 9.46 / 9.21 / 9.34, Acc 95.64 / 95.48 / 95.14; FPR binomial SE ~0.21 pp) = ALL of:
  - mean dF1 >= -0.25; no seed dF1 < -0.50;
  - mean dFPR <= +0.25; no seed dFPR > +0.50;
  - Acc >= 94.99 (lowest host 95.14 minus 0.15);
  - **size:** test_summaries.logical_cells below the same-seed host on all 3 seeds (fewer bits alone is not compression).
  Report logical_neurons / logical_cells for host and arm and the per-seed cells ratio. Host sizes: 7741 486 n / 13.83 M
  cells, 7748 389 / 10.52 M, 7750 189 / 5.17 M (7750 is already small: P48 may not beat it on that seed).
  Secondary, descriptive: P48 vs P same seed, same margins (cost of 48 b once the prior is on); if P beats the host and
  P48 only matches it, it is reported as a size-for-accuracy trade.
- margin_fixed0 is read beside every verdict. The init / after-grid / after-GA TEST checkpoints separate "prior alone"
  from "prior + GA" (descriptive).

## What will not be claimed
n=3 per arm, one cohort, one dataset. A TEST number is only reported from test_summaries, never the k-fold search
metric. VAL probe numbers (AUC 0.9922-0.9950) were tuning evidence and are never reported. `ids_receptive_fields=family` + prior is not flown (open decision).

## Amendment 1 (11/12/2026 19:10 EST, before any flow posted): cicids CP100

Luiz 11/12/2026 ~19:05 EST: "queue C-P100 too". Same waiter, same ABI-35 gate; the 3 flows are posted after the 9
ciciot flows (12 in total), FIFO behind them.

| arm   | changed keys vs host                                             | hosts (seed)                                |
|-------|------------------------------------------------------------------|---------------------------------------------|
| CP100 | ids_connectivity_prior = rf_importance_train, max_neurons 250 -> 50 | 7747 (r20421), 7749 (r20422), 7751 (r20423) |

- **H-CP100 (size claim):** with the prior on, a <= 100-neuron cicids genome matches the host. VAL probe (tuning only):
  RF-weighted 100 n x 80 b, 0.33 M cells, matched the host.
- **Primary, vs the same-seed host:** the CS100 "same result" rule verbatim (docs/ids97_vs15_cs100_prereg.md): mean
  dF1 >= -0.02 pp; mean dFPR <= +0.01 pp; no seed dF1 < -0.05 pp; no seed dFPR > +0.025 pp; Acc not below the host
  min minus 0.02 pp. Sizes (logical_neurons / logical_cells) beside it.
- **Secondary, vs CS100 same seed (7768 / 7769 / 7770; the prior's effect at the small size):** "prior helps at 100 n"
  = all 3 seeds dF1 > 0 AND dFPR <= 0; otherwise reported as no effect. If CS100 already passes the size rule, CP100
  is read only through this secondary comparison and its size.
