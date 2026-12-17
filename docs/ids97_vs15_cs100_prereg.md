# IDS-97: vote share 0.15 on CIC-IoT (VS15) and a 5x smaller genome on CICIDS2017 (CS100) — preregistration (11/12/2026)

**Status: FROZEN 11/12/2026 17:05 EST.** Approved by Luiz 11/12/2026 ~17:10 EST ("agreed with your proposed arms ...
queue IDS97-VS15 x3 and C-S100 x3 now, behind IDS-96"). Plane IDS-97. Script `scripts/ids97_queue_arms.py`
(validated + posted; the same clone helper now also backs `scripts/ids96_queue_capacity.py`). Tick rows:
`scripts/ids95_tick_table.py` (VS15 under each ciciot E host, CS100 under each cicids E host, neurons / cells columns).

## Arms (each an exact same-seed clone of one IDS-95 E host; ONE key changes)

| arm   | dataset            | flow | host | seed   | changed key                 |
|-------|--------------------|------|------|--------|-----------------------------|
| VS15  | CIC-IoT subsample  | 7765 | 7741 | r20421 | ids_vote_share 0.02 -> 0.15 |
| VS15  | CIC-IoT subsample  | 7766 | 7748 | r20422 | ids_vote_share 0.02 -> 0.15 |
| VS15  | CIC-IoT subsample  | 7767 | 7750 | r20423 | ids_vote_share 0.02 -> 0.15 |
| CS100 | CICIDS2017         | 7768 | 7747 | r20421 | max_neurons 250 -> 50       |
| CS100 | CICIDS2017         | 7769 | 7749 | r20422 | max_neurons 250 -> 50       |
| CS100 | CICIDS2017         | 7770 | 7751 | r20423 | max_neurons 250 -> 50       |

Everything else is the host's stored params verbatim (random_3way Protocol v2, BINARY vote write, fixed 80 b,
64 b/feature cut E, TRAIN-only top-20, desirability fitness, blend_cluster, k-fold 5 x 5, worker ABI 34), the same
template and the same experiments (grid_search -> ga_neurons). max_neurons is per cluster; binary = 2 clusters, so
CS100 genomes are <= 100 neurons total (the derived grid becomes [5, 10, 20, 30, 40, 50] per cluster). Queued FIFO
behind IDS-96 (7752, running); nothing reordered.

## Hypotheses and expected direction

- **H-VS15 (ciciot):** a higher vote share cuts the attack-cluster neurons firing on benign rows (51 % of them today)
  -> fewer benign false positives and fewer Recon / Spoofing / Web / BruteForce misses. Probe evidence (IDS-97 lever
  probe on 7741's genome): +1.41 pp VAL F1 at equal FPR. Expected, paired vs the same-seed host: TEST F1 up and FPR
  not worse.
- **H-CS100 (cicids):** the hosts' 396-478 neurons are far more than CICIDS2017 needs; a 5x smaller genome matches the
  host within noise. This is an equivalence (size) claim, not an improvement claim.

## Reading (TEST, GA best_f1 · margin_val_cal; paired by seed vs the same-seed host, n=3, absolute pp)

Decision rules confirmed by experiment-design 11/12/2026 (not provisional).

- **VS15 (house rule):** ADOPT = all 3 seeds dF1 > 0 AND dFPR <= 0. 2/3 or mixed -> extend to n=5 (r20424, r20425,
  new seeds). <= 1/3, or mean dF1 <= 0 -> NOT ADOPTED. margin_fixed0 is read beside it.
- **CS100 "same result"** = ALL of:
  - mean dF1 >= -0.02 pp;
  - mean dFPR <= +0.01 pp;
  - no seed dF1 < -0.05 pp (one-bad-seed guard, ~7x the fold SE);
  - no seed dFPR > +0.025 pp;
  - Acc not below the host range (min over 7747 / 7749 / 7751) minus 0.02 pp.
  Report the measured sizes beside the verdict: logical neurons and logical cells of the final best_f1 genome
  (test_summaries.logical_neurons / logical_cells), and LUTs if available, for host and arm. Host sizes:
  7747 478 n / 2.06 M cells, 7749 438 / 1.73 M, 7751 396 / 1.82 M.

## What will not be claimed
n=3 per arm, one cohort; a TEST number is only reported from test_summaries.threshold_metadata, never the k-fold search
metric. CS100 passing is a size-equivalence statement on these three seeds, not an improvement claim.

## RULING — CS100 NOT ADOPTED at n=3 (Luiz 17/12/2026 ~09:29 EST)

Luiz agreed with the recommendation not to adopt. CS100 vs E, TEST, best_f1 val_cal, r20421 / r20422 / r20423: F1 99.62 / 99.51 / 99.48
vs 99.70 / 99.70 / 99.71 %; FPR 0.07 / 0.31 / 0.35 vs 0.06 / 0.06 / 0.07 %; neurons 97 / 86 / 78 vs 478 / 438 / 396. The E hosts stay.
VS15 (CIC-IoT) is not ruled on here. The queued CP100 flows are unchanged.

## VS15 — ruling DEFERRED (Luiz 17/12/2026)

Luiz: not ready to commit; wait for the other CIC-IoT arms (P / P48 / Pshuf), then decide, possibly with VS15 at n=5. Read at n=3 vs E,
r20421 / r20422 / r20423, TEST, best_f1 val_cal: F1 92.39 / 92.61 / 92.07 vs 91.37 / 91.11 / 90.53 %; FPR 11.28 / 8.69 / 11.91 vs
9.46 / 9.21 / 9.34 %. The frozen rule (1 of 3 seeds passes) reads NOT ADOPTED, so an n=5 extension would be Luiz's override of it.
