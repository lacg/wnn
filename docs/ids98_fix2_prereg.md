# IDS-98 fix 2: held-out-fold F1-optimal search threshold on CIC-IoT (F2P48) — preregistration (18/12/2026)

**Status: FROZEN 18/12/2026 15:40 EST.** Proposal approved by Luiz 18/12/2026 ~14:05 EST ("the fix-2 prereg is ok");
fix 2 itself approved ~09:20 EST ("go with fix 2 using the F1-optimal threshold"); the two-cluster extension and its
swap approved ~14:20 / ~14:25 EST. Plane IDS-98. Code: worker ABI 38, branch `ids98-twocluster` 0d606d37 (on fix 2,
`ids98-search-f1opt` 1bf107fa, ABI 37). Queue script `scripts/ids98_queue_fix2.py` (validated dry run against the
ABI-38 Python; posts only on a live ABI-38 stack). Deploy: `logs/ids/ids98_fix2/swap38_at_boundary.sh` swaps the
worker at the 7773 boundary (wheel sha ee4c76cc… + the combined ABI-37+38 Python patch), commits + merges the branch,
then posts the 3 flows FIFO behind the IDS97 queue. Nothing reordered.

## The problem (IDS-98)
On 7771 (IDS97 P) and its siblings the GA can end below its own grid on TEST F1. These are binary two-cluster flows:
the K-fold GA fitness decides at the fixed benign margin tau = 0 (argmax of the two memories), while the report uses
margin_val_cal (tau recalibrated on VAL). The desirability fitness pays ~2 pp F1 per 1 pp FPR at tau = 0, so the GA
earns fitness by moving its operating point, which the report's calibration then gives back; elitism protects the
fitness, not F1 (7771: best elite K-fold F1 94.78 at gen 1 -> 92.79 at gen 120 while fitness improved).

## Arm (same-seed clones of the IDS-97 P48 ciciot flows; everything else = the host's stored params)

| arm   | changed key vs host                     | hosts (seed)                                  |
|-------|-----------------------------------------|-----------------------------------------------|
| F2P48 | ids_search_threshold = heldout_f1opt    | 7772 (r20421), 7775 (r20422), 7778 (r20423)   |

heldout_f1opt on a binary two-cluster cache: per genome and K-fold fold, tau = find_optimal_margin_tau (the
margin_val_cal function: 2-class macro-F1-optimal benign margin) on THAT fold's held-out margins; acc / FPR / F1
(per ids_two_cluster_fitness_f1) at that tau; CE unchanged (tau-independent). The held-out fold is part of the 80 %
train partition: no val and no test row is read in the search. Fitness weights, desirability, K = 5, every other key
= the host. Queued in seed order (r20421, r20422, r20423), FIFO behind the IDS97 queue.

## Hypothesis
- **H-F2:** scoring each genome at its own held-out F1-optimal operating point removes the incentive to trade F1 for
  FPR at a fixed tau, so the GA no longer ends below its own grid on TEST F1 and improves on P48 at no material FPR cost.

## Reading (TEST, GA best_f1 · margin_val_cal from test_summaries; paired by seed; n=3; absolute pp)
- **Primary (the defect):** per seed, F2P48's after-GA TEST F1 >= its own after-grid TEST F1. Reported for F2P48 and,
  beside it, for the P48 host (descriptive).
- **ADOPT** = all 3 seeds dF1 > 0 AND dFPR <= +0.25 vs the same-seed P48 host. 2/3 or mixed -> n=5 (r20424, r20425,
  with P48 hosts flown on those seeds). <= 1/3 or mean dF1 <= 0 -> NOT ADOPTED.
- Beside every verdict: Acc, margin_fixed0, logical_neurons / logical_cells, gens and hours (descriptive).

**Released 31/12/2026 10:29 EST (Luiz: yes):** 7783, 7784, 7785 run after 7778, beside one controller run at a time. Known at the release: the two finished P48 hosts score, TEST macro F1 / FPR, 95.03 / 7.42 after the grid and 92.85 / 2.19 after the GA. The arm, its rule and its reading are unchanged.

**TEST, seed r20421 (7783, done 01/01/2027 23:30 EST, GA stopped at gen 130), 7783 | 7772, best_f1 at margin_val_cal:** after the GA F1 93.20 | 92.82 %, FPR 2.49 | 2.01 %, acc 96.45 | 96.22 %; after the grid F1 94.98 | 95.00 %, FPR 7.53 | 7.12 %.
dF1 +0.39, dFPR +0.49: F1 is better, FPR misses the +0.25 limit, so "all 3 seeds" can no longer be met. Primary: the GA still ends below its own grid on F1 (93.20 against 94.98).

## What will not be claimed
n=3, one dataset (CIC-IoT), one arm. A TEST number is only reported from test_summaries, never the K-fold search
metric. The single-cluster path of fix 2 is not tested here. No val number is reported.
