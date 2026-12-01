# IDS-87b: graft strata re-derived on unswt TRAIN only (`strata_t1`) (01/12/2026)

Luiz approved option 2 on 01/12: re-derive the unswt graft strata from unswt TRAIN alone, so the unswt graft gets its
own hard pockets instead of unswr's (`strata_v1`), and the selection-leak caveat of IDS-87 §8 goes away.

**Result.** On the frozen IDS-87 procedure with `strata_t1`, the 5-fold TRAIN CV picks a graft, not the baseline, on
**3 of 3** hosts. Each pick beats baseline CV F1 by more than 1 SE: +0.072, +0.121 and +0.158 pp, which is 3.4 to
8.3 SE. CV FPR also goes down on all three, by 0.50, 0.41 and 0.69 pp. With `strata_v1` it was baseline on 3 of 3.
**Status: READY-TO-FREEZE** (prereg `docs/ids87_unswt_graft_transfer_prereg.md`, now IDS-87b).

**Every number in this doc is TRAIN-CV:**
- the unswt 80 % TRAIN (175,341 rows), out-of-fold on the Rust trainer's own 5-fold partition (`train_fold_rows`);
- each host uses its own partition, which differs between hosts;
- or a 5-fold stratified CV inside a stratum's TRAIN rows (§2 only).

No unswt VAL or TEST row was loaded into any model, threshold or count. `train_only` replaces both slots with two TRAIN
rows right after the load.

**Scope and compute.**
- No flow was posted, stopped or paused, and nothing was written to the DB.
- Hosts: the adopted unswt E winners, GA `best_f1` final of 7600, 7601 and 7602 (IDS-73 cut E, dedupe on). Genomes
  27572f9b…, 350bd061… and fc599772….
- Every WNN training and score is Rust (`IdsEvaluatorFactory` → `export_neuron_outputs`, and the production
  `GraftStrategy` in the dry run). RF is sklearn.
- `nice 10`, `RAYON_NUM_THREADS=4`, sklearn `n_jobs=4`.
- Code: `strata_t1` registered in `graft_settings.STRATA_MAPS` (strata_v1 path unchanged). The graft suites pass 58/58
  and the IDS-86 static regression passes (`logs/ids/ids87b/ids86_regression_static_t1.txt`, STATIC: PASS).
- Scripts: `scripts/analysis/ids87b_*.py`. Outputs: `logs/ids/ids87b/`.

## 1. Where E's TRAIN-CV errors are (`ids87b_oof.py`, `ids87b_decomp.py`)

Method:
- E's OOF margins (Rust) and RF raw top-20 OOF probabilities (the classical comparator: 100 trees, depth None, seed
  20421) are computed on the same folds.
- Each model is read at its own F1-optimal OOF threshold, the TRAIN-CV analog of `margin_val_cal`.
- Regions are defined by TTL-signature anchor patterns. The counterfactual is the one IDS-86 p1a used: substitute
  RF's predictions on one region only and recompute macro F1. That gives the region's share of the RF − E gap.
- All values are means over the 3 hosts.

TRAIN-CV OOF macro F1 (FPR):

| host | E | RF raw | gap |
|---|---|---|---|
| 7600 | 94.033 (9.062) | 95.051 (8.034) | +1.018 |
| 7601 | 94.045 (9.661) | 94.998 (7.971) | +0.954 |
| 7602 | 94.118 (9.571) | 95.067 (7.709) | +0.949 |
| mean | | | **+0.974** |

E makes 3,698 FN and 5,282 FP (mean).

```
signature (sttl,ct_state_ttl)   rows   benign  E FN   E FP   RF FN  RF FP  E errors  share  dF1 (RF subst.)  min over hosts
254,1  "S"                     33,009   7,557  2806   3218   2123   2899    6,024     67 %     +0.653          +0.626
254,2  "T"                     78,859   2,735   597   1481    712   1222    2,079     23 %     +0.106          +0.096
 62,1  "U"                     16,346   1,148   285    558    247    296      843      9 %     +0.205          +0.199
all other signatures (6)       47,127   44,181     9     12      7      6       21     <1 %     <= +0.003
```

Adding `dttl` to the signature splits no cell: each of the three is a single dttl value (252, 0, 252). By category:

```
cell   category   E FN / FP     RF FN / FP     dF1
S      Fuzzers    2588 FN       1932 FN        +0.416
S      Normal     3218 FP       2899 FP        +0.220
S      Exploits    170 FN        138 FN        +0.020
T      Normal     1481 FP       1222 FP        +0.179
T      Fuzzers     595 FN        699 FN        -0.066   (RF is WORSE than E here)
U      Normal      558 FP        296 FP        +0.181
U      Analysis    184 FN        152 FN        +0.020
```

- **S is the unswt pocket: 67 % of E's errors and two thirds of the gap.** It is the same anchor cell as `strata_v1` S.
  Fuzzers recall and normal-S false alarms both contribute.
- **T and U are false-alarm pockets.** Normal-T and normal-U carry the gap. In T, RF already loses on Fuzzers.
- These are TRAIN-CV, unswt. On unswr the decomposition was S + T Fuzzers (`docs/ids_graft_gap_to_rf_raw.md` §1b).
  U is a pocket on unswt that IDS-86 probe B found dead on unswr VAL.

## 2. strata_t1: the rule and the map

The rule was fixed before any graft CV was run with it:

1. **Strata.** A signature becomes a stratum if it holds at least 5 % of E's OOF errors and its RF-substitution dF1 is
   at least +0.05 on every host. That gives S (254,1), T (254,2) and U (62,1); nothing else is close.
2. **Positive category.** The attack category with the most E OOF FN in the cell, contrasted with benign (the map's
   only contrast). S → Fuzzers (2,588), T → Fuzzers (595), U → Analysis (184).
3. **Feature set.** One set of **7 features** per stratum (the wide7 finding), chosen by greedy forward selection.
   Candidates are the 17 non-anchor top-20 features (sttl, ct_state_ttl and dttl are constant inside a stratum).
   Each feature is represented by its cut-E bucket, which is exactly what the WNN and `rfgain80_v1` see. The score is
   5-fold stratified CV AUC on the stratum's TRAIN rows (RF 100 trees, seed 20421). Script: `ids87b_features.py`.

Greedy path (TRAIN 5-fold CV AUC, %, SE in brackets):

```
S  Fuzzers 11,704 vs benign 7,557   sbytes 69.39 > smeansz 73.25 > ct_srv_dst 75.12 > ct_dst_sport_ltm 76.49 > service 77.64 > dmeansz 78.51 > Sintpkt 79.28 (0.42)
T  Fuzzers  6,035 vs benign 2,735   sbytes 72.41 > ct_srv_dst 78.65 > ct_src_dport_ltm 80.81 > ct_dst_sport_ltm 81.51 > Spkts 81.87 > proto 82.13 > Sjit 82.16 (0.25)
U  Analysis   551 vs benign 1,148   ct_dst_sport_ltm 65.97 > smeansz 71.32 > dur 74.65 > sbytes 75.81 > tcprtt 76.66 > Sjit 77.88 > Sintpkt 78.66 (0.74)
```

- S agrees with what unswr found: sbytes, smeansz, ct_srv_dst and dmeansz are there.
- S adds ct_dst_sport_ltm, service and Sintpkt. `strata_v1` S had 4 features in two 3-feature sets.
- In T, the 7th feature (Sjit) adds +0.03 AUC, inside 1 SE. The fixed k = 7 rule keeps it.

**Map:** `src/wnn/ids/graft_strata/strata_t1/unsw-nb15.json`:
- anchors sttl, ct_state_ttl and dttl (as v1);
- each stratum has one 7-feature set;
- registered in `graft_settings.STRATA_MAPS`;
- unit test `test_strata_t1_resolves_three_strata`.

**Full-TRAIN pools** (`rfgain80_v1`, production `SeparatingBitSelector`). Identical on all 3 hosts, because the cut-E
encoder is the same for each seed (`ids87b_pools.py` and check P agree):

| stratum | separating + anchor = source bits | **pool hash (with anchors)** | composition |
|---|---|---|---|
| S | 63 + 11 = 74 | **1efdca4ec066a2ec** | smeansz 23, sbytes 21, dmeansz 5, Sintpkt 5, ct_srv_dst 4, service 3, ct_dst_sport_ltm 2 |
| T | 42 + 11 = 53 | **8d8b8faba01c8438** | sbytes 23, ct_src_dport_ltm 5, Sjit 5, ct_srv_dst 4, ct_dst_sport_ltm 2, Spkts 2, proto 1 |
| U | 26 + 11 = 37 | **8f03f3d029351484** | dur 5, Sintpkt 5, sbytes 4, Sjit 4, smeansz 4, ct_dst_sport_ltm 2, tcprtt 2 |

For comparison, `strata_v1` on unswt TRAIN: S 61 bits (19a704736241a1de), T 64 bits (2ed64f6a573e852e).

## 3. Widths and q (B1-a rule, unchanged)

The rule is W_unswt = round-half-up(W_unswr · |source_t1| / |source_unswr|):
- S, the refined stratum, scales the IDS-86 S ladder (source 219);
- T and U, coarse only, scale the IDS-86 T width (source 209).

```
S  ratio 74/219 = 0.338   widths [27,30,32,35,38,41,43,46,49,51,54]  coarse [27,41,54]  fine W step round(8*0.338) = 3   q [0,16,32,64,100]  refine
T  ratio 53/209 = 0.254   width  [20]                                                                                       q [0,32,64]         coarse only
U  ratio 37/209 = 0.177   width  [14]                                                                                       q [0,32]            coarse only
```

- **U's q is capped at 32**, and this is the only new range choice. The ingestion validator refuses a largest Σq ≥
  `max_neurons` (250). The bound it computes is 100 + 64 + q_U + 8·3, so q_U = 64 would give 252.
- Largest Σq is 220. B2-a (skip Σq ≥ smallest cluster) is unchanged. Every best_f1 source keeps 78 of 78 coarse
  candidates. Small-cluster non-reporting sources keep 9 or 15 of 78.
- Check P (`logs/ids/ids87b/graft_pool_check_t1.txt`): **PASS**. Every reachable width fits its source.

## 4. Check D: the frozen procedure on TRAIN CV with strata_t1

Run with `scripts/ids87_graft_dry_run.py --arm G`, using the IDS-87b bodies:
- VAL dropped, TEST replaced by two TRAIN rows;
- coarse_fine, one_se, CV-FPR bound base + 0.033 pp, the host's harmonic-rank calculator.

Logs: `logs/ids/ids87b/check_d_dry_run_t1_G_{7600,7601,7602}.txt`. Table: `ids87b_check_d_table.py`. SE is the SD over
the 5 paired per-fold F1 differences (candidate − base), divided by √5.

```
TRAIN-CV, best_f1 source, arm G         | CV F1 base (FPR)  | PICK                     dF1     SE    | best by CV F1          | cands | >base | >base+1SE
7600 27572f9b  strata_t1                | 94.151 (8.916)    | S48q48  94.223 (8.412)   +0.072  0.021 | S51q40 94.303 (8.805)  |  99   |  50   |  43
7601 350bd061  strata_t1                | 94.165 (9.946)    | S54q32  94.286 (9.537)   +0.121  0.027 | S54q56 94.309 (9.377)  |  99   |  43   |  39
7602 fc599772  strata_t1                | 94.210 (9.727)    | S51q56  94.368 (9.039)   +0.158  0.019 | S51q56 94.368 (9.039)  |  99   |  43   |  40
-- IDS-87 check D, strata_v1 (for reference, same hosts, same procedure) --
7600 strata_v1                          | 94.151 (8.916)    | base                                   | S45q16 94.135 (8.759)  |  38   |   0   |   0
7601 strata_v1                          | 94.165 (9.946)    | base                                   | S45q16 94.168 (9.887)  |  38   |   1   |   0
7602 strata_v1                          | 94.210 (9.727)    | base                                   | S45q16 T24q32 94.198   |  38   |   0   |   0
```

- **A non-baseline pick on 3 of 3 hosts**, each above baseline by more than 1 SE. The one-SE parsimony rule picks a
  smaller q than the CV-F1 maximum on 7600 and 7601.
- **Every pick is S only.** T and U are searched but never chosen on best_f1. The non-reporting sources picked:
  7600 best_ce S35q32; 7601 best_ce S54q100 and best_acc S51q80; baseline for every best_fpr and for 7602 best_ce.
- Run time: 135 s, 437 s and 186 s, alongside the worker.

**What this does and does not show.**
- These are **selection numbers**. The pick's CV is the best of 99 on the same TRAIN folds that also located the
  strata (§1). It is optimistic and is never reported. TEST decides (prereg §5).
- **The width confound.** Every pick sits at W 48–54, above `strata_v1`'s reachable maximum (45). That is because the
  t1 S source is larger (74 vs 61 bits), and B1-a turns a larger source into wider widths. So "new features" and
  "wider neurons" are not separated by G alone. The RA dry run (§6) separates them on TRAIN CV: at the same widths,
  RA picks baseline 3/3. On TEST, arm RA stays the control for focus.

## 5. Leakage

- **Clean.** Every choice behind strata_t1 was made on unswt TRAIN only:
  - the anchor patterns, the positive categories, the 7-feature sets and the U q cap;
  - the pools (per fold from the 4 training folds; on full TRAIN for the refit);
  - the (W, q) selection.
- **The unswr analyses saw unswt TEST rows.** unswr (random_3way, 1.58 M rows) and unswt (temporal_3way, 257,673 rows)
  are two partitions of the same UNSW-NB15 corpus. The IDS-85/86 analyses that found `strata_v1` therefore read VAL
  and TRAIN rows of unswr that very likely include rows in unswt TEST.
- **This derivation avoids them.** It reads no unswr row and no unswt VAL or TEST row. The only things carried over
  from IDS-85/86 are procedure-level:
  - the *method* (anchor-cell error decomposition, rfgain80, one-SE, B1-a scaling);
  - the anchor features (sttl, ct_state_ttl, dttl, chosen on unswr; here they are re-confirmed on unswt TRAIN: §1
    locates 99.8 % of E's errors in three of their cells);
  - k = 7 (from the unswr wide7 probe, a VAL-informed number).
  These are recipe choices, not row-level information.
- **Remaining optimism, inside TRAIN.** The strata were located from the same E genomes' OOF errors on the same
  folds the graft CV uses. This inflates the CV of the pick and does not touch TEST.

## 6. RA dry run (information)

Arm RA is the same procedure with the same widths, q and Σq, the same 2 TTL anchors and the same seed, but its other
bits are drawn uniformly from all 287 encoded bits instead of the focused pool. Logs:
`logs/ids/ids87b/check_d_dry_run_t1_RA_{7600,7601,7602}.txt`. TRAIN-CV:

```
TRAIN-CV, best_f1 source, arm RA   | CV F1 base (FPR)  | PICK  | best by CV F1                         | cands | >base | >base+1SE
7600 27572f9b                      | 94.151 (8.916)    | base  | S54q100 94.173 (9.205) +0.022 SE 0.031 |  77   |   2   |   0
7601 350bd061                      | 94.165 (9.946)    | base  | S54q16  94.180 (10.029) +0.015 SE 0.020|  77   |   1   |   0
7602 fc599772                      | 94.210 (9.727)    | base  | S54q100 94.247 (9.743) +0.037 SE 0.034 |  77   |   2   |   2
```

- At the same widths (up to 54) and the same q, random anchored neurons do not beat baseline.
  - RA: at most 2 of 77 candidates above base; the best is +0.037.
  - G: 39–43 of 99 candidates above base + 1 SE; the best is +0.144 to +0.158.
- **So on TRAIN CV the gain is the focused pool, not the width.** That answers the confound in §4 on the CV side.
- This is information only: no choice depends on it, and TEST arm RA remains the control that decides.

## 7. Recommendation

READY-TO-FREEZE as IDS-87b: the prereg with `strata_t1` instead of `strata_v1` (§2 keys, §4 pins), and the decision
rule unchanged. Unlike the `strata_v1` version, G is no longer fixed to E by the TRAIN side, so the n = 3 TEST read
can decide.
