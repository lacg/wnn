# IDS-86 follow-up: what would close G's remaining unswr gap to RF raw (01/12/2026)

Question (Luiz, 01/12): the focused graft G closed about half of the unswr F1 gap to RF raw top-20. What would close
the rest?

TEST context (stored cells, given in the brief; not re-read here). Metric is best_f1 · margin_val_cal on
unswr random_3way, with n = 2 graft seeds:

| model | F1 | FPR |
|---|---|---|
| G | 95.54 | 0.253 |
| E | 95.42 | 0.268 |
| RF raw top-20 (5 seeds) | 95.81 | 0.288 |
| XGB raw | 95.60 | 0.427 |

## Scope and leakage

**Partitions.** Every number below carries one of two tags:
- **VAL**: the val partition, rebound to the report slot with `val_as_report`.
- **TRAIN-CV**: out-of-fold on the 80 % TRAIN, using the Rust trainer's own 5-fold partition (`train_fold_rows`).

**TEST was never scored.** It never entered a Rust cache or an sklearn model. No per-class TEST breakdown and no TEST
error mining was done. The worker logs of 7645/7648/7651 were read only for their `[VAL]` lines.

**Genomes.** Only the tuning genomes were used:
- E = GA best_f1 of 7591, 7592, 7593;
- G = graft best_f1 of 7645, 7648, 7651.

7651 (G s3, source 7593) had completed. Only its VAL and CV were used.

**Re-score checks.**
- Each genome was retrained in Rust on full TRAIN. Its VAL margin_val_cal F1 equals the worker's logged `[VAL]` line
  to 4 decimals on all 6 genomes.
- E: 95.7611 / 95.5517 / 95.7295. G: 95.7740 / 95.7576 / 95.8406.
- Re-grafting E with the production `FocusedGraft` reproduces the stored G hash on all 3. The flow picks were:

| seed | flow | pick |
|---|---|---|
| s1 | 7645 | S136q100 + T80q64 |
| s2 | 7648 | S136q84 + T80q32 |
| s3 | 7651 | S120q100 (no T) |

**RF raw.** This is the IDS-77 comparator: top-20 raw features, 100 trees, depth None, fitted on TRAIN only, VAL
threshold rule of `verify_ids_baselines`. Its stored VAL confusions are reproduced exactly. RF raw is the same recipe
as the 95.81 TEST row.

**Compute.** All runs used `nice 10` and `RAYON_NUM_THREADS=4`. sklearn used `n_jobs=4`. No flow, DB write, wheel or
`src/` change was made. Python only reads exported scores; all WNN training and scoring is Rust.

**Files.**
- Scripts are in `scripts/analysis/ids_graft_gap_*.py`.
- Raw outputs (git-ignored) are in `logs/ids/ids_graft_gap/`.

## 1. Where the remaining gap sits

### 1a. Size of the gap, and recall vs precision

| | G | RF raw | gap |
|---|---|---|---|
| VAL F1, mean of 3 | 95.791 | 96.229 | −0.438 |
| TRAIN-CV OOF F1, mean of 3 | 95.692 | 95.880 | −0.188 |
| VAL recall at FPR ≤ 0.288 | 90.84–91.04 | 92.46–92.64 | −1.6 pp |
| TRAIN-CV recall at FPR ≤ 0.288 | 90.47–90.73 | 91.43 | −0.8 pp |

The gap is **recall**: G misses Fuzzers that RF catches. At its own threshold G already runs at a lower FPR:
- VAL: 0.257–0.282 vs RF's 0.250–0.304;
- TRAIN-CV: 0.260–0.281 vs RF's 0.331.

VAL is the harsher partition for the WNN: its gap (0.438) is larger than both TRAIN-CV's (0.188) and TEST's (0.27).

### 1b. Decomposition: G → RF raw

Method: substitute RF raw's predictions into G's on one region only, and recompute macro F1 (as in IDS-86 p1a).
The FN and FP counts are over the rows where only one model is wrong.

The strata are:
- S = (sttl 254, ct_state_ttl 1);
- T = (254, 2);
- U = (62, 1).

```
                      VAL (mean of 3 pairs)                              TRAIN-CV (mean of 3)
region   rows   dF1    G-only FN  RF-only FN  G-only FP  RF-only FP |  dF1    G-only FN  RF-only FN  G-only FP  RF-only FP
ALL    158,426  +0.438   215.7      108.3       164.7      180.0    | +0.188   1862.3     880.7      1097.3     1868.3
S        3,097  +0.246   120.0       80.7       113.3       98.0    | +0.025    991.0     618.3       694.7     1081.0
  Fuzzers-S     +0.204   111.3       67.7                           | +0.229    877.7     487.3
  normal-S      +0.062                          113.3       98.0    | -0.193                          694.7     1081.0
T        3,152  +0.138    84.0       22.7        39.0       76.0    | +0.123    767.7     229.7       316.3      701.0
  Fuzzers-T     +0.290    83.3       21.3                           | +0.327    755.0     197.0
  normal-T      -0.148                           39.0       76.0    | -0.192                          316.3      701.0
U        1,415  +0.059    11.0        4.7        12.0        4.7    | +0.029     83.3      32.0        71.7       74.3
rest   150,762  -0.002     0.7        0.3         0.3        1.3    | +0.013     20.3       0.7        14.7       12.0
```

By attack category:
- Fuzzers in S and T is the whole story on both partitions. On VAL, RF detects +43 Fuzzers-S and +62 Fuzzers-T
  rows that G misses.
- U is Exploits, DoS and Analysis: about 7 rows on VAL, and less than RF's U FPR cost on TRAIN-CV.
- The rest is noise.

How each region trades off:
- **T is the stable pocket.** It is +0.14 VAL and +0.12 TRAIN-CV. RF buys about 3× the Fuzzers-T detections for
  about 2× the normal-T false alarms.
- **S is partition-sensitive.** It is +0.25 VAL but only +0.03 TRAIN-CV. On TRAIN-CV, RF's extra Fuzzers-S recall
  is almost fully paid for in normal-S false positives.

### 1c. What G closed vs E (E → G)

```
          VAL dF1   TRAIN-CV dF1
ALL       +0.110    +0.116
S         +0.082    +0.093
T         +0.006    -0.011
U         +0.011    +0.012
```

**The graft fixed part of S and none of T.** Fuzzers-T recall barely moved:
- VAL: E 185.7 FN → G 178.7;
- TRAIN-CV: 57.6–59.3 % → 58.3–60.2 %.

The T neurons in the picks (q 64 / 32 / 0) do not carry weight next to 100 wide S neurons.

### 1d. Encoding ceiling: RF raw vs RF on the cut-E bits

RF on the cut-E buckets of the same 20 features is RF that sees exactly the information the WNN's 1104 bits carry.

| | RF bucket → RF raw (encoding) | G → RF bucket (model on the same bits) |
|---|---|---|
| TRAIN-CV | +0.063 (S +0.034, T +0.023, U +0.007) | +0.124 (S −0.009, T +0.100) |
| VAL (seed 20421 only) | +0.082 (S +0.001, T +0.073) | +0.318 (S +0.188, T +0.085) |

- **About one third of the remaining gap is encoding and two thirds is the model**: 0.063 / 0.188 on TRAIN-CV, and
  0.08 / 0.40 on VAL.
- RF on the WNN's own bits reaches 95.816 TRAIN-CV, and 96.09 VAL with 1 seed. Both are above G.
- RF's encoding loss is spread over many features. Making ONE feature raw and keeping buckets for the rest moves
  TRAIN-CV F1 by:
  - dur +0.023, sbytes +0.018, Spkts +0.014, ct_srv_dst +0.011, smeansz +0.007;
  - ct_src_dport_ltm −0.002, dmeansz −0.004, Dpkts −0.018.
- Each of these is within a single RF seed's noise. No single feature carries the encoding loss.
- Raw sbytes or smeansz pushes RF's FPR from 0.335 to 0.373.

**So "encoding resolution for the error-pocket features" is a lever worth at most a third of the gap,** and its
value is spread across features.

## 2. Does the graft machinery reach the pockets?

All probes use the production `FocusedGraft` on full-TRAIN pools (or per-fold pools for TRAIN-CV), are trained in
Rust, and are paired with the same genome's G pick at the same graft seed. VAL probes use 3 genomes × 3 graft seeds
(flow seed +0/+1000/+2000).

| # | probe | partition | dF1 vs G | wins | FPR | verdict |
|---|---|---|---|---|---|---|
| A1 | S q 128 / 160 (above the CV range's q=100 cap, which s1 and s3 hit) | VAL | −0.04 to −0.16 | 0/3 every point | | dead |
| A2 | S W160 at the picked q | VAL | 0.000 / +0.039 / −0.027 | | | noise |
| A3 | T wider or more (W 104/128/160 at q64; q100 at W80 or W128) | VAL | −0.15 to +0.03 | best 2/3 | | dead or noise |
| B | third stratum U (Exploits vs normal; 7-feature rfgain80 pool, 69 bits, W ≤ 83, q 32/64) | VAL | −0.26 / −0.41 / −0.26 | 0/9 each | | dead |
| C | T pool + a proto feature set | VAL | +0.003 to +0.021 | | | noise |
| D | per-stratum threshold (own tau on T, S or U, fitted with the global tau) | VAL, honest 50-split | −0.006 to −0.049 | 4–56 % of splits | +0.02–0.05 pp | dead |
| E | stratum expert (separate BINARY-vote WNN trained only on T or S rows, 250×2 neurons, W 16–64, pool or all bits) | VAL, honest | T best (W64) +0.003; S −0.39 to −1.35 | | +0.04–0.07 pp | dead |
| F | best-of-k focused draws ranked by TRAIN-CV (k = 8 per genome) | TRAIN-CV → VAL | 0 / −0.023 / 0 | | | dead |
| **G** | **wider separating pool, "wide7"** (below) | **VAL** | **+0.167** | **9/9** | VAL mean +0.020 pp, max 0.366 | **live** |
| | | **VAL, best F1 with FPR ≤ 0.288** | **+0.154** | **9/9** | | |
| | | **TRAIN-CV** | **+0.054** | **9/9** | CV +0.010 pp | |

Notes on the dead probes:
- **A1.** The CV wanted q=100 on 2/3 seeds because of the range edge, not because more is better.
- **D.** In-sample gains were +0.006 to +0.038; split-half removes them all.
- **E.** The expert's in-T AUC (95.8) equals G's. Training S on S-rows only loses the global context.
- **F.** Spearman(CV, VAL) over draws is +0.48 / −0.05 / −0.07. The production draw is already the CV-best on
  2/3 genomes.

Details of the live probe:
- **Recall at FPR ≤ 0.25 % (VAL):** +0.56 pp.
- **Per-genome dF1 (VAL, seed 0):**
  - s1: 95.774 → 95.957, FPR 0.219;
  - s2: 95.758 → 95.993, FPR 0.351, which is 95.979 at FPR ≤ 0.288;
  - s3: 95.841 → 95.928, FPR 0.266.

### 2a. The live lever: the wide7 pool

**What changes.** The pool is rfgain80 on one 7-feature set per stratum, instead of strata_v1's two greedy 3-feature
sets:
- S: sbytes, Spkts, ct_srv_dst, smeansz, **dmeansz**, **ct_src_dport_ltm**, **dur**;
- T: sbytes, smeansz, ct_srv_dst, ct_src_dport_ltm, **proto**, **Spkts**, **dur**.

Rationale: RF's in-stratum paths use 7–9 distinct features (IDS-85 §1b, IDS-86 §1b). IDS-85 found the best single
Fuzzers-S bits in dmeansz (bits 121–125), and strata_v1's S pool has none.

**Composition and hashes** (full TRAIN, + 14 anchor bits):

| pool | bits | composition | hash |
|---|---|---|---|
| S strata_v1 | 205 | sbytes 133, smeansz 59, ct_srv_dst 7, Spkts 6 | 1180d782c0bca6f9 |
| S wide7 | 205 | sbytes 99, smeansz 57, dur 19, dmeansz 12, Spkts 10, ct_srv_dst 6, ct_src_dport_ltm 2 | f28c719bf1e21277 |
| T strata_v1 | 195 | | a6f74fe963453ab5 |
| T wide7 | 205 | T strata_v1 + dur 7, Spkts 3, proto 1 | efd86e1d1f59903b |

The S pool is the same size but carries less sbytes and more diverse features. The T pool barely changes.

**Which features carry it (TRAIN-CV, draw 0, leave one feature out of both sets).** dCV-F1 vs strata_v1, with the
full wide7 at +0.054:

| feature dropped | dCV-F1 | read |
|---|---|---|
| dmeansz | −0.009 | carries gain |
| ct_src_dport_ltm | −0.012 | carries gain |
| Spkts | +0.037 | ~neutral |
| dur | +0.033 | ~neutral |
| smeansz | −0.074 | core feature |
| ct_srv_dst | −0.218 | core feature |
| sbytes | −0.249 | core feature |

**The active additions are dmeansz and ct_src_dport_ltm in S.** Dropping dur or Spkts leaves most of the gain.

**Agreement between partitions.**
- The effect has the same direction and is 9/9 on both partitions. The TRAIN-CV per-genome deltas are flat:
  +0.054 / +0.054 / +0.053.
- The TRAIN-CV/VAL ratio is 0.32. G's gap to RF has a ratio of 0.43 on the same two partitions, so this is the usual
  partition scaling, not a VAL artefact.
- In the flow, the graft selects on TRAIN-CV, so a strata_v2 map with these sets would see the gain where it chooses.

**Caveats.**
- The feature lists come from the VAL-informed IDS-85/86 analyses and from this VAL probe, on the tuning genomes.
  They are a recipe-level choice, the same class as strata_v1's, and must be frozen in a prereg and judged on fresh
  seeds (r20424+).
- Only one configuration was tried at the existing picks; the (W, q) was not re-searched with the new pool. The in-flow
  coarse_fine would re-pick it.
- **FPR is the risk.** VAL mean FPR rises +0.020 pp (0.273 → 0.293) and one draw reached 0.366. TRAIN-CV FPR rises
  only +0.010 pp. G's TEST FPR is 0.253, so the 0.288 cap has 0.035 pp headroom. The in-flow guard
  `fpr_margin 0.033 pp` on CV FPR applies.

## 3. Ranked levers

The expected gain is the measured number, tagged by partition. TEST is not predicted beyond the observed ratio:
G − E was +0.11 on VAL and +0.12 on TEST.

| rank | lever | measured gain | FPR risk vs 0.288 | cost | leakage risk |
|---|---|---|---|---|---|
| **1** | **strata_v2 pool: 7-feature rfgain80 sets per stratum (wide7). A data file `graft_strata/strata_v2/unsw-nb15.json`; no code, KNOWN_PARAMS or wheel change** | **VAL +0.167 (9/9), +0.154 at FPR ≤ 0.288; TRAIN-CV +0.054 (9/9). TEST likely +0.05 to +0.15, which closes about 20–55 % of the −0.27** | **moderate**: VAL +0.020 pp mean, max draw 0.366; CV +0.010 pp | cells unchanged; a graft-only flow on 7591–7593 is about 40 min each; fresh E+graft seeds about 15 h each | recipe-level and VAL-informed, so it needs a prereg and fresh seeds r20424+ (as IDS-86) |
| 2 | encoding resolution: more cuts on dur / sbytes / Spkts / ct_srv_dst | ceiling = RF's own encoding loss, TRAIN-CV +0.063, VAL +0.082 (1 seed). The WNN does not yet use the bits it has (G → RF-bucket 0.124 TRAIN-CV), so its realised share is likely ≤ +0.03 | raw sbytes or smeansz moved RF FPR +0.04 pp (TRAIN-CV) | a new encoding means a new E + graft cohort (about 15 h per seed); more bits per feature | cuts are fitted on TRAIN, so clean |
| 3 | capacity: E500 host + graft | E500 alone was VAL +0.035 (−0.015 / +0.084), not adopted; the combination is unmeasured | E500 VAL FPR 0.27–0.28 | 2× cells, about 2× flow hours | clean |
| 4 | GA over the focused neurons' connections (in-loop focused prior) | unmeasured. Probe F shows TRAIN-CV cannot rank draws of the same pick (ρ ≈ 0), so CV-driven search over focused connections is likely fold-noise fitting | low | code + KNOWN_PARAMS + worker swap; 10–15 h per flow | clean (CV) |
| — | not levers, measured on VAL or TRAIN-CV | per-stratum thresholds (D), more or wider S (A1, A2), wider or more T (A3), U stratum (B), T+proto set (C), stratum experts (E), best-of-k draws (F) | | | |

## 4. What I would run first

**strata_v2 (wide7 pools) as a graft-only arm.** The order would be:
1. A prereg amendment or IDS-87 prereg that freezes the two feature sets and pins the pool hashes
   f28c719bf1e21277 / efd86e1d1f59903b.
2. A graft-only flow per tuning seed on 7591–7593, as `ids_graft_source_flow` flows, about 40 min each.
3. The fresh seeds r20424/r20425 as the clean read.

Why this one:
- It is the only probe that moves F1 on both partitions with 9/9 consistency.
- It survives an FPR ≤ 0.288 readout on VAL.
- It costs a data file and graft-only flow time, with no wheel swap.
- It targets the measured mechanism: the S pool is missing dmeansz and ct_src_dport_ltm.

**What it does not do.** It does not touch T. That pocket is +0.12–0.14 of the gap on both partitions, half of it is
encoding (RF bucket loses 0.07 VAL / 0.02 TRAIN-CV there), and no graft variant reached it. Even a full transfer of
the VAL gain would leave G short of RF raw's 95.81 on TEST unless the TEST ratio is ≥ 1. "Beats RF raw" stays not
expected. The realistic claim is "near RF raw F1 at lower FPR".

The FPR question (the 0.366 VAL draw) and the n are for experiment-design before any flow.
