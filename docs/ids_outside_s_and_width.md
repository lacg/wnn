# IDS-86: unswr, the F1 gap outside S, and whether wider S-focused neurons help (30/11/2026)

**Scope.**
- VAL and TRAIN of unswr `random_3way` only. TEST was never scored: VAL is rebound to the report slot
  (`val_as_report`), so TEST never entered a Rust cache.
- No flows, DB writes, wheel or worker changes. Worker PID 51963 and flow 7641 were not touched.
- Everything ran at `nice 10` with `RAYON_NUM_THREADS=4` on the installed worker wheel (ABI 31), next to the
  controller run.
- Every WNN training and every cell read is Rust (`IdsEvaluatorFactory` → `IDSCacheWrapper.export_neuron_outputs` /
  `export_trained`). Python only adds exported cells.
- Address tables (distinct addresses, rows per address, "ideal per-address counter") are **data counts**: TRAIN rows
  grouped by the exact tuple of a neuron's connected bits from the production-encoded `X_train`. They are not a RAM
  model. IDS-85 checked this count against Rust BINARY cells (0 mismatches). The "unseen read" rate is also read
  exactly from Rust (own-visit / other-visit exports on the same per-neuron sample, as in the abstain gate C).
- E = GA `best_f1` final genomes of flows 7591–7593: BINARY, `ids_write_rule: vote`, `ids_vote_share: 0.02`, sample
  rate 0.25, the genomes' own params. VAL F1 (`margin_val_cal` rule) 95.761 / 95.552 / 95.729, FPR 0.254–0.257.
- RF raw = the IDS-77 sklearn comparator (top-20, 100 trees, seeds 20421–23, VAL F1-optimal threshold), VAL F1
  96.174 / 96.242 / 96.272, FPR 0.250–0.304.
- Raw outputs and scripts: `logs/ids/ids_outside_s/` (git-ignored).
- **Mixed widths.** No neuron wider than 64 bits was ever put in an E cluster (IDS-83 defect on ABI 31). Every
  120/128/160b group was trained as its own homogeneous genome. Its votes were combined with E's as the production mean
  over all neurons: `score_c = (Σ E-kept cells_c + Σ focused cells_c) / (n_kept_c + q)`. For W=80 the same focused
  neurons placed inside the E genome give the same F1 within draw noise (method check, §2.1).
- Columns: **r@.25** = recall at FPR ≤ 0.25 %; **FuzS** = Fuzzers recall on S; **cells** = `Footprint.physical_cells`.
  "Wins" = dF1 > 0 against the same E genome.

## Part 1: the other half of the gap, rows outside S

### 1a. Gap decomposition (VAL, `p1a_decomp.py`)

Method: take E's VAL predictions at its tau, substitute RF raw's predictions on one region only, and recompute macro
F1. dF1 is that region's share of the gap. Pairs are (7591, rf20421), (7592, rf20422), (7593, rf20423); numbers are the
mean of the 3. The region shares add up to 0.553, close to the total 0.548 (F1 is not exactly additive).

Regions were found from the data (`explore.py`). Outside S, the E-only errors fall almost entirely in two TTL/state
cells:
- **T** = `sttl==254 & ct_state_ttl==2`. All rows are state INT with dttl 0, swin 0 and no reply. Normal-T is 99 % udp;
  Fuzzers-T is 72 % udp, 12 % `unas`, plus ospf/sctp/any.
- **U** = `sttl==62 & ct_state_ttl==1`. tcp FIN, dttl 252: established TCP sessions, mostly http/smtp. Its attacks are
  Exploits 82 %, DoS 9 %, Generic 7 %.

```
VAL, mean of 3 pairs      rows    attack | E-only FN  RF-only FN | E-only FP  RF-only FP | dF1 (RF on R)  share of gap
ALL                      158,426   6,035 |   235.7       86.3    |   153.3      190.7    |   +0.548         100 %
S  (254,1)                 3,097   2,025 |   130.3       61.7    |   104.7      103.3    |   +0.329          60 %
T  (254,2)                 3,152   2,736 |    89.7       21.3    |    36.3       80.0    |   +0.146          27 %
   of which Fuzzers-T FN     458         |    88.7       19.7    |                       |   +0.324
   of which normal-T FP      416         |                       |    36.3       80.0    |   -0.175
U  (62,1)                  1,415   1,200 |    15.0        3.0    |     8.7        5.3    |   +0.070          13 %
   (Exploits +0.027, DoS +0.014, Analysis +0.013, FP +0.013)
rest                     150,762      74 |     0.7        0.3    |     3.7        2.0    |   +0.008         1.5 %
```

- **S is 60 % of the gap, not "about half".** The rest is T (27 %) and U (13 %). Everything else is 1.5 %.
- **T is a Fuzzers problem plus an operating-point trade.** RF catches 69 more Fuzzers-T rows (recall 74.5 vs 59.5 %).
  It pays 44 more false alarms there: 134 vs 90 of 416 normal-T rows, an in-T FPR of 30–35 % vs E's 21–22 %. Net
  +0.146.
- **U is small and is not a separation problem.** In-U AUC is equal: E 97.2–97.5 vs RF global 97.4–97.6. RF's own
  in-U RF reaches only 97.6 (raw) / 97.5 (cut-E). The U share comes from 12 extra misses on 1,200 attack rows and the
  threshold position; on 215 normal-U rows that is within noise. U gets no further analysis.

### 1b. T: which features separate Fuzzers-T from normal-T (`p1b_stratum.py T`)

TRAIN-T: 3,586 Fuzzers / 3,271 normal / 17,786 other attacks (Generic 10,081, Recon 3,179, …). VAL-T: 458 / 416 /
2,278. Other attacks inside T are already ~100 % recalled by both models. **The whole T problem is Fuzzers vs normal.**

**Univariate (TRAIN-T, `p1b_T_univariate.csv`).** No threshold works; the best AUC is 0.64.

| feature | AUC raw | AUC cut-E | MI/H cut-E |
|---|---|---|---|
| proto | 0.644 | 0.644 | 0.159 |
| ct_srv_src (not in top-20) | 0.626 | — | — |
| ct_srv_dst | 0.610 | 0.611 | 0.058 |
| ct_dst_sport_ltm | 0.597 | 0.597 | 0.072 |
| ct_src_dport_ltm | 0.565 | 0.565 | 0.028 |
| sbytes | 0.519 | 0.519 | **0.234** |
| smeansz | 0.505 | 0.505 | **0.214** |
| sttl, ct_state_ttl, dttl, state, swin, Dintpkt | 0.500 | 0.500 | 0 |

As in S, sbytes and smeansz carry the most information through many intervals, not one cut. TTL, state and swin are
constant inside T.

**RF trained only on T (Fuzzers vs normal, 3 seeds × 200 trees, VAL-T):**

| model | AUC-T | Fuzz-T rec @ in-T FPR 10 % | @ 25 % | distinct features per path (median, p10–p90) |
|---|---|---|---|---|
| RF raw top-20 | 81.3 | 54.3 | 69.3 | 7 (2–9) |
| **RF cut-E buckets (same 20 features)** | **80.5** | 54.8 | 66.6 | 7 (2–9) |
| RF raw, all 41 non-identifier features | **84.8** | 60.0 | 76.9 | 9 (3–13) |
| RF raw global model (IDS-77), read on T | 80.6–80.7 | 52.2–53.7 | 67.9–69.2 | at its own threshold: rec 72–76, in-T FPR 30–35 % |
| **E (WNN, 7591–7593)** | **77.0–77.6** | 48.5–51.1 | 58.1–60.9 | at its own tau: rec 57.9–60.9, in-T FPR 21.4–22.1 % |

- Importances, raw: ct_srv_dst .22, sbytes .18, smeansz .18, proto .12, ct_src_dport_ltm .11, dur .07, Sintpkt .07.
- Importances, raw41: ct_srv_src .12, ct_srv_dst .11, sbytes .10, smeansz .10, **Sload .09**, proto .08,
  **ct_dst_src_ltm .08, ct_src_ltm .07**. The bold features are not in the top-20 list.
- Depth ladder (raw / cut-E agree): depth 1 74.0, depth 2 75.2, depth 4 75.9, depth 6 77.9 (≈ E), depth 8 80.2,
  depth 12 81.6. **E sits at a depth-6 RF.** The rest needs ~7 features per path, as in S (9).

**Minimal set (greedy forward, selection by 5-fold CV AUC on TRAIN-T, read on VAL):**

| k | raw set | VAL AUC-T | rec@25 | share of full (AUC above 50) | cut-E set | VAL AUC-T | rec@25 | share |
|---|---|---|---|---|---|---|---|---|
| 1 | sbytes | 75.1 | 51.0 | 0.80 | smeansz | 75.5 | 52.2 | 0.83 |
| 2 | + ct_srv_dst | 80.0 | 63.4 | 0.96 | + ct_srv_dst | 77.3 | 57.9 | 0.89 |
| 3 | + ct_src_dport_ltm | **81.8** | 68.6 | **1.01** | + ct_src_dport_ltm | **78.9** | 61.1 | **0.95** |
| 4 | + proto | 82.8 | 70.0 | 1.05 | + proto | 79.8 | 62.1 | 0.98 |
| 5 | + Spkts | 83.2 | 70.8 | 1.06 | + Spkts | 81.3 | 64.3 | 1.03 |

**Three features reach the full T-RF:** {sbytes or smeansz, ct_srv_dst, ct_src_dport_ltm}. sbytes/smeansz are read as
an interval lookup and the two counters as fine counts.

**Which cut-E bits carry it** (bucket-RF split gain on TRAIN-T, `p1b_T_bits_*.csv`, `p1b_T_sepbits.json`):
- **sbytes** (gain share .66): 104 of 379 bits hold 80 %. Top bits: **409: 201, 408: 199, 410: 203, 405: 179.5**,
  519: 1,071, 383: 84.5. That is a narrow band around 180–203 B, not the 533–2,543 B combs of S.
- **smeansz** (.62 in the cut-E set): 66 of 152 bits. Top bits: **912: 100.5**, 975: 533.5, 973: 528.5, 862: 43.5,
  875: 56.5.
- **ct_srv_dst** (.21–.23): 15 of 24 bits, cuts 3.5–34.5. Top bits: 52: 18.5, 49: 14.5, 43: 7.5.
- **ct_src_dport_ltm** (.13–.14): 9 of 21 bits. Top bits: 20: 4.5, 18: 2.5, 19: 3.5.
- The T pool has 195 bits; it shares 73 with the S pool (205).

**Is the information in the cut-E bits?** Mostly yes. RF on cut-E buckets gets 80.5 vs RF raw 81.3 AUC-T (rec@25 66.6
vs 69.3). The cut-E minimal set trails the raw one by ~3 AUC at k=3, which closes by k=5. **What the encoding misses is
features, not resolution.** With all 41 features the T-RF reaches 84.8 (+3.5 over top-20). The new features are the
connection counters ct_srv_src / ct_dst_src_ltm / ct_src_ltm and Sload. IDS-77 §4 already showed a list change also
lifts RF, so this is not a lever against RF.

### 1c. T: why E misses them (`p1c_T_causes.py`, `p1c_T_addr_*.csv`); the IDS-85 checklist

| cause | measure | S (IDS-85) | **T** | verdict for T |
|---|---|---|---|---|
| **resolution per neuron** | in-sample AUC (TRAIN-T, bucket means) of all cuts vs the cuts an E neuron sees | sbytes 76.0 → 64.3 | **sbytes 77.4 → 69.6** (26.5 cuts); **smeansz 76.0 → 69.4** (11.2 cuts); ct_srv_dst 63.8 → 56.8 (1.7 cuts); ct_src_dport_ltm 58.8 → 53.1 (1.6 cuts) | **binding** |
| **redundant coarse view** | one neuron with an ideal per-address counter: AUC-T | 71.3 (vote 72.6) | **median 75.5** (p90 76.8, max 78.1) vs E's vote 77.0–77.6 | **binding**: 500 neurons add +2 over one neuron |
| **attack-cluster saturation at θ .02** | attack neurons with d ≥ .10 / firing ≥ 80 % on both classes | 0 % / 91–94 % | **0–0.4 % / 99.6–100 %** (TRUE on 96 % of Fuzzers-T and 95 % of normal-T) | real, **not binding** |
| | majority vote θ .5: all neurons discriminate, separation 2.1× | AUC-S ±1 | **AUC-T 76.4–76.8 (−0.2 to −1.2)** | write rule is not the lever |
| address collisions | VAL-T reads on a contested address (attack share in (.02, .98)) | 87–89 % F / 94–96 % N | **72 % Fuzzers-T / 96 % normal-T** | real, same mechanism |
| | distinct TRAIN-T addresses per neuron / TRAIN-T rows per address | 2,080–2,280 / 12–13 | **306–318 / 88–91** | T is low-entropy: few addresses, many rows each |
| | T addresses also written by non-T rows | — | 17–18 % | minor |
| novelty | VAL-T reads on an address unseen in TRAIN | 2.5–3.2 % | **0.8 % F / 0.6 % N** | ruled out |
| coverage | neurons holding ≥ 1 T-sep bit of each cut-E k3 feature | 46 % E vs 39 % rand | **31–38 % E vs 29–33 % random** | ruled out (GA slightly above random) |
| GA blindness | T's share of E's errors at tau / of rows within one vote of tau | 59 % FN, 69 % FP | **FN 181–194 of 582–622 (31 %); FP 89–92 of ~390 (23 %); 262–302 of 530–606 near-tau rows (~50 %)** | ruled out: the CV fitness sees T strongly |
| duplicates | AUC-T after de-duplicating clusters (Rust retrain) | −0.5 / +0.8 | **−0.96 / −0.05 / +0.26** | ruled out |
| random draws | 2×250×80 random, AUC-T | 72.7–74.6 | **76.8 / 77.1 / 77.8** | the GA did not move T at all |

Ranked causes for T (the same structure as S, but milder):
1. **The 80-bit thermometer neuron sees too few cuts of the key features, and all neurons see the same few.**
   - A neuron holds ~27 sbytes cuts and ~1.7 ct_srv_dst / 1.6 ct_src_dport_ltm cuts.
   - Its best per-address lookup is AUC-T 75.5; the 500-neuron vote adds only +2 (77.3).
   - The T-RF needs fine ct_srv_dst and ct_src_dport_ltm counts *jointly* with the sbytes/smeansz band. Each neuron
     sees one or two count cuts at random positions.
   - Deficit vs RF on the same bits: −3.2 AUC-T, −6 to −8 recall points at in-T FPR 25 %.
2. **Operating point.** RF's T advantage is partly separation: AUC-T 80.7 vs 77.4, and +8–10 Fuzzers-T recall at
   matched in-T FPR 25 % (68–69 vs 58–61). It is also partly where the threshold sits. RF runs T at in-T FPR 30–35 %;
   E's single global tau stops T at 21–22 %. The counterfactual nets Fuzzers-T FN +0.324 against normal-T FP −0.175.
3. **θ .02 saturates the attack cluster** (100 % of attack neurons fire on both classes). It is real but does not
   bind: majority vote leaves AUC-T flat.

### 1d. Does the S-style lever apply to T? (`p1d_T_lever.py`, VAL)

Ordinary 80-bit BINARY neurons with the production write rule, at equal count and equal width (homogeneous genome; no
new semantics). k neurons per cluster of each E genome are replaced by neurons drawn from:
- `T`: the 195 TRAIN-chosen T-separating bits;
- `T_ttl`: the same plus the 14 TTL bits, every neuron forced to hold ≥ 2 TTL bits;
- `S_ttl`: the IDS-85 S lever pool. This uses a clean draw (2 TTL bits, then 78 distinct pool bits); IDS-85's draw
  had a duplicate-fallback quirk that biased toward low bit indices.

3 draws × 3 genomes = 9 pairs per arm. Base E: F1 95.681, FPR 0.255, r@.25 89.87, AUC-T 77.4, Fuzz-T recall at tau
59.5, in-T FPR 21.7 %.

```
arm                  F1      dF1    wins  dF1 per genome (7591/7592/7593)  FPR   max FPR  dr@.25  AUC-T  Fuz-T  in-T FPR  FuzS  split-half (7591/7592/7593)
E base              95.681    0      -                                     0.255  0.257     0    77.4   59.5    21.7    63.0
T  k16 (no anchor)  95.653  -0.028  0/9   -.043 / -.011 / -.029            0.246  0.284  -0.11   77.3   59.7    21.0    61.3  -.058 / -.016 / -.071
T  k32              95.604  -0.077  0/9   -.059 / -.060 / -.111            0.246  0.267  -0.25   77.7   60.7    21.6    60.4  -.108 / -.043 / -.167
T  k64              95.386  -0.295  0/9   -.261 / -.251 / -.373            0.246  0.253  -1.02   76.6   59.8    21.7    59.5  -.292 / -.232 / -.349
T_ttl k16           95.710  +0.029  7/9   +.007 / +.073 / +.006            0.259  0.279  +0.12   77.8   60.9    22.6    63.2  -.021 / +.076 / +.027
T_ttl k32           95.755  +0.074  8/9   +.090 / +.110 / +.021            0.255  0.276  +0.24   78.5   61.3    22.2    63.2  +.075 / +.192 / +.033
T_ttl k64           95.752  +0.072  8/9   +.036 / +.124 / +.056            0.257  0.280  +0.19   78.6   62.1    22.8    62.9  +.043 / +.153 / +.027
S_ttl k32 (clean)   95.756  +0.075  9/9   +.052 / +.114 / +.060            0.266  0.284  +0.16   77.5   61.1    23.0    64.6  +.045 / +.158 / +.113
S_ttl k64 (clean)   95.751  +0.070  8/9   +.016 / +.133 / +.059            0.268  0.291  +0.14   76.6   61.6    24.5    64.2  +.018 / +.134 / +.036
S_ttl k64 + T_ttl k32  95.820  +0.139  9/9  +.097 / +.193 / +.126          0.271  0.279  +0.37   77.6   62.5    25.0    65.5  +.080 / +.205 / +.105
S_ttl k64 + T_ttl k64  95.776  +0.095  8/9  +.034 / +.179 / +.073          0.278  0.297  +0.24   78.1   63.4    25.3    64.9  +.004 / +.189 / +.083
pick among all 33 (split-half)                                                                                                     +.063 / +.169 / +.072
```

- **The TTL anchor is again the whole effect.** Unanchored T neurons lose at every k (0/27, −0.03 to −0.30). Anchored
  ones win 23/27 at FPR within +0.004.
- T_ttl raises AUC-T by +1.1 (77.4 → 78.5–78.6) and r@.25 by +0.2. That is real separation, not only an operating-point
  move. It closes about a third of E's 3.2-point AUC-T deficit to RF-on-cut-E.
- **S and T stack.** S_ttl k64 + T_ttl k32 gives +0.139, 9/9, max FPR 0.279 ≤ 0.288, r@.25 +0.37. Split-half is
  +0.08 / +0.21 / +0.11 (75–100 % of splits positive).
- The clean S_ttl k64 is weaker than IDS-85's reported point (+0.070 vs +0.112). One of its 9 draws has FPR 0.291, above
  the 0.288 cap. The k=32 arm is the safer S component.
- Size: +0.14 is about 2 draw-SDs, on 3 genomes × 3 draws. It closes about a quarter of the 0.548 VAL gap to RF raw
  (95.82 vs 96.23).

## Part 2: wider S-focused neurons, and how many

### 2.1 Setup (`p2_width.py`, `p2_summary.py`)

**Focused neurons** use the IDS-85 lever's pool:
- the 205 S-separating bits chosen on TRAIN (`ids_fuzzers_s/p1d_sepbits.json`) plus the 14 TTL bits;
- every neuron holds ≥ 2 TTL bits (clean draw: 2 TTL bits, then W−2 distinct pool bits);
- BINARY, vote θ .02, rate .25, as E.

**Grid:** W ∈ {80, 120, 128, 160} × q ∈ {16, 32, 64, 100, 128} per cluster. W=128 and q=100 were added at Luiz's
request; W=128 × q∈{64, 100} ran first. 5 focused draws × 3 E genomes = 15 pairs per point. 400 points in total.

**Variants:**
- **(a) equal count:** replace q of E's neurons per cluster (random drop order, seeded per genome/q/draw).
- **(b) equal cells:** E plus the q focused neurons, then drop E neurons in the same order until cells match E.
  Focused neurons store fewer keys than E's (1.0K at 80b, 1.75K at 128b, 2.25K at 160b, vs 2.65K for E), so fewer
  than q E neurons go. Measured cells land at E − 2 to 4K, i.e. 0.2–0.3 % under E.

**Method check (W=80, q=64, (a), draw 0):** the same neurons trained *inside* the E genome (homogeneous 80b, as
IDS-85 part 4) give F1 95.756 / 95.666 / 95.852 and FPR .290 / .227 / .260. The separate-group combination gives
exactly the same values on all 3 genomes. So the separate-group method is the production vote.

**E500 reference (`p2_e500.py`).**
- IDS-79 GA `best_f1` final genomes: 7639 (s1, seed 20421, paired with 7591) and 7640 (s2, seed 20422, paired with
  7592).
- 7641 (s3) is still running and was not read, so 7593 has no E500 pair.
- Each was retrained in Rust with its own flow params. These equal E's except the `max_neurons` search bound, which
  was asserted.

### 2.2 Width × count table (VAL; dF1 / dr@.25 / wins vs the same E genome; 15 pairs)

```
reference rows               F1      FPR    r@.25   FuzS   AUC-S   cells   sbytes cuts: union / per neuron
E 7591 / 7592 / 7593         95.761  0.254  90.12   64.2   73.4    1.307M  379 / 27
                             95.552  0.257  89.41   61.3   71.7    1.299M  379 / 27
                             95.729  0.255  90.06   63.5   72.6    1.291M  379 / 27
E mean                       95.681  0.255  89.87   63.0   72.6    1.299M
E500 7639 (s1, pairs 7591)   95.746  0.280  89.88   66.4   73.8    2.609M  379 / 27     vs E s1: -0.015 F1, +0.026 FPR
E500 7640 (s2, pairs 7592)   95.636  0.270  89.56   62.5   72.4    2.637M  379 / 27     vs E s2: +0.084 F1, +0.013 FPR
E500 mean (s1, s2)           95.691  0.275  89.72   64.4   73.1    2.623M   (s3 = 7641 running, unpaired)
```

```
var  W    q   |  F1      dF1    sd    wins  |  FPR   maxFPR |  r@.25  dr@.25 |  FuzS  AUC-S | cells  dcells | kept E (b/a) | vs E500 (s1,s2: dF1, wins/10)
(a)  80   16  | 95.712  +0.031  .035  13/15 | 0.262  0.285  | 89.89  +0.03   | 63.8  72.9  | 1.25M  -0.05M | 234/231 | -0.009  5/10
(a)  80   32  | 95.721  +0.040  .052  13/15 | 0.263  0.291  | 89.90  +0.03   | 63.5  73.1  | 1.20M  -0.10M | 218/215 | +0.006  6/10
(a)  80   64  | 95.773  +0.092  .083  12/15 | 0.266  0.291  | 90.02  +0.15   | 64.5  73.6  | 1.10M  -0.20M | 186/183 | +0.043  9/10
(a)  80  100  | 95.740  +0.060  .085  11/15 | 0.271  0.302  | 89.94  +0.07   | 64.4  73.5  | 0.98M  -0.32M | 150/147 | +0.027  5/10
(a)  80  128  | 95.734  +0.054  .055  14/15 | 0.278  0.324  | 89.95  +0.08   | 64.8  73.3  | 0.89M  -0.41M | 122/119 | +0.009  6/10
(a) 120   16  | 95.746  +0.065  .034  15/15 | 0.261  0.285  | 90.05  +0.19   | 64.3  73.3  | 1.27M  -0.03M | 234/231 | +0.027  8/10
(a) 120   32  | 95.799  +0.118  .049  15/15 | 0.265  0.277  | 90.18  +0.32   | 65.6  73.9  | 1.24M  -0.06M | 218/215 | +0.085 10/10
(a) 120   64  | 95.827  +0.146  .072  15/15 | 0.269  0.285  | 90.22  +0.36   | 66.1  74.0  | 1.18M  -0.12M | 186/183 | +0.099 10/10
(a) 120  100  | 95.797  +0.116  .086  14/15 | 0.262  0.280  | 90.15  +0.29   | 65.1  73.8  | 1.11M  -0.19M | 150/147 | +0.074  9/10
(a) 120  128  | 95.754  +0.074  .066  13/15 | 0.270  0.294  | 90.00  +0.14   | 64.7  73.4  | 1.05M  -0.25M | 122/119 | +0.033  7/10
(a) 128   16  | 95.761  +0.080  .037  14/15 | 0.255  0.283  | 90.10  +0.24   | 64.0  73.3  | 1.27M  -0.03M | 234/231 | +0.045  9/10
(a) 128   32  | 95.788  +0.108  .045  15/15 | 0.267  0.283  | 90.17  +0.31   | 65.8  74.0  | 1.24M  -0.06M | 218/215 | +0.081 10/10
(a) 128   64  | 95.813  +0.132  .076  15/15 | 0.266  0.293  | 90.25  +0.39   | 65.3  73.9  | 1.19M  -0.11M | 186/183 | +0.102 10/10
(a) 128  100  | 95.783  +0.102  .079  13/15 | 0.262  0.283  | 90.15  +0.28   | 64.8  73.7  | 1.13M  -0.17M | 150/147 | +0.076 10/10
(a) 128  128  | 95.797  +0.116  .063  15/15 | 0.274  0.308  | 90.15  +0.28   | 65.8  73.6  | 1.08M  -0.22M | 122/119 | +0.072 10/10
(a) 160   16  | 95.778  +0.098  .037  15/15 | 0.261  0.289  | 90.15  +0.29   | 65.0  73.7  | 1.29M  -0.01M | 234/231 | +0.061 10/10
(a) 160   32  | 95.820  +0.139  .050  15/15 | 0.268  0.283  | 90.24  +0.38   | 66.4  74.2  | 1.27M  -0.03M | 218/215 | +0.111 10/10
(a) 160   64  | 95.840  +0.159  .087  15/15 | 0.261  0.284  | 90.36  +0.49   | 66.0  74.3  | 1.25M  -0.05M | 186/183 | +0.128 10/10
(a) 160  100  | 95.785  +0.104  .081  14/15 | 0.259  0.280  | 90.16  +0.30   | 64.8  73.6  | 1.22M  -0.08M | 150/147 | +0.072 10/10
(a) 160  128  | 95.738  +0.058  .059  13/15 | 0.271  0.299  | 89.98  +0.11   | 65.4  73.2  | 1.20M  -0.10M | 122/119 | +0.011  7/10
(b)  80   16  | 95.722  +0.041  .031  13/15 | 0.259  0.285  | 89.95  +0.09   | 63.8  73.0  | 1.30M  -0.003M| 243/240 | +0.008  5/10
(b)  80   32  | 95.732  +0.052  .049  13/15 | 0.260  0.273  | 89.91  +0.04   | 63.5  73.2  | 1.30M  -0.002M| 237/234 | +0.010  7/10
(b)  80   64  | 95.783  +0.103  .063  14/15 | 0.266  0.289  | 90.12  +0.25   | 64.8  73.7  | 1.30M  -0.003M| 225/219 | +0.051 10/10
(b)  80  100  | 95.794  +0.113  .061  14/15 | 0.275  0.296  | 90.07  +0.20   | 65.7  73.9  | 1.30M  -0.003M| 211/205 | +0.075 10/10
(b)  80  128  | 95.792  +0.112  .061  15/15 | 0.280  0.301  | 90.12  +0.26   | 66.2  73.9  | 1.30M  -0.003M| 200/194 | +0.080 10/10
(b) 120   16  | 95.747  +0.066  .028  15/15 | 0.260  0.289  | 90.06  +0.19   | 64.3  73.4  | 1.30M  -0.002M| 240/236 | +0.027  7/10
(b) 120   32  | 95.799  +0.118  .047  15/15 | 0.266  0.280  | 90.21  +0.35   | 65.7  73.9  | 1.30M  -0.003M| 229/227 | +0.082 10/10
(b) 120   64  | 95.824  +0.144  .056  15/15 | 0.270  0.289  | 90.18  +0.31   | 66.3  74.1  | 1.30M  -0.003M| 209/205 | +0.093 10/10
(b) 120  100  | 95.832  +0.151  .065  15/15 | 0.270  0.293  | 90.24  +0.37   | 66.5  74.2  | 1.30M  -0.003M| 187/183 | +0.123 10/10
(b) 120  128  | 95.810  +0.130  .072  14/15 | 0.276  0.298  | 90.16  +0.30   | 66.2  73.8  | 1.30M  -0.003M| 169/164 | +0.096  9/10
(b) 128   16  | 95.762  +0.081  .034  15/15 | 0.255  0.284  | 90.09  +0.22   | 64.1  73.4  | 1.30M  -0.002M| 239/236 | +0.051  9/10
(b) 128   32  | 95.796  +0.115  .045  15/15 | 0.266  0.285  | 90.16  +0.29   | 65.8  74.0  | 1.30M  -0.004M| 228/224 | +0.086 10/10
(b) 128   64  | 95.822  +0.141  .061  15/15 | 0.269  0.297  | 90.26  +0.40   | 66.0  74.0  | 1.30M  -0.003M| 206/203 | +0.099 10/10
(b) 128  100  | 95.819  +0.138  .074  15/15 | 0.265  0.295  | 90.19  +0.33   | 65.8  74.1  | 1.30M  -0.003M| 183/179 | +0.107 10/10
(b) 128  128  | 95.820  +0.139  .074  15/15 | 0.271  0.294  | 90.25  +0.38   | 66.1  74.0  | 1.30M  -0.003M| 163/160 | +0.104 10/10
(b) 160   16  | 95.779  +0.098  .035  15/15 | 0.264  0.287  | 90.07  +0.20   | 65.4  73.7  | 1.30M  -0.003M| 236/233 | +0.066 10/10
(b) 160   32  | 95.827  +0.146  .051  15/15 | 0.268  0.289  | 90.23  +0.37   | 66.6  74.3  | 1.30M  -0.003M| 222/220 | +0.117 10/10
(b) 160   64  | 95.846  +0.165  .081  15/15 | 0.263  0.292  | 90.37  +0.50   | 66.3  74.4  | 1.30M  -0.003M| 195/193 | +0.133 10/10
(b) 160  100  | 95.803  +0.123  .070  15/15 | 0.267  0.306  | 90.22  +0.36   | 66.0  73.8  | 1.30M  -0.003M| 164/163 | +0.092 10/10
(b) 160  128  | 95.767  +0.086  .065  14/15 | 0.273  0.314  | 90.05  +0.19   | 66.1  73.5  | 1.30M  -0.003M| 140/139 | +0.050  9/10
```

Per-genome dF1 (mean over 5 draws) for Luiz's points (`p2_table.csv` has every point):

```
                 7591    7592    7593
W128 q64  (a)   +0.066  +0.206  +0.123
W128 q100 (a)   +0.031  +0.191  +0.083
W128 q64  (b)   +0.078  +0.190  +0.154
W128 q100 (b)   +0.068  +0.216  +0.132
W160 q64  (a)   +0.070  +0.257  +0.150
W80  q64  (a)   -0.002  +0.157  +0.121
```

**FPR cap (0.288).**
- Every point's *mean* FPR is 0.255–0.280, under the cap.
- The max over 15 draws is above 0.288 at most q ≥ 64 points: 0.289–0.324.
- The points whose worst draw stays ≤ 0.288:
  - **(a) W160 q64: +0.159, 15/15, max FPR 0.284;**
  - (a) W160 q32: +0.139;
  - (a) W120 q64: +0.146, max 0.285;
  - (a) W120 q32: +0.118;
  - (a) W128 q32 and q100: +0.108 / +0.102, max 0.283.
- **W128 q64 is +0.132 (a) / +0.141 (b), 15/15. Its worst draw is 0.293 (a) / 0.297 (b), just over the cap.**

### 2.3 Selection-honest split-half (`p2_summary.log`)

Method: on a random half of VAL, pick the candidate and tau; score the other half. 20 splits per genome. The base
gets its own tau from the same half.

```
                                         7591            7592            7593
best point alone (W160 q64 a, 5 draws)   +0.047 (70 %)   +0.248 (100 %)  +0.234 (100 %)
W128 q64  (a)                            +0.036 (80 %)   +0.226 (100 %)  +0.150 (100 %)
W128 q100 (a)                            +0.034 (65 %)   +0.260 (100 %)  +0.033 (60 %)
W128 q64  (b)                            +0.039 (65 %)   +0.206 (100 %)  +0.139 (95 %)
W128 q100 (b)                            +0.130 (90 %)   +0.232 (100 %)  +0.140 (85 %)
pick among all 40 points x 5 draws       +0.064 (70 %)   +0.198 (95 %)   +0.163 (95 %)
```

The honest estimate is about **+0.14 mean**: +0.06 / +0.20 / +0.16 for pick-among-all.
- 7591 is the weak genome throughout. It is also the one whose E500 pair did not beat E.
- Halves are 79K rows, so a single genome's split-half SD is large. Read the 3-genome mean.

### 2.4 Mechanism per width (`p2_mech.py`; q=64 draw 0 of each W, 128 neurons; E7591 reference = 128 of its own neurons)

```
                                        E 80b    focused 80b  120b     128b     160b
distinct TRAIN-S addresses / neuron     2,256    629          1,103    1,207    1,632
TRAIN-S rows per S address              12.6     43.3         24.6     22.2     16.1
S addresses also written by non-S rows  17.0 %   16.9 %       5.4 %    4.2 %    1.5 %
VAL-S reads on an unseen address (Rust) 6.2 %    1.8 %        4.0 %    4.5 %    6.6 %
  of which Fuzzers-S rows               8.5 %    2.6 %        5.4 %    5.9 %    8.5 %
sbytes cuts per neuron (of 379)         27.5     47.7         72.3     77.1     97.0
TTL bits per neuron                     1.2      6.3          8.5      9.1      10.7
stored keys per neuron (all traffic)    2,655    1,028        1,649    1,750    2,248
pairwise bit Jaccard (same cluster)     0.046    0.225        0.378    0.413    0.576
  shared bits per pair                  7        29           66       75       117
pairwise VAL-S cell agreement           0.808    0.891        0.865    0.861    0.853
pairwise VAL-S cell correlation         0.36     0.38         0.46     0.48     0.53
ideal per-address counter AUC-S, median 71.0     74.5         76.1     76.3     77.1
attack neurons d >= .10 / fire >=80 % both  0 % / 86 %  0 % / 100 %  0 % / 100 %  0 % / 100 %  0 % / 94 %
benign neurons d >= .10                 61 %     25 %         83 %     88 %     98 %
```

(The address rows are data counts over the production bits. The unseen read is Rust: own-visit and other-visit
exports, neither visited. E500's union of neurons covers all 379 sbytes cuts, as does E's. Coverage of the union is not
the constraint; what one neuron sees is.)

### 2.5 Verdict

**Does width help?**
- **Yes from 80 to 120 bits; little beyond.**
  - At the best count, mean dF1 goes 80b +0.09–0.11, 120b +0.15, 128b +0.13–0.14, 160b +0.16–0.17.
  - r@.25 goes +0.15–0.25 → +0.31–0.36 → +0.39–0.40 → +0.49–0.50, and AUC-S 73.6 → 74.0–74.1 → 73.9–74.0 → 74.3–74.4.
  - 120 vs 128 vs 160 differ by less than the draw SD (.06–.09). The 80 → 120 step is ~1 SD and holds 15/15.
- Why 80 → 120 helps:
  - A wider focused neuron sees 72–97 sbytes cuts instead of 48 (E: 27) and 8–11 TTL bits.
  - Its S addresses stop colliding with non-S traffic (17 % → 5 % → 1.5 %).
  - Its own lookup gets better: ideal-counter AUC-S 74.5 → 76.1 → 77.1, against E neurons' 71.0.
  - Unseen reads stay low (≤ 6.6 %, no worse than E's 6.2 %). Width is not making the neurons abstain.
- Why it stops:
  - The pool has only 219 bits. Neurons converge: pairs share 66 / 75 / 117 bits at 120 / 128 / 160b, and cell
    correlation rises 0.38 → 0.53.
  - The vote of q near-copies adds little over one.
  - The θ .02 attack cluster stays saturated at every width (0 % of attack neurons discriminate). All the extra
    separation is in the benign cluster.
  - The per-neuron ceiling (77.1 at 160b) is still under RF-on-cut-E's 78.8.

**At what count does the gain saturate?**
- **q = 32–64 per cluster.**
- Under (a), q = 100–128 loses ground at every width: E neurons go, and focused copies add no new information.
- Under (b), more E neurons survive. At 80b the gain keeps rising to q = 100–128 (+0.11), because 80b focused
  neurons are cheap. At 120/128b it is flat from q = 64 to 128 (+0.14–0.15). At 160b it falls after 64.
- FPR creeps up with q (mean 0.26 → 0.28; worst draws 0.29–0.32 at q ≥ 100).

**Luiz's points, 128b:**
- q=64: +0.132 (a) / +0.141 (b), 15/15, split-half +0.036 / +0.226 / +0.150 (a); mean FPR 0.266–0.269, worst draw
  0.293–0.297.
- q=100: +0.102 (a) / +0.138 (b), 13/15 and 15/15, split-half +0.034 / +0.260 / +0.033 (a) and +0.130 / +0.232 /
  +0.140 (b).
- 128b is not distinguishable from 120b or 160b.

**Does E + q S-focused neurons reach E500's F1 at E's cells and FPR ≤ 0.288?**
- **Yes, on VAL, on the two paired seeds.**
- E500 (7639/7640) reads VAL F1 95.746 / 95.636 at FPR 0.280 / 0.270, with 2.61–2.64M cells (2× E).
- (b) W128 q64 at E's cells (−3K) beats it by +0.099 (10/10 draw-pairs) at mean FPR 0.269. Its worst single draw is
  0.297, over the cap.
- Fully inside the cap on every draw: (a) W160 q64 is +0.128 vs E500 (10/10), max FPR 0.284, 1.25M cells; (a) W120
  q64 is +0.099 (10/10), max 0.285, 1.18M cells.
- Caveats:
  - E500 itself is only +0.035 over E on VAL (−0.015 s1, +0.084 s2), so the bar is low.
  - s3 (7641) is still running and is not in this comparison.
  - This is a post-hoc replacement on GA winners, not a GA result.

**Bottom line for the paper gap.** Width and count tuning add about +0.05–0.07 over the best 80b S point (+0.09–0.11). The best
equal-cell points are +0.14–0.17 VAL (honest ≈ +0.14), about a quarter to a third of the 0.548 VAL gap to RF raw. The
T lever (Part 1d) stacks with S at 80b (+0.139). Combining wide S neurons with T neurons was not measured. No point
reaches RF raw (VAL 96.23).

## Summary for the next step (hand-off)

- The gap outside S is T (27 %), a Fuzzers-vs-normal problem with the same mechanism as S, plus U (13 %), which is
  operating-point noise.
- The connectivity lever applies to T only with TTL anchors. S+T stacks: +0.139 VAL, 9/9, FPR ≤ 0.279.
- Wider focused neurons help up to ~120 bits at q = 32–64 per cluster. They beat E500 at E's cells on VAL.
- Any GA arm (an S/T-pool + TTL-anchor connectivity prior, with or without a 120–160b focused group) needs:
  - code, a `KNOWN_PARAMS` entry and a worker swap;
  - the ABI-32 mixed-width fix installed if widths > 64 go *inside* clusters (a separate homogeneous group avoids it);
  - an experiment-design ruling on n (3 genomes × 3–5 draws; the honest gain ≈ 1.5–2 draw-SD) before a 35–50 h n=3
    run under the prereg rule.
- Not levers:
  - unanchored S/T-focused neurons (0/27 on T, 0/18 on S in IDS-85);
  - the write rule (majority leaves AUC-T flat);
  - the feature list (RF gains as much; IDS-77 §4).

