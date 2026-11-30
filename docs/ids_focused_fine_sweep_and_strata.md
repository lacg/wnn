# IDS-86b: unswr focused neurons, fine width × count sweep + automatic strata (30/11/2026)

**Scope and rules.**
- VAL and TRAIN only. TEST was never scored. In Part A, VAL is rebound to the report slot (`val_as_report`). In Part B,
  the fold evaluators hold TRAIN rows only.
- No flows, no DB writes, no wheel or worker changes. Worker PID 51963 and flow 7641 were not touched.
- Everything ran at `nice 10`, `RAYON_NUM_THREADS` 2–4, on the installed worker wheel.
- Every WNN training and every cell read is Rust (`IdsEvaluatorFactory` → `IDSCacheWrapper.export_neuron_outputs` /
  `export_trained_layer`). Python only sums the exported per-neuron cell weights, as the production vote does.
- E = GA `best_f1` final genomes of flows 7591–7593. BINARY, vote, θ .02, rate .25, each genome's own params. VAL F1
  95.761 / 95.552 / 95.729 (mean 95.681), FPR 0.254–0.257, cells 1.29–1.31M.
- Method, S/T definitions, separate-group scoring for W > 64 and the equal-cells rule are as in
  `docs/ids_outside_s_and_width.md`. Changes are listed in §A.1.
- Raw outputs and scripts are in `logs/ids/ids_focused_fine/` (git-ignored).
- Every number here is VAL: tuning grade, never a report number.

## A.1 Method changes vs IDS-86 (all checked exactly)

**1. Neurons are compared by (cluster, connections, occurrence), never by position** (`probe_indep.py`, `probe_key.py`).
- Setup: E 7591 is retrained in Rust as a 64-per-cluster random subset and as a reversed-order genome.
- Mapping each neuron by (cluster, exact connection tuple, occurrence rank) gives **0 mismatched VAL columns out of
  365 and 493**. By position, 86 columns mismatch, because E carries 297 duplicate neurons (152 / 145 per cluster).
- A q-prefix of a focused group gives the same columns and stored keys as those neurons trained alone (max diff 0.0).
- Consequence: each group is trained once in Rust, and any kept subset or union is read by key.
- In-run check (`sweep.jsonl` `method_check`): the (b) W104 q48 + T80 graft read by key equals three direct Rust
  retrains (E-kept, S group, T group). Margin max diff 0.0; cells 1,303,112 vs 1,303,112.

**2. Nested draws (same clean draw rule).**
- Each draw d makes 100 neurons per cluster at W = 128: 2 TTL bits, then distinct pool bits.
- A W-bit neuron is the first W bits of its row; the q-group is the first q rows per cluster.
- Every (W, q) slice is a valid clean draw. Nesting pairs the W- and q-curves within a draw, but the draws differ from
  IDS-86's per-point draws (see the FPR caveat in §A.3).

**3. E victim order is a seeded RANDOM permutation per (genome, draw)**, `seed = 7100000 + 100·flow + d`. It is not
impact-ranked, and the same order is used in every arm.

**4. Equal cells (b), exact rule.**
- Drop E neurons per cluster in the victim order until kept cells_c + added cells_c ≤ E cells_c, keeping at least 8.
- Kept cells are read by key, so the rule is occurrence-aware.
- Measured cells land at E − 0.3K to −3K.

**5. TRAIN-derived pools: `rfgain80_v1` re-derivation and hashes** (`pool_repro.py`).
- Rule: bucket-RF split gain on TRAIN-stratum rows, Fuzzers vs normal, 200 trees, seed 20421. Per feature, keep the
  bits holding 80 % of its gain plus the crossing bit.
- It is applied to the IDS-85/86 greedy k=3 feature sets.
- Both pools are reproduced bit for bit.
- Hash = sha256 of the comma-joined sorted bit list, first 16 hex characters.

```
pool  feature sets (raw_k3 | cutE_k3)                                   sep bits  hash(sep)          +14 TTL bits  hash(sep+TTL)
S     sbytes,Spkts,ct_srv_dst | sbytes,ct_srv_dst,smeansz                 205      c9e43b01e197ed34   219           1180d782c0bca6f9
T     sbytes,ct_srv_dst,ct_src_dport_ltm | smeansz,ct_srv_dst,ct_src_dport_ltm  195   95ed98ce91593911   209           a6f74fe963453ab5
```

The sweep draws from the +TTL pools (219 / 209 bits; TTL = sttl, ct_state_ttl, dttl = 14 bits). Every neuron holds
≥ 2 TTL bits.

## A.2 Grid and readout

- **S-focused:** W ∈ {80, 88, 96, 104, 112, 120, 128} × q ∈ {16, 24, 32, 48, 64, 80, 100} per cluster.
- **Variants:** (a) replace q of E's neurons; (b) equal cells.
- **Combined arms:** + T-focused k=32 per cluster at W_T ∈ {80, 104, 128}, at every grid point. In (a), q + 32 E
  neurons are dropped per cluster; in (b), cells are matched to E including the T cells.
- **Size:** 3 E × 5 draws = 15 pairs per point; 5,880 points (`sweep.py`, 15 min).
- **Win:** that pair's VAL F1 is above the same E genome's own VAL F1.
- **draw-SD:** pooled within-genome SD of dF1 over the 5 draws, i.e. sqrt of the mean of the 3 per-genome variances.
- **Columns:** r@.25 = recall at FPR ≤ 0.25 %; cells = `Footprint.physical_cells`.

## A.3 Fine table (VAL)

S-focused alone. Each cell is `mean dF1 ± draw-SD / smooth fit / worst-draw FPR` (`analysis.log`).

```
(a) equal count  W80                 W88                 W96                 W104                W112                W120                W128
q= 16  +0.023±0.025/.015/0.289  +0.041±0.026/.030/0.281  +0.045±0.031/.043/0.277  +0.046±0.023/.054/0.275  +0.065±0.022/.064/0.283  +0.067±0.035/.071/0.283  +0.080±0.028/.077/0.280
q= 24  +0.046±0.040/.046/0.285  +0.057±0.022/.061/0.289  +0.078±0.041/.074/0.286  +0.065±0.023/.085/0.287  +0.105±0.022/.094/0.280  +0.093±0.030/.102/0.286  +0.106±0.032/.107/0.282
q= 32  +0.051±0.037/.063/0.288  +0.079±0.036/.078/0.285  +0.095±0.037/.090/0.287  +0.092±0.028/.101/0.290  +0.120±0.040/.111/0.279  +0.114±0.037/.118/0.290  +0.130±0.040/.123/0.288
q= 48  +0.076±0.027/.080/0.293  +0.091±0.031/.094/0.287  +0.096±0.029/.107/0.288  +0.107±0.026/.118/0.289  +0.135±0.034/.127/0.283  +0.127±0.044/.134/0.289  +0.149±0.027/.139/0.283
q= 64  +0.092±0.050/.086/0.293  +0.103±0.039/.101/0.285  +0.122±0.032/.113/0.291  +0.130±0.044/.124/0.289  +0.150±0.039/.133/0.287  +0.131±0.043/.140/0.289  +0.156±0.038/.145/0.282
q= 80  +0.086±0.050/.089/0.299  +0.113±0.047/.103/0.297  +0.120±0.044/.115/0.297  +0.128±0.044/.126/0.293  +0.138±0.048/.135/0.278  +0.130±0.049/.142/0.287  +0.148±0.040/.147/0.296
q=100  +0.080±0.043/.088/0.301  +0.104±0.032/.102/0.301  +0.115±0.030/.115/0.299  +0.129±0.045/.125/0.297  +0.132±0.035/.134/0.288  +0.130±0.044/.141/0.293  +0.140±0.028/.146/0.295
cells (a): 1.25M (W80 q16) ... 0.99M (W80 q100) ... 1.13M (W128 q100); E = 1.30M.  wins 10-15/15; >= 14/15 for every W >= 88.

(b) equal cells
q= 16  +0.025±0.018/.017/0.274  +0.040±0.025/.032/0.270  +0.051±0.023/.045/0.267  +0.048±0.021/.056/0.268  +0.063±0.018/.066/0.285  +0.063±0.034/.074/0.274  +0.082±0.020/.080/0.278
q= 24  +0.044±0.025/.047/0.283  +0.062±0.029/.062/0.277  +0.085±0.035/.074/0.310  +0.072±0.024/.085/0.291  +0.105±0.019/.094/0.272  +0.093±0.035/.102/0.285  +0.103±0.036/.108/0.293
q= 32  +0.060±0.025/.067/0.276  +0.079±0.035/.081/0.290  +0.088±0.031/.093/0.286  +0.101±0.021/.103/0.288  +0.131±0.029/.112/0.282  +0.118±0.032/.120/0.310  +0.131±0.048/.125/0.308
q= 48  +0.085±0.034/.090/0.278  +0.099±0.034/.104/0.291  +0.110±0.032/.116/0.286  +0.111±0.026/.126/0.290  +0.137±0.036/.134/0.304  +0.144±0.039/.141/0.309  +0.157±0.040/.147/0.306
q= 64  +0.103±0.040/.105/0.289  +0.105±0.028/.118/0.290  +0.129±0.032/.130/0.287  +0.139±0.037/.140/0.293  +0.161±0.047/.148/0.306  +0.155±0.035/.154/0.289  +0.171±0.030/.159/0.283
q= 80  +0.121±0.033/.115/0.292  +0.129±0.035/.128/0.295  +0.144±0.038/.139/0.286  +0.157±0.041/.149/0.312  +0.155±0.034/.157/0.311  +0.150±0.039/.163/0.290  +0.172±0.036/.168/0.299
q=100  +0.125±0.040/.124/0.290  +0.144±0.032/.136/0.295  +0.148±0.029/.148/0.298  +0.163±0.036/.157/0.296  +0.171±0.030/.165/0.288  +0.152±0.038/.171/0.293  +0.164±0.030/.175/0.297
cells (b): 1.295-1.297M at every point.  wins 12-15/15; 15/15 for every W >= 96.
```

S + T80 (T-focused k=32 at 80b added). dF1 / worst-draw FPR:

```
(a)   W80          W88          W96          W104         W112         W120         W128
q= 16 .090/.283    .097/.287    .107/.280    .111/.282    .117/.280    .127/.284    .136/.283
q= 24 .096/.278    .111/.283    .131/.282    .130/.283    .156/.280    .149/.289    .160/.285
q= 32 .098/.282    .123/.286    .142/.284    .138/.287    .168/.280    .158/.285    .173/.284
q= 48 .098/.283    .121/.288    .142/.291    .139/.287    .169/.285    .162/.289    .178/.280
q= 64 .098/.290    .116/.291    .137/.293    .152/.292    .168/.289    .157/.287    .179/.284
q= 80 .107/.288    .125/.285    .143/.294    .149/.287    .161/.286    .143/.288    .166/.289
q=100 .112/.308    .117/.308    .143/.304    .154/.293    .156/.294    .148/.293    .170/.283
(b)   dF1 .099-.214 (best W128 q64 +.214); worst-draw FPR 0.287-0.316. Only 4 of 49 points are inside the cap.
```

**Mechanism per W** (`mech.jsonl`). Connection stats are over all 5 draws. Address sharing is a TRAIN data count on
draw 0's first 32 neurons per cluster. All three are per-neuron properties and do not depend on q; the Jaccard table is
flat across q to ±0.001.

```
                                       E 80b   W80    W88    W96    W104   W112   W120   W128  | R-anchor W120  R-wide W120
sbytes cuts per neuron (of 379)         27.2   47.8   52.7   57.6   62.4   67.3   72.2   77.1  |    40.0          40.0
TTL bits per neuron                      1.2    6.3    6.8    7.2    7.7    8.2    8.6    9.1  |     3.3           1.6
S addresses also written by non-S       16.8%  16.6%  13.7%  11.1%   8.5%   6.4%   6.0%   4.0% |     6.2%          7.7%
distinct TRAIN-S addresses per neuron   2,242   621    716    823    913  1,016  1,125  1,206 |   3,869         4,230
pairwise bit Jaccard (same cluster)     0.046  0.226  0.253  0.282  0.314  0.345  0.379  0.414 |    0.059         0.057
cells per focused neuron                2,655  1,028  1,156  1,278  1,401  1,529  1,646  1,764
```

**FPR caveat.**
- The worst draw of 15 is a noisy statistic.
- IDS-86's own draws put (a) W128 q64 at 0.293; these nested draws put the same point at 0.282.
- (a) W120 q64 reads 0.289 in both.
- A point 0.005 under the cap is not robustly under it.

## A.4 Smooth fit and the knee

**Fit.** Least squares, quadratic in (W, log2 q) with an interaction, on the 49 point means of each (arm, variant).
The residual SD is 0.008 for every fit, against draw-SDs of 0.02–0.05. The surface describes the grid well.

**1-D curves** (marginal means; the per-q and per-W rows above are the bands):
- dF1 vs W, (a): 80 .065, 88 .084, 96 .096, 104 .100, 112 .121, 120 .113, 128 .130.
- dF1 vs W, (b): 80 .080 … 112 .132, 120 .125, 128 .140. The rise is steady up to ~112. 112 → 128 is +0.01–0.02,
  below one draw-SD. IDS-86 found 160 ≈ 128 ≈ 120.
- dF1 vs q, (a): 16 .053, 24 .078, 32 .097, 48 .111, 64 .126, 80 .123, 100 .119. It peaks at 64; replacing more E
  neurons costs.
- dF1 vs q, (b): 16 .053 … 64 .138, 80 .147, 100 .152. It keeps rising slowly, but the worst-draw FPR crosses the cap
  at most q ≥ 48 points.
- Plateau of the fitted surface: (a) +0.147, (b) +0.175. Both sit at the W = 128 grid edge, at q 80 / 100.

**Knee rule** (fixed in `analysis.py`): among points whose worst VAL draw has FPR ≤ 0.288, take the smallest W, then
the smallest q, with fit ≥ plateau − draw-SD(point).

```
arm / variant     knee        dF1 ± draw-SD   wins   mean FPR  worst FPR   dr@.25   cells    per genome (7591/7592/7593)
S  (a)            W112 q32    +0.120 ± .040   15/15  0.262     0.279       +0.36    1.23M    +.080 / +.170 / +.109
S  (b)            W96  q80    +0.144 ± .038   15/15  0.271     0.286       +0.36    1.30M    +.097 / +.187 / +.149
S+T80 (a)         W88  q80    +0.125          -      -         0.285       -        -        (knee by rule; W112 q32 is +0.168, below)
S+T80 (b)         none        no point within one draw-SD of the plateau is inside the cap (4/49 inside)
```

- The (a) knee is the same whether W or q is minimised first.
- The (b) q-first knee is W128 q64: +0.171, worst 0.283.
- 23 of 49 (a) points and 19 of 49 (b) points meet the cap.

**Exact candidate: S knee (a) W112 q32 + T k32 at 80b, measured together.**
- dF1 **+0.168 ± .041, 15/15**; per genome +.157 / +.201 / +.147.
- Mean FPR 0.260, **worst draw 0.280**; dr@.25 +0.53; cells 1.14M (−0.16M vs E).

**T width check at the S knee (a) W112 q32:**

```
T width    dF1 ± draw-SD   wins   mean FPR  worst FPR   AUC-T   cells
none       +0.120 ± .040   15/15  0.262     0.279       77.6    1.23M
T 80b      +0.168 ± .041   15/15  0.260     0.280       78.0    1.14M
T 104b     +0.184 ± .044   15/15  0.260     0.276       78.8    1.17M
T 128b     +0.197 ± .030   15/15  0.256     0.281       79.1    1.20M
```

T width adds +0.016 (104b) and +0.029 (128b) over T 80b. That is 0.4–0.7 draw-SD, on one S point.

**Split-half honest estimate** (`phase2.jsonl`). On a random half of VAL, pick the candidate and tau; score the other
half; 20 splits per genome.

```
                                         7591            7592            7593            mean
knee (a) W112 q32 alone, 5 draws        +0.056 (80 %)   +0.187 (95 %)   +0.096 (80 %)   +0.113
knee + T80 k32, 5 draws                 +0.131 (100 %)  +0.245 (100 %)  +0.124 (95 %)   +0.167
pick among all 98 S points x 5 draws    +0.059 (80 %)   +0.251 (100 %)  +0.093 (90 %)   +0.134
```

- The knee itself was picked on full VAL, so the knee rows are still mildly optimistic.
- The pick-among-all row carries the full grid selection.
- Honest reading: **S alone ≈ +0.11; S + T80 ≈ +0.15–0.17.** 7591 remains the weak genome.

## A.5 Controls and drop rules (`phase2.py`, 3 E × 5 draws, same grafting)

- **R-anchor:** q random cut-E bits per neuron + ≥ 2 TTL bits (clean draw).
- **R-wide:** random bits, no anchor.
- **Drop rules:**
  - plain_retrain = the sweep's rule;
  - lastcopy_v1 = `random_lastcopy_v1`;
  - plain_keepcells = victims removed, survivors keep their original cells, no retrain.

```
point               arm           rule            dF1 ± dSD      wins   mean FPR  worst FPR  dr@.25   cells
(a) W112 q32 KNEE   focused       plain_retrain   +0.120 ± .040  15/15  0.262     0.279      +0.36    1.23M
                    focused       lastcopy_v1     +0.120 ± .040  15/15  0.262     0.279      +0.36    1.23M
                    focused       plain_keepcells +0.118 ± .025  15/15  0.262     0.283      +0.33    1.23M
                    focused+T80   plain_retrain   +0.168 ± .041  15/15  0.260     0.280      +0.53    1.14M
                    focused+T80   lastcopy_v1     +0.168 ± .041  15/15  0.260     0.280      +0.53    1.14M
                    focused+T80   plain_keepcells +0.151 ± .040  15/15  0.263     0.285      +0.44    1.14M
                    R-anchor      plain/lastcopy  +0.029 ± .040   8/15  0.261     0.291      +0.05    1.41M
                    R-wide        plain/lastcopy  +0.019 ± .023   8/15  0.271     0.294      -0.05    1.41M
(a) W120 q64        focused       plain/lastcopy  +0.131 ± .043  15/15  0.272     0.289      +0.34    1.18M
                    R-anchor      plain/lastcopy  +0.105 ± .062  13/15  0.282     0.404      +0.26    1.56M
                    R-wide        plain/lastcopy  +0.075 ± .057  12/15  0.264     0.301      +0.20    1.55M
(a) W160 q64        focused       plain/lastcopy  +0.144 ± .038  15/15  0.262     0.285      +0.44    1.25M
                    R-anchor      plain/lastcopy  +0.120 ± .039  15/15  0.287     0.388      +0.32    1.77M
                    R-wide        plain/lastcopy  +0.105 ± .054  14/15  0.287     0.399      +0.24    1.77M
(b) W96 q80         focused       plain/lastcopy  +0.144 ± .038  15/15  0.271     0.286      +0.36    1.30M
                    R-anchor      plain/lastcopy  +0.086 ± .045  13/15  0.288     0.322      +0.19    1.30M
                    R-wide        plain/lastcopy  +0.018 ± .076   7/15  0.277     0.307      -0.04    1.30M
```

**Controls: R-anchor comes within one draw-SD of the focused graft at the two large points. There, most of the F1
gain is TTL conditioning plus extra cells, not the focused pool.**
- At (a) W120 q64: R-anchor +0.105 vs focused +0.131 (gap 0.026 < 0.043).
- At (a) W160 q64: R-anchor +0.120 vs +0.144 (gap 0.024 < 0.038).
- At both, R-anchor costs +0.38 to +0.52M cells more than focused. Random wide neurons store ~4K distinct addresses
  each, against ~1.1K for focused ones. R-anchor also breaks the cap (worst 0.39–0.40).
- **At the knee the pool matters:** R-anchor +0.029 (8/15) vs focused +0.120 (15/15); the gap is 2.3 draw-SD.
- **At equal cells it also matters:** R-anchor +0.086 vs +0.144 at (b) W96 q80; the gap is 1.5 draw-SD, and R-anchor
  breaks the cap.
- R-wide (no anchor) is below R-anchor everywhere. The anchor alone is worth +0.01 to +0.07.

**Drop rules.**
- Under a retrain, plain seeded random and `random_lastcopy_v1` give **bit-identical results**. Retraining renumbers
  duplicate occurrences, so removing copy 0 or the last copy leaves the same kept model (probe A.1).
- They differ only if survivors keep their old cells without a retrain (plain_keepcells). There the knee + T80 drops
  from +0.168 to +0.151, and worst FPR goes to 0.285.
- So the shipped rule (`random_lastcopy_v1`) reproduces the retrained numbers exactly, whether or not the graft
  retrains survivors.

## Part B: can strata be found automatically, on TRAIN only?

### B.1 Rule (deterministic, no human; `auto_strata.py`, `auto_refine.py`)

1. **OOF errors.**
   - 5-fold stratified CV (seed 0, on the multiclass TRAIN label) of each E genome in Rust: train 4 folds, export the
     5th through `IDSEvaluator` built on TRAIN rows only.
   - Pooled OOF margin → macro-F1-optimal tau on TRAIN.
   - Consensus error = misclassified by ≥ 2 of the 3 E genomes.
   - Why E's own architecture and not an RF proxy: the target is where *E* fails, and RF fails elsewhere (it already
     wins S and T). The cost is small: 15 Rust trainings, about 2 minutes on unswr. Cut points were fitted on full
     TRAIN, so the OOF folds see TRAIN-wide cuts. This is TRAIN-internal only.
   - unswr OOF: F1 95.54–95.60, FPR 0.26–0.27, 8,036–8,154 errors per genome; consensus 7,854 (4,849 FN / 3,005 FP).
2. **Tree.**
   - Depth ≤ 3, `class_weight=balanced`, min leaf 0.1 % of TRAIN.
   - Features: the 20 encoded features as cut buckets (bucket = count of set thermometer bits, so every split is a
     production cut).
   - Target: consensus error.
3. **Strata (v1).** Leaves holding ≥ 10 % of errors with error-rate lift ≥ 5. The result is the same at x = 5 / 10 / 20 %.
4. **One refinement (v2, fixed before its output was seen).** Any v1 stratum holding > 50 % of errors is re-split with
   the same tree on its own rows. Sub-strata are sub-leaves with ≥ 10 % of all errors and lift ≥ 1.5 over the parent.
5. **Bits per stratum (`rfgain80_v1`).**
   - Positive = the attack categories that make up ≥ 50 % of the stratum's OOF FN; negative = normal.
   - In-stratum RF on buckets, without the path features → top-3 features.
   - Bucket-RF split gain → the bits holding 80 % of each feature's gain.
   - **Anchor = the path-cut bits** (one bit per path condition, the bit that encodes bucket ≥ k). Every auto neuron
     holds all anchor bits. This is the generic analogue of the TTL anchor.

### B.2 unswr: does it rediscover S and T?

Hand regions on TRAIN, consensus errors: S 64.2 %, T 28.5 %, U 6.2 %.

```
stratum   path (TRAIN cuts)                                                rows    err share  lift  | S jacc  T jacc  U jacc | S in stratum  T in stratum  U in stratum
v1 leaf8  sttl>=61 & proto rank<7.5 & ct_dst_sport_ltm<5.5                 54,645  99.6 %     23.1  |  0.47    0.19    0.20  |   100 %         52 %          100 %
v2 8.10   v1 & ct_srv_dst>=1.5 & ct_state_ttl<2.5 & service rank<3.5       23,282  81.1 %      1.9* |  0.44    0.15    0.03  |    64 % of the stratum is S, 27 % T, 4 % U
(*lift over the parent)
```

- **Partly rediscovered.**
  - The rule isolates the TTL-conditioned Fuzzers-vs-normal region with no human input. v1 is the coarse TTL/proto
    block holding 99.6 % of errors.
  - v2 narrows it to `ct_state_ttl ≤ 2` & ct_srv_dst ≥ 1.5 & service rank < 3.5, which is 91 % S ∪ T.
  - **It does not separate S from T.** S and T both concentrate errors (lift 23 vs the background), so an
    error-predicting tree has no reason to split them apart.
  - The positive class is chosen automatically and is Fuzzers in both.
  - The 3 per-genome trees give the same single v1 leaf.
- **Pools** (`graft_auto.jsonl`):
  - v1: top-3 = sbytes, smeansz, ct_srv_dst (the hand-S features). 205 sep bits + 3 anchor bits = 208,
    hash `06135382523fe03d`. It shares 163 bits with hand S and 93 with hand T.
  - v2: sbytes, smeansz, dur. 240 + 6 anchor bits = 246, hash `984fd1de0472a854`. It shares 161 bits with hand S and 92
    with hand T.
- **Graft vs hand S+T** at the frozen point: (a) W112, 3 E × 5 draws, paired by (genome, draw).

```
arm                            dF1 ± dSD      wins   mean FPR  worst FPR  r@.25   cells   vs hand S+T80 (paired)
hand S  W112 q32               +0.120 ± .040  15/15  0.262     0.279      90.23   1.23M   -0.048,  2/15
hand S W112 q32 + T80 k32      +0.168 ± .041  15/15  0.260     0.280      90.39   1.14M     -
auto v1 W112 q32               +0.102 ± .045  15/15  0.264     0.285      90.18   1.24M   -0.066,  1/15
auto v1 W112 q64               +0.148 ± .029  15/15  0.270     0.285      90.22   1.17M   -0.020,  5/15
auto v2 W112 q32               +0.115 ± .031  15/15  0.249     0.270      90.23   1.31M   -0.053,  3/15
auto v2 W112 q64 (= S+T count) +0.152 ± .039  15/15  0.247     0.271      90.38   1.31M   -0.016,  6/15
```

- At the same neuron count, **auto v2 matches hand S+T within half a draw-SD.**
  - F1: −0.016, 6/15.
  - Worst-draw FPR is lower: 0.271 vs 0.280.
  - r@.25 is equal (90.38 vs 90.39).
  - It costs ~0.17M more cells than hand S+T80 (1.31M vs 1.14M; ≈ E's 1.30M). The 6 always-on anchor bits multiply the
    addresses.
- Auto v1 is −0.02 at q64.
- The auto graft is a single focused group. Hand S+T uses two groups and two pools.

### B.3 Second dataset: unswt (`temporal_3way`, E = flows 7600–7602; TRAIN 175,341 rows, 68 % attack)

- OOF: F1 94.05–94.10, FPR 9.1–9.4 %; 8,776 consensus errors (3,688 FN / 5,088 FP).
- v1 leaves:

```
leaf  path                                                       rows    err share  lift  | in hand-S   hand-S covered
13    tcprtt>=0.0744 & ct_srv_dst>=1.5 & ct_state_ttl<2.5        21,025  63.9 %     5.33  |   87 %         55 %       STRATUM
6     tcprtt<0.0744 & smeansz>=273.5 & sbytes<2559               4,070  10.6 %     4.57  |                            (lift < 5: not a stratum)
3     tcprtt<0.0744 & smeansz<273.5 & sbytes<113                 7,121  10.2 %     2.51
10    tcprtt>=0.0744 & ct_srv_dst<1.5 & dmeansz<179.5            15,219   9.3 %     1.08
hand regions:  S 67.0 % of errors (rate 17.8 %),  T 23.3 % (rate 2.6 %, 78,859 rows: diffuse),  U 9.3 %
```

- **One stratum, essentially S.** 87 % of its rows are S, its first split is tcprtt (not sttl), and its hard class is
  Fuzzers.
- Pool: smeansz, dmeansz, sbytes. 46 sep bits + 18 anchor bits = 64, hash `062bb6cf30f69e42`. The anchor is large
  because tcprtt / ct_srv_dst / ct_state_ttl buckets each contribute a cut bit, and unswt has 287 encoded bits.
- The v2 refinement finds no sub-leaf with lift ≥ 1.5 (best 1.30), so v2 = v1.
- T exists on unswt but is diffuse (2.6 % error rate over 79K rows), so the rule rightly does not graft it.
- No graft was run on unswt.

### B.4 The TTL caveat and datasets without such features

- sttl, dttl and ct_state_ttl are known UNSW-NB15 testbed artifacts in the literature: attack traffic carries
  generator-specific TTLs. S and T are TTL cells, so part of what the focused neurons exploit may be the testbed, not
  the attack.
- The auto rule does not assume TTL:
  - Strata come from whichever features concentrate E's OOF errors.
  - Anchors are that stratum's own path-cut bits.
  - On unswt the first split was tcprtt.
- On a dataset without such features (e.g. CICIDS2017 flows), the expected behavior:
  - (i) If errors concentrate in a protocol / service / flow-size region, the rule returns that region, anchored on
    its own cuts.
  - (ii) If errors are diffuse (no leaf with ≥ 10 % of errors at lift ≥ 5), it returns **no strata and grafts
    nothing**. That is the safe default, and it is what happened to T on unswt.
- **Caveat from the controls (A.5).** Anchored random bits alone recover most of the gain at large W × q. A stratum
  anchor can therefore help by conditioning addresses on any region, informative or artifactual. The paper should
  report the gain with the R-anchor control next to it.
- No cicids run was made. unswt was the cached dataset that fit.

## Recommended frozen config (for the prereg)

- **Base:** E (BINARY vote θ .02, rate .25).
- **S group:** S-focused, separate homogeneous group, **W = 112, q = 32 per cluster**.
  - Pool `1180d782c0bca6f9` (219 bits = 205 rfgain80 + 14 TTL).
  - Each neuron = 2 TTL bits + 110 distinct pool bits.
- **T group:** T-focused, separate group, **W = 80, k = 32 per cluster**.
  - Pool `a6f74fe963453ab5` (209 bits = 195 + 14 TTL), same anchor rule.
- **Victims:** (a) replace 64 E neurons per cluster (32 + 32), in a seeded random victim order, `random_lastcopy_v1`.
- **VAL numbers:**
  - dF1 **+0.168 ± 0.041 draw-SD, 15/15**, worst-draw FPR **0.280 ≤ 0.288**, mean FPR 0.260, cells 1.14M (−12 % vs E).
  - Split-half +0.167 (+0.131 / +0.245 / +0.124).
  - Honest expectation ≈ +0.15.
- **Why (a), not (b):** every (b) + T point within one draw-SD of the plateau breaks the worst-draw cap. (a) also saves
  cells.
- **Optional:** T at 128b reads +0.197 (worst 0.281, 1.20M cells) at the same point. That is +0.03 over T80, 0.7
  draw-SD, at one point only. Pre-register it as an arm only if the A/B budget allows.
- **Alternative with no hand-defined strata:** auto v2 W112 q64 reads +0.152, 15/15, worst 0.271, 1.31M cells. It
  ties hand S+T within half a draw-SD, so the rule is not hand-tuned to UNSW.
- **Do not freeze a large point (W ≥ 120, q ≥ 64).** There, R-anchor is within one draw-SD (TTL conditioning, not the
  pool), and worst-draw FPR sits on the cap.
- All of this is VAL tuning on GA winners. It is not a TEST or GA result, and it closes about 0.15 of the 0.548 VAL gap
  to RF raw.
