# unswr abstaining-neuron VAL gates: A, C, I1, I2 (30/11/2026)

Offline gates for `docs/ids_abstaining_neuron_design.md` (IDS-77 lever 1), with Luiz's choice A1 + a post-GA bank at
**equal cells** and his two ideas I1 / I2.

**Scope.** VAL + TRAIN of unswr `random_3way` only. TEST never entered the Rust cache: VAL is rebound to the report
slot (`val_as_report`). No flows, no DB writes, no wheel or worker change. Flow 7641 and the worker were not touched.
Everything ran at `nice 10` with `RAYON_NUM_THREADS=4` on the installed worker wheel (ABI 31).

**Method.**
- Training and per-neuron reads are Rust (`IdsEvaluatorFactory` → `IDSEvaluator` → `IDSCacheWrapper`,
  `export_neuron_outputs` / `export_trained`). Python only adds exported per-neuron weights and per-row cluster scores.
- Readout = macro F1 at the F1-optimal VAL threshold (the `margin_val_cal` rule).
- Columns:
  - **Fuz / FuzS / FzNT:** Fuzzers recall on all rows / the S stratum (sttl 254 & ct_state_ttl 1) / rows with no TRAIN twin.
  - **r@.25:** recall at FPR ≤ 0.25 %.
  - **cells:** stored entries (`Footprint.physical_cells`).
- **Honest:** split-half selection. On a random half of VAL, pick the variant and τ; score the other half at that τ.
  The base gets its own τ from the same half. 20 splits per genome, averaged.
- Raw outputs and scripts: `logs/ids/ids_abstain_gates/` (git-ignored).

**Baseline reproduced:** E GA genomes 7591–7593 (BINARY, vote θ .02, rate .25) give VAL F1 **95.681**, FPR
**0.255**, cells 1.29–1.31M. The 5 random 2×250×80 draws give 95.642 / 0.305. Both match IDS-77 / IDS-84 exactly.

**Bars (from the brief).**
- PASS = F1 > E on 3/3, FPR ≤ E + 0.02, split-half > +0.05, at ≤ E's cells.
- Draw SD ≈ 0.07, so anything under 0.1 pp is noise.

## How each read was obtained (no Python RAM)

- **A (abstain on absent):** the bank trains under QUAD_WEIGHTED (OI nudge, same rows and rate) and is read with
  `ids_coverage_aware=True`.
  - In sparse memory (every bank width here is > 12 bits), a never-written key then reads cell 0 = weight 0.
  - A written key reads its QUAD weight.
  - `probe.py` verified this: versus the plain QUAD read, only the misses change (66,768 reads, all WEAK_FALSE → 0;
    0 hits changed).
  - So abstain is exact, and in Rust.
- **C (contested = written by both classes):** read from Rust exports of the same genome with the same per-neuron
  sample:
  - `ids_suppress_negatives=True` gives cell TRUE iff an own-class row visited the address;
  - adding `flip_labels` gives the same for the other class;
  - `ids_vote_share=x` (orig and flipped) gives share > x.
  - Consistency checks gave 0 violations: production TRUE ⊆ own-visited; never TRUE in both θ=.5 exports;
    pure-own → TRUE and pure-other → FALSE.
  - No per-cell class counter is exposed, but none was needed: this is exact at the 1/100 share grid.
- **I1 specialists:** BINARY + `ids_suppress_negatives=True`, i.e. positive-only (TRUE iff seen by its own class; a miss
  reads 0).
- **Cut genomes:** E with neurons dropped is **retrained by Rust** as its own genome. Subsetting cells is not exact; see
  side finding 1.

## A: abstaining QUAD bank, A1 combine, post-GA, equal cells

`score_c = mean(kept E neurons) + Σ bank weights_c / n_c(kept)`

- Drop rules:
  - `rand`: seeded.
  - `impact`: lowest in-sample TRAIN discrimination P(TRUE|own) − P(TRUE|other); no VAL used.
- `add` = bank on top of intact E (more cells). `cut` = E cut alone, without the bank.

```
E genomes (3)                F1      dF1   wins  FPR    dFPR    Fuz  FuzS FzNT  r@.25  cells  bank   kept E (b/a)
E base                       95.681   0     -    0.256   0      62.0 63.0 64.0  89.86  1.30M   -     250/247
eq_rand   W128 k8            95.819 +0.138  3/3  0.378 +0.122   75.8 69.8 71.0  89.97  1.30M  0.10M  234/219
eq_rand   W128 k16           95.740 +0.059  3/3  0.343 +0.087   72.3 66.3 67.8  89.91  1.30M  0.20M  218/191
eq_rand   W128 k32           95.715 +0.034  1/3  0.410 +0.154   77.9 71.5 73.6  89.00  1.30M  0.40M  181/145
eq_rand   W160 k8            95.786 +0.105  3/3  0.407 +0.151   77.5 71.6 73.0  89.99  1.30M  0.12M  227/214
eq_rand   W160 k16           95.764 +0.083  3/3  0.348 +0.093   72.9 65.7 67.5  89.71  1.30M  0.25M  206/187
eq_rand   W160 k32           95.773 +0.093  3/3  0.444 +0.189   81.1 76.1 77.7  89.17  1.30M  0.50M  163/123
eq_rand   W256 k8            95.855 +0.174  3/3  0.373 +0.118   75.8 69.8 71.0  89.65  1.30M  0.19M  217/200
eq_rand   W256 k16           95.851 +0.170  3/3  0.378 +0.123   76.1 70.7 72.1  89.84  1.30M  0.39M  185/157
eq_rand   W256 k32           95.830 +0.149  3/3  0.360 +0.105   75.5 69.1 70.8  89.25  1.30M  0.77M  110/75
eq_impact W128 k8            95.838 +0.157  3/3  0.383 +0.127   76.6 71.5 72.1  89.98  1.30M  0.10M  233/226
eq_impact W128 k16           95.763 +0.082  3/3  0.349 +0.093   72.6 67.8 68.7  89.92  1.30M  0.20M  218/205
eq_impact W128 k32           95.739 +0.059  2/3  0.421 +0.165   78.7 73.3 74.6  89.43  1.30M  0.40M  180/166
eq_impact W160 k8            95.803 +0.123  3/3  0.386 +0.131   75.9 70.5 71.5  89.83  1.30M  0.12M  226/223
eq_impact W160 k16           95.789 +0.108  3/3  0.371 +0.116   74.9 69.3 70.2  89.88  1.30M  0.25M  204/201
eq_impact W160 k32           95.749 +0.068  3/3  0.394 +0.138   76.6 71.7 72.9  89.68  1.29M  0.50M  161/146
eq_impact W256 k8            95.847 +0.166  3/3  0.398 +0.142   77.6 72.9 73.3  89.64  1.29M  0.19M  217/211
eq_impact W256 k16           95.825 +0.144  3/3  0.372 +0.117   74.8 72.3 72.5  89.95  1.30M  0.39M  182/177
eq_impact W256 k32           95.778 +0.097  2/3  0.382 +0.126   75.6 71.4 72.3  89.77  1.30M  0.77M  106/95
cut_rand  (E cut alone)      -0.036 (W128k8) ... -0.239 (W256k32), FPR +/-0.02, 0-1/3 wins
add       W160 k32 (+bank)   95.817 +0.136  3/3  0.402 +0.147   78.2 72.7 74.0  89.75  1.80M
add       W256 k16 (+bank)   95.893 +0.213  3/3  0.383 +0.127   76.9 72.0 73.3  90.02  1.69M
split-half, tau only, eq_rand W160 k32 (the design's point):   +0.045   (57 % of splits > 0)
split-half, pick among the 18 equal-cell points:               +0.112   (77 % > 0; picks W256k16/W256k8 rand)
split-half, pick among the 9 add points (more cells):          +0.143   (85 % > 0)
```

```
random 2x250x80 draws (5)    F1      dF1   wins  FPR    dFPR    Fuz  FuzS FzNT  r@.25  cells
base                         95.642   0     -    0.305   0      66.0 68.3 69.2  89.34  1.32M
eq_rand   W160 k8            95.817 +0.175  5/5  0.406 +0.101   78.4 73.5 74.6  89.63  1.32M
eq_rand   W256 k8            95.838 +0.196  5/5  0.404 +0.099   78.5 74.9 75.8  89.70  1.32M
eq_impact W160 k8            95.833 +0.191  5/5  0.389 +0.084   77.0 73.3 74.3  89.69  1.32M
eq_rand   W160 k32           95.749 +0.107  5/5  0.430 +0.125   80.1 75.2 76.6  88.98  1.32M
split-half tau only eq_rand W160 k32: +0.081 (74 %); pick among 18 equal-cell points: +0.139 (86 %)
```
(Full grid in `summary_A.txt`.)

**Verdict A: NOT PASS. Direction: F1 up, FPR worse, no separation gain.**
- Every equal-cell point raises F1 (+0.03 to +0.17, mostly 3/3). The selection-corrected estimate is +0.11 on E.
- But FPR rises by +0.09 to +0.19 pp at every point (0.34–0.44 vs 0.256), far over the +0.02 bar.
- Recall at FPR ≤ 0.25 is flat: 89.0–90.0 vs 89.86.
- So the bank moves E along its operating curve and does not separate the classes. This is the same signature as asym θ
  (IDS-77 §2).
- The Fuzzers gain (+10–19 points) is bought with benign false alarms.
- Cutting E alone costs −0.03 to −0.31, so the bank gains about 0.15–0.3 over the cut, all at the higher FPR.

## C: conflict abstention on E's cells (equal cells, plus 1 flag bit per written cell)

```
E genomes (3)                F1      dF1   wins  FPR    dFPR    Fuz  FuzS FzNT  r@.25  contested reads (all / Fuzz-S attack cl / benign)
E base                       95.681   0     -    0.256   0      62.0 63.0 64.0  89.86
C   (both classes wrote)     95.622 -0.059  1/3  0.343 +0.087   69.3 73.0 73.4  88.67  9.8 % / 76.6 % / 8.0 %
C2  minority share > .10     95.572 -0.109  0/3  0.324 +0.068   66.5 65.6 66.9  89.31  2.2 % / 73.5 % / 1.1 %
C2  minority share > .25     95.060 -0.621  0/3  0.371 +0.115   65.3 62.9 63.1  87.19  1.5 % / 54.3 % / 0.8 %
split-half tau only: C -0.097, C2 .10 -0.177, C2 .25 -0.698; pick among the three: -0.032
diagnostic (NOT the prereg read), renormalised (denominator = non-abstaining neurons):
C_renorm                     95.670 -0.011  2/3  0.390 +0.134                      89 % ... split-half -0.023
C2 .25 renorm                95.758 +0.077  3/3  0.281 +0.026   65.3 66.6 67.6  89.80   split-half +0.081 (82 % > 0)
```

**Verdict C: NOT PASS. Direction: worse on F1 and FPR.**
- The design doc's diagnosis holds: 77 % of attack-cluster reads on the hard Fuzzers-S rows are contested.
- But under E's BINARY cells, abstain (0) equals FALSE. Turning contested TRUE cells off removes the attack evidence on
  exactly those rows, and benign rows lose their TRUE votes too. Recall at matched FPR drops.
- The only positive diagnostic is C2 .25 with renormalisation (an A2-style read): +0.077, 3/3, split-half +0.081, but
  FPR is +0.026, just over the bar. It is a different semantics (vote share over the non-abstaining neurons) and was not
  preregistered.

## I1: max100n base + positive-only 160b specialists

`score_c = mean(100 base neurons_c) + w · fired_c / 100`

- Paired baseline = full E.
- `first100` = E's first 100 per cluster; `rand100` = a seeded random 100 of E's neurons.

```
base = first100 (3 E)        F1      dF1   wins  FPR    dFPR    Fuz  FuzS FzNT  r@.25  cells
E full                       95.681   0     -    0.256   0      62.0 63.0 64.0  89.86  1.30M
base100 alone                95.487 -0.194  0/3  0.239 -0.016   58.7 59.0 60.1  88.85  0.53M
k2  best (w1)                95.517 -0.164  0/3  0.262 +0.006   61.0 62.1 63.0  89.05  0.55M
k8  best (w1)                95.562 -0.119  0/3  0.254 -0.001   61.1 61.6 62.9  89.22  0.62M
k32 best (w1)                95.680 -0.001  2/3  0.261 +0.006   63.1 64.1 65.4  89.69  0.89M
w >= 5 (any k)               -0.13 .. -0.68, FPR +0.03..+0.06
split-half (pick w): k2 -0.150, k8 -0.146, k32 -0.052; pick k and w: -0.074 (38 % > 0)
base = rand100: same picture; best k32 w1 -0.061 (1/3); split-half pick k,w -0.123
specialist firing (k32, per specialist): attack spec on Fuzz-S rows 69 %, on benign 1.6 %;
                                         BENIGN spec on Fuzz-S rows 59 %, on benign 98.7 %
```

**Verdict I1: NOT PASS. Direction: worse than E.**
- The specialists recover part of what dropping to 100 neurons loses. At k=32 that ties E (−0.001) with 0.41M fewer
  cells, but never beats it.
- Weight w > 1 hurts everywhere. k_spec = 2 is too few (−0.16), and even 32 only reaches parity.
- Why: a positive-only 160b benign specialist still fires on 59 % of the hard Fuzzers-S rows. Those rows sit on addresses
  benign traffic also wrote, even at 160 bits.

## I2: 50n × 160b instead of 250n × 80b

Random per-bit connections, 5 draws. Paired baseline = the same seed's 2×250×80 BINARY draw.

```
5 draws                      F1      dF1   wins  FPR    dFPR    Fuz  FuzS FzNT  r@.25  cells  addr/neuron  VAL miss (all / Fuzz-S)
250x80 BINARY (baseline)     95.642   0     -    0.305   0      66.0 68.3 69.2  89.34  1.32M  2640*
250x80 QUAD                  95.074 -0.568  0/5  0.477 +0.172   77.1 71.3 72.9  83.38  1.83M  3670        1.0 % / 14.5 %
50x160 BINARY                95.329 -0.313  0/5  0.297 -0.008   64.3 63.6 64.6  87.88  0.57M  5740*
50x160 QUAD                  95.237 -0.405  0/5  0.391 +0.086   73.5 66.0 68.2  80.74  0.78M  7760        2.5 % / 36.6 %
50x160 QUAD abstain          95.271 -0.371  0/5  0.388 +0.084   73.4 65.8 68.0  81.97  0.78M  7760
100x160 QUAD abstain         95.392 -0.250  0/5  0.385 +0.080   74.0 66.4 68.6  82.03  1.56M  7801
split-half tau only: 50x160 BINARY -0.289, QUAD -0.373, QUAD abstain -0.344, 100x160 abstain -0.221
(* BINARY vote stores fewer keys than distinct addresses; QUAD's count is the distinct addresses visited in the 25 %
   sample. E's own GA neurons: 2.6K stored keys each.)
```

**Verdict I2: NOT PASS. Direction: worse on every read, 0/5.**
- The generalisation question has an answer: a 160b neuron sees only about **2.1×** the distinct addresses of an 80b one
  (7.8K vs 3.7K per neuron at rate .25). That is thermometer redundancy, as suspected.
- On VAL it misses only 2.5 % of reads overall, but 37 % on Fuzzers-S rows.
- So 160b is not "near-unique". It is a modestly finer partition with 5× fewer voters, and the vote count matters more.

## Summary

```
arm                       best VAL dF1 (point)        honest (split-half)   FPR vs E      cells     wins   verdict
A  equal cells (QUAD abst) +0.174 (W256 k8 rand)      +0.112 (pick of 18)    +0.09..+0.19  = E       3/3    NOT PASS (FPR)
   design point W160 k32   +0.093                     +0.045                 +0.189        = E       3/3    NOT PASS
C  conflict abstention     -0.059 (C)                 -0.032                 +0.07..+0.12  = E (+flag) 0-1/3 NOT PASS (worse)
I1 100n + specialists      -0.001 (k32 w1)            -0.074                 +0.006        0.89M     2/3    NOT PASS (tie at best)
I2 50n x 160b              -0.250 (100x160 abst)      -0.221..-0.373         +0.08 (QUAD)  0.6-1.6M  0/5    NOT PASS (worse)
```

**No arm passes.** A is the only F1-positive lever at equal cells, but it is an FPR-for-F1 trade with recall at
matched FPR flat. Whether to queue it as a "Luiz decides" arm (3/3 F1, FPR worse) is the prereg-rule question;
experiment-design would have to judge whether the trade is worth a 35–50 h n=3.

## Where this contradicts the design doc

1. **"Measured FPR 0.249, flat" for 32×160b does not hold with QUAD cells.**
   - The TERNARY proxy counted only TRUE votes.
   - With real QUAD weights and abstention, the same bank (`add` W160 k32) gives +0.136 at FPR 0.402.
   - Every A point is FPR-worse.
2. **"A 160b neuron has almost never seen any given address, so it stays silent on most rows" is false on unswr cut E.**
   - VAL misses are 2.5 % of reads (37 % on Fuzzers-S).
   - A 160b neuron stores only ~7.8K addresses.
   - About half of bank reads are 0, but that is mostly written FALSE, not abstention. The bank behaves as wider ordinary
     voters.
3. **Option C's premise is confirmed but its remedy fails.**
   - 77 % of hard-row attack reads are contested.
   - Abstaining there removes the attack evidence along with the benign noise: −0.06 F1, +0.09 FPR.
4. **"Width gives the specificity"** is not borne out: positive-only 160b benign specialists fire on 59 % of the hard
   Fuzzers-S rows.
5. **"Abstention costs nothing"** is true for storage. But equal *cells* is not equal *bits*: QUAD stores 2-bit cells and
   E's BINARY 1-bit, so the equal-cell A points carry +9 % (W160 k8) to +59 % (W256 k32) more cell bits than E.

## Side findings (hand-off)

1. **Neuron sampling is not fully position-invariant on ABI 31** (`probe2.py`, E7591, BINARY vote .02, rate .25).
   - Retraining the same neurons in a different order (cluster 0 reversed) changes cells on 194/493 neurons.
   - Training a 100+100 subset changes cells on 87/200.
   - About 0.2 % of reads differ; the max is 1 %. Identical order is bit-exact.
   - IDS-50 says the sample key is identity-based. Something else (the wide-address hash or the batched trainer) still
     depends on position.
   - Effect size is small (draw-like), but GA neuron mutations/crossover change other neurons' cells.
   - → rust-code / QA (a `cargo test` permutation-invariance case).
2. The first A run was void: a second copy with non-deterministic bank seeds wrote into the same files. It was killed and
   quarantined in `void_A_run1/`, and A was rerun as a single process. All A numbers above are from the clean rerun.
