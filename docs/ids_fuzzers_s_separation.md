# IDS-85: unswr Fuzzers-S vs normal-S: what separates them, and why E doesn't learn it (30/11/2026)

**Scope.**
- VAL and TRAIN of unswr `random_3way` only. TEST was never scored: VAL is rebound to the report slot
  (`val_as_report`), so TEST never entered a Rust cache.
- No flows, DB writes, wheel or worker changes. Worker PID 51963 and flow 7641 were untouched.
- Everything ran at `nice 10` with `RAYON_NUM_THREADS=4` on the installed worker wheel (ABI 31).
- Every WNN training and every cell read is Rust (`IdsEvaluatorFactory` → `IDSCacheWrapper.export_neuron_outputs`).
  Python only aggregates exported cells.
- The one Python-side count (2c/2e) groups TRAIN rows by the tuple of a neuron's connected bits, taken from the
  production-encoded `X_train`. It is a data count (what an ideal per-address class counter would hold), not a RAM
  model. It was checked against Rust: at sample rate 1.0 the count rule `0.98·own − 0.02·other > 0` reproduces
  Rust's BINARY vote cells with **0 mismatches over 119,296 reads**.
- RF models are sklearn comparators.
- Raw outputs and scripts: `logs/ids/ids_fuzzers_s/` (git-ignored): `part1.py`, `part2.py`, `part2f.py`, `part3.py`,
  `part4.py`, `p1d.py`, `sbytes_shape.py`.

**Stratum S** = `sttl==254 & ct_state_ttl==1`.
- TRAIN: 6,930 Fuzzers / 8,905 normal / 9,823 other attacks. The other attacks are Exploits 4,352, Recon 3,350,
  Generic 827, DoS 733, …
- VAL: 863 / 1,072 / 1,162.
- E = GA `best_f1` final genomes of flows 7591–7593. VAL F1 (`margin_val_cal` rule) 95.761 / 95.552 / 95.729, FPR ≈
  0.255.
- "in-S FPR" = the share of normal-S rows flagged. At E's tau it is 24.5–25.7 %, so the in-S operating point is
  FPR ≈ 25 %.

## Part 1: which features separate them

### 1a. Univariate, inside S (TRAIN), `p1a_univariate.csv`

| feature | AUC F-vs-N raw | AUC F-vs-N cut-E | MI/H cut-E F-vs-N | AUC F-vs-O raw |
|---|---|---|---|---|
| dmeansz | 0.593 | 0.593 | 0.088 | 0.592 |
| sbytes | 0.568 | 0.567 | 0.171 | 0.515 |
| Spkts | 0.565 | 0.565 | 0.063 | 0.619 |
| smeansz | 0.561 | 0.560 | 0.119 | 0.531 |
| ct_src_dport_ltm | 0.552 | 0.552 | 0.010 | 0.641 |
| tcprtt | 0.537 | 0.538 | 0.006 | 0.673 |
| ct_srv_dst | 0.504 | 0.504 | 0.007 | **0.873** |
| sttl / ct_state_ttl / dttl / proto / state / swin | 0.500 | 0.500 | 0.000 | 0.500 |

- **No feature separates Fuzzers-S from normal-S by a threshold.** The best AUC is 0.59.
- The MI is real but non-monotone. sbytes (MI/H 0.17 on cut-E buckets) and smeansz (0.12) carry it through many
  intervals, not one cut.
- The fine-binned raw MI column of `p1a` is inflated by high-cardinality noise: `stcpb` (a random TCP sequence number)
  scores 0.108. Read it only relative to that floor.
- Inside S, TTL, proto, state and swin are constant: 116 of the 1,104 bits (all 14 TTL bits) carry zero information.
- **Fuzzers vs other attacks inside S is easy.** An S-only RF reaches AUC 99.3 (raw) / 99.2 (cut-E), led by
  ct_srv_dst. The whole S problem is **Fuzzers vs normal**.

### 1b. An RF trained only on S (Fuzzers vs normal), scored on VAL-S

| model (3 seeds, 200 trees) | AUC-S | Fuzz-S rec @ in-S FPR 10 % | @ 25 % |
|---|---|---|---|
| RF raw top-20 | 80.3 | 51.0 | **72.3** |
| RF cut-E buckets (same 20 features, E's bits) | 78.8 | 46.8 | 68.4 |
| RF raw, all 41 non-identifier features | 82.9 | 56.2 | 75.1 |
| **E (WNN, 7591–7593)** | **71.7–73.4** | 37.9–41.9 | 60.3–64.2 (at its own tau: 61.3–64.2 @ 24.5–25.7 %) |

**Decision-path structure** (RF raw, VAL Fuzzers-S rows × 200 trees):
- Leaf depth: mean 16.4 (p90 24).
- **Distinct features per path: median 9** (p10 7, p90 12). cut-E: median 10.

**Depth ladder** (RF with `max_depth` d; the mean distinct features per path ≈ d up to 8):

| max_depth | 1 | 2 | 3 | 4 | 6 | 8 | 10 | 12 | 16 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|
| AUC-S raw | 65.7 | 69.8 | 71.9 | 73.3 | 76.0 | 77.8 | 79.1 | 80.2 | 80.9 | 80.3 |
| rec@25 raw | 45.3 | 53.5 | 59.2 | 61.3 | 64.3 | 65.7 | 69.1 | 71.9 | 73.6 | 72.3 |
| rec@25 cut-E | 45.2 | 53.3 | 59.4 | 61.6 | 64.5 | 66.6 | 69.3 | 71.6 | 72.7 | 68.4 |

- A depth-4 RF (≤ 4 features per path) already equals E's in-S AUC (73.3 vs 71.7–73.4).
- Reaching RF raw's 80 needs depth ≥ 12, i.e. ~8 distinct features per path.
- **The separation is a deep conjunction, not a threshold.**

### 1c. Smallest feature set (greedy forward; selection by 5-fold CV on TRAIN-S, then VAL)

| k | raw top-20 set | VAL rec@25 | share of full | cut-E set | VAL rec@25 | share of full |
|---|---|---|---|---|---|---|
| 1 | sbytes | 62.1 | 0.86 | sbytes | 59.2 | 0.87 |
| 2 | + Spkts | 61.6 | 0.85 | + ct_srv_dst | 63.3 | 0.93 |
| 3 | + ct_srv_dst | **66.4** | **0.92** | + smeansz | **65.2** | **0.95** |
| 4 | + ct_src_dport_ltm | 65.6 | 0.91 | + service | 67.6 | 0.99 |
| 6 | + service, smeansz | 67.7 | 0.94 | | | |

- **About 90 % of the full S-RF recall at matched in-S FPR takes 3 features:**
  - raw: {sbytes, Spkts, ct_srv_dst};
  - cut-E: {sbytes, ct_srv_dst, smeansz}.
- But even sbytes alone needs an **interval lookup**: an RF on sbytes alone gets 62 %, a single depth-1 cut 24 %.
- So the "conjunction" is about 3 features, each read at fine, multi-interval resolution.

### 1d. Which cut-E bits carry it (`p1d_bits_*.csv`, bucket-RF split gain on TRAIN-S; bit j of a feature = value ≥ thr[j])

| feature | share of split gain | bits holding 80 % of the feature's gain | threshold range | top bits (index: threshold) |
|---|---|---|---|---|
| sbytes (bits 376–754) | 0.50–0.69 | 109–113 of 379 | 495 … ~136k B; densest 533–2,543 | 477: 755, 478: 757, 476: 749.5, 451: 537, 449: 533, 497: 987, 594: 2515, 597: 2543, 571: 2047 |
| smeansz (858–1009) | 0.37 (cut-E set) | 59 of 152 | 48.5 … 1,211.5 | **890: 75.5**, 952: 203.5, 879: 60.5, 876: 57.5, 872: 53.5 |
| Spkts (1010–1063) | 0.19 (raw set) | 6 of 54 | 10.5 … 20.5 | **1016: 10.5**, **1017: 12.5**, 1020: 19.5 |
| ct_srv_dst (38–61) | 0.11–0.14 | 7 of 24 | 1.5 … 9.5 | 40: 3.5, 39: 2.5, 42: 6.5, 41: 5.5, 38: 1.5, 43: 7.5 |
| dmeansz (106–259), single-bit MI | — | bits 118–134 | 57.5 … 85.5 | **121–125: 67.5–72.5** (P(bit\|Fuzz-S) 0.25 vs normal-S 0.04, the best single bits, MI/H 0.069) |

**Shape** (`sbytes_shape.log`, TRAIN-S buckets with ≥ 20 rows):
- sbytes:
  - 124 occupied buckets **alternate 56 times** between Fuzzers-heavy and normal-heavy.
  - 12 % of rows sit in buckets ≥ 80 % pure.
  - All 379 cuts give an in-sample AUC of 76.0.
  - A random 80-bit neuron sees ~27 of those cuts and gets 64.3.
- smeansz: 47 runs over 90 buckets. All cuts 71.9, a random neuron's ~11 cuts 60.3.
- Spkts (4 cuts per neuron): 63.2 → 51.5.
- ct_srv_dst (2 cuts per neuron): 54.8 → 50.6.

So the separating bits are **comb-shaped bands** of sbytes and smeansz (specific payload sizes), plus Spkts
10.5/12.5 and ct_srv_dst ≤ 9.5. The cut-E encoding **does** contain them: an RF on the same buckets gets 78.8 AUC.

## Part 2: why the WNN does not learn them

### 2a. Connectivity: E is a random draw, and coverage is not the problem (`p2a_coverage`, `p2a_conj.csv`)

| per cluster (mean of 3) | E attack | E benign | random 2×250×80 (5 draws) |
|---|---|---|---|
| connections on single-bit separating bits (MI/H ≥ .01, 99 bits) | 9.1–9.4 % | same | 8.7–9.2 % |
| neurons with ≥ 1 separating bit | 100 % | 100 % | 99.6–100 % |
| neurons with ≥ 1 sep bit of each of {sbytes, ct_srv_dst, smeansz} (cut-E conjunction) | 46.4 % | 46.5 % | 39.0 % |
| … of each of {sbytes, Spkts, ct_srv_dst} (raw conjunction) | 14.8 % | 18.7 % | 13.4 % |
| connections on TTL bits (14 / 1,104 = 1.27 %) | 1.29–1.52 % | | 1.21–1.30 % |
| neurons with ≥ 1 TTL bit | 70–74 % | 59–80 % | 59–68 % |
| bits constant inside S (no information there) | 8.2–9.1 of 80 | | 8.0–8.7 of 80 |

- E's GA moved coverage slightly **toward** the conjunction (+7 pp over random).
- Hundreds of neurons per genome connect to the whole cut-E conjunction.
- TTL is over-represented by only ~0.2 bit per neuron, so ~71 of 80 bits stay informative inside S.
- **Coverage is not the cause.**

**Duplication (side finding).** E's GA genomes are heavily cloned:
- 7591: 98 distinct of 250 / 243 per cluster (max 7 copies).
- 7592: 124 / 184.
- 7593: 118 / 127.
- But de-duplicating does not move in-S AUC (73.4 → 72.9, 71.7 → 72.5, 72.6 → 72.9; `part3.jsonl`). It is a
  reweighting, not the cause.

### 2b. Per-neuron discrimination on S (Rust per-row cells, VAL; `p2b_disc`)

d = P(cell TRUE | own-class-S) − P(TRUE | other-S). Attack neurons own Fuzzers-S; benign neurons own normal-S.

| genome | AUC-S (margin) | attack: d p10/p50/p90 | attack d ≥ .10 | attack fire ≥ 80 % on both | benign d ≥ .10 | benign fire ≥ 80 % on both | mean TRUE attack (F / N) | mean TRUE benign (F / N) |
|---|---|---|---|---|---|---|---|---|
| 7591 | 73.4 | −.048 / −.023 / −.002 | **0 %** | **91 %** | 64 % | 55 % | .88 / .91 | .81 / .92 |
| 7592 | 71.7 | −.047 / −.024 / −.003 | **0 %** | 94 % | 73 % | 57 % | .89 / .91 | .80 / .92 |
| 7593 | 72.6 | −.050 / −.018 / .001 | **0 %** | 94 % | 63 % | 63 % | .88 / .91 | .81 / .92 |

- **The attack cluster carries no S information at all.** Its neurons fire slightly *more* on normal-S than on
  Fuzzers-S. All of E's in-S separation comes from the benign cluster turning off on some Fuzzers addresses.
- TRAIN in-sample reads agree: d correlates with VAL at 0.97, and attack d ≥ .10 is 0 %.

**Dilution, measured.**
- Separation (mean margin Fuzzers-S − normal-S) is 0.091 (7591). 0.085 of it comes from the d ≥ .10 neurons; the
  other ~334 neurons contribute 0.006.
- The non-discriminating neurons do not outvote anything, since they cancel in the margin. They only add variance.
- See 2f: removing them makes it worse.

### 2c / 2e. Address collisions and the write rule (TRAIN per-address counts at VAL-S rows; `p2c_addr_*.csv`, `p2c_summary.txt`)

Mean over each genome's ~500 neurons (3 genomes agree to ±0.01):

| per neuron, at the address a VAL row lands on | Fuzzers-S rows | normal-S rows |
|---|---|---|
| address never seen in TRAIN | 2.5–3.2 % | 1.3–1.7 % |
| address **contested** (attack share in (.02, .98) → θ .02 makes both clusters TRUE) | **87–89 %** | **94–96 %** |
| address attack-majority (> .5) | 63 % | 38 % |
| address Fuzzers-majority among F+N (> .5) | 47 % | 18 % |
| TRAIN-S rows per S address | 12.3–13.2 | |
| S addresses per neuron | 2,080–2,280 | |
| **one neuron with an ideal per-address counter: AUC-S** | **median 71.3** (p10 69.0, p90 73.4, max 75.4) | |

- **The separating information IS in each address**: P(Fuzzers | address) alone gives AUC ≈ 71.
- It is **swamped by the write rule**: at θ .02 a cell is TRUE when the own-class share exceeds 2 %. Inside S
  (65 % attack rows, 35 % normal) 87–96 % of addresses are contested, so both clusters read TRUE.
- So it is collision **plus** saturation, not absence. Only 3 % of reads are novel, and the bits are present
  (2a).
- But the information is also **redundant across neurons**:
  - one neuron with an ideal counter (71.3) is about as good as the whole 500-neuron E vote (72.6);
  - E is only ~1 point better than its median neuron.
  - Every neuron's 80 bits include ~27 sbytes and ~11 smeansz cuts, so they all compute a coarse version of the
    same sbytes / smeansz lookup, with correlated errors.

**Write-rule variants, measured in Rust (same genomes; `p2b_disc` variants):**

| variant (7591 / 7592 / 7593) | AUC-S | attack d ≥ .10 | benign d ≥ .10 | separation |
|---|---|---|---|---|
| production θ .02, rate .25 | 73.4 / 71.7 / 72.6 | 0 % | 63–73 % | 0.09 |
| majority θ .5, rate .25 | 72.9 / 73.1 / 72.7 | 96–98 % | 100 % | 0.44 |
| θ .02, rate 1.0 | 70.2 / 69.0 / 70.8 | 0 % | 9–18 % | 0.07 |
| majority θ .5, rate 1.0 | 73.8 / 73.9 / 73.7 | 100 % | 100 % | 0.52 |

- Majority vote makes every neuron discriminate (d ≈ .2–.3) and multiplies the separation by 5×.
- **The in-S AUC does not move** (72.7–73.9). Margin noise grows with it: SD 0.14 → 0.59.
- Sample rate .25 helps θ .02 (+2–3 AUC over rate 1.0), because sampling de-saturates the benign cluster.
- **The write rule is not the binding cause.** The ceiling is what the 80-bit addresses can express: about 73–74
  in-S AUC, versus 78.8 for an RF on the same bits.

### 2d. Is the GA blind to S? No: S is where the errors are (`part2f.jsonl`)

| at E's VAL tau | 7591 | 7592 | 7593 |
|---|---|---|---|
| FN total / in S / Fuzzers-S | 582 / 342 / 309 | 622 / 376 / 334 | 587 / 356 / 315 |
| FP total / in S | 387 / 263 | 392 / 273 | 389 / 276 |
| rows within one neuron vote (1/n_c) of tau: all / in S | 530 / 235 | 544 / 271 | 606 / 292 |

- S is 2 % of rows, but it holds **~59 % of E's misses and ~69 % of its false alarms**, and ~45 % of the rows a
  single neuron can flip.
- The 5-fold CV fitness therefore sees S strongly. The GA is not blind to it; it simply has no neuron move that
  improves it (2c: every 80-bit address tops out near AUC 71).
- TTL bits are over-represented by only ~0.2 bit per neuron (2a). Neurons with a TTL bit have the same per-address
  AUC as those without (71.2 vs 71.4). TTL dilution is not a measurable cause.

### 2f. DIAGNOSTIC ORACLE (not a lever): vote only the S-discriminating neurons

Selection is on TRAIN-S in-sample reads (no VAL), or on VAL half A scored on half B (20 splits). Global r@.25 uses
a separate S threshold (non-S rows keep E's margin).

| 7591 / 7592 / 7593 | n neurons (att / ben) | AUC-S | Fuzz-S rec @ in-S FPR 25 % | global r@.25 (2-thr) |
|---|---|---|---|---|
| E, all neurons | 243–249 / 250 | 73.4 / 71.7 / 72.6 | 64.2 / 60.3 / 62.8 | 90.12 / 89.41 / 90.06 (2-thr: 90.29 / 89.53 / 90.16) |
| oracle, TRAIN d ≥ .10 | **0** / 212 / 224 / 210 | 68.5 / 68.6 / 68.3 | 53.7 / 53.2 / 51.4 | 88.42 / 88.27 / 88.14 |
| oracle, TRAIN d ≥ .20 | 0 / 6 / 14 / 3 | 64.0 / 67.4 / 64.8 | 43.5 / 50.5 / 30.1 | 85.1 / 87.6 / 86.5 |
| oracle, VAL d ≥ .10 (in-sample) | 0 / 159–183 | 68.8–68.9 | 52.8–53.7 | 88.2–88.5 |
| split-half (VAL A → B) | | 68.9 vs 73.3 / 68.3 vs 71.2 / 68.5 vs 72.8 | 54.5 vs 63.6 / 52.4 vs 59.2 / 51.7 vs 62.0 | |

- **Restricting the vote to the discriminating neurons loses 3–5 AUC and ~10 recall points.** The bound is
  E itself: the existing neurons contain no better sub-vote.
- The "non-discriminating" attack neurons are useful. They are correlated with the benign neurons' noise and
  cancel it in the margin.
- A separate S threshold alone is worth only +0.1 r@.25.

### 2g. Does gating training to S help? (TTL-gated / two-level, `part3.jsonl`)

| model, in-S on VAL | AUC-S | Fuzz-S rec @ 25 % |
|---|---|---|
| random 2×250×80, full TRAIN (5 draws) | 72.7–74.6 | 58.4–61.3 |
| E genomes, full TRAIN | 71.7–73.4 | 60.3–64.2 |
| random 2×250×80, **TRAIN-S only** (θ .02 / maj / maj r1.0) | 73.8–74.7 / 72.8–72.9 / 73.7–73.8 | 59.4–61.3 / 55.0–57.4 / 57.5–58.5 |
| E genomes, TRAIN-S only | 71.9–73.3 / 72.9–73.0 / 73.8–73.9 | 61.4–61.5 / 57.2–57.6 / 57.6–58.1 |

- Training only on S does not raise the ceiling: in-S AUC stays 72–75.
- **Hybrid** (E outside S, S-only WNN inside S, both thresholds picked on VAL half A, F1 on half B):
  - dF1 θ .02: −0.12 / +0.10 / −0.05;
  - majority: −0.27 / −0.06 / −0.26;
  - FPR rises to 0.25–0.43.
- **A two-level structure with the same 80-bit random neurons is not a lever.**

### 2h. Connectivity gate: TTL-anchored S-neurons (`part4.py`, `part4_summary.txt`, VAL)

This is ordinary 80-bit BINARY neurons with production write rule, equal neuron count and equal width. There are no
mixed widths and no new semantics.
- In each E genome, k random neurons per cluster are replaced by neurons drawn from a bit pool.
- `sep` pool: the 205 S-separating bits of 1d, chosen on TRAIN-S only.
- `sep_ttl` pool: the same 205 bits + the 14 TTL bits, with every new neuron forced to hold ≥ 2 TTL bits, so its
  addresses for S rows are not shared with non-S traffic.
- 2 draws per (genome, k). Base = E (VAL F1 95.681, FPR 0.255).

| arm | VAL F1 | dF1 | wins | dF1 per genome (7591 / 7592 / 7593) | FPR | max FPR | Fuzz-S rec | AUC-S | r@.25 (Δ) |
|---|---|---|---|---|---|---|---|---|---|
| E base | 95.681 | 0 | — | — | 0.255 | 0.257 | 63.0 | 72.6 | 89.86 |
| sep k16 | 95.634 | −0.047 | 0/6 | −.040 / −.011 / −.089 | 0.254 | 0.273 | 62.7 | 72.6 | −0.19 |
| sep k32 | 95.616 | −0.065 | 0/6 | −.057 / −.081 / −.056 | 0.252 | 0.266 | 62.3 | 72.4 | −0.21 |
| sep k64 | 95.462 | −0.219 | 0/6 | −.220 / −.163 / −.274 | 0.243 | 0.260 | 60.3 | 71.6 | −0.77 |
| **sep_ttl k16** | 95.739 | +0.058 | 5/6 | +.035 / +.111 / +.028 | 0.263 | 0.280 | 64.7 | 73.1 | +0.17 |
| **sep_ttl k32** | 95.748 | +0.067 | 5/6 | +.049 / +.109 / +.043 | 0.264 | 0.280 | 64.5 | 73.4 | +0.21 |
| **sep_ttl k64** | **95.793** | **+0.112** | **6/6** | +.009 / +.162 / +.167 | **0.253** | 0.272 | 64.3 | 74.0 | **+0.35** |

**Split-half** (choose the arm, draw and tau on VAL half A, score half B, 20 splits):
- pick among all 12 variants: **+0.086 / +0.120 / +0.156** (85 / 100 / 100 % of splits > 0);
- sep_ttl k64 alone: −0.029 / +0.146 / +0.156;
- sep_ttl k32 alone: +0.128 / +0.140 / +0.023.

Reading:
- **The TTL anchor is the whole effect.**
  - The same separating bits without TTL bits lose (0/18). Their sbytes/smeansz addresses are shared with non-S
    traffic, which is presumably also why the earlier `focused8/focused4` gates (IDS-84 §4) failed.
  - With ≥ 2 TTL bits they win 16/18, at FPR at or below E's.
- This is the first S-targeted lever that moves recall at matched FPR (r@.25 +0.35; asym-θ and the abstaining
  bank left it flat).
- The size is still small: +0.11 is ~1.5× the draw SD of ~0.07. 7591 gains only +0.01 at k64. The pool is
  TRAIN-chosen, but k was picked from 3 values on VAL.
- **It does not reach RF raw.** On VAL: 95.79 vs RF raw 96.23. The lever closes about 0.11 of the 0.55 pp gap.

## Conclusions

### Separating features (inside S, Fuzzers vs normal)

- **sbytes**: comb bands 533–2,543 B. Key bits 449: 533, 451: 537, 476–478: 749.5–757, 497: 987, 571: 2,047,
  594: 2,515, 597: 2,543. There are 56 alternating runs, and ~110 of 379 cut-E bits carry 80 % of its gain.
- **smeansz**: 48.5–1,211.5, key bit 890: 75.5, then 952: 203.5 and 872–879: 53.5–60.5.
- **Spkts**: 1016: 10.5 and 1017: 12.5.
- **ct_srv_dst** ≤ 9.5: bits 38–43, cuts 1.5–7.5.
- **dmeansz** 67.5–72.5: bits 121–125, the best single bits (P 0.25 vs 0.04).
- Every TTL / proto / state bit is constant inside S.
- **Conjunction size:**
  - ~90 % of the S-RF's recall at matched FPR takes **3 features** (raw {sbytes, Spkts, ct_srv_dst}; cut-E
    {sbytes, ct_srv_dst, smeansz}), each read at fine multi-interval resolution.
  - The full separation uses ~9 distinct features per decision path (depth ≥ 12).
  - No single threshold works: the best single-feature AUC is 0.59.
  - Fuzzers vs other attacks inside S is trivial (AUC 99.3, ct_srv_dst).
- The cut-E bits already contain the separation: RF on buckets reaches AUC-S 78.8 / rec@25 68.4, against E's
  72.6 / 62.4.

### Ranked causes

1. **The 80-bit thermometer address is a coarse, redundant view of a comb-shaped signal (the ceiling).**
   - A random neuron sees ~27 of sbytes' 379 cuts and ~11 of smeansz's 152, so it merges the alternating bands
     (in-sample AUC 76.0 → 64.3 for sbytes).
   - Every neuron computes nearly the same coarse lookup: one neuron with an ideal per-address counter gets AUC-S
     71.3 (median), and the 500-neuron vote gets 72.6.
   - This holds under every write rule (72.7–73.9), under S-only training (72–75) and for random draws (72.7–74.6).
     The RF on the same bits gets 78.8.
   - The deficit is −6 AUC and −6 to −10 recall points at matched in-S FPR.
2. **The θ .02 vote saturates the attack cluster inside S.**
   - 87–96 % of the S addresses a row lands on are contested; 0 % of attack neurons discriminate, and 91–94 % fire
     on ≥ 80 % of both classes.
   - All of E's S separation rides on the benign cluster.
   - Real but **not binding**: majority vote makes every neuron discriminate (d ≈ .25, 5× separation) and leaves
     AUC-S unchanged (±1). It only shapes the operating point, which is why the asym-θ and abstain gates traded FPR
     for F1.
3. **S rows share addresses with non-S traffic unless a neuron holds TTL bits.**
   - S-focused neurons without TTL anchors lose −0.05 to −0.22 F1 (0/18).
   - With ≥ 2 TTL bits they gain +0.06 to +0.11 (16/18).
   - Separately, E's GA does **not** over-weight TTL (+0.2 bit per neuron over random). TTL dilution is not a cause.

**Ruled out, each with a number:**
- Connectivity coverage: 46 % of E's neurons hold a separating bit of each of the 3 cut-E features, vs 39 % for
  random draws.
- GA blindness: S holds ~59 % of E's FN and ~69 % of its FP, and ~45 % of the rows one neuron can flip.
- Duplicated neurons: de-duplication moves AUC-S by −0.5 to +0.8.
- Novelty: 2.5–3.2 % of reads are unseen addresses.
- Dilution by non-discriminating neurons: the oracle sub-vote loses 3–5 AUC-S and ~10 recall points.
- Encoding resolution of cut-E as such: an RF on the buckets gets 78.8.

### Lever

- **The evidence points to connectivity that conditions on S: TTL-anchored S-specialist neurons.**
  - These are ordinary neurons whose bits come from the S-separating pool (1d, TRAIN-chosen) plus ≥ 2 TTL bits.
  - This is a connectivity prior, **not a new neuron semantics**. It also does not need the mixed-width fix.
  - Measured (offline, VAL): k64 replacement +0.112 F1 (6/6), FPR 0.253 (max 0.272 ≤ 0.288), r@.25 +0.35;
    split-half +0.09 to +0.16.
- **It cannot beat RF raw on F1** (VAL 95.79 vs 96.23).
  - Even reaching the S-only RF's in-S recall (72 vs ~63 at in-S FPR 25 %, i.e. +~70 TP) would add only about
    +0.27 pp macro F1. That is about half of the RF gap.
  - The rest of the gap is outside S (non-S Fuzzers and FP).
  - So it is an FPR-safe partial lever, not a path past RF raw.
- **Not levers:**
  - A GA fitness that "sees S": the CV fitness already sees it, because S dominates the errors.
  - A two-level, S-only WNN built from the same random neurons: the hybrid gives −0.27 to +0.10.
  - Write-rule changes: the ceiling holds and FPR rises.
  - Finer cut-E cuts: the cuts already contain the separation. The binding factor is how many of them a single
    80-bit neuron sees.
- **If pursued:**
  - It is a GA connectivity-prior param: an S-pool + TTL-anchor mutation/immigrant draw. That needs code, a
    `KNOWN_PARAMS` entry and a worker swap, so it is a design discussion with Luiz.
  - experiment-design should judge whether +0.11 on 3 genomes × 2 draws (≈ 1.5 draw SD; k chosen from 3 on VAL)
    justifies a 35–50 h n=3 GA arm against E under the prereg rule.
  - The post-hoc replacement measured here is not a GA result.
