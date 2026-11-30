# unswr: where config E loses to RF raw, and what could close it (30/11/2026)

Written 30/11/2026 by ids-security for Luiz ("UNSW-random is not settled — dig deeper on E"). Investigation only:
no flow created, paused or touched, no DB write, no code change under `src/`. Every probe ran offline at `nice -n 15`,
4 Rust threads, through the worker's construction path (`IdsEvaluatorFactory` → `IDSCacheWrapper`, installed wheel
**ABI 31**). Builds on `docs/ids77_unswr_gap.md` (IDS-77, 23/11) and does not repeat its gates.

**Partitions.** All diagnosis is on **VAL** (the report slot is rebound to VAL, `val_as_report`) and TRAIN. No probe
read TEST. The only TEST numbers below are stored `test_summaries` cells and measured comparator rows, labelled TEST.
VAL F1 = macro F1 at the F1-optimal VAL threshold (the `margin_val_cal` rule); "dF1" = paired difference on the same
genome/draw. Scripts and raw records: `logs/ids/ids_e_gap/`.

## 0. Starting point (TEST, stored; context only)

```
E (7591-7593, GA best_f1 · margin_val_cal)  F1 95.37 | 95.47 | 95.26  mean 95.365   FPR mean 0.268
RF raw top-20 (legacy list)                 F1 95.81  FPR 0.288      XGB raw 95.60 / 0.427
RF raw top-20, IDS-53 train_only list       F1 96.16  FPR 0.28       (docs/ids53_leak_size.md)
```
On VAL the same models read: E GA 95.681 / FPR 0.255; RF raw 96.229 / 0.277; RF on E's own 1104 bits 96.092 (IDS-77).

## 1. Error anatomy on VAL (`data_probe.py`)

### 1a. Not the same hard rows

Per seed, E GA genome vs RF raw (same seed number), attack rows (FN) and benign rows (FP):

```
pair            FN both  FN E-only  FN RF-only |  FP both  FP E-only  FP RF-only
7591 / rf20421    338      244          79     |   248       139        228
7592 / rf20422    371      251          77     |   232       160        191
7593 / rf20423    375      212         103     |   228       161        153
mean              361      236          86     |   236       153        191
```
- **E-only misses are 86 % Fuzzers** (218 / 209 / 178 per seed). RF-only misses are 62-83 Fuzzers.
- Consensus: 417 attack rows are missed by all 3 E genomes, 386 by all 3 RF seeds, 266 by both families. 98 rows are
  missed by every E genome and caught by every RF seed; only 25 the other way.
- The two learners err on substantially different rows (FP overlap ~60 %). That says an E+RF ensemble would beat
  both, but that is not a WNN result and is not proposed.

### 1b. Exact duplicates explain little of the gap

10.9 % of VAL rows have an exact raw top-20 twin in TRAIN (34.4 % of attack rows, 23.0 % of Fuzzers). RF (depth
unlimited) memorises twins; E does not. Split by the TRAIN twin's attack share:

```
VAL rows                                n      E recall/FP   RF recall/FP
attack, twins all-attack (share = 1)   1947    99.1 %        100.0 %
attack, mixed twins (0.5 <= s < 1)       69     8.2 %         83.6 %
attack, twins mostly benign (s < 0.5)    60     7.2 %          0.0 %
attack, no twin                        3959    88.4 %         90.5 %
benign, twins all-benign             14991     5.3 FP          0.0 FP
benign, twins with any attack          134    11.3 FP         63.0 FP
benign, no twin                     137266   372.7 FP        363.7 FP
```
- On twin rows RF gains about 17 TP on pure twins and 52 TP on mixed twins, but pays 52 FP on the mixed benign twins.
  **Net, twins are worth about 20 errors of the ~112-error VAL gap (≈ 0.08 pp F1).**
- **About 85 % of the gap is on rows with no TRAIN twin**: −84 TP (88.4 vs 90.5 % recall) and +9 FP. That is
  generalisation, not memorisation. Fuzzers no-twin recall is 64.0 % (E) vs 70.5 % (RF).

## 2. Readout and write-rule gates (VAL, `gate_graded.py`, `gate_rate.py`)

Same genome trained at several vote shares θ (the **whole** genome at every θ — unlike IDS-77 G4, which split the
neurons across θ), per-row cluster scores exported, readouts recombined. Genomes: 5 random 2×250×80 per-bit draws
(IDS-77 seeds 1000-1004) and the 3 E GA winners. Baseline (θ .02, rate .25) reproduces IDS-77 exactly
(random 95.642, E 95.681).

```
readout                          random (5 draws)                    E GA genomes (3)
                                 F1      dF1   wins  FPR    r@.25    F1      dF1   wins  FPR    r@.25
prod (theta .02, rate .25)       95.642  0      -    0.305  89.34    95.681  0      -    0.255  89.86
graded share, 8 cuts per side    95.504 -0.138  0/5  0.480  87.52    95.600 -0.080  0/3  0.460  88.46
4-level cell (cuts .02/.1/.5)    95.483 -0.159  0/5  0.454  87.57    95.561 -0.120  0/3  0.439  88.25
sample rate 0.10                 95.535 -0.107  1/5  0.349  88.55    95.661 -0.020  1/3  0.356  89.31
sample rate 0.15                 95.573 -0.069  1/5  0.334  88.92    95.654 -0.027  1/3  0.309  89.69
sample rate 0.50                 95.604 -0.038  1/5  0.290  89.18    95.580 -0.100  0/3  0.230  89.41
sample rate 1.00                 95.482 -0.160  0/5  0.262  88.78    95.408 -0.273  0/3  0.189  87.98
asym theta_att .20 / theta_ben .02  95.735 +0.093  5/5  0.406  89.17    95.839 +0.158  3/3  0.332  89.77
asym theta_att .10 / theta_ben .02  95.639 -0.003  3/5  0.285  89.24    95.715 +0.034  2/3  0.343  89.82
asym theta_att .30 / theta_ben .02  95.556 -0.086  -    0.407  88.88    95.671 -0.010  -    0.322  89.59
```
(r@.25 = recall at FPR ≤ 0.25 %.)

- **A graded per-address share does not help, now measured cleanly** (all neurons at every cut). It catches Fuzzers
  (80 %) but pays FPR 0.46-0.48. IDS-77 G4's verdict stands without its neuron-split confound.
- **Sample rate 0.25 is the optimum.** Higher rates lose (1.0: −0.27 on E), lower rates lose too.
- **Asymmetric vote share is the only positive readout, and it is fragile.**
  - θ_attack .20 is a spike (.10 → +0.03, .20 → +0.16, .30 → −0.01 on E). It buys F1 by moving to FPR 0.33.
    Recall at FPR ≤ 0.25 does not improve (89.77 vs 89.86).
  - It fills the "hole" in E's operating curve between FPR 0.26 and 0.40 that IDS-77 §1a found; it does not separate
    the classes better.
  - **Selection check (split-half):** choosing θ_att, θ_ben and τ on a random half of VAL and scoring the other half
    (20 splits × 8 genomes) gives **+0.072 on E, +0.007 on random draws** (104/160 positive). Most of the +0.16 is
    best-of-64 selection on VAL.
- **No readout moves recall at matched FPR** (89.3-89.9 everywhere). The separability is fixed by what the neurons
  address, not by how their cells are read.

## 3. Wide "lookup" neurons (VAL, `gate_wide.py`, `gate_wide_abstain.py`, `wide_footprint.py`)

Hypothesis from §1b: a few very wide neurons act as an exact/near-duplicate memory. Each E GA genome plus k wide
neurons per cluster.

**As ordinary BINARY neurons in the genome: catastrophic (−0.5 to −17 pp).** That is a scoring defect, see §5, not a
property of wide neurons.

**As a separate group that ABSTAINS on an unseen address** (trained alone under TERNARY so a miss reads EMPTY; their
TRUE votes added to E's margin with one ordinary neuron's weight, 1/250):

```
variant (k per cluster x width)   F1      dF1     wins  FPR    twin rec  no-twin rec  cells added
E base                            95.681   0       -    0.255  93.43     88.36        (E: 1.31M)
k8  x full 1104b                  95.710  +0.030  3/3  0.278  94.93     88.47
k32 x full 1104b                  95.719  +0.039  3/3  0.281  95.62     88.25
k32 x 160b                        95.760  +0.080  3/3  0.249  93.53     88.52        +0.72M (+55 %)
k32 x 320b                        95.827  +0.146  3/3  0.310  96.44     89.37        +1.35M (+104 %)
```
- Full-vector neurons fix twin recall (95.6 %), as predicted, but twins are worth little (§1b), so F1 moves +0.04.
- 320b neurons help most (+0.146), partly on no-twin rows. But they cost **as many cells as E itself**. That is the
  budget of E500, whose G1 gate read +0.14 VAL and then split on TEST (s1 +0.15, s2 −0.07; not adopted 30/11).
  Per cell this is no better than the capacity lever that already failed.
- The 160b variant (+0.08, FPR flat, +55 % cells) is the cheapest positive point. It was picked from 10 variants on
  VAL, so discount it.

## 4. Feature list (VAL, `data_probe.py` (c), `rf_lists.py`, `gate_features.py`)

```
RF raw on VAL (3 seeds)            F1      FPR    Fuzzers     WNN random 2x250x80 cut E (5 draws)   F1      FPR
legacy top-20 (production)         96.229  0.277  71.7 %      legacy top-20 (1104 bits)            95.642  0.305
IDS-53 train_only top-20           96.254  0.270  70.6 %      train_only top-20 (1220 bits)        95.746  0.306
IDS-53 train_only top-25           96.407  0.258  71.9 %      train_only top-25 (1480 bits)        95.691  0.261
all 41 non-identifier features     96.536  0.282  75.6 %      (not run: "all" keeps Stime/Ltime timestamps)
```
- **Top-20 does limit RF**: +0.31 pp VAL with all 41 non-identifier features (ackdat, synack, Sload, Dload and dbytes
  are missing from the legacy list).
- **The WNN gains no more than RF from a better list.** train_only top-20 is +0.10 (unpaired draws, 3/5 above the
  legacy mean; RF +0.02). top-25 is +0.05 F1 with FPR −0.04 (RF +0.18).
- The WNN draws differ across lists (the bit count changes), so these are unpaired. The draw SD is about 0.07-0.08.
- **Comparator rule:** a list change moves the RF bar too. On TEST, RF on the train_only list is 96.16 (IDS-53), up
  0.35 from 95.81. A feature-list arm cannot close the gap; at best it is an FPR / protocol-hygiene change
  (IDS-53 already recommends train_only).

## 5. Side finding (paper-relevant, hand-off): mixed widths above 64 bits are mis-scored on ABI 31

`check_mixed.py`, `check_mixed2.py`, `check_mixed3.py`: random 2×(100 @ w_a + 100 @ w_b) genomes, flow 7591 params.

```
widths      export: combined vs mean-of-parts     evaluate_multiclass_at_thresholds (VAL F1)
            (cluster-0 mean score)                combined   part a only   part b only
80 + 160    0.480 vs 0.967  (WRONG)               95.585     95.428        95.585   <- = part b exactly
64 + 80     0.488 vs 0.977  (WRONG)               95.488     95.278        95.488   <- = part b exactly
80 + 96     0.486 vs 0.973  (WRONG)               95.508     95.294        95.517
32 + 48     exact (diff 4e-8)                     94.766     93.321        94.960
48 + 64     exact (diff 4e-8)                     95.381     94.889        95.279
80 + 96, lattice rule: same failure (0.488 vs 0.977)
```
- When a genome mixes widths and some neuron is wider than 64 bits, the narrower group reads all-FALSE, on both the
  diagnostic export and the production threshold-evaluation path. The combined F1 equals the wider group's alone.
- Homogeneous genomes (E, E500, C+E ≤ 64b, every fixed-width cohort) are not affected.
- **Exposure in the DB:** 48 of 616 GA-final `best_f1` genomes from flows with `max_bits > 64` are mixed with a neuron
  > 64b (`mixed_width_exposure.json`): WSWEEP-96b, XDS 100b, SP-cicids abl2big, IDS47-ciciot (worker ABI None/21/24).
- **Not established:** whether older wheels had the defect when those cells were written. This needs a bisect on the
  old wheels. Hand-off to rust-code / quality-assurance (bisect, a `cargo test` parity case for mixed >64b widths),
  and to experiment-design for whether any banked cell is affected.
- It also blocks any lever that mixes widths (§3).

## 6. Bottom line

- **The gap is recall on non-duplicate Fuzzers.** On VAL, E misses about 112 more errors' worth than RF. About 85 %
  of that is on rows with no TRAIN twin, so it is generalisation, not RF memorising duplicates.
- **Measured dead ends:**
  - the readout (graded share, 2-bit cells, symmetric θ);
  - the sample rate (0.25 is optimal);
  - full-vector duplicate memory (+0.04);
  - the feature list (RF gains as much or more).
- **Best measured VAL points:**
  - E + asym θ: 95.84, which shrinks to about 95.75 under split-half selection;
  - E + 32 × 320b abstaining neurons: 95.83 at 2x cells.
  
  Both are still about 0.4 pp under RF raw's 96.23 on VAL.
- **No lever measured here or in IDS-77 surpasses RF raw on F1.** E's defensible claim stays a Pareto one:
  - F1 within 0.45 pp of RF;
  - FPR lower than RF and XGB;
  - about 1.3M cells.

  Whether that claim is safe to state goes to experiment-design.

## 7. Ranked candidate levers (n=3 arms vs E, if any is queued)

Shared pre-registration for every arm:
- **Control:** E 7591-7593, not re-flown. Same seeds r20421-23. Clone the params verbatim plus the one change.
- **Recipe:** same experiments (Grid Search → GA Neurons). GA fitness = 5-fold CV on TRAIN; VAL for calibration only.
- **Reporting cell:** GA `best_f1` · `margin_val_cal`, TEST, `final`.
- **Rule** (as in `docs/ids78_76_79_unswr_prereg.md`):
  - ADOPT = dF1 > 0 on 3/3 AND mean dFPR ≤ 0.
  - "Luiz decides" = 3/3 F1 with FPR worse, or 2/3 with mean dF1 > 0 and dFPR ≤ 0.
  - Otherwise NOT ADOPT.
  - Cells and hours are tie-breakers.

| # | Lever | Mechanism | Evidence (VAL) | Expected TEST | Code / params | Cost |
|---|---|---|---|---|---|---|
| 1 | **Abstaining lookup group**: 32 neurons/cluster × 160b, miss = abstain, vote weight = 1 neuron | wider conjunctions recover no-twin Fuzzers without the BINARY miss bias | +0.080, 3/3, FPR −0.006, +55 % cells (320b: +0.146, FPR +0.055, 2x cells) | 0 to +0.08 F1, FPR ±0.03. Picked from 10 VAL variants. 320b is no better per cell than E500, which failed | Rust: a per-neuron-group miss semantics (EMPTY = abstain) inside a BINARY genome, or a second bank; **the §5 mixed-width fix first**; new KNOWN_PARAMS (e.g. `ids_lookup_neurons`, `ids_lookup_bits`); GA must carry the group (or append it post-GA). Worker swap. Discuss with wnn-specialist/architect first (new neuron semantics, CLAUDE.md) | code + swap; flows ≈ E (10-15 h each) +10 %: ~35-50 h for n=3 |
| 2 | **Asymmetric vote share** θ_attack .20 / θ_benign .02 | de-saturates the attack cluster (θ .02 fires on almost every address) | +0.158 3/3 on E, +0.093 5/5 random; **FPR +0.08**; recall@FPR .25 flat; split-half +0.07 | 0 to +0.1 F1 with FPR **worse**. Most likely outcome "Luiz decides" or NOT ADOPT | Rust: per-cluster `VoteShare` (θ list), Python param (e.g. `ids_vote_share_per_cluster`), KNOWN_PARAMS, swap | code + swap; ~35-45 h for n=3 |
| 3 | **train_only top-25 feature list** | adds ackdat/Sload/Dload/synack/dbytes | WNN +0.05 F1, FPR −0.04 (unpaired); RF +0.18 | small F1, small FPR gain; **the RF bar moves too** (train_only RF TEST 96.16), so the relative gap does not close | none: `ids_feature_ranking=train_only`, `ids_feature_selection=top25` (both registered) | no code; ~35-45 h for n=3; plus RF/XGB rows on the new list |

**Killed here (do not queue):**
- graded / 2-bit share readouts (−0.08 to −0.16);
- sample rate ≠ 0.25 (all negative);
- full-vector duplicate neurons (+0.04);
- wide neurons with BINARY miss semantics (§5);
- train_only top-20 as an F1 lever (RF gains as much).

Earlier kills (IDS-77/78/76/79) stand.

**Recommendation.**
- **Bug first:** fix and bisect §5 before any mixed-width lever. Rust-code + QA, no flows needed.
- **No lever measured here clears the bar** for a 35-50 h n=3 arm with any confidence of surpassing RF raw.
- **If one is queued**, lever 1 at 160b is the only one that is positive on F1 with flat FPR on VAL. It needs new
  neuron semantics, so it is a design discussion before code.
