# IDS-87: the IDS-86 focused graft transferred to unswt (temporal_3way), preregistration (01/12/2026)

Status: **DRAFT, BLOCKED** (01/12/2026). Luiz freezes it. No IDS-87 flow is posted and no graft TEST cell is
scored before the freezing commit. Two pre-flight findings (§0) make the frozen IDS-86 procedure **unrunnable on the
unswt hosts as specified**; they need Luiz's decision before this text can be frozen.

**What is transferred.** The IDS-86 graft **procedure** (`docs/ids86_focused_graft_prereg.md` §2 + Amendment 1,
design rev 3 `docs/ids_focused_graft_phase_design.md`), unchanged, onto the adopted unswt E winners (IDS-73 cut E,
dedupe on, adopted 22/11). The framing is **frozen-procedure transfer, strata found on unswr**.

Vocabulary follows CLAUDE.md:
- TRAIN = fit, including the 5-fold CV that selects the graft;
- VAL = tuning (threshold calibration only here; nothing in this prereg is set from unswt VAL);
- TEST = report, touched once.

## 0. Pre-flight findings (read-only, TRAIN only, 01/12) — blockers

Source: `scripts/ids87_graft_pool_check.py` → `logs/ids/ids87/graft_pool_check_train.txt` (CPU, no Rust cache, VAL and
TEST never loaded into any scorer).

**B1. Arm G is infeasible at every frozen width.** unswt hosts use the 16-bit encoder (`ids_n_bits` 16, 287 encoded
bits) where unswr used 64 bits/feature (1104 bits). The focused source (pool ∪ anchors) on full TRAIN is:

| stratum | separating bits | anchor bits | source bits | widest feasible W | frozen widths | feasible |
|---|---|---|---|---|---|---|
| S | 50 | 11 | 61 | 61 | 80..160 | **none** |
| T | 53 | 11 | 64 | 64 | 80 | **none** |

`FocusedGraft._draw` raises `graft: W=80 needs 78 non-anchor bits, the focused pool has …` on the first G candidate,
so every G flow would fail. RA (`anchored_random`) and RW (`random`) draw from all 287 bits and are feasible, but
without G there is nothing to decide.

**B2. Σq exceeds the cluster size of two non-reporting sources on 7600 and 7602.** The graft phase grafts every
distinct GA winner (best_f1, best_fpr, best_acc, best_ce, best_fitness). The largest Σq of the frozen schedule is
100 + 64 + 8·3 = 188. Four winners have a 45–49-neuron cluster:

| host | best_f1 (reporting) | best_ce | best_fpr |
|---|---|---|---|
| 7600 | 250 / 249 OK | **47** / 247 | **48 / 47** |
| 7601 | 250 / 249 OK | 227 / 242 OK | 250 / 246 OK |
| 7602 | 250 / 249 OK | **45** / 243 | **49** / 194 |

`FocusedGraft.victims` raises `Σq >= cluster's neurons` on the first such candidate, failing the whole flow (all
arms) for 7600 and 7602, even though the reporting source (best_f1) is fine.

**Options (Luiz decides; any of them makes this a new procedure, frozen as such, set without unswt VAL):**

- **B1-a (proportional widths, my recommendation).** Rescale the width ladders by the ratio of source sizes, a rule
  fixed before any unswt number: W_unswt = round(W_unswr · |source_unswt| / |source_unswr|) (S: 61/219, T: 64/209),
  e.g. S coarse {80,120,160} → {22,33,45}, T {80} → {24}; fine step rescaled the same way. The graft neurons then sit
  at the host's own width class (32–34b), and no cluster mixes a > 64-bit neuron (ABI guard moot). The
  claim narrows to "the procedure with a size-normalised width ladder".
- **B1-b (cap at the pool).** W := min(W, |source|) per stratum; S collapses to a single width (61) and T to 64. Needs
  a code change in `FocusedGraft`; keeps the frozen list text but not its meaning.
- **B1-c (64-bit encoder host).** Graft onto a 64-bit unswt host. Not available as an adopted host: E64 (IDS-72,
  cut E at 64 bits) is −2.05 pp F1 / +6.93 pp FPR vs E. Not recommended.
- **B2-a (skip infeasible candidates per source, my recommendation).** A candidate with Σq ≥ the smallest cluster of
  that source is marked infeasible (logged, never scored), like a CV-FPR failure. The best_f1 search is unchanged.
  Python-only change in `graft_strategy.py` / `focused_graft.py`; the worker picks it up at its next idle restart.
- **B2-b (graft the reporting source only).** A new param restricting sources to `best_f1`; needs KNOWN_PARAMS +
  `check_graft_phase` plumbing and a new paired-hash check.

Until B1 and B2 are resolved, §2–§8 describe the transfer **as specified by Luiz (01/12)** and the bodies in
`scripts/ids87_queue_graft_flows.py` encode exactly that. They pass ingestion validation (below) but would fail at
run time.

## 1. Hypothesis

**Claim.** The IDS-86 post-GA graft (TTL-anchored, S/T-focused neurons replacing E neurons, (W, q) chosen on
5-fold TRAIN CV under the one-SE guard and the CV-FPR bound) makes unswt E better on TEST, paired on the same genome.

The strata (`strata_v1`, unchanged):
- S = `sttl==254 & ct_state_ttl==1` (unswt TRAIN: 33,009 rows; 11,704 Fuzzers, 7,557 benign);
- T = `sttl==254 & ct_state_ttl==2` (unswt TRAIN: 78,859 rows; 6,035 Fuzzers, 2,735 benign).

**Expected on TEST:** macro F1 up (direction only; no magnitude carried over from unswr, whose base rate,
partition and encoder differ); FPR not up beyond the §5 margin.

**No VAL expectation.** No unswt VAL analysis was run for this prereg and none will be run before the freeze.

## 2. Frozen procedure

The graft keys are the IDS-86 §2 keys **verbatim**, including Amendment 1 (the focused draw seed
`default_rng([seed, hash(G), s, c, j, W_s])`; refusal with `undersample_majority=true`). They are imported, not
retyped, from `scripts/ids86_queue_graft_flows.py` (`GRAFT_COMMON`, `ARMS`):

```
ids_graft_strata_map        strata_v1
ids_graft_strata            ["S", "T"]
ids_graft_bit_rule          rfgain80_v1
ids_graft_widths            [[80,88,96,104,112,120,128,136,144,152,160], [80]]     <- B1
ids_graft_qs                [[0,16,32,64,100], [0,32,64]]                          <- B2 (Σq max 188)
ids_graft_search            coarse_fine
ids_graft_coarse_widths     [[80,120,160], [80]]                                   <- B1
ids_graft_refine            [true, false]
ids_graft_fine_step / _radius   8 / 3
ids_graft_select            one_se
ids_graft_fpr_margin        0.00033
ids_graft_anchor_bits       2   (RW: 0)
ids_graft_replace_rule      random_lastcopy_v1
ids_graft_pool              focused | anchored_random | random
ids_graft_seed              = flow seed (default)
ids_graft_source_flow       7600 | 7601 | 7602
```

**Everything else is the host flow's params, verbatim** (the source loader refuses any non-`ids_graft_*` diff; the
seed is the host's own). The hosts differ from IDS-86's in ways this transfer inherits, by design:

| param | IDS-86 hosts (7591-93, unswr) | IDS-87 hosts (7600-02, unswt) |
|---|---|---|
| `ids_split` | random_3way | **temporal_3way** |
| `ids_n_bits` (encoded bits) | 64 (1104) | **16 (287)** |
| `min_bits` / `max_bits` (winners) | 80 / 80 (80) | **4 / 34 (32–34)** |
| `ids_encoding_dedupe` | off | **on** (no feature dropped on unswt TRAIN: 20 encoded) |
| `balance_classes` | false | **true** (class weights; TRAIN row indices unchanged) |
| `ids_vote_share` | 0.02 | 0.10 |
| `fitness_aggregation` | desirability | **default (harmonic_rank)** — the graft's CV selection uses it |
| `ga_crossover_bits` | blend_cluster | blend_neuron |

Consequences:
- **Selection fitness** is the host's harmonic-rank calculator (it exposes `gated_fitness`, so the CV-FPR gate is
  accepted), not IDS-86's desirability.
- **The CV-FPR margin** 0.033 pp is absolute. unswt's FPR base is about 3.5 % (unswr about 0.27 %), so the bound is
  about 13× tighter in relative terms; more baseline picks are expected. Kept verbatim per the spec.
- **Training-set size**: unswt TRAIN is 175,341 rows (unswr 1,267,407).

**Host eligibility (spec item 1):**
- `min_bits == max_bits`? **No** (4 / 34; the GA winners hold 32–34-bit neurons, already mixed within a cluster).
  `graft_mixes_wide` is true for every width ≥ 65, so the worker must be **ABI ≥ 32**; the deployed worker is ABI 34.
  The hosts were flown on worker ABI 29 with widest neuron 34 ≤ 64, so the IDS-83 defect (mixed widths with a > 64-bit
  neuron) never applied to their search or report.
- `undersample_majority`: absent (false) on all three. Amendment 1 refusal not triggered.
- Every other graft refusal (`ids_receptive_fields` family, streaming, non-binary, `ids_k_folds` < 2, fold rotation,
  `ids_offspring_folds` ≠ all, non-memory storage) is not triggered: `ids_k_folds` 5, `ids_kfold_per_gen` 5,
  `ids_offspring_folds` all, `ids_encoded_storage` memory, `ids_receptive_fields` off, binary.
- All three hosts are `completed`, each with a completed GA Neurons phase and GA `final` test rows to pair with.

**Full-TRAIN refit pools — pinned by a pre-TEST check, not reused from IDS-86.** The IDS-86 pins
(1180d782c0bca6f9 / a6f74fe963453ab5) are unswr pools and cannot reproduce on a different split and encoder. The
unswt pins are computed by `scripts/ids87_graft_pool_check.py` (TRAIN only), logged, and frozen by the freezing
commit. Provisional values (01/12, identical on all three hosts; the cut-E encoder came out the same for each seed):

| stratum | bits (separating + anchor) | pool hash (with anchors) |
|---|---|---|
| S | 50 + 11 = 61 | **19a704736241a1de** |
| T | 53 + 11 = 64 | **2ed64f6a573e852e** |

A flow's refit pools must reproduce these. If they do not, the run is invalid until explained. Per-fold pools are
logged, not pinned. If the B1 resolution changes only widths, these pins stand.

**Report path:** as IDS-86 §2. Sources are the GA's reported winners, re-derived as `_select_test_genomes` does and
checked against the source flow's GA `final` rows by genome hash. The pick is refit on full TRAIN with the same
seed, VAL recalibrates all 7 threshold modes, and TEST is read once in the graft experiment's `test_summaries`.

## 3. Arms

All arms act on the same host GA winners per seed. No GA is flown.

| arm | `ids_graft_pool` | role |
|---|---|---|
| **E** | (no graft; host GA Neurons checkpoint, flows 7600-7602) | control |
| **G** | `focused` | primary; the only arm the decision reads |
| RA | `anchored_random` (2 anchors + uniform over all 287 bits) | TEST information only: isolates *focus* |
| RW | `random` (no anchors) | TEST information only: isolates *width + count* |

RA and RW run the whole selection procedure with their own pool (procedure-level controls, IDS-86 §3).

## 4. Hosts, seeds, n and pairing

| seed | host flow | name | best_f1 genome | widths | neurons | logical cells | stored TEST F1 / FPR / acc (%) | VAL F1 (%) | worker ABI |
|---|---|---|---|---|---|---|---|---|---|
| r20421 | 7600 | IDS73-unswt-BINARY-2m-max250-xo_blend_neuron-16bWb-rate0.25-ms01-encon-cutE-r20421 | 27572f9b6521ab53 | 33–34 | 250 + 249 | 266,635 | 92.893 / 3.897 / 92.924 | 92.759 | 29 |
| r20422 | 7601 | IDS73-unswt-…-cutE-r20422 | 350bd061f1a2ab98 | 32–34 | 250 + 249 | 259,247 | 92.541 / 2.962 / 92.562 | 92.466 | 29 |
| r20423 | 7602 | IDS73-unswt-…-cutE-r20423 | fc59977289d2573a | 32–34 | 250 + 249 | 270,121 | 92.775 / 3.622 / 92.802 | 92.655 | 29 |

(Cell = GA ga_neurons, best_f1, test_point final, `margin_val_cal`; the VAL column is the stored
`val_partition.margin_val_cal` F1, a tuning number listed only as a re-score target.)

- **n = 3 first** (seeds r20421-23 = the hosts' own seeds), graft-only flows via `ids_graft_source_flow`, 9 flows
  (3 hosts × G / RA / RW).
- **Extension to n = 5** only under the §6 rule: r20424, r20425 as new unswt E flows (host params verbatim except the
  seed) + graft phase, as IDS-86 did for its fresh seeds. Their RA/RW controls are graft-only flows on the completed
  new hosts.
- Pairing is exact: arm and control share the GA winner.
- **None of r20421-23 is a tuning genome on unswt** (no unswt VAL analysis set any range), but see §8 on the strata.

**Pre-TEST checks.** All must pass before any graft TEST cell is read; any mismatch stops the protocol until
explained.

1. **P — pools and feasibility (TRAIN only; RUN 01/12, provisional).** `scripts/ids87_graft_pool_check.py`: encoder
   bits, anchor bits, strata sizes, full-TRAIN pool sizes + hashes, widest feasible W per stratum, and per-source
   cluster sizes vs the largest Σq. Re-run after the B1/B2 resolution; its pool hashes become the pins. Status 01/12:
   **FAIL** (B1, B2).
2. **R — E re-score bit-identity on worker ABI 34.** Re-score the three stored best_f1 winners on the deployed
   worker with no search (as `logs/ids/ids86/e_rescore_abi34.txt`). VAL `margin_val_cal` F1 must equal 92.759 /
   92.466 / 92.655; the stored TEST cells must equal F1 92.893 / 92.541 / 92.775 and FPR 3.897 / 2.962 / 3.622; the
   winners loaded by `ids_graft_source_flow` must have the stored genome hashes (27572f9b…, 350bd061…, fc599772…;
   already confirmed read-only by check P's loader). This matters more than on IDS-86: the hosts were flown on
   ABI 29 with **mixed 32–34-bit clusters**, a code path the IDS-86 re-score (uniform 80b) did not cover.
3. **D — graft dry run on TRAIN CV.** The `scripts/ids86_graft_dry_run.py` pattern on 7600-7602 (TRAIN 5-fold CV
   only; VAL dropped, TEST replaced by two TRAIN rows): it must complete for every source with no refusal, print
   per-fold pool sizes, and report each source's pick. Note: that script reads `params["fitness_aggregation"]`, absent
   on these hosts; the IDS-87 run needs `.get(..., default)`. ~1 min GPU per host; run at worker idle.
4. **V — graft-path parity on VAL** (as IDS-86 §4.2, `scripts/ids86_graft_parity_val.py`): one candidate of the
   resolved ladder on the 3 hosts, production in-cluster graft vs the separate-group combination, within float
   tolerance. Unlike IDS-86 the candidate cannot be "the VAL knee" (there is none on unswt): use the first coarse
   non-baseline candidate of the resolved schedule, fixed in the freezing commit.
5. **L — overlap audit (information, not a gate).** Count unswt TEST rows whose feature vectors also occur in the
   unswr rows read by the IDS-85/86/86b analyses (hash join on raw features; no label, no prediction, no score). It
   sizes the §8 leakage; it does not change the protocol.

## 5. Primary metric and decision rule

**Primary cell:** TEST, GA `best_f1` source · `margin_val_cal`, macro F1. E = host GA checkpoint; G = graft
checkpoint. dF1_s = F1(G, s) − F1(E, s), dFPR_s and dAcc_s likewise, per seed, paired. **A seed whose pick is the
baseline has dF1 = 0 and counts as not better.**

**FPR condition (DRAFT values, Luiz to freeze):**
- mean dFPR ≤ **+0.10 pp** (the IDS-86 allowance, +0.01 on a 0.27 base, scaled to unswt's ~3.5 % base is +0.13 pp;
  rounded down), **and**
- mean G TEST FPR ≤ **3.59 %** (XGB raw top-20, the strongest classical FPR on unswt TEST).
  E's own mean is 3.49 %; a per-seed cap is not used because E's r20421 (3.90 %) already sits above it.

**Comparators** (the rows of `logs/ids/ids_unswt_tick_table.py`, untuned, VAL-calibrated threshold, mean ± SD over
r20419-23 on temporal_3way TEST, measured — not re-estimated):

| model | F1 % | FPR % | acc % |
|---|---|---|---|
| XGB 16b | 92.09 ± 0.00 | 3.64 ± 0.00 | 92.11 ± 0.00 |
| RF 16b | 90.62 ± 0.07 | 7.34 ± 0.50 | 90.67 ± 0.06 |
| XGB raw top-20 | 92.38 ± 0.00 | 3.59 ± 0.00 | 92.41 ± 0.00 |
| RF raw top-20 | 91.87 ± 0.04 | 5.16 ± 0.48 | 91.90 ± 0.03 |
| **E (7600-7602)** | 92.74 (92.89 / 92.54 / 92.77) | 3.49 (3.90 / 2.96 / 3.62) | 92.76 |

**Decision rule (Luiz's style: consistently better in the expected direction and not worse elsewhere; no magnitude
bar):**

At n = 3:
- **ADOPT:** dF1 > 0 on **3/3** seeds, mean dF1 > 0, the FPR condition met, and mean dAcc ≥ 0.
- **EXTEND to n = 5:** dF1 > 0 on 2/3 with mean dF1 > 0, the FPR condition met and mean dAcc ≥ 0.
- **NOT ADOPT:** anything else, including any FPR-condition failure or a mean dAcc < 0.

At n = 5 (after EXTEND):
- **ADOPT:** dF1 > 0 on ≥ 4/5, mean dF1 > 0, the FPR condition met over 5 seeds, mean dAcc ≥ 0.
- **Luiz decides:** 3/5 with mean dF1 > 0 and the FPR condition met.
- **NOT ADOPT:** anything else.

Reported for every seed: the pick (W_S, q_S, q_T) or "baseline"; all 7 threshold modes; accuracy; cells; RA and RW
with their own picks. The primary cell is never replaced by the best of the others.

**Sign error rates** (no effect, independent seeds, no baseline picks): 3/3 passes with probability 0.125; 2/3 →
extend with 0.375; ≥ 4/5 after extend ≈ 0.19. Each baseline pick lowers the power, and the tighter relative
CV-FPR bound (§2) makes baseline picks likelier than on unswr.

## 6. Stop / extend

No flow is stopped (IDS is never stopped); "stop" means the readout closes. Readout order: B1/B2 resolved and frozen
→ checks P, R, D, V → the 9 graft flows complete, each TEST cell read once → the n = 3 decision. Extension to n = 5
happens only under EXTEND, with this procedure unchanged and no unswt-VAL re-tuning in between.

**Order relative to IDS-86.** IDS-86 (unswr) is still flying (7652 running, 7653-7655 queued on 01/12) and
undecided. Recommendation: post IDS-87 only after IDS-86's n = 5 decision; if IDS-86 is NOT ADOPT, IDS-87 is moot.

## 7. What will NOT be claimed

- **Not a GA result**, and not a procedure tuned on unswt: the graft is the IDS-86 recipe (plus the B1/B2
  resolution, stated as such) applied without unswt VAL.
- **Not "the strata generalise across splits" as a clean result**: the strata and ranges were found on unswr
  (§8).
- **Not that the focused bits are the active ingredient**, unless G beats RA on TEST in the same direction.
- **No VAL number, no CV score of the pick, never the best of the TEST cells.**
- **Not "beats XGB"** as a graft claim: E already leads XGB raw on mean F1 (92.74 vs 92.38) with FPR 3.49 vs 3.59;
  the graft claim is only G vs E, paired.
- **No ordering of G vs E from a provisional read** (any read before all 3 seeds complete).
- No transfer to cicids or ciciot (`strata_v1` exists only for unsw-nb15).

## 8. Selection and leakage notes

**TRAIN only (clean):** the separating-bit pools (per fold from the 4 training folds; full TRAIN at refit), the
victims and draws (seeded), the (W, q) selection (5-fold CV, one-SE, relative CV-FPR bound), the refit. The
held-out fold never enters its own pool.

**Found on unswr, frozen here (not clean for unswt TEST):**
- the strata S and T (located from unswr VAL error decompositions, IDS-85/86), their feature sets, the anchor
  features;
- the width / q ranges, the 2-anchor rule and the 0.033 pp margin (set from unswr VAL, IDS-86/86b).

unswr and unswt are two partitions of the same UNSW-NB15 corpus (unswr: random_3way, 1,584,259 rows; unswt:
temporal_3way, 257,673 rows, whose 175,341 TRAIN / 82,332 TEST+VAL sizes match the published UNSW-NB15
training / testing sets). Some unswt TEST rows are therefore likely to have been visible to the unswr analyses that chose the rules
(check L sizes it). The pools are re-derived per fold from unswt TRAIN, so the bits are clean; **the choice of rule
is not**. The framing is therefore **"frozen-procedure transfer, strata found on unswr"**.

**Stricter alternative, NOT done:** re-derive the strata (and ranges) on unswt TRAIN only, by the IDS-85/86 error
decomposition run on unswt 5-fold TRAIN CV out-of-fold predictions instead of VAL, freeze, then graft. That removes
the cross-split visibility at the cost of a new analysis; it is the version to run if the transfer is to be a
paper claim rather than an internal lever.

**Selection on CV is a best-of-many on TRAIN**; it inflates only the pick's CV score, which is never reported.
TEST stays a single read of the refit.

**Validation of the bodies (01/12, `python scripts/ids87_queue_graft_flows.py --quiet`):** 9 bodies, 9 validated —
KNOWN_PARAMS (no unknown key), `check_graft_phase` at ABI 34 (one `graft` phase, last and only, with
`ids_graft_source_flow`; ABI-32 guard passes), and a zero non-`ids_graft_*` diff against each source flow. This is
ingestion-level only: B1 and B2 fail at run time, which ingestion does not see.
