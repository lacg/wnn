# IDS-86: unswr focused-neuron graft on E, preregistration (30/11/2026)

Status: **FROZEN** by the commit that adds this text (Luiz's decisions, 30/11/2026). TEST is not scored for any graft
before this commit. Any later change goes in a dated amendment section at the end; nothing above it is edited.

**What is frozen.** The prereg freezes the graft **procedure**, not a single (W, q). The graft is chosen per source
genome, inside the flow, on the 5-fold TRAIN CV. The design is rev 3, `docs/ids_focused_graft_phase_design.md`
(b5b2d494).

Evidence this rests on (VAL only, TEST never scored):
- `docs/ids_outside_s_and_width.md` (IDS-86 analysis);
- `docs/ids_focused_fine_sweep_and_strata.md` (IDS-86b fine sweep, ae1c39fe);
- `docs/ids_fuzzers_s_separation.md` (IDS-85);
- `docs/ids_abstain_gates.md` (IDS-77).

Vocabulary follows CLAUDE.md:
- TRAIN = fit, including the 5-fold CV that now selects the graft;
- VAL = tuning (threshold calibration, and the recipe ranges below, which were set from VAL analyses);
- TEST = report, touched once.

## 1. Hypothesis

**Claim.** A post-GA graft makes E better on the unswr Fuzzers strata. It replaces E neurons with **TTL-anchored,
S/T-focused neurons**:
- each new neuron holds 2 anchor bits;
- its other bits come from a Fuzzers-vs-normal separating pool, derived on TRAIN;
- (W, q) per stratum is selected on 5-fold TRAIN CV under a parsimony guard and an FPR bound.

The strata:
- S = `sttl==254 & ct_state_ttl==1`;
- T = `sttl==254 & ct_state_ttl==2`.

The graft puts the hard Fuzzers rows of S and T on addresses that no other traffic shares.

**Expected on TEST, paired with the same E genome:**
- macro F1 up by about +0.05 to +0.15 pp;
- FPR up by at most about +0.01, staying under RF raw's 0.288.

**VAL expectation (information only, not a gate)**, from IDS-86b at a hand-chosen VAL knee:
- S W112 q32 + T W80 q32 gives **+0.168**, 15/15, worst-draw FPR 0.280. Split-half honest is about +0.15.
- At the same knee, R-anchor gives +0.029 (8/15), 2.3 draw-SD below the focused graft.
- At large points (W120/W160, q64), R-anchor comes within one draw-SD of the focused graft.
- The in-flow CV pick need not land on the VAL knee.

**E500 precedent.** VAL deltas of −0.015 / +0.084 became TEST deltas of +0.15 / −0.07. A per-seed TEST delta therefore
carries about 0.1 pp of noise that VAL does not predict.

## 2. Frozen procedure (flow params, rev 3)

```
ids_graft_strata_map        strata_v1                (src/wnn/ids/graft_strata/strata_v1/unsw-nb15.json)
ids_graft_strata            ["S", "T"]
ids_graft_bit_rule          rfgain80_v1              (re-derived per fold from the 4 training folds; full TRAIN at refit)
ids_graft_widths            [[80,88,96,104,112,120,128,136,144,152,160], [80]]
ids_graft_qs                [[0,16,32,64,100], [0,32,64]]
ids_graft_search            coarse_fine
ids_graft_coarse_widths     [[80,120,160], [80]]
ids_graft_refine            [true, false]            (fine pass on S only)
ids_graft_fine_step / _radius   8 / 3                (S: W and q in ±24 steps of 8 around the coarse pick, clipped)
ids_graft_select            one_se                   (paired one-SE parsimony guard, tie order = baseline first,
                                                       then smallest max W, then smallest Σq)
ids_graft_fpr_margin        0.00033                  (= +0.033 pp: CV_FPR(candidate) ≤ CV_FPR(no graft) + 0.033 pp)
ids_graft_anchor_bits       2
ids_graft_replace_rule      random_lastcopy_v1       (victims nested across q, independent of fold and pool)
ids_graft_pool              focused                  (arm G; controls in §3)
ids_graft_seed              = flow seed (default)
```

**Seed formulas** (design §3.4):
- Victims: `rng_v = default_rng([seed, hash(G), 0x56])`.
- Focused neuron i of stratum s: `rng_c = default_rng([seed, hash(G), s, i, W_s])`.
- There is one draw per candidate: no best-of-k and no VAL.

**Full-TRAIN refit pools** (TTL bits included; anchor features `sttl`, `ct_state_ttl`, `dttl`):

| stratum | bits | pool hash |
|---|---|---|
| S | 205 + 14 = 219 | **1180d782c0bca6f9** |
| T | 195 + 14 = 209 | **a6f74fe963453ab5** |

- The refit pools a flow computes must reproduce these hashes. If they do not, the run is invalid until explained.
- Per-fold pools are computed from 4/5 of TRAIN, so they differ legitimately. They are logged but not pinned.

Everything else is the host flow's parameters, verbatim:
- cut E;
- BINARY, `ids_write_rule=vote`, θ 0.02, rate 0.25;
- 2 clusters, `max_neurons` 250, `min_bits = max_bits = 80`, `bits_grid = [80]`;
- desirability fitness;
- `random_3way` split;
- `ids_k_folds` 5.

The worker must be **ABI ≥ 32**. The ingestion guard refuses a mixed-width cluster wider than 64 bits on an older ABI.

**Report path.**
- Sources are the GA's reported winners, re-derived as `_select_test_genomes` does it.
- The winning candidate is refit on full TRAIN with the same seed.
- VAL recalibrates all 7 threshold modes. TEST is reported in the graft experiment's `test_summaries` checkpoint.
- If a source's pick is the baseline, its graft row equals its GA row. That is a valid outcome.

## 3. Arms

All arms act on the **same host GA winners** per seed, with the same candidates, victims and seeds. No extra GA is
flown.

| arm | `ids_graft_pool` | role |
|---|---|---|
| **E** | (no graft phase; GA Neurons checkpoint) | control |
| **G** | `focused` | primary arm; the only arm the adopt decision reads |
| R-anchor | `anchored_random` (2 anchors + bits uniform over all encoded bits) | TEST information only: isolates *focus* |
| R-wide | `random` (no anchors, `anchor_bits` 0) | TEST information only: isolates *width + count* |

How the controls work:
- R-anchor and R-wide run the **whole selection procedure** with their own pool. They are procedure-level controls,
  not same-point controls. If one picks the baseline on a seed, its delta there is exactly 0.
- For each seed and each control, record which (W, q) it picked.
- Already measured on VAL, so not repeated: cut-only (−0.04 to −0.24) and the unanchored focused pool (S 0/18, T 0/27).

## 4. Hosts, seeds, n and pairing

Pairing is **exact**. Arm and control share the GA winner, so a delta varies only by the graft procedure on that
genome.

**Hosts for the n = 5 look:**
- **r20421-23:** E flows 7591-7593 (completed, worker ABI 29, uniform 80b). They are not re-flown. A graft flow loads
  the source flow's GA winners through `ids_graft_source_flow` = 7591 / 7592 / 7593.
- **r20424, r20425:** new E flows with the host params verbatim except the seed, plus the graft phase, flown on
  ABI ≥ 32.
- In the new flows, E's cell is the GA Neurons checkpoint of the same flow, and G's cell is the graft checkpoint.

**Extension to n = 10** uses r20426-30 (five new E + graft flows), and only under the §6 extend rule.

**Tuning genomes and fresh seeds.** r20421-23 are the tuning genomes: every VAL analysis that set the ranges ran on
them. r20424+ are fresh. Both groups are reported separately as well as pooled.

**Why reusing 7591-7593 is valid:**
- Their search had `min_bits = max_bits = 80`, so no genome in search or report held a mixed-width cluster. IDS-83
  never touched them.
- ABI 30 and 31 are pinned digest-identical, including the `7638-7641_binary_vote002_b80` case in
  `ids81_live_pin_tests.rs`.
- ABI 32 is a no-op without a leading pad (8c03b72d).

**Pre-TEST checks.** Both must pass before any graft TEST cell is read.

1. **E re-score bit-identity.** Re-score the three stored E winners on the deployed ABI-32 worker, with no search.
   - VAL F1 must equal 95.761 / 95.552 / 95.729.
   - The stored TEST cells must equal F1 95.366 / 95.466 / 95.262 and FPR 0.278 / 0.257 / 0.270.
   - The winners loaded by `ids_graft_source_flow` must have the same genome hashes as the stored ones.
2. **Graft-path parity.** On VAL, the production in-cluster mixed-width graft must reproduce the separate-group
   combination that IDS-86/86b measured.
   - Use the IDS-86b knee candidate (S W112 q32 + T W80 q32) on the 3 tuning genomes, with the same victims and draw
     rule.
   - It must match within float tolerance.

Any mismatch stops the protocol until it is explained.

## 5. Primary metric and decision rule

**Primary cell:**
- TEST, GA `best_f1` source · `margin_val_cal`, macro F1;
- E: the GA checkpoint; G: the graft checkpoint;
- dF1_s = F1(G, s) − F1(E, s), and dFPR_s likewise.
- **A seed whose pick is the baseline has dF1 = 0 and counts as not better.**

**FPR cap:**
- G's mean TEST FPR must be ≤ 0.288 (RF raw TEST).
- Two or more seeds above 0.288 also fail the cap.
- The CV margin of §2 is a TRAIN-side bound. It does not replace this TEST cap.

**Reported for every seed:**
- the picked (W_S, q_S, q_T), or "baseline";
- all 7 threshold modes, accuracy and cells;
- R-anchor and R-wide with their own picks.

The primary cell is never replaced by the best of the others.

**At n = 5:**
- **ADOPT:** dF1 > 0 on ≥ 4/5 seeds, mean dF1 > 0, the FPR cap met, and mean accuracy not below E.
- **EXTEND to n = 10:**
  - 3/5 positive with mean dF1 > 0 and the cap met; or
  - 4/5 positive but both fresh seeds (r20424-25) not positive.
- **NOT ADOPT:** anything else, including any cap failure.

**At n = 10:**
- **ADOPT:** dF1 > 0 on ≥ 8/10 seeds, mean dF1 > 0, and the cap met.
- **Luiz decides:** 7/10 with mean dF1 > 0 and the cap met.
- **NOT ADOPT:** anything else.

Magnitude is reported against the §1 expectation as information. It is not the gate.

**Error rates of the sign part**, with σ_d ≈ 0.10 per seed and no baseline picks:
- with no effect, ≥ 4/5 passes with probability 0.19, and ≥ 8/10 with probability 0.055;
- at a true +0.08 (p ≈ 0.79 per seed), ≥ 4/5 passes with probability 0.71;
- at a true +0.14 (p ≈ 0.92), ≥ 4/5 passes with probability 0.95.

Each seed whose CV pick is the baseline lowers these, because it counts as a non-win.

## 6. Stop / extend

No flow is stopped (IDS is never stopped). "Stop" means the readout closes.

Readout order:
1. E re-score bit-identity;
2. graft-path parity;
3. the graft flows for r20421-23 and the new flows r20424-25 complete, and each TEST cell is read once;
4. the decision at n = 5.

There is **no interim decision at n = 3**. That read is provisional and labelled so.

Extension to n = 10 happens only under the EXTEND branch. It uses r20426-30 with this procedure unchanged, and no
re-tuning on VAL in between.

## 7. What will NOT be claimed

- **Not a GA result.** The arm is "E plus a post-GA graft". The graft is selected on TRAIN CV from ranges and strata
  that were set on VAL. The GA never saw the focused neurons.
- **Not that the focused bits are the active ingredient,** unless G beats R-anchor on TEST in the same direction
  as on VAL. Otherwise the claim is "TTL conditioning".
- **No VAL number as a result.** No CV score of the pick is reported as a result. Never the best of the 50 TEST
  cells.
- **Not "beats RF raw".** That separate statement needs mean TEST F1 > 95.81 at FPR ≤ 0.288. It is not expected.
- **Not "beats E500".** E500 was not adopted, and only two of its seeds are paired.
- **No transfer** to cicids, ciciot or unswt. `strata_v1` exists only for unsw-nb15.
- **No ordering of G against E at n = 3.**

## 8. Selection and leakage notes

**TRAIN only:**
- the separating-bit pools (per fold from the 4 training folds; full TRAIN at refit);
- the victims and draws (seeded);
- the (W, q) selection (5-fold CV, one-SE guard, relative CV-FPR bound);
- the refit.

The held-out fold never enters its own pool, so the CV that selects the graft is honest.

**VAL-informed and frozen here:**
- the strata (S and T were located from VAL error decompositions);
- the candidate ranges, the 2-anchor rule, and the 0.033 pp margin (the IDS-86 cap's distance above E on VAL).

These are recipe-level settings, applied identically to every seed with no per-genome choice. That is consistent with
Luiz's 22/11 rule (no VAL in genome selection or stopping). r20424+ are clean either way.

**Selection on CV is a best-of-about-87 on TRAIN.** It inflates only the CV score of the pick, which is never
reported. TEST stays a single, untouched read of the refit.

## Amendment 1 (30/11/2026, before any flow and before any TEST read)

Raised by the scoped pre-deploy review of branch `ids86-graft-phase`.

1. **Focused-neuron draw seed.** The code (`focused_graft.py` `_draw`) uses
   `default_rng([seed, hash(G), s, c, j, W_s])`, where `c` is the cluster index and `j` is the neuron index within
   stratum `s` of that cluster. The frozen text above omitted `c`. Without it, both clusters would draw identical focused
   neurons, so the code's formula is the intended one and **replaces** the line
   `rng_c = default_rng([seed, hash(G), s, i, W_s])`. The victim draw is unchanged.
2. **Refusal added (commit 398a152e).** The graft is refused when `undersample_majority=true`, because
   `train_fold_rows` indexes Rust's undersampled matrix and the per-fold pools would leak. None of the hosts
   (7591–7593, r20424–25) use undersampling.

Nothing else changes: arms, seeds, n, metric, FPR cap, decision rule, and the procedure (`one_se`, `coarse_fine`,
`fpr_margin` 0.033 pp).
