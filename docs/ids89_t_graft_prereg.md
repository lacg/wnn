# IDS-89: T-stratum graft levers on GW (unswr), preregistration

Status: **DRAFT** (02/12/2026). Awaiting the experiment-design review (§10). Nothing has been posted, and no TEST
cell of any IDS-89 graft exists. Luiz approved the two levers on 02/12/2026; he freezes this document.
From then on, every change goes in a dated amendment at the end.

**What changes vs GW, and nothing else.** GW is IDS-88's G-wide graft (docs/ids88_gwide_prereg.md), adopted as the
unswr graft recipe by Luiz on 02/12. IDS-89 changes only the T-stratum part of the (W, q) search, plus the S width floor.

| | GW (IDS-88, control) | A | AB |
|---|---|---|---|
| T widths (coarse, not refined) | [80] | [32, 48, 64, 80] | [32, 48, 64, 80] |
| S coarse widths | [80, 120, 160] | [56, 80, 120, 160] | [56, 80, 120, 160] |
| S width range (fine pass clip) | 80–160 | 56–160 | 56–160 |
| T per-feature quota | none | none | ct_srv_dst 6, ct_src_dport_ltm 6 |

Everything else is GW, byte for byte. That covers the map (strata_v2wide), pools, anchors, bit rule, q ladders,
search schedule, selection, FPR margin, victims, seeds and refit. The queue script enforces it: a body is refused
unless its `ids_graft_*` keys differ from its paired GW flow by **exactly** the arm's keys.

Vocabulary follows CLAUDE.md:
- TRAIN = fit, plus the 5-fold CV that selects the graft;
- VAL = tuning (threshold calibration only);
- TEST = report, touched once.

## 1. Hypothesis

**Starting point.** GW's mean TEST F1 is 95.602 (best_f1 · margin_val_cal, n=5, docs/ids88_gwide_prereg.md readout).
RF raw is 95.812. The IDS-88 gap analysis (02/12, VAL and TRAIN-CV only) put the remaining gap in Fuzzers inside
stratum T (sttl 254 & ct_state_ttl 2). There, the WNN is 9–13 pp behind RF in Fuzzers recall. The encoder was ruled
out as the cause.

**Claim.** GW's T search has one width, 80, the host width. In 2 of 5 GW flows, the reporting (best_f1) source picks
no T neurons at all (7669 S104q100, 7671 S104q100). Two levers give T more chances:
- **(a) Width ladder.** T at 32/48/64/80. Narrower T neurons address with fewer bits, so the ~6.9 k T contrast rows
  fill more of each neuron's address space. The S floor drops from 80 to 56, because 6 of GW's 17 distinct source
  picks sit on the S floor of 80.
- **(b) Per-feature quota.** Every T focused neuron holds at least 6 TRAIN-selected cuts of each of the two count
  features common to every T separating set, ct_srv_dst and ct_src_dport_ltm. A uniform draw from the 219-bit T source
  gives a 32-bit neuron about 1.9 and 1.4 such bits (§5 check 0). The quota gives 6 and 6.

Together, these recover part of GW's Fuzzers-T recall gap at about GW's FPR.

**Expected on TEST, paired with the same seed's GW.** About 0 to +0.10 pp F1, and FPR within ±0.02 pp. This is
information only; magnitude is not the gate. T has only ~6.9 k TRAIN contrast rows (3,586 Fuzzers). Even a large
T recall gain moves overall F1 by a fraction of the 0.21 pp gap.

**Not expected.** Mean TEST F1 > 95.81 (RF raw) is not expected. S is not the target. The S floor is there only so
that the larger search does not force the S pick into a corner.

## 2. Frozen procedure

GW's keys verbatim (taken from each paired GW flow's params, flows 7669–7673), plus the arm's keys:

```
A:   ids_graft_widths          [[56,64,...,160 step 8], [32,48,64,80]]
     ids_graft_coarse_widths   [[56,80,120,160], [32,48,64,80]]
AB:  A's keys, plus
     ids_graft_feature_quota   [{}, {"ct_srv_dst": 6, "ct_src_dport_ltm": 6}]
B:   ids_graft_feature_quota   as AB, alone (deferred, §3)
```

Unchanged GW keys: strata_v2wide ["S","T"], rfgain80_v1, qs [[0,16,32,64,100],[0,32,64]], coarse_fine, refine
[true,false] (T is not refined, so T takes only its coarse widths), fine step 8 / radius 3, one_se, fpr_margin
0.00033, random_lastcopy_v1, focused, anchor_bits 2, seed = flow seed.

**Search size.** Per source, A/AB has 153 coarse candidates against GW's 39. The fine pass is at most 49 either way.
GW took 20–32 min per flow at 174–273 candidates, about 6.5 s per candidate. A and AB therefore take about 60–95 min per
flow. Narrow T neurons are cheaper to train, so this is an upper estimate.

**The quota rule (b)**, `ids_graft_feature_quota`, is new code, Python, in `FocusedGraft._draw`:
1. The draw uses the same seed `[seed, hash(G), s, c, j, W_s]`, with the same anchors as GW.
2. For each quota feature, in name order, it takes up to n bits from the stratum's source minus the drawn anchors,
   restricted to that feature's encoded bits. For a "focused" pool, that is the fold's TRAIN-fitted separating cuts.
3. It fills the rest of W_s uniformly from what is left.
4. If a fold's pool holds fewer than n cuts of a feature, all of them are taken. Each flow logs the per-fold
   availability (`[GRAFT] quota bits available`) and stores it in the provenance.
5. A stratum without a quota draws exactly as before.

Full-TRAIN availability is ct_srv_dst 14 and ct_src_dport_ltm 10 (§5 check 0), so n = 6 is reachable on full TRAIN.
The quota value 6 was fixed before the TRAIN pre-check was run. The pre-check did not change it.

**Victims are identical to GW.** They depend on the seed, the genome hash and Σq only. They do not depend on W, the
pool or the quota. Focused-neuron seeds are identical at equal W. So A/AB and GW replace the same E neurons on a
host whenever they pick the same Σq.

**Host params are verbatim from the source flow, seed included.** These are the IDS-86/88 hosts: cut E, BINARY vote
θ 0.02 rate 0.25, 2 clusters, max_neurons 250, 80b, desirability, random_3way, ids_k_folds 5. Narrower-than-host
grafts mix widths inside a cluster whose widest neuron is 80 > 64 bits. That needs worker ABI ≥ 32 (the IDS-83 fix).
ABI 34 is deployed, and `check_graft_phase` refuses the bodies below ABI 32. The Rust parity test
`mixed_width_wide_tests` now also pins the exact 32/48/64 + 80 mix, under QUAD, BINARY vote and BINARY lattice. It
passes.

**Report path.** The same as IDS-86/88:
- the GA's reported winners are the sources;
- the winning candidate is refit on full TRAIN;
- VAL recalibrates all 7 modes;
- TEST is read once, from the graft checkpoint's `test_summaries`.

## 3. Arms

| arm | what | role |
|---|---|---|
| **GW** | IDS-88 graft, already flown (7669–7673) | **control**: the adopted unswr recipe |
| **A** | (a) ladder + S floor | primary |
| **AB** | (a) + (b) quota | primary |
| B | (b) alone | **deferred**: flown only under §6's B branch |
| E | GA Neurons checkpoint of the source | reported, not in the decision |

**Why A and AB, not B (cost about 2.5 h deferred).** At GW's only T width (80), a uniform draw already puts about 5.0
ct_srv_dst and 3.6 ct_src_dport_ltm bits in a T neuron (§5 check 0). A 6/6 quota changes about 3.4 of 78 drawn bits.
So B alone is close to GW by construction, and flying it would spend multiplicity on a predicted null. The quota bites
at narrow W, so its marginal effect is measured where it matters: **AB vs A**, paired on the same ladder, victims and
seeds, where only the T draw differs. B is flown only if (a) fails and the quota still has to be judged on its own
(§6).

## 4. Hosts, seeds, n

| seed | source | paired GW | A flow | AB flow | source status |
|---|---|---|---|---|---|
| r20421 (tuning) | 7591 | 7669 | graft-only | graft-only | completed |
| r20422 (tuning) | 7592 | 7670 | graft-only | graft-only | completed |
| r20423 (tuning) | 7593 | 7671 | graft-only | graft-only | completed |
| r20424 (fresh) | 7654 | 7672 | graft-only | graft-only | completed |
| r20425 (fresh) | 7655 | 7673 | graft-only | graft-only | completed |

**Tuning vs fresh.**
- The levers come from the IDS-88 gap analysis. That analysis read the VAL and TRAIN-CV of the GW grafts on
  sources 7591–7593, and GW's TEST summary as context only.
- r20424/25 are fresh genomes for the T analysis: none of the decomposition used them.
- All seeds share one random_3way split, so "fresh" means fresh genomes, not fresh data.
- Tuning and fresh seeds are always reported separately as well as pooled. The decision rule needs both fresh seeds.

**n = 5** for the decision look. Extension to n = 10 uses r20426–30 under §6's EXTEND branch only. That needs new
E + GW hosts first, and is a separate posting.

**Cost.** 10 flows at about 1–1.5 h each, so about 11–15 h in total. They are queued seed-major: tuning seeds first,
A then AB per seed.

## 5. Pre-TEST checks

All checks must pass before any IDS-89 TEST cell is read. Any failure stops the readout until it is explained.

0. **TRAIN-only pre-check (information, run 02/12/2026).** `scripts/ids89_train_precheck.py` →
   `logs/ids/ids89/train_precheck.txt`. It uses TRAIN rows only; VAL and TEST never enter a model. It does not re-tune
   anything.
   - T contrast: 6,857 rows (Fuzzers 3,586, benign 3,271).
   - rfgain share of the v2wide T set: sbytes 21.0 %, **ct_srv_dst 19.5 %**, smeansz 17.4 %, proto 15.7 %,
     dur 14.0 %, **ct_src_dport_ltm 11.7 %**, Spkts 0.8 %. The two quota features are 2nd and 6th. They are the
     count features in every T separating set of strata_v1 and strata_v2wide. They are separating but not dominant.
   - Full-TRAIN T pool: ct_srv_dst 14 of 24 encoded bits, ct_src_dport_ltm 10 of 21.
   - Uniform-draw expectation per T neuron (ct_srv_dst / ct_src_dport_ltm): W32 1.94/1.38, W48 2.97/2.12,
     W64 4.00/2.86, W80 5.03/3.59.
   - Resolution probe, 5-fold CV of an RF on TRAIN T rows using the two count features alone, at the top-k gain cuts
     each. These are TRAIN numbers, never results.

     | k | AUC |
     |---|---|
     | 1 | 0.589 |
     | 2 | 0.628 |
     | 4 | 0.647 |
     | 6 | 0.657 |
     | all | 0.674 |

     All 7 features at full resolution reach AUC 0.798. Six cuts carry about 90 % of the count features' AUC lift
     over 0.5. The count features complement the size features; they do not replace them.
1. **Pool hashes.** Each flow's logged full-TRAIN refit pools equal the GW pins: S f28c719bf1e21277, T
   efd86e1d1f59903b. The levers do not touch the pools.
2. **Source identity.** The GA-winner genome hashes loaded through `ids_graft_source_flow` equal those its paired GW
   flow loaded.
3. **Quota-off identity on the deployed tree.**
   - The fixture goldens are in `tests/test_ids89_t_graft.py`. They were captured on a24a5c91 before the change and
     cover all 3 pools and narrow candidates.
   - `scripts/ids89_graft_dry_run.py --seed 20423 --arm GW --compare` reruns GW on the ids89 tree, TRAIN only.
   - **Pass** = the stored 7671 graft provenance is reproduced exactly: every source's pick, the whole candidate table
     at float equality, and the refit pool hashes.
   - Result: see the check-3 record at the end.
4. **Deploy check.** On the worker's tree after the merge, the graft suites pass and
   `scripts/ids89_queue_t_graft_flows.py` validates all 10 bodies (§9).

## 6. Primary metric and decision rule

**Primary cell.**
- TEST, GA `best_f1` source · `margin_val_cal`, F1, from the graft checkpoint.
- For an arm X: dF1_s = F1(X, s) − F1(GW, s); dFPR_s and dAcc_s likewise.
- A seed is **positive** only if dF1 > 0 at stored full precision. Ties, including both picking the baseline or the
  same candidate, are **not positive**.

**FPR guard (IDS-88 verbatim), per arm X.**
- **(F1)** X mean TEST FPR ≤ 0.288 %, and no more than one seed above 0.288 %.
- **(F2)** Mean paired dFPR (X − GW) ≤ +0.033 pp.
- **(F3)** No single X seed above 0.324 % (RF raw top-20's per-seed maximum, 0.3241682525100072). A breach turns
  ADOPT into "Luiz decides"; it does not mean NOT ADOPT.
- An adopt with mean dFPR > 0 is reported as "F1 +x pp at an FPR cost of +y pp (Pareto move)", never as "better on
  FPR".

**Per-arm verdict at n = 5 vs GW (the IDS-88 rule).**
- **ADOPT-eligible** needs all of: ≥ 4/5 positive including both fresh seeds, mean dF1 > 0, F1–F3, and mean
  dAcc ≥ 0.
- **EXTEND-eligible** if:
  - (i) ≥ 4/5 positive and the guard met, but a fresh seed is not positive; or
  - (ii) exactly 3/5 positive with both fresh seeds positive, mean dF1 > 0, and the guard met.
- **Luiz decides** if the only failing conditions are dAcc < 0 or an F3 breach.
- **NOT ADOPT** otherwise.

**Recipe decision.** Both arms are judged together; both are read before anything is decided.
1. **Both ADOPT-eligible.** AB is adopted only if AB beats A, paired: ≥ 3/5 seeds with dF1(AB − A) > 0, mean
   dF1(AB − A) > 0, and mean dFPR(AB − A) ≤ +0.033 pp. Otherwise A is adopted (parsimony: the quota must earn its
   code path).
2. **Only one ADOPT-eligible.** That arm is adopted.
3. **Neither ADOPT-eligible, but at least one EXTEND-eligible.** EXTEND to n = 10 for the EXTEND-eligible arms only,
   with this rule unchanged.
4. **Neither ADOPT- nor EXTEND-eligible.** GW stays. **B branch:** if AB vs A was positive on ≥ 4/5 seeds with mean
   dF1(AB − A) > 0, the quota may still help on its own, and B (5 flows, about 2.5 h) may be flown under this same rule
   vs GW. That is Luiz's call. Otherwise IDS-89 closes NOT ADOPTED.

**Multiplicity.** Two arms are each tested against GW. Under no effect, each arm's false-adopt rate is 0.125 (§6 of
IDS-88, which requires both fresh seeds). The family-wise rate is ≤ 0.23 (union bound), or about 0.20 because A and AB
share a ladder and are positively correlated. This is accepted. Both arms test the same narrow-T idea, and the adopted
recipe is one of two nested variants, not a best-of-many pick.

**At n = 10** (EXTEND only): ADOPT needs ≥ 8/10 positive with ≥ 5/7 fresh, mean dF1 > 0, the guard met, and
dAcc ≥ 0. Luiz decides at 7/10 with mean dF1 > 0 and the guard met. Anything else is NOT ADOPT.

**Reported for every seed, tuning and fresh separately and pooled:**
- the A, AB and GW picks (W_S, q_S, W_T, q_T), or "baseline";
- all 7 threshold modes, F1/FPR/accuracy, and cells;
- the quota availability per fold;
- E's GA row.

Pareto points (platt/beta) are information. The primary cell is never replaced by the best of the others.

**Secondary, information only.** Fuzzers recall inside T on TEST, per arm, from the refit genomes, if it is
measurable through the production scorer. It is never part of the decision.

## 7. Stop / extend

No flow is stopped (IDS is never stopped). "Stop" means the readout closes.

Readout order:
1. Checks 0, 3 and 4 complete, then the deploy.
2. The 6 tuning flows complete. Checks 1 and 2 are read from each, and their TEST cells are read once each, as a
   **provisional n = 3 read, labelled tuning-only**. There is no decision and no ordering of A, AB or GW at n = 3.
3. The 4 fresh flows complete, with checks 1 and 2, then TEST.
4. The decision at n = 5.

After the n = 3 read, §6 may not be amended except to repair a failed check.

## 8. What will NOT be claimed

- **Not "beats RF raw"** unless mean TEST F1 > 95.81 at FPR ≤ 0.288. It is not expected.
- **Not a T-recall result as the headline.** T recall is a mechanism read, information only.
- **Not a per-lever attribution beyond AB vs A.** There is no B arm unless the B branch fires, and no S-floor-only arm.
  The S floor's effect is confounded with (a) and is never claimed separately.
- **Not a GA result.** The arm is still "E plus a post-GA graft".
- **No VAL or CV number as a result**, and never the best of the 7 × 5 TEST cells.
- **No transfer** to unswt, cicids or ciciot.

## 9. Selection, leakage and deploy notes

**TRAIN only:** pools (per fold and refit), the quota's group bits (pool ∩ feature), victims, draws, the (W, q)
selection and the refit. The held-out fold never enters its own pool, so it never enters the quota's cuts either.

**No VAL in selection.** VAL only recalibrates the 7 threshold modes after the refit (Luiz 22/11). The ladder, the
floor, the quota features and n = 6 are recipe-level choices. They apply identically to every seed.

**Where the code lives, and why Python.** The quota is part of the graft's genome construction: which bit indices a
new focused neuron connects to. That is orchestration, the same as the existing focused draw, victim choice and
(W, q) selection, which are all Python by design (docs/ids_focused_graft_phase_design.md §3.4). It runs once per
candidate × fold × focused neuron (a few hundred numpy draws), not in a training or scoring loop. Every genome it
builds is trained and scored by the unchanged Rust evaluator. Moving it to Rust would duplicate the seeded draw in two
languages for no speed gain. So it is not a "Python shortcut for a Rust operation".

**Code.** Branch `ids89-t-graft` from `controller-grid-orchestrator-unification` a24a5c91:
- `graft_settings.py`: the `feature_quota` field. It is absent from `to_dict()` when unset, so IDS-86/87/88 settings
  dicts and resume partials are unchanged. It is validated: one dict per stratum, ints ≥ 1, and every width of a quota
  stratum ≥ anchor_bits + Σn.
- `params.py`: `ids_graft_feature_quota` in KNOWN_PARAMS.
- `graft_strata_map.py`: `quota_groups`. It refuses features that are not encoded, and anchor features.
- `IdsEvaluatorFactory.py`: wiring.
- `focused_graft.py`: the draw.
- `graft_strategy.py`: the availability log and provenance.
- Tests: `tests/test_ids89_t_graft.py`.
- Rust: `mixed_width_wide_tests.rs`, test only.
- Scripts: `scripts/ids89_*`.
- **No wheel change, no ABI bump.**

**Deploy (Luiz, at worker idle).**
1. Fast-forward the main tree: `git merge --ff-only ids89-t-graft`. Its HEAD is a24a5c91, an ancestor.
2. Restart the worker. This is Python only: **no** `worker_swap.py` and no maturin.
3. Run the graft suites and the queue dry run from the main tree.

## 10. Review record (before freeze)

Pending: experiment-design review.

## Check-3 record

Pending: `scripts/ids89_graft_dry_run.py --seed 20423 --arm GW --compare` (running 02/12/2026).
