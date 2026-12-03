# IDS-89: T-stratum graft levers on GW (unswr), preregistration

Status: **FROZEN** (Luiz 02/12/2026 ~23:10 EST: "freeze IDS-89"; deployed on worker 23471, merge 2ef4f8a1). READY 02/12/2026. The experiment-design review is applied (§10). Checks 0 and 3 PASS. Nothing has
been posted, and no TEST cell of any IDS-89 graft exists. Luiz approved the two levers on 02/12/2026; he freezes this
document with the commit that replaces READY with FROZEN.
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
- **(a) Width ladder.** T at 32/48/64/80. Narrower T neurons observe fewer cuts, so T rows collide on shared
  addresses more often. This coarser partition is the generalization mechanism; whether it helps Fuzzers-T recall is
  what is being tested. The S floor drops from 80 to 56, because 6 of GW's 17 distinct source
  picks sit on the S floor of 80.
- **(b) Per-feature quota.** Every T focused neuron holds at least 6 TRAIN-selected cuts of each of the two count
  features common to every T separating set, ct_srv_dst and ct_src_dport_ltm. A uniform draw from the 219-bit T source
  gives a 32-bit neuron about 1.9 and 1.4 such bits (§5 check 0). The quota gives 6 and 6.

Together, these recover part of GW's Fuzzers-T recall gap at about GW's FPR.

**Expected on TEST, paired with the same seed's GW.** About 0 to +0.10 pp F1, and FPR within ±0.02 pp. This is
information only; magnitude is not the gate. T has only ~6.9 k TRAIN contrast rows (3,586 Fuzzers). Even a large
T recall gain moves overall F1 by a fraction of the 0.21 pp gap.

**Known risk (selection).** The parsimony order (`tie_key`: largest active W ascending, then Σq) puts the new
narrow-T and S56 candidates ahead of GW's. So `one_se` can move A/AB's pick to a cheaper candidate that is worse on CV.
A searches a superset of GW's grid, but it is not guaranteed to do at least as well as GW on CV or TEST. Each pick's
CV mean, and the CV mean of GW's pick, are reported for every source.

**Power.** IDS-88's paired dF1 SD across its 5 seeds was about 0.078 pp. At a true +0.05 pp (p ≈ 0.74 per seed), the
n = 5 rule adopts about half the time. A NOT ADOPT is not evidence of no effect.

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
| B | (b) alone | not flown in IDS-89 (§6 step 4) |
| E | GA Neurons checkpoint of the source | reported, not in the decision |

**Why A and AB, not B (cost about 2.5 h deferred).** At GW's only T width (80), a uniform draw already puts about 5.0
ct_srv_dst and 3.6 ct_src_dport_ltm bits in a T neuron (§5 check 0). A 6/6 quota changes about 3.4 of 78 drawn bits.
So B alone is close to GW by construction, and flying it would spend multiplicity on a predicted null. The quota bites
at narrow W, so its marginal effect is measured where it matters: **AB vs A**, paired on the same ladder, victims and
seeds, where only the T draw differs. B is not flown in IDS-89; see §6 step 4.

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
- r20424/25 are fresh for the T analysis: no VAL or TRAIN-CV decomposition read them. Two things from them did inform the motivation. First, the S-floor lever counts GW's distinct source picks over all 5 flows, 7672/7673 included ("6 of 17"); those picks are TRAIN-CV selections, not outcomes. Second, the pooled GW TEST mean (95.602) includes their TEST cells. Neither is a leak into A/AB selection. Both mean "fresh" is weaker than in IDS-88, so the decision rule's need for both fresh seeds is protection against tuning, not a clean replication.
- All seeds share one random_3way split, so "fresh" means fresh genomes, not fresh data.
- Tuning and fresh seeds are always reported separately as well as pooled. The decision rule needs both fresh seeds.

**n = 5** for the decision look. Extension to n = 10 uses r20426–30 under §6's EXTEND branch only. That needs new
E + GW hosts first, and is a separate posting.

**Cost.** 10 flows at about 1–1.5 h each, so about 11–15 h in total. They are queued seed-major: tuning seeds first,
A then AB per seed.

## 5. Pre-TEST checks

All checks must pass before any IDS-89 TEST cell is read. Any failure stops the readout until it is explained.

0. **TRAIN-only pre-check (information, run 02/12/2026).** `scripts/ids89_train_precheck.py` →
   `logs/ids/ids89/train_precheck.txt`. It uses TRAIN rows only; VAL and TEST never enter a model. It did not change the ladder, the quota features
   or n = 6. The evidence that n = 6 came first is file timestamps only (tests 20:30, pre-check output 20:32, one
   commit), not git history. It did inform the arm set: §3 defers B on its W=80 uniform-draw numbers. That is a
   TRAIN-only design input, recorded here as such.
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
     over 0.5. At the low-FPR end they carry less: Fuzzers recall at 1 % within-T FPR is 0.016 with 6 cuts against
     0.044 with all cuts, and at 5 % it is 0.112 against 0.128. These numbers describe the probe; n = 6 was not chosen
     from them. The count features complement the size features; they do not replace them.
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
   - **PASS (02/12/2026).** See the check-3 record at the end.
4. **Deploy check.** On the worker's tree after the merge, the graft suites pass and
   `scripts/ids89_queue_t_graft_flows.py` validates all 10 bodies (§9).
5. **Subset identity (in-flow, free).** For every source whose paired GW flow searched the same genome, A's and AB's
   fold-CV rows for GW's 39 coarse candidates equal GW's table at float equality. For AB, this covers the candidates
   with q_T = 0; for A, it covers all 39. A mismatch fails the flow, as in check 3.

## 6. Primary metric and decision rule

**Primary cell.**
- TEST, GA `best_f1` source · `margin_val_cal`, macro F1 (the same column as IDS-88 §6), from the graft checkpoint.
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
0. **"Luiz decides" arms.** An arm whose only failures are dAcc < 0 or an F3 breach goes to Luiz first. If he
   accepts it, it counts as ADOPT-eligible in steps 1–2. If he declines it, it counts as NOT ADOPT. Steps 1–4 are
   applied only after every such arm is resolved.
1. **Both ADOPT-eligible.** AB is adopted only if AB beats A, paired: ≥ 4/5 seeds with dF1(AB − A) > 0 (≥ 8/10 at
   n = 10), mean dF1(AB − A) > 0, and mean dFPR(AB − A) ≤ +0.033 pp. Ties, including a seed where AB and A pick the
   same candidate with q_T = 0 (identical genomes), are not positive. Under no quota effect this step adopts AB with
   probability ≤ 0.19 at n = 5. Otherwise A is adopted (parsimony: the quota must earn its
   code path).
2. **Only one ADOPT-eligible.** That arm is adopted.
3. **Neither ADOPT-eligible, but at least one EXTEND-eligible.** EXTEND to n = 10 for the EXTEND-eligible arms only. The per-arm verdict at n = 10 uses the "At n = 10"
   rule below. Steps 0–2 then apply unchanged, with step 1's n = 10 threshold. If only one arm extended, the other
   keeps its n = 5 verdict. An AB-vs-A comparison then exists only on the 5 shared seeds and is reported as
   information.
4. **Neither ADOPT- nor EXTEND-eligible.** GW stays. IDS-89 closes NOT ADOPTED. If AB vs A was positive on ≥ 4/5
   seeds with mean dF1(AB − A) > 0, this is recorded as information: it happens 0.19 of the time under no effect. Any
   follow-up, including B, needs its own prereg. §3 predicts B ≈ GW at W = 80, so B is not the natural follow-up. A
   ladder-without-floor arm, which separates the T ladder from the S floor, would be.

**Multiplicity.** Two arms are each tested against GW. Under no effect, each arm's sign-part false-adopt rate is
0.125 (IDS-88 §6 table), before the FPR guard. Across two arms the family-wise rate is at most 0.25 by the union bound,
and 0.234 if the arms were independent. A and AB share victims, S draws and the ladder, so they are positively
correlated, and the true rate lies between 0.125 and 0.234. This is accepted: both arms test one narrow-T idea, and the
recipe chosen is one of two nested variants, not a best-of-many pick.

**At n = 10** (EXTEND only): ADOPT needs ≥ 8/10 positive with ≥ 5/7 fresh, mean dF1 > 0, the guard met, and
dAcc ≥ 0. Luiz decides at 7/10 with mean dF1 > 0 and the guard met. Anything else is NOT ADOPT.

**Reported for every seed, tuning and fresh separately and pooled:**
- the A, AB and GW picks (W_S, q_S, W_T, q_T), or "baseline";
- all 7 threshold modes, F1/FPR/accuracy, and cells;
- the quota availability per fold;
- each source's picked-candidate CV mean and GW's on the same source (the one_se movement, §1 known risk);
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
selection and the refit. The held-out fold never enters its own pool, so it never enters the quota's cuts either. Shared with GW and not new:
encoder cuts (info_gain_mc) are fitted on full TRAIN, so each fold's CV knows cut positions fitted with its held-out
fold included. That is TRAIN-internal, never VAL or TEST.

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

Experiment-design reviewed the DRAFT (b990d93c) on 02/12/2026: CHANGES-NEEDED, document only (no leak found; A + AB
arm choice sound). The 14 edits were applied verbatim:
1. §4 fresh-seed honesty (7672/7673 picks and the pooled GW TEST mean informed the motivation).
2. §5 check 0: what the pre-check did and did not inform (arm set yes; ladder, features, n no; timestamp evidence).
3. §5 check 0: the low-FPR recall caveat on "6 cuts ≈ 90 %".
4. §1 lever (a): the address-space wording.
5. §1: known one_se selection risk + power statement.
6. §5 check 5: subset identity vs GW's 39 coarse candidates.
7. §6 multiplicity: 0.125 per arm, ≤ 0.25 union bound, 0.234 independent.
8. §6 step 1: AB over A needs ≥ 4/5 (≥ 8/10 at n = 10), ties not positive.
9. §6 step 0: "Luiz decides" arms resolved first.
10. §6 step 3: the n = 10 path defined.
11. §6 step 4 / §3: no B branch in IDS-89.
12. §6: macro F1 named.
13. §9: the shared encoder-cut caveat.
14. §6: one_se movement reported per source.

## Check-3 record

Committed before any IDS-89 flow is posted.

- Ran `scripts/ids89_graft_dry_run.py --seed 20423 --arm GW --compare` on the ids89 tree (b990d93c), 02/12/2026
  20:35–20:55 EST, TRAIN only, `nice 10`, `RAYON_NUM_THREADS=4`.
- It used the GW flow 7671's own params, verbatim. The quota is absent, so this is the quota-off path.
- Log: `logs/ids/ids89/check3_GW_20423.txt`. Provenance: `dry_GW_20423.json`.

```
source        stored (7671)       dry run (ids89 tree)  whole candidate table
best_ce       S80q100 T80q64      S80q100 T80q64        IDENTICAL
best_acc      S104q100            S104q100              IDENTICAL
best_f1       S104q100            S104q100              IDENTICAL
best_fitness  S104q100            S104q100              IDENTICAL
best_fpr      S80q84              S80q84                IDENTICAL
pool S f28c719bf1e21277 MATCH    pool T efd86e1d1f59903b MATCH
CHECK 3 (GW identity vs flow 7671): PASS
```

The fixture goldens of `tests/test_ids89_t_graft.py` cover the other pools and narrow candidates. The graft suites
pass on the ids89 tree: unit + flag-off + e2e + IDS-89, 73 tests.

## Read (n = 5, 03/12/2026)

All 10 flows (7674–7683) completed 03/12/2026 (last 7683 at 16:31 UTC = 11:31 EST). Read from the read-only DB with
`scripts/ids89_readout.py` (full output `logs/ids/ids89/readout_n5.txt`, checks `logs/ids/ids89/pool_hash_check.txt`).
§1–§9 unchanged.

**Pre-TEST checks.**
- Check 1 (pool hashes): **PASS**, 10/10. Every A/AB flow's stored full-TRAIN refit pools
  (graft provenance `pools_all.hash_with_anchors`) are S f28c719bf1e21277 / T efd86e1d1f59903b (GW 7669–7673 also match).
- Check 2 (source identity): **PASS**, 10/10. All 5 source GA-winner hashes per flow equal the paired GW flow's, and
  source_flow is the §4 source.
- Check 5 (subset identity, information): every GW CV row present in the arm's table is float-identical (metrics and
  per-fold), A 1,479/1,479 and AB 445/445 (AB: q_T = 0 rows only). The GW rows absent from an arm's table are all
  fine-pass rows (q off the coarse ladder) that the arm's own fine pass did not visit.

**Primary cell: TEST, graft best_f1 · margin_val_cal (macro F1), %, full precision.**

| seed | GW F1 / FPR | A F1 / FPR | AB F1 / FPR | dF1 A | dF1 AB | dFPR AB | dAcc AB |
|---|---|---|---|---|---|---|---|
| 20421 (tune) | 95.6114 / 0.2330 | 95.6114 / 0.2330 (= GW genome) | 95.7256 / 0.2599 | 0 | +0.1142 | +0.0269 | +0.0114 |
| 20422 (tune) | 95.5931 / 0.2815 | 95.5931 / 0.2815 (= GW genome) | 95.5952 / 0.2356 | 0 | +0.0021 | −0.0459 | +0.0069 |
| 20423 (tune) | 95.5794 / 0.2776 | 95.5314 / 0.2769 | 95.6666 / **0.3373** | −0.0480 | +0.0872 | +0.0597 | +0.0032 |
| 20424 (fresh) | 95.5624 / 0.2231 | 95.5624 / 0.2231 (= GW genome) | 95.5582 / 0.2625 | 0 | −0.0042 | +0.0394 | −0.0063 |
| 20425 (fresh) | 95.6646 / 0.2868 | 95.6646 / 0.2868 (= GW genome) | 95.6072 / 0.2815 | 0 | −0.0574 | −0.0053 | −0.0069 |

| arm | positive | mean dF1 tune / fresh / pooled | mean dFPR pooled | mean dAcc pooled | mean F1 / FPR | F1 guard | F2 | F3 |
|---|---|---|---|---|---|---|---|---|
| A | 0/5 (0/3, 0/2) | −0.0160 / 0 / −0.0096 | −0.0001 | −0.0013 | 95.5926 / 0.2603 | PASS | PASS | PASS |
| AB | 3/5 (3/3, 0/2) | +0.0678 / −0.0308 / +0.0284 | +0.0150 | +0.0016 | 95.6306 / 0.2753 | PASS (1 seed > 0.288) | PASS | **BREACH** r20423 0.337292 > 0.324168 |

AB − A paired: dF1 +0.1142, +0.0021, +0.1352, −0.0042, −0.0574 → 3/5, mean +0.0380; mean dFPR +0.0151.

**Verdict (§6, mechanical).**
- **A: NOT ADOPT.** 0/5 positive (4 seeds pick GW's own genome, a tie), mean dF1 < 0. Not ADOPT-, EXTEND- or
  Luiz-decides-eligible.
- **AB: NOT ADOPT.** 3/5 positive, but both fresh seeds non-positive: ADOPT needs ≥ 4/5 incl. both fresh; EXTEND (i)
  needs ≥ 4/5; EXTEND (ii) needs both fresh positive. The F3 breach (r20423) would only route to "Luiz decides" if it
  were the sole failure; it is not.
- **Recipe: step 4.** Neither arm is ADOPT- or EXTEND-eligible → **GW stays; IDS-89 closes NOT ADOPTED.** AB − A is
  3/5, so the step-4 information clause (≥ 4/5) does not fire.
- Pattern: every AB gain is on the 3 tuning seeds (+0.068 mean), the 2 fresh seeds are negative (−0.031 mean), and AB's
  pooled FPR is +0.015 pp. Per §1, a NOT ADOPT is not evidence of no effect.

**Picks, best_f1 source** (W_S q_S / W_T q_T; T absent = q_T 0; CV F1 % of the pick, TRAIN 5-fold):

| seed | GW | A | AB |
|---|---|---|---|
| 20421 | S104q100 (95.7453) | S104q100 (= GW) | S104q88 T80q32 (95.7872) |
| 20422 | S104q80 T80q64 (95.8207) | = GW | S96q88 (95.8035) |
| 20423 | S104q100 (95.7899) | S104q84 T64q32 (95.7699) | S128q56 T80q32 (95.8434) |
| 20424 | S104q56 T80q32 (95.8490) | = GW | S88q48 T80q32 (95.8205; GW's pick in AB's table 95.8455) |
| 20425 | S80q76 T80q64 (95.8256) | = GW | S80q76 T80q64 (95.8481, quota draw) |

No pick is baseline. A uses a narrow T (64) on one best_f1 source only (r20423), where one_se moved it to a candidate
with a lower CV than GW's (the §1 known risk). AB picked T48/T64 on 2 of 25 sources and never on best_f1. All 5
sources per seed, with each pick's CV and GW's pick's CV, are in `readout_n5.txt`.

**Cells (logical, best_f1 refit):** GW 1.472 / 1.269 / 1.463 / 1.358 / 1.122 M; A 1.472 / 1.269 / 1.326 / 1.358 /
1.122 M; AB 1.411 / 1.410 / 1.469 / 1.303 / 1.214 M.

**All decode modes** (these are 2-cluster flows, so the 10 margin/argmax modes, margin_val_cal = the val_cal analogue),
pooled mean F1 / FPR %, information only:

| mode | GW | A | AB |
|---|---|---|---|
| argmax / margin_fixed0 | 95.596 / 0.280 | 95.589 / 0.279 | 95.608 / 0.276 |
| margin_train_cal / train_f1 | 95.597 / 0.276 | 95.585 / 0.277 | 95.605 / 0.270 |
| argmax_platt | 94.000 / 0.082 | 94.001 / 0.082 | 93.926 / 0.082 |
| argmax_beta | 94.978 / 0.157 | 94.980 / 0.154 | 95.004 / 0.146 |
| argmax_classnorm | 86.052 / 2.851 | 86.117 / 2.834 | 85.637 / 2.964 |
| margin_classnorm | 95.326 / 0.346 | 95.318 / 0.336 | 95.343 / 0.281 |
| margin_val_f1 / val_cal | 95.602 / 0.260 | 95.593 / 0.260 | 95.631 / 0.275 |

Per-seed, per-mode F1/FPR/acc and the tuning/fresh split are in `readout_n5.txt`.

**Quota availability (AB, 5 folds + full TRAIN):** ct_src_dport_ltm 9–10, ct_srv_dst 13–14 on every fold of every
seed, so n = 6 was always reachable.

**E's GA row (source, TEST best_f1 · margin_val_cal):** F1 95.3662 / 95.4661 / 95.2617 / 95.3388 / 95.3444,
FPR 0.2776 / 0.2566 / 0.2697 / 0.2579 / 0.2835.

Not claimed (§8): no "beats RF raw" (no arm's mean exceeds 95.81), no per-lever attribution, no transfer.

## Decision (Luiz 03/12/2026 ~15:00 EST): AB ADOPTED by overrule

**The frozen rule's verdict stands as recorded in the Read section: NOT ADOPT (§6 step 4).** This is an overrule
by Luiz, not a rule outcome. §1–§9 and the Read section are unchanged.

**Numbers it rests on (TEST, graft best_f1 · margin_val_cal, macro F1, n = 5, from the Read section).**
- AB mean F1 / FPR **95.631 / 0.275**; GW **95.602 / 0.260**. Mean dF1 (AB − GW) +0.0284 pp, mean dFPR +0.0150 pp.
- AB positive on **3/5** seeds (3/3 tuning, **0/2 fresh**: r20424 −0.0042, r20425 −0.0574).
- F3 breach: **r20423 AB FPR 0.337 > 0.324** (RF raw top-20 per-seed maximum).
- AB mean FPR 0.275 is within F1 (≤ 0.288) and F2 (+0.015 ≤ +0.033).

**Luiz's reasoning.**
1. AB r20421 (95.7256) is the first WNN seed above 95.7 on unswr.
2. AB's mean F1 is higher than GW's (95.631 vs 95.602).
3. AB's mean FPR (0.275) is below every classical comparator's on the same TEST (RF raw top-20 0.288, RF 64b 0.380,
   XGB 64b 0.417, XGB raw top-20 0.427).

**Consequence.** AB (T ladder [32, 48, 64, 80] + S floor 56 + T quota ct_srv_dst 6 / ct_src_dport_ltm 6, on
strata_v2wide) replaces GW as **the unswr graft recipe**. Reporting language: "adopted by author decision against a
pre-registered rule that did not adopt it"; the gain is a Pareto move (F1 +0.028 pp at FPR +0.015 pp), never
"better on FPR" than GW. The §8 non-claims still apply.

## Amendment 1 (03/12/2026): n = 10 confirmation read, AB vs GW on r20426–30

Committed **before any r20426+ TEST cell exists or is read** (the first r20426 host, flow 7684, was queued
03/12/2026 14:18 EST and is still in its grid phase at this commit).

**Why not §6's n = 10 clause verbatim.** §6's "At n = 10" rule is the EXTEND path to an adopt decision. AB was never
EXTEND-eligible, and the adopt decision has already been taken by overrule. Applied mechanically it could not ADOPT
anyway (fresh = r20424–30 with 0/2 already, so ≥ 5/7 fresh needs 5/5 new seeds positive, and the r20423 F3 breach
stands). So this is a **confirmation read, report-only**: it says whether the sign of the overrule holds at n = 10.
It does not re-decide the recipe; any change after it is Luiz's call.

**Flows.** Per new seed s ∈ {20426, …, 20430}:
- host H_s = the IDS-86 fresh-host clone of 7655 (E grid → GA Neurons → in-flow G graft), seed s only
  (`scripts/ids90_queue_host.py`, name `IDS86-G-…-cutE-r{s}`);
- GW_s and AB_s = graft-only on H_s, bodies as IDS-88 / IDS-89 (graft keys verbatim from the r20425 pair 7673 /
  7683, source → H_s). Same §5 checks 1, 2 and 5 per flow; any failure holds the read until explained.

**Primary cell.** Identical to §6: TEST, GA best_f1 source · margin_val_cal, macro F1, from the graft checkpoint;
dF1_s = F1(AB, s) − F1(GW, s), dFPR_s and dAcc_s likewise; positive = dF1 > 0 at full precision, ties not positive.

**What is reported (all of it, nothing else decides):**
1. **Sign.** Positive count on the 5 new seeds, on the 7 fresh seeds (r20424–30) and on all 10.
2. **Effect and CI.** Mean dF1 over n = 10 with its two-sided 95 % paired-t CI (t₉ = 2.262 × SD / √10); also the
   fresh-only (n = 7) mean, and tuning (n = 3) vs fresh separately.
3. **FPR.** AB and GW mean TEST FPR over n = 10, mean dFPR with its 95 % paired-t CI, and the guard status
   (F1 mean ≤ 0.288 % with ≤ 1 seed above; F2 mean dFPR ≤ +0.033 pp; F3 count of seeds > 0.324 %), each as
   PASS/BREACH, information only.
4. Mean dAcc, the picks per source, the one_se CV movement and cells, as §6.

**How it is read (fixed now).**
- **"Sign holds"** = mean dF1 at n = 10 > 0. **"Confirmed"** additionally needs the 95 % CI lower bound > 0. Expected
  from the n = 5 SD (0.071): the CI half-width is about ±0.05 pp, so an effect of +0.03 pp will most likely read
  "sign holds, not confirmed" (IDS-90 §1, power 0.21). That outcome is not evidence of no effect.
- **"Sign does not hold"** = mean dF1 at n = 10 ≤ 0. It is reported as "the overrule is not supported at n = 10"
  and goes to Luiz. Nothing reverts automatically.
- The FPR line is reported in the same words whatever the F1 outcome; an n = 10 F1–F3 breach is stated, never
  waived.
- **Timing.** Per-seed cells may appear in the hourly tick as they land (the standard tick practice). No
  confirmation statement is made until all 10 AB/GW pairs are complete. After the first r20426+ TEST cell is read,
  this amendment may not change except to repair a failed check.
- Host by-products (E and G at n = 10) are paper statistics; they are not part of this read.
