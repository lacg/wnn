# IDS-88: G-wide (wider separating pools for the unswr focused graft), preregistration (DRAFT, 01/12/2026)

Status: **DRAFT**. Luiz approved drafting on 01/12. Nothing has been posted, and no TEST cell of any G-wide graft exists.
Two things freeze this document: Luiz's decision on the open items in §10, and the commit that removes "DRAFT".
From then on, every change goes in a dated amendment at the end.

**What changes vs IDS-86, and nothing else.** IDS-86's frozen graft procedure is G (docs/ids86_focused_graft_prereg.md
§2 and Amendment 1), adopted for unswr by Luiz on 01/12. G-wide changes exactly one input: the strata map.

| | G (IDS-86) | G-wide (IDS-88) |
|---|---|---|
| map | `strata_v1` | `strata_v2wide` |
| separating feature sets | two greedy 3-feature sets per stratum | one 7-feature set per stratum |

Everything else is G, byte for byte. That covers the strata rules, anchors, bit rule, ladder, search, selection,
FPR margin, victims, seeds and refit. The queue script enforces it: a body is refused if any `ids_graft_*` key other
than the map differs from its paired IDS-86 G flow.

Evidence: `docs/ids_graft_gap_to_rf_raw.md` §2 probe G and §2a ("wide7"), on VAL and TRAIN-CV only; TEST was never
scored.

Vocabulary follows CLAUDE.md:
- TRAIN = fit, plus the 5-fold CV that selects the graft;
- VAL = tuning (threshold calibration, and the VAL analyses that chose the feature sets);
- TEST = report, touched once.

## 1. Hypothesis

**Claim.** G's S pool has no dmeansz and no ct_src_dport_ltm bits. IDS-85 found the best single Fuzzers-S bits in
dmeansz. Widening each stratum's separating set to 7 features puts those bits into the focused neurons. That recovers
part of G's remaining Fuzzers-S recall gap to RF raw, at about G's FPR.

**What carries it (TRAIN-CV, leave-one-feature-out).** The gain comes from dmeansz and ct_src_dport_ltm in S. Dropping
either one removes the gain: −0.009 / −0.012 vs strata_v1, where the full wide7 is +0.054. dur and Spkts are about
neutral. The T pool barely changes: it gains 7 dur bits, 3 Spkts and 1 proto.

**Measured, at G's own (W, q) picks.** These come from 3 tuning genomes × 3 graft draws and are not re-searched:

| partition | dF1 vs G | wins | dFPR vs G |
|---|---|---|---|
| VAL | +0.167 | 9/9 | +0.020 pp mean (0.273 → 0.293), max draw 0.366 |
| VAL, best F1 at FPR ≤ 0.288 | +0.154 | 9/9 | |
| TRAIN-CV | +0.054 | 9/9 (per genome +0.054 / +0.054 / +0.053) | +0.010 pp |

**Expected on TEST, paired with the same host's G.**
- F1: about +0.05 to +0.15 pp. The TRAIN-CV/VAL ratio is 0.32, and G − E was about 1:1 from VAL to TEST.
- FPR: up by about +0.01 to +0.02 pp, staying under 0.288.

This is information only. Magnitude is not the gate.

**Not expected.** T is not touched. Mean TEST F1 > 95.81 (RF raw) is not expected. The realistic claim is "nearer RF
raw F1 at lower FPR".

## 2. Frozen procedure

The procedure is IDS-86 §2 plus Amendment 1, verbatim, except one key:

```
ids_graft_strata_map        strata_v2wide            (src/wnn/ids/graft_strata/strata_v2wide/unsw-nb15.json)
```

Every other `ids_graft_*` key equals IDS-86 G:
- `ids_graft_strata` ["S","T"], `rfgain80_v1`;
- widths [[80..160/8],[80]], qs [[0,16,32,64,100],[0,32,64]];
- `coarse_fine` [[80,120,160],[80]], refine [true,false], fine step 8 / radius 3;
- `one_se`, `fpr_margin` 0.00033, `random_lastcopy_v1`, `focused`, anchor_bits 2;
- seed = flow seed.

The values are imported from `scripts/ids86_queue_graft_flows.py`, the single source of the IDS-86 procedure.

**strata_v2wide** keeps strata_v1's strata and anchors, and replaces the feature sets:

| stratum | rule | feature set (one) |
|---|---|---|
| S | sttl==254 & ct_state_ttl==1, Fuzzers vs benign | sbytes, Spkts, ct_srv_dst, smeansz, dmeansz, ct_src_dport_ltm, dur |
| T | sttl==254 & ct_state_ttl==2, Fuzzers vs benign | sbytes, smeansz, ct_srv_dst, ct_src_dport_ltm, proto, Spkts, dur |

- Anchors are `sttl`, `ct_state_ttl`, `dttl` (14 bits).
- Victims and focused draws use IDS-86's seed formulas. Victims do not depend on the pool, so G-wide and G replace the
  **same** E neurons on a host. The focused-neuron RNG seeds are also identical; only the pool they draw from differs.

**Full-TRAIN refit pools (pinned).** Hash = `SeparatingBitSelector.pool_hash(pool ∪ anchors)`, the IDS-86 convention.

| stratum | bits | composition (separating) | pool hash |
|---|---|---|---|
| S | 205 + 14 = 219 | sbytes 99, smeansz 57, dur 19, dmeansz 12, Spkts 10, ct_srv_dst 6, ct_src_dport_ltm 2 | **f28c719bf1e21277** |
| T | 205 + 14 = 219 | sbytes 106, smeansz 64, ct_srv_dst 14, ct_src_dport_ltm 10, dur 7, Spkts 3, proto 1 | **efd86e1d1f59903b** |

- The pins were reproduced through the production map file (check 1, §5).
- The source is 219 bits for both strata, so every reachable width fits: S max 160, T 80.
- A flow's refit pools must reproduce these hashes. If they do not, the run is invalid until explained.
- Per-fold pools are logged but not pinned.

**Host params are verbatim from the source flow, seed included.** They are the IDS-86 host settings: cut E, BINARY
vote θ 0.02 rate 0.25, 2 clusters, max_neurons 250, 80b, desirability, random_3way, ids_k_folds 5. The worker must be
ABI ≥ 32. ABI 34 is deployed, and the bodies are validated at ABI 34.

**Report path.** The same as IDS-86:
- the GA's reported winners are the sources;
- the winning candidate is refit on full TRAIN;
- VAL recalibrates all 7 modes;
- TEST is read once, from the graft checkpoint's `test_summaries`.

If G-wide's CV pick is the baseline, its row equals E's GA row. That is a valid outcome, and it counts as "not better
than G" unless G also picked the baseline.

## 3. Arms

| arm | what | role |
|---|---|---|
| **G** | IDS-86 graft (strata_v1), already flown | **control**: the adopted unswr recipe |
| **GW** | G-wide graft (strata_v2wide) on the same source winners | **primary arm** |
| E | GA Neurons checkpoint of the source | reported, not in the decision |
| RA / RW | IDS-86's anchored-random and random controls | reported from IDS-86 as-is, **not re-flown** |

**Pairing is exact.** GW and G share:
- the host GA winners;
- the victims and draw seeds;
- the candidate ladder and the selection rule.

They differ only in the separating-bit pool. That is the only thing the hypothesis is about.

**Why RA and RW are not needed.**
- `FocusedGraft._source_bits` reads the stratum pool only for `pool=focused`. RA and RW draw from every encoded bit.
  Victims, the candidate grid, the selection and the seeds do not depend on the map's feature sets.
- So an RA or RW flow under strata_v2wide would be **bit-identical** to IDS-86's RA or RW flow on the same source:
  7646/7647, 7649/7650, 7652/7653, and the later r20424-25 controls.
- Re-flying them would add flow-hours and no information. Their IDS-86 rows are reported next to GW unchanged.

**Why there is no S-only arm.** An S-only arm (v2wide S with v1 T) would split the S and T contributions. It is not
needed for the adopt decision, and TRAIN-CV already attributes the gain to S. It is not flown, and §7 does not claim a
per-stratum split.

## 4. Hosts, seeds, n

| seed | source (E GA winners) | paired G | GW flow | status of source |
|---|---|---|---|---|
| r20421 | 7591 | 7645 (graft-only) | graft-only, src 7591 | completed |
| r20422 | 7592 | 7648 (graft-only) | graft-only, src 7592 | completed |
| r20423 | 7593 | 7651 (graft-only) | graft-only, src 7593 | completed |
| r20424 | 7654 (E + G in-flow) | 7654's graft phase | graft-only, src 7654 | running since 01/12 15:13 EST |
| r20425 | 7655 (E + G in-flow) | 7655's graft phase | graft-only, src 7655 | queued after 7654 |

**Tuning seeds vs fresh seeds. The tuning results are NOT clean.**
- r20421-23 (sources 7591-7593) are the tuning genomes. The two feature sets were chosen on their VAL (IDS-85 and
  IDS-86 decompositions, and the `ids_graft_gap_widepool` VAL probe), plus a TRAIN-CV leave-one-out on the same
  genomes.
- A positive TEST delta on these seeds is partly expected by construction: the features were picked because they
  helped these genomes.
- r20424-25 are fresh genomes: no G-wide analysis touched them.
- The VAL partition is shared by every seed (one random_3way split). So "fresh" means fresh genomes, not fresh data.
  The recipe-level choice still used VAL. TEST was never used by anything, so TEST is the clean partition for every
  seed.
- Tuning and fresh seeds are always reported separately as well as pooled, and the decision rule (§6) needs the fresh
  seeds.

**n = 5 for the decision look** (3 tuning + 2 fresh). Extension to n = 10 uses r20426-30:
- These are new E + graft(G) hosts, the same hosts IDS-86's own extension would use.
- Each also gets one GW graft-only flow.
- Only under §6's EXTEND branch.

**Cost.**
- A graft-only flow takes about 20–40 min (IDS-86 G: 21–37 min).
- The 3 tuning GW flows take about 2 h.
- The 2 fresh GW flows take about 1 h after 7655 completes. Its estimate is about 15 h after 7654, so roughly 02/12
  evening EST.

## 5. Pre-TEST checks

All checks must pass before any GW TEST cell is read. Any failure stops the readout until it is explained.

1. **Pool-hash reproduction on full TRAIN. PASS (01/12/2026).**
   - Ran `scripts/ids88_pool_hash_check.py` through the production path: `IdsEvaluatorFactory.load` with the GW body's
     params, then `GraftStrataMap.load("strata_v2wide")`, then `SeparatingBitSelector` rfgain80_v1 on all TRAIN rows.
   - S f28c719bf1e21277 MATCH, T efd86e1d1f59903b MATCH.
   - Control: strata_v1 re-derived on the same load reproduces the IDS-86 pins 1180d782c0bca6f9 / a6f74fe963453ab5.
   - Log: `logs/ids/ids88/pool_hash_check.txt`.
2. **Flow-side pins and source identity.** These are read from each GW flow's worker log before its TEST cell.
   - The refit pool hashes logged by the flow equal the §2 pins.
   - The GA-winner genome hashes loaded through `ids_graft_source_flow` equal those its paired G graft loaded, from
     the 7645/7648/7651 logs and the 7654/7655 graft phase.
3. **TRAIN-CV dry run on the tuning sources.**
   - Run `scripts/ids88_graft_dry_run.py --flow {7591,7592,7593} --arm GW`, and `--arm G` on the same harness for the
     paired CV read.
   - It runs the full in-flow procedure on TRAIN only: VAL dropped, TEST replaced by two TRAIN rows, nothing written.
     It records the (W_S, q_S, q_T) pick and the CV F1/FPR for every source.
   - **Pass** = it runs and every pick satisfies the frozen CV-FPR margin.
   - Information: whether the in-flow re-search keeps a non-baseline S pick, and whether the GW − G CV delta at the
     picks is near the +0.054 measured at G's picks.
   - A CV result in either direction does not change the procedure. Re-tuning on it would be selection on the
     outcome.
   - Not yet run: about 40 min per source, and it would share the machine with 7654.
4. **Deploy check.** `strata_v2wide` resolves on the worker's tree, and the bodies validate there (§9).

## 6. Primary metric and decision rule

**Primary cell.**
- TEST, GA `best_f1` source · `margin_val_cal`, macro F1, from the graft checkpoint.
- dF1_s = F1(GW, s) − F1(G, s); dFPR_s and dAcc_s likewise.
- A seed where GW picks the baseline but G did not is scored as-is (dF1 = E − G).
- A seed where both pick the baseline has dF1 = 0, which counts as **not better**.

**FPR guard.** "Not worse elsewhere" for this lever. Both parts are required:
- **(F1) RF-raw cap (IDS-86, unchanged):** GW's mean TEST FPR ≤ **0.288 %** (RF raw top-20, 5 seeds). Two or more
  seeds above 0.288 fail the cap.
- **(F2) Cost vs G:** mean dFPR (GW − G) ≤ **+0.033 pp**. This is the frozen in-flow `ids_graft_fpr_margin`, the FPR
  tolerance the procedure already grants a graft over its baseline. G's TEST FPR is about 0.253, so F1 and F2 bind at
  almost the same point.
- Luiz's 30/11 rule (IDS-77) is that "F1 levers must not cost FPR beyond RF 0.288". F1 is that rule. F2 stops GW
  being read as a win while it spends all of G's FPR headroom.

**Accuracy.** GW's mean TEST accuracy is not below G's.

**At n = 5 (3 tuning + 2 fresh).** "Consistently better in the expected direction, not worse elsewhere, no magnitude
bar":
- **ADOPT** (G-wide replaces G as the unswr graft recipe) needs all of:
  - dF1 > 0 on ≥ 4/5 seeds, **including both fresh seeds**;
  - mean dF1 > 0;
  - FPR guard met;
  - accuracy not below G.
- **EXTEND to n = 10** (r20426-30) when:
  - 4/5 positive and mean > 0, guard and accuracy met, but a fresh seed is not positive; or
  - 3/5 positive with mean dF1 > 0, both fresh positive, guard met.
- **NOT ADOPT** in every other case, including any guard failure. G stays.

**At n = 10.**
- **ADOPT:** dF1 > 0 on ≥ 8/10 seeds with ≥ 5/7 fresh, mean dF1 > 0, guard met, and accuracy not below G.
- **Luiz decides:** 7/10 with mean > 0 and the guard met.
- **NOT ADOPT:** anything else.

**Reported for every seed, tuning and fresh separately and pooled:**
- GW and G picks (W_S, q_S, q_T), or "baseline";
- all 7 threshold modes, F1/FPR/accuracy, and cells;
- E's GA row;
- IDS-86's RA/RW rows.

Pareto points (platt/beta) are reported as information. The primary cell is never replaced by the best of the others.

**Error rates of the sign part**, with p = P(dF1_s > 0) independent per seed:

| true per-seed p | n = 5, this rule (≥ 4/5 with both fresh) | n = 5, IDS-86-style (≥ 4/5) | n = 10 (≥ 8/10 with ≥ 5/7 fresh) |
|---|---|---|---|
| 0.50 (no effect) | 0.125 | 0.188 | 0.055 |
| 0.79 (≈ +0.08 at σ_d 0.10) | 0.553 | 0.717 | 0.647 |
| 0.92 (≈ +0.14) | 0.831 | 0.946 | 0.960 |

How to read the table:
- Under no effect, the tuning seeds are likely biased positive (§4), so the real false-adopt rate sits between the
  "both fresh" figure (0.25 × P(tuning ≥ 2/3)) and 0.25.
- The fresh-seed requirement trades power for protection against that bias. That trade is open item §10.2.

## 7. Stop / extend

No flow is stopped (IDS is never stopped). "Stop" means the readout closes.

Readout order:
1. Checks 1 and 3 complete, then the deploy (check 4).
2. The 3 tuning GW flows complete. Check 2 is read from each, and their TEST cells are read once each, as a
   **provisional n = 3 read, labelled tuning-only**. There is no decision and no ordering of GW against G at n = 3.
3. The 2 fresh GW flows (sources 7654/7655 after they complete) complete, with check 2, then TEST.
4. The decision at n = 5. Extension happens only under EXTEND, with this procedure unchanged and no re-tuning on VAL
   or CV in between.

## 8. What will NOT be claimed

- **Not "beats RF raw".** That needs mean TEST F1 > 95.81 at FPR ≤ 0.288. It is not expected.
- **Not a per-feature or per-stratum attribution on TEST.** The leave-one-out is TRAIN-CV only, and no S-only arm is
  flown.
- **Not a GA result.** The arm is still "E plus a post-GA graft".
- **Not the tuning seeds alone as evidence.** No claim rests on r20421-23 without the fresh seeds.
- **No VAL or CV number as a result**, and never the best of the 7 × 5 TEST cells.
- **No transfer** to unswt, cicids or ciciot. strata_v2wide exists only for unsw-nb15. IDS-87 (unswt) uses strata_v1.

## 9. Selection, leakage and deploy notes

**TRAIN only:**
- the per-fold and refit pools;
- victims, draws, the (W, q) selection and the refit.

The held-out fold never enters its own pool.

**VAL-informed and frozen here (recipe level).**
- The two 7-feature sets. They come from IDS-85/86 VAL decompositions and the wide7 VAL probe, on tuning genomes
  7591-7593, plus the TRAIN-CV leave-one-out.
- They apply identically to every seed, with no per-genome choice. That is consistent with Luiz's 22/11 rule (no VAL
  in genome selection or stopping).
- TEST was not scored for any G-wide configuration. The gap analysis knew G's TEST summary (95.54 / 0.253) only as
  context for "is there a gap"; no TEST row informed a feature.

**Deploy: a CODE change, not data-only.** `GraftSettings.from_params` refused any map other than `strata_v1`. Branch
`ids88-gwide` (worktree `.claude/worktrees/ids88-gwide`) is based on `ids87-graft-transfer` and adds:
- `STRATA_MAPS = ("strata_v1", "strata_v2wide")` in `graft_settings.py`, plus two refusal messages and the
  `params.py` comment. No new KNOWN_PARAMS key and no wheel change.
- the map file `src/wnn/ids/graft_strata/strata_v2wide/unsw-nb15.json`;
- `test_strata_v2wide_ids88`, which also asserts that an IDS-86 settings dict is unchanged;
- the IDS-88 scripts.

The graft suites pass on the branch: unit + flag-off 46, e2e 12.

The main tree is not touched. The worker spawns each flow from the editable main tree, so an edit there would reach
IDS-86's next flow. There are two ways to deploy at worker idle; Luiz picks one:
- **A (one restart, recommended):** before the IDS-87 waiter (PID 8961) fires, fast-forward `ids87-graft-transfer`
  to `ids88-gwide`: `git -C .claude/worktrees/ids87-graft merge --ff-only ids88-gwide`. The armed waiter then merges
  both at the same idle. Its pytest gate runs the new test.
  - IDS-88 does not touch the strata_v1 path, so the IDS-86 full-regression gate (FULL: PASS on 7645) still holds.
  - The waiter's verify step only checks IDS-87.
- **B (separate):** arm `scripts/ids88_deploy_waiter.sh` (written, **not armed**). It waits for IDS-87's DONE line,
  then for the next idle. It requires check 1 PASS and the graft suites, fast-forwards, restarts the worker, and
  validates the bodies. This means a second worker restart after the IDS-87 cohort drains.

## 10. Open items for Luiz and the experiment-design review (before freeze)

1. **FPR risk.**
   - VAL mean GW FPR is 0.293, already above 0.288, against G's 0.273 on VAL. G's TEST FPR (0.253) ran 0.02 below its
     VAL, so the expected TEST GW FPR is about 0.27.
   - One VAL draw reached 0.366. That was s2 at G's pick; it is 95.979 F1 at FPR ≤ 0.288.
   - The question: is "≥ 2 seeds above 0.288 fails" (IDS-86) tight enough given Luiz's "keep lower FPR", or should
     **any** seed above 0.288 fail?
   - Is F2 = +0.033 pp right, or should "not worse elsewhere" mean mean dFPR ≤ 0? That would likely fail by
     construction, given the measured +0.01–0.02 pp.
2. **n and fresh-seed weight.**
   - Only 2 of 5 seeds are clean. The rule requires both fresh seeds positive (power 0.55 at +0.08).
   - Alternatives:
     - (a) decide on fresh seeds only, starting at n = 2 and going straight to r20426-30;
     - (b) the IDS-86-style 4/5 pooled rule (power 0.72, but it counts contaminated seeds);
     - (c) as drafted.
3. **Tuning-seed bias size.** Should the 3 tuning GW flows be flown at all before the fresh ones, given they cannot
   carry the decision? They cost about 2 h. They give the paired n = 3 read and check 2 early.
4. **Check 3 compute.** Run the TRAIN-CV dry run now, next to 7654 (about 2 h with `nice`), or after IDS-86 drains?
5. **Deploy option A vs B** (§9).
