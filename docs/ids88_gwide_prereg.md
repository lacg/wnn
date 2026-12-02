# IDS-88: G-wide (wider separating pools for the unswr focused graft), preregistration (DRAFT, 01/12/2026)

Status: **FROZEN** (Luiz 02/12/2026 ~22:00 EST 01/12: "freeze IDS-88 and set up that deploy and posting"; this commit is the freezing commit). The experiment-design edits are applied (§10). Checks 1 and 3 PASS. Nothing has
been posted, and no TEST cell of any G-wide graft exists. Luiz freezes this document with the commit that replaces
READY-TO-FREEZE with FROZEN; the deploy option (§9) is his.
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

**Two reasons the VAL number overstates the effect.**
- **Winner's curse.** wide7 was the one live probe of ~8 VAL probe families (`ids_graft_gap_to_rf_raw.md` §2: A1–A3,
  B, C, D, E, F, G). The probe that came out on top among ~8 is biased upward by its selection.
- **In-sample threshold optimism.** The VAL +0.167 is scored at the F1-optimal threshold fitted on VAL itself
  (`margin_val_cal` on VAL), so it is optimistic. On TEST the threshold is fitted on VAL and applied out of sample.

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
| RA / RW | IDS-86 rows, pre-IDS-87 code, not re-flown | information only, not in the decision |

**Pairing is exact.** GW and G share:
- the host GA winners;
- the victims and draw seeds;
- the candidate ladder and the selection rule.

They differ only in the separating-bit pool. That is the only thing the hypothesis is about.

**Why RA and RW are not re-flown.** The hypothesis is about the focused pool's feature sets. RA and RW do not use
the focused pool: they draw from every encoded bit, so the feature sets cannot change what they select. Their rows are
the IDS-86 rows (7646/7647, 7649/7650, 7652/7653, and the later r20424-25 controls). Those rows were flown on pre-IDS-87
code and are reported next to GW as information only.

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

**Tuning seeds vs fresh seeds.**
- r20421-23 (sources 7591-7593) are the tuning genomes. The two feature sets were chosen on their VAL (IDS-85 and
  IDS-86 decompositions, and the `ids_graft_gap_widepool` VAL probe), plus a TRAIN-CV leave-one-out on the same
  genomes.
- TEST is independent of VAL. So the tuning seeds are TEST-clean, but they give an upper-side estimate of the effect
  on genomes the features were chosen on.
- The G control was itself adopted after reading s1–s3 TEST. So the tuning-seed bias of the paired delta has no
  known sign.
- r20424-25 are fresh genomes: no G-wide analysis touched them.
- The VAL partition is shared by every seed (one random_3way split), so "fresh" means fresh genomes, not fresh data.
- Tuning and fresh seeds are always reported separately as well as pooled. The decision rule (§6) needs both fresh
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
   - For 7654/7655: the graft-only path with strata_v1 reproduces the in-flow G's pick (W_S, q_S, q_T) and refit pool
     hashes (TRAIN-only dry run `--arm G`). On a mismatch, fly a graft-only G on that source and use it as the paired
     control.
3. **TRAIN-CV dry run on the tuning sources.**
   - Run `scripts/ids88_graft_dry_run.py --flow {7591,7592,7593}` with `--arm G` and `--arm GW`. It runs the full
     in-flow procedure on TRAIN only: VAL dropped, TEST replaced by two TRAIN rows, nothing written to the DB. It
     records every source's (W_S, q_S, q_T) pick and CV F1/FPR, and dumps the full-precision provenance.
     `scripts/ids88_check3_compare.py` compares the G runs with the DB.
   - **Pass** = `--arm G` on the deployed tree reproduces the logged in-flow pick and CV F1 of 7645/7648/7651 exactly.
     The compare script checks every source's chosen candidate and the whole candidate table's CV metrics for float
     equality, plus the refit pool hashes. GW's refit pools must equal the §2 pins.
   - The GW picks are information. A CV result in either direction does not change the procedure: re-tuning on it
     would be selection on the outcome. The CV score of a pick is a selection number (best of ~87), never a result.
   - The GW pick table is committed before any GW TEST cell exists.
   - **PASS (02/12/2026).** See the Check-3 record at the end.
4. **Deploy check.** `strata_v2wide` resolves on the worker's tree, and the bodies validate there (§9).

## 6. Primary metric and decision rule

**Primary cell.**
- TEST, GA `best_f1` source · `margin_val_cal`, macro F1, from the graft checkpoint.
- dF1_s = F1(GW, s) − F1(G, s); dFPR_s and dAcc_s likewise.
- A seed is **positive** only if dF1 > 0 at stored full precision. Ties, including both arms picking the baseline,
  are **not positive**.
- A seed where GW picks the baseline but G did not is scored as-is (dF1 = E − G).

**FPR guard.**
- **(F1) RF-raw cap, IDS-86 verbatim:** GW mean TEST FPR (best_f1·margin_val_cal) ≤ 0.288 %, and no more than one
  seed above 0.288 %.
- **(F2) Paired cost:** mean dFPR (GW − G) ≤ +0.033 pp.
- **(F3) Tail:** no single GW seed has TEST FPR above RF raw top-20's maximum per-seed TEST FPR, pinned at
  **0.324 %**.
  - The value is 0.3241682525100072, from seed 20421.
  - RF raw top-20 per-seed TEST FPR over r20419-23 is 0.2795 / 0.2540 / 0.3242 / 0.3032 / 0.2809 (mean 0.288).
  - Source: `logs/ids/unsw_headroom_1611/bl_random_3way_raw.jsonl`, `model: rf`, `enc: raw`.
  - A breach turns ADOPT into Luiz decides; it does not mean NOT ADOPT.
- If ADOPT is reached with mean dFPR > 0, it is reported as "F1 +x pp at an FPR cost of +y pp (Pareto move)", never
  as "better on FPR".
- **Known false-fail rate.** If GW's true mean TEST FPR is 0.275, the guard fails with probability about 0.38–0.50
  from seed-to-seed FPR noise alone. A fail is still read as a fail.

**At n = 5 (3 tuning + 2 fresh).**
- **ADOPT** (G-wide replaces G as the unswr graft recipe) needs all of:
  - ≥ 4/5 positive, including both fresh seeds (r20424, r20425);
  - mean dF1 > 0;
  - F1–F3;
  - mean dAcc ≥ 0.
- **EXTEND to n = 10** (r20426–30) if:
  - (i) ≥ 4/5 positive and the guard met, but a fresh seed is not positive; or
  - (ii) exactly 3/5 positive with both fresh positive, mean dF1 > 0, and the guard met.
- **Luiz decides** if the only failing conditions are dAcc < 0 or an F3 breach.
- **NOT ADOPT** otherwise, including any F1 or F2 failure. G stays.

**At n = 10.**
- **ADOPT:** ≥ 8/10 positive with ≥ 5/7 fresh, mean dF1 > 0, the guard met, and dAcc ≥ 0.
- **Luiz decides:** 7/10 with mean dF1 > 0 and the guard met.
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
- The tuning-seed bias has no known sign (§4). Requiring both fresh seeds bounds the false-adopt rate at 0.25 whatever
  the tuning seeds do.
- That protection costs power against the IDS-86-style rule.

## 7. Stop / extend

No flow is stopped (IDS is never stopped). "Stop" means the readout closes.

Readout order (the 3 tuning GW flows fly first):
1. Checks 1 and 3 complete, then the deploy (check 4).
2. The 3 tuning GW flows complete. Check 2 is read from each, and their TEST cells are read once each, as a
   **provisional n = 3 read, labelled tuning-only**. There is no decision and no ordering of GW against G at n = 3.
3. The 2 fresh GW flows (sources 7654/7655 after they complete) complete, with check 2, then TEST.
4. The decision at n = 5. Extension happens only under EXTEND, with this procedure unchanged and no re-tuning on VAL
   or CV in between.

After the n = 3 read, §6 may not be amended except to repair a failed check.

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
`ids88-gwide` (worktree `.claude/worktrees/ids88-gwide`) is rebased onto `ids87-graft-transfer` 9fbb0dae (IDS-87b FROZEN)
and adds:
- `strata_v2wide` in IDS-87b's `STRATA_MAPS` (now `("strata_v1", "strata_t1", "strata_v2wide")`) in `graft_settings.py`,
  plus the `graft_settings.py` / `params.py` comments. IDS-87b's refusal messages are kept. No new KNOWN_PARAMS key
  and no wheel change.
- the map file `src/wnn/ids/graft_strata/strata_v2wide/unsw-nb15.json`;
- `test_strata_v2wide_ids88`, which also asserts that an IDS-86 settings dict is unchanged;
- the IDS-88 scripts.

On the rebased tree:
- the graft suites pass (unit + flag-off + e2e: 59);
- the IDS-86 static regression is STATIC: PASS;
- the IDS-88 bodies validate;
- `ids87-graft-transfer` is an ancestor of `ids88-gwide`, so option A is a fast-forward.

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

## 10. Review record (before freeze)

Experiment-design reviewed this draft on 01/12/2026 and ruled CHANGES-NEEDED (wording only). The six changes were
applied verbatim:
1. §6: the FPR guard F1–F3 (F3 pinned at 0.324 %), its false-fail rate, and the decision rule with full-precision
   positives and a "Luiz decides" branch.
2. §5 check 3: the pass criterion is now G identity, which can fail.
3. §5 check 2: strata_v1 graft-only reproduction for 7654/7655.
4. §1/§4: the bias text, the winner's curse and the in-sample threshold note.
5. §7: the amendment lock after n = 3. The tuning GW flows fly first.
6. §3: the RA/RW relabel.

The earlier open items (FPR rule, n, tuning flows, check-3 timing) are settled by these changes.

Still Luiz's: the deploy option, A or B (§9).

## Check-3 record

Committed before any GW TEST cell exists. No GW flow has been posted.

**Run.**
- `scripts/ids88_graft_dry_run.py --arm {G,GW} --flow {7591,7592,7593}`, run on 01/12 between 17:00 and 20:24 EST.
- Settings: TRAIN only, `nice 10`, `RAYON_NUM_THREADS=4`.
- The runs used the ids88-gwide tree on base 2d7573a9. The branch was later rebased onto `ids87-graft-transfer`
  9fbb0dae. Between those bases, the graft code check 3 exercises has **zero diff**:
  - `src/wnn/ram/strategies/`;
  - `IdsEvaluatorFactory.py`, `experiment.py`;
  - `separating_bit_selector.py`, `graft_strata_map.py`.
- IDS-87b changed only the allowed-maps list, added the `strata_t1` map file and edited comments. So check 3 is not
  re-run after the rebase.
- On the rebased tree: graft suites 59 passed, IDS-86 static regression STATIC: PASS.
- Readout: `scripts/ids88_check3_compare.py`.
- Logs: `logs/ids/ids88/check3_compare.txt`, `check3_{G,GW}_{flow}.{txt,json}`.

**G identity (pass criterion).** For every source of every flow, `--arm G` reproduced the in-flow IDS-86 graft:
- the same chosen candidate;
- the whole candidate table's CV metrics, equal at float precision;
- the same refit pool hashes.

The table below is the stored DB record, `extra_metrics_json.graft` of 7645/7648/7651.

```
flow source        pick              CV F1 %     CV FPR %   dry run
7645 best_ce       S112q100 T80q32   95.702034   0.273147   IDENTICAL
7645 best_acc/f1   S136q100 T80q64   95.737760   0.275854   IDENTICAL
7645 best_fpr      S112q64 T80q32    95.734425   0.266503   IDENTICAL
7645 best_fitness  S112q72 T80q32    95.745386   0.267897   IDENTICAL
7648 best_ce       S144q84 T80q32    95.725292   0.261664   IDENTICAL
7648 best_acc/f1/fitness S136q84 T80q32  95.783270  0.262402  IDENTICAL
7648 best_fpr      S136q100 T80q32   95.748544   0.260269   IDENTICAL
7651 best_ce       S120q84 T80q32    95.750657   0.284795   IDENTICAL
7651 best_acc/f1/fitness S120q100    95.749003   0.275198   IDENTICAL
7651 best_fpr      S120q72 T80q64    95.742604   0.259449   IDENTICAL
```

**GW picks (information).** These are TRAIN CV selection numbers, best of about 87 candidates, and never a result.
GW refit pools = the pins (S f28c719bf1e21277, T efd86e1d1f59903b) on all 3 hosts.

```
source          GW pick           CV F1   CV FPR  |  G pick            CV F1   CV FPR  |  dCV F1  dCV FPR pp
7591 best_ce    S80q92            95.763  0.2765  |  S112q100 T80q32   95.702  0.2731  |  +0.061  +0.0034
7591 best_f1    S104q100          95.745  0.2521  |  S136q100 T80q64   95.738  0.2759  |  +0.008  -0.0238
7591 best_fpr   S104q64           95.796  0.2543  |  S112q64 T80q32    95.734  0.2665  |  +0.061  -0.0122
7591 best_fit   S96q72 T80q32     95.837  0.2635  |  S112q72 T80q32    95.745  0.2679  |  +0.092  -0.0044
7592 best_ce    S80q100           95.765  0.2763  |  S144q84 T80q32    95.725  0.2617  |  +0.039  +0.0146
7592 best_f1    S104q80 T80q64    95.821  0.2697  |  S136q84 T80q32    95.783  0.2624  |  +0.037  +0.0073
7592 best_fpr   S104q48 T80q64    95.838  0.2747  |  S136q100 T80q32   95.749  0.2603  |  +0.090  +0.0144
7593 best_ce    S80q100 T80q64    95.808  0.3050  |  S120q84 T80q32    95.751  0.2848  |  +0.058  +0.0202
7593 best_f1    S104q100          95.790  0.2619  |  S120q100          95.749  0.2752  |  +0.041  -0.0133
7593 best_fpr   S80q84            95.787  0.2666  |  S120q72 T80q64    95.743  0.2594  |  +0.044  +0.0071
(7591 best_acc = best_f1 source; 7592 best_acc/best_fitness = best_f1 source; 7593 best_acc/best_fitness = best_f1 source)
```

What the picks show:
- Every GW pick is non-baseline. The in-flow re-search narrows S (W 80–104, against G's 112–144).
- On the reporting (best_f1) source, dCV F1 is +0.008 / +0.037 / +0.041, below the +0.054 measured at G's own picks.
- None of this changes the procedure (§5 check 3).

## Readout + decision (02/12/2026, n=5, TEST best_f1 · margin_val_cal, full precision)

| seed | G F1 / FPR | GW F1 / FPR | dF1 | dFPR | dAcc | positive |
|---|---|---|---|---|---|---|
| 20421 (tune) | 95.5130 / 0.2389 | 95.6114 / 0.2330 | +0.0984 | −0.0059 | +0.0139 | yes |
| 20422 (tune) | 95.5687 / 0.2677 | 95.5931 / 0.2815 | +0.0244 | +0.0138 | +0.0013 | yes |
| 20423 (tune) | 95.4509 / 0.2769 | 95.5794 / 0.2776 | +0.1285 | +0.0007 | +0.0170 | yes |
| 20424 (fresh) | 95.6190 / 0.2618 | 95.5624 / 0.2231 | −0.0566 | −0.0387 | −0.0019 | no |
| 20425 (fresh) | 95.5463 / 0.2776 | 95.6646 / 0.2868 | +0.1183 | +0.0092 | +0.0145 | yes |
| mean | | | +0.0626 | −0.0042 | +0.0090 | 4/5 |

Guard: F1 GW mean FPR 0.2604 ≤ 0.288, 0 seeds above → PASS; F2 mean dFPR −0.0042 ≤ +0.033 → PASS; F3 max 0.2868 ≤
0.3242 → PASS. Rule outcome: **EXTEND to n=10** (branch i: ≥4/5 + guard met, fresh r20424 not positive).

**Luiz OVERRULES (02/12 ~18:05 EST): GW ADOPTED** — G-wide (strata_v2wide) replaces G as the unswr graft recipe; no
extension. Recorded per house practice: the miss is one fresh seed, on which GW trades −0.057 F1 for −0.039 FPR.
