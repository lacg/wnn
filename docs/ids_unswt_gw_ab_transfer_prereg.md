# IDS-94: unswt GW / AB transfer: porting the IDS-88 (GW) and IDS-89 (AB) graft recipes to UNSW-NB15 temporal_3way, preregistration

Status: **FROZEN 06/12/2026.** Luiz approved it at about 19:10 EST on 06/12/2026: "agree with the recommended
approach", on all six open questions of the DRAFT (00a5d98e). The resolutions are in §10. This commit is the
freezing commit. From now on, every change goes in a dated amendment at the end.

At this commit:
- no flow of this prereg is posted;
- no TEST cell of AB-t or A-t exists;
- the TRAIN-only pre-flight (§4.4 checks Q, P, G-id, D) has not run yet. Its logs are committed before batch 1 is
  posted.

Plane story: **IDS-94** (opened 06/12/2026; relates to IDS-87, IDS-88 and IDS-89).

Template: IDS-87b (`docs/ids87_unswt_graft_transfer_prereg.md`), same sections 0-8, plus §9 (transfer to cicids /
ciciot) and §10 (resolutions).

Vocabulary follows CLAUDE.md:
- TRAIN = fit, including the 5-fold CV that selects the graft and every derivation in §0;
- VAL = tuning (threshold calibration only; nothing in this prereg is set from unswt VAL);
- TEST = report, touched once.

> **Short version.**
> - **GW needs no new arm on unswt.** GW's one change on unswr was the strata map: two 3-feature sets per stratum
>   (`strata_v1`) became one 7-feature set (`strata_v2wide`). The unswt map that IDS-87b derived on TRAIN
>   (`strata_t1`) is already one 7-feature set per stratum, so IDS-87b's G on unswt is already the GW recipe there.
>   Whether GW transfers is answered by the IDS-87b extension to n = 5, which its frozen rule already requires
>   (n = 3 verdict EXTEND).
> - **AB-t (primary) and A-t (attribution) are the new arms.**
>   - AB-t is AB's T ladder, S floor and T quota on top of unswt G. A-t is the same without the quota.
>   - The widths and the quota size are scaled by IDS-87b's B1-a source-size rule.
>   - The quota features come from a TRAIN-only rule that works on any dataset (Q-gen, §2.3).
>   - AB-t is paired with G, as AB was paired with GW on unswr. AB-t vs A-t isolates the quota (information).
> - **One queue serves both:** 2 new unswt E hosts (r20424, r20425), AB-t and A-t on the 3 existing hosts, then
>   G / RA / RW / AB-t / A-t on the 2 new hosts. That is 18 flows, about 3-6 worker hours.
> - **The read is n = 3 first (house rule):** AB-t vs G on r20421-23, extended to n = 5 only if ambiguous. It is read
>   only after the IDS-87b n = 5 verdict for G has been recorded.
> - **No worker code is needed.** Every key exists. Only new scripts are needed: a quota-derivation script, the queue
>   scripts, a dry-run arm and a batch-2 waiter.

**Context, not a rule input (IDS-89 n = 10 read, Plane IDS-89 comment 06/12 18:00).**
- AB vs GW on unswr: all-10 mean dF1 −0.0072 (4/10 positive); fresh r20426-30 −0.0427 (1/5).
- Mean FPR: AB 0.2845 %, GW 0.2746 %.
- Luiz has not yet decided between keeping AB and reverting to GW. The unswt arms proceed regardless (Luiz 06/12).

## 0. Pre-flight findings and their resolution (from code, maps and TRAIN-only records)

Sources:
- the three map files `src/wnn/ids/graft_strata/{strata_v1,strata_v2wide,strata_t1}/unsw-nb15.json`;
- `src/wnn/ram/experiments/graft_settings.py` (`STRATA_MAPS`, `_validate_limits`, `_validate_quota`);
- the IDS-87b TRAIN record `docs/ids87b_unswt_strata.md` (pools and the error decomposition);
- the stored graft provenance of 7656 / 7659 / 7662 (picks only).

No VAL or TEST row was read to write this section.

**F1. GW on unswt is the same as IDS-87b G.**

| map | dataset | feature sets per stratum | how chosen |
|---|---|---|---|
| `strata_v1` | unswr | two greedy 3-feature sets | IDS-85/86, unswr VAL + TRAIN |
| `strata_v2wide` (GW) | unswr | **one 7-feature set** | wide7 probe, unswr VAL + TRAIN-CV |
| `strata_t1` (IDS-87b G) | unswt | **one 7-feature set** (S, T, U) | greedy forward selection, unswt TRAIN 5-fold CV AUC, k = 7 |

- IDS-88 changed the map and nothing else, so on a dataset whose strata are derived with the t1 rule, "G" and "GW"
  are the same recipe.
- A literal port would copy `strata_v2wide`'s unswr feature names onto unswt, for example adding
  ct_src_dport_ltm to t1's S set. That is rejected for the reason IDS-87b gave: unswr-chosen features, and unswr
  analyses that very likely read rows now in unswt TEST.
- **Resolution: no GW-t flow.** The GW transfer question is the IDS-87b extension (§4). Its frozen §5 rule
  decides G, and with it GW, on unswt.

**F2. AB's widths do not fit unswt's sources.**
- AB's T ladder [32, 48, 64, 80] has 64 and 80 above the unswt T source (53 bits).
- AB's S floor of 56 is above the whole unswt S ladder (27-54).
- **Resolution: B1-a, unchanged.** W_unswt = round-half-up(W_unswr · |source_t1| / |source_unswr|), with
  S 74 / 219 = 0.3379 and T 53 / 209 = 0.2536 (IDS-87b §0). The values are in §2.

**F3. AB's quota n = 6 cannot be met on unswt.**
- The full-TRAIN t1 T pool holds only 5 ct_src_dport_ltm bits and 4 ct_srv_dst bits (`ids87b_unswt_strata.md` §2).
- `_validate_quota` needs every T width ≥ anchor_bits + Σn = 2 + 12 = 14, which the scaled T widths 8 and 12 fail.
- **Resolution B3-a (Luiz 06/12): the quota size scales like the widths.** n_unswt = round-half-up(6 · 0.2536) =
  round-half-up(1.52) = **2** bits per quota feature.
  - This keeps the quota's share of the narrowest T neuron close to unswr's: 2 + 2 of 8 against 6 + 6 of 32.
  - The validator passes: 2 + 2 + 2 = 6 ≤ 8.

**F4. AB's quota features are specific to unswr.**
- The unswr pair {ct_srv_dst, ct_src_dport_ltm} was an analyst choice: "the two count features common to every
  T separating set" (IDS-89 §1). There is no such rule on unswt, which has one T set, or on cicids/ciciot, which
  have no ct_* features.
- **Resolution (Luiz 06/12): rule Q-gen (§2.3)**, fixed here before any TRAIN number is computed with it. The
  pre-flight check Q runs it on unswt TRAIN.
- **Disclosed:** applied to unswr's own IDS-89 check-0 numbers, Q-gen picks {ct_srv_dst, dur}, not AB's
  {ct_srv_dst, ct_src_dport_ltm} (§2.3). AB-t is therefore "AB's levers with the quota features chosen by a
  dataset-agnostic rule", not AB's literal feature pair.

**F5. unswt has a third stratum, U, that unswr's AB never saw.**
- **Resolution: the AB levers go to the T-role stratum only.** That is the stratum ranked second by E's TRAIN-CV OOF
  error share: on unswr, T; on unswt, T (23 %, against U 9 %; `ids87b_unswt_strata.md` §1).
- U keeps G's keys exactly: [14], q [0, 32], coarse only.
- S, the rank-1 stratum, takes AB's S floor (scaled).

**F6. AB's motivating mechanism is absent on unswt TRAIN-CV (this lowers the prior; nothing changes).**
- IDS-89 targeted Fuzzers recall inside T, where RF raw beat E on unswr.
- On unswt TRAIN-CV, RF is **worse** than E on T Fuzzers (699 FN against 595), and T's gap to RF is false alarms
  (normal-T FP 1,481 against 1,222) (`ids87b_unswt_strata.md` §1).
- So AB-t tests whether the procedure transfers, not whether the unswr mechanism exists on unswt.

**F7. unswt G picks sit at the S ceiling, not the floor.**
- On the best_f1 source, every IDS-87b G pick is S-only at W 48-54 (S48q48, S54q32, S51q56; TRAIN-CV picks, the
  same as check D). T and U were never picked.
- AB's S floor (56 → 19) was motivated on unswr by picks on the S floor ("6 of 17").
- On unswt it is expected to be close to inert. The open risk is that one_se tie order moves a pick to a narrow S
  candidate (§1).

**F8. No worker code change.**
- `strata_t1` is registered in `STRATA_MAPS`.
- `ids_graft_widths`, `ids_graft_coarse_widths`, `ids_graft_fine_step_w` and `ids_graft_feature_quota` (one dict per
  stratum, `{}` for S and U) are all in `KNOWN_PARAMS` and validated.
- Narrow T neurons (8-20 bits) mixed with the host's 32-34-bit neurons stay at or below 64 bits, so the IDS-83
  ABI-32 guard does not apply.
- Scripts only (§4.4). No wheel change, no ABI bump, no worker restart.

## 1. Hypothesis

**H-GW (IDS-87b, unchanged).** On unswt, the graft with strata derived on TRAIN by the wide7 single-set rule
(`strata_t1`) improves E on TEST, paired. On unswt this graft is both IDS-87b G and the GW recipe (F1). The
hypothesis, procedure and rule are IDS-87b's and are frozen there. This prereg schedules its n = 5 hosts, under the
IDS-87b Amendment 1 of 06/12 (§4.2).

- n = 3 already read (TEST, GA best_f1 · `margin_val_cal`, read-only DB, 06/12):

  ```
  seed     E F1 / FPR / acc (%)        G F1 / FPR / acc (%)        dF1      dFPR     dAcc     G pick
  r20421   92.8933 / 3.8973 / 92.9238  92.9987 / 3.4162 / 93.0258  +0.1054  -0.4811  +0.1020  S48q48
  r20422   92.5405 / 2.9622 / 92.5618  92.7888 / 3.0486 / 92.8120  +0.2483  +0.0864  +0.2502  S54q32
  r20423   92.7747 / 3.6216 / 92.8023  92.7591 / 3.4649 / 92.7853  -0.0156  -0.1567  -0.0170  S51q56
  mean                                  FPR 3.310                    +0.1127  -0.1838  +0.1117  2/3 positive
  ```

  (E: flows 7600-7602, GA Neurons final. G: 7656 / 7659 / 7662, graft final.)
- Frozen-rule verdict: **EXTEND to n = 5**.
- RA picked the baseline on 3/3 (7657 / 7660 / 7663 equal E). RW picked the baseline on 2/3 (7661 picked S51q24).

**H-AB (primary).** AB's T-stratum levers make unswt G better on TEST, paired with the same host's G:
- the T width ladder;
- the S floor;
- a 2-feature T quota chosen by Q-gen on TRAIN.

Expected: macro F1 up, direction only. The prior is weak, for four reasons:
- F6: the unswr Fuzzers-T recall gap is absent on unswt TRAIN-CV.
- F7: the S floor is expected to be close to inert.
- On unswr, AB was 3/5 against GW (0/2 on the fresh seeds) and was adopted by overrule (IDS-89).
- At unswr n = 10, AB's sign did not hold (context above).

No magnitude is carried over.

**H-Q (attribution, information only).** At equal ladder, floor, victims and seeds, the quota alone (AB-t vs A-t)
moves TEST F1. This is reported and never decides anything.

**Known risk (selection), as IDS-89 §1.** The one_se parsimony order (`tie_key`: largest active W ascending, then Σq)
puts the new narrow-S (19-24) and narrow-T candidates ahead of G's. So AB-t or A-t can pick a cheaper candidate with
a lower CV than G's pick. Both search a superset of G's coarse grid, but neither is guaranteed to do at least as well
as G. Each pick's CV, and the CV of G's pick in the arm's own table, are reported for every source.

**Power.** IDS-87b's paired dF1 SD at n = 3 is about 0.13 pp. An AB-t effect of the unswr n = 5 size (+0.03 pp)
would be invisible at n = 3 or 5. A NOT ADOPT is not evidence of no effect.

**No VAL expectation.** No unswt VAL analysis was run for this prereg and none will be run.

## 2. Frozen procedure

### 2.1 G (IDS-87b extension), verbatim

These are the IDS-87b §2 keys, imported from `scripts/ids87_queue_graft_flows.py` (`T1_KEYS`, `IDS87_LADDER`), and
the IDS-87b RA / RW arms. They are not retyped.

### 2.2 AB-t and A-t keys

Each arm = the paired G body (§2.1, same source and seed), with exactly these `ids_graft_*` keys changed:

```
key                          G (IDS-87b)                                     AB-t                                                              A-t           rule
ids_graft_widths             [[27,30,32,35,38,41,43,46,49,51,54],[20],[14]]  [[19,22,24,27,30,32,35,38,41,43,46,49,51,54],[8,12,16,20],[14]]  = AB-t        B1-a on AB's [[56..160/8],[32,48,64,80]]
ids_graft_coarse_widths      [[27,41,54],[20],[14]]                          [[19,27,41,54],[8,12,16,20],[14]]                                 = AB-t        B1-a on AB's [[56,80,120,160],[32,48,64,80]]
ids_graft_feature_quota      (absent)                                        [{}, {Q1: 2, Q2: 2}, {}]                                          (absent)      Q-gen (§2.3) + B3-a
```

Every other key equals G's, byte for byte:
- `strata_t1`, ["S","T","U"], `rfgain80_v1`;
- qs [[0,16,32,64,100],[0,32,64],[0,32]];
- `coarse_fine`, refine [true,false,false], `fine_step_w` 3, fine step 8, radius 3;
- `one_se`, `fpr_margin` 0.00033, `random_lastcopy_v1`, `focused`, anchor_bits 2;
- seed = flow seed, and the host params verbatim.

The queue script refuses an arm body whose `ids_graft_*` keys differ from its paired G body by anything other than
the arm's keys (the IDS-89 pattern).

Derived facts (computed from the rule, not from data):
- **S reach:** coarse {19, 27, 41, 54} plus the fine pass, ±3 steps of 3 around the coarse pick, clipped to [19, 54].
- **T:** {8, 12, 16, 20}, coarse only. **U:** {14}.
- Every width fits its full-TRAIN source (S 74, T 53, U 37) and every IDS-87b per-fold source (S ≥ 74, T ≥ 51,
  U ≥ 33). Check P re-asserts this.
- **Largest Σq** is 100 + 64 + 32 + 8·3 = 220 < 250 (`max_neurons`). B2-a (skip Σq ≥ the smallest cluster) is
  unchanged. q is unchanged, so feasibility is G's: every best_f1 source keeps all candidates.
- **Coarse candidates per source:** AB-t and A-t 17 (S) × 9 (T) × 2 (U) = **306**, against G's 13 × 3 × 2 = 78.
- **Victims are identical across G, A-t and AB-t at equal Σq**, because they depend on the seed, the genome hash and
  Σq only. Focused draws are identical at equal W for S and U. AB-t and A-t differ only in the T draws with q_T > 0
  (the quota). A-t and G share every candidate of G's coarse grid.

### 2.3 Quota-feature rule Q-gen (TRAIN only; fixed here before it is run)

The rule runs on the T-role stratum's full-TRAIN contrast rows (positive category vs benign, `SeparatingBitSelector`
contrast). It uses the production `rfgain80_v1` selector on the cut-E encoder, and the stratum's map feature set
minus anchors.

Inputs:
- n = the B3-a quota size (2 on unswt);
- W_min = the narrowest T ladder width (8);
- a = anchor_bits (2);
- |src| = the full-TRAIN T source (pool ∪ anchors).

1. **Reachable:** the feature's full-TRAIN pool holds ≥ n bits.
2. **Binding:** a uniform draw at W_min, the hypergeometric mean (W_min − a) · |pool_f| / (|src| − a), gives fewer
   than n bits of the feature.
3. **Rank** reachable, binding features by their rfgain share of the stratum's set. This is the IDS-89 check-0
   statistic: a 100-tree RF (the selector's TREES and RF_SEED) on the contrast's cut-E buckets, with the split gain
   credited per feature.
4. **Take the top 2.** Ties go to feature-name order.
5. **Refuse** if fewer than 2 features qualify (then AB-t is not flown; Luiz decides).

The quota is fixed for every fold and every seed. On unswt the encoder and pools are identical across hosts
(IDS-87b §2), so Q-gen gives one answer for all five seeds. Check Q asserts this on hosts 7600-7602.

**What Q-gen gives on unswr (information; IDS-89 check-0 numbers, n = 6, W_min = 32):**

| feature | pool bits | expected per neuron | binds? | reachable? | rfgain share |
|---|---|---|---|---|---|
| sbytes | 106 | 14.7 | no | yes | 21.0 % |
| smeansz | 64 | 8.8 | no | yes | 17.4 % |
| ct_srv_dst | 14 | 1.9 | yes | yes | **19.5 %** |
| dur | 7 | 1.0 | yes | yes | **14.0 %** |
| ct_src_dport_ltm | 10 | 1.4 | yes | yes | 11.7 % |
| Spkts | 3 | — | — | no | |
| proto | 1 | — | — | no | |

So Q-gen picks {ct_srv_dst, dur}. AB used {ct_srv_dst, ct_src_dport_ltm}. This is disclosed, not tuned away: no
dataset-agnostic rule was searched to reproduce AB's analyst pair.

**What Q-gen can pick on unswt.** Before the run, this table follows from the IDS-87b pool composition alone (n = 2,
W_min = 8, |src| = 53):

| feature | pool bits | expected per neuron | binds? | reachable? |
|---|---|---|---|---|
| sbytes | 23 | 2.7 | no | yes |
| ct_src_dport_ltm | 5 | 0.59 | yes | yes |
| Sjit | 5 | 0.59 | yes | yes |
| ct_srv_dst | 4 | 0.47 | yes | yes |
| ct_dst_sport_ltm | 2 | 0.24 | yes | yes |
| Spkts | 2 | 0.24 | yes | yes |
| proto | 1 | — | — | no |

The rfgain shares that pick 2 of these 5 are computed by check Q and committed before any AB-t body is posted.

### 2.4 New E hosts r20424 and r20425

- Each is flow **7600's** body verbatim, with only `seed` (and the `-r{seed}` name suffix) changed.
- Two experiments, as in 7600-7602: `{"name": "Grid Search (neurons x bits)", "phase_type": "grid_search",
  "experiment_type": "grid_search"}` and `{"name": "GA Neurons", "phase_type": "ga_neurons", "experiment_type": "ga"}`.
- No in-flow graft phase. G runs graft-only, the same path as the n = 3 cells (IDS-87b Amendment 1).
- 7600 is used, not 7601 or 7602, as an arbitrary fixed choice. The script asserts that their params differ only in
  seed.

### 2.5 Report path

The report path is IDS-86/87b's:
- the sources are the GA's reported winners, re-derived as `_select_test_genomes` does and checked by genome hash
  against the source's GA `final` rows;
- the pick is refit on full TRAIN with the same seed;
- VAL recalibrates all 7 threshold modes;
- TEST is read once, from the graft experiment's `test_summaries`.

## 3. Arms

| arm | what | role |
|---|---|---|
| **E** | host GA Neurons checkpoint (7600-7602 and the two new hosts) | IDS-87b control |
| **G** (= GW on unswt, F1) | IDS-87b graft, `strata_t1` | IDS-87b primary; **control for AB-t** |
| RA / RW | IDS-87b procedure-level controls | information only (IDS-87b §3) |
| **AB-t** | G + scaled T ladder + scaled S floor + Q-gen T quota | **primary** of this prereg |
| **A-t** | AB-t without the quota (ladder + floor only) | attribution, information only: AB-t vs A-t = the quota; A-t vs G = ladder + floor |
| GW-t | — | **not flown**: the same as G (F1) |

**Pairing: AB-t against G (Luiz 06/12).**
- This is the unswr structure: AB was judged against the incumbent graft, GW.
- AB-t is nested in G, with the same victims at equal Σq and the same S/U draws at equal W. The paired difference
  isolates the AB levers.
- Adopting AB-t as the unswt recipe also needs G adopted on unswt (§5). AB-t against E is reported as information.

## 4. Hosts, seeds, queue, cost and checks

### 4.1 Seeds

| seed | E host | G | RA / RW | AB-t / A-t | status |
|---|---|---|---|---|---|
| r20421 | 7600 | 7656 | 7657 / 7658 | batch 1, graft-only | host completed |
| r20422 | 7601 | 7659 | 7660 / 7661 | batch 1, graft-only | host completed |
| r20423 | 7602 | 7662 | 7663 / 7664 | batch 1, graft-only | host completed |
| r20424 | **new** (§2.4), batch 1 | batch 2 | batch 2 | batch 2 | to queue |
| r20425 | **new** (§2.4), batch 1 | batch 2 | batch 2 | batch 2 | to queue |

**Strata-derivation hosts vs fresh hosts.**
- The OOF errors of r20421-23 located `strata_t1` (TRAIN only).
- Q-gen uses full-TRAIN pools and contrasts, which do not depend on the genome on unswt. So no genome-level choice is
  made on any host.
- r20424-25 are fresh genomes. It is the same temporal_3way split, so fresh genomes, not fresh data.
- Both groups are reported separately as well as pooled. There is no requirement that the fresh seeds agree (Luiz
  06/12, Q4).

### 4.2 One combined queue (18 flows), all at the back of the IDS queue

Never reordered:
- no PATCH of any other flow;
- no stop;
- posted with `POST /api/flows` with its `experiments` array, then PATCH `status=queued`, then COUNT(experiments)
  checked from the read-only DB.

The worker is FIFO by lowest id, so posting last puts them last.

| batch | when posted | flows | experiments per flow |
|---|---|---|---|
| 1 | after the freeze + checks Q, P, G-id, D | H24, H25 (E hosts, §2.4); AB-t and A-t on 7600, 7601, 7602 | 2 (hosts); 1 graft |
| 2 | by a detached waiter, after H24 and H25 complete (a graft-only source must be a completed flow) | G, RA, RW, AB-t, A-t on H24; the same on H25 | 1 graft each |

That is 8 + 10 = **18 flows**.

The AB-t / A-t cells on r20424/25 are flown with batch 2 so the n = 5 extension costs no extra wait. They are
**read only under EXTEND** (§5). Until then their TEST cells are not looked at, including in ticks.

**IDS-87b Amendment 1 (06/12, Luiz Q1)**, recorded in the IDS-87b doc and on Plane IDS-87. The extension hosts are
pure E hosts (7600's two-phase recipe), and the extension's G / RA / RW are graft-only flows on them. That replaces
the "E flows + graft phase" wording of IDS-87b §4.

### 4.3 Cost (worker hours; the measured times are flow wall time from the DB)

| item | basis | estimate |
|---|---|---|
| 2 E hosts | 7600 / 7601 / 7602 took 54.5 / 56.2 / 44.4 min (measured, ABI 29) | 1.5-1.9 h |
| 6 G / RA / RW graft-only | the IDS-87b 9 took 1.4-6.1 min each (measured) | 0.15-0.6 h |
| 10 AB-t / A-t graft-only | 306 / 78 ≈ 3.9 × G's 2.2-5.7 min (estimate; check D measures it on TRAIN) | 1.5-3.7 h |
| **total** | | **≈ 3.2-6.2 h** |

### 4.4 Pre-TEST checks

All must pass before any AB-t / A-t TEST cell is read, and the IDS-87b checks before any r20424/25 G TEST cell. A
mismatch stops the readout until it is explained.

0. **Q: quota derivation (TRAIN only).**
   - New script `scripts/ids_unswt_ab_quota_derive.py`, adapted from `scripts/ids89_train_precheck.py`. It loads the
     host params of 7600-7602 through the production loader, and VAL and TEST are dropped right after the load.
   - It reports the T contrast counts, the full-TRAIN T pool per feature, the binding and reachable flags at W_min = 8,
     n = 2, and the rfgain shares. It applies Q-gen and prints the quota dict.
   - It asserts the same dict and the same pool hashes (IDS-87b pins S 1efdca4ec066a2ec, T 8d8b8faba01c8438,
     U 8f03f3d029351484) on all 3 hosts.
   - Output: `logs/ids/unswt_gwab/quota_derive.txt`, committed before batch 1.
1. **P: pools and feasibility (TRAIN only).**
   - Every reachable width fits every per-fold source.
   - Quota availability ≥ 2 for both features on every fold. A shortfall is logged and reported (IDS-89 §2 step 4).
   - Every best_f1 source keeps all coarse candidates.
2. **G-id: G identity on the current tree (TRAIN only).**
   - The G arm through the dry-run harness, on 7600, 7601 and 7602, reproduces the stored 7656 / 7659 / 7662 graft
     provenance exactly: every source's pick, the whole candidate table at float equality, and the refit pool hashes.
3. **D: AB-t and A-t dry run (TRAIN CV, information).**
   - It records every source's pick (W_S, q_S, W_T, q_T, q_U), its CV, and the CV of G's pick in the arm's own table.
   - **Subset identity:** the arm's fold-CV rows for G's coarse candidates equal G's at float equality. For A-t that
     is all of them; for AB-t, the ones with q_T = 0.
   - The pick tables are committed before any AB-t / A-t TEST cell exists.
   - These are selection numbers, never results.
4. **Bodies.**
   - Every key is in `KNOWN_PARAMS`, and `check_graft_phase` passes at the deployed worker ABI 34.
   - Hosts: params equal 7600's except `seed`, and the body has 2 experiments.
   - Arms: exactly the §2.2 diff from the paired G body.
   - G / RA / RW for H24 / H25: the IDS-87b bodies with the source changed only.
   - After posting: COUNT(experiments) equals 2 (host) or 1 (graft), status queued, stored params equal the body.
5. **In-flow (per flow, before its TEST cell is read).**
   - The logged refit pools equal the pins.
   - The source genome hashes equal those its paired G loaded.
   - For AB-t, the per-fold quota availability is in the provenance.
6. **IDS-87b checks R and V**, as frozen there. R (the E re-score) matters because H24/H25 fly on worker ABI 34 and
   7600-7602 flew on ABI 29.

## 5. Primary metric and decision rule

**Primary cell.** TEST, GA `best_f1` source · `margin_val_cal`, macro F1, from the graft checkpoint, at stored full
precision.

**Part A: IDS-87b at n = 5 (G vs E). This is the GW transfer verdict (F1).**
- IDS-87b §5 n = 5 rule, verbatim: ADOPT on ≥ 4/5 positive, mean dF1 > 0, the FPR condition and mean dAcc ≥ 0;
  Luiz decides at 3/5 with mean dF1 > 0 and the FPR condition met; NOT ADOPT otherwise.
- Its verdict is recorded before any AB-t or A-t TEST cell is read.

**Part B: AB-t vs G, n = 3 first (r20421-23), extended to n = 5 only if ambiguous (Luiz 06/12, Q4).**
- dF1_s = F1(AB-t, s) − F1(G, s); dFPR_s and dAcc_s likewise.
- A seed is positive only if dF1 > 0. Ties, including the same pick as G (identical genome), are not positive.
- **FPR condition (IDS-87b §5 verbatim, against G):** mean dFPR ≤ +0.10 pp **and** mean AB-t TEST FPR ≤ 3.59 %
  (XGB raw top-20, measured).

At n = 3 (IDS-87b's n = 3 rule):
- **ADOPT-eligible:** 3/3 positive, mean dF1 > 0, the FPR condition, mean dAcc ≥ 0.
- **EXTEND to n = 5** (ambiguous): 2/3 positive with mean dF1 > 0, the FPR condition and mean dAcc ≥ 0.
- **NOT ADOPT:** anything else.

At n = 5 (only after EXTEND; adds r20424/25, both already flown in batch 2):
- **ADOPT-eligible:** ≥ 4/5 positive, mean dF1 > 0, the FPR condition over 5, mean dAcc ≥ 0.
- **Luiz decides:** 3/5 with mean dF1 > 0 and the FPR condition met.
- **NOT ADOPT:** anything else.

**Recipe outcome.**
- AB-t becomes the unswt graft recipe only if it is ADOPT-eligible (or accepted by Luiz) **and** G is adopted on
  unswt in Part A.
- If G is not adopted, the AB-t verdict is recorded, the unswt recipe stays E, and AB-t vs E is reported.
- An adopt with mean dFPR > 0 is reported as a Pareto move, never as "better on FPR".

**Attribution (information, never decides).** On the same seeds as Part B's last look:
- AB-t vs A-t, paired: the quota;
- A-t vs G: the ladder + floor.
Each is reported as a sign count, mean dF1 / dFPR / dAcc, and the picks.

**Sign error rates** (no effect, independent seeds, p = 0.5):
- n = 3: 3/3 adopts 0.125; 2/3 extends 0.375.
- n = 5 after an extend: ≥ 4/5 about 0.19.
- Ties count against AB-t. On unswr, A tied GW on 4/5.

**Comparators** (IDS-87b §5 table, measured, untuned, VAL-calibrated, temporal_3way TEST): XGB raw top-20
92.38 / 3.59 / 92.41; XGB 16b 92.09 / 3.64; RF raw top-20 91.87 / 5.16; RF 16b 90.62 / 7.34.

**Reported for every seed read:**
- the G, AB-t, A-t, RA and RW picks, or "base";
- all 7 threshold modes (Pareto points such as platt / beta are information only), with F1 / FPR / accuracy;
- cells;
- the quota availability;
- the one_se movement;
- E's GA row.

The primary cell is never replaced by the best of the others.

## 6. Stop / extend and readout order

No flow is stopped (IDS is never stopped); "stop" means the readout closes.

1. Freeze (this commit). IDS-87b Amendment 1 is committed with it.
2. Run checks Q, P, G-id and D on TRAIN, and commit their logs (the quota dict is frozen by that commit).
3. Post batch 1 and arm the batch-2 waiter.
4. H24 and H25 complete; the waiter posts batch 2.
5. **Read Part A** when G r20424/25 are done: checks R, V and 5, then each TEST cell once, then the IDS-87b n = 5
   verdict.
6. **Read Part B at n = 3** (r20421-23, AB-t vs G; A-t as information): check 5, then each TEST cell once, then the
   verdict.
7. Only under EXTEND, read r20424/25 AB-t / A-t, then the n = 5 verdict.

After the first AB-t TEST cell is read, §5 may change only to repair a failed check.

## 7. What will NOT be claimed

- **Not "the unswr GW map transfers".** The claim, if Part A adopts, is "the wide7 single-set strata, re-derived on
  unswt TRAIN, transfer". `strata_v2wide` is never flown on unswt.
- **Not "AB transfers"** unless Part B is ADOPT-eligible (or accepted by Luiz) on top of an adopted G.
- **Not AB's mechanism.** It is not claimed that Fuzzers-T recall drives any AB-t effect: F6 says that gap is absent
  on unswt TRAIN-CV.
- **No per-lever attribution beyond AB-t vs A-t (the quota) and A-t vs G (ladder + floor, confounded together).**
- **Not AB's literal quota pair:** the features are Q-gen's (F4).
- **Not a GA result.** The arms are "E plus a post-GA graft".
- **No VAL or CV number as a result, and never the best of the 7 modes × 5 genome types.**
- **Not "beats XGB" as a graft claim.**
- **No transfer to cicids or ciciot** from this prereg (§9 only describes what a port would need).

## 8. Selection and leakage notes

**TRAIN only (clean for unswt TEST):**
- `strata_t1` (IDS-87b);
- the per-fold and refit pools;
- the Q-gen quota features (the full-TRAIN contrast and pool);
- victims, draws, the (W, q) selection and the refit.

The held-out CV fold never enters its own pool. Shared with IDS-87b/89: the encoder cuts and the Q-gen statistic are
fitted on full TRAIN, so each fold's CV sees cut positions and quota features fitted with its held-out fold included.
That is TRAIN-internal, never VAL or TEST.

**Mechanical scaling.** B1-a (the widths) and B3-a (the quota size) are applied to AB's unswr values. No unswt number
enters them.

**Carried over from unswr, at the recipe level.**
- AB's levers come from the IDS-88 gap analysis on unswr VAL and TRAIN-CV. **AB was adopted after reading unswr TEST**
  (by overrule).
- unswr and unswt are partitions of the same corpus. So the decision to port AB was made after seeing unswr TEST rows
  that very likely include unswt TEST rows.
- No row-level information is carried. It is a recipe-selection effect, and it is disclosed.
- IDS-87b check L sizes the row overlap.

**Drafted after the IDS-87b n = 3 TEST read.** Nothing in the AB-t / A-t keys depends on it. The pairing is IDS-89's
structure. G's S-ceiling picks (F7) are a TRAIN-CV fact also visible in IDS-87b check D.

**Optimism inside TRAIN.** The strata were located from r20421-23's OOF errors on the folds the graft CV selects on.
This inflates the CV of the picks (check D), which is never reported.

## 9. Transfer to cicids and ciciot (what must be re-derived per dataset, on that dataset's TRAIN only)

1. **Hosts.** The dataset's adopted E-recipe GA winners (n = 3, then n = 5). Each needs `ids_k_folds` 5, binary,
   in-memory, `_3way`, as IDS-87b §2's eligibility list.
2. **Anchor features. This is the largest gap.** UNSW's TTL anchors have no cicids/ciciot analogue.
   - A TRAIN-only anchor rule is needed. Proposal, to be preregistered with the port: among the low-cardinality
     encoded features, take the 2-3 whose joint cells concentrate the most E OOF errors.
   - Continuous anchors cannot be expressed by `GraftStrataMap.member_mask`, which matches only exact raw values
     (`np.isin`). An interval or bucket rule form would be **new code** in `src/wnn/ids/graft_strata_map.py` plus a
     map-format field (Python, no wheel).
3. **Strata.** The IDS-87b rule:
   - a cell is a stratum if it holds ≥ 5 % of E's TRAIN-CV OOF errors and its RF-substitution dF1 is ≥ +0.05 on
     every host;
   - the positive is the attack category with the most E OOF FN in the cell;
   - the feature set is one 7-feature set per stratum, by greedy TRAIN 5-fold CV AUC on cut-E buckets.
   This is also the GW rule, so G = GW there by construction.
4. **Map file and registration.** `src/wnn/ids/graft_strata/<map>/<dataset>.json` plus an entry in
   `graft_settings.STRATA_MAPS`. That is code: one tuple entry plus a test, merged at worker idle. Pinned pool hashes.
5. **Widths.** B1-a against the unswr IDS-86/89 source sizes (219 / 209). The fine W step is round(8 · ratio).
6. **Quota.** The T-role stratum is the one ranked second by error share. The features come from Q-gen; the size
   from B3-a; the refusal from Q-gen step 5.
7. **Feasibility.** B2-a and the `max_neurons` Σq validator. The q ranges may need capping.
8. **The FPR condition**, re-pinned per dataset: the strongest measured classical FPR on that dataset's TEST, and an
   allowance scaled to its FPR base. On neto_full, 2.35 % benign makes accuracy a base-rate artifact.
9. **Scripts.** A dataset-parametrised derivation script (scripts only).

## 10. Resolutions (Luiz 06/12/2026 ~19:10 EST: "agree with the recommended approach")

1. **Q1: pure E hosts r20424/25 + graft-only G / RA / RW.** IDS-87b Amendment 1 is written in the IDS-87b doc and as
   a comment on Plane IDS-87.
2. **Q2: Q-gen**, with the unswr disclosure ({ct_srv_dst, dur}) kept.
3. **Q3: 2 bits per quota feature** (B3-a).
4. **Q4: house rule.** n = 3 first on r20421-23, n = 5 only if ambiguous, with no fresh-seed agreement requirement.
   G's n = 5 is mandated by IDS-87b and recorded before any AB-t TEST cell is read.
5. **Q5: AB-t paired with G.**
6. **Q6:** a new Plane story in the IDS project (**IDS-94**), linked to IDS-87/88/89, **and** the ladder-only arm A-t, for
   attribution (AB-t vs A-t isolates the quota).

## Pre-flight record (06/12/2026, TRAIN only; committed before batch 1 is posted)

Every run below used TRAIN only: VAL was dropped and TEST replaced by two TRAIN rows right after the load. Nothing was
written to the DB. All runs used `nice 10` on the idle worker box. Scripts: `scripts/ids94_quota_derive.py`,
`scripts/ids94_graft_dry_run.py`, `scripts/ids94_queue_flows.py`. Logs (untracked, on the WD volume):
`logs/ids/ids94/`.

**Check Q: PASS.** Q-gen on unswt T (strata_t1; contrast 8,770 TRAIN rows, Fuzzers 6,035, benign 2,735;
n = 2, W_min = 8, a = 2, |src| = 53). The table is identical on 7600, 7601 and 7602:

```
feature            pool  E[bits]@Wmin  reach  binds  rfgain share %
sbytes               23     2.706      yes    no       40.37
ct_srv_dst            4     0.471      yes    yes      25.33   <- pick
ct_src_dport_ltm      5     0.588      yes    yes      14.42   <- pick
proto                 1     0.118      no     yes      11.94
ct_dst_sport_ltm      2     0.235      yes    yes       5.40
Spkts                 2     0.235      yes    yes       1.46
Sjit                  5     0.588      yes    yes       1.07
```

- **Frozen quota:** `ids_graft_feature_quota = [{}, {"ct_src_dport_ltm": 2, "ct_srv_dst": 2}, {}]`.
- On unswt, Q-gen picks the same feature pair as unswr's AB (on unswr it would have picked {ct_srv_dst, dur}, §2.3).
- The full-TRAIN pools reproduce the IDS-87b pins on all 3 hosts: S 1efdca4ec066a2ec, T 8d8b8faba01c8438,
  U 8f03f3d029351484.
- **Erratum, wording only:** §2.3 step 3 says "a 100-tree RF". The rule also names "the selector's TREES and
  RF_SEED", which is what ran: `SeparatingBitSelector.TREES` = 200, RF_SEED = 20421, the same as the IDS-89 check-0
  script. No procedure change.

**Check G-id: PASS 3/3.** The IDS-87b G body through the dry-run harness on the current tree reproduces the stored
graft provenance of 7656, 7659 and 7662 exactly: every source's pick, the whole candidate table at float equality,
and the refit pool hashes.

**Checks P and D: PASS 6/6** (AB-t and A-t × 7600, 7601, 7602).
- Refit pools equal the pins.
- **Subset identity holds on every source.** Every G row the arm visited is float-identical: A-t, all G rows; AB-t,
  the q_T = 0 rows. The G rows AB-t did not visit are fine-pass rows off its own coarse picks.
- Quota availability (AB-t, 5 folds + full TRAIN): ct_src_dport_ltm 5 everywhere; ct_srv_dst 4-5. So n = 2 is
  always reachable.
- Every width fits.

**Picks on the best_f1 source.** These are TRAIN-CV selection numbers, never results:

```
host  G pick (CV F1)      A-t pick (CV F1)               AB-t pick (CV F1)    G's pick in AB-t's table
7600  S48q48 (94.223)     S48q48 (= G)                   S48q76 (94.210)      not visited (fine pass)
7601  S54q32 (94.286)     S41q100 T16q32 (94.221)        S54q40 (94.298)      94.286
7602  S51q56 (94.368)     S51q56 (= G)                   S51q56 (= G)         94.368
```

- One_se moved A-t on 7601 to a candidate with a lower CV than G's pick. This is the §1 known risk, and it is
  reported.
- Ties with G (identical genome, not positive under §5): A-t 2/3 hosts, AB-t 1/3.
- AB-t picks T on no best_f1 source. It picks T16q32 once, on the 7601 best_ce source.

**Measured dry-run time** (graft search only, TRAIN): G 98-256 s; AB-t 214-746 s; A-t 223-724 s. The stored G
flows took 2.2-5.7 min, about 1.3 × their dry run. So an AB-t or A-t flow is about 5-16 min, and the 10 of them
about 1.5-2.5 h, inside the §4.3 range.
