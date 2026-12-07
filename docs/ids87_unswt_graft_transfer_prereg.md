# IDS-87b: the IDS-86 focused graft on unswt (temporal_3way) with strata re-derived on unswt TRAIN (`strata_t1`), preregistration (01/12/2026)

Status: **FROZEN** (IDS-87b; Luiz 01/12/2026: "freeze IDS-87b as drafted, with U's q capped at 32, and post it after the deploy"). This commit is the freezing commit. No IDS-87b flow is posted and no graft TEST cell
is scored before the freezing commit. Same TRAIN-only checks as IDS-87:
- P: PASS;
- D: non-baseline pick on 3/3 hosts.
The VAL/TEST checks (R, V) run after the freeze, on the deployed B1-a/B2-a code.

> **IDS-87b supersedes the IDS-87 (strata_v1) version (Luiz 01/12, option 2).**
>
> With `strata_v1`, found on unswr, check D picked **baseline** on all three hosts. G would have equalled E, and the
> rule would have returned NOT ADOPT whatever TEST said.
>
> IDS-87b re-derives the strata from **unswt TRAIN 5-fold CV only** (`docs/ids87b_unswt_strata.md`):
> - the anchor patterns S (254,1), T (254,2) and U (62,1), each with its positive category;
> - one 7-feature pool set per stratum;
> - the widths, by the unchanged B1-a rule.
>
> Check D with `strata_t1` picks a graft on **3/3** hosts, each above baseline CV F1 by more than 1 SE: S48q48 +0.072,
> S54q32 +0.121, S51q56 +0.158 pp. CV FPR goes down on all three. These are TRAIN-CV selection numbers, not results.
>
> The decision rule (§5) is unchanged. No unswt VAL or TEST number was read for any of this.

**What is transferred.** The IDS-86 graft **procedure** (`docs/ids86_focused_graft_prereg.md` §2 + Amendment 1,
design rev 3 `docs/ids_focused_graft_phase_design.md`), unchanged, onto the adopted unswt E winners (IDS-73 cut E,
dedupe on, adopted 22/11). The **strata are unswt's own**, derived on unswt TRAIN (`strata_t1`). The framing is
**frozen procedure, strata derived on unswt TRAIN**.

Vocabulary follows CLAUDE.md:
- TRAIN = fit, including the 5-fold CV that selects the graft;
- VAL = tuning (threshold calibration only here; nothing in this prereg is set from unswt VAL);
- TEST = report, touched once.

## 0. Pre-flight findings and their resolution (TRAIN only, 01/12)

Source: `scripts/ids87_graft_pool_check.py` (CPU, no Rust cache, VAL and TEST never loaded into any scorer).
First run on the unscaled IDS-86 keys: `logs/ids/ids87/graft_pool_check_train.txt`.

**B1. Arm G could not build any frozen width.** The unswt hosts use the 16-bit encoder (`ids_n_bits` 16, 287
encoded bits), where unswr used 64 bits per feature (1104 bits). The focused source (separating pool ∪ anchors) on
full TRAIN holds S 50 + 11 = 61 bits and T 53 + 11 = 64 bits, but the frozen widths start at 80. `FocusedGraft._draw`
refused (`W=80 needs 78 non-anchor bits`) at the first G candidate.

**Resolution B1-a (Luiz, 01/12): the width ladder is scaled by the source-size ratio.** The rule was fixed before any
unswt number, and it rescales widths only:
- W_unswt = round-half-up(W_unswr · |source_unswt| / |source_unswr|);
- per stratum: S ratio = 61 / 219 = 0.2785, T ratio = 64 / 209 = 0.3062;
- the |source_unswr| values are the IDS-86 pins (205 + 14, 195 + 14).
- The fine pass's width step scales the same way: round(8 · 0.2785) = 2. It is a new key, `ids_graft_fine_step_w`.
- q, the q fine step (8) and the radius (3) are **unchanged**. q counts neurons, and the unswt winners have the
  same ~250-neuron clusters as unswr (250 + 249), so the replaced fraction is the same as on IDS-86 (Σq ≤ 164 of
  249 after clipping).
- **IDS-87b:** the same rule, applied to the `strata_t1` sources, gives:
  - S: 74 / 219 = 0.338 (the S ladder);
  - T: 53 / 209 = 0.254 (the T width);
  - U: 37 / 209 = 0.177 (the T width);
  - fine W step round(8 · 0.338) = 3.
  The ladder is in §2.

**B2. Σq exceeded the smallest cluster of some non-reporting sources.** The largest Σq is 188 (conservative). Four
winners have a 45–49-neuron cluster: 7600 best_ce (47) and best_fpr (48 / 47), and 7602 best_ce (45) and best_fpr
(49). `FocusedGraft.victims` refused, and that failed the whole flow.

**Resolution B2-a (Luiz, 01/12):**
- A candidate with Σq ≥ the source's smallest cluster is **infeasible for that source**. It is skipped, logged,
  never scored and never picked.
- The baseline always stays.
- Code: `GraftStrategy._feasible_q`, `FocusedGraft.min_cluster_neurons` (branch `ids87-graft-transfer`).
- The reporting best_f1 sources (250 / 249) lose no candidate.
- Check D: 7600 best_ce and best_fpr keep 8 of 39 coarse candidates; 7602 best_ce keeps 8 and best_fpr 11.
- **IDS-86 is unchanged:** every IDS-86 source population's smallest cluster is 234 or 242 > 188, so the filter
  never fires there. Regression evidence is in §4.

## 1. Hypothesis

**Claim.** The IDS-86 post-GA graft (TTL-anchored, S/T-focused neurons replacing E neurons, (W, q) chosen on
5-fold TRAIN CV under the one-SE guard and the CV-FPR bound) makes unswt E better on TEST, paired on the same genome.

The strata (`strata_t1`, IDS-87b; rule and derivation in `docs/ids87b_unswt_strata.md` §1-§2, unswt TRAIN only):
- S = `sttl==254 & ct_state_ttl==1`, Fuzzers vs benign (unswt TRAIN: 33,009 rows; 11,704 Fuzzers, 7,557 benign).
  Features: sbytes, smeansz, ct_srv_dst, ct_dst_sport_ltm, service, dmeansz, Sintpkt.
- T = `sttl==254 & ct_state_ttl==2`, Fuzzers vs benign (78,859 rows; 6,035 Fuzzers, 2,735 benign).
  Features: sbytes, ct_srv_dst, ct_src_dport_ltm, ct_dst_sport_ltm, Spkts, proto, Sjit.
- U = `sttl==62 & ct_state_ttl==1`, Analysis vs benign (16,346 rows; 551 Analysis, 1,148 benign).
  Features: ct_dst_sport_ltm, smeansz, dur, sbytes, tcprtt, Sjit, Sintpkt.

On TRAIN-CV, S holds 67 % of E's OOF errors, T 23 % and U 9 %.

**Expected on TEST:** macro F1 up (direction only; no magnitude carried over from unswr, whose base rate,
partition and encoder differ); FPR not up beyond the §5 margin.

**No VAL expectation.** No unswt VAL analysis was run for this prereg and none will be run before the freeze.

## 2. Frozen procedure

The graft keys are the IDS-86 §2 keys **verbatim**, including Amendment 1 (the focused draw seed
`default_rng([seed, hash(G), s, c, j, W_s])`; refusal with `undersample_majority=true`). They are imported, not
retyped, from `scripts/ids86_queue_graft_flows.py` (`GRAFT_COMMON`, `ARMS`). The exceptions are:
- the IDS-87b strata keys (`T1_KEYS`): map, strata, qs and refine;
- the three width keys of B1-a, which `scripts/ids87_queue_graft_flows.py` derives with the §0 rule. It asserts that
  the rule still gives the ladder below (`IDS87_LADDER`).

```
ids_graft_strata_map        strata_t1                                     IDS-87b (IDS-87: strata_v1)
ids_graft_strata            ["S", "T", "U"]                               IDS-87b (IDS-87: ["S", "T"])
ids_graft_bit_rule          rfgain80_v1
ids_graft_widths            [[27,30,32,35,38,41,43,46,49,51,54], [20], [14]]   B1-a on the t1 sources 74 / 53 / 37 (IDS-86: [[80..160 step 8], [80]])
ids_graft_qs                [[0,16,32,64,100], [0,32,64], [0,32]]          S, T = IDS-86 S, T; U capped at 32 (validator: largest Σq < max_neurons 250)
ids_graft_search            coarse_fine
ids_graft_coarse_widths     [[27,41,54], [20], [14]]                      B1-a
ids_graft_refine            [true, false, false]                          S refined (as IDS-86 S); T, U coarse only (as IDS-86 T)
ids_graft_fine_step_w       3                                             B1-a: round(8 · 74/219)
ids_graft_fine_step / _radius   8 / 3                                     the q step and radius, unchanged
ids_graft_select            one_se
ids_graft_fpr_margin        0.00033
ids_graft_anchor_bits       2   (RW: 0)
ids_graft_replace_rule      random_lastcopy_v1
ids_graft_pool              focused | anchored_random | random
ids_graft_seed              = flow seed (default)
ids_graft_source_flow       7600 | 7601 | 7602
```

**Reachable widths:**
- S: the coarse points {27, 41, 54}, plus the fine pass's ±3 steps of 3 around the coarse pick, clipped to
  [27, 54]: {27, 30, 33, 36}, {32, 35, …, 50} and {45, 48, 51, 54}.
- T: {20} only; U: {14} only (neither is refined).
- Every reachable width fits its source (S 74 bits, T 53, U 37; check P).
- Every graft neuron is ≤ 54 bits, so no cluster mixes a neuron wider than 64 bits. The ABI-32 guard is not
  triggered; the worker is ABI 34 anyway.

As on IDS-86, `ids_graft_widths` is the ladder written out. With `coarse_fine` the search visits only the coarse
points and the fine reach.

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
  With the B1-a ladder (≤ 45 bits) `graft_mixes_wide` is false, so the ABI-32 guard does not apply; the deployed
  worker is ABI 34 regardless.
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
commit. IDS-87b values (`strata_t1`, 01/12, identical on all three hosts; the cut-E encoder came out the same for
each seed; `logs/ids/ids87b/graft_pool_check_t1.txt` and `ids87b_pools.py` agree):

| stratum | bits (separating + anchor) | pool hash (with anchors) |
|---|---|---|
| S | 63 + 11 = 74 | **1efdca4ec066a2ec** |
| T | 42 + 11 = 53 | **8d8b8faba01c8438** |
| U | 26 + 11 = 37 | **8f03f3d029351484** |

A flow's refit pools must reproduce these. If they do not, the run is invalid until explained. Per-fold pools are
logged, not pinned. (The superseded `strata_v1` pins on unswt were S 61 bits 19a704736241a1de, T 64 bits
2ed64f6a573e852e.)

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
- **None of r20421-23 is a tuning genome on unswt** (no unswt VAL analysis set any range). Their TRAIN-CV OOF errors located strata_t1 (§8).

**Pre-TEST checks.** All must pass before any graft TEST cell is read; any mismatch stops the protocol until
explained.

1. **P — pools and feasibility (TRAIN only). Status 01/12: PASS on the IDS-87b (strata_t1) bodies.**
   - Script: `scripts/ids87_graft_pool_check.py`; output `logs/ids/ids87b/graft_pool_check_t1.txt`.
   - It reports encoder bits, anchor bits (11), strata sizes and the full-TRAIN pools (the §2 pins).
   - Every reachable width fits its source.
   - Every best_f1 source keeps 78 of 78 coarse candidates, and every source keeps at least one non-baseline
     candidate.
   - History: the IDS-87 strata_v1 run is `logs/ids/ids87/graft_pool_check_train_b1a.txt` (PASS). The first run on
     the unscaled keys failed (B1, B2): `graft_pool_check_train.txt`.
2. **R — E re-score bit-identity on worker ABI 34** (specified, not run: it scores VAL and TEST). Re-score the three stored best_f1 winners on the deployed
   worker with no search (as `logs/ids/ids86/e_rescore_abi34.txt`). VAL `margin_val_cal` F1 must equal 92.759 /
   92.466 / 92.655; the stored TEST cells must equal F1 92.893 / 92.541 / 92.775 and FPR 3.897 / 2.962 / 3.622; the
   winners loaded by `ids_graft_source_flow` must have the stored genome hashes (27572f9b…, 350bd061…, fc599772…;
   already confirmed read-only by check P's loader). This matters more than on IDS-86: the hosts were flown on
   ABI 29 with **mixed 32–34-bit clusters**, a code path the IDS-86 re-score (uniform 80b) did not cover.
3. **D — the full IDS-87b procedure on TRAIN CV. Status 01/12: RUN; a non-baseline pick on 3/3 hosts.**
   - Script: `scripts/ids87_graft_dry_run.py`, on the branch code, for the G arm and every source. VAL is dropped
     and TEST is replaced by two TRAIN rows.
   - Output: `logs/ids/ids87b/check_d_dry_run_t1_G_{7600,7601,7602}.txt`. It took 135 s, 437 s and 186 s.
   - Table: `logs/ids/ids87b/check_d_table_t1.txt`. SE is over the 5 paired per-fold F1 differences.
   - Per-fold pool sizes: S 63–65, T 40–44, U 22–26.
   - B2-a skipped 63–69 of 78 coarse candidates on the four small-cluster sources and graded the rest.

   | host | best_f1 source | CV F1 base (FPR) | pick: CV F1 (FPR), dF1 ± SE | candidates > base / > base + 1 SE |
   |---|---|---|---|---|
   | 7600 | 27572f9b… | 94.151 (8.916) | **S48q48**: 94.223 (8.412), +0.072 ± 0.021 | 50 / 43 of 99 |
   | 7601 | 350bd061… | 94.165 (9.946) | **S54q32**: 94.286 (9.537), +0.121 ± 0.027 | 43 / 39 of 99 |
   | 7602 | fc599772… | 94.210 (9.727) | **S51q56**: 94.368 (9.039), +0.158 ± 0.019 | 43 / 40 of 99 |

   - These are TRAIN CV numbers that drive the selection, not results. They are the best of 99 on the folds that
     also located the strata, so they are optimistic.
   - Every pick is S only.
   - Non-reporting sources picked: 7600 best_ce S35q32; 7601 best_ce S54q100 and best_acc S51q80; baseline for every
     best_fpr and for 7602 best_ce.
   - The strata_v1 version (IDS-87) picked baseline on 3/3: `logs/ids/ids87/check_d_dry_run_G_*.txt`.
   - **Width confound:** every pick is at W 48–54, above strata_v1's reach (≤ 45), because the t1 S source is larger.
     On TEST, arm RA separates focus from width + count. Information only (TRAIN CV, `logs/ids/ids87b/check_d_table_t1_RA.txt`):
     the RA arm through the same procedure picks **baseline on 3/3**, with at most 2 of 77 candidates above base.
     On CV the gain is therefore the focused pool, not the width.
4. **V — graft-path parity on VAL** (as IDS-86 §4.2, `scripts/ids86_graft_parity_val.py`).
   - Production in-cluster graft vs the separate-group combination, on the 3 hosts, within float tolerance.
   - The candidate is fixed here, because unswt has no VAL knee: **S27q16** (the first S candidate in tie order;
     the IDS-87 choice was S22q16 under strata_v1).
   - Specified, not run. It scores VAL, so it runs after the freeze, on the deployed code.
   - Because every graft neuron is ≤ 64 bits, this is the IDS-83-free path.
6. **C — the B1-a/B2-a code leaves IDS-86 unchanged (code regression, TRAIN only). Status 01/12: see below.**
   - Unit and e2e tests: `tests/test_ids_graft_unit.py`, `tests/test_ids_graft_e2e.py` (57 pass).
     - B2-a skips without refusing, and is a no-op when every cluster is larger (same candidates, same order, same
       pick).
     - `ids_graft_fine_step_w` resolves and steps W by 2 while q keeps 8.
     - An unset `fine_step_w` leaves the settings dict unchanged.
   - Static check `scripts/ids87_ids86_regression.py static` → `logs/ids/ids87/ids86_regression_static.txt`: **PASS**.
     - For every completed IDS-86 graft flow (7645–7652), the new code's settings dict equals the settings stored
       in its resume partials (27 of 27).
     - The smallest cluster over every source population (234 or 242) is above the largest Σq (188), so B2-a is a
       no-op there.
   - Knee dry run on 7591–7593 with the new code vs the ABI-33 logs, and the full frozen procedure of 7645
     re-run with the new code vs its stored partials (`ids86_regression_knee_*.txt`,
     `ids86_regression_full_7645.txt`):
     - knee on 7591, 7592 and 7593: **IDENTICAL** (pools, per-fold pool sizes, every CV metric, every pick);
     - full 7645 (294 candidates × 5 folds, about 3 h while sharing the GPU with the worker): running **detached**
       at 01/12 20:2x UTC. The deploy waiter **refuses to merge unless that log ends `FULL: PASS`**, so the code
       cannot land on the worker without it.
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

No flow is stopped (IDS is never stopped); "stop" means the readout closes. Extension to n = 5
happens only under EXTEND, with this procedure unchanged and no unswt-VAL re-tuning in between.

**Order relative to IDS-86.** Luiz ADOPTED G on 01/12. IDS-86 continues to n = 5 for the paper only, and IDS-87
does not wait for it.

**Deploy (B1-a/B2-a code).** The worker spawns one `flow_runner` per flow from the main-tree editable install, so a
main-tree edit would reach the next IDS-86 flow mid-cohort. The code therefore lives on branch
`ids87-graft-transfer` (worktree `.claude/worktrees/ids87-graft`) and lands only at a worker-idle point.
- Idle means no running or queued flow and no flow_runner process, on two polls 120 s apart.
- At 01/12 the earliest such point is after the IDS-86 queue drains. 7654 and 7655 are full E + GA + graft flows,
  about 11 h each on unswr, so that is about 02/12 evening (my estimate, not measured), later if the IDS-86
  r20424/25 controls are queued first.
- `scripts/ids87_deploy_waiter.sh` (detached) waits for idle, requires `FULL: PASS` from the IDS-86 full
  regression, re-runs the graft suites, merges the branch into the
  main tree, and restarts the worker through `scripts/worker_swap.py --auto-detect-running`. No flow is running at
  that point, so nothing is interrupted.
- It then verifies the new worker and `KNOWN_PARAMS`, validates the 9 bodies (dry run) and pushes.
- Log: `logs/ids/ids87_deploy.log`, with `!!` on any failure.
- It never posts a flow.

Readout order:
1. freeze;
2. deploy DONE;
3. checks R and V;
4. Luiz posts the 9 flows;
5. each TEST cell is read once;
6. the n = 3 decision.

## 7. What will NOT be claimed

- **Not a GA result**, and not a procedure tuned on unswt: the graft is the IDS-86 recipe (plus the B1/B2
  resolution, stated as such) applied without unswt VAL.
- **Not "the unswr strata generalise across splits"**: IDS-87b uses unswt's own TRAIN-derived strata, and
  `strata_v1` was not adopted for unswt (its check D picked baseline 3/3).
- **Not that the focused bits are the active ingredient**, unless G beats RA on TEST in the same direction.
- **No VAL number, no CV score of the pick, never the best of the TEST cells.**
- **Not "beats XGB"** as a graft claim: E already leads XGB raw on mean F1 (92.74 vs 92.38) with FPR 3.49 vs 3.59;
  the graft claim is only G vs E, paired.
- **No ordering of G vs E from a provisional read** (any read before all 3 seeds complete).
- No transfer to cicids or ciciot (`strata_v1` and `strata_t1` exist only for unsw-nb15).

## 8. Selection and leakage notes

**TRAIN only (clean):** the separating-bit pools (per fold from the 4 training folds; full TRAIN at refit), the
victims and draws (seeded), the (W, q) selection (5-fold CV, one-SE, relative CV-FPR bound), the refit. The
held-out fold never enters its own pool.

**IDS-87b: the strata are derived on unswt TRAIN only (clean for unswt TEST).** The derivation is in
`docs/ids87b_unswt_strata.md`. Every choice below was made on unswt TRAIN through 5-fold TRAIN CV, with no unswt VAL
or TEST row in any model, threshold or count:
- the anchor patterns S, T and U;
- the positive categories;
- the 7-feature set per stratum;
- the U q cap (a validator bound, not a data choice).

**What IDS-87b removes.** unswr and unswt are two partitions of the same UNSW-NB15 corpus:
- unswr: random_3way, 1,584,259 rows;
- unswt: temporal_3way, 257,673 rows. Its 175,341 TRAIN / 82,332 TEST+VAL sizes match the published UNSW-NB15
  training / testing sets.

So the unswr analyses that found `strata_v1` (IDS-85/86, on unswr VAL and TRAIN) very likely saw rows that sit in
unswt TEST. Check L sizes this. IDS-87b reads no unswr row, so that row-level visibility is gone.

**Still carried over from unswr, at the recipe level:**
- the method (anchor-cell error decomposition, rfgain80, one-SE, B1-a width scaling);
- the anchor features (sttl, ct_state_ttl, dttl). They are re-confirmed on unswt TRAIN: S, T and U hold 99.8 % of
  E's OOF errors.
- k = 7 features (from the unswr wide7 probe);
- the q ranges, the 2-anchor rule and the 0.033 pp margin (IDS-86/86b).

None of these carries a unswt row.

**Optimism inside TRAIN.** The strata were located from the hosts' own OOF errors on the same folds the graft CV
selects on. This inflates the pick's CV (check D), which is never reported. TEST is untouched.

**Selection on CV is a best-of-many on TRAIN**; it inflates only the pick's CV score, which is never reported.
TEST stays a single read of the refit.

**Validation of the bodies (01/12, branch code, `python scripts/ids87_queue_graft_flows.py --quiet`, IDS-87b
`strata_t1`, `logs/ids/ids87b/body_validation_t1.txt`):** 9 bodies, 9 validated:
- `KNOWN_PARAMS` (no unknown key; `ids_graft_fine_step_w` and the `strata_t1` map are registered on the branch);
- `check_graft_phase` at ABI 34 (one `graft` phase, last and only, with `ids_graft_source_flow`);
- no non-`ids_graft_*` diff against each source flow.

Checks P and D (§4) add the run-time side that ingestion cannot see. On the main tree, the same validation passes
only after the deploy merges the branch (the waiter re-runs it).

## Amendment 1 (06/12/2026): n = 5 extension hosts are pure E flows + graft-only G / RA / RW

Luiz approved this on 06/12/2026 at about 19:10 EST (Q1 of `docs/ids_unswt_gw_ab_transfer_prereg.md`). It is
committed before any r20424/25 flow is posted and before any r20424/25 TEST cell exists.

The n = 3 read gave EXTEND (G vs E: dF1 +0.1054 / +0.2483 / −0.0156; mean FPR 3.310 %; mean dAcc +0.1117).

**What changes.** §4 described the r20424/25 extension hosts as "new unswt E flows + graft phase". They are instead:
- **pure E hosts**: flow 7600's two-phase body (grid_search → ga_neurons) verbatim, with only `seed` changed;
- **graft-only G, RA and RW flows** on each completed host, with the §2 bodies verbatim (only `ids_graft_source_flow`
  changes).

**Why.** All five G cells then come from the same graft-only path as the n = 3 cells (7656 / 7659 / 7662). The hosts
are byte-for-byte clones of the adopted E recipe.

**What does not change.** §1-§3 and §5-§8, the pins, the checks and the n = 5 rule. The n = 5 verdict is recorded
before any AB-t / A-t TEST cell of the unswt GW/AB transfer prereg is read.
