# IDS-95: porting the GW graft recipe to CIC-IoT-2023 (subsample) and CICIDS2017, preregistration

Status: **FROZEN, PRE-APPROVED by Luiz on 06/12/2026 at about 22:50 EST**, to be reviewed by him on 07/12. His
words: *"I don't want to have ids idle. Let's have your recommendations pre approved and tomorrow after I reviewed I
can discuss better and we could change if needed (unlikely)."*

Every open question of the draft is resolved below with my recommendation (§10, D1-D12). Any change after Luiz's
review goes in a dated amendment.

At this commit:
- the **E hosts** (§4, batch H) are the only flows posted. They need no new code.
- No graft flow is posted. The graft needs the strata derived on TRAIN from those hosts, and a small worker code
  change (§6). That code lands only at a genuine worker-idle swap.

Plane story: **IDS-95** (relates to IDS-88 GW, IDS-87b, IDS-94).

Template: IDS-94 (`docs/ids_unswt_gw_ab_transfer_prereg.md`) §9, which is the starting point here.

Vocabulary follows CLAUDE.md:
- TRAIN = fit, including the 5-fold CV that selects the graft and every derivation in §2-§3;
- VAL = tuning (threshold calibration only);
- TEST = report, touched once.

> **Short version.**
> - **Datasets:** CIC-IoT-2023 neto subsample random_3way (1.14 M TRAIN rows) and CICIDS2017 random_3way
>   (2.26 M). Not CICIDS temporal: it is class-disjoint. Not the 46 M CIC-IoT set: too slow for a graft CV.
> - **Hosts:** the unswr E recipe (IDS-70 E, flow 7593: cut E, BINARY vote nb02, fixed 80b, 64b/feature,
>   desirability) ported verbatim, plus the TRAIN-only top-20 ranking. 3 seeds per dataset (r20421-23), CIC-IoT
>   first. No existing flow can be reused as a host.
> - **Graft:** GW-x is the GW procedure. The strata are re-derived on each dataset's TRAIN by the IDS-87b rule,
>   extended with a TRAIN-only anchor rule. The anchor cells are cut-E buckets, which needs a **range-matching
>   strata rule: Python code, no wheel, no ABI bump**.
> - **Arms:** E, GW-x (primary), RA (focus control). RW is dropped.
> - **Decision:** GW-x vs E, n = 3 first, Luiz's style.

## 0. Pre-flight findings (DB read-only, code and docs; no VAL or TEST row read)

**F1. CICIDS2017 temporal is unusable.** It is class-disjoint: TRAIN and TEST share no attack class, and macro F1 is
0.077 for RF (memory `project_cicids_temporal_degenerate`). Every CICIDS cohort already uses random. →
**random_3way.**

**F2. CIC-IoT-2023: the subsample, not the 46 M set.**
- `ciciot2023_neto_subsample` random_3way has 1,143,802 TRAIN and 142,975 TEST rows.
- The graft runs a 5-fold CV over every candidate. On 37.3 M TRAIN rows that is days per flow, with a known memory
  history (`project_46m_oom_fixes`).
- The 46 M set stays the IDS-6 production run.

**F3. No existing flow can be reused as a host.**

| prior flows | dataset | recipe | seeds | ABI | why not a host |
|---|---|---|---|---|---|
| IDS-47 7218-7244 (completed) | cicids, ciciot | BINARY **lattice**, 4-34 / 4-100 bits, 96b, **no cut E** | r20419-21 only | 22 / 24 | not the E recipe; r20422/23 cancelled; old ABI |
| IDS-56C 7531 / 7533 (completed) | cicids | lattice, 96b, zscore, no cut E | r20419 / 20 | 29 | not E; wrong seeds |
| IDS-56C/UC 7535-7566, IDS-59 7574-76, IDS-52 / IDS-55 (paused, held since 20/11) | both | lattice or QUAD, no cut E | r20419-23 | — | never completed; not E |
| IDS-47 QUAD 7343-7347 | both | QUAD 1m | r20419/20 | — | not BINARY |

- The held paused flows stay paused. This prereg does not touch them.
- Cut E was adopted on both UNSW splits (IDS-70/73). It was never flown on cicids or ciciot.

**F4. The graft code is dataset-generic except for the strata map.**
- `GraftStrataMap.load(version, dataset_name)` reads `graft_strata/<version>/<dataset>.json`.
- The loaders keep the rule columns for every dataset (`retain_train_columns`).
- Positives are category names (CICIDS 15 classes, CIC-IoT 8).
- Anchors must be encoded features.
- The refusal list (`GraftSettings._validate_flow`) passes for the §2.1 hosts: binary, k = 5, memory storage, no
  undersampling, no receptive fields.
- Two things need code (§6):
  1. A new map name must be added to `graft_settings.STRATA_MAPS`.
  2. Rules match exact raw values only (`np.isin` in `member_mask`). The UNSW anchors were small-integer TTL fields.
     cicids and ciciot have no such features: their top-20 are continuous flow statistics (IAT, rates, sizes, ports).
     A cell defined by a cut-E bucket is an interval.

**F5. The comparators that exist are not the ones the decision uses.**
- `docs/multiclass_baselines/{cicids2017,ciciot2023_neto_subsample}_random_3way.json` hold single-seed RF/XGB
  binary at threshold 0.5, not VAL-calibrated:
  - cicids RF 99.72 F1 / 0.069 % FPR, XGB 99.69 / 0.073;
  - ciciot RF 98.75 / 7.12, XGB 98.61 / 7.50.
- The UNSW tables use `seed_baselines.py` rows: raw top-20 and thermo at the cohort width, VAL-calibrated
  F1-optimal threshold, seeds r20419-23 (`logs/ids/unsw_headroom_1611/bl_*.jsonl`). That script is UNSW-only.
- → **To compute (§5):** RF and XGB, raw top-20 and thermo64-cut-E, 5 seeds, on both datasets, with a
  dataset-parametrised copy, `scripts/ids95_seed_baselines.py`. CPU only, off-worker.

**F6. Base rate.**
- CIC-IoT subsample is attack-heavy: benign is 14.0 % of TRAIN (load smoke test), and RF's FPR is 7 %. Accuracy
  leans on the attack majority.
- CICIDS is about 80 % benign and nearly separable (RF 99.7). The RF − E gap may be too small for any stratum to
  pass the +0.05 rule. That would be a valid "no pocket" outcome (§5).

**F7. Memory.**
- The unswt flow_runner runs at about 7 GB RSS. The unswr 80b hosts ran alongside one controller run.
- CICIDS TRAIN is 1.8× unswr's rows. 64b/feature × 20 features = 1,280 encoded bits = 160 B/row packed, about
  0.4 GB for CICIDS.
- **Measured load (06/12, TRAIN + VAL + TEST encoded):** ciciot 1,237 bits, max RSS 5.0 GB; cicids 1,280 bits,
  max RSS 9.4 GB (`logs/ids/ids95/load_smoke.txt`).
- With the GA's sparse 80b memories, the estimate is 10-25 GB per host. That is inside the 64 GB box with one
  controller (16 GB budget).
- The kill-on-memory-climb rule applies to the first cicids host.

## 1. Hypothesis

**H-GW-x.** On each dataset, the GW procedure improves E on TEST, paired on the same genome. GW is a post-GA graft of
anchor-cell-focused neurons, with (W, q) chosen on 5-fold TRAIN CV under one-SE and the CV-FPR bound. Here it runs
with strata re-derived on that dataset's TRAIN only.

Expected: macro F1 up, direction only.
- On ciciot the prior is moderate: there is a real RF − WNN gap to target.
- On cicids it is weak: the dataset is near-saturated (F6), and a "no pocket" outcome is likely.

No magnitude is carried over from UNSW.

## 2. Frozen procedure

### 2.1 Hosts (E)

- Flow 7593's body **verbatim**, with exactly these changes:
  - `ids_dataset` → `ciciot2023_neto_subsample` | `cicids2017`;
  - `ids_feature_ranking` → `train_only` (D3);
  - `seed`.
- Two phases (grid_search → ga_neurons). No in-flow graft (graft-only flows later, the IDS-94 pattern).
- The kept recipe: cut E (`info_gain_mc`), vote nb02 (0.02), min = max bits 80, 64b/feature, encoding dedupe off,
  desirability + harmonic_rank with weights f1 .35 / fpr .35 / acc .2 / ce .1, blend_cluster, 2 clusters,
  max_neurons 250, pop 50, 250 generations, patience 5, k = 5 CV, random_3way.
- The CE anchor key is inert (deprecated 27/08; it is derived per task).
- Script: `scripts/ids95_queue_hosts.py`. It validates `KNOWN_PARAMS`, `check_graft_phase` at ABI 34, the phases,
  that the diff from 7593 is exactly the two keys plus seed, and that the ranking file exists.

### 2.2 Strata derivation (TRAIN only, per dataset, on its 3 completed hosts; the IDS-87b rule plus an anchor rule)

Inputs per host:
- E's TRAIN-CV OOF margins (Rust `export_neuron_outputs`, the host's own `train_fold_rows`);
- RF raw top-20 OOF probabilities (100 trees, depth None, seed 20421), on the same folds;
- each model read at its own OOF F1-optimal threshold.

The steps:

1. **Anchor candidates.** Each of the 20 encoded features. A feature's cells are its cut-E buckets: the raw-value
   intervals between consecutive fitted cuts. The encoder's cuts are fitted on full TRAIN; check S asserts they are
   the same on the 3 hosts.
2. **Anchor choice (new).** For every feature pair (190 pairs), and every single feature, partition TRAIN into joint
   cells.
   - Score = the sum, over the 3 cells with the largest RF-substitution dF1, of that dF1. RF-substitution dF1 is the
     macro-F1 change when RF's OOF predictions replace E's in one cell, as in IDS-87b §1.
   - Take the minimum over the 3 hosts. Pick the best-scoring anchor set; ties go to fewer features, then name order.
   - On UNSW this rule is meant to find the TTL cells. Check S reports, as information, what it picks on unswt TRAIN.
3. **Strata.** A cell is a stratum if it holds ≥ 5 % of E's OOF errors and its RF-substitution dF1 is ≥ +0.05 pp on
   every host. At most 3 strata, ranked by error share.
4. **Positive per stratum.** The attack category with the most E OOF FN in the cell, contrasted with benign. A cell
   whose errors are mostly FP keeps the top-FN category as its positive, as IDS-87b T and U did.
5. **Feature set.** One 7-feature set per stratum (the wide7 / GW rule), by greedy forward selection on 5-fold
   stratified CV AUC of the stratum's TRAIN contrast. It uses cut-E buckets and excludes the anchors.
6. **Map.** `strata_x1/<dataset>.json`:
   - anchor features = the step-2 set;
   - each stratum's rule = the cell's intervals (the §6 range form), positive, negative "benign" and the feature set;
   - full-TRAIN pool hashes are pinned.
7. **"No pocket".** If no cell passes step 3, GW-x is not flown on that dataset, and no graft TEST cell exists for it.

### 2.3 GW-x graft keys (per dataset; IDS-88 GW keys plus B1-a)

These are GW's keys verbatim (from 7669-7673 / 7719): `rfgain80_v1`, `coarse_fine`, refine S-only, fine step 8 /
radius 3, `one_se`, `fpr_margin` 0.00033, `random_lastcopy_v1`, `focused`, anchor_bits 2, seed = flow seed.

The changes:
- `ids_graft_strata_map` = `strata_x1`, with `ids_graft_strata` = the derived names.
- **Widths, B1-a:** W_x = round-half-up(W_GW · |source_x| / 219), where 219 is GW's own full-TRAIN S/T source
  (v2wide). The rank-1 stratum scales GW's S ladder [80..160/8] (coarse [80, 120, 160]); the others scale GW's T
  [80]. The fine W step = round(8 · ratio). Every width ≤ its smallest per-fold source (check P).
- **q:** GW's [0,16,32,64,100] for the rank-1 stratum and [0,32,64] for the others. A third stratum is capped at
  [0,32], as IDS-87b U, so the largest Σq stays below 250. B2-a skips infeasible candidates.
- No AB keys: the unswr recipe reverted to GW on 06/12.

### 2.4 Report path

As IDS-86/87b/94:
- the sources are the GA's reported winners;
- the pick is refit on full TRAIN;
- VAL recalibrates all 7 threshold modes;
- TEST is read once, from the graft experiment's `test_summaries`.

## 3. Arms

| arm | what | role |
|---|---|---|
| **E** | host GA Neurons checkpoint | control |
| **GW-x** | `strata_x1` focused graft, §2.3 | **primary** |
| **RA** | the same procedure, `anchored_random` pool (2 anchors + uniform bits) | focus control, information only |
| RW | — | **dropped (D7)** |

Why RA is kept and RW is dropped:
- On a new dataset, "the focused pool is the active ingredient" is the claim that needs a control. RA isolates
  focus at equal widths, q and victims.
- RW (no anchors) picked baseline 2/3 on unswt and adds no decision information. Dropping it saves 6 flows
  (about 3-6 worker hours).

## 4. Hosts, seeds, queue and cost

- **n = 3 first:** r20421, r20422, r20423 per dataset. Extend to r20424/25 only under §5 EXTEND.
- Order (D9): **ciciot r20421-23, then cicids r20421-23**, FIFO behind IDS-94 (posted after 7740).
  - CIC-IoT has the real RF gap.
  - Its hosts have fewer rows, so its derivation can start first.
- Load smoke test before posting (TRAIN/VAL/TEST shapes, encoded bits, benign share, RSS):
  `logs/ids/ids95/load_smoke.txt`.

| item | basis | estimate |
|---|---|---|
| 3 ciciot hosts | unswr E 9.7-14.7 h at 1.27 M rows; ciciot 1.14 M | ~9-16 h each, **27-48 h** |
| 3 cicids hosts | 1.8× unswr rows | ~15-26 h each, **45-78 h** |
| 6 GW-x + 6 RA graft-only | unswr GW 20-40 min; scaled by rows | **6-12 h** |
| derivation (off-worker CPU), comparators (CPU) | | 2-4 h each, in parallel with the hosts |
| **worker total** | | **≈ 3.3-5.7 days** |

**Rough schedule** (EST, estimates):
- IDS-94 drains about 00:15 on 07/12.
- ciciot hosts: about 07/12 00:15 → 08/12 00:00-09/12 00:00.
- cicids hosts: then to about 10/12-11/12.
- ciciot derivation as soon as its 3 hosts are done.
- The code swap at the first genuine idle (§6). The graft flows after it.

**The idle conflict (stated for Luiz).**
- With all 6 hosts queued back to back, the first genuine idle comes only after the cicids hosts. The ciciot grafts
  would wait about 2-3 days for the code swap.
- Luiz can open an earlier idle window by holding the not-yet-started cicids hosts (PATCH `pending`, a queued-only
  action), swapping, then re-queueing. I did not do that: no reorder without his word.

## 5. Primary metric and decision rule (per dataset, independently)

**Primary cell.** TEST, GA `best_f1` source · `margin_val_cal` (the 2-cluster val_cal analogue), macro F1, from the
graft checkpoint, at full precision. dF1_s = F1(GW-x, s) − F1(E, s), likewise dFPR and dAcc, paired on the same
genome. A baseline pick or a tie is not positive.

**FPR condition (fixed now, before any host exists).**
- **(F-a)** Mean dFPR ≤ 0.037 × E's mean TEST FPR. This is IDS-86's relative allowance (+0.01 pp on a 0.27 % base),
  the same scaling IDS-87b used.
- **(F-b)** If E's mean TEST FPR is at or below the lower of the measured raw-top-20 RF and XGB mean TEST FPRs (§0
  F5, computed before the read), GW-x's mean must stay at or below that value too. Otherwise (F-b) is reported, not
  gated, because E is already above the classical FPR and the graft cannot be blamed for it.

**Rule (Luiz's style, IDS-87b):**
- **n = 3:**
  - ADOPT: 3/3 positive, mean dF1 > 0, the FPR condition, mean dAcc ≥ 0;
  - EXTEND: 2/3 positive with the rest met;
  - NOT ADOPT: otherwise.
- **n = 5:**
  - ADOPT: ≥ 4/5;
  - Luiz decides: 3/5;
  - NOT ADOPT: otherwise.
- **No pocket** (§2.2 step 7) or **check D picks the baseline on all 3 hosts**: GW-x is not flown on that dataset;
  "no pocket", reported as such.

Reported, never deciding:
- RA vs E and GW-x vs RA;
- all 7 modes, Pareto points (platt / beta);
- picks, cells;
- the classical rows.

**Base-rate guard:** on ciciot, accuracy is reported but F1 and FPR carry the reading.

## 6. Code needed (worker, Python only, no wheel, no ABI bump)

Branch `ids95-range-strata` in worktree `.claude/worktrees/ids95-range-strata`. The main tree's live-imported source
is never edited.

1. `src/wnn/ids/graft_strata_map.py`:
   - A rule value may be the existing list of raw values, **or** `{"ranges": [[lo, hi], ...]}`: lo inclusive, hi
     exclusive, `null` = unbounded, a union of intervals.
   - `member_mask` uses `np.isin` for lists, and `(x >= lo) & (x < hi)` OR-ed over intervals for ranges.
   - Load-time refusals: malformed ranges, lo ≥ hi, overlapping intervals, NaN in a ranged TRAIN column.
2. `src/wnn/ram/experiments/graft_settings.py`: `STRATA_MAPS += ("strata_x1",)`. The map files arrive later as data
   (`graft_strata/strata_x1/<dataset>.json`). A missing file is already refused by `GraftStrataMap.load`.
3. **No new flow param, no `KNOWN_PARAMS` change.** The form lives in the map JSON; `ids_graft_strata_map` already
   exists.

Tests:
- **Unit:** range semantics (bounds, union, unbounded, refusals).
- **Flag-off identity:**
  - every existing map (`strata_v1`, `strata_t1`, `strata_v2wide`) gives identical member masks and identical
    settings dicts;
  - an equivalent map that expresses `strata_t1`'s rules as ranges (`sttl` [254, 255) …) gives identical masks and
    pools on unswt TRAIN.
- **TRAIN-only dry run:**
  - G-id on 7600 (stored 7656) and the GW identity on 7671 reproduce the stored graft provenance exactly on the
    branch;
  - the range-form t1 copy reproduces 7656's pools and pick.
- **Graft suites** pass.

Deploy:
- Only at a genuine worker idle: no running or queued IDS flow, two polls 120 s apart.
- Through `scripts/worker_swap.py --auto-detect-running`, after a fast-forward merge to main.
- Never mid-flow, never by stopping a flow.
- Any failed gate → `!!` in `logs/ids/ids95/deploy.log`, and the old worker keeps running.
- **No graft flow is queued before the swap.**

Scripts (no worker import side effects):
- `ids95_queue_hosts.py` (done);
- `ids95_derive_strata.py` (§2.2, generalising the `ids87b_*` analysis scripts);
- `ids95_seed_baselines.py` (F5);
- `ids95_queue_grafts.py`;
- `ids95_graft_dry_run.py` (checks P / D, IDS-94 pattern).

## 7. Pre-TEST checks (as IDS-87b §0 / §4)

- **S (strata, TRAIN):**
  - the encoder cuts are identical on the 3 hosts;
  - the anchor and strata tables are reported;
  - the pools are pinned;
  - information: what the anchor rule picks on unswt TRAIN.
- **P (pools and feasibility):** every width fits every per-fold source; B2-a counts; every best_f1 source keeps
  ≥ 1 non-baseline candidate.
- **D (dry run, TRAIN CV):** GW-x and RA picks per source. If it is baseline 3/3 → "no pocket".
- **C (code):** §6 identity tests, before the swap.
- **B (bodies):** `KNOWN_PARAMS`; `check_graft_phase` at the deployed ABI; graft keys vs GW differ only by the
  §2.3 keys; verbatim host.
- **In-flow:** refit pools = pins; source hashes = the host's GA final rows.

## 8. What will NOT be claimed, and leakage

**Not claimed:**
- Not "the unswr strata transfer": every map is re-derived on TRAIN.
- Not "beats RF" on cicids (RF 99.7; the cicids story is efficiency).
- Not a GA result.
- No VAL or CV number as a result; never the best of 7 modes × 5 genome types.
- Nothing about the 46 M CIC-IoT set.

**Leakage.**
- Clean (TRAIN only): the hosts' encoder cuts and ranking (`train_only`), and every §2.2 step.
- Recipe-level carry-over from UNSW: the GW procedure, k = 7, the +0.05 / 5 % stratum thresholds, B1-a, the q
  ladders and the anchor-pair rule's form. No row of these datasets informed any of them.
- Inside TRAIN: the strata are located from the same hosts' OOF errors on the folds the graft CV selects on. The CV
  of a pick is optimistic and never reported.

## 9. Transfer bookkeeping

If GW-x adopts on a dataset, that dataset's paper row becomes "E + GW-x". The 46 M production run (IDS-6) would then
need its own derivation on 46 M TRAIN; that is a separate prereg.

## 10. Decisions taken on Luiz's behalf (PRE-APPROVED 06/12 ~22:50 EST; each open to change at his review)

| # | question | decision | reason |
|---|---|---|---|
| D1 | CICIDS split | random_3way | temporal is class-disjoint (F1) |
| D2 | CIC-IoT set | neto subsample random_3way | the graft CV is infeasible on 37 M TRAIN rows; 46 M = IDS-6 |
| D3 | host recipe | unswr E (7593) verbatim + `train_only` ranking | GW was built and validated only on fixed-80b vote cut-E hosts; the dataset sizes are unswr-like; `train_only` is leak-clean and exists for both |
| D4 | reuse prior hosts | none | none is E, the seeds are incomplete, old ABIs (F3) |
| D5 | n | 3 first (r20421-23), 5 only on EXTEND | house rule |
| D6 | anchors | TRAIN-only anchor-pair rule on cut-E buckets (§2.2 step 2) | no TTL analogue; the rule works on any dataset |
| D7 | controls | keep RA, drop RW | RA tests focus; RW added nothing on unswt |
| D8 | FPR condition | (F-a) relative 3.7 % allowance; (F-b) classical cap only if E is already under it | scales with each dataset's very different FPR base |
| D9 | order | ciciot first, then cicids | ciciot has the RF gap; fewer rows |
| D10 | comparators | compute RF/XGB raw + thermo64-cut-E, 5 seeds, VAL-calibrated | the existing JSONs are single-seed at threshold 0.5 |
| D11 | code | range rule + `strata_x1` registration, Python, swap at a genuine idle | exact-value rules cannot express continuous cells |
| D12 | idle vs early swap | queue all 6 hosts now; swap at the first genuine idle | "I don't want to have ids idle"; Luiz can open an earlier window |

## Record (06/12/2026 23:10 EST): hosts posted; code branch ready, not deployed

**Hosts posted** with `scripts/ids95_queue_hosts.py --post`. Each was verified after creation: 2 experiments, status
queued, stored params equal to the body. FIFO, behind IDS-94 (7733-7740):

| flow | name |
|---|---|
| 7741 | IDS95-E-ciciot-desir-BINARY-2m-max250-xo_blend_cluster-rate0.25-rktrain-nb02-fixb80-encoff-cutE-r20421 |
| 7742 | IDS95-E-ciciot-…-r20422 |
| 7743 | IDS95-E-ciciot-…-r20423 |
| 7744 | IDS95-E-cicids-desir-BINARY-2m-max250-xo_blend_cluster-rate0.25-rktrain-nb02-fixb80-encoff-cutE-r20421 |
| 7745 | IDS95-E-cicids-…-r20422 |
| 7746 | IDS95-E-cicids-…-r20423 |

**§6 code: branch `ids95-range-strata`, commit 356c2ccd, worktree `.claude/worktrees/ids95-range-strata`. NOT
deployed.**
- `GraftRangeRule` (half-open interval unions) is in `graft_strata_map.py`, and `strata_x1` is added to
  `STRATA_MAPS`. There is no `KNOWN_PARAMS` change, no wheel change and no ABI bump.
- **Tests:** the new `tests/test_ids95_range_strata.py` plus the graft unit, flag-off, e2e and IDS-89 suites, 89
  passed on the branch.
- **Check C on unswt TRAIN, PASS.** `strata_t1` written as ranges selects identical rows (S 33,009 / T 78,859 /
  U 16,346) and gives identical full-TRAIN pools (the IDS-87b pins) and per-fold pools (5 fold-outs)
  (`logs/ids/ids95/check_c_range_equivalence.txt`).
- **Flag-off identity on the branch, TRAIN-only dry runs, PASS.**
  - unswt G-id (7600 vs stored 7656): every pick and the whole candidate table are identical.
  - unswr GW identity (r20423 vs stored 7671): every pick identical, the pool pins match
    (`logs/ids/ids95/branch_Gid_7600.txt`, `branch_GW_7671.txt`).
- **Deploy** needs a genuine worker idle (§6), and the 6 hosts keep the worker busy until about 10-11/12. No
  automatic swap waiter is armed. The swap is Luiz's call: either at that idle, or earlier if he opens a window by
  holding the not-yet-started cicids hosts (§4).
- **No graft flow is queued**, and none will be before the swap and the §2.2 derivation.

## Amendment 1 (08/12/2026 ~19:05 EST, approved by Luiz before any graft flow and before either dataset's 3rd host)

**Why.** Building `scripts/ids95_derive_strata.py` showed the §2.2 step-2 anchor score is degenerate: summing the
top-3 cells' RF-substitution dF1 gives any partition with <= 3 cells the whole RF - E gap, so the coarsest feature wins
(ciciot 7741: HTTPS, 1 cell = all TRAIN, +4.432). On unswt (the validation target) it picks dttl and does not find the
TTL cells. Info-only comparison of 6 candidate rules: `logs/ids/ids95_grafts/anchor_rules.txt` (Plane IDS-95, 08/12).

**Change.**
- **A1.** §2.2 step 2: a cell is eligible for the anchor score only if it holds <= 20 % of TRAIN rows.
- **A2.** §2.2 step 3 is unchanged (no row cap there), so unswt keeps IDS-87b's three strata.
- **A3.** Features with no cut-E cuts (one bucket, e.g. ciciot HTTPS) are not anchor candidates, alone or in pairs.

**Evidence at approval (one host per new dataset; the min over 3 hosts may move).** unswt 7600-7602: dttl x sttl,
strata = IDS-87b S / T / U (error share 67.1 / 23.2 / 9.4 %, dF1 +0.653 / +0.111 / +0.205; each strata_t1 cell
contained, +0.2 / 2.5 / 7 % extra rows). ciciot 7741: Weight, X1 = Weight in [35.08, 42.25) (17.1 % rows, 90.7 % of
E's errors, dF1 +3.588). cicids 7747: Packet Length Mean < 0.845 (12.6 % rows, 53.3 % errors, dF1 +0.141).

**Queue (Luiz 08/12, option b).** Each dataset's graft flows run ahead of the not-yet-started 7751 / 7752: the waiter
holds them `pending` while the dataset's 3rd host runs, posts the grafts when its strata are derived, and re-queues the
held flows after the grafts (at once on "no pocket" or any failure). Nothing running is touched.
