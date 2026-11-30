# IDS focused-graft phase: design (draft rev 3, 30/11/2026)

Status: DESIGN ONLY. No code, no build, no flow.

Rev 2 follows Luiz's decision of 30/11: the graft's width W and count q (per stratum) are **searched inside the flow**,
on the same K-fold TRAIN fitness the grid phase uses (`ids_k_folds=5`: train on 4 folds, score the held-out fold,
average). VAL goes back to threshold calibration only (Luiz 22/11: no VAL in genome selection or stopping).

Rev 3 (Luiz, 30/11): the width axis is an arbitrary list at 8-bit resolution. Rev 3 prices the full fine grid, adds
`ids_graft_search = "grid" | "coarse_fine"`, and adds a parsimony guard so that 8-bit steps do not select noise
(§3.7, §3.8).

Evidence for the search range: `docs/ids_fuzzers_s_separation.md` (IDS-85) and `docs/ids_outside_s_and_width.md`
(IDS-86). `docs/ids_focused_fine_sweep_and_strata.md` will refine the range when it lands. Plumbing precedent:
`docs/ids_receptive_fields_design.md` (a versioned per-dataset map in `wnn/ids/`, a domain-blind connectivity class in
`connectivity/`, attached to the evaluators by the factory, plus a provenance log line).

**No new neuron semantics.** A focused neuron is an ordinary neuron of the flow's memory mode and write rule. Only its
connections and its width are chosen differently.

## 1. What the phase does

A new last phase, `phase_type: "graft"`, runs after GA Neurons.

1. **Sources.** The phase re-derives the GA's reported winners exactly as `Experiment._select_test_genomes` does.
   `fitness_calculator.bests()` over the GA's final population and its CV metrics gives best_ce, best_acc,
   best_f1, best_fpr and best_fitness. The GA's `best_genome` is added. Each distinct genome (by genome_hash) is one
   source.
2. **Strata.** Strata are read on TRAIN only, from the per-dataset map `strata_v1`: S and T rules on raw
   `sttl` / `ct_state_ttl`, positive `Fuzzers` vs benign, and the feature sets per stratum.
3. **Search, per source** (§3). Every candidate (W_s, q_s) per stratum, plus the ungrafted baseline, is scored as a
   5-fold CV mean.
   - In fold k, the separating-bit pools are re-derived from the 4 training folds only (rule `rfgain80_v1`). The
     held-out fold never enters bit selection.
   - The graft draw is one seed per source: no best-of-k, and no VAL.
4. **Select.** Candidates are scored with the grid's fitness calculator, under a CV-FPR feasibility bound that the
   baseline always meets. The pick is the parsimony rule (§3.8): the first candidate in the order baseline →
   smaller W → smaller q whose CV fitness is within one paired SE of the best. It is not the argmax.
5. **Refit.** The winning (W, q) is rebuilt on pools derived from the full TRAIN, with the same seed. It is retrained
   and scored through the existing test path: full-train retrain, VAL threshold calibration, TEST report.
6. **Report.** The phase writes the after-graft `final` checkpoint in `test_summaries` (5 genome types, same 7
   threshold modes) and one `iterations` row per source. The dashboard shows Grid | GA | Graft. If a source's
   winner is the baseline, its after-graft row equals its GA row. That is a reportable result, not a failure.

**Paired control (kept).** `ids_graft_pool = "anchored_random" | "random"` runs the identical search: same candidates,
same victims, same seeds. Focused neurons are drawn from ALL encoded bits instead of the pools. `anchored_random` keeps
the anchors and isolates *focus*; `random` drops them and isolates *width + count*. Victims never depend on the pool,
so the control replaces the same neurons.

## 2. Where each piece lives

One class per file. Enums sit with their class.

| file | new/mod | responsibility |
|---|---|---|
| `src/wnn/ids/graft_strata/strata_v1/unsw-nb15.json` | new | `anchor_features` (`sttl`, `ct_state_ttl`, `dttl`) and `strata[]`. Each stratum has `name`, `rule` (raw column → allowed values), `positive` (category), `negative` (`"benign"`) and `feature_sets`. v1 has S `[[sbytes,Spkts,ct_srv_dst],[sbytes,ct_srv_dst,smeansz]]` and T `[[sbytes,ct_srv_dst,ct_src_dport_ltm],[smeansz,ct_srv_dst,ct_src_dport_ltm]]`. No file for CICIDS / CIC-IoT yet, so the phase is refused there. |
| `src/wnn/ids/graft_strata_map.py` | new | `GraftStrataMap`: loads and validates the map, gives the stratum id per TRAIN row from the retained raw columns, and resolves the anchor bits from the encoder. Hook: `ids_graft_strata_map="auto_tree_v1"` would select a finder instead of a file (§10). |
| `src/wnn/ids/separating_bit_selector.py` | new | `SeparatingBitSelector` + `SeparatingBitRule` (`RFGAIN80_V1`). `pools(row_idx) -> tuple[frozenset[int], ...]` per stratum, over the given TRAIN rows: the 4 training folds, or all of TRAIN for the refit. |
| `src/wnn/ram/strategies/connectivity/focused_graft.py` | new | `FocusedGraft` (domain-blind) + `GraftPool` and `GraftReplaceRule` enums. `graft(genome, candidate, pools) -> ClusterGenome`, `check_abi(genome)`, `provenance()`. |
| `src/wnn/ram/strategies/connectivity/graft_candidate.py` | new | `GraftCandidate` (frozen): `widths: tuple[int, ...]` and `qs: tuple[int, ...]`, one per stratum. It also owns `tie_key()`. |
| `src/wnn/ram/strategies/connectivity/graft_fold_genomes.py` | new | `GraftFoldGenomes` (frozen): one candidate's K per-fold genomes. This is the opaque "genome" the grid core ranks. |
| `src/wnn/ram/strategies/connectivity/graft_search.py` | new | `_GraftGridCore(GenericGridSearch)` with top_k=1 and population=1, so it makes no variants. Its hooks are `_enumerate_points` = candidates in tie order, `_make_genome` = the per-fold genomes, `_evaluate` = the per-fold CV mean (§3.4), and `_fitness` = the flow's calculator plus the FPR gate (§3.5). |
| `src/wnn/ram/strategies/connectivity/graft_strategy.py` | new | `GraftStrategy`: the same `optimize()` / `set_tracker()` surface as `GridSearchStrategy`. For each source it runs `_GraftGridCore`, refits the winner, records an iteration, and returns an `OptimizerResult` with `typed_selection`. |
| `src/wnn/ram/experiments/graft_settings.py` | new | `GraftSettings` (§5). |
| `src/wnn/ram/experiments/ids_param_resolution.py` | mod | `resolve_graft(params)` and `check_graft_phase(params, phase_types)`. |
| `src/wnn/ram/experiments/IdsEvaluatorSettings.py`, `IdsEvaluatorFactory.py` | mod | A `graft` field, and `focused_graft(dataset, s)` attached with `evaluator.set_focused_graft`, the same pattern as `receptive_fields()`. `load(retain_train_columns=...)` is passed only when the graft is on. |
| `src/wnn/ids/dataset.py` + the UNSW loader | mod | `IDSDataset.train_columns`: the requested raw columns, TRAIN rows only, retained before `release_source_data`. The default retains nothing. |
| `src/wnn/ram/architecture/ids_evaluator.py` | mod | `evaluate_per_fold_mean(fold_genomes: list[GraftFoldGenomes]) -> list[Metrics]`. A thin wrapper over the new Rust entry (§7). |
| `src/wnn/ram/experiments/experiment.py` | mod | `ExperimentType.GRAFT = 8`. A `run()` branch. `_run_test_eval(..., selected=None)` uses `result.typed_selection` when present. |
| `OptimizerResult` (`connectivity/framework`) | mod | Optional `typed_selection`. |
| `src/wnn/ram/experiments/flow.py`, `worker.py`, `params.py` | mod | `"graft"` phase mapping (max iterations 1) and KNOWN_PARAMS. Search provenance goes to `update_experiment_extra_metrics`. |
| `src/wnn/ram/fitness/` (IDS calculator) | mod | An optional upper-bound gate routed to ram_core `gated_combine_flat_bounds` (§3.5). |
| `ram_core` `core/fitness.rs` | mod | Generalize the viability gate's bounds (§7). |
| worker crate `ids_cache.rs` + `pyapi/ids_cache_api.rs` | mod | The per-fold-genome K-fold mean (§7). |
| `dashboard/src/models/mod.rs`, `db/parse.rs`, `db/flows.rs`, `api/flows.rs` | mod | `ExperimentType::Graft` (serde `"graft"`); max iterations 1; phase_type `"graft"`. |
| `dashboard/frontend/...` (`flowTemplates.ts`, `PhaseListEditor.svelte`, `AddExperimentForm.svelte`, `ExperimentsTable.svelte`, `routes/flows/[id]/+page.svelte`) | mod | A `'graft'` option, a `GRAFT` badge, and duplication support. The test-summary views already group by `(experiment_id, test_point)`. |
| `logs/ids/ids_width_tick_table.py` + the Rule-7 5-table builder | mod | A Graft column, plus the chosen (W, q) per source. |

## 3. The search

### 3.1 Where it lives (question a)

I chose **its own small grid inside the graft phase**, on `GenericGridSearch`. The template's single copy of
evaluate → rank → trim is reused; with top_k=1 and population=1 it makes no expansion variants and no extra RNG draws.
The K-fold machinery is reused through the evaluator's fold partition (`get_fold_indices`) and the Rust K-fold
trainer.

`ids_graft_search` picks the schedule:
- `"grid"` (default): one `_GraftGridCore` pass over the full candidate product (§3.2).
- `"coarse_fine"`: two `_GraftGridCore` passes (§3.7).

Both end in the same parsimony selection over every candidate they evaluated (§3.8).

Rejected: **a graft axis on the existing grid phase.** The grid runs BEFORE the GA, but the graft acts on GA winners.
Adding the axis there would multiply the neurons × bits grid and graft random grid genomes, which is not what was
measured.

### 3.2 Candidates (question b)

The candidates are indexed per stratum (Rule 3: no `q_T` field):
- `ids_graft_widths = [[W choices for S], [W choices for T], ...]`: arbitrary lists, any resolution.
- `ids_graft_qs = [[q choices for S], [q choices for T], ...]`.

A candidate takes one (W_s, q_s) per stratum. q_s = 0 switches stratum s off, and its W is then ignored
(deduplicated). The baseline (all q = 0, the source unchanged) is always included.

**Recommended prereg grid: 8-bit steps across the knee.** The fine sweep (`docs/ids_focused_fine_sweep_and_strata.md`,
pending) will name the exact knee range. Until then:
- S: W ∈ {80, 88, …, 160} (11 values), q ∈ {0, 16, 32, 64, 100}.
- T: W ∈ {80}, q ∈ {0, 32, 64}. 80 is the only width measured for T, and the "optional q_T" is the per-stratum list
  (`[0]` turns T off).

Candidate count:
- Nominal: 11 × 5 × 3 = **165**.
- Distinct: (11 × 4 + 1) × 3 = **135**. The q_S = 0 column collapses across the 11 widths.

Hard limits checked at ingestion:
- W ∈ [anchors + 1, 256];
- Σ_s q_s < the source cluster's neuron count;
- W − anchors ≤ |pool ∪ anchors| − anchors, checked at runtime per fold pool. The S pool is ~205 bits, so W=160 fits;
  W > ~210 does not.

### 3.3 Per-fold pools: no leak, and the cost

Yes, pools must be re-derived per fold. The pool is a supervised fit on labels. A pool fitted on all of TRAIN would let
the held-out fold's labels choose the bits that fold is scored with. That inflates CV by exactly the effect being
measured, and it would favour larger q (more focused neurons get more benefit from the leak).

So in fold k:
1. `rows_k` = the 4 training folds, from `evaluator.get_fold_indices(k)`, the same partition the Rust trainer uses.
2. `pools_k = selector.pools(rows_k)`: per stratum, an RF over stratum rows within `rows_k` only.
3. Each candidate's fold-k genome uses `pools_k`.

**Cost of the pools.** 5 folds × strata × feature sets RF fits, plus one full-TRAIN fit for the refit: on unswr
5 × 2 × 2 + 4 = **24 fits**. Each is 200 trees on 3–7K stratum rows, a few seconds. That is about **1–2 minutes per
flow**, shared by every source and candidate. Pools do not depend on the source genome, W or q; they are computed once
per fold.

The fold-k pools differ slightly from the full-TRAIN pool (4/5 of the rows). The refit genome therefore holds the same
victims and draw seeds but a full-TRAIN pool. This is standard CV practice (select the hyper-parameter by CV, refit on
all of TRAIN). The test report is the refit genome.

### 3.4 Per-fold genomes and scoring

For a source genome G and candidate c:

**Victims (`random_lastcopy_v1`, kept).**
1. One permutation per cluster from `rng_v = default_rng([seed, hash(G), 0x56])`.
2. Victims = the first Σq positions. They are nested across q: the q=16 victims ⊂ the q=32 victims. Candidates are
   therefore paired, and victims do not depend on the fold or the pool.
3. For every identity with r victims among its m copies, the victims move to that identity's last r occurrences.
   Survivors keep their IDS-50 occurrence ordinal, and so their sampling mask and cells.

**Focused neuron i of stratum s.**
- `rng_c = default_rng([seed, hash(G), s, i, W_s])` draws `anchor_bits` anchors, then W − anchors distinct bits from
  (pool_s,k ∪ anchors).
- The rng does not depend on the fold. When the pools of two folds overlap, the draws share their structure.

**Scoring.**
- Candidate c's CV metric = the mean over k of (train its fold-k genome on the folds other than k, score fold k).
- Genomes differ per fold, so the existing `evaluate_genomes_kfold_mean_hybrid` (one genome for all folds) cannot be
  used.
- One new Rust entry takes the K per-fold genome sets and runs the SAME per-fold trainer and the SAME averaging
  (§7). Averaging per-fold tuples in Python would be a second CV-mean implementation; rejected.
- The `iterations` row per source holds every candidate's CV metrics (candidate = genome evaluation, role INIT, the
  candidate in its config label). This CV is honest: no fold's pool saw its own held-out rows.

### 3.5 Selection and the FPR bound (questions b, d)

**Fitness.** `_fitness` uses the experiment's own fitness calculator, the one the grid uses (for E:
`fitness_aggregation="desirability"` with E's weights and anchors). It runs over the candidate set of one source,
baseline included.

**FPR bound inside the K-fold fitness.** A candidate is feasible iff
`CV_FPR(c) ≤ CV_FPR(baseline) + ids_graft_fpr_margin`.
- The bound is RELATIVE to the source's own CV FPR. IDS-86's absolute cap (VAL FPR ≤ 0.288 against E's 0.255) is a
  VAL number. CV FPR is calibrated on the fold-train scores and sits on another scale, so the absolute value does not
  transfer. The margin does.
- Proposed default 0.00033, i.e. +0.033 pp, the IDS-86 cap's distance above E. Experiment-design ratifies it (F4).
- The bound uses CV (TRAIN) numbers only.
- Enforcement is the ONE viability gate, ram_core `gated_combine_flat_bounds`, with Deb's rules: feasible always
  beats infeasible, and the base combine is computed over the feasible subset only. It needs the §7 generalization so
  that an IDS calculator can pass FPR as its only bound.
- The baseline is always feasible, so the winner is always feasible.

**Tie order (= parsimony order).** Candidates are enumerated in `GraftCandidate.tie_key()` order:
1. the baseline first;
2. then the largest W among active strata, ascending;
3. then Σq ascending;
4. then per-stratum (W_s, q_s) in map order.

`GenericGridSearch._rank_configs` sorts stably on the score, so exact ties keep this order. The final pick is NOT the
argmax: it is the parsimony rule of §3.8, which walks this same order.

**ABI-32 guard.** Any candidate whose genome mixes widths in a cluster with max > 64 needs worker ABI ≥ 32 (IDS-83
fix, `ids-mixed-width-fix`, 8c03b72d). This includes W=48 grafted into 80b E, not only W > 64. The check runs at
ingestion over the whole candidate set against `max_bits` and the flow's bounds, and again in
`FocusedGraft.check_abi` before any training. The flow is **refused**; candidates are never silently dropped, because
that would change the searched space.

### 3.6 Cost per flow (question c)

Measured scale (E, flows 7591–7593, `wnn.db`):
- grid phase: 56 iteration rows, about 3.5–3.8 s each, about **3.5 min** per flow;
- GA Neurons: 80–110 generations at about 450–476 s each, **10–15 h** per flow.

A GA generation scores about 50 E-size genomes (2 × 250 × 80b, rate .25) as 5-fold CV means, so about **9 s per
candidate CV** (5 fold-trainings + scorings). I add +20 % for the wider (≤ 160b) focused neurons. Pools: 24 RF fits,
~1–2 min, shared. Refit test evaluations: ≤ 5, as today's after-GA checkpoint.

Distinct sources per flow (the GA winners often coincide): typical 2.5, worst case 6.

| schedule | candidates per source | typical (2.5 sources) | worst (6 sources) |
|---|---|---|---|
| `grid`, rev-2 coarse (3 W) | 39 | ~15 min | ~35 min |
| **`grid`, full fine (11 W, 8-bit)** | **135 distinct (165 nominal)** | **~60 min** (135 × 2.5 × 10.8 s) | **~2.4 h** (135 × 6 × 10.8 s) |
| `coarse_fine` (§3.7) | 39 + ≤ 48 = ≤ 87 (~80 typical) | ~35–40 min | ~1.5 h |

Plus ~2 min for pools and ~5–10 min for refit test evaluations.

Against the phases:
- full fine grid: about **17×** the grid phase (typical), and **~5–10 %** of the GA phase in wall time;
- coarse_fine: about 10×, and ~3–6 %.

These are estimates from the GA's per-genome rate. The smoke flow measures the real per-candidate time (test 12).

With `ids_neuron_cache=true` (ABI 31; off in E), kept neurons are identical across candidates within a fold, so only
the focused neurons would train per candidate. This could cut the fine-grid cost several-fold. It is a possible later
saving, not assumed.

### 3.7 Coarse-to-fine (`ids_graft_search = "coarse_fine"`)

Deterministic, VAL-free, same folds, pools, victims, seeds and tie order as `grid`. Every candidate's genome depends
only on (source, candidate, fold pools, seed), never on the pass, so a candidate evaluated in both passes is evaluated
once (memoized by candidate).

1. **Coarse pass:** S W ∈ `ids_graft_coarse_widths` (default {80, 120, 160}) × the q lists of §3.2. That is 39
   candidates.
2. **Coarse pick:** the §3.8 parsimony rule over the coarse set gives c₀. If c₀ is the baseline, stop: the source is
   not grafted.
3. **Fine pass:** for each stratum flagged in `ids_graft_refine` (a per-stratum bool list; prereg `[true, false]`),
   with q_s* > 0 in c₀:
   - W_s ∈ {W_s* + 8j : j = −3..3}, clipped to [min, max] of that stratum's coarse widths;
   - q_s ∈ {q_s* + 8j : j = −3..3}, clipped to [min positive q, max q] of its q list.

   Unflagged strata keep c₀'s (W, q). Step 8 and radius 3 steps (±24) come from `ids_graft_fine_step` (default 8) and
   `ids_graft_fine_radius` (default 3).

   That gives ≤ 7 × 7 = 49 candidates, ≤ 48 new (c₀ is reused). Near an edge it gives 4 × 7 or 4 × 4. The fine pass
   also adds q at 8-step resolution, which the full grid's 5-value q list does not have.
4. **Final pick:** the §3.8 parsimony rule over the UNION of the coarse and fine candidates, the baseline included.
   Rank-based calculators (harmonic) depend on the set, so the fitness is recomputed over the union. Desirability is
   per-candidate, so nothing changes for it.

**Cost against the full grid:** ≤ 87 against 135 candidates per source, about 0.6×. It also covers fine q.

**Risk:** coarse-to-fine assumes the fitness is unimodal in W around the coarse winner. IDS-86 VAL is consistent with
that (a rise from 80 to 120, flat beyond). But on a plateau the coarse pick is itself near-noise (§3.8), so the two
schedules can settle on different points of the same plateau. Both are honest. Pick one schedule in the prereg and
never report the better of the two.

### 3.8 Resolution vs noise: the parsimony guard

**Is an 8-bit step resolvable?** Probably not, on the plateau. In IDS-86 (VAL, 15 draws per point), 120 vs 128 vs
160 bits differed by less than the draw SD (0.06–0.09 pp F1). Only the 80 → 120 step was about 1 SD. That makes the
expected gain per 8-bit step on the plateau about 0.01–0.02 pp, well below both noise sources in the CV fitness:
- **Fold noise.** It is averaged over 5 folds, but it is largely common to all candidates. Paired differences remove
  most of it.
- **Draw noise.** Each candidate is ONE seeded draw, and its connections change with W. The draw-SD (~0.06–0.09 pp)
  is not averaged at all.

An argmax over 11 widths × 4 q on a plateau therefore mostly selects the luckiest draw (the winner's curse). The
pick, and its CV score, would be biased upward.

**Guard: the paired one-standard-error rule** (Breiman et al. 1984; Hastie et al., ESL §7.10).
1. Let b = the best candidate by CV-mean fitness among the feasible ones.
2. For each candidate c, compute its per-fold fitness f_c,k, using the same calculator, applied per fold.
3. Compute `SE_c = SD_k(f_c,k − f_b,k) / √5`.
4. Select the FIRST candidate in parsimony (tie) order whose mean fitness is within `1 × SE_c` of b's.

The baseline is first in that order, so **if the ungrafted winner is within one SE of the best graft, the phase does
not graft.** Otherwise it takes the smallest W, then the smallest q, that is statistically indistinguishable from the
best.

`ids_graft_select = "one_se"` (recommended) | `"one_sd"` | `"argmax"`:
- `one_se` uses the paired SE. It removes the fold noise common to all candidates.
- `one_sd` is Luiz's suggestion: `SD_k(f_c,k − f_b,k)`, about √5 ≈ 2.2× wider. It is more conservative and
  prefers smaller W and q more strongly.
- `argmax` is kept only for diagnostics.

`one_sd` and `one_se` differ only in the width of the tolerance band. That is a prereg choice (F9).

Neither guard averages the draw noise. That would need several seeded draws per candidate (×k cost), which is not v1.
The guard makes the pick parsimonious; it does not remove the noise from the reported CV score. The report number is
TEST, so no CV score of the pick is reported anyway.

**Needs:** per-fold metrics from Rust (§7.1 returns them alongside the mean). The selection itself goes in ram_core
next to the gate (§7.2): `parsimony_select(mean, per_fold, feasible, order, mode)`. It is a ranking rule, so it lives
in Rust. The controller could reuse it.

## 4. Data flow

```
ingestion: validate_flow_params -> resolve_graft -> check_graft_phase (placement, refusals, ABI over the candidate set)
factory:   load(retain_train_columns=map.rule_columns) -> GraftStrataMap -> SeparatingBitSelector -> FocusedGraft
           -> evaluator.set_focused_graft; log "[GRAFT] map=strata_v1/unsw-nb15.json rule=rfgain80_v1 search=grid candidates=135 select=one_se ..."
GRAFT experiment:
  init test eval = GA winners (genome_hash cache hits)
  pools_k for k in 0..4 from get_fold_indices(k) train rows; pools_all from all of TRAIN     [once]
  for each distinct source G:
     _GraftGridCore: candidates (tie order) -> GraftFoldGenomes(G, c, pools_0..4)
        -> evaluator.evaluate_per_fold_mean   [Rust: fold-k genome trained on the other folds, scored on fold k, ONE mean impl]
        -> fitness calculator + FPR gate (ram_core gated_combine_flat_bounds) -> parsimony_select (one_se) -> winner c*
        (coarse_fine: coarse pass -> c0 -> fine pass around c0 -> parsimony_select over the union)
     refit: FocusedGraft.graft(G, c*, pools_all) (c* = baseline -> G itself)
     tracker: one iteration row (all candidates' CV metrics)
  final test eval = _run_test_eval(selected=typed_selection)   [full-train retrain, VAL calibration, TEST report]
  extra_metrics.graft = map/rule versions, sklearn version, pools_all bits, per-fold pool sizes, per source: c*, CV table
```

The after-graft `best_f1` row is the refit graft of the GA's `best_f1` source (label-preserving). The grafts are not
re-ranked across sources.

## 5. Params

```python
@dataclass(frozen=True)
class GraftSettings:
	strata_map: str                          # "strata_v1" | later "auto_tree_v1"
	strata: tuple[str, ...]                  # names, map order
	bit_rule: str                            # "rfgain80_v1"
	widths: tuple[tuple[int, ...], ...]      # candidate W per stratum (any list; 8-bit steps recommended)
	qs: tuple[tuple[int, ...], ...]          # candidate q per stratum (0 = stratum off)
	search: str                              # "grid" | "coarse_fine"
	coarse_widths: tuple[tuple[int, ...], ...]  # coarse_fine only, per stratum
	refine: tuple[bool, ...]                 # coarse_fine only, per stratum
	fine_step: int                           # coarse_fine only, default 8
	fine_radius: int                         # coarse_fine only, in steps, default 3
	select: str                              # "one_se" | "one_sd" | "argmax"
	anchor_bits: int                         # default 2; 0 only with pool="random"
	fpr_margin: float                        # CV FPR bound above the baseline
	replace_rule: str                        # "random_lastcopy_v1"
	pool: str                                # "focused" | "anchored_random" | "random"
	seed: int
```

| key (KNOWN_PARAMS) | values / default |
|---|---|
| `ids_graft_strata_map` | `"off"` (default) \| `"strata_v1"` |
| `ids_graft_strata` | list of names; default all in the map |
| `ids_graft_bit_rule` | `"rfgain80_v1"` |
| `ids_graft_widths` | list of lists, one per stratum. REQUIRED when on. |
| `ids_graft_qs` | list of lists, one per stratum. REQUIRED when on. 0 is allowed and the baseline is implicit. |
| `ids_graft_search` | `"grid"` (default) \| `"coarse_fine"` |
| `ids_graft_coarse_widths` | list of lists, one per stratum. Default `[[80,120,160], …]`; coarse_fine only (refused with grid). |
| `ids_graft_refine` | list of bools, one per stratum. REQUIRED with coarse_fine. |
| `ids_graft_fine_step` / `ids_graft_fine_radius` | int, default 8 / 3. coarse_fine only. |
| `ids_graft_select` | `"one_se"` (default) \| `"one_sd"` \| `"argmax"` |
| `ids_graft_anchor_bits` | int, default 2 |
| `ids_graft_fpr_margin` | float ≥ 0. REQUIRED when on (a prereg number, no silent default). |
| `ids_graft_replace_rule` | `"random_lastcopy_v1"` (`"train_impact"` is refused, §7) |
| `ids_graft_pool` | `"focused"` (default) \| `"anchored_random"` \| `"random"` |
| `ids_graft_seed` | int, default = the flow `seed` |

Rev 1's `ids_graft_width` / `ids_graft_q` are replaced; nothing shipped, so there is no back-compat.

**Refusals.** Each raises a ValueError at ingestion:
- any `ids_graft_*` key with the map `"off"`, or without a graft phase;
- a graft phase without the map, or one that is not last, or one with no searched or grid phase before it;
- `ids_receptive_fields="family"`;
- `ids_streaming`, hierarchical or multiclass classification;
- `ids_k_folds < 2` (the search needs CV);
- `ids_fold_rotation=true` (the fold partition must be fixed across the search);
- a missing map file, or an unknown positive category;
- list lengths that do not match the strata;
- any candidate violating the §3.2 limits or the ABI guard.

**Full-stack path (Rule 6).**
1. Svelte form or JSON → `POST /api/flows` (`params` is the free HashMap).
2. `experiment_type: "graft"` → `phase_type "graft"`, max iterations 1.
3. Worker: KNOWN_PARAMS → `resolve_graft` → `IdsEvaluatorSettings.graft`.
4. Factory → `FocusedGraft` on the evaluators → `Experiment` (GRAFT) → `GraftStrategy` → `_GraftGridCore`.
5. Rust:
   - `IDSCacheWrapper.evaluate_genomes_kfold_per_fold_mean_hybrid` (new);
   - the fitness gate (ram_core);
   - the existing test path.
6. DB:
   - one `iterations` row per source, with genome evaluations per candidate;
   - `test_summaries` (`init` and `final` under the graft experiment);
   - `experiments.extra_metrics.graft`.
7. Svelte renders the third column through the existing endpoints.

**Off = bit-identical, no RNG.** With the map `"off"`:
- `resolve_graft` returns None;
- the loader retains no columns;
- no selector, graft or search object is built;
- no GRAFT row exists, so `_pick_train_subset`'s module-level `random` sequence is untouched;
- the Rust additions are new entry points only;
- the gate refactor is pinned bit-for-bit by the existing golden test.

## 6. Creating a flow (POST /api/flows)

```json
{
  "name": "unswr E + graft search S{80..160/8}x{0,16,32,64,100} T{80}x{0,32,64} one_se s1",
  "config": {
    "params": {
      "architecture_type": "ids", "ids_dataset": "unsw-nb15", "ids_split": "random_3way", "seed": 20421,
      "ids_graft_strata_map": "strata_v1", "ids_graft_strata": ["S", "T"],
      "ids_graft_widths": [[80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160], [80]],
      "ids_graft_qs": [[0, 16, 32, 64, 100], [0, 32, 64]],
      "ids_graft_search": "grid", "ids_graft_select": "one_se",
      "ids_graft_anchor_bits": 2, "ids_graft_fpr_margin": 0.00033, "ids_graft_pool": "focused"
    },
    "experiments": [
      {"name": "Grid Search (neurons x bits)", "phase_type": "grid_search", "experiment_type": "grid_search"},
      {"name": "GA Neurons", "phase_type": "ga_neurons", "experiment_type": "ga"},
      {"name": "Focused Graft (K-fold search)", "phase_type": "graft", "experiment_type": "graft"}
    ]
  }
}
```

Add the rest of E's params unchanged. The control flow is identical except for `"ids_graft_pool": "anchored_random"`.
After creating the flow, verify it has 3 experiment rows (Rule 2).

## 7. Rust gaps and deploy

Rev 1 needed no Rust. Rev 2 needs two small changes:

1. **Worker crate: per-fold genome K-fold mean (additive).**
   `IDSCacheWrapper.evaluate_genomes_kfold_per_fold_mean_hybrid(bits_flat, neurons_flat, connections_flat,
   num_genomes, folds, empty_value, neuron_sample_rate, rng_seed)`.
   - The flats hold `len(folds) × num_genomes` genomes, fold-major. Genome g of fold `folds[j]` is at index
     `j × num_genomes + g`.
   - It returns `num_genomes` tuples `(ce, acc, f1, fpr, threshold, ms)` (the mean), plus the per-fold tuples the
     parsimony rule needs (§3.8).
   - **Promote, not duplicate:** the existing `try_evaluate_genomes_ids_kfold_mean_hybrid` becomes the special case
     in which every fold gets the same genome set. Both call one per-fold-train-and-average function. The existing
     `kfold_mean_is_the_per_fold_average_bit_for_bit` test pins the old path. A new test checks that the per-fold
     entry with identical sets equals the old mean bit-for-bit.
   - It goes through `validate_flat_genomes_py`, `validate_folds` and `neuron_cache_guard`.
   - **Worker ABI 32 → 33** (additive surface). A wheel build and a worker-idle swap are needed. It must sit on top
     of the ABI-32 mixed-width fix.
2. **ram_core `fitness.rs`: generalize the viability gate.**
   - Today `gated_combine_flat_bounds` requires the controller's stable/err pair, with `extra: &[GateUpperBound]`.
     The IDS FPR bound is one `GateUpperBound`.
   - Proposal: make the mandatory pair optional, so a caller may pass bounds only. The controller's call is
     unchanged and pinned bit-for-bit by `gate_two_input_golden_over_random_pools`.
   - It is a `ram_core` change, so **both wheels rebuild**. The controller wheel installs anytime; the worker wheel
     rides the same ABI-33 swap.
   - Expose it to the IDS fitness calculator through the existing fitness pyapi.
   - Add `parsimony_select(mean_scores, per_fold_scores, feasible, order, mode)` beside it (one_se / one_sd /
     argmax; §3.8), with `cargo test` cases.
   - Verify while building: gated mode with the `desirability` base combine. Whether the gate composes with
     desirability or desirability's anchors already make it emergent is a point for the fitness owner.

Rejected alternatives:
- Python mean of per-fold tuples: a second CV-mean implementation.
- A Python feasibility filter: a second gate. Luiz 18/11: no duplicated gate code.

Still deferred:
- `replace_rule="train_impact"` would need a per-neuron leave-one-out TRAIN score in Rust.
- `auto_tree_v1` would need out-of-fold per-row scores, if `export_neuron_outputs` cannot target a fold.

**Python library fit (F1).** `rfgain80_v1` is an sklearn RF. It is TRAIN preprocessing of the encoder-fit class
(precedent: `xgb_split_cuts.py`), not a search loop or a metric, so it stays in Python.

**Dashboard.** Rebuild and restart the dashboard binary for the `Graft` variant.

## 8. Checkpoint and resume

- Each source's search is deterministic: the pools are deterministic in (rows, rule), and victims and draws are
  seeded.
- `GraftStrategy` checks `shutdown_check` between sources. It writes a per-source partial file (`exp_NN/graft_src_<hash>.json`:
  candidate CV table + winner) so a resume skips finished sources.
- A stopped graft resumes from the GA checkpoint. Finished sources load their partial file; an unfinished source
  reruns, with the same numbers.
- A completed graft checkpoint (`_save_checkpoint`) stores the refit genomes, `population_metrics`, the CV tables and
  `typed_selection`. `_load_skipped_experiment` loads it like any phase. With no checkpoint, recompute (cheap,
  deterministic) rather than extend `_load_from_database` (GA/TS only).
- No test-cache key change: genome_hash pins the refit genome.

## 9. Test plan

1. **Flag-off bit-identity.**
   - Unit: settings are None and no columns are retained.
   - End-to-end: a tiny grid+GA unswr flow before and after gives identical hashes, iterations and `test_summaries`.
   - Rust: the existing kfold-mean and gate golden tests pass unchanged.
2. **Pool parity.** The full-TRAIN pools equal `p1d_sepbits.json` (205 bits, S) and `p1b_T_sepbits.json`
   (195 bits, T).
3. **No-leak.**
   - `pools(rows_k)` is computed from `get_fold_indices(k)[0]` only.
   - A unit test: flipping the labels of fold-k held-out rows leaves `pools_k` unchanged and changes `pools_j` for
     j ≠ k.
4. **Per-fold mean promotion.** With identical sets per fold, the new entry equals `evaluate_genomes_kfold_mean_hybrid`
   bit-for-bit (`cargo test`, worker crate).
5. **Determinism and pairing.**
   - A search run twice gives the same CV table and winner.
   - The q=16 victims ⊂ the q=32 victims.
   - `focused` and `anchored_random` choose identical victims.
   - A shared source is searched once.
6. **Ties and parsimony.**
   - Candidates with equal synthetic scores give the baseline first, then the smaller W, then the smaller q.
   - On synthetic per-fold scores, one_se picks the first candidate in order within one paired SE; one_sd is wider;
     argmax picks the best.
   - A baseline within one SE is chosen (no graft).
   - coarse_fine on a synthetic unimodal surface finds the fine optimum and evaluates no candidate twice.
   - coarse_fine is deterministic across runs.
7. **FPR gate.**
   - A candidate above `baseline + margin` never wins.
   - The baseline is always feasible.
   - The gate refactor's controller golden test passes unchanged.
8. **Copy-ordinal invariance.** Survivors' exported TRAIN cells are bit-identical after a graft (E7591).
9. **ABI guard.** With ABI monkeypatched to 31:
   - a candidate set containing W=128 or W=48 into 80b refuses at ingestion;
   - an all-W=80 set passes.
10. **Refusals.** One case per refusal in §5.
11. **Dashboard.** The §6 POST creates 3 rows, and duplication keeps the graft phase.
12. **Smoke.** On a tiny unswr flow:
    - `extra_metrics.graft` holds the CV tables, the winners and the bit lists;
    - `test_summaries` holds the after-graft 5 types × 7 modes;
    - the phase wall time is in line with §3.6.

## 10. Relation to directed mutation

A separate architect pass is designing a reusable "directed mutation" operator for the GA (IDS + controller). The
graft is plausibly a special case of it:
- the victim rule picks which neurons to replace;
- the pool picks their bits;
- the anchors are a constraint on the draw;
- "applied once to GA winners and searched over (W, q)" would become one schedule of the operator.

This design keeps them separate. The graft is a post-GA phase with its own K-fold search, and does not reach into GA
breeding.

If directed mutation lands, these graft pieces would move under it:
- `FocusedGraft`'s victim and draw rules;
- `SeparatingBitSelector`'s per-fold pools, as the operator's "direction";
- `GraftStrataMap`.

`GraftStrategy` would remain as the post-GA schedule. Do not merge before both designs are ratified, to avoid two
victim rules.

## 11. Duplication check

- **The grid machinery is reused** through `GenericGridSearch` with top_k=1 and population=1. No new search loop.
- **The K-fold mean is promoted, not copied** (§7.1). **The viability gate is generalized, not copied** (§7.2).
- **Not a Lamarckian `genesis_mode`.** That is iterative, stats-guided Rust adaptation; the graft is a seeded pool
  draw with a CV search.
- **Not a ReceptiveFields family.** It reuses RF's plumbing pattern, not its class, and the two are refused together.
- **Not `xgb_split_cuts`.** That creates thresholds; this scores existing threshold bits. If a third tree-on-TRAIN use
  appears, promote both into one `representations/tree_splits.py`.
- **The IDS-85/86 scripts** (`p1d.py`, `p2_width.py`) are git-ignored one-offs. The phase becomes the single
  implementation, with parity pinned by test 2.

## 12. Flags for Luiz / experiment-design

- **F1.** sklearn RF in the worker for the bit rule (§7).
- **F2.** Label-preserving after-graft rows (graft of GA `best_f1` reported as `best_f1`).
- **F3.** Which control: `anchored_random` and/or `random`. Also n: the honest VAL gain was about +0.14, roughly
  1.5–2 draw-SD. CV selection now replaces the hand-picked point, so the expected TEST gain is at most that.
- **F4.** The FPR margin and the candidate grid are prereg numbers (§3.2, §3.5).
- **F5.** Victims are random with last-copy canonicalization (removes mask re-draws) and nested across q. A clean-up,
  not a lever.
- **F6.** The graft is the last phase in v1.
- **F7.** The CV FPR bound is relative to the source's own CV FPR, because VAL's absolute cap does not transfer to
  the CV scale.
- **F8.** Worker ABI 33 + a ram_core gate refactor are now required. Rev 1 needed no Rust.
- **F9.** Selection guard: `one_se` (recommended; paired SE) or Luiz's `one_sd` (about 2.2× wider, more
  parsimonious). Also the schedule: `grid` (135 candidates, ~1 h typical, ~2.4 h worst) or `coarse_fine` (≤ 87,
  ~35–40 min typical, ~1.5 h worst). Fix both in the prereg; never report the better of two.
- **F10.** The 8-bit grid's knee range is provisional until `docs/ids_focused_fine_sweep_and_strata.md` lands.

## 13. Build order and estimate

1. Base the branch on `ids-mixed-width-fix` (ABI 32). Add `GraftSettings`, `GraftCandidate`, resolution, refusals,
   KNOWN_PARAMS and the ABI check over the candidate set. (0.75 d)
2. Rust worker crate: per-fold mean (promote the existing mean, also returning per-fold tuples) + `cargo test`
   parity. ram_core gate generalization + `parsimony_select` + golden tests. pyapi, ABI 33. (1.25 d)
3. Strata map + the loader column hook. (0.5 d)
4. `SeparatingBitSelector` with per-fold rows + the parity and no-leak tests. (0.5 d)
5. `FocusedGraft` (nested victims, last-copy rule, draws) + the determinism and ordinal tests. (0.5 d)
6. `_GraftGridCore`, `GraftStrategy` (grid + coarse_fine with candidate memo), `ExperimentType.GRAFT`,
   `typed_selection`, the partial-file resume, flow/worker wiring, extra_metrics. (1.75 d)
7. Dashboard Rust + Svelte. (0.5 d)
8. Report scripts. (0.25 d)
9. Bit-identity run + smoke flow. Run the pre-deploy wheel review. Worker wheel ABI 33 swapped at idle; controller
   wheel rebuilt for the ram_core change. (0.75 d)

**Total about 6.75 dev days** (rev 2: 6). Runtime per flow (§3.6): full fine grid ~1 h typical / ~2.4 h worst;
coarse_fine ~35–40 min typical / ~1.5 h worst.
