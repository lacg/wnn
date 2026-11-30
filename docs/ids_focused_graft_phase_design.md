# IDS focused-graft phase: design (draft rev 2, 30/11/2026)

Status: DESIGN ONLY. No code, no build, no flow.

Rev 2 follows Luiz's decision of 30/11: the graft's width W and count q (per stratum) are **searched inside the flow**,
on the same K-fold TRAIN fitness the grid phase uses (`ids_k_folds=5`: train on 4 folds, score the held-out fold,
average). VAL goes back to threshold calibration only (Luiz 22/11: no VAL in genome selection or stopping).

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
4. **Select.** The winner is chosen with the grid's fitness calculator, under a CV-FPR feasibility bound that the
   baseline always meets. Ties go to the baseline, then the smaller W, then the smaller q.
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

Rejected:
- **A graft axis on the existing grid phase.** The grid runs BEFORE the GA, but the graft acts on GA winners. Adding
  the axis there would multiply the neurons × bits grid by the graft candidates and graft random grid genomes, which
  is not what was measured.
- **Coarse-to-fine.** The candidate set is small (≤ 40), so a full grid costs minutes (§3.6). A fine stage around the
  winner can be added later as a second `_GraftGridCore` run. Not v1.

### 3.2 Candidates (question b)

The candidates are indexed per stratum (Rule 3: no `q_T` field):
- `ids_graft_widths = [[W choices for S], [W choices for T], ...]`
- `ids_graft_qs = [[q choices for S], [q choices for T], ...]`

A candidate takes one (W_s, q_s) per stratum. q_s = 0 switches stratum s off, and its W is then ignored
(deduplicated). The baseline (all q = 0, the source unchanged) is always included.

Recommended prereg range from the VAL evidence (IDS-86), which experiment-design must confirm:
- S: W ∈ {80, 120, 160}, q ∈ {0, 16, 32, 64, 100}.
- T: W ∈ {80}, q ∈ {0, 32, 64}. W_T is fixed at 80, the only width measured for T. The "optional q_T" is a
  per-stratum list `[0]` or `[0, 32, 64]`.

That gives (3 × 4 + 1) × 3 = **39 candidates**, baseline included. Hard limits checked at ingestion:
- W ∈ [anchors + 1, 256];
- Σ_s q_s < the source cluster's neuron count;
- W − anchors ≤ |pool ∪ anchors| − anchors, checked at runtime per fold pool.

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

**Ties.** Candidates are enumerated in `GraftCandidate.tie_key()` order:
1. the baseline first;
2. then the largest W among active strata, ascending;
3. then Σq ascending;
4. then per-stratum (W_s, q_s) in map order.

`GenericGridSearch._rank_configs` sorts stably on the score, so equal scores keep enumeration order: the baseline
wins a tie, then the smaller W, then the smaller q. No extra tie code is needed.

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
genome-CV**.

Graft search per flow:

| item | count | time |
|---|---|---|
| pool fits (RF) | 24 | ~1–2 min |
| distinct sources (E: winners often coincide) | 2–3 (max 6) | — |
| candidate CV evals | 39 × 2.5 ≈ 100 (max 234) | ~15 min (max ~35 min) at ~9 s; W160 / large-q candidates cost somewhat more |
| refit test evals | ≤ 5 + the baseline cache hits | ~ as today's after-GA checkpoint |
| **total** | | **~20 min typical, ≤ ~45 min**: ~5–10× the grid phase, ~2–4 % of the GA phase |

With `ids_neuron_cache=true` (ABI 31; off in E), kept neurons are identical across candidates within a fold, so only
the focused neurons would train per candidate. This is a possible later saving, not assumed.

## 4. Data flow

```
ingestion: validate_flow_params -> resolve_graft -> check_graft_phase (placement, refusals, ABI over the candidate set)
factory:   load(retain_train_columns=map.rule_columns) -> GraftStrataMap -> SeparatingBitSelector -> FocusedGraft
           -> evaluator.set_focused_graft; log "[GRAFT] map=strata_v1/unsw-nb15.json rule=rfgain80_v1 candidates=39 ..."
GRAFT experiment:
  init test eval = GA winners (genome_hash cache hits)
  pools_k for k in 0..4 from get_fold_indices(k) train rows; pools_all from all of TRAIN     [once]
  for each distinct source G:
     _GraftGridCore: candidates (tie order) -> GraftFoldGenomes(G, c, pools_0..4)
        -> evaluator.evaluate_per_fold_mean   [Rust: fold-k genome trained on the other folds, scored on fold k, ONE mean impl]
        -> fitness calculator + FPR gate (ram_core gated_combine_flat_bounds) -> stable rank -> winner c*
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
	widths: tuple[tuple[int, ...], ...]      # candidate W per stratum
	qs: tuple[tuple[int, ...], ...]          # candidate q per stratum (0 = stratum off)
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
  "name": "unswr E + graft search S{80,120,160}x{0,16,32,64,100} T{80}x{0,32,64} s1",
  "config": {
    "params": {
      "architecture_type": "ids", "ids_dataset": "unsw-nb15", "ids_split": "random_3way", "seed": 20421,
      "ids_graft_strata_map": "strata_v1", "ids_graft_strata": ["S", "T"],
      "ids_graft_widths": [[80, 120, 160], [80]],
      "ids_graft_qs": [[0, 16, 32, 64, 100], [0, 32, 64]],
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
   - It returns `num_genomes` tuples `(ce, acc, f1, fpr, threshold, ms)`.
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
6. **Ties.** Candidates with equal synthetic scores give the baseline first, then the smaller W, then the smaller q.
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

## 13. Build order and estimate

1. Base the branch on `ids-mixed-width-fix` (ABI 32). Add `GraftSettings`, `GraftCandidate`, resolution, refusals,
   KNOWN_PARAMS and the ABI check over the candidate set. (0.75 d)
2. Rust worker crate: per-fold mean (promote the existing mean) + `cargo test` parity. ram_core gate
   generalization + golden tests. pyapi, ABI 33. (1 d)
3. Strata map + the loader column hook. (0.5 d)
4. `SeparatingBitSelector` with per-fold rows + the parity and no-leak tests. (0.5 d)
5. `FocusedGraft` (nested victims, last-copy rule, draws) + the determinism and ordinal tests. (0.5 d)
6. `_GraftGridCore`, `GraftStrategy`, `ExperimentType.GRAFT`, `typed_selection`, the partial-file resume, flow/worker
   wiring, extra_metrics. (1.25 d)
7. Dashboard Rust + Svelte. (0.5 d)
8. Report scripts. (0.25 d)
9. Bit-identity run + smoke flow. Run the pre-deploy wheel review. Worker wheel ABI 33 swapped at idle; controller
   wheel rebuilt for the ram_core change. (0.75 d)

**Total about 6 dev days** (rev 1: 4–4.5). Runtime about 20 min per flow, at most about 45 min (§3.6).
