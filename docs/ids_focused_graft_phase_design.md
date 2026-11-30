# IDS focused-graft phase: design (draft, 30/11/2026)

Status: DESIGN ONLY. No code, no build, no flow. Evidence: `docs/ids_fuzzers_s_separation.md` (IDS-85) and
`docs/ids_outside_s_and_width.md` (IDS-86). Precedent reused throughout: `docs/ids_receptive_fields_design.md`
(versioned per-dataset map in `wnn/ids/`, domain-blind connectivity class in `connectivity/`, factory attaches it to
the evaluators, `[RF]` provenance line).

**No new neuron semantics.** A focused neuron is an ordinary neuron of the flow's memory mode and write rule. Only its
connections, and its width, are chosen differently. Memory, cells, decode, kernels and exporters are untouched.

## 1. What the phase does

A new last phase, `phase_type: "graft"`, runs after GA Neurons:

1. **Winners.** It re-derives the GA's reported winners exactly as `Experiment._select_test_genomes` does: the GA's
   final population and its CV metrics, through `fitness_calculator.bests()`, give best_ce, best_acc, best_f1,
   best_fpr and best_fitness. It also takes the GA's `best_genome`. Identical genomes are grafted once, by
   genome_hash.
2. **Strata, on TRAIN only.** It reads the per-dataset strata map (`strata_v1`): the S and T rules on raw
   `sttl` / `ct_state_ttl`, the positive class (`Fuzzers`) against benign, and the feature sets per stratum.
3. **Separating bits, on TRAIN only.** Rule `rfgain80_v1` (§3) picks each stratum's pool of encoded bits. The bit
   lists and the rule version are recorded.
4. **Graft.** In every cluster, q neurons are replaced by focused neurons of width W. Each one holds
   `ids_graft_anchor_bits` (default 2) anchor bits plus W − anchors distinct bits from the pool. This is ONE seeded
   draw: no best-of-k, and no VAL anywhere in the construction.
5. **Retrain and score** through the existing Rust paths:
   - `evaluator.evaluate_batch` for the K-fold CV iteration row;
   - `_validate_one_genome` for the full-train retrain, VAL calibration and the TEST report.
6. **Checkpoint.** It writes the `final` test checkpoint of the graft experiment ("after-graft") in `test_summaries`,
   with the same 7 threshold modes, plus one `iterations` row. The dashboard then shows Grid | GA | Graft.

**Control.** `ids_graft_pool = "anchored_random" | "random"` grafts the same q × W neurons into the same victim slots,
from the same seed, drawn from ALL encoded bits:
- `anchored_random` keeps the anchors. It isolates *focus*.
- `random` drops the anchors. It isolates *width + count*.

Which control the prereg needs is an experiment-design call (flag F3).

## 2. Where each piece lives

One class per file. Enums sit with their class.

| file | new/mod | responsibility |
|---|---|---|
| `src/wnn/ids/graft_strata/strata_v1/unsw-nb15.json` | new | Versioned map with `anchor_features` (`sttl`, `ct_state_ttl`, `dttl`) and `strata[]`. Each stratum has `name`, `rule` (raw column → allowed values), `positive` (category name), `negative` (`"benign"`) and `feature_sets` (list of lists). v1 has S and T, with the IDS-85/86 k3 sets: S `[[sbytes,Spkts,ct_srv_dst],[sbytes,ct_srv_dst,smeansz]]`, T `[[sbytes,ct_srv_dst,ct_src_dport_ltm],[smeansz,ct_srv_dst,ct_src_dport_ltm]]`. CICIDS / CIC-IoT get no file until measured; the graft is refused there. |
| `src/wnn/ids/graft_strata_map.py` | new | `GraftStrataMap` (frozen dataclass): loads and validates the file, computes the per-TRAIN-row stratum id from the retained raw columns, and resolves anchor bits from `encoder.feature_bit_ranges()`. Hook: `ids_graft_strata_map="auto_tree_v1"` would select a finder class instead of a file (§8). |
| `src/wnn/ids/separating_bit_selector.py` | new | `SeparatingBitSelector` + `SeparatingBitRule` enum (`RFGAIN80_V1`). Per stratum: bucket TRAIN rows, fit the RF, sum split gain per cut bit, keep the 80 % set (§3). |
| `src/wnn/ram/strategies/connectivity/focused_graft.py` | new | `FocusedGraft` (frozen dataclass, domain-blind) + `GraftPool` enum (`FOCUSED`, `ANCHORED_RANDOM`, `RANDOM`) + `GraftReplaceRule` enum (`RANDOM_LASTCOPY`). Holds per-stratum pools, anchor bits, widths, q, seed and versions. `graft(genome) -> (ClusterGenome, GraftRecord)`, `check_abi(genome)`, `provenance()`. |
| `src/wnn/ram/strategies/connectivity/graft_strategy.py` | new | `GraftStrategy`: the same `optimize()` / `set_tracker()` surface as `GridSearchStrategy`. It grafts the winners, scores them once by CV, records one iteration, and returns an `OptimizerResult` that carries `typed_selection`. |
| `src/wnn/ram/experiments/graft_settings.py` | new | `GraftSettings` (typed dataclass, §5). |
| `src/wnn/ram/experiments/ids_param_resolution.py` | mod | `resolve_graft(params) -> GraftSettings \| None` and `check_graft_phase(params, phase_types)`. |
| `src/wnn/ram/experiments/IdsEvaluatorSettings.py` | mod | New field `graft: GraftSettings \| None`. |
| `src/wnn/ram/experiments/IdsEvaluatorFactory.py` | mod | `focused_graft(dataset, s)` builds the `FocusedGraft` or returns None, and attaches it with `evaluator.set_focused_graft`, exactly like `receptive_fields()`. It passes `retain_train_columns` to `load()` only when the graft is on. |
| `src/wnn/ids/dataset.py` + the UNSW loader | mod | `IDSDataset.train_columns: dict[str, np.ndarray] \| None`, filled only for the requested raw columns, TRAIN rows only, before `release_source_data`. Default `()` retains nothing. |
| `src/wnn/ram/experiments/experiment.py` | mod | `ExperimentType.GRAFT = 8`. A `run()` branch builds `GraftStrategy`. `_run_test_eval(..., selected=None)` uses `result.typed_selection` when present. |
| `src/wnn/ram/strategies/connectivity/framework` (`OptimizerResult`) | mod | Optional `typed_selection: list[tuple[genome, GenomeType, metrics]] \| None = None`. |
| `src/wnn/ram/experiments/flow.py` | mod | `_pending_phase_type_and_iters` / `_running_phase_type` map GRAFT to `("graft", 1)`. Graft provenance goes to `update_experiment_extra_metrics`. |
| `src/wnn/ram/experiments/worker.py` | mod | `_build_experiment_configs`: `phase_type == "graft"` → `ExperimentType.GRAFT`. The legacy `type_map` gets `"graft"`. It calls `check_graft_phase`. |
| `src/wnn/ram/experiments/params.py` | mod | KNOWN_PARAMS entries (§5). |
| `dashboard/src/models/mod.rs` | mod | `ExperimentType::Graft` (serde `"graft"`). |
| `dashboard/src/db/parse.rs` | mod | `compute_max_iterations_from_phase_type("graft") = Some(1)`. |
| `dashboard/src/db/flows.rs`, `dashboard/src/api/flows.rs` | mod | `Graft => "graft"` in the branch that holds GridSearch / LambdaSweep (no `_{target}` suffix). |
| `dashboard/frontend/src/lib/flowTemplates.ts`, `flowNew/PhaseListEditor.svelte`, `flow/AddExperimentForm.svelte` | mod | `'graft'` as an experiment/phase type option. The optimize checkboxes are hidden, as for grid. |
| `dashboard/frontend/src/lib/components/flow/ExperimentsTable.svelte`, `routes/flows/[id]/+page.svelte` | mod | A `GRAFT` badge and phase group. `expTypeFromPhase('graft') = 'graft'`, so duplication keeps the phase. |
| `logs/ids/ids_width_tick_table.py` (+ the Rule-7 5-table builder used for IDS reports) | mod | A Graft column next to Grid / GA. |

The test-summary views (`TestProgressionChart`, `TestProgressionTable`) already group by `(experiment_id, test_point)`.
The third experiment's rows render with no change.

## 3. Rules (deterministic, versioned)

**Strata (`strata_v1`).** A TRAIN row is in stratum s iff every `rule` column's raw value is in the allowed set. The
raw columns are retained by the loader. Rules are not decoded from bits: cut-E's `sttl` cuts are
`[0.5, 61, 62.5, 253, 254.5]`, so a bit rule cannot separate 253 from 254. Strata are never computed on VAL or TEST.
Scoring stays global (one tau, the production vote).

**Separating bits (`rfgain80_v1`).** This reproduces `logs/ids/ids_fuzzers_s/p1d.py`. For each stratum and each
feature set:
1. Rows: TRAIN rows of the stratum, positive = the category, negative = benign.
2. Bucket of a feature = the popcount of its threshold bits in the encoded row. This equals the script's
   `searchsorted(thr, v, side="right")`. The invalid-flag bit is excluded. This needs a small accessor on
   ThermometerEncoder that returns each feature's threshold sub-range, if one does not already exist.
3. Fit `RandomForestClassifier(n_estimators=200, random_state=20421)`. The constant is part of the rule version; it
   is not the flow seed, so the pool is a property of (dataset, encoder, rule).
4. Sum the weighted impurity decrease per split. Map threshold t to bucket `k = floor(t) + 1`, which is bit
   `start + k - 1`.
5. Per feature, keep the bits holding 80 % of that feature's gain, plus the first bit past 80 %.

The pool is the union over feature sets. The anchor bits are every threshold bit of `anchor_features`, 14 bits on
cut-E unswr. Recorded: the rule version, `sklearn.__version__`, the row counts and the sorted bit list per stratum.

**Graft draw (`random_lastcopy_v1`), per source genome.** Let `rng_v = default_rng([graft_seed, hash_int(genome),
0xV1])`.
1. **Victims.** In each cluster, draw `Σ_s q_s` distinct positions with `rng_v`.
2. **Copies (the IDS-50 ordinal).** The sampling key is the identity plus the occurrence ordinal among copies
   (`neuron_sample_key.rs`; ids85-neuron-position-invariance 5216d3eb). For every identity with r victims among its m
   copies, move the r victims to that identity's r LAST occurrences. Every surviving neuron then keeps its ordinal,
   so it keeps its mask and its cells, bit-for-bit. The multiset removed is unchanged. The IDS-85/86 measurements
   used a plain random drop, which also re-drew some survivors' masks (draw-like noise of about 0.2 % of reads).
   v1 removes that confound.
3. **Fill.** Focused neurons take the victim slots in ascending position, strata in map order.
4. **Connections.** Neuron i of stratum s uses `rng_c = default_rng([graft_seed, hash_int(genome), s, i])`. It draws
   `anchor_bits` distinct anchors, then W − anchors distinct bits from (pool_s ∪ anchors) minus those already
   chosen, kept in drawn order. This is the `draw_focused` of `p2_width.py`.
   - `anchored_random`: pool_s = all encoded bits.
   - `random`: no anchors, W distinct bits from all bits.

   Victims depend only on (seed, genome), not on the pool, so the control and the focused arm replace the SAME
   neurons (a paired control).
5. **Result.** A new genome with per-neuron `bits_per_neuron` and the same `neurons_per_cluster`. Equal count is
   IDS-86 variant (a). Equal cells (b) is a later rule value, not v1.

**ABI guard.** `FocusedGraft.check_abi(grafted)` raises before any training when both hold:
- some cluster mixes widths with max > 64;
- `require_accel().ABI_VERSION < 32` (`MIXED_WIDE_MIN_ABI = 32`, the IDS-83 fix on branch ids-mixed-width-fix,
  8c03b72d).

This is broader than "W > 64". Grafting W = 48 into 80-bit E also mixes widths with max 80, and ABI 31 mis-scores it.
Homogeneous W = 80 into 80-bit E passes on ABI 31. The check also runs at ingestion (worker), against the source
widths from the flow's `max_bits`, so a doomed flow fails before the grid.

## 4. Data flow

```
worker ingestion: validate_flow_params -> resolve_graft(params) -> check_graft_phase(params, phase_types)
IdsEvaluatorFactory.create: load(retain_train_columns = map.rule_columns if graft else ())
   -> focused_graft(dataset, s): GraftStrataMap -> SeparatingBitSelector (pool=focused only) -> FocusedGraft
   -> evaluator.set_focused_graft(fg); log "[GRAFT] map=strata_v1/unsw-nb15.json rule=rfgain80_v1 S=205b T=195b anchors=14b ..."
flow loop: ... GA Neurons (state.population, state.evals) -> experiment GRAFT
Experiment.run(GRAFT):
   init test eval  = GA winners again (genome_hash cache hits, no compute)
   GraftStrategy.optimize: winners = fitness_calculator.bests(pop, evals) (+ best_genome)
      -> fg.graft(each distinct) -> fg.check_abi -> evaluator.evaluate_batch(grafts)   [Rust CV, TRAIN folds]
      -> tracker.record_iteration(1 row) + genome evaluations
      -> OptimizerResult(final_population=grafts, population_metrics, typed_selection=[(graft(w_t), t, m)])
   final test eval = _run_test_eval(selected=typed_selection) -> _validate_one_genome x 5   [Rust full-train, VAL cal, TEST]
   flow: update_experiment_extra_metrics(exp, {"graft": fg.provenance_dict() + per-type GraftRecord})
```

**Label preservation (flag F2).** The after-graft `best_f1` row is the graft of the GA's `best_f1`. The grafts are
NOT re-ranked by `bests()`. Re-ranking would only use CV (TRAIN), so it would not leak, but it would break the
per-type Grid | GA | Graft pairing that Rule 7 reads.

**CV row honesty.** The pools were selected on all of TRAIN, held-out folds included. So the after-graft CV
`iterations` row is mildly optimistic. Nothing selects on it, and it is never reported; only the TEST checkpoint is.

## 5. Params and the full-stack path

`GraftSettings` (frozen, typed; `None` = off):

```python
@dataclass(frozen=True)
class GraftSettings:
	strata_map: str            # "strata_v1" (file) | later "auto_tree_v1" (finder)
	strata: tuple[str, ...]    # names from the map, map order
	bit_rule: str              # "rfgain80_v1"
	widths: tuple[int, ...]    # one per stratum
	qs: tuple[int, ...]        # per cluster, one per stratum
	anchor_bits: int           # >= 0; 0 only with pool="random"
	replace_rule: str          # "random_lastcopy_v1"
	pool: str                  # "focused" | "anchored_random" | "random"
	seed: int
```

| key (KNOWN_PARAMS) | values / default | read at |
|---|---|---|
| `ids_graft_strata_map` | `"off"` (default) \| `"strata_v1"` | `resolve_graft` |
| `ids_graft_strata` | list of names; default = all strata in the map | `resolve_graft` |
| `ids_graft_bit_rule` | `"rfgain80_v1"` (only value) | `resolve_graft` |
| `ids_graft_width` | int, or list with one per stratum. REQUIRED when on, in [anchors+1, 256]. | `resolve_graft` |
| `ids_graft_q` | int, or list with one per stratum. REQUIRED when on, Σq < min neurons per cluster. | `resolve_graft` (+ a runtime check per genome) |
| `ids_graft_anchor_bits` | int, default 2 | `resolve_graft` |
| `ids_graft_replace_rule` | `"random_lastcopy_v1"` (only value; `"train_impact"` is refused, §7) | `resolve_graft` |
| `ids_graft_pool` | `"focused"` (default) \| `"anchored_random"` \| `"random"` | `resolve_graft` |
| `ids_graft_seed` | int, default = the flow `seed` | `resolve_graft` |

**Refusals.** Each raises a ValueError at ingestion, so the flow fails before any work:
- any `ids_graft_*` key set while the map is `"off"`, or with no graft phase;
- a graft phase without the map;
- a graft phase that is not the last experiment, or that has no searched or grid phase before it;
- `ids_receptive_fields="family"`: focused neurons are cross-family by design;
- `ids_streaming`, hierarchical or multiclass classification (all unmeasured in v1);
- no map file for the dataset;
- the positive category not in `category_names`;
- a list length that does not match the strata.

**Hop-by-hop (Rule 6).**
1. Svelte: flow form or JSON params → `POST /api/flows`. `params` is the free-form HashMap; no Rust field is needed.
2. The experiment row gets `phase_type: "graft"` from the `experiment_type: "graft"` serde variant. Max iterations
   is 1.
3. Worker: `flows.config_json.params` → `validate_flow_params` (KNOWN_PARAMS) → `resolve_graft` → `GraftSettings` in
   `IdsEvaluatorSettings.graft`.
4. `IdsEvaluatorFactory` → `FocusedGraft` on the evaluators → `Experiment` (GRAFT branch) → `GraftStrategy`.
5. Rust: no new entry point. `IDSCacheWrapper` K-fold evaluation and the full-train test evaluation receive ordinary
   genomes.
6. Back to the DB: an `iterations` row; `test_summaries` rows (`init` and `final` under the graft experiment);
   `experiments.extra_metrics.graft` (provenance + bit lists).
7. Svelte reads the existing endpoints and renders the third column.

**Off = bit-identical, no RNG.** With the map `"off"`:
- `resolve_graft` returns None without reading anything else;
- the loader retains no columns;
- no selector, no `FocusedGraft`, no draw;
- no experiment row of type GRAFT exists, so `_pick_train_subset`'s module-level `random` call sequence is
  unchanged.

## 6. Creating a flow (POST /api/flows)

```json
{
  "name": "unswr E + graft S64xW128 + T32xW80 s1",
  "config": {
    "params": {
      "architecture_type": "ids", "ids_dataset": "unsw-nb15", "ids_split": "random_3way",
      "seed": 20421,
      "ids_graft_strata_map": "strata_v1", "ids_graft_strata": ["S", "T"],
      "ids_graft_width": [128, 80], "ids_graft_q": [64, 32],
      "ids_graft_anchor_bits": 2, "ids_graft_pool": "focused"
    },
    "experiments": [
      {"name": "Grid Search (neurons x bits)", "phase_type": "grid_search", "experiment_type": "grid_search"},
      {"name": "GA Neurons", "phase_type": "ga_neurons", "experiment_type": "ga"},
      {"name": "Focused Graft", "phase_type": "graft", "experiment_type": "graft"}
    ]
  }
}
```

Add the rest of E's params (write rule, vote share, sample rate, bits/neurons bounds) unchanged. After creating the flow, verify the experiment count is 3
(Rule 2).

## 7. Rust: gaps and deploy

- **Nothing new in Rust for v1.** Retraining, CV scoring, test scoring, mixed per-neuron widths and the identity
  sampling key all exist. The one prerequisite is the **ABI-32 worker wheel** (IDS-83 fix, built, armed for swap).
  The graft branch should be cut from `ids-mixed-width-fix`, because `accel.py` asserts `EXPECTED_ABI == 32` there.
- **No ABI bump. No wheel build or swap for this change.** Worker Python lands at a worker-idle restart, after the
  ABI-32 swap. The dashboard binary is rebuilt and restarted for the `Graft` enum variant.
- **Deferred items that WOULD need Rust:**
  - `replace_rule="train_impact"` (lowest TRAIN impact first): a per-neuron leave-one-out TRAIN score is a
    neurons × rows loop. It needs a worker-crate function, for example `IDSCacheWrapper.neuron_train_impact(genome,
    folds)`. Refused in v1.
  - `strata_map="auto_tree_v1"` (the shallow tree on out-of-fold TRAIN errors, being prototyped): it needs per-row
    out-of-fold scores from the K-fold pass. If `export_neuron_outputs` cannot target a fold's held-out rows, that is
    a new worker-crate export. The tree itself is a library fit, like the next bullet.
- **Python library fit (flag F1).** `rfgain80_v1` is an sklearn RF in Python. It runs once per flow on a few thousand
  stratum rows, taking seconds. It is an encoder-fit-class TRAIN preprocessing step with the same precedent as
  `xgb_split_cuts.py` (IDS-70 cut-E). It is not a search loop or a metric, so I place it in Python and do not port an
  RF to Rust. If you read Rust-first strictly here, the alternative is a Rust single-pass rule. That would be a
  different rule, and the IDS-85/86 evidence would not transfer to it.

## 8. Checkpoint and resume

- The graft is one deterministic step. `Experiment._save_checkpoint` stores the grafted genomes,
  `population_metrics` and the `GraftRecord`s in the checkpoint JSON.
- **Stopped during the graft:** the flow resumes at the graft index from the GA checkpoint. The rerun gives the same
  pools, victims and draws, so the same genome_hashes, and the test cache serves any genome already scored.
  `GraftStrategy` checks `shutdown_check` between genomes and returns `StopReason.SHUTDOWN`.
- **Stopped after the graft:** `_load_skipped_experiment` loads its checkpoint like any phase. The DB fallback
  `_load_from_database` matches only `ga_*` / `ts_*`. For a graft with no checkpoint, recompute it (cheap and
  deterministic) instead of extending that fallback.
- The test-cache key needs no graft term: genome_hash pins the grafted genome, and scoring is unchanged (as with RF).

## 9. Test plan

1. **Flag-off bit-identity.**
   - Unit: `IdsEvaluatorSettings.from_params({...E params...}).graft is None`, and `load()` gets
     `retain_train_columns=()`.
   - End-to-end: a tiny grid+GA unswr flow (budget 2 gens) before and after the change gives identical genome_hashes,
     `iterations` rows and `test_summaries` values.
2. **Pool parity with the evidence.** On unswr random_3way with E's encoder, `rfgain80_v1` gives exactly the 205-bit
   S pool (`logs/ids/ids_fuzzers_s/p1d_sepbits.json`) and the 195-bit T pool (`p1b_T_sepbits.json`).
3. **Determinism.**
   - Grafting the same genome twice (two processes) gives identical connections.
   - Two genome types sharing a genome give one graft.
   - `focused` and `anchored_random` with the same seed choose identical victim positions.
4. **Copy-ordinal invariance (Rust-backed).** On E7591 (217/250 copies), every surviving neuron's exported TRAIN
   cells are bit-identical before and after the graft (`export_trained`). A unit test checks that the canonicalized
   victims are the last occurrences.
5. **ABI guard.** With `ABI_VERSION` monkeypatched to 31:
   - W=128 into 80b raises before training;
   - W=48 into 80b raises;
   - W=80 into 80b passes.

   On the real ABI-32 wheel, W=128 scores and matches IDS-86's method check (separate-group combination equals the
   in-genome result).
6. **Refusals.** One case per refusal in §5.
7. **Dashboard.**
   - `POST /api/flows` with the §6 body creates 3 experiment rows, the graft row with `phase_type="graft"` and
     max_iterations 1.
   - Duplicating the flow keeps the graft phase.
8. **Smoke.** One tiny unswr flow on the worker. after-graft `test_summaries` hold 5 genome types × 7 modes, and
   `extra_metrics.graft` holds the bit lists and versions.

## 10. Duplication check

- **Not a Lamarckian `genesis_mode`.** Neurogenesis also adds or replaces neurons, but it is an iterative,
  stats-guided Rust loop (`evaluate_genomes_adaptive`) over a population. The graft is a one-shot pool draw with no
  training statistics. Folding it in would give a genesis mode with no genesis. A separate `ExperimentType` is the
  smaller change.
- **Not a ReceptiveFields family.** A focused neuron resembles a family with cross budget 0. But the anchor minimum
  and the "only q neurons" scope do not fit the projection, which applies to every neuron. The graft reuses RF's
  plumbing pattern (versioned map, factory attach, provenance), not its class. The two are refused together.
- **Not `xgb_split_cuts`.** That module creates thresholds; this one scores existing threshold bits by gain. They are
  different outputs. If a third tree-on-TRAIN use appears, promote both into one `representations/tree_splits.py`.
- **The analysis scripts** (`logs/ids/ids_outside_s/p2_width.py` `draw_focused`, `p1d.py`) are git-ignored one-offs.
  The phase becomes the single implementation; test 2 pins parity with them.

## 11. Flags for Luiz / experiment-design

- **F1.** sklearn RF in the worker for the bit rule (see §7). Accept it under the xgb-cuts precedent, or require a
  Rust rule, which would mean new evidence.
- **F2.** After-graft rows are reported per source genome type (label-preserving), not re-ranked.
- **F3.** Which control the prereg needs: `anchored_random` (isolates focus) and/or `random` (isolates width + count).
  Also n: IDS-86's honest gain is about +0.14 VAL, roughly 1.5–2 draw-SD.
- **F4.** v1 is equal-count (variant a) only. IDS-86's points fully inside the FPR cap were (a) W160/W120 q64. The
  doc's W128 q64 example has a worst draw of 0.293–0.297, above the 0.288 cap.
- **F5.** The victim rule changes from "random drop" (measured) to "random, last copy" (removes mask re-draws). Treat
  it as a clean-up, not a new lever.
- **F6.** The graft must be the last phase in v1. A GA after it would mutate focused neurons (unmeasured).

## 12. Build order and estimate

1. Base the branch on `ids-mixed-width-fix` (ABI 32). Add `GraftSettings`, `resolve_graft`, `check_graft_phase`,
   KNOWN_PARAMS and the refusal tests. (0.5 d)
2. Strata map file, `GraftStrataMap`, and the loader `retain_train_columns` hook with the bit-identity unit test.
   (0.5 d)
3. `SeparatingBitSelector` + the encoder threshold-range accessor + the pool parity test. (0.5 d)
4. `FocusedGraft` (victims, last-copy canonicalization, draws, ABI guard) + determinism, ordinal and guard tests.
   (0.5 d)
5. `GraftStrategy`, `ExperimentType.GRAFT`, `typed_selection` in `_run_test_eval`, flow/worker wiring, extra_metrics
   provenance. (1 d)
6. Dashboard Rust enum and branches + Svelte options and badge. (0.5 d)
7. Report scripts: Graft column. (0.25 d)
8. End-to-end bit-identity run + smoke flow, then land at a worker-idle restart after the ABI-32 swap. (0.5 d)

**Total about 4–4.5 dev days.** Runtime cost per flow: 2–5 distinct grafted genomes × (5-fold CV + one full-train
test evaluation), about the cost of one GA generation plus 5 test checkpoints.
