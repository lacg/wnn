# IDS-90 lever 2: fixed-rule ensemble phase (branch `ids-ensemble`, 03/12/2026). Deploy note

Built, NOT deployed. Luiz approved the build on 03/12 at about 15:00 EST ("not that confident on the size of the ensemble, but let's test anyway").

## What it is (amended 03/12 ~16:30 EST: Luiz, "try all the sizes")

A new phase type, `ensemble`. It is eval-only and must be the flow's only phase. ONE flow does the whole size study.

**Members.** Each member is fixed by rule: the final `best_f1` row of the last completed phase of each flow in `ensemble_member_flows` (for a graft-only flow, the graft winner). The genome comes from that phase's checkpoint, matched by `genome_hash`. VAL never selects a member or a subset. At most 8 members.

**Train once.** Each member is retrained ONCE from its own params (`ids_graft_*` dropped; search-only) through `IdsEvaluatorFactory.create`. Its TEST / TRAIN / VAL K-vector scores (`score_multiclass_sets`, Rust) are cached.

**Fidelity gate.** Decoded alone, each member must reproduce every stored TEST decode mode exactly, or the flow fails.

**Every subset.** All 2^n − 1 non-empty subsets (5 members: 5 + 10 + 10 + 5 + 1 = 31) are combined with `mean_score` and decoded by the same Rust call a single model gets (`multiclass_modes_from_scores`): all modes, `margin_val_cal` τ fitted on THAT subset's VAL. `ensemble_size` is gone ("size m" = members per subset; k stays folds, s seeds).

**Output.** One `test_summaries` row per subset:
- `test_point` `final`, `genome_type` `ens_m<m>_<flow>-<flow>…` (e.g. `ens_m3_7675-7679-7683`), never `best_*`, so `ids_width_tick_table.py` (which reads `genome_type='best_f1'` of graft/GA phases) and every best_f1 query ignore it;
- `genome_hash` `ens-<12 hex>`, no cache scope;
- `threshold_metadata` = the modes, `val_partition` and an `ensemble` marker (`size_m`, `subset_flows`, member provenance, total footprint);
- footprint = the SUM over the subset's members (its size cost).

**Report.** `scripts/ids90_ensemble_sizes_report.py <flow>`: per size m, mean ± SD over its subsets of TEST F1 / FPR / acc (margin_val_cal), VAL alongside (labelled VAL), cells. No best-subset column.

**Code.**
- `src/wnn/ram/experiments/`: `ensemble_settings.py`, `ensemble_member_loader.py`, `ensemble_scorer.py`, `ensemble_phase.py`
- hooks in `worker.py`, `flow.py`, `experiment.py` (`ExperimentType.ENSEMBLE = 9`), `params.py` (`ensemble_member_flows`, `ensemble_combine`)
- `IDSEvaluator.decode_multiclass_scores` + an extract-method of the mode-dict builder (`ids_evaluator.py`)
- dashboard: `ExperimentType::Ensemble`; `GenomeTestType::Ensemble` for any stored `ens_*` genome_type (without it the API GET maps unknown types to `best_ce`)

**No Rust accelerator change, no wheel.** ABI 34 already exposes `score_multiclass_sets` and `multiclass_modes_from_scores`.

## Verified

- `tests/test_ids_ensemble.py`: 14 passed (member list, each member trained once, 31 subsets with 5/10/10/5/1 per size, every 1-member row = the member's stored row bit for bit, VAL-only τ, the gate, labels, per-subset rows and summed cells, report lines).
- Worker / IDS suite: 538 passed, 5 skipped (38 files; 4 controller-wheel test files excluded: the installed `ram_controller` is now ABI 83, this base expects 82; unrelated).
- Dashboard `cargo test`: 19 passed. `svelte-check`: 47 errors before and after (none new).
- Real data, read-only: GW 7669 and AB 7675 alone reproduce their stored TEST rows on all 10 modes + `val_partition`. Member train + gate ≈ 17-20 s each; one subset decode ≈ 0.25 s. No multi-member TEST number was computed.
- `scripts/ids90_ensemble_identity_check.py` over 17 live flows: deployed vs patched trees byte-identical; the ensemble check is `None` for each.

**Expected runtime of the 5-member flow:** about 3 min (flow evaluator load ~20 s + 5 × ~20 s members + 31 × ~0.3 s decode/POST).

## Deploy (worker-idle only; Python-only patch)

Each flow runs in a fresh `flow_runner` subprocess that imports from the main checkout. So the patch goes in through `worker_swap.py` at idle, never by editing the checkout while a flow can spawn.

```bash
cd /Users/lacg/wnn && source wnn/bin/activate
PYTHONPATH=/Users/lacg/wnn/src python scripts/ids90_ensemble_identity_check.py > /tmp/ids90_before.json   # deployed tree
git diff 5dbcd52e ids-ensemble -- src/wnn > /tmp/ids90_ensemble_src.patch
git apply --check /tmp/ids90_ensemble_src.patch                                                         # must be silent
python scripts/detach_launch.py /tmp/ids90_swap.log /Users/lacg/wnn -- \
  python scripts/worker_swap.py --auto-detect-running --apply-patch /tmp/ids90_ensemble_src.patch \
  --marker /tmp/ids90_swap.marker
# after the marker appears:
PYTHONPATH=/Users/lacg/wnn/src python scripts/ids90_ensemble_identity_check.py > /tmp/ids90_after.json
cmp /tmp/ids90_before.json /tmp/ids90_after.json && echo IDENTICAL
```

If `git apply` fails, `worker_swap.py` relaunches on the old state. To revert: `git apply -R` the same patch, then swap again.

**Dashboard (rebuild BEFORE the ensemble flow runs).** Backend: `ExperimentType::Ensemble` and `GenomeTestType::Ensemble` (without the rebuild the API shows `ens_*` rows as `best_ce`). UI: the type label and duplication. The DB rows are right either way. Until the rebuild, a flow can still be POSTed as `{"phase_type": "ensemble", "experiment_type": "grid_search"}`.

## Risk

- **Existing flows:** low. The new branches activate only on `phase_type` "ensemble" or `ensemble_*` keys. The one shared-code change is an extract-method in `evaluate_multiclass_at_thresholds`, covered by the suite and the 1-member real-data identity.
- **Cost of an ensemble flow:** the flow's own evaluator load (about 20 s) plus about 20 s per member. One evaluator pair is alive at a time (about 5 GB on unswr).

## Proposed first flow

One flow: members AB 7675, 7677, 7679, 7681, 7683 (seeds 20421-25); params = 7675's minus `ids_graft_*`, plus `ensemble_member_flows`. 31 rows; the 5 size-1 rows double as the smoke test (each must equal its AB row). Cells per size m: 1.21-1.47M (m = 1) up to 6.81M (m = 5). At n = 10: the same over r20426-30.
