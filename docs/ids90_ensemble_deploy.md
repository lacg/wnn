# IDS-90 lever 2: fixed-rule ensemble phase (branch `ids-ensemble`, 03/12/2026). Deploy note

Built, NOT deployed. Luiz approved the build on 03/12 at about 15:00 EST ("not that confident on the size of the ensemble, but let's test anyway").

## What it is

A new phase type, `ensemble`. It is eval-only, like the lambda sweep, and it is the flow's ONLY phase.

**Members.** Each member is fixed by rule. It is the final `best_f1` row of the last completed phase of each flow in `ensemble_member_flows` (for a graft-only flow, the graft winner). The genome comes from that phase's checkpoint, matched by `genome_hash`. VAL never selects a member.

**Size.** `ensemble_size` k keeps the first k members ordered by flow seed, so the k = 2 ⊂ 3 ⊂ 5 sweeps are nested.

**Scoring.** Each member is retrained from its OWN params through `IdsEvaluatorFactory.create`, with `ids_graft_*` dropped (those keys only steer the search). Its K-vector scores come from `score_multiclass_sets` (Rust).

**Fidelity gate.** Decoded alone, a member must reproduce every stored TEST decode mode exactly. Otherwise the flow fails.

**Combine.** `mean_score` takes the mean of the scores, then applies the same Rust decode (`multiclass_modes_from_scores`): all modes, with the `margin_val_cal` τ fitted on VAL.

**Output.** One `test_summaries` row with:
- `final` / `best_f1`;
- `genome_hash` `ens-<12 hex>`;
- no cache scope;
- `threshold_metadata` = the modes, `val_partition` and an `ensemble` marker (members, combine, size, total footprint);
- footprint = the SUM over members (the size cost).

The experiment's `extra_metrics.ensemble` holds the same marker.

**Refusals.** A flow is refused when:
- a member is not completed;
- a member's params differ from the flow's outside `seed` and `ids_graft_*`;
- the flow carries its own `ids_graft_*` keys;
- the classification is hierarchical, or the dataset is streaming;
- two members share a seed;
- the ensemble keys appear without an ensemble phase, or another phase sits beside it.

**Code.**
- `src/wnn/ram/experiments/`: `ensemble_settings.py`, `ensemble_member_loader.py`, `ensemble_scorer.py`, `ensemble_phase.py`
- hooks in `worker.py`, `flow.py`, `experiment.py` (`ExperimentType.ENSEMBLE = 9`) and `params.py` (`KNOWN_PARAMS`)
- `IDSEvaluator.decode_multiclass_scores`, plus an extract-method of the mode-dict builder (`ids_evaluator.py`)

**No Rust change and no wheel.** The worker wheel at ABI 34 already exposes `score_multiclass_sets` and `multiclass_modes_from_scores`.

## Verified

- `tests/test_ids_ensemble.py`: 12 passed. It covers the member list, k = 1 identity, the VAL-only τ, the gate, the labels and the stored row.
- The worker and IDS suite (42 files): 554 passed, 5 skipped.
- Dashboard `cargo test`: 18 passed.
- `svelte-check`: 47 errors with and without the change, so none are new.
- Real data, read-only: an ensemble of one over GW 7669 reproduced the stored TEST row on all 10 modes, every field and `val_partition`, in about 20 s. No multi-member TEST number was computed.
- `scripts/ids90_ensemble_identity_check.py` over 17 live flows (E, host, GW, AB, A and the running 7684): the deployed and patched trees give byte-identical digests (param validation, `IdsEvaluatorSettings`, test-cache key, experiment configs). The ensemble check returns `None` for every flow.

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

**Dashboard (optional, separate).** The backend change is the `Ensemble` `ExperimentType` variant. The UI change is the type label and duplication. Until the dashboard is rebuilt, POST the phase as `{"phase_type": "ensemble", "experiment_type": "grid_search"}`: `create_flow` keeps an explicit `phase_type` and gives it 1 step. After a rebuild, `"experiment_type": "ensemble"` works.

## Risk

- **Existing flows:** low. The new branches activate only on `phase_type` "ensemble" or `ensemble_*` keys. The one shared-code change is an extract-method in `evaluate_multiclass_at_thresholds`, covered by the suite and the k = 1 real-data identity.
- **Cost of an ensemble flow:** the flow's own evaluator load (about 20 s) plus about 20 s per member. One evaluator pair is alive at a time (about 5 GB on unswr).

## Proposed first flows

Every flow carries the params of its first member by seed, minus `ids_graft_*`, plus the ensemble keys.

| # | members (seed order) | k | logical cells |
|---|---|---|---|
| smoke | AB 7675 | 1 | 1.41M (must equal 7675's row exactly) |
| AB-k2 / k3 / k5 | 7675, 7677, 7679, 7681, 7683 | 2 / 3 / 5 | 2.82M / 4.29M / 6.81M |
| GW-k2 / k3 / k5 | 7669, 7670, 7671, 7672, 7673 | 2 / 3 / 5 | 2.74M / 4.20M / 6.68M |

At n = 10: the same set over r20426-30.
