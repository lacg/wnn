Filed as IDS-201 until 28/12/2026.

# IDS-104: a new graft for UNSW random on the train-only features

Luiz, 28/12/2026. The adopted UNSW recipe (network E, then the GW graft) reads `ct_src_dport_ltm`, `Spkts` and `proto`. They are not in the train-only top 20, so it cannot run on the paper split (IDS-103).

Status: designed, coded and tested. The three flows and the adoption rule are **approved** (Luiz, 28/12/2026; sections 5 and 6). **No flow created yet.** Everything below marked *development* uses TRAIN rows of `random_3way` only. No VAL or TEST row was used for the design, and `random_3way_paper` was not scored.

## 1. What GW does

GW replaces some of E's neurons with neurons aimed at two hard pockets of traffic, where Fuzzers attacks look like normal traffic:

- **S:** `sttl` 254 and `ct_state_ttl` 1
- **T:** `sttl` 254 and `ct_state_ttl` 2

Each new neuron reads at least 2 bits of the TTL features, so it recognises the pocket, and draws the rest from bits that separate Fuzzers from normal rows there.

**What the new neurons read** (stored networks, mean bits per neuron): `sbytes` 45, `smeansz` 26, `dur` 8, `dmeansz` 5, `Spkts` 4, `ct_srv_dst` 3, `ct_src_dport_ltm` 1 to 2. E's own neurons read `sbytes` 27 and `smeansz` 11.

**What it repairs** (development, held-out TRAIN folds, both at 0.26 % false alarms, mean of 3 networks):

| | Fuzzers caught in S | Fuzzers caught in T | False alarms in S | False alarms in T |
|---|---|---|---|---|
| E | 62.6 % | 59.0 % | 1,330 | 422 |
| E + GW | 62.6 % | 62.0 % | 1,231 | 503 |

GW removes false alarms in S, and the network spends them on catching more Fuzzers in T. Other traffic hardly changes.

## 2. The same signal in the train-only list

The main GW features are all still there: `sbytes`, `smeansz`, `dmeansz`, `ct_srv_dst`, `dur`, and the three TTL anchors. The lost ones have a good replacement: **`ct_srv_src` and `ct_dst_src_ltm`**, two counters of recent connections from the same source, like `ct_src_dport_ltm`.

Forest inside each pocket, Fuzzers against normal (development, 5-fold on TRAIN, AUC):

| Features | S | T |
|---|---|---|
| GW's 7, legacy list | 77.1 | 79.0 |
| GW's survivors, train-only list | 76.9 | 77.5 |
| Survivors + `ct_srv_src` | 78.0 | 78.6 |
| Survivors + `ct_dst_src_ltm` | 78.6 | 78.4 |
| All 17 non-TTL train-only features | 79.7 | 79.2 |

No other single feature helps in both pockets, and removing either counter from the full list costs the most or nearly the most (1.2 to 2.1 points).

## 3. The new graft

**Recommended: `strata_train_only_v1`.** GW with one change, the feature sets:

- **S:** `sbytes`, `smeansz`, `dmeansz`, `ct_srv_dst`, `dur`, **`ct_srv_src`**, **`ct_dst_src_ltm`**
- **T:** `sbytes`, `smeansz`, `ct_srv_dst`, `dur`, **`ct_srv_src`**, **`ct_dst_src_ltm`**

Pockets, anchors, bit rule, sizes searched, selection by 5-fold CV on TRAIN and false-alarm limit are GW's. No new neuron type, no Rust change, no new parameter.

**Second variant, not recommended first:** the same, and every new neuron must read 4 bits of each counter (`ids_graft_feature_quota`, already in the code). Reason: a free draw takes few counter bits.

Pool hashes on all of TRAIN: S `fd163ad684972e79` (187 bits), T `b774686387da4993` (154 bits). The same code reproduces GW's two recorded hashes.

## 4. Development evidence

No E network exists yet on the train-only list, so the hosts are three random networks of E's size, with no search. Folds 0 to 2 of 5 (the machine was shared), one fixed graft size, CPU only. F1 at 0.26 % false alarms, mean of 3:

| Host | Graft | F1 | Fuzzers caught, S | Fuzzers caught, T |
|---|---|---|---|---|
| Searched E, legacy list | none | 95.63 | 62.6 % | 59.0 % |
| | GW | 95.77 | 62.6 % | 62.0 % |
| Random, legacy list | none | 95.51 | 61.9 % | 56.1 % |
| | GW | 95.78 | 64.1 % | 58.6 % |
| Random, train-only list | none | 95.54 | 62.6 % | 55.7 % |
| | any bits, TTL anchors kept (control) | 95.63 | 63.4 % | 58.6 % |
| | GW's survivors only (control) | 95.73 | 64.5 % | 56.9 % |
| | **new graft** | **96.01** | **66.5 %** | **63.6 %** |
| | new graft + counter quota | 95.98 | 65.9 % | 63.3 % |

- The new graft beats no graft and both controls on 3 of 3 networks. The two counters give more than half of the gain.
- The quota adds nothing at equal false alarms.
- **Expect less in the real flows.** On the legacy list GW gained 0.27 on random networks and 0.14 on searched ones. Whether a searched E keeps the same share of this gain is what the flows must show.
- The features were chosen on the same TRAIN rows that these folds hold out, so the numbers lean a little in our favour.

Per network: `docs/ids104/development_evidence.yaml`.

## 5. The chain and its cost

The graft sits on E, and E must be searched again: every stored E uses the legacy list. One flow per seed does it all:

1. Grid search and GA of E on the train-only list: about 12.1 h (mean of flows 7591 to 7593).
2. Graft: about 0.5 h (GW flows took 0.3 to 0.7 h).

**12.6 h per seed, about 38 h for 3 seeds.** Each flow gives both results, E alone and E + graft, on the same network. The second variant would add about 0.5 h per seed.

**Approved (Luiz, 28/12/2026): the three flows, about 38 h in total.** They are created only when both hold:

1. the controller work is done;
2. the IDS worker has been restarted since this code reached main (a running worker keeps the code it started with).

## 6. Decision rule, written before the runs

**Approved (Luiz, 28/12/2026):** adopt if F1 is better on 3 of 3 seeds, false alarms rise by at most 0.033 points on average, and no seed goes above 0.324 %. If 2 of 3 seeds are better, fly two more and adopt at 4 of 5. Otherwise the paper uses the network without a graft.

The rule in full, as written before the approval:

Read on TEST of `random_3way`, `best_f1` at `margin_val_cal`, seeds 20421 to 20423, E + graft against E on the same seed.

- **Adopt the graft** if F1 is higher on 3 of 3 seeds, mean FPR is at most 0.033 points above E's, and no seed is above 0.324 % FPR (the limits used for GW).
- **2 of 3 with a higher mean F1 and the FPR limits met:** fly seeds 20424 and 20425; adopt at 4 of 5 with the same limits.
- **Anything else:** the paper recipe is E alone on the train-only list.
- **To confirm with Luiz before the runs are read:** the approved wording asks only for 2 of 3 better seeds before flying two more. The bullet above also asks for a higher mean F1 and the FPR limits. They differ when 2 of 3 seeds are better but the mean F1 is lower or an FPR limit is broken. The approved wording also does not repeat the FPR limits for 4 of 5.
- The second variant flies only if the graft is adopted or goes to 5 seeds, and Luiz wants it.
- The legacy numbers are for reference, not part of the rule: the paper split allows only the train-only list.

This TEST has been read many times (`docs/ids_test_selection_audit.md`), so it only chooses the recipe. The paper number comes from `random_3way_paper`.

Reference, legacy list, TEST of `random_3way`, from the database:

| | F1 | FPR | Accuracy |
|---|---|---|---|
| E, seeds 20421 to 20423 | 95.37 | 0.268 | 99.33 |
| E + GW, seeds 20421 to 20423 | 95.60 | 0.264 | 99.37 |
| E, 10 seeds | 95.32 | 0.264 | 99.33 |
| E + GW, 10 seeds | 95.61 | 0.275 | 99.37 |

## 7. Code

- `src/wnn/ids/graft_strata/strata_train_only_v1/unsw-nb15.yaml`, registered in `STRATA_MAPS`.
- A map that reads a feature the flow does not encode is now refused when the flow starts. Before, it failed only at the graft, after the 12 h search.
- The graft loader opened the GA's mid-run file instead of the finished one. Fixed with `phase_checkpoint_file()`; checked on the real folder of flow 7591. Only graft-only flows (the second variant) use this loader.
- With the graft off, the test flow gives the stored digest (`ids86_flag_off_golden.yaml`) with the GPU on, on main and on this branch: old flows are unchanged. In CPU-only mode the digest differs because the cross-entropy moves by about 0.00000002, the CPU/GPU rounding accepted in IDS-93; the test is skipped there.

```
PYTHONPATH=src wnn/bin/python scripts/ids104_queue_flows.py           # dry run: bodies, checks, reference
PYTHONPATH=src wnn/bin/python scripts/ids104_queue_flows.py --post    # approved; only when both conditions in section 5 hold
```
