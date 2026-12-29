Filed as IDS-199 until 28/12/2026.

# IDS-103: the paper split

Luiz, 28/12/2026: "we have 1 3-way to select, and another for the paper". `random_3way` stays the split where recipes are chosen. **`random_3way_paper`** is the second one, for the final numbers only. Same name for UNSW-NB15, CICIDS2017 and the CIC-IoT-2023 subsample (`CIC-IoT-2023-neto-subsample`, the set flow 7778 uses). UNSW temporal has none: its TEST is the official file.

Status: built and checked locally. Nothing uploaded, no flow created, no model scored on the new TEST.

## 1. How it is built

- Same rows as `random_3way`, same part sizes, stratified on the binary label like the old split.
- The new TEST and VAL are drawn only from the old TRAIN rows. All old TEST and VAL rows go to the new TRAIN.
- Seed 199 (the story's old number; it stays), one draw, never redrawn. The new TRAIN is shuffled with the same seed.
- A row is identified by its position in the old files (TRAIN, then TEST, then VAL), not by its content.
- Files: `/Volumes/20260401-WDBlack-SN850X-2TB/wnn/ids_paper_split/<repository>/random_3way_paper/`, with `row_ids.npz` beside them. The folder also holds a loading cache (3.3 GB in all).
- `src/wnn/ids/paper_split_manifest.yaml` (in git) pins the hash and row count of every file. A changed file is refused.
- The loader reads the WD drive first, and Hugging Face only if the folder is missing. The final runs can therefore start without an upload.

| Dataset | Part | Rows | Benign | Attack | Attack share |
|---|---|---|---|---|---|
| UNSW-NB15 | TRAIN | 1,267,407 | 1,219,123 | 48,284 | 3.81 % |
| | TEST | 158,426 | 152,390 | 6,036 | 3.81 % |
| | VAL | 158,426 | 152,391 | 6,035 | 3.81 % |
| CICIDS2017 | TRAIN | 2,262,300 | 1,817,055 | 445,245 | 19.68 % |
| | TEST | 282,788 | 227,132 | 55,656 | 19.68 % |
| | VAL | 282,788 | 227,133 | 55,655 | 19.68 % |
| CIC-IoT subsample | TRAIN | 1,143,802 | 160,000 | 983,802 | 86.01 % |
| | TEST | 142,975 | 20,000 | 122,975 | 86.01 % |
| | VAL | 142,976 | 20,000 | 122,976 | 86.01 % |

The counts equal the old split's. Attack types are not stratified (nor were they before), so rare CICIDS types vary: Heartbleed has 1 TEST row, Sql Injection 1, Infiltration 7. Counts per type are in `docs/ids103/*.yaml`.

## 2. Checks

All passed on the three datasets (`docs/ids103/unsw-nb15.yaml`, `cicids2017.yaml`, `ciciot2023_neto_subsample.yaml`).

- **No overlap by row:** TRAIN/TEST, TRAIN/VAL and TEST/VAL share 0 row ids, and together they cover every row once.
- **No old TEST or VAL row in the new TEST or VAL:** 0. All of them are in the new TRAIN (UNSW 316,852; CICIDS 565,576; CIC-IoT 285,951).
- **The files hold the rows the ids name:** every row hash matches. Columns and types are unchanged.
- **The two-way `random` TEST is old TEST + VAL,** and its TRAIN is the old TRAIN. Confirmed row for row, so it is excluded too.
- **Existing splits unchanged:** encoded bits, labels and feature lists hash the same before and after this code, for UNSW `random_3way` and `temporal_3way`, CICIDS and CIC-IoT `random_3way` (`docs/ids103/encoding_digests.yaml`).

### Copies

Share of TEST rows whose exact values also occur in TRAIN:

| Dataset | Old split, all | New split, all | Old split, attacks | New split, attacks |
|---|---|---|---|---|
| UNSW-NB15 (audit's rule, IP and port included) | 0.54 % | 0.57 % | 14.1 % | 15.0 % |
| CICIDS2017 | 13.5 % | 13.4 % | 28.7 % | 28.3 % |
| CIC-IoT subsample | 4.0 % | 4.1 % | 4.7 % | 4.8 % |

The old columns reproduce the audit. A model sees only 20 features, and on those the shares are higher:

| Dataset, 20 model features | Old split, all | New split, all | Old split, attacks | New split, attacks |
|---|---|---|---|---|
| UNSW-NB15 | 7.5 % | 7.5 % | 37.7 % | 38.4 % |
| CICIDS2017 | 15.8 % | 15.8 % | 35.3 % | 34.9 % |
| CIC-IoT subsample | 4.0 % | 4.1 % | 4.7 % | 4.8 % |

Share of new TEST rows that have a copy among the **old TEST or VAL** rows:

| Dataset | All rows, all features | Attacks, all features | All rows, 20 features | Attacks, 20 features |
|---|---|---|---|---|
| UNSW-NB15 (IP and port left out) | 0.4 % | 10.3 % | 4.3 % | 32.6 % |
| CICIDS2017 | 8.6 % | 19.1 % | 10.0 % | 22.6 % |
| CIC-IoT subsample | 1.5 % | 1.8 % | 1.5 % | 1.8 % |

**Recommendation:** keep the copies; they are in the public data and every published random split has them. Report the main number on the whole TEST and, beside it, the same number on the TEST rows with no copy in TRAIN, for the WNN, RF and XGBoost. That second score is built, see section 7.

## 3. What leak is left

- **The recipes were developed with these rows in TRAIN.** The searches and the UNSW graft design saw them. The final networks start from zero and never see their own TEST rows, but the recipe has, indirectly.
- **UNSW is not fully fresh** (`docs/ids103/unsw_history.yaml`):
  - 15,985 of the 158,426 new TEST rows (10 %) were TEST rows of the first UNSW `random` split, a 90/10 split used until 09/04/2026.
  - The official UNSW files come from the same capture. Of the 3,287 TCP attack rows in the new TEST, 1,448 (44 %) are connections in the official TEST, where the UNSW temporal choices were made; another 1,763 (54 %) are in the official TRAIN. The other 2,749 attack rows are not TCP and could not be matched.
  - The clean statement is therefore: "no TEST row was a TEST or VAL row of the split the recipe was selected on". It is not "never scored before".
- **CIC-IoT:** the older two-way sweeps on the 46M set drew on the same source rows (audit, section 5). Not counted here.
- **Copies:** see section 2.

## 4. Code that depends on the split name

| Place | What was done |
|---|---|
| Loaders | the three datasets accept the name; the UNSW loader drops IP and port columns for it, as for `random_3way` |
| Feature lists | ranked again on the new TRAIN. UNSW: the same 20 features as the `random_3way` train-only list. CICIDS: 1 differs. CIC-IoT: 2 differ. The legacy lists are refused on this split |
| VAL thresholds (Protocol v2) | decided by the presence of a VAL part, not by the name, so they apply |
| Cached TEST results | the key contains the split name; a test checks that no result crosses splits |
| Connectivity prior cache | keyed on the TRAIN content, so it cannot cross |
| Graft and ensemble sources | already refused when the source flow has another split |
| Leaderboard seeding | refused on this split: those networks were ranked on TEST |
| Seeding from a checkpoint | **not** guarded: never set `seed_checkpoint_id` to an old-split checkpoint |
| `ids_split`, `KNOWN_PARAMS` | no new parameter needed |
| `endswith("_3way")` | one place read the new name as two-way (`scripts/ids95_derive_strata.py`), fixed. A second, `scripts/ids2/top2.py`, only labels an old report and is unchanged |
| RF and XGBoost | `scripts/ids95_seed_baselines.py` reads the same files and lists. Not run |

**`ids_k_folds` below 2 is now refused.** With one fold the search would have scored on TEST. The flow form now starts at 2 (visible after the next dashboard build). No flow in the database used it (3,548 completed flows have 5 folds; 83 older flows do not set it).

## 5. Draft of what is frozen before the final runs

To be agreed and written down before the first final run.

| | UNSW-NB15 | CICIDS2017 | CIC-IoT subsample |
|---|---|---|---|
| Split | `random_3way_paper` | `random_3way_paper` | `random_3way_paper` |
| Recipe | **open**, see below | E (as flows 7747, 7749, 7751) | P or P48, after flows 7777 and 7778 |
| Neuron width | 80 bits | 80 bits | 80 (P) or 48 (P48) |
| Feature list | train-only | train-only | train-only |
| Network reported | GA `best_f1` | GA `best_f1` | GA `best_f1` |
| Threshold | `margin_val_cal`, on VAL | same | same |
| Comparators | RF, XGBoost: raw and 64-bit encoding, same seeds | same | same |
| Hours per seed | 12.6 | 15.2 | 20.2 |

- **Common settings:** BINARY memory, vote rule with share 0.02, up to 250 neurons per class, 64 bits per feature with the `info_gain_mc` cuts, 5 folds, population 50.
- **Reported:** F1, recall, FPR and accuracy, mean and SD over all seeds, no seed dropped; the same on the TEST rows with no copy in TRAIN (section 7).
- **Seeds:** at least 10 per dataset; Luiz plans 100. New seed numbers, not the development ones (20419 to 20430). At about 48 h per seed over the three datasets, 10 seeds take 20 days and 100 seeds take 200 days on one worker.
- **After the first final run nothing changes.** Whatever comes out is reported.

**UNSW recipe, open.** The adopted recipe (E, then the GW graft) uses the legacy feature list. Its graft needs `ct_src_dport_ltm`, `Spkts` and `proto`, which are not in the train-only top 20, so it stops with an error as it is (the older G graft too). Choices:

1. E without the graft, on the train-only list. Simplest, but the graft was one of the clear gains on the old TEST (G over E: +0.21 F1, 10 of 10 runs).
2. Design a new graft on the train-only list, tested on `random_3way` first.
3. Allow the legacy list for UNSW and disclose it. It was ranked on the official TRAIN, which contains connections from the new TEST.

Either of the first two changes the recipe, so it needs development runs on `random_3way` before the freeze.

## 6. Commands

```
export PYTHONPATH=src
python scripts/ids103_build_paper_split.py lacg030175/UNSW-NB15
python scripts/ids103_check_paper_split.py lacg030175/UNSW-NB15 --out docs/ids103/unsw-nb15.yaml
python scripts/ids103_unsw_history.py --out docs/ids103/unsw_history.yaml
python scripts/derive_top20_train_only.py unsw-nb15 random_3way_paper --jobs 3
python scripts/ids95_seed_baselines.py unsw random_3way_paper raw_train_only rf,xgb <seeds> <folder>   # final runs only
```

Upload, only with Luiz's go and while the IDS worker is idle. Without `--upload` it prints and sends nothing:

```
python scripts/ids103_upload_paper_split.py lacg030175/UNSW-NB15 --upload
python scripts/ids103_upload_paper_split.py lacg030175/CICIDS2017 --upload
python scripts/ids103_upload_paper_split.py lacg030175/CIC-IoT-2023-neto-subsample --upload
```

## 7. The no-copy score

The same predictions at the same threshold, scored on only the TEST rows that have no exact copy in TRAIN. Nothing is refitted, and the main score does not change.

**Rule.** A TEST row is a copy when its stored values on the 20 features the model reads, before encoding, equal those of any TRAIN row, whatever the label. One mask per dataset, split and feature list, used for the WNN, RF and XGBoost.

- *Not on all features:* a row that differs only in a column no model reads is still a copy for the model. On UNSW that would leave most copies in (0.7 % of rows found instead of 7.5 %).
- *Not after encoding:* the encoding belongs to the WNN and changes with its cuts, so the models would be scored on different rows. It would also remove most of the benign TEST rows: among the no-copy rows of the trial, 90 % of the UNSW and 87 % of the CICIDS benign rows have the same 64-bit code as some TRAIN row. **So "no copy" means no copy in the data, not that the WNN never saw that code.**
- *Whatever the label:* dropping only the copies with the same label would use the TEST label to choose the rows.
- *Stored precision:* the trees read 32-bit numbers. On CICIDS another 2,309 of 282,788 TEST rows equal a TRAIN row at that precision; on the other two datasets none does. They stay in.

The row hash was checked against an exact join on all three datasets: no difference.

**Rows left**

| Dataset, feature list | Split | Rows left | Benign left | Attack left | Attack share, before and after |
|---|---|---|---|---|---|
| UNSW-NB15, legacy | `random_3way` | 141,128 of 158,426 | 137,068 of 152,390 | 4,060 of 6,036 | 3.81 %, 2.88 % |
| UNSW-NB15, train-only | `random_3way` | 146,479 of 158,426 | 142,718 of 152,390 | 3,761 of 6,036 | 3.81 %, 2.57 % |
| | `random_3way_paper` | 146,592 of 158,426 | 142,873 of 152,390 | 3,719 of 6,036 | 3.81 %, 2.54 % |
| CICIDS2017, train-only | `random_3way` | 238,158 of 282,788 | 202,122 of 227,132 | 36,036 of 55,656 | 19.68 %, 15.13 % |
| | `random_3way_paper` | 238,138 of 282,788 | 201,898 of 227,132 | 36,240 of 55,656 | 19.68 %, 15.22 % |
| CIC-IoT subsample, train-only | `random_3way` | 137,239 of 142,975 | 20,000 of 20,000 | 117,239 of 122,975 | 86.01 %, 85.43 % |
| | `random_3way_paper` | 137,123 of 142,975 | 20,000 of 20,000 | 117,123 of 122,975 | 86.01 %, 85.41 % |

F1 and accuracy move with the attack share, so recall and FPR are always given beside them. CIC-IoT has no benign copy, so its FPR cannot change.

**Trial on TEST of `random_3way`** (development evidence, one seed, 20421; percent; not a ranking of the models)

| Dataset | Model | F1 all | F1 no-copy | Recall all | Recall no-copy | FPR all | FPR no-copy | Acc all | Acc no-copy |
|---|---|---|---|---|---|---|---|---|---|
| UNSW-NB15 | WNN (GW, flow 7669) | 95.61 | 94.62 | 89.38 | 87.88 | 0.23 | 0.25 | 99.37 | 99.41 |
| | RF | 95.82 | 94.70 | 92.10 | 89.90 | 0.32 | 0.31 | 99.39 | 99.41 |
| | XGBoost | 95.60 | 94.35 | 93.51 | 91.13 | 0.43 | 0.40 | 99.34 | 99.35 |
| CICIDS2017 | WNN (E, flow 7747) | 99.70 | 99.64 | 99.30 | 98.97 | 0.06 | 0.04 | 99.81 | 99.81 |
| | RF | 99.86 | 99.87 | 99.90 | 99.91 | 0.08 | 0.06 | 99.91 | 99.93 |
| | XGBoost | 99.73 | 99.68 | 99.46 | 99.20 | 0.08 | 0.05 | 99.83 | 99.84 |
| CIC-IoT subsample | WNN (P, flow 7771) | 93.70 | 93.65 | 97.52 | 97.40 | 7.15 | 7.15 | 96.86 | 96.73 |
| | RF | 95.81 | 95.79 | 98.59 | 98.52 | 5.88 | 5.88 | 97.96 | 97.88 |
| | XGBoost | 94.70 | 94.66 | 98.28 | 98.20 | 7.89 | 7.89 | 97.42 | 97.31 |

UNSW uses the legacy list, as the adopted recipe does; RF and XGBoost read the raw features. All main scores equal the stored ones, count for count.

**How it is computed.** No worker wheel, database or dashboard change.

- `scripts/ids103_no_copy_wnn.py` works on any finished two-cluster flow with a VAL part. It retrains the reported network, predicts TEST at the stored threshold, and refuses the flow unless the whole-TEST result equals the stored one exactly.
- **On the CPU some flows are refused.** CPU and Metal scores can differ in the last digit (accepted, IDS-93), which matters when many rows tie on the threshold. The CIC-IoT P48 flows 7772 and 7775 were refused for this; they need `--gpu`. The final runs should use `--gpu`.
- `scripts/ids95_seed_baselines.py` now writes `no_copy` in every new RF and XGBoost record.
- Masks and per-row WNN predictions: `/Volumes/20260401-WDBlack-SN850X-2TB/wnn/ids_no_copy/`. The trial's RF and XGBoost records are there too. WNN results: `docs/ids103/no_copy_wnn_random_3way.yaml`.
- **Memory and time on the CPU, 3 to 4 threads:** CIC-IoT 6.6 GB and about 2 min, CICIDS 9.9 GB and about 4 min.
- `random_3way_paper` is refused without `--final-runs`. Only its rows were counted; no model was scored on it.

```
nice -n 15 python scripts/ids103_no_copy_wnn.py <flow ids> --out docs/ids103/no_copy_wnn_random_3way.yaml
python scripts/ids103_no_copy_table.py docs/ids103/no_copy_wnn_random_3way.yaml <baseline streams>
```
