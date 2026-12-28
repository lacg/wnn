# IDS-199: the paper split

Luiz, 28/12/2026: "we have 1 3-way to select, and another for the paper". `random_3way` stays the split where recipes are chosen. **`random_3way_paper`** is the second one, for the final numbers only. Same name for UNSW-NB15, CICIDS2017 and the CIC-IoT-2023 subsample (`CIC-IoT-2023-neto-subsample`, the set flow 7778 uses). UNSW temporal has none: its TEST is the official file.

Status: built and checked locally. Nothing uploaded, no flow created, no model scored on the new TEST.

## 1. How it is built

- Same rows as `random_3way`, same part sizes, stratified on the binary label like the old split.
- The new TEST and VAL are drawn only from the old TRAIN rows. All old TEST and VAL rows go to the new TRAIN.
- Seed 199 (the story number), one draw, never redrawn. The new TRAIN is shuffled with the same seed.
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

The counts equal the old split's. Attack types are not stratified (nor were they before), so rare CICIDS types vary: Heartbleed has 1 TEST row, Sql Injection 1, Infiltration 7. Counts per type are in `docs/ids199/*.yaml`.

## 2. Checks

All passed on the three datasets (`docs/ids199/unsw-nb15.yaml`, `cicids2017.yaml`, `ciciot2023_neto_subsample.yaml`).

- **No overlap by row:** TRAIN/TEST, TRAIN/VAL and TEST/VAL share 0 row ids, and together they cover every row once.
- **No old TEST or VAL row in the new TEST or VAL:** 0. All of them are in the new TRAIN (UNSW 316,852; CICIDS 565,576; CIC-IoT 285,951).
- **The files hold the rows the ids name:** every row hash matches. Columns and types are unchanged.
- **The two-way `random` TEST is old TEST + VAL,** and its TRAIN is the old TRAIN. Confirmed row for row, so it is excluded too.
- **Existing splits unchanged:** encoded bits, labels and feature lists hash the same before and after this code, for UNSW `random_3way` and `temporal_3way`, CICIDS and CIC-IoT `random_3way` (`docs/ids199/encoding_digests.yaml`).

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

**Recommendation:** keep the copies; they are in the public data and every published random split has them. Report the main number on the whole TEST and, beside it, the same number on the TEST rows with no copy in TRAIN, for the WNN, RF and XGBoost. That second score needs a small addition to the scorer; it is not built.

## 3. What leak is left

- **The recipes were developed with these rows in TRAIN.** The searches and the UNSW graft design saw them. The final networks start from zero and never see their own TEST rows, but the recipe has, indirectly.
- **UNSW is not fully fresh** (`docs/ids199/unsw_history.yaml`):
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
- **Reported:** F1, FPR and accuracy, mean and SD over all seeds, no seed dropped; also the TEST rows with no copy in TRAIN.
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
python scripts/ids199_build_paper_split.py lacg030175/UNSW-NB15
python scripts/ids199_check_paper_split.py lacg030175/UNSW-NB15 --out docs/ids199/unsw-nb15.yaml
python scripts/ids199_unsw_history.py --out docs/ids199/unsw_history.yaml
python scripts/derive_top20_train_only.py unsw-nb15 random_3way_paper --jobs 3
python scripts/ids95_seed_baselines.py unsw random_3way_paper raw_train_only rf,xgb <seeds> <folder>   # final runs only
```

Upload, only with Luiz's go and while the IDS worker is idle. Without `--upload` it prints and sends nothing:

```
python scripts/ids199_upload_paper_split.py lacg030175/UNSW-NB15 --upload
python scripts/ids199_upload_paper_split.py lacg030175/CICIDS2017 --upload
python scripts/ids199_upload_paper_split.py lacg030175/CIC-IoT-2023-neto-subsample --upload
```
