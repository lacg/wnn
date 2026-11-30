# IDS-83 affected-flows audit (30/11/2026)

This is a read-only audit. The DB was opened `mode=ro`. No flows were queued and no code was changed.
Scripts are in the session scratchpad (`/tmp/ids83/scan.py`, `global3.py`).

## Scope of the bug, as verified in code

- The cluster's group width is `per_cluster_max_bits` (`adaptive/groups.rs:107`).
- `build_config_groups` keys on (neurons, cluster bits).
- `reorganize_connections_for_gpu` prefix-pads each neuron to `group.bits`.

So the defect needs **one cluster that holds two widths, the widest above 64 bits**. A genome whose clusters each have
one width is clean, even if the widths differ between clusters (for example 80b attack cluster + 96b benign cluster).

**Window.** The ABI-12 worker was deployed 30/08/2026 02:27 UTC (memory `project_bits_above_64_or_fold`). The window
runs from then to the ABI-32 deploy.

**Scan.** Every `test_summaries` row written in the window, in every flow with `max_bits > 64` (197 flows), was checked.
Each row's genome was resolved from `genomes` (dict form, or list form grouped by `tier` = cluster). Where `genomes`
lacked the hash, it was resolved from the `experiment_end` checkpoint, using the `_compute_genome_hash` recipe.

## Q1: Per flow, was the reported genome affected?

Reporting cell = GA `best_f1`, test_point `final`. These are binary flows, so the mode is `val_cal`; IDS-47 ciciot uses
`margin_val_cal`. All numbers are on the held-out TEST partition.

```
flow  name                                   reported (GA best_f1) genome          affected-REPORTED | other final rows affected | search exposure
----  -------------------------------------  ------------------------------------  -----------------+---------------------------+----------------
4760  SP-ciciot-ablqsr-96bWc r24530          1 cluster {32:26, 64:58, 80:84}       NO (*)           | none                      | pre-window (*)
6054  SP-cicids-abl2big-96bWa r38183-w64fix  1 cluster {32:68, 64:39, 80:56}       YES              | all 5 GA types            | 512/550 GA genomes
6055  SP-cicids-abl2big-96bWa r41738-w64fix  1 cluster {48:35, 64:160, 96:38}      YES              | all 5 GA types            | 617/656
6059  SP-cicids-abl2big-96bWa r80829-w64fix  1 cluster {48:12, 64:109, 96:24}      YES              | all 5 GA types            | 478/521
6061  SP-cicids-abl2big-96bWa r92950-w64fix  1 cluster {80:13, 100:95}             YES              | all 5 GA types            | 331/355
7221  IDS47-ciciot BINARY xo_inherit r20419  [172x80b] [219x96b]                   NO               | none                      | 0
7223  IDS47-ciciot BINARY xo_bl_clus r20419  [195x69b] [227x82b]                   NO               | none                      | 0
7230  IDS47-ciciot BINARY xo_inherit r20420  per-cluster [96] [100]                NO               | none                      | 0
7232  IDS47-ciciot BINARY xo_bl_clus r20420  per-cluster [84] [95]                 NO               | none                      | 0
7242  IDS47-ciciot BINARY xo_inherit r20421  per-cluster [80] [96]                 NO               | none                      | 0
7244  IDS47-ciciot BINARY xo_bl_clus r20421  per-cluster [77] [91]                 NO               | none                      | 0
```

(*) **4760** was written 04/08/2026, before ABI 12. That is the OR-fold era, not IDS-83: the old pad-invariant
masked shift trained and scored with the same address. Its only in-window rows are a 10/10 ABI-14 re-score of the grid
`best_ce`/`best_fitness` genome, which is uniform 32b and therefore clean. The `-w64fix` rerun 6080 has no affected rows.

**IDS-47 ciciot (all 6 flows) are false positives of the genome-level check** in `mixed_width_exposure.json`. That
check pooled the widths of the two clusters. Every cluster is uniform, in the reported genomes and in every stored GA
genome. The sibling `xo_blend_neuron` flows 7222 and 7231 each have 1 stored mixed genome, never a reported one.

### Flows NOT in the list of 11 that also have affected rows

None of these is an affected `best_f1` cell.

```
flow       arm                              reported best_f1 genome      affected final rows (non-reporting)      search exposure
6052-6060  SP-cicids-abl2big-w64fix (6 seeds) clean (48b / 100b / 48+64b)  best_ce / best_fitness / best_fpr (1-2)  98-426 per flow
6062-6066  SP-unswr-abl2big-w64fix (5)       clean (16b, 32b, 4+16b)      best_ce, best_fitness or best_fpr (1-2)  238-382
6067-6071  SP-unswt-abl2big-w64fix (5)       clean (16b, 4b, 4+16b)       best_ce, best_fitness, best_fpr (0-3)    107-343
```

The unswt `best_f1` genomes are not in `genomes`. They were resolved from the checkpoints.

**Summary.** Affected-reported = exactly **6054, 6055, 6059, 6061**: 4 of the 10 seeds of the cicids-2big `-w64fix`
rerun arm. Affected-during-search only = all 20 abl2big `-w64fix` reruns (cicids, unswr, unswt). IDS-47 ciciot is
clean, and so is 4760 (pre-window).

**Caveat.** "Search exposure" counts only the genomes the worker persisted to `genomes`, not every offspring
evaluated. It is a floor.

## The tell in the DB (mechanism confirmed on the reported rows)

These are single-cluster BINARY flows. Narrow neurons read the miss cell, FALSE = 0, so
score_bug = (n_wide/N) x score_wide-only.

- **Every calibrated mode** (val_cal, train_cal, platt, beta, empirical*) is a monotone transform of the wide-only
  score. It reports the F1 of the **wide-neuron sub-model alone**. For 6055 that is 38 of 233 neurons; for 6059, 24 of
  145.
- **fixed_05** is capped at n_wide/N. When that is below 0.5, nothing can fire. 6054 (34% wide), 6055 (16%) and 6059
  (17%) all show `fixed_05` F1 44.543 / FPR 0.000, the all-benign detector. 6061 (88% wide) does not. The clean seeds
  read 91.3-97.8 / 1.8-7.6.

```
GA best_f1, val_cal, TEST     F1      FPR    Acc   | fixed_05 F1 / FPR
6054 (affected)             99.122  0.611  99.440 | 44.543 / 0.000
6055 (affected)             99.049  0.664  99.393 | 44.543 / 0.000
6059 (affected)             98.993  0.713  99.357 | 44.543 / 0.000
6061 (affected)             99.095  0.630  99.423 | 96.994 / 2.433
clean 6 (6052/53/56/57/58/60)  99.061 99.115 99.080 99.086 99.114 99.038
```

Within the rerun arm, the val_cal F1 means are 99.065 for the 4 affected seeds and 99.082 for the 6 clean ones. At
n = 4 vs 6 these are **indistinguishable**.

## Q2: Which numbers, decisions and claims rest on the affected rows?

**None found.**

- **`docs/ids_results.md`.** The cell-type ablation tables (Sections 2-4 and 6) use the ORIGINAL abl2big flows,
  4612-4648. Seeds are parsed from `-r(\d+)$`, which by line 5390 excludes `-w64fix`. Check: the cicids originals give
  val_cal F1 99.132±0.015 (n=10), matching the 99.13±0.01/0.02 cells. The reruns give 99.075±0.041.
  - Those original cells are pre-window, so they are free of IDS-83. They do carry the **OR-fold** caveat: every
    cicids-2big original had a winner above 64 bits.
  - The only `-w64fix` rows the doc uses are the 4 ciciot `bin` substitutes in IDS-16 (6075/6078/6081/6084). Those are
    clean.
- **Paper** (`paper/main.tex`, `paper/sp2027/main.tex`, `docs/paper_*.md`): no mention of 2big or of the cell-type
  ablation.
- **IDS-44 (`ga_crossover_bits`, flows 7082-7105) and IDS-45 (`max_neurons_total`, 7208-7213):** `max_bits = 34`.
  They are outside the bug's domain and bit-identical under the fix. **Not at risk.**
- **IDS-47 ciciot trim / "ciciot = BINARY blend_cluster" (07/11).** It rests on 7221-7244 plus QUAD 7241/7344/7347.
  All of these are clean, both reported and during search. **Not at risk.**
- **Memory.**
  - `project_qsr_decode_tunable_score`: "abl2big vs abl2s +0.002pp" is from the July originals, so it is OR-fold
    caveated, not IDS-83.
  - `project_bits_above_64_or_fold` only queued the reruns.
  - `project_qsr_legacy_trainer_confound` uses the clean ciciot `-w64fix` clones.
  - No memory claim reads the abl2big rerun numbers.
- **`docs/ids_unswr_gap_e_vs_rf.md` section 5** carries the "48 of 616" exposure count. That count is genome-level:
  it includes cross-cluster mixing and pre-window flows, so it overstates the exposure. The true in-window
  affected-reported count is **4**.

## Q3: Direction of the bias

**It is not conservative. It can go either way.**

- **A reported, calibrated number = the wide sub-model's F1, not the genome's.** The fix adds the narrow neurons'
  votes. In the correct scorer, a mixture can land below its best part: 32+48 gives 94.766 against 94.960 for the 48b
  part alone (`ids_unswr_gap_e_vs_rf.md` §5). It can also land above both parts: 48+64 gives 95.381.
  - On top of that, the genome was **selected on the bugged metric**: the GA k-fold fitness used the same scorer. So
    the true score of the reported genome is expected to regress, not to rise.
- **fixed_05 (and any fixed-threshold mode) is biased low.** In 3 of the 4 it is degenerate. Its Pareto rows are
  unusable for those seeds.
- **Search steering.** The bug hid narrow neurons from fitness, which acted like a penalty on within-cluster mixing.
  - It touched only arms that **can** produce wide mixed clusters, so within IDS-83's domain it is **one-sided**. In the
    cell-type ablation, only 2big has `max_bits = 100`; 2s/3s/pln/qsr at cicids/unswr/unswt are capped at 34.
  - **So yes: the bug penalised exactly the 2big arm.** Any post-ABI-12 "2big vs 2s" (bits-ceiling) contrast on the
    reruns is confounded in an unknown direction.
  - The ga_crossover_bits A/B (IDS-44) is **not** confounded: it is 34b. IDS-47's crossover arms saw zero affected
    genomes either way.

## Q4: Recommendation

**No rerun is needed for any banked decision to stand.** No closed decision, doc table or paper claim reads an
affected row.

Minimal actions, in order. None is queued.

1. **Annotate.**
   - Tag 6054/6055/6059/6061 (all GA final rows), and the `best_ce`/`best_fitness`/`best_fpr` rows listed above, as
     IDS-83-affected wherever the `-w64fix` reruns are ever tabulated.
   - Correct the "48 of 616" exposure line in `ids_unswr_gap_e_vs_rf.md` §5 to "4 reported cells in window".
2. **If the 2big arm is ever cited from the reruns** (for example to replace the OR-fold-caveated originals), there are
   two options:
   - **Cheapest:** re-score the stored genomes on ABI 32 with no search, the 10/10 `revalidate_genome` pattern. Use the
     4 affected `best_f1` genomes, plus the ~18 affected other-type rows across 6052-6071. This fixes the number but
     not the search steering.
   - **Clean:** rerun all **10 cicids-2big seeds** on ABI 32. Not just the 4: the 6 "clean" seeds were also searched
     under the bug, with 34-87% of persisted GA genomes affected. The cost is about 4-5 h/run (6054-6061 took 3.8-5.4 h), roughly 45 h. Add the 5 unswr
     and 5 unswt seeds only if those columns are cited.
   - Treat any 2big-vs-2s ordering as **provisional** until then.
3. **IDS-47 ciciot, IDS-44, IDS-45 and 4760: nothing to do** as far as IDS-83 goes.
