# IDS-82: duplicate neurons in the E / E500 GA genomes

Read-only investigation, 30/11/2026 (approved by Luiz). No code, DB, flow or worker changes. The offline compute
was TRAIN 5-fold CV only, run with `nice -n 15` and `RAYON_NUM_THREADS=6` beside the live worker (flow 7641).
TEST appears only where it was already stored for E / E500 and the old GAF cohort, and is labelled TEST.

Config under study: unswr (UNSW-NB15 `random_3way`), binary, 80 bits/neuron fixed, `memory_mode=BINARY`,
`ids_write_rule=vote` (`ids_vote_share` 0.02), `neuron_sample_rate=0.25`, Grid Search -> GA Neurons.
E = flows 7591/7592/7593 (seeds 20421-23, max_neurons 250). E500 = flows 7639/7640 (max_neurons 500).

## TL;DR

1. **Duplicates come entirely from the GA.** No grid winner has a single duplicate. The GA best_f1 genomes have
   38-60 % duplicate slots in E and 51-53 % in E500. Every E GA final population holds only 252-318 distinct
   neurons in total, fewer than one genome's 493-499 slots.
2. **The cause is a duplication ratchet in the operators, with no de-dup inside a genome.** Pool-shuffle crossover
   pools both parents' neurons without de-dup. Assortative mating is architecture-only, so a parent can be mated
   with itself (or a near-clone). Mutation never edits an existing neuron. `ga_dedupe_neurons` exists but is off.
3. **What duplicates are worth (TRAIN 5-fold CV, real Rust evaluator).** Removing them without refilling the slots
   costs **-0.32 pp CV F1 and +0.20 pp FPR** against the null re-draw (3/3 seeds). Filling those slots with
   *anything* gives the same result as keeping the copies, within about ±0.015 pp F1: fresh random neurons, 4/80
   mutants, or the same distinct neurons with their copies spread evenly. The count of voters matters. Which
   neurons the GA chose to multiply does not.
4. **Recommendation: no GA de-dup A/B for F1.** The best replacement (mutate-on-duplicate) is +0.014 pp CV F1 over
   the null. That is about 1/7 of E's seed-to-seed TEST spread, so n=3 cannot detect it. The prior dedupe A/B
   (GAF, unswt QUAD, n=5) lost 5/5 on TEST. A pre-registerable arm is below in case Luiz wants the trajectory
   effect measured anyway.

## 1. Measurement: duplicates per cluster

Source: `genomes.connections_json` / `tiers_json` for the `test_summaries.genome_hash` of `best_f1` (final) in the
GA Neurons experiment ("GA") and the Grid experiment ("grid"). Identity = `NeuronKey` (cluster, bits, ordered
connections; `core/neuron_key.rs`). The sorted-set identity gives the same counts, so there are no
permutation-only twins. Script: `/tmp/ids80/measure.py`.

```
arm   flow  stage | slots distinct dup-slots (%)  | per cluster: slots/distinct  copy-count distribution {copies: #neurons}
E     7591  grid  |  500    500      0 ( 0.0%)    | 250/250 250/250
E     7591  GA    |  493    196    297 (60.2%)    | c0 250/98  {1:33 2:23 3:16 4:15 5:5 6:4 7:2}
                  |                               | c1 243/98  {1:23 2:38 3:21 4:6 5:4 6:5 7:1}
E     7592  grid  |  500    500      0 ( 0.0%)    |
E     7592  GA    |  499    308    191 (38.3%)    | c0 250/124 {1:61 2:31 3:18 4:7 5:5 10:2}
                  |                               | c1 249/184 {1:133 2:37 3:14}
E     7593  grid  |  500    500      0 ( 0.0%)    |
E     7593  GA    |  499    245    254 (50.9%)    | c0 250/118 {1:55 2:28 3:14 4:12 5:5 6:4}
                  |                               | c1 249/127 {1:57 2:40 3:18 4:7 5:3 6:1 9:1}
E500  7639  grid  | 1000   1000      0 ( 0.0%)    |
E500  7639  GA    |  975    475    500 (51.3%)    | c0 500/270 {1:152 2:64 3:24 4:15 5:8 6:3 7:2 8:2}
                  |                               | c1 475/205 {1:88 2:47 3:32 4:18 5:7 6:5 7:5 8:2 9:1}
E500  7640  grid  | 1000   1000      0 ( 0.0%)    |
E500  7640  GA    |  997    465    532 (53.4%)    | c0 499/234 {1:106 2:54 3:39 4:19 5:10 6:3 7:1 8:1 9:1}
                  |                               | c1 498/231 {1:98 2:65 3:38 4:12 5:7 6:7 7:1 8:3}
```

Ancestry of the GA best genome's distinct neurons, from the grid `experiment_end` checkpoint's final population.
Script: `/tmp/ids80/ancestry.py`.

```
flow | distinct | from grid winner | from other grid genomes | fresh (mutation-appended) | grid genomes contributing | GA final pop: dup-slot frac mean [min,max] | distinct neurons in WHOLE pop
7591 |   196    |   100 (250 slots)|          84             |        12 (18 slots)      |            4              | 0.618 [0.598, 0.656]                       |  287
7592 |   308    |   159 (279 slots)|         136             |        13 (15 slots)      |            6              | 0.412 [0.383, 0.519]                       |  318
7593 |   245    |   120 (265 slots)|         102             |        23 (26 slots)      |            5              | 0.521 [0.509, 0.591]                       |  252
7639 |   475    |   110 (226 slots)|         342             |        23 (25 slots)      |            6              | 0.540 [0.508, 0.602]                       |  660
7640 |   465    |    51 (106 slots)|         406             |         8 (12 slots)      |            8              | 0.544 [0.530, 0.606]                       |  495
```

Reading: E500's GA best has about the same number of DISTINCT neurons (465-475) as E has SLOTS (493-499). Doubling
`max_neurons` mostly doubled the copies. This matches IDS-26 (10/10/2026, QUAD era), which found 67-78 % duplicates
across datasets. The phenomenon is not specific to BINARY/vote.

Side finding: connections are drawn WITH replacement (`push_random_neuron`). An 80-bit neuron therefore observes
77.1-77.3 distinct inputs on average (min 72), and about 2.7 address bits per neuron are wasted repeats. This is
harmless for correctness and only a small capacity loss. It is noted here, not proposed as a lever.

## 2. Mechanism (code)

All files are under `src/wnn/ram/strategies/accelerator/`.

**Which operators create duplicates.** Everything below is in `search_offspring`, `core/neighbor_search.rs:2090+`.

- **Pool-shuffle neuron crossover** (`crossover_ps_neurons`, ~l.1240): it pools p1's and p2's neurons for each
  cluster, shuffles them, and the child takes N. The only de-dup is behind `xo.dedupe` (`ga_dedupe_neurons`,
  default false, not set in E/E500). Once the parents share neurons, which happens after a few generations in
  one lineage, the child can draw both copies. E uses it on `pool_shuffle_ratio`=0.8 of the non-cluster
  crossovers (`cluster_crossover_ratio`=0.5).
- **Self-mating.** `assortative_tournament_select` (`assortative_mating_ratio`=0.85) picks the candidate with the
  smallest `genome_distance`. That distance uses neuron count and mean bits only. At fixed 80 b it is just
  |n1-n2|/max, and p1 itself (distance 0) is eligible. When p2 = p1 (or a near-clone), the pool holds 2 copies of
  every neuron. A child of N drawn from 2N then has about 1/4 of its distinct neurons doubled and loses about 1/4
  of them, in a single step.
- **Uniform crossover** (`crossover2_neurons`, ~l.1640) is positional. It duplicates whenever the same neuron sits
  at different positions in the two parents, which pool-shuffle makes common.
- **Cluster crossover** swaps whole clusters. It creates no new duplicates but propagates them.
- **Neurons mutation** (`mutate_neurons_phase`, l.417-485) adds or removes ±3 % of the count, always at the
  cluster tail. It copies kept neurons verbatim and never edits an existing neuron's connections. The only new
  features are randomly connected appended neurons, and only 8-23 of them survive in the final best genomes.
- `crossover_bits=blend_cluster` is a no-op at fixed 80 b: `keep_subset` returns the neuron unchanged when
  w == len (`core/crossover_bits.rs`).

**De-dup anywhere?** Only at the WHOLE-GENOME level: the `known_fps` fingerprint set in `search_offspring` and the
elite fingerprint de-dup. Inside a genome there is none unless `ga_dedupe_neurons=true`. That flag is the existing
IDS-26 P1 path (`dedupe_fill`, `NeuronXo`, flow params `ga_dedupe_neurons` / `ga_dedupe_fill` in `KNOWN_PARAMS`,
`worker.py:1627`). The result is a ratchet. Crossover can only keep or lower the distinct count. Only tail-append
mutation raises it.

**Are duplicates selected FOR?** Under BINARY each neuron reads TRUE->1, else 0 (`core/cell_mode.rs`), and the
cluster score averages its neurons, so k copies = k votes. At rate 0.25 the copies are NOT clones.
`neuron_sample_key.rs` keys the row mask on identity + occurrence ordinal, so each copy is a bagged replica of the
same address function trained on a different 25 % of rows. Section 3 answers the question in two parts:

- Copies ARE selected for as voters. Removing them costs 0.3-0.45 pp CV F1.
- The "cheap way to up-weight a good neuron" hypothesis is NOT supported. Spreading the same distinct neurons'
  copies evenly (`d_uniform_copies`) scores the same as the GA's own allocation (-0.002 pp vs null). Replacing the
  copies with brand-new random neurons also scores the same.

So the operators are duplication-biased, and selection is close to neutral between "a copy" and "a new neuron".
Duplicates accumulate by drift under a ratchet, not because they carry a learned weighting.

## 3. What duplicates are worth: TRAIN 5-fold CV

**Harness** (`/tmp/ids80/cv_dups.py`): the worker's own construction path is
`IdsEvaluatorSettings.from_params(flow)` -> `IdsEvaluatorFactory.load` -> VAL moved into the report slot (TEST
never reaches Rust; `val_as_report` from `scripts/ids57_abi_equivalence.py`) -> `factory._optimizer` ->
`IDSEvaluator.evaluate_batch` (5-fold CV mean, `kfold_per_gen` 5, `rng_seed` 0). Each flow is scored on its own
seed's encoding and folds. E500 shares the dataset with the same-seed E flow, and the seed equality is asserted.
Python only edits connection lists. Installed worker wheel: ABI 31.

**Validation.** The as-is 7591 genome reproduces the GA's stored `population_metrics[1]` of checkpoint 8426
**bit-exactly** (F1 0.9567826934576775, CE 0.3261218776171115). The run that produced it was ABI 29.

**Variants** (per E best_f1 genome; reps = independent RNG draws):

- `a_asis`: the genome as stored.
- `n_permcopies` (NULL, 4 reps): each extra copy's connection ORDER is shuffled. This keeps the same address
  partition and the same multiplicity, but gives a new identity and so a fresh 25 % row draw. It is
  distributionally the same genome. Its gap to `a_asis` measures how much of the as-is score is selection on the
  particular sample draw (winner's curse). **All comparisons below are against this null.**
- `b_dedup`: one copy of each neuron, so fewer slots.
- `c1_refill_random` (4 reps): extra copies are replaced by fresh random 80 b neurons (same count).
- `c2_refill_mut4` (4 reps): extra copies are replaced by the duplicated neuron with 4/80 connections re-drawn.
- `d_uniform_copies` (4 reps): the same distinct neurons and the same per-cluster count, with copies spread
  evenly (round-robin).
- `g_grid_winner`: the seed's grid best_f1 genome (500 distinct).

Per-seed results (CV F1 / FPR / acc in %, CE raw; ± = SD over reps). Source: `/tmp/ids80/cv_results.jsonl`.

```
flow  variant            n | slots distinct |        F1      dF1 vs as-is |    FPR           dFPR    |   acc    |   CE
7591  a_asis             1 |  493   196     | 95.678           +0.000     | 0.2569          +0.0000  | 99.3768  | 0.32612
7591  n_permcopies NULL  4 |  493   (196)   | 95.585±0.007     -0.093     | 0.2630±0.0023   +0.0061  | 99.3636  | 0.32612
7591  c1_refill_random   4 |  493   493     | 95.589±0.021     -0.089     | 0.3047±0.0132   +0.0478  | 99.3580  | 0.32718
7591  c2_refill_mut4     4 |  493   493     | 95.604±0.009     -0.074     | 0.2585±0.0032   +0.0016  | 99.3667  | 0.32619
7591  d_uniform_copies   4 |  493   196     | 95.596±0.021     -0.082     | 0.2467±0.0055   -0.0102  | 99.3673  | 0.32636
7591  b_dedup            1 |  196   196     | 95.224           -0.454     | 0.4604          +0.2035  | 99.2849  | 0.32638
7591  g_grid_winner      1 |  500   500     | 95.302           -0.376     | 0.5241          +0.2672  | 99.2859  | 0.32721
7592  a_asis             1 |  499   308     | 95.677           +0.000     | 0.2561          +0.0000  | 99.3768  | 0.32652
7592  n_permcopies NULL  4 |  499   (308)   | 95.624±0.006     -0.053     | 0.2610±0.0019   +0.0049  | 99.3689  | 0.32650
7592  c1_refill_random   4 |  499   499     | 95.634±0.019     -0.043     | 0.2923±0.0091   +0.0362  | 99.3658  | 0.32692
7592  c2_refill_mut4     4 |  499   499     | 95.640±0.024     -0.037     | 0.2641±0.0031   +0.0080  | 99.3707  | 0.32653
7592  d_uniform_copies   4 |  499   308     | 95.618±0.013     -0.059     | 0.2815±0.0025   +0.0254  | 99.3652  | 0.32663
7592  b_dedup            1 |  308   308     | 95.335           -0.342     | 0.4423          +0.1862  | 99.3029  | 0.32664
7592  g_grid_winner      1 |  500   500     | 95.358           -0.319     | 0.4808          +0.2247  | 99.3003  | 0.32715
7593  a_asis             1 |  499   245     | 95.682           +0.000     | 0.2562          +0.0000  | 99.3775  | 0.32674
7593  n_permcopies NULL  4 |  499   (245)   | 95.607±0.010     -0.075     | 0.2631±0.0009   +0.0070  | 99.3665  | 0.32672
7593  c1_refill_random   4 |  499   499     | 95.612±0.029     -0.071     | 0.3226±0.0139   +0.0664  | 99.3584  | 0.32734
7593  c2_refill_mut4     4 |  499   499     | 95.614±0.003     -0.068     | 0.2649±0.0025   +0.0088  | 99.3671  | 0.32680
7593  d_uniform_copies   4 |  499   245     | 95.598±0.004     -0.084     | 0.2981±0.0021   +0.0420  | 99.3602  | 0.32696
7593  b_dedup            1 |  245   245     | 95.288           -0.394     | 0.4905          +0.2343  | 99.2891  | 0.32696
7593  g_grid_winner      1 |  500   500     | 95.309           -0.373     | 0.4782          +0.2220  | 99.2938  | 0.32746
```

**Against the null, mean over the 3 E seeds** (per-seed values in brackets):

```
variant            dF1 pp                          dFPR pp
c1_refill_random   +0.006 [+0.004 +0.010 +0.004]   +0.044 [+0.042 +0.031 +0.059]
c2_refill_mut4     +0.014 [+0.019 +0.017 +0.007]   +0.000 [-0.005 +0.003 +0.002]
d_uniform_copies   -0.002 [+0.011 -0.006 -0.009]   +0.013 [-0.016 +0.021 +0.035]
b_dedup            -0.323 [-0.361 -0.289 -0.319]   +0.202 [+0.197 +0.181 +0.227]
```

Noise: the SD over reps is 0.006-0.010 pp F1 for the null and 0.003-0.029 for the refills. The as-is -> null gap is
-0.074 pp F1 on average (-0.093 / -0.053 / -0.075). That is the selection-on-sample-draw bias every GA winner
carries, and it is why the as-is genome cannot serve as the comparator.

**(d) E500 de-duplicated vs E** (same-seed pairs 7639↔7591, 7640↔7592; CV):

```
7639 a_asis 975/475   95.706  FPR 0.2801 | b_dedup 475/475  95.397  FPR 0.3940 | c1_refill_random(2) 975  95.665  FPR 0.3390
7640 a_asis 997/465   95.759  FPR 0.2618 | b_dedup 465/465  95.442  FPR 0.3507 | c1_refill_random(2) 997  95.647  FPR 0.2859
E same seed as-is:    7591 95.678 / 7592 95.677
```

E500 de-duplicated is **not** equal to E. It is 0.24-0.28 pp CV F1 worse and has higher FPR, even though it has
about as many distinct neurons as E has slots. E500 as-is beats E as-is by only +0.03 / +0.08 CV F1. This matches
TEST, where doubling bought about nothing.

**Follow-up: the same genomes at `neuron_sample_rate=1.0`** (CV; the genomes were not selected at 1.0, so this is
a probe only; `/tmp/ids80/cv_rate_results.jsonl`):

```
flow | a_asis F1/FPR    | b_dedup F1/FPR   | c1_refill_random F1/FPR | grid F1/FPR
7591 | 95.182 / 0.225   | 94.509 / 0.690   | 95.362 / 0.258          | 94.656 / 0.704
7592 | 95.286 / 0.216   | 94.614 / 0.646   | 95.421 / 0.248          | 94.665 / 0.676
7593 | 95.260 / 0.224   | 94.572 / 0.703   | 95.352 / 0.280          | 94.638 / 0.679
```

At rate 1.0 every genome is about 0.4-0.7 pp CV F1 worse than at 0.25. The 25 % row sampling is acting as a
regularizer (bagging), not as a coverage loss. At 1.0 the copies become exact clones (pure weight), and replacing
them with new neurons then helps (+0.09 to +0.18 F1). At 0.25 a copy is already about as "new" as a random neuron.

### Interpretation

- The usable signal is the **number of roughly independent voters per cluster**. At rate 0.25 a duplicate counts as
  roughly independent (a bagged replica). That is why copies, mutants, random neurons and evenly spread copies all
  tie, while dropping slots hurts.
- Distinct-count alone is not the story. E500-dedup (475 distinct, one vote each) loses to E-as-is (196-308
  distinct over about 495 votes). Its clusters are also unbalanced (270/205 on 7639). I did not isolate this
  further; it is open.
- The GA lift over the grid winner is +0.32 to +0.38 pp CV F1 as-is. About 0.07 pp of that is the
  sample-draw selection bias that the null measures.

## 4. Recommendation

**Do not spend an A/B on GA-side neuron de-dup for F1/FPR.** The reasons:

- Expected effect from section 3 at the genome level: de-dup-with-fresh-fill (the existing
  `ga_dedupe_neurons=true, ga_dedupe_fill=true`) ≈ `c1` = +0.006 pp CV F1 and **+0.044 pp FPR** (worse).
  Mutate-on-duplicate ≈ `c2` = +0.014 pp F1, FPR ±0. A diversity term would act through the same slots, and the
  slot contents do not matter.
- Detectability: E's TEST best_f1 · margin_val_cal F1 is 95.37 / 95.47 / 95.26 (**TEST**, stored rows,
  SD ≈ 0.10 pp). A +0.014 pp effect needs about 100+ paired seeds, so n=3 cannot see it.
- Prior evidence of a trajectory cost: GAF (unswt, QUAD, n=5; **TEST** val_cal, stored rows) gave CTRL F1 89.70 /
  FPR 8.60, DEDUP 89.01 / 8.72, and DEDUPNF 89.00 / 9.12. DEDUP was lower on 5/5 seeds. It is a different dataset
  and cell mode, but it points the wrong way.
- No footprint payoff either. De-dup without fill shrinks the genome but costs about 0.3 pp F1. With fill, the
  cells stay the same, because at rate 0.25 copies are not collapsible clones.

**If Luiz still wants the trajectory question answered** (does a duplicate-free GA search find different or better
lineages?), the cleanest arm needs zero code and no wheel swap:

- **Arm "E-DDF"**: flows 7591/7592/7593 params verbatim + `ga_dedupe_neurons=true` (`ga_dedupe_fill` default true),
  seeds r20421-23. These are existing `KNOWN_PARAMS`; they reach Rust via `worker.py:1627` ->
  `NeuronXo::from_config` -> `crossover_ps_neurons` / `crossover2` + `dedupe_fill`.
- Primary: TEST best_f1 · margin_val_cal F1, paired vs E per seed (fixed in prereg). Secondary: FPR, distinct
  fraction (expect ≈1.0), cells.
- Pre-registered expectation: Δ F1 ∈ [-0.15, +0.05], i.e. "no gain", with a non-inferiority reading only.
- A mutate-on-duplicate variant would need Rust: a new mode in `dedupe_fill` (`core/neighbor_search.rs`) that
  refills from a mutated copy instead of `fill_fresh`, a new flow param, a worker ABI bump and a swap at idle. Its
  CV edge (+0.014 pp) does not justify that.

**What the data points at instead** (not proposed as an arm here): the lever is voters and bagging, not
distinctness. `neuron_sample_rate` (below 0.25?) and the vote/threshold rule are where per-slot value comes from,
and IDS-26 P3 (similarity-aware survival) is the only diversity lever that changes which lineages survive. Both
are separate stories.

## Files

- Scripts (scratch, not committed): `/tmp/ids80/measure.py`, `/tmp/ids80/ancestry.py`, `/tmp/ids80/cv_dups.py`,
  `/tmp/ids80/cv_rate.py`, `/tmp/ids80/test_rows.py`. Raw results: `/tmp/ids80/cv_results.jsonl`,
  `/tmp/ids80/cv_rate_results.jsonl`.
- Code: `core/neighbor_search.rs` (`search_offspring`, `crossover_ps_neurons`, `crossover2_neurons`,
  `assortative_tournament_select`, `genome_distance`, `mutate_neurons_phase`, `dedupe_fill`),
  `core/crossover_bits.rs`, `core/neuron_key.rs`, `neuron_sample_key.rs`, `core/cell_mode.rs`.
- Prior: `docs/ids_ga_plateau_ids26.md` (IDS-26 duplicate finding + P1 proposal); GAF flows 6860-6944.
