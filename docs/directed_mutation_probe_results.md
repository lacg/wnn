# Directed mutation: operator-level probe results (30/11/2026)

Spec: `docs/directed_mutation_design.md` §9.2 and §10, "smallest first version". Luiz approved D1 and chose D7 = probe first.
Branch: `directed-mutation-probe`, built on `ids-mixed-width-fix` (worker ABI 32). Not merged and not deployed.
Raw data: `logs/ids/directed_probe/` (`children.jsonl`, `probe.jsonl`, `summary.txt`; harness `probe.py`, `summarize.py`).

## Verdict

**The gate FAILS: 1/3 genomes. On the unseen TRAIN slice, a directed NEURONS-replace move does no better than a random
one.**

- **Directed vs random, judge win rate:** directed 48/96 children beat their parent on the judge fold, random 47/96.
  Per genome, directed won 10/32, 18/32 and 20/32; random won 10/32, 19/32 and 18/32. The gate needs directed > random
  on 3/3 genomes. It held only on 7593.
- **Directed vs random, effect size on the judge fold:** paired on the same victim, directed was better 52 times and
  worse 39 times. The mean difference is +0.0006 ± 0.0095 pp macro-F1 (sign test p = 0.21). That is about one judge
  row in 211K.
- **Anchors (D3):** they add nothing measurable. The no-anchor arm won 43/96. Directed vs no-anchor, paired: 46 better,
  42 worse, p = 0.75.
- **CV optimism (D4):** it is real, and most of it comes from the CREDIT-RANKED VICTIM, not from the bit proposal.
  - Every arm "wins" on the 5-fold TRAIN CV more often than on the judge fold: CV wins 59, 57 and 58 of 96, against
    judge wins 48, 47 and 43 of 96.
  - The random arm shows the same CV-only gain. So the optimism comes from choosing the victim with a signal fold that
    is also one of the CV folds.
  - Directed's extra CV gain over random (+0.0009 pp F1, +0.19e-4 fitness) shrinks to +0.0006 pp on the judge fold. It
    is not significant in either place.
  - The design's CV/judge ratio cannot be used here. The pooled judge Δ is about 0 (directed +0.0000 pp), so the ratio
    is 145 pooled and swings in sign per genome. Read it as: **CV gain > 0, judge gain ≈ 0. A GA would select on
    optimism.**

Per §10 ("if the probe gate fails, stop there"), the recommendation is **not** to start step 4 (GA wiring) for this rule
as it stands. See "What this does and does not rule out" below before closing the lever.

## Setup

| item | value |
|---|---|
| genomes | E GA winners: flows 7591, 7592 and 7593, the GA-neurons `best_f1` genome from `test_summaries` |
| genome shape | 2 clusters, 493 neurons, 80 bits each (uniform width) |
| recipe | each flow's own params: BINARY, vote, θ .02, neuron_sample_rate .25, desirability fitness |
| split | `ids_num_parts = 6` over the 80 % TRAIN rows only (1,267,407 rows; about 211K per fold) |
| Rust cache contents | TRAIN only. The eval slot holds a copy of TRAIN and the VAL slot is empty, so VAL and TEST never reach Rust. |
| world | folds 0–4 = the K = 5 CV world. Each CV fold is trained on the other 4 world folds. |
| judge | fold 5. Children are trained on folds 0–4 and scored on fold 5. The judge is never seen by the signal, the credit, the proposal or the fitness. |
| error signal | out-of-fold on world fold `idx % 5` (7591 → 0, 7592 → 1, 7593 → 2), trained on the other 4 world folds; 32,768-row seeded subsample; decision set = 249–265 rows (misclassified, or within one neuron vote of the argmax) |
| victims | the 32 lowest-credit neurons, each moved to its last copy |
| moves | one NEURONS-replace child per victim per arm, at the cluster's mode width (80). The arms share draw coordinates on the same victim. |
| arms | directed ε .1 with 2 anchors; random ε 1 (the uniform draw exactly); no-anchor ε .1 with 0 anchors |
| decision | the GA's own rule, argmax (attack iff margin ≥ 0), for both CV and judge F1 |
| E_j fallbacks | 0 of 96 directed moves fell back to uniform |
| runtime | about 30 min per genome (97 genomes × 5 CV trainings + 97 judge trainings) |

## Parents

```
flow | CV F1   | CV FPR | fitness | judge F1 | judge FPR | judge AUC
7591 | 95.527  | 0.280  | 1.0349  | 95.639   | 0.265     | 99.916
7592 | 95.566  | 0.269  | 1.0349  | 95.521   | 0.265     | 99.911
7593 | 95.550  | 0.274  | 1.0361  | 95.735   | 0.256     | 99.919
```

## Probe table

The deltas are child minus parent, in pp, mean ± SD over the 32 children per genome.
- "judge wins" counts judge ΔF1 > 0.
- "Rec@FPR" is attack recall at the parent's judge FPR.
- The fitness gain is (parent − child) desirability, scaled ×1e-4; higher = better.
- "CV/judge" is the D4 optimism ratio (mean CV ΔF1 / mean judge ΔF1).

```
arm (genome)          | judge wins | judge dF1 (pp)     | judge dFPR (pp)    | judge dAUC (pp)    | judge dRec@FPR(pp) | CV wins | CV dF1 (pp)        | CV dFit gain x1e-4 | CV/judge
-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
directed (pooled)     |  48/96  |   +0.0000 ± 0.0115 |   +0.0005 ± 0.0018 |   +0.0000 ± 0.0001 |   -0.0009 ± 0.0452 |  59/96  |   +0.0021 ± 0.0060 |   +0.3417 ± 1.1598 |   145.38
  directed 7591       |  10/32  |   -0.0041 ± 0.0128 |   +0.0010 ± 0.0020 |   +0.0000 ± 0.0001 |   -0.0054 ± 0.0591 |  23/32  |   +0.0038 ± 0.0064 |   +0.4231 ± 1.2309 |    -0.93
  directed 7592       |  18/32  |   +0.0028 ± 0.0089 |   +0.0003 ± 0.0015 |   +0.0000 ± 0.0001 |   +0.0031 ± 0.0301 |  22/32  |   +0.0022 ± 0.0055 |   +0.4028 ± 1.0421 |     0.79
  directed 7593       |  20/32  |   +0.0013 ± 0.0116 |   +0.0001 ± 0.0017 |   +0.0000 ± 0.0001 |   -0.0004 ± 0.0426 |  14/32  |   +0.0002 ± 0.0056 |   +0.1991 ± 1.2205 |     0.19
-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
random (pooled)       |  47/96  |   -0.0006 ± 0.0104 |   +0.0002 ± 0.0013 |   +0.0000 ± 0.0001 |   -0.0009 ± 0.0415 |  57/96  |   +0.0012 ± 0.0049 |   +0.1551 ± 0.9883 |    -2.09
  random 7591         |  10/32  |   -0.0056 ± 0.0100 |   +0.0003 ± 0.0014 |   -0.0000 ± 0.0001 |   -0.0148 ± 0.0473 |  20/32  |   +0.0022 ± 0.0056 |   +0.2047 ± 1.1275 |    -0.39
  random 7592         |  19/32  |   +0.0037 ± 0.0094 |   +0.0001 ± 0.0012 |   +0.0000 ± 0.0001 |   +0.0101 ± 0.0307 |  19/32  |   +0.0017 ± 0.0044 |   +0.2213 ± 0.9074 |     0.45
  random 7593         |  18/32  |   +0.0001 ± 0.0098 |   +0.0001 ± 0.0013 |   -0.0000 ± 0.0001 |   +0.0019 ± 0.0420 |  18/32  |   -0.0001 ± 0.0045 |   +0.0394 ± 0.9370 |    -1.22
-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
noanchor (pooled)     |  43/96  |   -0.0003 ± 0.0101 |   +0.0003 ± 0.0014 |   +0.0000 ± 0.0001 |   -0.0004 ± 0.0375 |  58/96  |   +0.0018 ± 0.0056 |   +0.3538 ± 1.0870 |    -7.29
  noanchor 7591       |  11/32  |   -0.0029 ± 0.0113 |   +0.0005 ± 0.0015 |   +0.0000 ± 0.0001 |   -0.0039 ± 0.0508 |  22/32  |   +0.0043 ± 0.0065 |   +0.6709 ± 1.2721 |    -1.51
  noanchor 7592       |  18/32  |   +0.0015 ± 0.0085 |   +0.0002 ± 0.0015 |   +0.0000 ± 0.0001 |   +0.0031 ± 0.0260 |  20/32  |   +0.0011 ± 0.0052 |   +0.2263 ± 0.9566 |     0.76
  noanchor 7593       |  14/32  |   +0.0006 ± 0.0102 |   +0.0001 ± 0.0013 |   +0.0000 ± 0.0001 |   -0.0004 ± 0.0318 |  16/32  |   +0.0001 ± 0.0042 |   +0.1641 ± 0.9644 |     0.14
```

Paired on the same victim, judge ΔF1, ties dropped:

```
directed vs random   : 7591 17/14 | 7592 16/13 | 7593 19/12 | pooled 52 better / 39 worse, mean diff +0.0006 ± 0.0095 pp, sign p = 0.21
noanchor vs random   : 7591 19/13 | 7592 11/15 | 7593 19/13 | pooled 49 / 41, +0.0003 ± 0.0102 pp, p = 0.46
directed vs noanchor : 7591 15/13 | 7592 16/15 | 7593 15/14 | pooled 46 / 42, +0.0003 ± 0.0094 pp, p = 0.75
```

## What this does and does not rule out

- **Single moves are at the resolution floor.**
  - One neuron of 246 per cluster moves a cluster score by at most 1/246.
  - Every arm's judge ΔF1 SD is about 0.01 pp, a handful of judge rows.
  - The probe has power to see a directed advantage of roughly ≥ 0.005 pp per move. It saw +0.0006 pp.
  - It does not have power to see a small per-move edge that a GA could compound over hundreds of children.
  - The §9.3 tiny-GA check would test that compounding. It is not started because the gate failed (§10).
- **The error signal is thin.**
  - E is already about 99.3 % accurate on TRAIN, so the decision set is only 249–265 rows of 32,768.
  - Each victim's E_j is a few dozen rows.
  - With 2 anchor bits, the anchor region R′ covers almost every row. So S′ degenerates toward "discriminative bits
    overall" rather than "bits that separate these errors from their confusers".
  - The IDS-85/86 gains came from hand-built strata (S: TTL), a per-stratum RF pool and widths above 80. This v1 rule
    reproduces none of those.
- **The victim rule, not the draw, is the optimism source.**
  - Removing the lowest-credit neuron looks good on the CV (the signal fold is one of its 5 folds) and neutral on the
    judge.
  - If directed mutation is revisited, the proposal fold must be excluded from that generation's fitness (the D4
    remedy). The same applies to the credit-ranked victim on its own.
- **Not tested:** CONNECTIONS-swap, BITS-grow, wider directed neurons (D5), and non-E genomes such as early-GA
  parents with more errors.

## Implementation (what landed on the branch)

- **`ram_core`**: domain-blind, host-only, called by no existing operator.
  - `error_signal.rs`: `ErrorSignal`, validation only.
  - `neuron_credit.rs`: exact LOO credit; victims = lowest credit, moved to last copies.
  - `bit_proposal.rs`: anchor A, separation S over the address region, and the redundancy discount.
  - `directed_draw.rs`: Efraimidis–Spirakis on `counter_rng`. ε = 1 equals `uniform_draw` bit-for-bit.
  - `directed_config.rs`.
  - `directed_replace.rs`: NEURONS-replace at mode width, and `apply_replacement`.
  - `directed_mutation_tests.rs`: 12 tests.
- **Worker**:
  - `ids_directed.rs`: fold-world K-fold, judge scoring, the OOF error signal and the probe.
  - `ids_directed_tests.rs`: 4 tests. With world = all folds, the result is bit-identical to the production K-fold
    mean. The credit equals retraining without the neuron through the production scorer. The fold guards hold.
  - `IDSCache::parts_train_set`.
- **PyO3** (`pyapi/ids_directed_api.rs`): `ids_world_kfold_mean`, `ids_world_judge_scores`, `ids_directed_probe`.
  - They are additive and read-only. No fold argument is a partition name.
  - The ABI stays 32. The §6 bump to 33 belongs to the GA wiring (step 4), which this result does not justify.
- **Tests:**
  - `ram_core`: 230 passed, 0 failed.
  - `ram_accelerator --no-default-features`: 250 passed, 0 failed, 2 ignored.
  - `ram_controller --no-default-features`: 552 passed, 0 failed, 29 ignored. The controller is bit-identical because no
    controller code path changed.
  - The existing GOLDEN_SEARCH / GOLDEN_OPERATORS tests pass unchanged (flag-off by construction).
