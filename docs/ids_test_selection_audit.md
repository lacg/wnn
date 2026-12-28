# IDS: which choices were made by looking at TEST (audit, WNN-197)

Written 28/12/2026 (Eastern) by the ids-security agent, for Luiz. Read-only: no flow, worker or database content was touched, nothing was trained.

All F1 and FPR numbers are TEST, in percent, mean±SD over runs. Unless a row says otherwise they come from the GA best-F1 network at the margin threshold (`best_f1` · `margin_val_cal`; `val_cal` for one-cluster networks). VAL results are given only as "same winner" or "different winner".

## 1. Short answer

- **64 configuration choices were made by reading TEST.** Of these, 19 have a gap clearly bigger than the spread between runs, 10 are weak, 32 are too close to trust, and 3 showed no difference at all.
- **More seeds do not fix this.** Every seed is scored on the same TEST rows. Seeds only change the search and the wiring.
- **Inside a run, today's code is clean.** The search is scored by 5-fold cross-validation on TRAIN. On the `_3way` splits the threshold is fitted on VAL. TEST is only read for the report.
- **The paper draft has a second problem.** Its tables still use the old two-way splits, where the `val_cal` threshold was fitted on the TEST rows themselves. Those numbers must be replaced, not only disclosed.
- **No untouched dataset is left** among those we have. Untouched rows do exist for CIC-IoT-2023, with a gap (section 5).
- **Recommendation:** freeze one recipe per dataset, then do one final set of runs on a new split whose TEST rows never served as TEST or VAL before. About 10 days of machine time at 5 seeds. UNSW temporal cannot get new TEST rows, so it is reported with a disclosure.

| Dataset and split | Choices on TEST | Clear | Weak | Too close | No difference |
|---|---|---|---|---|---|
| UNSW-NB15 random_3way | 22 | 5 | 7 | 9 | 1 |
| UNSW-NB15 temporal_3way | 22 | 10 | 3 | 9 | 0 |
| CICIDS2017 random_3way | 5 | 2 | 0 | 2 | 1 |
| CIC-IoT-2023 subsample random_3way | 6 | 2 | 0 | 3 | 1 |
| Four datasets together, _3way | 2 | 0 | 0 | 2 | 0 |
| Before July 2026, two-way splits (the numbers in the paper draft) | 7 | 0 | 0 | 7 | 0 |
| **Total** | **64** | **19** | **10** | **32** | **3** |

How the last columns are decided, using runs paired by seed:

- **clear**: the mean gap is at least 2 times the SD of the paired gaps
- **weak**: between 1 and 2 times
- **too close**: less than 1 time

This is a simple sorting rule, not a significance test. Where paired gaps were not recomputed, the label follows the story's own readout. Rows with only 1 or 2 runs have almost no spread information. Whether a claim is safe for the paper is for the experiment-design agent.

What this means for the size of the problem: the big steps are real (BINARY on UNSW, 64 bits, cut E on UNSW temporal, the G graft on UNSW random, P48 on CIC-IoT). The bias comes mostly from the many small steps, each of which kept whatever was slightly better on the same TEST rows. The size of the total bias is **not measured**. Only a fresh TEST can measure it.

## 2. Every choice, with winner and runner-up

One count per decision, not per arm. "Options" is the number of arms compared. A FPR gap below zero means the chosen one has the lower FPR.

### UNSW-NB15 random_3way

| # | Choice made | Story or flows | Options | Runs per option | Chosen: F1 / FPR | Runner-up: F1 / FPR | F1 gap | FPR gap | Bigger than the spread? | Would VAL pick the same? |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | BINARY lattice memory, not QUAD | IDS-47 | 2 | 3 | 94.23±0.19 / 0.21 | QUAD 93.55±0.10 / 1.03 | +0.68±0.29 (3/3) | -0.82 | clear | no VAL stored |
| 2 | GA crossover rule blend_cluster | IDS-47 | 3 | 3 | 94.23±0.19 / 0.21 | blend_neuron 94.11±0.10 / 0.22 | +0.12±0.11 (3/3) | -0.01 | weak | no VAL stored |
| 3 | Write rule: lattice, not ms01 | IDS-56 | 2 | 5 | 94.12±0.16 / 0.35 | ms01 93.79±0.18 / 0.92 | +0.34±0.22 (5/5) | -0.57 | weak | no VAL stored |
| 4 | Encoding dedupe off | IDS-56 | 2 | 5 | 94.12±0.16 / 0.35 | on 93.73±0.20 / 0.56 | +0.40±0.22 (5/5) | -0.21 | weak | no VAL stored |
| 5 | Vote write rule (share 0.02), not lattice, 34 bits | IDS-56 | 2 | 3 | 94.55±0.13 / 0.24 | lattice 94.19±0.12 / 0.21 | +0.37±0.21 (3/3) | +0.03 (worse 3/3) | weak | no VAL stored |
| 6 | 64 bits per neuron, not 34 | IDS-57 | 2 | 5 | 94.88±0.07 / 0.26 | 34 bits 94.12±0.16 / 0.35 | +0.76±0.12 (5/5) | -0.09 | clear | no VAL stored |
| 7 | Vote at 64 bits (C) | IDS-58 | 2 | 5 | 95.01±0.08 / 0.28 | lattice 94.88±0.07 / 0.26 | +0.13±0.09 | +0.02 | weak | no VAL stored |
| 8 | 80 bits, not 64 | IDS-62 | 2 | 3 | 95.15±0.03 / 0.27 | 64 bits 95.02±0.11 / 0.27 | +0.12±0.08 (3/3) | 0.00 | weak | no VAL stored |
| 9 | 80 bits, not 96 | IDS-63 | 2 | 3 | 95.15±0.03 / 0.27 | 96 bits 95.10±0.08 / 0.24 | +0.05±0.05 (3/3) | +0.03 (worse 3/3) | too close | no VAL stored |
| 10 | Cut E (information gain), not quantile cuts | IDS-70 | 2 | 3 | 95.37±0.10 / 0.27 | quantile 95.15±0.03 / 0.27 | +0.22±0.13 (3/3) | 0.00 | weak | no VAL stored |
| 11 | Cut E, not cut B | IDS-70 | 2 | 3 | 95.37±0.10 / 0.27 | cut B 95.42±0.07 / 0.36 | -0.05±0.04 (0/3) | -0.09±0.01 (3/3) | clear (on FPR) | same (n=1) |
| 12 | Cut E also at 64 bits (C+E) | IDS-71 | 2 | 3 | 95.12±0.14 / 0.25 | C 95.02±0.11 / 0.27 | +0.10±0.23 (2/3) | -0.02 | too close | no VAL stored |
| 13 | Cut E at 80 bits, not at 64 | IDS-70, IDS-71 | 2 | 3 | 95.37±0.10 / 0.27 | 64 bits 95.12±0.14 / 0.25 | +0.25±0.12 (3/3) | +0.01 | clear | same (n=1) |
| 14 | No GA phase on connections | IDS-78 | 2 | 3 | 95.37 / 0.27 | identical 95.37 / 0.27 | 0.00 | 0.00 | no difference | tie (n=1) |
| 15 | No fold rotation | IDS-76 | 2 | 3 | 95.37±0.10 / 0.27 | rotation 95.34±0.02 / 0.24 | +0.03±0.09 (2/3) | +0.03 | too close | same (n=1) |
| 16 | No 500-neuron cap (E500) | IDS-79 | 2 | 3 | 95.37±0.10 / 0.27 | E500 95.40±0.12 / 0.28 | -0.03±0.11 (1/3) | -0.01 | too close | different (n=1) |
| 17 | G graft added to E | IDS-86 | 4 | 2 when adopted, 10 now | 95.53±0.07 / 0.26 | E 95.32±0.08 / 0.26 | +0.21±0.06 (10/10) | 0.00 | clear | same |
| 18 | GW graft, not G | IDS-88 | 2 | 5 when adopted, 10 now | 95.61±0.06 / 0.28 | G 95.53±0.07 / 0.26 | +0.08±0.08 (8/10) | +0.01 | too close | same |
| 19 | GW, not AB | IDS-89 | 2 | 10 | 95.61±0.06 / 0.28 | AB 95.60±0.09 / 0.29 | +0.01±0.07 (5/10) | -0.01 | too close | different |
| 20 | GW, not A | IDS-89 | 2 | 5 | 95.60±0.04 / 0.26 | A 95.59±0.05 / 0.26 | +0.01±0.02 | 0.00 | too close | same |
| 21 | No graft on the 500-neuron hosts | IDS-91 | 2 | 3 | GW 95.60±0.02 / 0.26 | GW500 95.64±0.08 / 0.25 | -0.05±0.06 (1/3) | +0.01 | too close | same |
| 22 | No 5-run ensemble (reading; no ruling found) | IDS-92 | 3 | 1 | best single run 95.73 / 0.26 | ensemble 95.72 / 0.27 | 0.00 | -0.01 | too close | no VAL stored |

### UNSW-NB15 temporal_3way

| # | Choice made | Story or flows | Options | Runs per option | Chosen: F1 / FPR | Runner-up: F1 / FPR | F1 gap | FPR gap | Bigger than the spread? | Would VAL pick the same? |
|---|---|---|---|---|---|---|---|---|---|---|
| 23 | BINARY lattice, two clusters, not QUAD | IDS-40 | 20 | 3 | 90.93±0.24 / 4.34 | QUAD 89.15±0.15 / 9.74 | +1.78±0.19 (3/3) | -5.41 | clear | no VAL stored |
| 24 | BINARY, not PLN or TERNARY | IDS-40 | 3 | 3 | 90.93±0.24 / 4.34 | PLN 90.90±0.03 / 4.54 | +0.04±0.26 (2/3) | -0.20 | too close | no VAL stored |
| 25 | 250 neurons with blend_neuron crossover | IDS-44, IDS-46 | 6 | 10 | 90.82±0.11 / 5.39 | 500 neurons 90.91±0.20 / 5.19 | -0.10±0.25 (n=7 paired) | +0.05 | too close | no VAL stored |
| 26 | Neuron sample rate 0.25, not 1.0 | IDS-46 | 2 | 14 pairs | rate 0.25 | rate 1.0 | +1.40±0.27 (14/14) | not recomputed | clear | no VAL stored |
| 27 | 250 per cluster, not 500 in total | IDS-45 | 3 | 10 | 90.82±0.11 / 5.39 | total 500 90.78±0.16 / 4.90 | +0.03±0.24 (n=7 paired) | +0.59 | too close | no VAL stored |
| 28 | Write rule ms01, not lattice | IDS-56 | 2 | 5 | 91.83±0.07 / 3.86 | lattice 91.25±0.11 / 4.12 | +0.58±0.15 (5/5) | -0.26 | clear | no VAL stored |
| 29 | Encoding dedupe on | IDS-56 | 2 | 5 | 91.83±0.07 / 3.86 | off 90.71±0.12 / 4.19 | +1.12±0.09 (5/5) | -0.33 | clear | no VAL stored |
| 30 | Threshold 0.1 (ms01), not 0.05 | IDS-56 | 2 | 5 | 91.83±0.07 / 3.86 | 0.05 91.86±0.08 / 4.05 | -0.03±0.10 (2/5) | -0.19 | too close | no VAL stored |
| 31 | Receptive fields off | IDS-55 | 3 | 5 | 90.76±0.17 / 4.95 | family 89.92±0.47 / 5.83 | +0.83±0.51 (5/5) | -0.88 | weak | no VAL stored |
| 32 | Wb fitness weights, not CE20 | IDS-60 | 2 | 5 | 91.83±0.07 / 3.86 | CE20 91.76±0.11 / 3.56 | +0.07±0.11 (3/5) | +0.30 | too close | no VAL stored |
| 33 | Cut E, not quantile cuts | IDS-73 | 2 | 3 | 92.74±0.18 / 3.49 | quantile 91.83±0.10 / 3.87 | +0.91±0.28 (3/3) | -0.38 | clear | no VAL stored |
| 34 | Not D, BC or V02 | IDS-74 | 4 | 3 | 91.83±0.10 / 3.87 | V02 91.62±0.19 / 4.01 | +0.21±0.24 (2/3) | -0.14 | too close (V02); clear for D and BC | no VAL stored |
| 35 | Dedupe stays on under cut E | IDS-73 | 2 | 3 | 92.74±0.18 / 3.49 | off 92.67±0.14 / 3.61 | +0.07±0.06 (3/3) | -0.12 | weak | same |
| 36 | Legacy feature ranking, not train-only | IDS-64 | 2 | 3 | 92.74±0.18 / 3.49 | train-only 92.32±0.17 / 3.96 | +0.41±0.33 (3/3) | -0.47 | weak | same |
| 37 | 250 neurons x 34 bits, not 455x24 or 985x16 | IDS-65 | 3 | 3 | 92.74±0.18 / 3.49 | 455x24 91.96±0.29 / 4.73 | +0.77±0.16 (3/3) | -1.23 | clear | same (both) |
| 38 | Cut E, not MDL cuts | IDS-72 | 2 | 3 | 92.74±0.18 / 3.49 | MDL 90.87±0.09 / 9.56 | +1.86±0.13 (3/3) | -6.06 | clear | same |
| 39 | 16-bit encoder, not 64-bit | IDS-72 | 2 | 3 | 92.74±0.18 / 3.49 | 64-bit 90.69±0.32 / 10.42 | +2.05±0.26 (3/3) | -6.93 | clear | same |
| 40 | G graft added to E | IDS-87 | 4 | 5 | 92.79±0.18 / 3.28 | E 92.74±0.13 / 3.79 | +0.06±0.16 (3/5) | -0.51±0.63 (4/5) | too close | different |
| 41 | G, not AB-t or A-t | IDS-94 | 3 | 5 | 92.79±0.18 / 3.28 | A-t 92.72±0.25 / 3.90 | +0.07±0.10 (2/5) | -0.62±1.07 | too close | same (both) |
| 42 | Fitness weights CE20 over Wb (QUAD era, replaced later) | IDSZ flows | 23 | 5 | 89.78±0.27 / 8.83 | Wb 88.83±0.10 / 9.53 | +0.95±0.22 (5/5) | -0.70 | clear against Wb; too close to B05-CE (89.58) | no VAL stored |
| 43 | Fitness weights B15-CE (QUAD era, replaced later) | IDS-8 | 9 | 3 | 89.74±0.22 / 8.84 | Wb, about 0.59 lower | +0.59 (3/3) | not recomputed | too close (own readout: no supported winner) | no VAL stored |
| 44 | Desirability fitness, not z-score | IDSD flows | 2 | 5 | 89.11 / 9.29 | z-score 88.83±0.10 / 9.53 | +0.28±0.04 (5/5) | -0.24 | clear | no VAL stored |

### CICIDS2017 random_3way

| # | Choice made | Story or flows | Options | Runs per option | Chosen: F1 / FPR | Runner-up: F1 / FPR | F1 gap | FPR gap | Bigger than the spread? | Would VAL pick the same? |
|---|---|---|---|---|---|---|---|---|---|---|
| 45 | Fitness weights CE20 | IDS-2 | 8 | 3 | 99.52±0.03 / 0.12 | Wa 99.48±0.09 / 0.18 | +0.04 | -0.06 | too close | no VAL stored |
| 46 | z-score fitness, not desirability | IDS-20 | 2 | 5 | 99.52±0.07 / 0.11 | desirability 99.45±0.08 / 0.10 | +0.07 (4/5) | +0.01 | too close | no VAL stored |
| 47 | QUAD, not BINARY (before cut E and vote) | IDS-47 | 4 | 3 | 99.54±0.05 / 0.08 | BINARY 99.16±0.05 / 0.64 | +0.46±0.09 against blend_cluster (3/3) | -0.62 | clear | no VAL stored |
| 48 | No GW-x / RA graft on E | IDS-95 | 3 | 3 | 99.70 / 0.07 | identical to two decimals | 0.00 | 0.00 | no difference | tie |
| 49 | 250 neurons, not 50 (CS100) | IDS-97 | 2 | 3 | 99.70±0.00 / 0.07 | CS100 99.54±0.08 / 0.24 | +0.17±0.08 (3/3) | -0.18 | clear | same |

### CIC-IoT-2023 subsample random_3way

| # | Choice made | Story or flows | Options | Runs per option | Chosen: F1 / FPR | Runner-up: F1 / FPR | F1 gap | FPR gap | Bigger than the spread? | Would VAL pick the same? |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 | Fitness weights B05-AC, then B15-AC | IDS-2, IDS-18, IDS-20 | 8 | 5 | B15-AC 93.00 / 6.92 | B05-AC 93.04±0.03 / 7.35 | -0.04 | -0.43 | too close | no VAL stored |
| 51 | Desirability fitness, not z-score | IDS-20 | 2 | 5 | desirability | z-score | +0.06±0.10 (4/5) | -1.06±0.51 (5/5) | clear (on FPR) | no VAL stored |
| 52 | BINARY lattice with blend_cluster, not QUAD | IDS-47 | 4 | 3 | 92.68±0.12 / 7.82 | QUAD 92.90±0.30 / 7.39 | -0.22±0.29 (1/3) | +0.44 | too close | no VAL stored |
| 53 | No GW-x / RA graft on E | IDS-95 | 3 | 3 | 91.01±0.43 / 9.33 | identical | 0.00 | 0.00 | no difference | tie |
| 54 | No 500-neuron cap (E500) | IDS-96 | 2 | 1 | 91.37 / 9.46 | E500 91.29 / 9.59 | +0.08 | -0.14 | too close (one run) | same (n=1) |
| 55 | P48 (RF-guided wiring, 48 bits) over E | IDS-97 | 2 | 1 when approved, 2 now | 92.85±0.04 / 2.20 | E 91.24±0.18 / 9.33 | +1.60±0.23 (2/2) | -7.14 | clear | same |

### Four datasets together, _3way

| # | Choice made | Story or flows | Options | Runs per option | Chosen: F1 / FPR | Runner-up: F1 / FPR | F1 gap | FPR gap | Bigger than the spread? | Would VAL pick the same? |
|---|---|---|---|---|---|---|---|---|---|---|
| 56 | Memory mode locked to QUAD (six modes) | 09/08/2026 lock, IDS-16 | 6 | 10 | unswr 93.54±0.15 / 1.08 | QSR 93.50 after the fix | +0.04 | not recomputed | too close (QSR); clear for the 2- and 3-state modes | no VAL stored |
| 57 | UNSW-random fitness weights Wb, QUAD | IDS-2 | 18 | 3 to 5 | 93.49 to 93.50 for all 18 arms | B15-AC QSR | -0.01 | -0.01 | too close | no VAL stored |

### Before July 2026, two-way splits (the numbers in the paper draft)

| # | Choice made | Story or flows | Options | Runs per option | Chosen: F1 / FPR | Runner-up: F1 / FPR | F1 gap | FPR gap | Bigger than the spread? | Would VAL pick the same? |
|---|---|---|---|---|---|---|---|---|---|---|
| 58 | Thermometer width x fitness weights, UNSW temporal | XDS flows | 21 | 3, then 30 | see note | see note | n/a | n/a | too close (note a) | no VAL stored |
| 59 | Thermometer width x fitness weights, UNSW random | XDS flows | 19 | 1 to 7, then 39 | 64b-Wb 93.56±0.11 / 1.08 | 16b-Wb 93.61±0.10 / 1.03 | -0.05 | +0.05 | too close | no VAL stored |
| 60 | Thermometer width x fitness weights, CICIDS random | XDS flows | 21 | 1 to 5, then 30 | 96b-Wa 99.55±0.05 / 0.12 | 64b-Wa 99.56±0.04 / 0.12 | -0.01 | 0.00 | too close | no VAL stored |
| 61 | Thermometer width x fitness weights, CIC-IoT | XDS flows | 30 | 1 to 3, then 30 | 96b-Wc 92.93±0.15 / 8.34 | 96b-Wa 92.94±0.03 / 9.28 | -0.01 | -0.94 | too close | no VAL stored |
| 62 | Thermometer width, CIC-IoT | BITSWEEP flows | 22 | 2 to 9 | 96b 91.05±0.49 / 12.57 | 104b 91.08±0.57 / 13.58 | -0.03 | -1.01 | too close | no VAL stored |
| 63 | Fitness weights at 96b, CIC-IoT | WSWEEP flows | 23 | 1 to 43 | C35 91.68±0.36 / 12.11 | B10-AC 91.35 (one run) | +0.33 | -0.34 | too close | no VAL stored |
| 64 | 46M network size and wiring | EVAL46M flows | 96 | 1 to 2 | MI-wired 300 neurons, 8 bits 88.35 / 6.60 (one run) | 87.42 / 7.73 (one run) | +0.93 | -1.13 | too close (one run each) | no VAL stored |

Notes:

- (a) UNSW temporal, two-way: the draft reports 16b-Wb at 88.87±0.23 / 8.77±1.14 (best-CE network, 30 runs). In the sweep, 8b-Wc had the higher best-F1 mean, 89.39±0.10 / 9.59 (3 runs). The two are not the same kind of network, so they are not compared here.
- **The old two-way TEST is today's TEST plus VAL.** Checked on 28/12/2026 by comparing the rows of the cached dataset files: identical for all four datasets. So the old choices also looked at today's TEST rows. For UNSW random an earlier, different draw existed at some point (`scripts/fix_unsw_random_split.py`); which runs used it is not verified.
- Not in the table: the early 8-bit fitness and threshold probes on CIC-IoT (FIT, NSR, FITTHRESH, 1 to 2 runs each) and the 10 to 64-bit width sweep (SWEEP, 2 runs each). They were also read on TEST, but no number in today's recipes comes from them directly.
- P versus P48 on CIC-IoT is still open. P has the higher F1 (93.64±0.09 / 7.08), P48 the much lower FPR (92.85±0.04 / 2.20), 2 runs each. VS15 (92.36±0.27 / 10.62, 3 runs) is deferred.

**Rules that were set aside after the TEST numbers were known.** These add to the bias:

| Choice | What happened |
|---|---|
| C, vote at 64 bits (IDS-58) | the first rule said reject; a new non-inferiority rule was written after 3 runs, then adopted |
| Cut E (IDS-70) and G graft (IDS-86) | adopted after 2 runs |
| GW graft (IDS-88) | the rule said "extend"; adopted at 5 runs |
| AB graft (IDS-89) | adopted at 5 runs against the rule, then reversed to GW at 10 runs, when the lead disappeared |
| CIC-IoT weights (IDS-18) | the confirmation on 6 new seeds was not significant (Holm p = 0.109); kept anyway |
| P48 (IDS-97) | approved after 1 run; the frozen rule asks for 3 |

The AB case shows the problem well: five seeds pointed one way and the next five pointed the other way.

**Choices not made on TEST.** The abstaining neurons (IDS-77) were judged on VAL and TRAIN. The candidate widths for UNSW random (IDS-57, IDS-62), the vote share 0.02 and the graft features were also narrowed down on VAL or TRAIN first, but the final yes or no was read on TEST. The graft sizes inside each run are picked by cross-validation on TRAIN.

Source of the decision partition: the preregistration or readout of each story in `docs/ids*.md` and `docs/ids_results.md`, plus the Plane stories. All name TEST. For the two-way era it is the paper draft itself (`paper/sp2027/main.tex`, "Weight provenance"), which already discloses 3-run probes on the held-out test set.

## 3. What was not selected on TEST

Checked in the source of this branch (worker ABI 39):

| Step | What it reads | Where |
|---|---|---|
| Grid, GA, tabu and graft scores | 5-fold cross-validation on TRAIN | `ids_evaluator.py` `evaluate_batch`; `ids_cache.rs` `try_evaluate_genomes_ids_kfold_*` |
| Which network is called best F1, best FPR and so on | the same TRAIN cross-validation scores | `experiment.py` `_select_test_genomes` |
| `val_cal` threshold and the four calibrations, `_3way` | VAL scores, then applied to TEST | `experiment.py` `_validate_one_genome` |
| TEST | the report at each checkpoint | `test_summaries` |

One path in the code still scores on TEST: with `ids_k_folds=1` the search has no folds and uses the TEST rows. Every completed IDS flow in the database has `ids_k_folds=5`, so it never ran. It should be refused in code. That is not done.

**Exceptions found:**

| Problem | Fixed? | What it touches |
|---|---|---|
| 09/03 to 28/05/2026: the GA scored its children on TEST | yes, 28/05/2026 | every GA run before that date, including the 112-run cohorts and the draft's 46M rows (flows 2747 and 2748, finished 27/05) |
| Two-way splits: `val_cal` threshold fitted on TEST | by moving to `_3way`; the old rows stay as they are | every two-way `val_cal` number, so the main tables of the draft. The draft text calls it "held-out validation set", which is wrong for those runs. Platt, beta and the empirical modes were fitted on TRAIN there |
| IDS-100: genesis phases (growing synapses, neurons, axons) scored TEST | yes, worker ABI 39. Running since flow 7775 (its rows are stamped ABI 39) | flows 430 and 431 only (19/03/2026); no reported number |
| IDS-22: a cache returned another run's TEST row | yes, 10/10/2026 | IDS-2 and IDS-16 rows were scored again. SP100 and XDS rows were only marked, **not** scored again, and XDS is in the draft |
| IDS-53: the top-20 feature list was ranked on rows that overlap today's TEST | yes for the new CICIDS and CIC-IoT recipes (train-only list) | 76.3 % of CICIDS TEST rows and 83.8 % of CIC-IoT TEST rows. Effect on RF and XGBoost: at most 0.08 points F1 and 0.07 points FPR. Effect on the WNN: not measured. UNSW random: no overlap |
| IDS-41: children scored on one TRAIN fold instead of five | yes, 17/10/2026 | noisy, but not a TEST leak |

## 4. Would VAL have picked the same winners?

VAL scores are stored per run only from flow 7593 on (23/11/2026 onwards, 155 flows). So 22 of the 64 choices can be checked today at no cost, and 42 cannot.

| Result | Choices |
|---|---|
| Same winner | 16 |
| No difference on either | 3 |
| Different winner | 3 |
| No VAL stored | 42 |

The three that differ are all in the "too close" group:

- **GW or AB on UNSW random** (10 runs): VAL prefers AB.
- **G graft or plain E on UNSW temporal** (5 runs): VAL prefers plain E on F1 by a hair. On FPR both prefer G.
- **E500 or E on UNSW random** (1 run with VAL): the F1 sign is opposite, but both readings lead to "not adopted".

Six of the checked choices rest on a single run with VAL (marked n=1).

**How far this check can be trusted.** It is biased, and should not be used as proof:

- VAL was already used to fit the threshold of every run.
- VAL was used to design the graft features and to shortlist widths, so it is not independent of G, GW, AB or 80 bits.
- VAL and TEST come from the same pool. On UNSW temporal they are the two halves of one file, and 37 % of TEST rows have an exact copy in VAL (measured 28/12/2026 on the cached parquet files, features only).
- VAL is one fixed set for all seeds too.

What it does show: most choices are not a fluke of the particular TEST rows. It says nothing about how much the reported numbers are inflated.

The missing choices could be checked by retraining the stored networks and scoring VAL (`scripts/ids_val_rescore_phases.py`). That is scoring, not a new search. The total time was not measured.

## 5. Which data is still clean

| Dataset and split | Choices made on its TEST | Clean? |
|---|---|---|
| UNSW random_3way | 22, plus the shared ones | no |
| UNSW temporal_3way | 22, plus the shared ones | no |
| CICIDS2017 random_3way | 5, plus the shared ones | no, but the least used of the main four |
| CIC-IoT-2023 subsample random_3way | 6, plus the shared ones | no |
| CICIDS2017 temporal | none (one trial flow, 505) | untouched but unusable: TRAIN and TEST share no attack class |
| CIC-IoT-2023 full 46M, random_3way | none; three one-run speed probes (6994 to 6996) | partly: the two-way 46M sweeps used the same source rows |
| All two-way splits | the whole pre-July history | no |

**Unused CIC-IoT rows.** The full set has 46,686,579 rows and the subsample took 1,429,753. That leaves 45,256,826, including 898,195 benign. But 11 of the 33 attack types were used up completely (all web attacks, brute force, ping sweep, vulnerability scan, DDoS HTTP flood, SlowLoris, malware and others; 129,753 rows, 10.6 % of the subsample's attacks). A TEST made only of unused rows would miss them, and Recon, web and brute force are among the types the WNN misses most (IDS-95), so the score would look too good.

**Copies between TRAIN and TEST.** Share of TEST rows whose exact feature values also appear in TRAIN (measured 28/12/2026 on the cached parquet files):

| Split | All TEST rows | Attack rows only |
|---|---|---|
| UNSW random_3way | 0.5 % | 14.1 % |
| UNSW temporal_3way | 10.4 % | 15.6 % |
| CICIDS2017 random_3way | 13.5 % | 28.7 % |
| CIC-IoT subsample random_3way | 4.0 % | 4.7 % |

This is a property of the public datasets, and it affects RF and XGBoost as well. A new random split will have it too.

## 6. Options for a clean final number

Time per run, from the start and end times of real flows. The worker runs one flow at a time, and some of these ran beside controller work:

| Recipe | Flows measured | Hours per run |
|---|---|---|
| UNSW random, E then GW graft | 7591 to 7593; 10 GW flows | 12.1 + 0.5 = 12.6 |
| UNSW temporal, E then G graft | 5 E flows; 5 G flows | 0.8 + 0.05 = 0.9 |
| CICIDS2017, E | 7747, 7749, 7751 | 15.2 |
| CIC-IoT, P48 | 7772, 7775 | 20.2 |

| Option | What it fixes | What it does not fix | Cost |
|---|---|---|---|
| **A. New split, TEST rows taken only from old TRAIN rows**, recipes frozen, RF and XGBoost rerun on it | the reported number comes from rows that never decided anything as TEST or VAL | same traffic source, same copies; the recipes were tuned on data that included these rows as TRAIN; UNSW temporal not covered | 5 seeds x 3 datasets = 15 runs, about 239 h = 10 days. With 3 seeds: 9 runs, about 144 h = 6 days |
| B. Plain new random 80/10/10 split | as A, but weaker: about 10 % of the new TEST rows are expected to be old TEST rows and 10 % old VAL rows | as A | same as A |
| C. Score on unused CIC-IoT rows | truly new rows for CIC-IoT | 11 attack types missing; one dataset only | scoring only, no search; time not measured |
| D. A dataset we never used | everything, including the traffic source | the recipe may not transfer; needs a loader, a feature list and baselines | cannot be estimated from past flows |
| E. Only disclose | honesty | the number stays too good by an unknown amount | none |

RF and XGBoost add little: the last rerun (IDS-53, 5 seeds, legacy and train-only lists) took 46 minutes in total.

**On overlap, stated plainly:** in option A none of the new TEST rows has been a `_3way` TEST or VAL row. All of them were TRAIN rows, seen by the search and by the graft design. The final runs search again from zero without them, so no network has seen its own TEST rows. The recipe has, indirectly. The old two-way TEST rows are the same as today's TEST plus VAL, so they are left out too.

## 7. Recommendation

**Option A plus disclosure**, in this order:

1. **Settle CIC-IoT first.** P48 has 2 of its 3 planned runs, and P against P48 is open. The third run of both together costs about 40 h (flows 7777 and 7778, paused). This is the last choice allowed on the old TEST.
2. **Freeze one recipe per dataset, in writing:** configuration, network choice, threshold rule, seeds, train-only feature list, and what will be reported. For the too-close choices keep the simpler option, since the data does not separate them.
3. **Build the new split** for UNSW random, CICIDS2017 and CIC-IoT.
4. **Run once:** 5 new seeds per dataset, RF and XGBoost on the same rows. Report whatever comes out. Nothing is chosen afterwards. Also report the score on TEST rows that have no copy in TRAIN.
5. **UNSW temporal:** its TEST is the official file, so there are no new rows. Report it as a development result: say how many choices were made on it and name the ones that were too close.
6. **In the paper:** replace the two-way tables, correct the `val_cal` description, and state the number of choices made on the old TEST.

This is the same rule already adopted for the controller papers on 28/12/2026: freeze the winner, then one final run on new data. The gap between the old and the new TEST number will also be the first real measure of how much the selection inflated the results.

Five seeds is a proposal. The experiment-design agent should confirm it before the freeze.

**Rulings (Luiz, 28/12/2026):** steps 1 and 2 are queued: flows 7777 and 7778 fly after the DWC 16k, once the box is idle (`scripts/ids_release_after_dwc.sh`), then one recipe per dataset is frozen. Step 3 is questioned (is TEST from old TRAIN rows a worse leak?) and not decided. For step 4 Luiz expects n = 100; the machine time is about 48 h per seed over the three datasets, so the count is still to be settled.

## 8. Not verified

- The total size of the selection bias.
- Whether the draft's XDS rows were changed by the IDS-22 cache problem.
- The effect of the old feature lists on the WNN.
- Whether the raw UNSW-NB15 capture could give a new time-based TEST.
- A Plane ruling for the ensemble (IDS-92) and for E500 on CIC-IoT (IDS-96); the results are in the table, the rulings were not found.
- Older choices, before March 2026, may exist outside the documents read here, so 64 is a lower bound.

Sources: database `/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db` opened read-only on 28/12/2026 (`test_summaries.threshold_metadata`, `test_point='final'`; run times from `flows`); `docs/ids_results.md`; the preregistrations `docs/ids*_prereg.md`; `docs/ids53_leak_size.md`; `docs/ids92_member_error_overlap.md`; the dataset scripts `scripts/add_3way_splits_unsw_nb15.py`, `scripts/create_cicids2017_dataset.py`, `scripts/create_ciciot2023_neto_subsample_dataset.py`; Plane stories IDS-1 to IDS-100.
