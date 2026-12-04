# IDS-92: member error overlap of the E1 (AB) and GW1 ensembles

04/12/2026. TEST read, margin_val_cal, unswr r20421–25 members. Script: `scripts/ids92_member_error_overlap.py`
(raw JSON + run log: `logs/ids/ids92/overlap/`).

## Fidelity gates (all PASS)
- All 10 members (E1: 7675/7677/7679/7681/7683; GW1: 7669–7673) reproduce their 10 stored TEST decode modes bit-exact.
- Each member's per-example margin_val_cal labels reproduce its stored TEST and VAL rows.
- Both ensembles reproduce their stored rows (7691 E1, 7692 GW1).

## Finding
The ensemble cannot beat its best member because the members fail on the **same rows**: of E1's 0.620 % TEST
error, 0.367 pp are rows all 5 members get wrong (no combiner can fix them). GW1 is more correlated still.

```
              | E1 (AB)              | GW1                  | AB+GW, 10 members
ens F1/FPR    | 95.721 / 0.273       | 95.624 / 0.240       | 95.665 / 0.238
best member   | 95.726 (7675)        | 95.665 (7673)        | -
ens err %     | 0.620                | 0.628                | 0.622
ALL wrong %   | 0.367                | 0.429                | 0.338 (all 10)
any wrong %   | 0.935                | 0.870                | 0.997
P(j wrong|i)  | 79.6 [72.5, 84.5]    | 83.3 [81.2, 86.3]    | cross-recipe 82.5 [72.7, 94.0]
phi           | 0.789 [0.720, 0.834] | 0.832 [0.818, 0.859] | cross-recipe 0.823 [0.728, 0.945]
benign FP phi | 0.750                | 0.783                | -
oracle F1     | 97.479               | 97.027               | -
```

- Averaging **trades errors**: per member the ensemble fixes about as many errors as it creates (7675: 103 fixed,
  107 new); 82–91 % of the ensemble's errors are also that member's.
- Mixing AB and GW adds **no diversity** (cross-recipe phi 0.823 ≈ within-recipe 0.789 / 0.832).
- The **attack class** is the bottleneck: E1 mean member attack error 9.6 %, ensemble 9.4 %; 5.6 % of attacks are
  missed by all five. Attack F1 91.76 vs Normal 99.68.
- The oracle F1 (97.48) is a **ceiling**, not a result. `vote_own_tau` (95.737 / 0.249) was evaluated on TEST
  and is **not reportable** (picking a decode by TEST = tuning on TEST).
- Paper safety of "correlated errors cap the ensemble" (one ensemble per recipe; 0.005 pp gap to the best member)
  goes to experiment-design before any claim.

## Full tables

## E1

```
member flow | TEST F1 | TEST FPR | TEST acc   (stored margin_val_cal, reproduced bit-exact)
       7675 | 95.726 | 0.260 | 99.383
       7677 | 95.595 | 0.236 | 99.369
       7679 | 95.667 | 0.337 | 99.364
       7681 | 95.558 | 0.262 | 99.360
       7683 | 95.607 | 0.282 | 99.364
   ensemble | 95.721 | 0.273 | 99.380
```

### E1 TEST (the read)

```
view    | member err % (each)                 | ens err % | disagree %          | double-fault %      | P(j wrong|i wrong) % | Yule Q             | phi
class   | 0.617 0.631 0.636 0.640 0.636 | 0.620 | 0.265 [0.211, 0.352] | 0.500 [0.458, 0.533] | 79.6 [72.5, 84.5] | 0.999 [0.999, 1.000] | 0.789 [0.720, 0.834]
binary  | 0.617 0.631 0.636 0.640 0.636 | 0.620 | 0.265 [0.211, 0.352] | 0.500 [0.458, 0.533] | 79.6 [72.5, 84.5] | 0.999 [0.999, 1.000] | 0.789 [0.720, 0.834]

view      | #members wrong: 0 / 1 / 2 / 3 / 4 / 5 (% of rows)          | any wrong % | ALL wrong % | oracle acc % | majority wrong %
class     | 99.065 / 0.217 / 0.104 / 0.088 / 0.159 / 0.367 | 0.935 | 0.367 | 99.633 | 0.614
binary    | 99.065 / 0.217 / 0.104 / 0.088 / 0.159 / 0.367 | 0.935 | 0.367 | 99.633 | 0.614
benign_fp | 99.545 / 0.144 / 0.062 / 0.047 / 0.043 / 0.159 | 0.455 | 0.159 | (benign rows n=152390; member FPR 0.260 0.236 0.337 0.262 0.282; ens FPR 0.273; FP pair phi 0.750 [0.698, 0.798]; P(j FP|i FP) 77.4 [63.8, 84.1])

ensemble errors on TEST: 982 rows (class view)
member flow | share of ensemble errors this member also makes % | member errors the ensemble fixes | new ensemble errors
       7675 | 89.10 | 103 | 107
       7677 | 87.68 | 139 | 121
       7679 | 81.98 | 203 | 177
       7681 | 89.61 | 134 | 102
       7683 | 88.59 | 138 | 112

decode                         | F1 % | FPR % | acc %
oracle_any_right               | 97.479 | 0.159 | 99.633
vote_own_tau                   | 95.737 | 0.249 | 99.386

class            | support | ens F1 % | mean member err % | ens err % | any wrong % | ALL wrong % | P(j wrong|i wrong) % | phi
Attack           |    6036 | 91.76 | 9.642 | 9.377 | 13.038 | 5.616 | 82.0 | 0.804
Normal           |  152390 | 99.68 | 0.275 | 0.273 | 0.455 | 0.159 | 77.4 | 0.750
```

### E1 VAL (consistency only - a tuning partition, never a result)

```
view    | member err % (each)                 | ens err % | disagree %          | double-fault %      | P(j wrong|i wrong) % | Yule Q             | phi
class   | 0.578 0.588 0.579 0.587 0.597 | 0.570 | 0.263 [0.213, 0.335] | 0.454 [0.416, 0.485] | 78.1 [70.8, 82.7] | 0.999 [0.999, 1.000] | 0.774 [0.711, 0.819]
binary  | 0.578 0.588 0.579 0.587 0.597 | 0.570 | 0.263 [0.213, 0.335] | 0.454 [0.416, 0.485] | 78.1 [70.8, 82.7] | 0.999 [0.999, 1.000] | 0.774 [0.711, 0.819]

view      | #members wrong: 0 / 1 / 2 / 3 / 4 / 5 (% of rows)          | any wrong % | ALL wrong % | oracle acc % | majority wrong %
class     | 99.114 / 0.212 / 0.104 / 0.098 / 0.141 / 0.329 | 0.886 | 0.329 | 99.671 | 0.569
binary    | 99.114 / 0.212 / 0.104 / 0.098 / 0.141 / 0.329 | 0.886 | 0.329 | 99.671 | 0.569
benign_fp | 99.552 / 0.132 / 0.059 / 0.052 / 0.051 / 0.155 | 0.448 | 0.155 | (benign rows n=152391; member FPR 0.270 0.237 0.327 0.259 0.289; ens FPR 0.282; FP pair phi 0.751 [0.701, 0.796]; P(j FP|i FP) 77.2 [62.4, 84.3])

ensemble errors on VAL: 903 rows (class view)
member flow | share of ensemble errors this member also makes % | member errors the ensemble fixes | new ensemble errors
       7675 | 89.48 | 107 | 95
       7677 | 86.05 | 154 | 126
       7679 | 81.51 | 182 | 167
       7681 | 87.38 | 141 | 114
       7683 | 88.59 | 146 | 103

decode                         | F1 % | FPR % | acc %
oracle_any_right               | 97.743 | 0.155 | 99.671
vote_own_tau                   | 96.079 | 0.257 | 99.431

class            | support | ens F1 % | mean member err % | ens err % | any wrong % | ALL wrong % | P(j wrong|i wrong) % | phi
Normal           |  152391 |    -   | 0.276 | 0.282 | 0.448 | 0.155 | 77.2 | 0.751
Attack           |    6035 |    -   | 8.398 | 7.854 | 11.930 | 4.739 | 79.7 | 0.781
```

## GW1

```
member flow | TEST F1 | TEST FPR | TEST acc   (stored margin_val_cal, reproduced bit-exact)
       7669 | 95.611 | 0.233 | 99.371
       7670 | 95.593 | 0.282 | 99.362
       7671 | 95.579 | 0.278 | 99.361
       7672 | 95.562 | 0.223 | 99.366
       7673 | 95.665 | 0.287 | 99.371
   ensemble | 95.624 | 0.240 | 99.372
```

### GW1 TEST (the read)

```
view    | member err % (each)                 | ens err % | disagree %          | double-fault %      | P(j wrong|i wrong) % | Yule Q             | phi
class   | 0.629 0.638 0.639 0.634 0.629 | 0.628 | 0.211 [0.177, 0.230] | 0.528 [0.517, 0.543] | 83.3 [81.2, 86.3] | 1.000 [0.999, 1.000] | 0.832 [0.818, 0.859]
binary  | 0.629 0.638 0.639 0.634 0.629 | 0.628 | 0.211 [0.177, 0.230] | 0.528 [0.517, 0.543] | 83.3 [81.2, 86.3] | 1.000 [0.999, 1.000] | 0.832 [0.818, 0.859]

view      | #members wrong: 0 / 1 / 2 / 3 / 4 / 5 (% of rows)          | any wrong % | ALL wrong % | oracle acc % | majority wrong %
class     | 99.130 / 0.159 / 0.091 / 0.083 / 0.109 / 0.429 | 0.870 | 0.429 | 99.571 | 0.620
binary    | 99.130 / 0.159 / 0.091 / 0.083 / 0.109 / 0.429 | 0.870 | 0.429 | 99.571 | 0.620
benign_fp | 99.601 / 0.103 / 0.051 / 0.044 / 0.041 / 0.160 | 0.399 | 0.160 | (benign rows n=152390; member FPR 0.233 0.282 0.278 0.223 0.287; ens FPR 0.240; FP pair phi 0.783 [0.769, 0.800]; P(j FP|i FP) 80.0 [69.9, 87.9])

ensemble errors on TEST: 995 rows (class view)
member flow | share of ensemble errors this member also makes % | member errors the ensemble fixes | new ensemble errors
       7669 | 90.85 | 92 | 91
       7670 | 89.45 | 121 | 105
       7671 | 89.75 | 120 | 102
       7672 | 91.06 | 98 | 89
       7673 | 87.84 | 123 | 121

decode                         | F1 % | FPR % | acc %
oracle_any_right               | 97.027 | 0.160 | 99.571
vote_own_tau                   | 95.687 | 0.245 | 99.380

class            | support | ens F1 % | mean member err % | ens err % | any wrong % | ALL wrong % | P(j wrong|i wrong) % | phi
Attack           |    6036 | 91.57 | 10.063 | 10.421 | 12.773 | 7.223 | 85.8 | 0.854
Normal           |  152390 | 99.67 | 0.260 | 0.240 | 0.399 | 0.160 | 80.0 | 0.783
```

### GW1 VAL (consistency only - a tuning partition, never a result)

```
view    | member err % (each)                 | ens err % | disagree %          | double-fault %      | P(j wrong|i wrong) % | Yule Q             | phi
class   | 0.583 0.603 0.584 0.586 0.604 | 0.572 | 0.222 [0.186, 0.247] | 0.481 [0.470, 0.492] | 81.6 [79.2, 84.3] | 0.999 [0.999, 1.000] | 0.811 [0.791, 0.840]
binary  | 0.583 0.603 0.584 0.586 0.604 | 0.572 | 0.222 [0.186, 0.247] | 0.481 [0.470, 0.492] | 81.6 [79.2, 84.3] | 0.999 [0.999, 1.000] | 0.811 [0.791, 0.840]

view      | #members wrong: 0 / 1 / 2 / 3 / 4 / 5 (% of rows)          | any wrong % | ALL wrong % | oracle acc % | majority wrong %
class     | 99.166 / 0.147 / 0.112 / 0.090 / 0.105 / 0.379 | 0.834 | 0.379 | 99.621 | 0.575
binary    | 99.166 / 0.147 / 0.112 / 0.090 / 0.105 / 0.379 | 0.834 | 0.379 | 99.621 | 0.575
benign_fp | 99.605 / 0.081 / 0.062 / 0.052 / 0.045 / 0.155 | 0.395 | 0.155 | (benign rows n=152391; member FPR 0.233 0.297 0.263 0.222 0.301; ens FPR 0.241; FP pair phi 0.777 [0.756, 0.793]; P(j FP|i FP) 79.8 [66.6, 90.8])

ensemble errors on VAL: 906 rows (class view)
member flow | share of ensemble errors this member also makes % | member errors the ensemble fixes | new ensemble errors
       7669 | 89.96 | 108 | 91
       7670 | 88.96 | 150 | 100
       7671 | 89.29 | 116 | 97
       7672 | 90.40 | 109 | 87
       7673 | 88.52 | 155 | 104

decode                         | F1 % | FPR % | acc %
oracle_any_right               | 97.385 | 0.155 | 99.621
vote_own_tau                   | 96.032 | 0.252 | 99.425

class            | support | ens F1 % | mean member err % | ens err % | any wrong % | ALL wrong % | P(j wrong|i wrong) % | phi
Normal           |  152391 |    -   | 0.263 | 0.241 | 0.395 | 0.155 | 79.8 | 0.777
Attack           |    6035 |    -   | 8.898 | 8.915 | 11.914 | 6.048 | 83.4 | 0.826
```

## AB+GW mixed (information only; within_a = AB pairs, within_b = GW pairs)

```
10-member mean_score TEST margin_val_cal: F1 95.665 FPR 0.238 acc 99.378
-- TEST
pair group | class: disagree % | class: P(j wrong|i wrong) % | class: phi | binary: phi
within_a   | 0.265 [0.211, 0.352] | 79.6 [72.5, 84.5] | 0.789 [0.720, 0.834] | 0.789 [0.720, 0.834]
within_b   | 0.211 [0.177, 0.230] | 83.3 [81.2, 86.3] | 0.832 [0.818, 0.859] | 0.832 [0.818, 0.859]
cross      | 0.223 [0.069, 0.343] | 82.5 [72.7, 94.0] | 0.823 [0.728, 0.945] | 0.823 [0.728, 0.945]
all 10 wrong % 0.338 | any wrong % 0.997 | 10-member mean_score err % 0.622
-- VAL
pair group | class: disagree % | class: P(j wrong|i wrong) % | class: phi | binary: phi
within_a   | 0.263 [0.213, 0.335] | 78.1 [70.8, 82.7] | 0.774 [0.711, 0.819] | 0.774 [0.711, 0.819]
within_b   | 0.222 [0.186, 0.247] | 81.6 [79.2, 84.3] | 0.811 [0.791, 0.840] | 0.811 [0.791, 0.840]
cross      | 0.224 [0.071, 0.332] | 81.4 [71.9, 94.6] | 0.809 [0.713, 0.940] | 0.809 [0.713, 0.940]
all 10 wrong % 0.298 | any wrong % 0.939 | 10-member mean_score err % 0.567
```


## Paper-claim audit (experiment-design, 04/12/2026)

**Candidate:** "The 5-member WNN ensemble does not beat its best member because member errors are highly
correlated. Most of the ensemble's residual error is on rows that every member misclassifies, so no combiner can
recover them."

**Verdict: NOT SAFE as worded. SAFE with the rewording below.** It rests on unswr, TEST · margin_val_cal ·
best_f1, n = 1 ensemble per recipe (E1 7691, GW1 7692), 158,426 TEST rows.

### 1. n and the comparator: "best member" is a TEST-picked best-of-5
The 0.005 pp gap is to the member that won on TEST, which is winner's-curse selection on the report partition. The
honest comparators are the member picked on VAL (stored VAL margin_val_cal F1) and the member mean:

```
recipe | ensemble F1 / FPR | VAL-picked member (VAL F1)         | Δ vs VAL pick (F1 / FPR) | member mean F1 | TEST-best member
E1     | 95.721 / 0.273    | 7679 (96.071) -> 95.667 / 0.337   | +0.054 / -0.064          | 95.631         | 7675 95.726
GW1    | 95.624 / 0.240    | 7671 (95.977) -> 95.579 / 0.278   | +0.045 / -0.038          | 95.602         | 7673 95.665
```

The comparison favours the ensemble with the same sign in both recipes, on F1 and on FPR. The effect is not
significant at the row level, though. Exact McNemar on TEST errors (fixed vs new, from the tables above) gives:
E1 vs 7679 203/177, p = 0.20; GW1 vs 7671 120/102, p = 0.25; E1 vs 7675 103/107, p = 0.84; GW1 vs 7673 123/121,
p = 0.95. So "does not beat its best member" is true only against a comparator that can't be deployed. The honest
statement is that the gain is marginal and indistinguishable from zero at N = 1 ensemble. Seed-to-seed variance of
the ensemble-minus-member gap is unmeasured. McNemar covers row sampling only, not member-seed resampling.
The ens_m2..m4 subset rows must not be quoted by TEST rank. Their TEST spread (E1 95.60–95.80) is the same size as
every effect here.

### 2. Causal wording and the bound
- "Because" does not follow. The overlap statistics are descriptive, and no arm varies diversity while holding
  member quality fixed. Write "consistent with". The cross-recipe phi (0.823 ≈ within-recipe) is also descriptive.
  It shows that recipe mixing did not add diversity here. It does not show that diversity would help.
- "No combiner can recover them" is false as worded. The all-5-wrong mass (0.367 of 0.620 pp, 59 %; GW1 68 %) is
  an exact bound only for combiners over the members' **hard decisions at their own VAL τ** (votes, any Boolean
  function of the 5 labels). The production ensemble itself is a **score-level** combiner (mean_score, re-τ on VAL),
  and score-level combiners (weighted means, stacking, a different τ) can flip all-wrong rows whose scores sit near
  τ. The bound must be scoped to decision-level combination.

### 3. Comparator for phi
No external phi benchmark is claimed, and none should be. Kuncheva & Whitaker (2003, *Machine Learning* 51:181–207)
define Q, ρ (phi), disagreement and double-fault. They do not give a universal "high" threshold, and Yule Q
saturates at rare error rates (0.999 here, uninformative). The defensible reference is **independence**. Under
independence P(j wrong | i wrong) ≈ P(j wrong) ≈ 0.63 % and all-5-wrong ≈ 1e-11 %. The observed values are 79.6 %
and 0.367 %, and that gap is comparator-free.

### 4. Contamination
Members and ensemble are calibrated on VAL (τ gates confirmed in the script). `vote_own_tau`, the oracle and the
TEST-best member are TEST-selected and are already marked. The TEST-best "best member" is the **one unmarked
contamination** in the candidate claim. The ens_m* subsets are a second risk if they are ranked on TEST. The
descriptive overlap statistics are computed on TEST but tune nothing, so they are clean.

### Recommended wording
"On UNSW-NB15 (held-out test split, validation-calibrated thresholds; one five-seed ensemble per recipe),
mean-score ensembling gave at most a marginal gain over the member selected on validation (+0.05 pp F1, −0.06 pp
FPR; second recipe +0.05 / −0.04), not significant at the row level (exact McNemar, p = 0.20 and 0.25). This is
consistent with strongly correlated member errors: when one member errs, another errs on the same row 80 % of the
time (pairwise φ = 0.79, vs 0.63 % expected under independence), and 59 % of the ensemble's errors fall on rows that
all five members misclassify at their calibrated operating points, which no vote over the members' decisions can
correct."

### What would make the causal "because" safe
A diversity ablation: hold member quality fixed and vary diversity (for example bagged or feature-subsampled
members vs seed-only members), with s = 3 ensembles per arm (s1–s3, interleaved), read on TEST · margin_val_cal
against the VAL-picked member. The claim is falsified if the low-phi arm shows no larger ensemble-minus-VAL-member
gain. Cost: about 15 additional member runs per arm plus the ensemble flows, at roughly unswr member wall time per run.
