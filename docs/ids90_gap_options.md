# IDS-90: next worker work for the unswr gap to RF raw (03/12/2026, proposal only)

Investigation only. No flow, code or DB change. TEST numbers are stored `test_summaries` cells (best_f1 ·
margin_val_cal, macro F1); VAL/TRAIN-CV numbers are tuning evidence, never results.

Gap now: RF raw top-20 95.81±0.07 / FPR 0.288. GW 95.602 / 0.260 (−0.21 F1, FPR headroom 0.028 pp).
AB 95.631 / 0.275 (−0.18).

## 1. AB vs GW at n = 10 (r20426-30)

**Flows per new seed** (A is not re-flown: NOT ADOPT, not EXTEND-eligible, prereg §6 step 3):

| # | flow | template | wall time (DB, completed−started) |
|---|---|---|---|
| H | E host + in-flow G graft | clone of 7654/7655, new seed | 9.65 / 12.47 h (E-only 7591-93: 11.38 / 10.25 / 14.70); mean of 5 = 11.7 h |
| GW | graft-only, src = H | IDS-88 (7669-73) | 0.34-0.53 h, mean 0.42 |
| AB | graft-only, src = H | IDS-89 (7675/77/79/81/83) | 1.04-1.44 h, mean 1.21 |

Per seed about 13.3 h; 5 seeds **about 67 h (range 55-83 h)**. Starting 03/12 14:10 EST, ETA about **06/12 09:00 EST**.
The hosts are dual-use: they give E, G and GW an n = 10 for paper statistics whatever AB does.

**What n = 10 can and cannot tell** (paired dF1 AB−GW, n = 5: +0.114, +0.002, +0.087, −0.004, −0.057):
- Mean +0.028, SD 0.071 (IDS-88 GW−G SD was 0.078: consistent).
- 95 % CI half-width: ±0.088 at n = 5, **±0.050 at n = 10**. Minimum detectable effect (80 % power, two-sided
  0.05): 0.117 at n = 5, **0.070 at n = 10**. Power at the observed +0.028: **0.21**. So n = 10 can rule out an
  effect ≥ ~0.08 pp, but cannot tell +0.03 from 0.
- P(both fresh seeds non-positive | no effect) = 0.25; | the observed effect (p ≈ 0.66 per seed) = 0.12. The 0/2
  is weak evidence either way. The pattern (3/3 tuning, 0/2 fresh) is what tuning-seed bias would give: the quota
  features came from analyses of the tuning genomes.
- Under the frozen n = 10 rule, fresh = r20424-30 and AB already has 0/2, so ≥ 5/7 fresh and ≥ 8/10 both mean
  **5/5 new seeds positive** (P = 0.03 if null, 0.12 at the observed effect). And r20423's F3 breach (0.337 >
  0.324) already stands, so **the best formal outcome at n = 10 is "Luiz decides", never ADOPT**.
- Even if real, +0.028 closes about 13 % of the gap and costs +0.015 pp mean FPR.
- IDS-89 closed NOT ADOPTED. An n = 10 run is a Luiz overrule. It needs a dated amendment that defines the read
  (mean ± CI, sign count, guard) before any r20426+ TEST cell is read. That goes to experiment-design.

## 2. Levers for the remaining ~0.18-0.21 pp (FPR must stay ≤ 0.288)

Where the gap is (`ids_graft_gap_to_rf_raw.md` §1b): Fuzzers-T +0.29 VAL / +0.33 TRAIN-CV (stable); Fuzzers-S,
partly closed by G/GW. Two thirds is the learner and one third the encoding (§1d).

| rank | lever | evidence | expected TEST | cost | code | leak risk |
|---|---|---|---|---|---|---|
| 1 | **GW graft on the E500 hosts** (graft-only, src 7639/7640/7641) | E500 vs E TEST +0.152/−0.070/+0.017 (mean +0.033, FPR +0.013); G1 VAL +0.14; GW over E +0.25 at 250 | 0 to +0.10; **FPR risk** (E500 FPR 0.282/0.266/0.293) | 3 × ~0.5-1 h | none, if the graft accepts 500-per-cluster hosts (TRAIN-only dry run first); 2.6M cells | none (TRAIN-CV selection) |
| 2 | **Fixed-rule seed ensemble of all GW models** (score mean, τ on VAL) | IDS-62 TEST over mean single: 80b +0.042 (FPR −0.029), C +0.182 (+0.025), 96b +0.170 (+0.029); IDS-77 G5 VAL +0.080 (3 E) | +0.04 to +0.18 (about 95.64-95.78); n = 1 ensemble (2 with disjoint n = 10 sets) | minutes per flow | ensemble phase in the worker (Python orchestration + existing Rust `multiclass_modes_from_scores`), KNOWN_PARAMS, worker restart; ~1 day | members fixed by rule, **no VAL member choice** (Luiz 22/11); 5× cells (~6.7M) weakens the size claim |
| 3 | AB n = 10 (§1) | +0.028 ± 0.05 | ≤ +0.03 | 67 h (shared hosts) | none | none |
| 4 | More cuts on dur/sbytes/Spkts/ct_srv_dst | encoding ceiling TRAIN-CV +0.063; realised share likely ≤ +0.03 | ≤ +0.03 | new encoder + 5 hosts ≈ 65 h | encoder config | cuts on TRAIN: clean |

**Do not queue (measured dead):**
- T capacity or width: A3 −0.15..+0.03; IDS-89 A 0/5.
- T-stratum specialist: probe E, T best +0.003 at FPR +0.04-0.07.
- Per-stratum τ: probe D, split-half −0.006..−0.049.
- Threshold-mode switch: val_cal is already the VAL optimum (IDS-77 §1b). A switch after the fact is best-of-N on
  TEST. Beta (GW 94.98 / 0.157) is a Pareto point, information only.
- θ, graded, asymmetric or abstaining readouts: they move along the curve at an FPR cost (Luiz 30/11).
- Fold rotation, GA connections, feature lists: these move the RF bar too.

**Honest bound.** No single-model lever measured reaches 95.81. The random-genome ceiling is about 95.80 on VAL,
where RF scores 96.23. Only the ensemble plausibly nears RF, and it pays in cells.

## 3. FIFO order from now

1. **H r20426** (E + G host): needs no decision, so it can start now.
2. **GW on E500 ×3**, once a mini-prereg is frozen and a TRAIN-only dry run passes (~2-3 h).
3. **GW26, AB26** (waiter after H26). Then H/GW/AB for r20427 → r20428 → r20429 → r20430. AB stays in only if
   Luiz confirms the overrule and the amendment is frozen. Otherwise post GW only (saves ~6 h).
4. **Ensemble flow(s)** after the code deploys at a worker-idle gap: one over GW r20421-25 and, at n = 10, one over
   r20426-30.
