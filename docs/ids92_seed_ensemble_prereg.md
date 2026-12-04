# IDS-92: fixed-rule seed ensemble of the AB models (unswr), preregistration

Status: **FROZEN** (Luiz 03/12/2026 ~21:30 EST; drafted ~19:30 EST). Plane story IDS-92. At freeze time nothing is
deployed or posted. No multi-member TEST number exists: the only ensemble-path TEST rows computed so far are the
1-member identity checks (GW 7669 and AB 7675 alone reproduce their stored rows), which are the members' own
published cells. Every change from here goes in a dated amendment at the end.

Origin: docs/ids90_gap_options.md §2 lever 2. Code: branch `ids-ensemble` (worktree ~/wnn-ids-ensemble,
327a1064), deploy note docs/ids90_ensemble_deploy.md on that branch. Build approved by Luiz 03/12 ~15:00 EST ("not
that confident on the size of the ensemble, but let's test anyway"); all sizes amended in 03/12 ~16:30 EST ("try
all the sizes").

Vocabulary follows CLAUDE.md: TRAIN = fit (each member's own GA + graft, already done); VAL = threshold calibration
only (each subset's `margin_val_cal` τ); TEST = report, touched once. "Size m" = members per subset; k stays folds,
s seeds.

## 1. Hypothesis

**What changes.** The decision function. Instead of one AB model, the per-class scores of m AB models from
different seeds are averaged (`mean_score`), then decoded by the same Rust call a single model uses
(`multiclass_modes_from_scores`), τ fitted on VAL for that subset. No member is retrained differently, selected,
weighted or pruned.

**Claim.** The AB seed models make partly independent errors (different connectivity from different GA seeds), so
averaging reduces variance and moves the decision boundary toward the Bayes boundary: F1 rises with m, at about the
same FPR.

**Evidence (all prior; none on AB).**
- IDS-62 TEST, ensemble vs mean single member: 80 b +0.042 (FPR −0.029), C +0.182 (FPR +0.025), 96 b +0.170
  (FPR +0.029).
- IDS-77 G5 VAL +0.080 over 3 E models (tuning evidence, never a result).
- Members today (TEST, best_f1 · margin_val_cal, stored cells):

| seed | flow | F1 % | FPR % | acc % | cells |
|---|---|---|---|---|---|
| r20421 | 7675 | 95.73 | 0.260 | 99.38 | 1.41 M |
| r20422 | 7677 | 95.60 | 0.236 | 99.37 | 1.41 M |
| r20423 | 7679 | 95.67 | 0.337 | 99.36 | 1.47 M |
| r20424 | 7681 | 95.56 | 0.262 | 99.36 | 1.30 M |
| r20425 | 7683 | 95.61 | 0.282 | 99.36 | 1.21 M |
| mean | | 95.631 | 0.275 | 99.37 | sum 6.80 M |

RF raw top-20: 95.81 ± 0.07 / FPR 0.288 / 1.16 M nodes. Gap from the mean member: −0.18 pp F1.

**Expected on TEST.** m = 5 at +0.04 to +0.18 pp over the mean member (about 95.67–95.81), F1 rising with m and
flattening by m = 4–5. **FPR is the risk**: IDS-62's two larger gains came with +0.025/+0.029 pp FPR, and one member
(r20423) already sits above the RF per-seed maximum. Information only; magnitude is not the gate.

**Not expected.** Mean TEST F1 > 95.81 at FPR ≤ 0.288 (beating RF raw). Possible at the top of the range, not
predicted.

## 2. Ensembles (sets)

| set | members (AB, one per seed) | seeds | when |
|---|---|---|---|
| **E1** | 7675, 7677, 7679, 7681, 7683 | r20421–25 | first flow, after deploy |
| **E2** | the five AB graft flows on hosts r20426–30 | r20426–30 | after the last of them completes (IDS-90 §3 / task "n=10 hosts") |

E1 and E2 share no member and no seed, so they are two independent replicates of the same procedure. Each set is
ONE flow that scores all 31 non-empty subsets (5 + 10 + 10 + 5 + 1).

**Tuning-seed note.** r20421–23 are the seeds the AB levers were designed on. That biases each member's own F1 (its
TEST cell is already published), not the ensemble GAIN over its members, which is what this prereg reads. E2 has no
tuning seed.

**GW sets (information only, open item 2).** The same two flows over the GW models (7669–7673; then GW r20426–30)
cost ~3 min each. Reported beside AB, never in the decision.

## 3. Frozen procedure

- **Members by rule.** For each flow in `ensemble_member_flows`: the final `best_f1` row of its last completed
  phase (for a graft-only flow, the graft winner); genome from that phase's checkpoint matched by `genome_hash`.
  VAL and TEST never select a member, a subset or a weight.
- **Train once.** Each member is retrained once from its own params (`ids_graft_*` dropped, search-only) through
  `IdsEvaluatorFactory.create`; its TRAIN / VAL / TEST K-vector scores are cached (`score_multiclass_sets`, Rust).
- **Fidelity gate (pre-TEST, automatic).** Decoded alone, each member must reproduce every stored TEST decode mode
  of its own flow exactly; otherwise the flow fails and nothing is read.
- **Combine.** `ensemble_combine = mean_score` (unweighted mean of the K-vector scores). Decode with
  `multiclass_modes_from_scores`: all modes; `margin_val_cal` τ fitted on THAT subset's VAL.
- **Output.** One `test_summaries` row per subset, `test_point final`, `genome_type ens_m<m>_<flows>`, footprint =
  sum of the subset's members. Report: `scripts/ids90_ensemble_sizes_report.py <flow>` (per m: mean ± SD over its
  subsets of TEST F1 / FPR / acc, VAL alongside and labelled VAL, cells). **No best-subset column, ever.**
- **Body.** E1 params = 7675's minus `ids_graft_*`, plus `ensemble_member_flows` = [7675, 7677, 7679, 7681, 7683]
  and `ensemble_combine = mean_score`; one experiment `{"phase_type": "ensemble", "experiment_type": "ensemble"}`
  (or `grid_search` before the dashboard rebuild, deploy note). E2 identical with the r20426–30 AB flows.
- **Code / wheel.** Python-only patch at worker ABI 34 (no Rust change); dashboard rebuild for the `ensemble`
  type labels. Deploy per docs/ids90_ensemble_deploy.md, at a worker-idle boundary, with the identity check
  before/after (17 live flows byte-identical).

## 4. Pre-TEST checks

All must pass before any multi-member TEST cell is read.
1. **Deploy identity.** `scripts/ids90_ensemble_identity_check.py` before and after the swap: byte-identical.
2. **Fidelity gate** (above): 5/5 members reproduce their stored rows on every mode; the 5 size-1 rows of the flow
   must equal the members' published AB cells.
3. **Count.** 31 rows (5/10/10/5/1 per m), each with the `ensemble` marker and summed footprint.

## 5. Primary metric and decision rule

**Primary cell (one per set).** TEST, `margin_val_cal`, macro F1 of the **m = 5 subset** (the full ensemble; one
pre-named cell, no choice). For set E: ΔF1_E = F1(ens m5) − mean over the 5 members of their own F1 (the m = 1
mean of the same flow); ΔFPR_E and ΔAcc_E likewise. Comparing against the best member would be best-of-N; never
done.

**Positive set.** ΔF1_E > 0 at stored full precision (ties are not positive).

**FPR guard (IDS-88/89 constants), per set.**
- **(F1)** ensemble m5 TEST FPR ≤ 0.288 % (RF raw top-20 mean).
- **(F2)** ΔFPR_E ≤ +0.033 pp.
- **(F3)** ensemble m5 TEST FPR ≤ 0.324 % (RF raw per-seed max, 0.3241682525100072). A breach routes to "Luiz
  decides", not NOT ADOPT.
- A gain with ΔFPR > 0 is reported as a Pareto move ("F1 +x at FPR +y"), never "better on FPR".

**Verdict.** (§9.1 as frozen: E1 and E2 BOTH fly regardless of E1's result; E1 alone never stops or adopts the
lever. The rules below are the pre-registered READING; Luiz decides with both sets' data in hand, and the full
31-subset data of both sets also serves the analysis of what happened and how to improve it.)
- **After E1 (n = 1 set), reading only.** Positive + F1–F3 + ΔAcc ≥ 0 → **EXTEND-eligible**; otherwise read as **NOT ADOPT-direction**
  (except "Luiz decides" when the only failures are ΔAcc < 0 or an F3 breach). Either way E2 flies when its
  members exist. No ADOPT on one set: one ensemble is one draw.
- **After E2 (n = 2 independent sets).** **ADOPT** = both sets positive, F1–F3 met on both, mean ΔAcc ≥ 0. "Luiz
  decides" as above. **NOT ADOPT** otherwise. Under no effect, 2/2 positive happens 1/4 of the time; this is a
  direction read, accepted because the prior evidence (IDS-62, 3/3 positive) is consistent and the lever has no
  search freedom.
- **ADOPT means:** the unswr WNN headline may be reported as "5-seed AB ensemble" BESIDE the single-model AB row,
  never replacing it, with its cell cost (§7).

**Size curve (information, not in the verdict).** Mean ± SD per m over its subsets (m = 2–4 subsets share members,
so the SD is descriptive, not a CI). Reported for Luiz's size question: where the curve flattens.

**Multiplicity.** One pre-named cell per set; the 30 other subsets and the 9 other decode modes are information.
GW sets do not enter.

## 6. Reported for every set

All 31 rows: TEST F1 / FPR / acc (margin_val_cal), VAL alongside (labelled VAL), summed cells; the per-m
mean ± SD table; the 5 size-1 rows vs the members' published cells (identity); all decode modes of the m = 5
subset (Pareto points platt/beta as information).

## 7. What will NOT be claimed

- Not "beats RF raw" unless both sets' m5 F1 > 95.81 at FPR ≤ 0.288.
- Not "smaller than RF": m = 5 is ~6.8 M cells vs RF raw's 1.16 M nodes (~5.9×). Every ensemble row carries its
  summed cells.
- Not a best subset, a best size, or a best decode mode (all would be best-of-N on TEST).
- No VAL number as a result.
- No transfer to unswt, cicids or ciciot; no claim about weighted, stacked or pruned ensembles.

## 8. Leakage notes

Members are fixed by rule (last phase's `best_f1` per flow), never by VAL or TEST (Luiz 22/11). VAL fits only each
subset's τ. TEST is read once per set. The members' own TEST cells are already published and are the m = 1
comparator, not a selection input. E2's members are chosen by the same rule on seeds no IDS-89 lever was designed
on.

## 9. Open items for Luiz — RESOLVED at freeze (Luiz 03/12 ~21:15–21:30 EST)

- **9.1 → both sets fly regardless** ("let's do e1 and e2 regardless and we decide with the data at hand then and
  also we have data to analyze what happened and how to improve it"). §5 amended in place before the freeze.
- **9.2 → YES**, GW sets as information only.
- **9.3 → option (a)**: swap at the 7684 → 7685 boundary, then post E1 (+ GW set) before GW26/AB26/H27.
- **9.4 → DEFERRED** to the E2 read ("maybe we'll discuss when the time arrives"). Until then §5's default
  stands: ensemble beside the single-model AB row, never replacing it.

Original wording, kept for the record:

1. **Decision rule**: E1 → EXTEND only, ADOPT needs E2 (recommended), or a "Luiz decides" read on E1 alone.
2. **GW sets as information** (recommended, ~3 min each), or AB only.
3. **Deploy window**: the worker queue is FIFO and never reordered: 7684 (host r20426, ~01:20 EST 04/12) →
   IDS-91 7685–7690 (~8–14 h) → GW26/AB26 + later hosts. Options: (a) swap at the 7684 → 7685 boundary (the
   worker restarts in seconds between flows), then post E1 (and the GW set) BEFORE GW26/AB26/H27 are posted,
   so FIFO runs it right after IDS-91 (recommended); or (b) swap at the next natural idle.
4. **Reporting if ADOPT**: ensemble row beside the single-model AB row (recommended), or ensemble as the unswr
   headline.
