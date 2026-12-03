# IDS-91: graft on the E500 hosts (unswr), preregistration

Status: **DRAFT** (03/12/2026). Plane id IDS-91 is a **placeholder** until Luiz creates the story. Nothing is
posted. No IDS-91 TEST cell exists. Luiz freezes this document with the commit that replaces DRAFT with FROZEN;
after that, every change goes in a dated amendment at the end.

Origin: docs/ids90_gap_options.md §2 lever 1 ("GW graft on the E500 hosts"). Since then AB has been adopted as the
unswr graft recipe by Luiz's overrule (docs/ids89_t_graft_prereg.md, "Decision" section, 03/12/2026 ~15:00 EST).

Vocabulary follows CLAUDE.md: TRAIN = fit plus the 5-fold CV that selects the graft; VAL = threshold calibration
only; TEST = report, touched once.

## 1. Hypothesis

**What changes, and nothing else.** The host. The graft is applied to the IDS-79 E500 GA winners (cut E,
`max_neurons` 500, flows 7639–7641) instead of the IDS-70 E winners (`max_neurons` 250, flows 7591–7593). The graft
keys are the paired E-host graft flow's, verbatim; only `ids_graft_source_flow` points at the E500 flow. The E500
hosts differ from the E hosts in `max_neurons` only (checked 03/12: params diff = {max_neurons: 250 → 500} on all
three pairs).

**Claim.** The graft and the host size are complementary: the graft adds stratum-focused neurons, E500 adds
generic capacity. So graft-on-E500 beats graft-on-E at about the same FPR.

**Evidence (TEST, GA or graft best_f1 · margin_val_cal, macro F1, stored cells).**

| seed | E F1 / FPR | E500 F1 / FPR | E500 − E | GW on E | AB on E |
|---|---|---|---|---|---|
| r20421 | 95.3662 / 0.2776 | 95.5183 / 0.2822 | +0.152 | 95.6114 / 0.2330 | 95.7256 / 0.2599 |
| r20422 | 95.4661 / 0.2566 | 95.3963 / 0.2664 | −0.070 | 95.5931 / 0.2815 | 95.5952 / 0.2356 |
| r20423 | 95.2617 / 0.2697 | 95.2790 / 0.2927 | +0.017 | 95.5794 / 0.2776 | 95.6666 / 0.3373 |

E500 over E is +0.033 mean F1 at +0.015 FPR; the graft over E is about +0.25 (GW) and +0.30 (AB). Whether the two
add is the open question. IDS-77 G1 VAL +0.14 (tuning evidence, never a result) is the only prior on the sum.

**Expected on TEST, paired with the same seed's graft on E.** About 0 to +0.10 pp F1. **FPR is the risk**: two of
three E500 hosts already sit at or above RF raw's mean FPR (0.282, 0.293 vs 0.288), and AB on E has one seed above
0.324 (r20423). Information only; magnitude is not the gate.

**Not expected.** Mean TEST F1 > 95.81 (RF raw top-20). No single-model lever measured reaches it (IDS-90 §2).

## 2. Arms (recommendation, open item 1)

| arm | body | paired control (same seed, graft on E) | role |
|---|---|---|---|
| **AB500** | E500 source + IDS-89 AB graft keys (7675 / 7677 / 7679) | AB on E: 7675, 7677, 7679 | **primary** (the adopted recipe) |
| GW500 | E500 source + IDS-88 GW graft keys (7669 / 7670 / 7671) | GW on E: 7669, 7670, 7671 | secondary (hedge) |
| E500 | GA Neurons checkpoint of the source | — | reported, not in the decision |

**Recommendation: fly both, decide on AB500.** AB is the adopted recipe, so "does E500 help under the recipe we
ship" is the AB500 vs AB comparison. GW500 is cheap (~1 h a flow) and keeps the answer usable if the AB n = 10
confirmation read (IDS-89 Amendment 1) comes back "sign does not hold" and Luiz reverts to GW. Only AB500 enters
the decision; GW500 is reported as information, so there is no multiplicity cost to the rule. If Luiz prefers one
arm, fly AB500 only.

## 3. Frozen procedure

- **Bodies.** E500 source params verbatim outside `ids_graft_*` (seed included), plus the paired graft flow's
  `ids_graft_*` keys verbatim, with `ids_graft_source_flow` = the E500 flow. One experiment: the graft phase.
  The queue script (to be written, modelled on `scripts/ids89_queue_t_graft_flows.py`) refuses a body unless its
  graft keys differ from the paired flow's by exactly `ids_graft_source_flow`, and its host keys equal the E500
  source's.
- **q ladder unchanged** (S [0, 16, 32, 64, 100] + fine pass, T [0, 32, 64]). Note: q counts neurons, so on a
  ~490-per-cluster host Σq = 100 replaces about 20 % of a cluster, not about 40 % as on E. Keeping q verbatim is
  what "only the host changes" means; scaling q would be a second lever (open item 3).
- **Victims, draws, selection** (one_se, fpr_margin 0.00033), refit, VAL recalibration of all 7 modes, and the
  TEST read from the graft checkpoint's `test_summaries`: the IDS-86/88/89 path, unchanged.
- **Wheel.** Worker ABI 34 (the mixed-width > 64 b fix, ≥ 32) is deployed; AB's narrow T (32–64) inside an 80 b
  host cluster is the IDS-89 case, pinned by `mixed_width_wide_tests`. No code change, no wheel change.

## 4. Hosts, seeds, n, cost

| seed | E500 source | AB500 | GW500 | paired AB on E | paired GW on E |
|---|---|---|---|---|---|
| r20421 (tuning) | 7639 | graft-only | graft-only | 7675 | 7669 |
| r20422 (tuning) | 7640 | graft-only | graft-only | 7677 | 7670 |
| r20423 (tuning) | 7641 | graft-only | graft-only | 7679 | 7671 |

**All three seeds are tuning seeds.** The AB levers came from analyses of the r20421–23 GW genomes, and E500 exists
only on these seeds. A fresh-seed replication needs new E500 hosts (each E500 flow took 20.7–24.5 h in the DB).
So the n = 3 read cannot ADOPT on its own (§6); open item 2.

**Cost.** AB on E took 1.04–1.44 h a flow, GW 0.34–0.53 h. E500 hosts carry about twice the neurons, so training per
candidate roughly doubles: AB500 about 2–3.5 h, GW500 about 0.7–1.2 h a flow (the dry run measured ~19 s per candidate over 5 folds on a
7639 genome, sharing the machine with flow 7684). Three seeds, both arms: about 8–14 h.

**Cells (disclosure).** E500 hosts are 2.609 / 2.637 / 2.629 M logical cells (GA best_f1, DB). A graft replaces
neurons, it does not add them, so graft-on-E500 stays about **2.6 M cells**, against 1.27–1.47 M for GW/AB on E and
RF raw top-20's 1.16 M nodes. Any adopt is reported with this cost; it weakens the "smaller than RF" claim to
"about 2.2× RF raw's node count".

## 5. Pre-TEST checks

All must pass before any IDS-91 TEST cell is read.

0. **TRAIN-only acceptance dry run (run 03/12/2026, see the record at the end).** `scripts/ids91_graft_dry_run.py`
   builds the IDS-91 body, validates it (KNOWN_PARAMS, `check_graft_phase` at ABI 34, GraftSettings incl.
   Σq < max_neurons 500, verbatim host vs the E500 source), loads the E500 GA winners through
   `GraftSourceLoader`, and runs a **reduced** graft search (the arm's map, pool, anchors, bit rule, replace rule,
   select and quota; one width per stratum, q ∈ {0, 32}, grid) with 5-fold TRAIN CV and the full-TRAIN refit.
   VAL dropped, TEST replaced by two TRAIN rows, nothing written. Its picks are an acceptance check, never a
   result, and they do not inform any choice here.
1. **Pool hashes.** Each flow's full-TRAIN refit pools equal the strata_v2wide pins S f28c719bf1e21277 /
   T efd86e1d1f59903b (pools depend on TRAIN and the map, not on the host).
2. **Source identity.** The 5 GA-winner hashes loaded equal the E500 flow's stored test-row hashes.
3. **Deploy check.** The queue script validates all bodies on the worker's tree.

## 6. Primary metric and decision rule

**Primary cell.** TEST, best_f1 source · margin_val_cal, macro F1, from the graft checkpoint. For AB500:
dF1_s = F1(AB500, s) − F1(AB on E, s); dFPR_s, dAcc_s likewise. Positive = dF1 > 0 at full precision; ties not
positive.

**FPR guard (IDS-88/89 verbatim).**
- **(F1)** AB500 mean TEST FPR ≤ 0.288 %, and no more than one seed above 0.288 %.
- **(F2)** Mean paired dFPR (AB500 − AB) ≤ +0.033 pp.
- **(F3)** No AB500 seed above 0.324 % (RF raw top-20 per-seed maximum, 0.3241682525100072). A breach routes to
  "Luiz decides", not NOT ADOPT.
- A gain with mean dFPR > 0 is reported as a Pareto move, never "better on FPR".

**Verdict at n = 3 (tuning seeds only).**
- **EXTEND-eligible**: 3/3 positive, mean dF1 > 0, F1–F3 met, mean dAcc ≥ 0. EXTEND = new E500 hosts at two fresh
  seeds (proposed r20424, r20425: the paired AB on E already exists there, 7681 / 7683, and GW 7672 / 7673) and
  AB500 on them; then the IDS-88/89 n = 5 rule applies unchanged (≥ 4/5 incl. both fresh, mean dF1 > 0,
  F1–F3, dAcc ≥ 0 → ADOPT; EXTEND/“Luiz decides”/NOT ADOPT as IDS-89 §6).
- **Luiz decides**: 3/3 positive and mean dF1 > 0 with the only failures dAcc < 0 or an F3 breach.
- **NOT ADOPT** otherwise (any non-positive seed, mean dF1 ≤ 0, or an F1/F2 breach). AB on E stays.

There is **no ADOPT at n = 3**: three tuning seeds are not a replication. Under no effect, 3/3 positive happens
1/8 of the time.

**GW500** is reported per seed against GW on E with the same columns and guard status, information only.

**Reported for every seed:** picks per source (W_S q_S / W_T q_T or baseline), each pick's CV mean and the paired
E-host pick's, all 7 threshold modes (the 10 margin/argmax decode modes of a 2-cluster flow), F1/FPR/acc, cells,
and the E500 GA row. Pareto points (platt/beta) are information; the primary cell is never replaced by another.

## 7. What will NOT be claimed

- Not "beats RF raw" unless mean TEST F1 > 95.81 at FPR ≤ 0.288 at the decision n.
- Not "smaller than RF": ~2.6 M cells vs 1.16 M nodes.
- Not a GA result: the arm is "E500 plus a post-GA graft".
- No VAL or CV number as a result; never the best of the 7 × n TEST cells.
- No attribution of a gain to host size vs graft interaction beyond the paired comparison.
- No transfer to unswt, cicids or ciciot.

## 8. Leakage notes

TRAIN only: pools, quota bits, victims, draws, the (W, q) selection and the refit. VAL only recalibrates the 7
modes after the refit (Luiz 22/11). The E500 hosts' GA used 5-fold CV on TRAIN (IDS-79). The E500 TEST cells
(table §1) were read on 28/11–01/12 and motivated this lever (IDS-90 §2); they are context, not a selection input.

## 9. Open items for Luiz

**Decided by Luiz 03/12/2026 ~16:10 EST:** (1) AB500 primary, GW500 information only; (2) fly the 3 tuning hosts
(7639-7641) first, decide on fresh E500 hosts after; (3) q ladder verbatim; (4) queue after host r20426 (flow 7684).
(5) still open: the Plane story must be created FIRST and its real id replaces "IDS-91" everywhere (Luiz: no
placeholders). Status stays DRAFT until then.

1. **Arms**: AB500 primary + GW500 secondary (recommended), or AB500 only.
2. **n**: accept that n = 3 (tuning seeds) can only EXTEND, with fresh E500 hosts at r20424/25 (~45 h of worker
   time) as the path to a decision; or accept a "Luiz decides" read at n = 3.
3. **q ladder**: verbatim (recommended: only the host changes) vs scaled to the ~2× cluster size.
4. **Queue position**: IDS-90 §3 puts this after H r20426 (flow 7684, running) and before GW26/AB26.
5. Create the Plane story (IDS-91 placeholder).

## Dry-run record

Check 0, run 03/12/2026 ~14:40–14:50 EST on the main tree (5dbcd52e + this script), TRAIN only, `nice 10`,
`RAYON_NUM_THREADS=4`, while the worker ran flow 7684. Command:
`PYTHONPATH=src/wnn python scripts/ids91_graft_dry_run.py --seed 20421 --arm AB` (reduced search: S104 / T32,
q ∈ {0, 32}; T32 chosen so the narrow-in-80 b mix and the 6/6 quota are exercised on a 500-per-cluster host).
Log `logs/ids/ids91/dry_AB_20421_knee.txt`, provenance `logs/ids/ids91/dry_AB_20421_knee.json`.

```
[1] KNOWN_PARAMS, check_graft_phase@ABI34, GraftSettings (map strata_v2wide, source 7639, max_neurons 500,
    quota T {ct_src_dport_ltm 6, ct_srv_dst 6})                                         OK (full body and knee)
[2] GraftSourceLoader 7639: GA experiment 17155, 57 genomes, ~475-487 neurons/cluster
    (max 500), paired test-row hashes loaded; worker ABI unstamped (pre-stamping flow)   OK
    quota availability (5 folds + full TRAIN): ct_src_dport_ltm 10, ct_srv_dst 13-14    (n = 6 reachable)
    pools full TRAIN S f28c719bf1e21277 / T efd86e1d1f59903b                            MATCH the pins
[3] 4 distinct sources x 4 candidates x 5 folds trained + scored, winner refit on
    full TRAIN, 975-neuron genomes, 307 s, no error                                    OK
```

**Result: PASS. The graft phase accepts the 500-per-cluster E500 hosts** (body validation, source load, mixed
T32-in-80 b training, quota draw, CV and refit). The CV picks of this reduced search are an acceptance check only;
they are not reported and did not inform any choice in this document. GW's path differs only by T width 80 and
no quota, both already covered by IDS-88 on E hosts; a GW knee run was not needed.
