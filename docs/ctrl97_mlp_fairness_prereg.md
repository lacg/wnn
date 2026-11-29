# CTRL-97 — MLP fairness: capped and DR-trained MLPs, the WNN DR counterpart, the latency curve (prereg, 29/11/2026)

Luiz approved this on 29/11. It follows the CTRL-96 audit (commit 1941c4d9, `logs/controller/ctrl96/`). On all-in, the
WNN-over-MLP gap is a **delay-margin cliff**. The MLP has 0 fails up to about 8 ms of fixed control latency and 500/500
fails at 12 ms. The WNN has 0/500 at 12 ms. The audit's two fixes were n=1, VAL units, mlpc s1 / mlpa s1:
- capped hidden activations (p99.5): 52.9 → 92.4 % stable;
- DR training: 85.2 %.

Those are tuning numbers. They are not reported anywhere, and nothing below is selected on them.

Everything here is scored ONCE on **TEST** (35 CF2.1 units 99990101..135 x 100 eps). Selection only ever touches VAL
(the 20 stage-select units of the paired run). The work is report-only, CPU, nice 15, with no src edit and no Rust
change.

## Claim under test

> **"The WNN tolerates control delay that breaks an equally-trained MLP."**

The question is whether this survives (i) capping the MLP's activations and (ii) giving the MLP domain randomisation
over the all-in ranges, with the WNN given the identical randomisation.

## Controllers (seeds 1-3)

| row | what | trained / built | pair |
|---|---|---|---|
| l2bnmi (base) | THE base (l2bnm + `--integral-leak 0.9995`, adopted 29/11) | flown (s1/s2 ABI 70, s3 ABI 73) | — |
| **l2bnmiz (DR)** | l2bnmi + the six DR flags below | NEW, `ctrl97/queue_iz.sh` | l2bnmi sN |
| l2bnm | the MLPs' pairing argv (the base until 28/11) | flown | — |
| MLP (a/b/c) raw | CTRL-84 heads: a 2×64, b 2×574 (= WNN 4 B/key), c 2×366 (= WNN compact) | `ctrl84/data/mlp<arm>_sN.npz` | l2bnm sN |
| **MLP (a/b/c) capped** | the SAME weights; every hidden activation capped at its in-range p99.5 | NEW, `ctrl97/mlp_cap.py` | raw sN |
| **MLP (a/b/c) DR** | retrained with the six DR flags, HP grid selected on VAL | NEW, `ctrl97/mlp_dr.py` | raw sN |
| MPCOF eq-info | row B = **THE comparator** (target, not a pairing partner) | cargo probe | — |
| PID | firmware cascade, est-fed (reference) | — | — |

**Base and pairing.** The base is now **l2bnmi**. The MLP pairing stays **l2bnm sN**: the CTRL-84 heads were trained,
VAL-selected and are flown on the l2bnm sN run's argv, plant, episodes, spec and thresholds. The capped heads are those
weights. The DR heads use that same argv, so their only change against raw is the training ranges. The WNN DR arm is
built on l2bnmi, as Luiz specified. So "DR MLP vs l2bnmiz" is cross-argv by exactly one flag (`--integral-leak 0.9995`,
the leak l2bnmi adds), and the prose says so wherever that comparison is made.

**How the comparison is presented.** The all-in table (`scripts/ctrl_seed_table.py --experiment all-in`, arms layout)
shows these rows, each with its per-seed values and its own mean (fails as Σ/10500), never as deltas:
- **WNN:** l2bnmi (base), l2bnmiz (DR) and l2bnm;
- **MLP:** raw, capped and DR for each of a/b/c;
- **references:** MPCOF eq-info on top, PID.

The equally-treated contrasts the read uses are:

| MLP variant | WNN counterpart | relation |
|---|---|---|
| raw | l2bnm | same argv, no DR |
| capped | l2bnm | the WNN needs no post-hoc fix; capping is the MLP's own repair |
| DR | l2bnmiz | same six flags, one-flag argv difference |

l2bnmi is shown as the base everywhere.

## Methods

1. **Capped (no retraining).** Each raw head flies itself (student-driven, `ram_controller.sample_student_features`)
   on its 5 TRAINING fold seeds (train_seed·100 + k), 48 eps each, under its own training conditions (nominal, the
   in-range plant). That gives 480,000 TRAIN feature rows. Layer-1 caps are the p99.5 of relu(layer 1). Layer-2 caps
   are the p99.5 of relu(layer 2) fed with the capped layer 1. min(relu(a), M) = relu(a) − relu(a − M), so the capped
   net is an EXACT doubled 2-hidden-layer ReLU net (the CTRL-96 construction): it flies through the same Rust MLP head
   and needs no Rust change. It is checked against numpy, max |d| ≤ 1e-3 (observed 3.6e-8 … 8.7e-8), else exit. No
   VAL or TEST unit is touched.
2. **DR-trained.** The CTRL-84 recipe (`ctrl84/mlp_baseline.py`) is kept: the same DAgger config, the same 5 CRN fold
   seeds accumulated, the same 8-config HP grid and the same VAL rule on the same 20 VAL units (fewest fails, then err,
   then steady). The one change is that the TRAINING EpisodeConfig carries the all-in ranges through the ABI-70
   training-only fields:
   `--train-motor-asym-range 0.64 1.00 --train-mass-jitter 0.38 --train-noise-scale 1.2 --train-motor-lag-range 0.16 0.24 --train-inertia-jitter 0.20 --train-latency-range 8 12`.
   A gate checks that phased_ga's own parser, applied to the paired argv plus these six flags, gives the identical
   fields. VAL is on the in-range preset, as the original MLPs and the WNN DR arm's stage-select (the flags are
   training-only). The fit runs on CPU, because the GPU belongs to the IDS worker.
   Known asymmetry: phased_ga also flies these ranges in its GA-search scoring pools. The MLP has no GA, so it has no
   such pools. The training rollouts get identical treatment.
3. **WNN DR (l2bnmiz).** The arm argv is the flown l2bnmi sN DEDUPED argv plus ONLY the six flags. The driver checks
   it with the fixed-text check and the ABI-73 resolver check: only the `train` tokens and the training-range keys
   move. The tag is `C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmiz_full_sN`. Runs go one at a
   time, after CTRL-95 is DONE (`ctrl97/wait_then_q97.sh`). After each END, `ctrl83/allin_after_end.sh` writes a
   `Q97 ALLIN` line and the latency curve writes a `Q97 CURVE` line.
4. **Latency curve.** Cells `allat<L>` are the all-in cell (Amendment 5 levels, T/W floor 1.44 + pool resampling)
   with the control latency FIXED at L ∈ {0, 2, 4, 6, 8, 10, 12} ms instead of U(8, 12). allat0 has no added delay.
   Each cell is 10 s and 35 TEST units x 100 eps. The cells are registered in-process (`ctrl97/common97.py`). They
   are scored by the unchanged all-in scorers: `ctrl93/long_score.py` (G1, G2 plant identity, G5 floor, steps) and,
   for row B, `ctrl93/rowb_long.py` (probe self-check). One added gate, G3L, checks that the latency level reached
   every captured scorer call. Controllers: l2bnmi s1-s3, l2bnmiz s1-s3 (after their ENDs), MLP a/b/c raw / capped / DR
   s1-s3, MPCOF eq-info and PID. Output: `python3 logs/controller/ctrl97/curve97.py` prints the table and writes
   `logs/controller/ctrl97/data/latency_curve.csv` for the figure.

In-range reference: every new MLP head is also scored on `nom` (`ctrl83/score_cell.py`, 2 s). Capping must not cost
in-range performance.

## Hypotheses (with mechanism)

- **H1 (cap).** The cliff is unbounded ReLU extrapolation. A delayed command lets the attitude error grow past the
  training range, hidden activations leave their training range, the command grows further, and the loop runs away.
  Capping bounds the gain outside the training range. Prediction: capped fails < raw fails on all-in for each arm on
  a majority of seeds, with nom unchanged (0 fails; err within print precision of raw).
- **H2 (DR MLP).** Latency 8-12 ms in training puts the delayed-loop states inside the training set. Prediction: DR
  fails < raw fails on all-in for each arm on a majority of seeds.
- **H3 (the claim).** The WNN's bounded lookup (finite thermometer alphabet, cells saturate) cannot extrapolate
  unboundedly, so it holds without either fix. Prediction: at equal treatment, the WNN has fewer all-in fails than
  every MLP variant and a larger delay margin.
- **H4 (WNN DR, report-only).** l2bnmiz vs l2bnmi is shown as values. It is not an adoption test (Luiz decides).

## Read

Primary experiment: **all-in at 10 s**. The whole vector (stable floored from fails / err / steady / pos / fails) is
shown as values. Fails is the axis the claim is about.

**Delay margin** of a controller-seed: the largest fixed L in the curve such that fails ≤ 35/3500 (1 %) at every
L′ ≤ L. A group's margin is the minimum over its seeds.

The claim **survives a variant** (capped, or DR) when, for EVERY MLP arm a/b/c, both of these hold:
- (i) on all-in 10 s, the WNN counterpart (capped → l2bnm; DR → l2bnmiz) has fewer total fails over s1-s3 than that
  MLP variant, AND fewer fails on a majority of seeds;
- (ii) on the curve, the WNN counterpart's delay margin ≥ the MLP variant's, and its fails at 12 ms are lower.

If (i) or (ii) fails for any arm, the claim is NOT stated in that form. The paper then states the narrower supported
version: "a naively trained MLP" (raw), or "an MLP without activation bounding" (if only capping closes it), or "the
WNN needs neither fix" (if both fixes close it but the WNN needed no repair). The arm(s) that closed the gap are named.

H1 and H2 are read per arm, with direction on a majority of seeds and no magnitude bar.

**MPCOF eq-info** is the comparator for every row: it is the target. Its curve row shows where a model-based
controller with the same information sits. It is not a pairing partner and not part of (i)/(ii).

n = 3: the read is directional. A survivor or a reversal goes to n = 5 on Luiz's word.

## Bookkeeping

- Driver lines in `logs/controller/ctrl48/runs.log`: `N97 MLP <id> all-in 10s ...` (each new MLP all-in score) and
  `Q97 ...` (WNN DR block).
- Caches:
  - all-in: `ctrl83/data/<id>__all__10s.json`;
  - nom: `ctrl83/data/<id>__nom.npz`;
  - curve: `ctrl97/data/curve/<id>__allat<L>__10s.{npz,json}`;
  - payloads: `ctrl97/data/mlp<arm>{cap,dr}_sN.npz` (+ `.json` / `__val.json`).
- Scoring queue: `ctrl97/jobs97.py` (lanes, claim files, max 3 tries per job, log `ctrl97/lanes.log`). DR training:
  `ctrl97/dr_lane.sh <seed>`.

## Amendment 1 (29/11/2026, at launch, before any read): capped (b) is BLOCKED

The Rust MLP head accepts hidden widths 1..=1024 (`ValueError: mlp head: hidden width 1148 outside 1..=1024`). The
exact cap doubles each hidden layer, so (b) 2×574 becomes 2×1148. Every other exact construction needs the same
doubling, and Luiz's brief rules out a Rust change ("if something needs Rust, stop and report"). The capped (b) payloads
are built (`ctrl97/data/mlpbcap_sN.npz`, exact) but are NOT scored: their jobs are marked blocked in
`ctrl97/data/claims/*.fail`. The table row "MLP (b) capped" stays empty.

Until Luiz rules on a width raise, the capped half of the read covers **arms a and c only**, and the prose says "for
the capped variant, (b) not tested". Everything else is unchanged: (b) raw and (b) DR are scored as planned.

The mlpacap_s1 all-in score was produced by the harness smoke test at launch. It is the same scorer call as the queued
job (cached, not re-run), and it was not looked at for any decision.

## Amendment 2 (29/11/2026 ~17:10 EST, after the l2bnmiz n=3 read): l2bnmiz goes to n = 5

Luiz, after seeing l2bnmiz s1-s3 on all-in 10 s (pos better 3/3, 0.279 m vs 0.538 m; err flat, 0.871 vs 0.864 deg; steady
lower 2/3; 0 fails / 10500): "yes" to n = 5. Runs l2bnmiz s4 and s5, same driver (`ctrl97/queue_iz.sh`,
`Q97_QUEUE="l2bnmiz:4 l2bnmiz:5"`), same six training flags, same checks. Reference of each argv = the FLOWN l2bnmi sN
of CTRL-98 (`..._a73_..._gt_l2bnmi_full_s{4,5}`), so they start only after CTRL-98 has logged its completion and no
controller runs (waiter `ctrl97/wait_then_iz45.sh`; a CTRL-98 abort or hold -> `Q97b HOLD`, nothing starts). Each END:
all-in 10 s + the latency curve, as for s1-s3. Read at n = 5: the same vector vs l2bnmi sN (err / steady / pos both
ways / fails), values shown; adoption is Luiz's call. The MLP rows stay at n = 3 (their seeds pair with s1-s3).

## Amendment 3 (29/11/2026 ~17:40 EST, before any flight): the stacked arm l2bnmpiz

Luiz: "agreed, let's stack a n=3 with it and if it goes well and closer to the others, line up an n=5 right after".
**l2bnmpiz** = l2bnmi + the six l2bnmiz domain-randomisation flags + the two l2bnmpi teacher flags
(`--teacher-privileged --teacher-drop-infeasible`). Hypothesis: l2bnmiz (randomised training plant) and l2bnmpi (labels
from a teacher that knows the true plant) reach the same position gain by different routes; with both, the privileged
teacher labels each randomised episode for ITS plant, so the gains may stack and the attitude cost of either may shrink.
Same driver (`ctrl97/queue_iz.sh`), same checks; the resolver must move ONLY the train/new66 tokens (as l2bnmiz) and
the priv token (as l2bnmpi). References = the flown l2bnmi sN. Starts after the l2bnmiz s4-s5 queue (waiter
`ctrl97/wait_then_pz.sh`). Each END: all-in 10 s + the latency curve.

**Auto-continue rule (fixed now, mechanical, `ctrl97/stack_rule.py`):** after s1-s3, fly s4 and s5 iff l2bnmpiz is no
worse than the WORSE of its two parents (l2bnmiz, l2bnmpi) on every column mean over s1-s3 (err, steady, pos all eps,
pos non-failed eps) AND its total fails <= the worse parent's total + 1. Otherwise it stops at n = 3 ('Q97c STOP').
Adoption is a separate decision, Luiz's, on the whole vector vs l2bnmi.
