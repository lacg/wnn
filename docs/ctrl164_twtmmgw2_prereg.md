# CTRL-164: the stiff teacher (2 rad/s) on the base TWTMMG — preregistration (19/12/2026)

**Status: FROZEN 19/12/2026 ~19:00 EST — Luiz 19/12 ~18:30 EST: queue CTRL-164 right after tonight's macOS restart.**
Plane CTRL-164 (c1b008a3-c57c-40b5-816f-5656a6d3d137). Spec `experiments/controller/ctrl164.toml`, 'C164Q' lines.

## Why

TWTMMG (CTRL-159 A1, ADOPTED 19/12 at n=5) is the base. TWTMMW2 (CTRL-161, the contender) is TWTMM + the stiff teacher: it closes most
of the tracking gap to B88 MPCOF tuned but holds worse. The hold gate (`--select-hold gate`) and the stiff teacher have never flown
together. TEST, mocap, means over s1..s5 (tick table 19/12):

| arm | all-in err deg | steady deg | pos m | fails | track RMSExy m T=15 / 5.5 / 3.5 | T=3.5 succ % |
|---|---|---|---|---|---|---|
| TWTMMG (base) | 1.043 | 0.781 | 0.162 | 0/17500 | 0.155 / 0.259 / 0.313 | 99.5 |
| TWTMMW2 (contender) | 1.468 | 1.024 | 0.104 | 4/17500 | 0.054 / 0.115 / 0.148 | 99.4 |
| B88 MPCOF tuned (ref.) | 0.432 | 0.313 | 0.150 | 0/3500 | 0.058 / 0.084 / 0.130 | 99.5 |

The 19/12 gap analysis: the student realises about 1/3 of the teacher's tracking gain, so a 2 rad/s teacher lands the student near the
1 rad/s law's tracking. MPCOF itself pays about +0.27 deg of err in t < 2 s when it flies omega 2 (a faster return is charged by the
1 rad/s read reference).

## Arm

| arm | registry arm | flags vs TWTMMG | hypothesis |
|---|---|---|---|
| TWTMMGW2 | `l2bnmp_mocap_trpl2h5otb10twtmmgw2` | `--teacher-pos-omega 2 --train-err-ref teacher` | The stiff teacher pre-compensates the student's ~3x tracking-gain shortfall while the hold gate vetoes W2's wobbly holders, so tracking lands near TWTMMW2 and hold steady near TWTMMG. |

Exactly the CTRL-161 delta (D1 option B: the teacher and the training reference move together), applied to the base. Vs TWTMMW2 the
difference is `--select-hold gate`. No new code, controller ABI 102, the same `HEAD:src/wnn/control` (d74cb766) TWTMMG flew on, so the
lineage is mode "tree" (no determinism gate).

## Predictions (expected values)

- Track RMSExy near TWTMMW2 (0.054 / 0.115 / 0.148 m at T = 15 / 5.5 / 3.5), below TWTMMG on 3/3 seeds at every T.
- Hold pos below TWTMMG on 3/3, near TWTMMW2 (0.104 m).
- Hold err about 1.2-1.4 deg (uncertain): above TWTMMG (the 1 rad/s read charges the faster return, cf. MPCOF +0.27 deg at omega 2),
  below TWTMMW2 if the gate vetoes its wobbly holders. Steady nearer TWTMMG (0.781) than TWTMMW2 (1.024).
- T = 3.5 succ no worse than TWTMMG (99.5). Risk: track err at T = 3.5 is 10.44 deg on TWTMMW2 vs 7.16 on TWTMMG.

**Would refute:** track RMSExy not below TWTMMG on at least 2/3 seeds (the gate cancels the stiff teacher's position gain), or hold
steady not below TWTMMW2 sN on at least 2/3 (the gate does not rescue W2's hold).

## The read and the decision rule

- The standard all-in table + mocap and the figure-8 track (T = 15 / 5.5 / 3.5), TEST only (35 CF2.1 units), the whole vector
  (err / stable / steady / pos / fails, RMSExy, succ, track err).
- Pairing: paired vs TWTMMG sN (the base); TWTMMW2 sN beside it (the contender).
- ADOPT = consistently better in the expected direction on the whole vector, no magnitude bar, judged by Luiz. A T = 3.5 loss is weighed,
  not a veto. n=3 first, n=5 if ambiguous.

## Setup and cost

- s1..s3, `--num-eval-folds 5`, each built from the flown TWTMMG sN (C159Q) with only the two flags added; every TWTMMG invariant kept.
- Scoring stages = the parent's: `track:all`, `track:nom`, `allin`, `allin_pos`, `probe`, `sat`, `sat_pair`, `satobs`, `hold_trace`.
- Cost ~2.6 h per seed (TWTMMG walls 155-164 min with the un-batched VAL hold gate; CTRL-163 has not landed), ~7.8 h for n=3.
- Queue: C164Q, after tonight's macOS restart; one controller run at a time beside the IDS worker.

## Amendment 1 (19/12/2026, before launch)
Scoring adds the own-teacher-law columns (track:all+own, track:nom+own, allin+own), as CTRL-161 TWTMMW2 scored them, so the pair vs TWTMMW2 is like-for-like. No change to the arm or the read.
