# CTRL-161: the stiff teacher (2 rad/s) on the mid-twin base — preregistration (17/12/2026)

**Status: FROZEN 17/12/2026 ~14:25 EST — Luiz 17/12 ~14:10 EST: "I agree" to flying TWTMM with the 2 rad/s teacher at n=3, paired against
both TWTMM and TWTMW2.** Plane CTRL-161 (5e4247d6-2f56-4c4d-8a13-a36aefb0c046). Spec `experiments/controller/ctrl161.toml`, 'C161Q' lines.

## Why

Luiz asked whether it is easier to improve the attitude from TWTMW2 or the position from TWTMM. TWTMW2 was built on TWTM before the mid
twins existed, so the two levers have never flown together. Hold, TEST means over s1..s5:

| arm | teacher omega | mid twins | err deg | steady deg | pos m |
|---|---|---|---|---|---|
| TWTM | 1 | no | 1.531 | 1.288 | 0.175 |
| TWTMM (base) | 1 | yes | 1.094 | 0.864 | 0.164 |
| TWTMW2 (contender) | 2 | no | 1.641 | 1.172 | 0.118 |

- From TWTMM, position has little room: MPCOF eq-info tuned flies the same 1 rad/s position law and gets 0.150 m.
- From TWTMW2, the missing lever (mid twins) took 0.44 deg of err and 0.42 deg of steady off TWTM.

## Arm

| arm | registry arm | flags vs TWTMM | hypothesis |
|---|---|---|---|
| TWTMMW2 | `l2bnmp_mocap_trpl2h5otb10twtmmw2` | `--teacher-pos-omega 2 --train-err-ref teacher` | The two levers act on different things (the teacher's position law; the student's attitude / gyro resolution), so one student gets both gains. |

One lever vs TWTMM (the CTRL-152 pair, D1 option B: the teacher and the training reference move together). Vs TWTMW2 the difference is
`--obs-mid-twins gyro=0.026:0.8,att=0.00785:0.0436`. 41 rows, 256 neurons, 24 bits. No new code, controller ABI 102.

## Predictions

- Hold pos down vs TWTMM on 3/3 seeds, near TWTMW2 (0.118 m). Track RMSExy down at T = 15 / 5.5 / 3.5 on 3/3.
- Hold err and steady down vs TWTMW2 on 3/3 seeds. Vs TWTMM, err may stay slightly higher: the read keeps the 1 rad/s reference, which
  charges a faster return (the declared cost of CTRL-152 section 4.5). The own-law column is read beside it.
- T = 3.5 succ no worse than TWTMM. This is the main risk: track err at T = 3.5 is 10.58 deg on TWTMW2 and 7.73 deg on TWTMM.

**Would refute:** hold err / steady not below TWTMW2 on at least 2/3 seeds (the mid twins do not help under the stiff teacher), or hold pos
not below TWTMM on at least 2/3 (the stiff teacher does not transmit with the extra rows).

## Decision rule

ADOPT = consistently better in the expected direction on the whole vector, no magnitude bar, judged by Luiz. Paired vs TWTMM sN (the base),
with TWTMW2 sN beside it. A T = 3.5 loss is weighed, not a veto. n=3 first, n=5 if ambiguous.

## Setup

- s1..s3, `--num-eval-folds 5`, built from the flown TWTMM sN recipe. The lineage determinism gate replays TWTMM s1 on ABI 102.
- Scoring: the standard stages plus the own-law reads (`track:all+own`, `track:nom+own`, `allin+own`), as CTRL-152.
- Queue: after C158R (TWTMMP), before C159Q. C159Q tunes genome selection on TWTMM and would need redoing if this arm became the base.
- ETA 3 runs x ~2.1 h.
