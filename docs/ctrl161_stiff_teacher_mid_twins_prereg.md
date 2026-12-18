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

## n=3 read (18/12/2026 00:00 EST)

All-in (stable / err / steady / pos / fails | T=3.5 track succ), TEST, mocap:

| seed | TWTMMW2 | TWTMM (base) | TWTMW2 |
|---|---|---|---|
| s1 | 100 / 1.613 / 1.103 / 0.084 / 0 \| 99.5 | 100 / 1.040 / 0.823 / 0.142 / 0 \| 99.9 | 99.97 / 2.097 / 1.781 / 0.096 / 1 \| 98.9 |
| s2 | 100 / 1.362 / 0.956 / 0.113 / 0 \| 99.5 | 100 / 0.945 / 0.663 / 0.146 / 0 \| 99.9 | 99.97 / 1.570 / 1.087 / 0.126 / 1 \| 99.5 |
| s3 | 100 / 1.543 / 1.064 / 0.104 / 0 \| 99.9 | 100 / 1.252 / 1.087 / 0.182 / 0 \| 96.3 | 100 / 1.274 / 0.714 / 0.121 / 0 \| 99.8 |

Vs TWTMM: hold pos better 3/3, track RMSExy better 3/3 at every T, hold err worse 3/3, steady worse 2/3, T=3.5 succ lower 2/3 and
track err at T=3.5 higher (10.5 vs 7.7 deg): a trade-off. Vs TWTMW2: pos better 3/3, err / steady better 2/3, fails 0 vs 2,
T=3.5 succ better 2/3 and 1 tie. Neither refutation fired (err / steady below TWTMW2 on 2/3, pos below TWTMM on 3/3).

## Ruling 1 + Amendment 1 — contender, n=5 (Luiz 18/12/2026 ~07:00 EST)

Luiz: "not sure on not adopted yet, I agree it is a trade off, but I also agree it is a replacement for the contender, let's make it
n=5 as well for now".

- **TWTMMW2 replaces TWTMW2 as the contender.** TWTMW2 = the previous contender.
- **Base ruling deferred to n=5**: the base stays TWTMM until then. No not-adopt is recorded.
- TWTMMW2 flies s4, s5 (TWTMM and TWTMW2 s4/s5 already flew), built from the flown TWTMM s1 recipe with `--base-seed 31337000+s`,
  same flags / ABI 102 / lineage verdict. Spec `experiments/controller/ctrl161_n5.toml`, 'C161X' lines. Queue: after C159Q.
- **Unchanged:** the read and the decision rule, now on n=5, paired vs TWTMM s1..s5 with TWTMW2 s1..s5 beside it.
