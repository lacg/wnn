# CTRL-158: the TWTMW2 "standing tilt bias" is a standing POSITION offset — e_x/e_y mid twins — preregistration (14/12/2026)

**Status: FROZEN 14/12/2026 20:30 EST — Luiz 14/12 ~19:30 EST: "let's try all of these" (the four CTRL-154 levers); the
parent rule below is declared before the CTRL-152 n=5 verdict exists.** Plane CTRL-158
(b7b48557-09f9-4dae-8ba1-a77ab3d0cc44). Specs `experiments/controller/ctrl158.toml` (parent TWTMW2) and
`ctrl158_twtm.toml` (parent TWTM); 'C158Q' lines; exactly one flies.

## The cheap probe (done, train-side traces only)

Data: CTRL-154 hold traces `logs/controller/ctrl154/data/traces/*.npz` (TWTMW2 s1-s3 and TWTM s1-s3, the pre-named units
and episodes of the CTRL-154 decomposition), steady window t >= 8 s.

- **It is not a tilt.** The mean TRUE tilt is 0.08-0.12 deg on every seed. What reads as a standing tilt is the G5
  reference's `omega^2 e / g` term seeing a standing position error e: at omega = 2 rad/s, 25 mm -> 0.58 deg.
- **The position offset:** TWTMW2 s1 / s2 / s3 = 24 / 33 / 24 mm (teacher at omega 2: 9.5 mm; TWTM at omega 1: 52-67 mm).
- **A student property:** the offset VECTOR is identical on all 6 units within a seed and differs between seeds:
  s1 (-7, +22), s2 (+30, -13), s3 (-15, -16) mm. Not the plant (units differ), not the teacher (same teacher).
- **Where it sits:** inside the second-ring quantile bin of e_x / e_y (e.g. W2 s2 e_x cuts ... -0.041, -0.0087, -0.0013,
  0.0054, 0.0143, 0.057 ...): between ~14 and ~57 mm the student reads one code, so a standing error there is invisible.
- Prior: the position integral (`--obs-pos-err-xy-i`) was NOT ADOPTED twice (CTRL-131 OI; CTRL-148 TWTMI "worse almost
  everywhere"). That excludes the integral lever; resolution is the untried one.

## Arm

| arm | registry arm | flags vs parent | hypothesis |
|---|---|---|---|
| W2P (or TWTMP) | `l2bnmp_mocap_trpl2h5otb10twtmw2p` (`..twtmp`) | `--obs-mid-twins pos=0.008:0.06` (CTRL-157's flag, group pos: e_x_m, e_y_m with cuts +-11.2 / 15.7 / 21.9 / 30.7 / 42.9 mm) | The standing hold offset is a dead zone of the e_x / e_y ladder's second ring; giving the student cuts inside 8-60 mm lets it see (and the teacher's label correct) a 15-35 mm error, so the offset and the apparent tilt fall. |

37 -> 39 rows (parent 37), 390 bits, 256 neurons, 24 bits.

## Parent rule (DECLARED now; evaluated at launch from Luiz's CTRL-152 n=5 ruling)

- CTRL-152 TWTMW2 **ADOPTED** -> `ctrl158.toml`: parent TWTMW2 sN, arm W2P. Judged vs TWTMW2 sN.
- CTRL-152 **NOT ADOPTED** -> `ctrl158_twtm.toml`: parent TWTM sN, arm TWTMP. The offset exists on TWTM too (52-67 mm, the
  third ring), so the lever is the same question on the base Luiz kept.
- No ruling by the time C156Q ends -> the launcher stops ('!!' line) and waits for the marker; nothing is guessed.
  The ruling is recorded as `logs/controller/ctrl152/W2_ADOPTED` (adopted) or `logs/controller/ctrl152/W2_NOT_ADOPTED`.

## Decision rule

ADOPT = consistently better in the expected direction on the whole vector (hold all-in + mocap: err / stable / steady,
succ %, hold pos; track all + nom T = 15 / 5.5 / 3.5: succ %, RMSExy), no magnitude bar, judged by Luiz; a T=3.5 loss
decides against. n=3 first, n=5 if ambiguous.

**Predictions:** hold pos down 3/3 toward the teacher (W2 9.5 mm); the apparent tilt (hold err) down with it; track RMSExy
not worse. **Would refute:** hold pos unchanged while the winners wire e_x_m / e_y_m — then the offset is not a ladder
dead zone but a table bias (aliasing at the hold address), and CTRL-156's majority rule is the candidate.

## Setup

As CTRL-155; the lineage gate replays the parent's s1 (TWTMW2 ABI 99 when parent W2, else TWTM ABI 89). **ETA** 3 runs x
~1.95 h = ~6 h.

## Amendment (TWTMM parent) — conditional re-parent on TWTMM (Luiz 16/12/2026 ~11:05 EST; before any run of this story)

Asked "if TWTMM becomes the base, should TWTMV, TWTMP, TWTMG and TWTMF be rebuilt on it?", Luiz ruled: "yes".
TWTMM is at n=4 of 5 here and NOT adopted yet, so the rule is evaluated at launch from the ruling marker:

- `logs/controller/ctrl157/TWTMM_ADOPTED` exists -> `experiments/controller/ctrl158_twtmm.toml`: parent TWTMM sN, arm TWTMMP, judged paired
  vs TWTMM sN (flown s1..s3, ABI 101).
- no marker -> `experiments/controller/ctrl158_twtm.toml`, unchanged (parent TWTM sN).

Exactly one of the two flies, on 'C158Q' lines. TWTMM already carries the flag, so the pos group joins its value:
`--obs-mid-twins gyro=0.026:0.8,att=0.00785:0.0436,pos=0.008:0.06` (41 -> 43 rows, 430 bits). C158W (W2P on TWTMW2) is not affected.
Seeds, scoring, predictions and decision rule are unchanged. Lineage: the parent ABI is the flying ABI; the determinism gate
replays TWTMM s1 against the tree it flew from (c0ea9c0a0).

## Clarification — the T=3.5 line (Luiz 16/12/2026 ~13:20 EST, before any data)

"A T=3.5 loss decides against" is not a hard rule. A T=3.5 loss is weighed in the whole vector: its size, its consistency
over the seeds, and what improves against it (CTRL-157 ruling). Luiz judges.

## Amendment 2 — TWTMMP re-flight on ABI 102 (17/12/2026, before any data on this arm)

C158Q launched TWTMMP s1..s3 at 03:07 EST on 17/12 and all three ended rc=1 about 22 s after START, at the first grid score:
43 rows x window 4 = 172 floats exceeds the Metal rollout ring (168), and the evaluator refuses a device switch mid-run. Nothing
trained, nothing was scored, so nothing about the arm is known. CTRL-160 (controller ABI 102) raises the ring to 192 floats with
every existing path bit-identical. The re-flight is `experiments/controller/ctrl158_twtmm_a102.toml` on 'C158R' lines: the same arm,
flags, seeds, scoring, predictions and decision rule; the determinism gate replays TWTMM s1 (ABI 101) on ABI 102. C158W (W2P,
39 rows) is not affected.

## RULING — W2P NOT ADOPTED at n=3 (Luiz 17/12/2026)

W2P (parent TWTMW2) vs TWTMW2, s1 / s2 / s3: hold err 1.746 / 2.091 / 1.551 vs 2.097 / 1.570 / 1.274 deg; steady 1.137 / 1.777 / 1.046 vs
1.781 / 1.087 / 0.714 deg; pos 0.111 / 0.091 / 0.133 vs 0.096 / 0.126 / 0.121 m; fails 3 / 5 / 0 vs 1 / 1 / 0; T=3.5 succ 97.9 / 99.1 / 99.9
vs 98.9 / 99.5 / 99.8 %, RMSExyz 0.227 / 0.185 / 0.190 vs 0.184 / 0.174 / 0.195 m. Worse on 2 of 3 seeds in every column except fails
(worse 2, tied 1). TWTMMP (parent TWTMM, C158R) is a separate arm and is judged on its own read.

## RULING — TWTMMP NOT ADOPTED at n=3 (Luiz 17/12/2026)

TWTMMP (parent TWTMM, C158R, ABI 102) vs TWTMM, s1 / s2 / s3, 35 CF2.1 TEST units:

- Hold: pos, the lever's target, 0.171 / 0.149 / 0.236 vs 0.142 / 0.146 / 0.182 m (worse 3/3); err 0.970 / 1.578 / 1.280 vs
  1.040 / 0.945 / 1.252 deg (worse 2/3); steady 0.749 / 1.473 / 1.090 vs 0.823 / 0.663 / 1.087 deg (worse 2/3, s3 by 0.003);
  fails 0 / 2 / 0 vs 0 / 0 / 0.
- Track RMSExy: T=15 0.159 / 0.159 / 0.161 vs 0.133 / 0.156 / 0.139 m (worse 3/3); T=5.5 0.238 / 0.282 / 0.207 vs
  0.250 / 0.307 / 0.230 m (better 3/3); T=3.5 0.312 / 0.298 / 0.270 vs 0.337 / 0.315 / 0.349 m (better 3/3).
- Track succ: T=15 100.0 / 100.0 / 99.5 vs 100.0 / 100.0 / 100.0 %; T=3.5 99.7 / 98.8 / 99.5 vs 99.9 / 99.9 / 96.3 % (worse 2/3).

The finer e_x / e_y twins did not remove the standing hold offset. CTRL-158 is closed: neither W2P nor TWTMMP is adopted.
