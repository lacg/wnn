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
