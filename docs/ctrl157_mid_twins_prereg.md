# CTRL-157: finer innermost roll-error and gyro resolution — "mid twins" on TWTM — preregistration (14/12/2026)

**Status: FROZEN 14/12/2026 20:30 EST — Luiz 14/12 ~19:30 EST: "let's try all of these" (the four CTRL-154 levers).**
Plane CTRL-157 (580f7522-f74d-4c44-80ff-dbd2b8688058). Spec `experiments/controller/ctrl157.toml`, 'C157Q' lines.
Parent TWTM sN. Prior: CTRL-149 A1 (`--dense-inner-cuts`, the same NUMBER of cuts re-valued) NOT ADOPTED at n=5 (T=3.5
lost): moving cuts trades the range T=3.5 needs for hover resolution. This lever ADDS cuts instead.

## The lever: `--obs-mid-twins gyro=0.026:0.8,att=0.00785:0.0436` (NEW, controller ABI 101)

- A **mid twin** of a row is a copy of that row (the generic Rust twin copy that the CTRL-132 outer twins use) carrying a
  FIXED log-spaced ladder strictly inside (C, B): `bpf/2` magnitudes `C * (B/C)^(k/(h+1))`, k = 1..h, mirrored
  (`wnn/control/mid_twins.py`). The base row and its outer twin keep their cuts byte-identical.
- Groups: `gyro` -> gyro_x_m, gyro_y_m (rad/s); `att` -> roll_err_m, pitch_err_m (rad); `pos` -> e_x_m, e_y_m (m, CTRL-158).
- This arm: gyro cuts +-0.046 / 0.0815 / 0.144 / 0.255 / 0.452 rad/s between the dense_hold ladder's 0.026 and 0.80
  (today nothing between them); att cuts +-0.599 / 0.797 / 1.06 / 1.41 / 1.88 deg between the dense ladder's 0.45 deg and
  the first quantile cut (~2.5-3 deg; today that span is one bin).
- 37 -> 41 rows, 370 -> 410 thermometer bits, 256 neurons, 24 bits per neuron, same cross budget. The twin limit
  `MAX_TWINS` 12 -> 16 (9 outer + 4 mid = 13) and the Metal thread-private feature capacity 40 -> 48 (41 features; it
  would otherwise force the CPU fallback). Cells: unchanged per neuron (24-bit addresses); the receptive fields can now
  pick mid rows.

| arm | registry arm | flags vs TWTM | hypothesis |
|---|---|---|---|
| TWTMM | `l2bnmp_mocap_trpl2h5otb10twtmm` | `--obs-mid-twins gyro=0.026:0.8,att=0.00785:0.0436` | The hold limit cycle lives in the gap between the innermost dense cuts and the outer range (0.026-0.8 rad/s, 0.45 deg to the first quantile cut ~2.5-3 deg) where the attitude neurons see one code; extra cuts there let the table damp it while the inner and outer cuts T=3.5 needs stay put. |

## Decision rule

ADOPT = consistently better in the expected direction on the whole vector (hold all-in + mocap: err / stable / steady,
succ %; track all + nom T = 15 / 5.5 / 3.5), no magnitude bar, judged by Luiz; a T=3.5 loss decides against (the CTRL-149
bar). n=3 first, n=5 if ambiguous.

**Predictions:** hold steady and err down 3/3, hold_trace 1-10 Hz tilt term down; T=3.5 held (no cut moved).
**Would refute:** hold unchanged while the winners' receptive fields do wire the mid rows (address check, report-only) —
then resolution in that band is not what limits hover.

## Setup

As CTRL-155. **ETA** 3 runs x ~2.0 h (41 rows) = ~6 h.

## Tests (on the branch)

- cargo: `sixteen_twins_fit` (16 ok, 17 refused), `sixteen_twins_cpu_matches_gpu` (a 16-twin tracking student, CPU == GPU
  score), the capacity asserts (41 fits, 49 refused), full suite.
- `tests/controller_ctrl155_158_levers.py`: flag ON appends gyro_x_m, gyro_y_m, roll_err_m, pitch_err_m after every outer
  twin with exactly the MidTwins ladders, the 37 existing rows byte-identical; flag OFF identical across trees and wheels.

## Amendment 1 — n=5 (Luiz 16/12/2026 ~07:05 EST; s1/s2 scored, s3 not yet scored, before any s4/s5 data)

Luiz: "TWTMM goes to n=5 too, regardless of s3, so far, most likely new base as well". The extension does not depend on s3.
No adoption is made here: the base stays TWTM until the n=5 read.

The s1/s2 read, TWTMM vs TWTM on the same seed:
- Hold err 1.040 / 0.945 vs 1.053 / 1.468 deg; steady 0.823 / 0.663 vs 0.738 / 1.211 deg; pos 0.142 / 0.146 vs 0.152 / 0.198 m.
  Fails 0 / 0 vs 0 / 0.
- Track T=3.5: succ 99.9 / 99.9 vs 99.1 / 99.6 %; RMSExyz 0.347 / 0.332 vs 0.303 / 0.293 m (worse on both seeds).

**Extension:** TWTM s4/s5 already flew in C149X, so only TWTMM flies s4 and s5, each built from the flown TWTM s1 recipe with
`--base-seed 31337000+s` (`[parent] seed = 1`). Same flags, same ABI 101, same lineage verdict as C157Q. Spec
`experiments/controller/ctrl157_n5.toml`, 'C157X' lines. Queue: right after C157Q, before C156Q.

**Unchanged:** the read and the predictions, now on n=5, paired vs TWTM s1..s5, over the whole vector.

## Ruling — TWTMM ADOPTED as the base (Luiz 16/12/2026 ~13:00 EST, n=5)

TWTMM vs TWTM, means over s1..s5 (TEST, 35 CF2.1 units x 100 episodes per seed):

| read | TWTMM | TWTM |
|---|---|---|
| hold err / steady (deg) | 1.094 / 0.864 | 1.531 / 1.288 |
| hold pos (m), fails | 0.164, 0/17500 | 0.175, 0/17500 |
| track succ % (T = 15, 5.5, 3.5 s) | 100.0, 100.0, 98.9 | 99.7, 99.9, 98.6 |
| track RMSExyz m (T = 15, 5.5, 3.5 s) | 0.162, 0.260, 0.345 | 0.170, 0.243, 0.304 |
| track err deg (T = 15, 5.5, 3.5 s) | 1.430, 3.241, 7.728 | 1.740, 3.245, 7.836 |
| track steady deg (T = 15, 5.5, 3.5 s) | 1.501, 3.033, 7.359 | 1.810, 3.017, 7.482 |

**The line "a T=3.5 loss decides against" is not a hard rule (Luiz 16/12): it is one input to the whole-vector read.** T=3.5 RMSExyz is worse on 4 of 5 seeds, and the agent
recommended not adopting on that ground. Luiz judged the whole vector: clear win on hold, win on tracking attitude and
succ, loss only on track position at T = 5.5 and 3.5 s, "an overall improvement".

Consequences: TWTM is the previous base. CTRL-156 / 158 / 159 fly on TWTMM (TWTMMV, TWTMMP, TWTMMG, TWTMMF), as amended
before this ruling. W2P stays on TWTMW2. TWTML s4/s5 stay paired with TWTM, their parent.

Luiz on the T=3.5 loss: consistent and not insignificant, but not large enough to be a concern; n=5 was wanted to help
decide, and the attitude improvement and the overall picture looked healthier.
