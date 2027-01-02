# CTRL-222: what R3-B's position error and its tilt vs path are made of

**Measured 30/12/2026 on private drones only.** No training, no TEST, no VAL. The numbers here are not TEST numbers and must not be put beside them.

## 1. Answer

- **Position in the hold is a standing offset.** In the hold (5 to 10 s) 83 % of CTRL-216's mean square position error is a constant offset of about 0.10 m, 15 % slow drift, 2 % fast shaking.
- **The offset belongs to the memory, not to the drone.** With both sensor errors removed it stays (0.05 to 0.15 m). With every cause and the start offset removed it stays too (0.07 to 0.17 m), where MPCOF and PID go to zero.
- **The cause found: near the target the memory hardly reacts to position.** Between the two position cuts beside zero (a gap of 0.28 to 0.34 m) the ordered turn rate changes by a few hundredths of a rad/s; at the cut it
  jumps by 0.06 to 0.38.
- **The tilt is mostly R3-B's own slow swinging** (75 % below 1 Hz in the hold), not sensor noise: without noise it leans more, not less.
- **Tilt does not cause the position error.** Fast shaking makes 1 to 2 % of it, and the standing offset has no lean behind it.

## 2. Method

- **Drones and flights:** seeds 222500001 to 222500020, 100 flights each (2 000 per controller and task), the ordinary day, the same for every controller. Causes: the first 10 drones x 32 flights. 20 s holds: 5 x 32. Rest
  under a push: 3 x 16.
- **Controllers:** CTRL-216 s1 to s3, CTRL-219 s1 (wheel `site219_day2`); MPCOF and PID as tuned in CTRL-220, both with their sideways sum (wheel `site220_integral`, main's ruling). PID without the sum is a labelled extra.
- **Frame:** position error = reference minus true position, world x, y, z. Tilt error = the turn from the true thrust axis to the axis the path needs, in world x and y (`scoring/path_attitude.py`).
- **The split adds up exactly.** Standing = the flight's mean. On the figure-8 (four whole laps, after the 1 s ramp) then: *size* = in phase with the reference, *late* = a quarter turn behind it, *shape* = the other path
  harmonics up to 6.
  What is left is *slow* (below 1 Hz) and *fast* (above).
- **Why 1 Hz:** the position loops (1 to 4 rad/s) and the path lie below, the attitude loop and its 1.5 to 3.5 Hz cycle (CTRL-154) above. The cut matters for tilt: in the hold R3-B's fast share is 36 to 61 % at 0.5 Hz and 5
  to 10 % at 2 Hz,
  so its swinging sits around 0.3 to 1.5 Hz.
- The hold is split over 5 to 10 s. The first 5 s hold 66 to 75 % of CTRL-216's whole-hold mean square: they are the way in from the start.

## 3. Checks

- **Tracing against the normal scorer:** 28 sets (7 rows x 4 tasks) x 20 drones. Position and tilt agree to 5e-6 (relative) or better; the counts of lost flights are equal on every drone.
  On a drone with a lost flight only the count is compared: up to 5 of 20 drones in a set.
- **The two wheels:** CTRL-216 s1, PID without and with the sum, 4 tasks, one drone: bit-identical.
- **Lost of 2 000** (T = 15 / 5.5 / 3.5; left out of the split): CTRL-216 0/0/0, 0/0/3, 1/1/4; CTRL-219 s1 0/0/1; MPCOF 0; PID 3/3/6 and 2 holds.
- **Two of my own readings were wrong and are replaced.** (a) "The standing error is an unfinished return": true for MPCOF, false for R3-B (section 5). (b) From mean values s1 seemed to come home to 1 cm; the spread over
  flights is 0.039 m.

## 4. The split

CTRL-216 = its three seeds, mean squares averaged. Shares in % of the mean square, in the order standing / size / late / shape / slow / fast.

| task | row | position rms m | position shares % | tilt vs path rms deg | tilt shares % |
|---|---|---|---|---|---|
| hold 5-10 s | CTRL-216 | 0.116 | 83 / 0 / 0 / 0 / 15 / 2 | 1.66 | 1 / 0 / 0 / 0 / 76 / 23 |
| hold 5-10 s | CTRL-219 s1 | 0.113 | 48 / 0 / 0 / 0 / 50 / 3 | 2.75 | 1 / 0 / 0 / 0 / 78 / 21 |
| hold 5-10 s | MPCOF | 0.137 | 93 / 0 / 0 / 0 / 7 / 0 | 0.46 | 9 / 0 / 0 / 0 / 2 / 88 |
| hold 5-10 s | PID | 0.008 | 7 / 0 / 0 / 0 / 45 / 48 | 2.10 | 0 / 0 / 0 / 0 / 8 / 92 |
| hold 5-10 s | PID, no sum (extra) | 0.026 | 93 / 0 / 0 / 0 / 1 / 6 | 2.42 | 0 / 0 / 0 / 0 / 7 / 92 |
| T = 15 | CTRL-216 | 0.130 | 67 / 3 / 9 / 8 / 11 / 1 | 1.53 | 0 / 1 / 2 / 14 / 61 / 23 |
| T = 15 | CTRL-219 s1 | 0.112 | 22 / 9 / 11 / 17 / 37 / 3 | 2.52 | 0 / 1 / 0 / 9 / 70 / 20 |
| T = 15 | MPCOF | 0.076 | 3 / 7 / 7 / 19 / 64 / 0 | 0.48 | 0 / 3 / 7 / 2 / 5 / 83 |
| T = 15 | PID | 0.016 | 2 / 4 / 8 / 12 / 60 / 14 | 2.13 | 0 / 0 / 0 / 0 / 3 / 96 |
| T = 5.5 | CTRL-216 | 0.124 | 47 / 11 / 11 / 11 / 18 / 1 | 2.91 | 0 / 2 / 8 / 41 / 24 / 24 |
| T = 5.5 | CTRL-219 s1 | 0.111 | 36 / 4 / 10 / 15 / 33 / 2 | 3.59 | 0 / 2 / 4 / 33 / 36 / 24 |
| T = 5.5 | MPCOF | 0.118 | 9 / 3 / 1 / 8 / 78 / 0 | 0.88 | 0 / 8 / 10 / 49 / 5 / 27 |
| T = 5.5 | PID | 0.028 | 5 / 3 / 13 / 18 / 55 / 5 | 2.26 | 0 / 1 / 4 / 6 / 8 / 82 |
| T = 3.5 | CTRL-216 | 0.116 | 29 / 6 / 19 / 13 / 32 / 1 | 4.97 | 1 / 6 / 12 / 43 / 18 / 20 |
| T = 3.5 | CTRL-219 s1 | 0.141 | 36 / 4 / 12 / 11 / 37 / 1 | 5.70 | 1 / 2 / 10 / 49 / 20 / 19 |
| T = 3.5 | MPCOF | 0.157 | 18 / 10 / 1 / 4 / 67 / 0 | 2.53 | 1 / 55 / 3 / 33 / 3 / 5 |
| T = 3.5 | PID | 0.045 | 5 / 11 / 10 / 25 / 46 / 2 | 4.30 | 1 / 4 / 8 / 58 / 9 / 21 |

- **In metres, CTRL-216:** standing 0.105 (hold), 0.106, 0.085, 0.063 (T = 15, 5.5, 3.5); path parts together 0.059, 0.072, 0.072; slow 0.045, 0.044, 0.053, 0.065; fast 0.010 to 0.016.
- **Following the path:** CTRL-216 flies 94 to 107 % of the path's size, 0 to 0.11 s late, with no common pattern over seeds. The path error is not one gain or one delay to correct.
- **Per axis:** CTRL-216's hold error is almost all sideways; height is 2 to 13 % of it. The worse axis differs by seed (x for s1 and s3, y for s2).
- **MPCOF's error is its slow way in:** its first lap has 2 to 3.4 times the mean square of the average lap, R3-B's 0.9 to 1.2 times.

## 5. Causes measured by taking them away

**20 s holds, rms of the 5 s window's mean error (the standing part), m:**

| row | as flown: 0-5, 5-10, 10-15, 15-20 s | without attitude and velocity error, 15-20 s | everything and the start offset away, 15-20 s |
|---|---|---|---|
| CTRL-216 s1 | 0.113, 0.099, 0.095, 0.094 | 0.049 | 0.100 |
| CTRL-216 s2 | 0.120, 0.094, 0.097, 0.099 | 0.102 | 0.068 |
| CTRL-216 s3 | 0.104, 0.118, 0.123, 0.126 | 0.149 | 0.166 |
| CTRL-219 s1 | 0.079, 0.073, 0.080, 0.080 | 0.070 | 0.094 |
| MPCOF | 0.172, 0.127, 0.024, 0.021 | 0.020 | 0.000 |
| PID | 0.019, 0.002, 0.000, 0.000 | 0.000 | 0.000 |

- **R3-B does not come home however long it flies; MPCOF does.** So R3-B's lead over MPCOF in the 10 s hold comes from MPCOF's slow return. In the 15 to 20 s window the whole position error is 0.022 m for MPCOF against 0.105
  to 0.135 m.
- **The drone's errors decide where it rests, not whether.** Over flights, the drawn attitude, velocity and other errors explain 44 to 84 % of CTRL-216's standing x and y (R2, hold). Leaving out the attitude error loses 0.22
  to 0.57 of it,
  the velocity error 0.06 to 0.42; centre of gravity, heading and uneven motors at most 0.03 each. Slopes: 0.03 to 0.07 m per degree, 0.8 to 1.9 m per m/s.
  Yet taking both errors away helps s1 only. The parts do not add: a weak pull lets any push, or its own bias, choose the place.
- **An offset common to all flights** makes 11, 21 and 56 % of the standing part of s1, s2 and s3. With the two errors away s2 rests at y = 0.098 m and s3 at x = 0.143 m wherever they start (starts from -0.5 to 0.5 m move it
  by 0.01 m or less).

**Change of the mean square error in the hold, %, one thing away** (paired, 10 drones; standard errors 1 to 5 for position, 3 to 10 for tilt):

| away | position: 216 s1, s2, s3 | position: 219 s1 | position: MPCOF, PID | tilt: 216 s1, s2, s3 | tilt: 219 s1 | tilt: MPCOF, PID |
|---|---|---|---|---|---|---|
| attitude error | -32, +1, 0 | -23 | -14, 0 | -42, +22, -47 | -30 | -8, 0 |
| velocity error | +6, +3, -9 | +24 | -1, 0 | -14, +6, -4 | +3 | -1, 0 |
| sensor noise | -7, +14, -3 | 0 | 0, -5 | **+24, +19, +15** | +17 | -6, -6 |
| delay | +8, -3, +6 | +23 | +1, -46 | -5, -43, -18 | -11 | -84, -95 |
| everything but the start | -25, +33, +48 | +5 | -18, -51 | -44, -70, -59 | -58 | -92, -100 |

- **Heading, centre of gravity, uneven motors:** about 7 % or less on R3-B's hold position. The same holds on the figure-8, except heading at T = 3.5 (-13, -10, -4 %).
- **On the figure-8, everything away** changes CTRL-216's position mean square by +69, +27, +28 % (T = 15), +23, +21, -10 % (5.5) and -6, +14, -6 % (3.5). Its path error is its own.
- **Shaking.** R3-B's swinging needs neither noise nor delay: with everything away 30 to 56 % of the hold tilt remains. Noise helps it a little (it blurs the steps between cuts). At T = 3.5 taking everything away changes its
  tilt by -3 to -21 %.
  The rivals' shaking IS the delay: MPCOF at 5 to 10 Hz, PID at 1 to 1.5 Hz.

## 6. The deadband

*What was done:* inputs each memory read in ordinary-day holds, with only the sideways position error replaced (its rows and the lean hint built from it), and the controller's own answer: the change of the ordered turn rate
  in one decision.

| memory | axis | cuts beside zero, m | ordered rate change inside the gap, rad/s | just outside, below / above | rests at, no sensor error, m (sd over flights) |
|---|---|---|---|---|---|
| CTRL-216 s1 | x | -0.247, 0.084 | -0.025 to 0.032 | -0.23 / 0.27 | -0.008 (0.039) |
| CTRL-216 s1 | y | -0.132, 0.204 | 0.009 to -0.033 | 0.24 / -0.36 | 0.009 (0.007) |
| CTRL-216 s2 | x | -0.246, 0.071 | -0.020 to 0.000 | -0.08 / 0.14 | 0.007 (0.016) |
| CTRL-216 s2 | y | -0.177, 0.107 | 0.106 to 0.021 | 0.38 / -0.14 | **0.098 (0.002)** |
| CTRL-216 s3 | x | -0.160, 0.171 | -0.067 to -0.014 | -0.26 / 0.36 | **0.143 (0.023)** |
| CTRL-216 s3 | y | -0.241, 0.092 | 0.026 to -0.009 | 0.28 / -0.26 | 0.041 (0.021) |
| CTRL-219 s1 | x | -0.247, 0.084 | -0.072 to 0.007 | -0.41 / 0.28 | 0.022 (0.019) |
| CTRL-219 s1 | y | -0.132, 0.204 | -0.002 to -0.032 | 0.24 / -0.49 | -0.043 (0.041) |

- **The position rows are exactly flat inside the gap** and jump at the cut. All the change inside comes from the lean hint, which is weak. So it is a zone of weak pull, not a fully dead one.
- **In two places the pull never reaches zero inside the gap:** s2 on y (above zero throughout) and s3 on x (below zero throughout). Both push away from the target up to the next cut, and both rest just inside that cut
  (0.098 of 0.107 m, 0.143 of 0.171 m).
- **A push:** 1 degree of attitude error (0.17 m/s2) moves the resting place by 0.01 to 0.14 m, by a different amount to each side.
- CTRL-148 found the same kind of zone in an older, teacher-trained controller.

## 7. Does tilt cause position error?

**No, for the part that matters.**

- Fast shaking is 20 to 24 % of the tilt and 1 to 2 % of the position error: at 1 Hz and above a lean has no time to move the drone.
- The standing offset (29 to 83 % of the position error) comes with a standing lean error of only 0.05 to 0.5 deg.
- Over flights of one seed, tilt and standing position hardly go together in the hold (rank correlation -0.12, 0.43, 0.02).
- Slow swinging and slow drift are the same motion (0.81, 0.44, 0.88 in the hold), but that is 15 % of the hold's position error.
- PID leans about as much as R3-B and is 3 to 8 times closer. The two numbers have different causes, which is why they did not correlate across ten controllers.

## 8. Measured against inferred

- **Measured:** all shares; the standing offset stays on a perfect drone; the weak zone and its edges on the position cuts; the resting places; noise and delay are not the source of R3-B's swinging.
- **Inferred:** (a) that finer position cuts will remove the offset: the zone and the offset are both measured and their places agree, but no memory with finer cuts was tested; (b) that the slow swinging is the drone
  crossing the weak zone;
  (c) that the path-shaped tilt at T = 5.5 and 3.5 comes from the coarse steps.
- **Not the reward:** its position term, 5 exp(-distance), keeps its full slope at zero.
- **Limits:** the switch-offs are not additive, one seed of CTRL-219, 3 to 5 drones in the 20 s holds, and "everything away" is outside what R3-B trained on.

## 9. What the next arm should aim at, ranked

1. **Position resolution near zero.** CTRL-208 is flying it and CTRL-223 puts it on CTRL-216's base: cuts at +-0.0096 to +-0.1303 m, right inside the zone. If the cause is right the standing part falls. **Test it on the
  finished memories with
   `position_response` and `hold_settling` before planning anything else:** does the ordered rate now cross zero near the target, and is the resting place below 0.05 m?
2. **If an offset remains: the running sum on that base.** It took PID's hold from 0.026 to 0.008 m (standing share 93 to 7 %), and in CTRL-221 s1 it was closer than its own base. It leaned more there and lost some T = 3.5
  flights, and it flew without the finer
   position cuts. It should come second: a sum behind a weak zone tends to swing (inferred).
3. **The swinging at 0.3 to 1.5 Hz**, only after 1 has been read, because the same weak zone may cause it.
4. **Not worth an arm:** noise filtering, delay, centre of gravity, uneven motors, or a gain or lead on the path.

A 20 s hold window would show the standing offset, which the 10 s hold mixes with the way in. That is a proposal for Luiz, not a change made here.

## 10. Files

- Code: `src/wnn/control_bench/probes/` `error_split.py`, `error_split_flights.py`, `error_split_report.py`, `error_split_spectrum.py`, `hold_settling.py`, `position_response.py`. Tests:
  `tests/control_bench_ctrl222_error_split_test.py` (8 pass).
- Numbers: `logs/controller/ctrl222/` `error_split.yaml`, `settling_r3b.yaml`, `settling_r3b_both.yaml`, `settling_rivals.yaml`, `response.yaml`, `spectrum_r3b.yaml`, `spectrum_rivals.yaml`; per-flight arrays in `flights/`,
  `off/`, `response/` (npz).

## 11. The test of section 9, point 1, on CTRL-208 s1 and s2 (added 30/12/2026)

Same probes, same private drones, 5 x 32 holds of 20 s, no flight lost. CTRL-208 differs from CTRL-219 by its position cuts alone; CTRL-216 is shown because it is the base now.

| 15-20 s of the hold, m | whole position error, rms | standing part | standing part without attitude and velocity error |
|---|---|---|---|
| CTRL-216 s1, s2, s3 | 0.106, 0.105, 0.135 | 0.094, 0.099, 0.126 | 0.049, 0.102, 0.149 |
| CTRL-219 s1 | not listed here | 0.080 | 0.070 |
| CTRL-208 s1, s2 | 0.055, 0.055 | 0.027, 0.029 | 0.022, 0.029 |
| MPCOF | 0.022 | 0.021 | 0.020 |

- **Inferred point (a) of section 8 is confirmed on two seeds:** with finer position cuts the standing part falls to about a third, below the 0.05 m named beforehand.
- **The weak zone is smaller.** At 0.1 m off, the ordered rate changes by 0.10 to 0.29 rad/s on both axes and both sides (CTRL-216 s1 and s2: 0.01 to 0.27, with a wrong sign on s2's y), and it crosses zero within 0.03 m of the target on
  both axes. Inside about 0.03 m it is still weak (0.05 rad/s or less).
- **What is left is movement.** About three quarters of CTRL-208's mean square error at 15 to 20 s is no longer standing. So once CTRL-223 is read, the slow swinging (section 9, point 3) is the larger part, and the running sum
  (point 2) has little left to remove.

## 12. CTRL-223 s1 to s3 and CTRL-208 s3 (added 30/12/2026, 21:00 EST)

Same probes, same private drones, 5 x 32 holds of 20 s as flown, no flight lost. "Without attitude and velocity error" was not run for these four.

| 15-20 s of the hold, m | whole position error, rms | standing part |
|---|---|---|
| CTRL-208 s3 | 0.036 | 0.028 |
| CTRL-223 s1, s2, s3 | 0.046, 0.053, 0.039 | 0.022, 0.030, 0.018 |

- **CTRL-223 keeps CTRL-208's gain on all three seeds:** the standing part stays at 0.018 to 0.030 m, against 0.094 to 0.126 m for CTRL-216.
- **The pull crosses zero within about 0.01 m of the target** on both axes in all three seeds, and at 0.1 m off the ordered rate changes by 0.12 to 0.32 rad/s, always towards the target.
- **What is left in CTRL-223 is mostly movement:** the standing part is 20 to 32 % of its mean square error at 15 to 20 s. CTRL-208 s3 is the exception (about 60 % standing, with the smallest whole error).
- So the next target is the slow swinging (section 9, point 3). CTRL-224 tests whether the coarse turn-rate cuts cause it.

## 13. CTRL-224: finer turn-rate cuts do not calm the sway (added 31/12/2026, 06:10 EST)

Private drones, 5 x 32 holds. The tilt split covers 5 to 10 s of the hold, as in section 4; the standing part is the 15 to 20 s window of the 20 s holds.

| seed | arm | hold tilt rms, deg (world x, y) | below 1 Hz, deg | above 1 Hz, deg | standing position part, m |
|---|---|---|---|---|---|
| s1 | CTRL-223 | 1.67 (1.24, 1.12) | 1.60 | 0.47 | 0.022 |
| s1 | CTRL-224 | 2.57 (2.24, 1.26) | 2.45 | 0.72 | 0.020 |
| s2 | CTRL-223 | 1.76 (1.44, 1.01) | 1.70 | 0.40 | 0.030 |
| s2 | CTRL-224 | 1.60 (1.16, 1.11) | 1.55 | 0.41 | 0.027 |
| s3 | CTRL-223 | 1.71 (0.65, 1.58) | 1.63 | 0.49 | 0.018 |
| s3 | CTRL-224 | 2.75 (2.43, 1.29) | 2.65 | 0.70 | 0.015 |

- **Measured:** the sway below 1 Hz is 91 to 94 % of the hold tilt's mean square in both arms. The finer turn-rate cuts made it larger on s1 and s3, almost all on world x, and slightly smaller on s2. TEST has the same order on each seed.
- **So the coarse turn-rate cuts are not shown to cause the sway.** Finer cuts alone do not remove it.
- **Not known:** why world x grew on two seeds. A possible reason, named before the runs: the new cuts take wires from the old inputs (24 address bits per neuron stay).
- The small standing offset stays in all three seeds.
- Numbers: `logs/controller/ctrl222/after_223/` and `settling_ctrl224_s{1,2,3}.yaml`.

## 14. What makes the tilt vs path of CTRL-223 (added 31/12/2026, 16:10 EST)

Private drones. Split: 5 x 32 flights per seed and speed. Causes: 3 x 16 flights; T = 5.5 for s1 and s3 only, T = 15 for s1 only. CTRL-225 has two seeds here. These are not TEST numbers.

| tilt vs path, rms deg (parts in % of the mean square) | T = 15 | T = 5.5 | T = 3.5 |
|---|---|---|---|
| CTRL-223, three seeds | 1.57 to 1.84 (slow 83 to 89, fast 8 to 10, path-shaped 4 to 7) | 2.43 to 2.62 (slow 32 to 35, fast 24 to 28, path-shaped 40 to 42) | 4.96 to 5.22 (slow 15 to 18, fast 19 to 21, path-shaped 61 to 63) |
| MPCOF | 0.48 | 0.88 | 2.53 |

Path-shaped = size, late and shape together: the part that goes with the lap.

- **Measured: the reward has no term for it.** Position, heading, a low yaw rate, small action changes and the turn rate against the path's are paid; the angle to the lean the path needs is not. SimpleFlight's upright term is almost flat (tiltage 0.015 at 10 deg).
- **Measured: much of it goes with correcting position.** CTRL-223 leans 0.33 to 0.82 deg more towards the path per cm off it, MPCOF 0.02 to 0.07. A straight-line fit on the position and velocity errors explains 62 to 63 % of the tilt error at T = 15,
  39 to 49 % at 5.5 and 27 to 50 % at 3.5. That a softer correction would cost position is inferred; in the TEST table MPCOF and the PID with tilt correction, the two with the least tilt, are also 0.12 to 0.15 m off at T = 5.5 and 3.5.
- **Measured: it does turn with the path.** The ordered turn rate carries 0.89 to 1.04 of the rate the path needs, so a missing lead is not the main cause.
- **Measured at T = 3.5:** on world x an error of 2.9 to 3.4 deg at three times the lap frequency comes back in every flight and in all three seeds (MPCOF 1.0). On y the part at twice the lap frequency is 2.1 to 2.6 deg, and MPCOF has it too (2.25).
- **Tested and not supported: that the coarse cuts on the path's acceleration input (0.71, 2.15 and 6.5 m/s2) make that error** (`third.py`, 2 x 12 flights per seed). If they did, steps at those cuts would describe the ordered turn rate better than
  a smooth curve. They do not: on x the left-over at three times the lap is 1.4 to 2.1 deg/s with the steps and 0.2 to 1.8 with a smooth cubic, and the fits are equally good (R2 within 0.01). Products of the two leans take out most of it
  (0.6 to 1.0), and they do so for MPCOF too (3.3 to 0.7). The path leans up to 18 deg on x and 31 deg on y at once, so the likely cause is how the two axes act together at large lean. That is inferred.
- **CTRL-225** has more fast and more path-shaped tilt at T = 3.5 than CTRL-223 on both seeds.
- Numbers and scripts: `logs/controller/ctrl222/path_tilt/` (`sp.py` the split, `why.py` the causes).

## 15. CTRL-225: the stricter calm reward calms the hold a little and shakes more at speed (added 31/12/2026, 17:10 EST)

Private drones, 5 x 32 flights per seed; tilt vs path, rms deg; the hold is split over 5 to 10 s. Seeds in the order s1, s2, s3.

| part | CTRL-223 | CTRL-225 |
|---|---|---|
| hold, slow (below 1 Hz) | 1.60, 1.70, 1.63 | 1.50, 1.48, 1.05 |
| T = 5.5, fast (above 1 Hz) | 1.29, 1.19, 1.27 | 1.86, 1.55, 1.78 |
| T = 3.5, fast (above 1 Hz) | 2.30, 2.23, 2.41 | 3.73, 3.63, 3.60 |
| T = 3.5, path-shaped | 4.14, 3.86, 4.13 | 5.45, 4.50, 4.33 |

- **Measured:** the slow sway in the hold is smaller on all three seeds, so the reward can move it. At T = 5.5 and 3.5 s the fast shaking is larger on all three.
- **Inferred:** far from the needed turn rate the strict reward is nearly flat, so it guides little there. CTRL-226 (weight 3, half still at 0.3 rad/s) tests that.

## 16. CTRL-227: the reward for the path's lean shrinks every large part (added 01/01/2027, 02:10 EST)

Private drones, 5 x 32 flights per seed; tilt vs path, rms deg, mean over three seeds; the hold is split over 5 to 10 s. Cells: CTRL-227 / CTRL-223.

| flight | all | path-shaped | slow (below 1 Hz) | fast (above 1 Hz) |
|---|---|---|---|---|
| hold | 1.13 / 1.71 | - | 1.03 / 1.64 | 0.44 / 0.45 |
| T = 15 | 1.16 / 1.68 | 0.42 / 0.36 | 0.96 / 1.56 | 0.47 / 0.50 |
| T = 5.5 | 1.88 / 2.50 | 1.26 / 1.61 | 0.87 / 1.45 | 1.08 / 1.25 |
| T = 3.5 | 3.35 / 5.13 | 2.54 / 4.04 | 1.29 / 2.07 | 1.70 / 2.31 |

- **Measured:** the slow sway shrinks in every flight, and at T = 5.5 and 3.5 s the path-shaped and the fast parts shrink too. Unlike CTRL-225, nothing shakes more at speed.
- **Left:** at T = 3.5 s the path-shaped part is still the largest. In the hold and at T = 15 s it is the slow sway.

## 17. CTRL-226: a calm reward of weight 3 calms the fast shaking but the path-shaped error grows (added 01/01/2027)

Private drones, as in section 16; mean over three seeds. Cells: CTRL-226 / CTRL-223.

| flight | all | path-shaped | slow (below 1 Hz) | fast (above 1 Hz) |
|---|---|---|---|---|
| hold | 1.91 / 1.71 | - | 1.86 / 1.64 | 0.43 / 0.45 |
| T = 15 | 1.76 / 1.68 | 0.90 / 0.36 | 1.45 / 1.56 | 0.42 / 0.50 |
| T = 5.5 | 2.42 / 2.50 | 1.79 / 1.61 | 1.29 / 1.45 | 0.98 / 1.25 |
| T = 3.5 | 5.38 / 5.13 | 4.73 / 4.04 | 1.85 / 2.07 | 1.56 / 2.31 |

- **Measured:** in the figure-8s the fast and the slow parts shrink and the path-shaped part grows, so the whole stays about the same. In the hold the slow sway grows.
- **For CTRL-231:** CTRL-227's reward shrinks the path-shaped part at T = 5.5 and 3.5 s, so the mix is still worth its test; the position cost seen here (prereg, section 16) is its risk.

## 18. CTRL-231: the calm reward on top of the lean reward does not help (added 01/01/2027)

Private drones, as in section 16; mean over three seeds. Cells: CTRL-231 / CTRL-227.

| flight | all | path-shaped | slow (below 1 Hz) | fast (above 1 Hz) |
|---|---|---|---|---|
| hold | 1.36 / 1.13 | - | 1.18 / 1.03 | 0.55 / 0.44 |
| T = 15 | 1.34 / 1.16 | 0.61 / 0.42 | 1.05 / 0.96 | 0.53 / 0.47 |
| T = 5.5 | 2.02 / 1.88 | 1.50 / 1.26 | 0.92 / 0.87 | 0.97 / 1.08 |
| T = 3.5 | 3.51 / 3.35 | 2.76 / 2.54 | 1.39 / 1.29 | 1.56 / 1.70 |

- **Measured:** at T = 5.5 and 3.5 s the fast part shrinks a little and the path-shaped part grows, as in CTRL-226 (section 17). The lean reward at weight 1 does not stop that.
- **Next:** CTRL-232 and CTRL-233 raise the lean reward itself and leave the calm reward at 1.

## 19. CTRL-233: the lean reward at weight 2 shrinks the slow sway, not the path-shaped error (added 02/01/2027)

Private drones, as in section 16; mean over three seeds. Cells: CTRL-233 / CTRL-227.

| flight | all | path-shaped | slow (below 1 Hz) | fast (above 1 Hz) |
|---|---|---|---|---|
| hold | 0.80 / 1.13 | - | 0.58 / 1.03 | 0.53 / 0.44 |
| T = 15 | 0.82 / 1.16 | 0.38 / 0.42 | 0.54 / 0.96 | 0.47 / 0.47 |
| T = 5.5 | 1.81 / 1.88 | 1.30 / 1.26 | 0.70 / 0.87 | 1.03 / 1.08 |
| T = 3.5 | 3.18 / 3.35 | 2.48 / 2.54 | 1.12 / 1.29 | 1.60 / 1.70 |

- **Measured:** the slow part shrinks in all four flights on all three seeds. The path-shaped part, the largest at T = 5.5 and 3.5 s, moves by 0.06 deg or less on the mean.
- **Read as:** a stronger lean reward calms the sway. What is left at speed repeats with the path and needs another lever.
