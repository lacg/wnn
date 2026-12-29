# CTRL-215: the classical controllers with R3-B's random hover thrust error

Sections 1 to 6 written 29/12/2026, before any flight of this condition (Plane CTRL-215; Luiz, 29/12: "if the random hover thrust error is realistic, we should add it to the classical controllers for
comparison too"). No training, no tuning. The 35 TEST drones, a second condition approved by Luiz, read once. Development evidence, like every read of these drones.

## 1. What R3-B carries, read from the code

- Its thrust command is `h (1 + c)` plus the increments it learned, `h` = 0.694, the motor command that carries the nominal weight; `c` is uniform within +-0.1, drawn per flight, constant in it
  (`stage1.rs` collective_pwm, `ctbr.rs` transport). The shift `c h` is added equally to the four motors after the rate loop's mixer.
- **`c` is on the motor COMMAND. Thrust goes with its square, so the thrust is wrong by -19 to +21 %**, not by 10 %.
- R3-B also gets `c` as an input (`coll_cmd`, CTRL-213 section 2) and was trained with it. The classical scorer receives the same `c` and ignores it.

Physically: the controller's belief "this command holds the drone up" is wrong by a fixed amount: a wrong guess of the hover command, or, near hover, a battery or motors that give another thrust than
believed. Mass and motor wear already do the same to every controller; this is one more, independent error.

## 2. Where the factor goes: one definition for the three rows

Each row feeds a thrust forward from its assumed hover command and corrects it with a height loop. **The assumed hover command `h` is multiplied by (1 + c) wherever it is the feed-forward**, that is
`h sqrt(n/g)`, `n` = the specific thrust the controller feeds forward (`n = g` at level). As for R3-B, it is added to the four motors after the mixer. New file `controller/hover_error.rs`.

| row | thrust command today | with the error |
|---|---|---|
| MPCOF tuned | h + height loop; figure-8: h sqrt(n/g) + height loop, n = g / cos(tilt) | (1 + c) h sqrt(n/g) + height loop |
| PID + tilt correction | h sqrt(n/g) + height loop, hold and figure-8 | the same |
| Geometric tuned | h sqrt(n/g), n already contains the height loop's acceleration (its published law is one thrust vector) | (1 + c) h sqrt(n/g) |

**What does not move:** the height loop's gain, its integral and limits, the mixer's working point, every attitude gain. The nominal mass also sits in the height loop's gain of all three (command per
m/s²). **MPCOF's planner has no mass in it:** it plans body rates with inertia, arm, thrust constant and motor lag; its thrust is planned by nobody, the height loop sets it. So for MPCOF too the error enters only through the
thrust, and its observer sees the commands really flown.

**Why not just hand the scorer another hover thrust from Python** (`af_pid_hover_n`)? The same number also sets the height loop's gain and the mixer's working point, and the scorer takes one value per call, not one per flight.
Hence a small opt-in in Rust, `score_classical_baseline(hover_thrust_error=True)`, default off, ABI 118 unchanged, wheel in its own folder `wnn7/site215_hover_error`.

**Easier, harder or equal to R3-B's?** Equal at level: the same shift on the same motors in the same flight. A little harder in a tilt: the feed-forward for the tilt is wrong too, by up to 1.14 times the
level shift at 40 deg on one axis. For the geometric controller the height correction is scaled too, by 10 % at most. And harder in knowledge: R3-B is shown `c`, the three rows are not told.

## 3. Rows and flights

MPCOF tuned (`mpcofB88`, the table's row), PID + tilt correction (`pidabp`), Geometric tuned (`fgeo`); published gains. 35 TEST drones x 100 flights: hold 10 s, figure-8 at T = 15, 5.5, 3.5 s, every
perturbation, mocap. Through the wheel's own scorer call (`crossflow/stack_call.py`), the one the attitude columns already repeat.

## 4. Gates, all before the read

- **(a) Factor 1.** The option on, every `c` set to 0: each row must repeat its published flights on all four tasks. Figure-8: MPCOF against its flight-by-flight file, the others against every stored
  number; hold: against the per-drone file; the attitude columns against their stored values. MPCOF's hold row stored only 6 printed decimals of the position error and full decimals of the attitude columns.
- **(b) The factors.** `c` of every drone and flight equals the one in R3-B's own scorer call (CTRL-196 arm A), for the four tasks.
- **(c) It reaches the motors.** The first command of a flight, with and without: the difference must be `c h sqrt(n/g)` on every motor.
- R3-B's published read repeats on the new wheel (CTRL-187 s3, hold and T = 3.5 s), so nothing else moved.

Added 29/12/2026 11:05 EST, before any flight with the error was read: the first try of gate (c) stopped on its own limits, not on the controllers. It allowed MPCOF's shift a relative error of 5e-6, less than
the rounding of a 32-bit command, and it did not expect how large `n` is at the start of a flight for the geometric controller: its stiff height loop asks for up to 1.75 g there, so its shift is up to 1.32 times the
level one for a moment. The gate now compares within rounding, leaves out a motor at its limit, and asks for the same sqrt(n/g) under another `c`. First try: `ctrl215/gates_first_try.out`.

## 5. Expected, computed from the height law before any flight

The shift is worth `2 g c`, up to 1.96 m/s² of vertical acceleration. Without its integral a height loop of w rad/s would park the drone `2 g c / w²` off: up to **0.49 m** for MPCOF and the PID (w = 2),
**0.06 m** for the geometric controller (w = 5.73). The integral takes that out in a few seconds, but may ask for 0.4 g at most, and the heaviest and most worn drones already need all of it.

- MPCOF and the PID: hold position worse by some centimetres; some flights lost on every task, mostly heavy or worn drones with a negative `c`. MPCOF and the PID alike, because the height loop is the same.
- Geometric: almost unchanged.
- Attitude columns: hardly any change for all three. Figure-8 position: worse through the height, so more in RMSExyz than in RMSExy.

## 6. Reading, fixed now

The standard columns with and without the error, side by side, beside R3-B 128 starts (CTRL-196 arm A, n = 3) and R3-B 10 s flights (CTRL-190, n = 9), which carry it. One question: **does a comparison
between R3-B and a classical row change its direction when both carry the error?** Each classical row is one deterministic controller: 35 drones, not 3 500 independent trials; beside the totals, on how
many drones it got worse. No bar, no adoption. The published rows stay as they are until Luiz decides.

## 7. Gates, as they came out (29/12/2026, 11:05 to 11:17 EST)

- **(a) Factor 1: identical on all twelve** (3 rows x 4 tasks), to the last bit of every number that was stored. Lost: MPCOF 0 / 0 / 5 / 18, PID 0 / 0 / 0 / 0, geometric 14 / 13 / 19 / 32 (hold, T = 15, 5.5, 3.5 s), as published.
  MPCOF's published hold position is known to 6 decimals only, and agrees to them.
- **(b) The factors: identical** on 14 000 flights x 3 rows, 1 + c from 0.9001 to 1.1000. Drone 99990101, flights 0 to 4: 1.011231, 0.968814, 1.036995, 0.974729, 1.022726. Drone 99990102: 1.071589, 0.993223, 1.040479, 1.002660, 0.954175.
- **(c) It reaches the motors: passed on the second try**, after the gate's own limits were corrected (section 4). Drone 99990101, flight 1, c = -3.1 %: MPCOF's first command goes from 0.654 / 0.697 / 0.704 / 0.718 to 0.633 / 0.675 / 0.683 / 0.696.
- R3-B's published read (CTRL-187 s3, hold and T = 3.5 s) repeats on every drone on the new wheel.

## 8. Result (29/12/2026, 11:18 to 11:27 EST, one read; `mismatch/classical_thrust_error_table.py`)

```
CTRL-215: standard TEST, 35 drones x 100 flights per task. exact = the published row; error = its assumed hover command x (1 + c), the c of R3-B's flight. R3-B always carries c. PID = PID + tilt correction.
task  column               MPCOF tuned, exact      MPCOF tuned, error              PID, exact              PID, error  Geometric tuned, exact  Geometric tuned, error     R3-B 128 starts n=3   R3-B 10 s flights n=9
hold  succ %                           100.00                   99.97                  100.00                  100.00                   99.60                   99.46                  100.00                   99.96
hold  stable %                         100.00                  100.00                  100.00                  100.00                   99.89                   99.71                  100.00                   99.95
hold  err °                             0.216                   0.216                   0.261                   0.261                   0.928                   0.996                   0.575                   1.023
hold  tilt °                            0.142                   0.142                   0.078                   0.078                   0.273                   0.322                   0.382                   0.765
hold  heading °                         0.133                   0.133                   0.238                   0.238                   0.827                   0.859                   0.349                   0.468
hold  pos m                             0.150                   0.162                   0.146                   0.158                   0.051                   0.084                   0.110                   0.137
15    succ %                           100.00                   99.97                  100.00                  100.00                   99.63                   99.40                  100.00                   99.95
15    RMSExyz m                         0.075                   0.083                   0.068                   0.076                   0.013                   0.014                   0.127                   0.117
15    RMSExy m                          0.058                   0.058                   0.048                   0.048                   0.012                   0.013                   0.123                   0.111
15    tilt vs path °                     0.18                    0.18                    0.15                    0.15                    0.43                    0.54                    1.23                    1.15
15    heading °                          0.37                    0.37                    0.47                    0.47                    0.78                    0.84                    0.49                    0.55
5.5   succ %                            99.86                   99.74                  100.00                   99.97                   99.46                   99.23                  100.00                   99.93
5.5   RMSExyz m                         0.116                   0.129                   0.116                   0.128                   0.031                   0.035                   0.119                   0.122
5.5   RMSExy m                          0.084                   0.084                   0.084                   0.084                   0.030                   0.033                   0.114                   0.115
5.5   tilt vs path °                     0.70                    0.68                    0.74                    0.74                    1.15                    1.36                    2.72                    2.76
5.5   heading °                          0.27                    0.27                    0.51                    0.51                    1.23                    1.30                    0.71                    0.98
3.5   succ %                            99.49                   99.23                  100.00                   99.89                   99.09                   99.09                   99.49                   98.82
3.5   RMSExyz m                         0.168                   0.183                   0.154                   0.170                   0.052                   0.059                   0.110                   0.131
3.5   RMSExy m                          0.130                   0.130                   0.111                   0.111                   0.051                   0.058                   0.099                   0.116
3.5   tilt vs path °                     2.74                    2.74                    1.55                    1.55                    3.30                    3.66                    3.94                    4.21
3.5   heading °                          1.44                    1.44                    1.48                    1.48                    2.36                    2.41                    1.87                    2.37

MPCOF tuned, with the error against without, drone by drone
hold  fewer kept on  1, more on  0, same on 34 | further off on 35 of 35
15    fewer kept on  1, more on  0, same on 34 | further off on 35 of 35 | succ % for c in [-0.10, -0.05) 99.89, [-0.05, +0.00) 100.00, [+0.00, +0.05) 100.00, [+0.05, +0.10) 100.00
5.5   fewer kept on  4, more on  0, same on 31 | further off on 35 of 35 | succ % for c in [-0.10, -0.05) 99.77, [-0.05, +0.00) 99.88, [+0.00, +0.05) 99.77, [+0.05, +0.10) 99.54
3.5   fewer kept on  5, more on  0, same on 30 | further off on 35 of 35 | succ % for c in [-0.10, -0.05) 99.66, [-0.05, +0.00) 99.88, [+0.00, +0.05) 98.98, [+0.05, +0.10) 98.38

PID + tilt correction, with the error against without, drone by drone
hold  fewer kept on  0, more on  0, same on 35 | further off on 35 of 35
15    fewer kept on  0, more on  0, same on 35 | further off on 35 of 35 | succ % for c in [-0.10, -0.05) 100.00, [-0.05, +0.00) 100.00, [+0.00, +0.05) 100.00, [+0.05, +0.10) 100.00
5.5   fewer kept on  1, more on  0, same on 34 | further off on 35 of 35 | succ % for c in [-0.10, -0.05) 100.00, [-0.05, +0.00) 100.00, [+0.00, +0.05) 100.00, [+0.05, +0.10) 99.88
3.5   fewer kept on  3, more on  0, same on 32 | further off on 35 of 35 | succ % for c in [-0.10, -0.05) 100.00, [-0.05, +0.00) 100.00, [+0.00, +0.05) 100.00, [+0.05, +0.10) 99.54

Geometric tuned, with the error against without, drone by drone
hold  fewer kept on  4, more on  1, same on 30 | further off on 35 of 35
15    fewer kept on  4, more on  0, same on 31 | further off on 34 of 35 | succ % for c in [-0.10, -0.05) 99.66, [-0.05, +0.00) 99.88, [+0.00, +0.05) 99.21, [+0.05, +0.10) 98.85
5.5   fewer kept on  5, more on  1, same on 29 | further off on 35 of 35 | succ % for c in [-0.10, -0.05) 99.66, [-0.05, +0.00) 99.77, [+0.00, +0.05) 98.64, [+0.05, +0.10) 98.85
3.5   fewer kept on  2, more on  2, same on 31 | further off on 35 of 35 | succ % for c in [-0.10, -0.05) 99.55, [-0.05, +0.00) 99.54, [+0.00, +0.05) 98.42, [+0.05, +0.10) 98.85
```

**Flights lost of 3 500, without and with the error** (hold, T = 15, 5.5, 3.5 s): MPCOF 0 to 1, 0 to 1, 5 to 9, 18 to 27. PID + tilt correction 0 to 0, 0 to 0, 0 to 1, 0 to 4. Geometric 14 to 19, 13 to 21, 19 to 27, 32 to 32.

**In words**

1. The error costs the classical rows little. MPCOF and the PID stand 0.8 to 1.6 cm further off on every task; at most 0.26 points of succ go. It is all height: RMSExy and the attitude columns do not move.
2. The geometric controller, unlike the other two, also gets a little worse in attitude. Its hold position goes from 0.051 to 0.084 m because of 5 more lost flights that fly far away; over the kept flights it is 0.036 to 0.037 m.
3. **What changes side against R3-B:** at T = 5.5 s MPCOF and the PID were 3 to 5 mm better than both R3-B arms in RMSExyz and are now 7 to 10 mm worse. At T = 3.5 s MPCOF kept exactly as many as R3-B 128 starts (99.49 %) and
   now keeps fewer (99.23 %). Three more succ cells were a tie at 100 % with R3-B 128 starts and are now one flight below it, and the geometric controller's heading at T = 3.5 s crosses R3-B 10 s flights by 0.05 deg.
   Those are all: 9 of 126 comparisons (3 rows x 21 columns x 2 arms). R3-B is still clearly behind MPCOF and the PID in RMSExy at T = 15 and 5.5 s and in every tilt column, and the PID still keeps the most fast figure-8s (99.89 %).

**Against the expectation (section 5):** right for the hold position, for height against RMSExy, and for the small size with MPCOF and the PID. Wrong twice. Lost flights were expected at negative `c` (too little thrust); on the fast figure-8
they are more frequent at positive `c`. And the geometric controller was expected to be almost unchanged; it loses more flights than the PID does. Neither was investigated.

**Limits:** each classical row is one controller on 35 drones; its extra lost flights sit on 1 to 6 drones, so differences of a few flights are not firm. The position shift is: further off on 34 or 35 of 35 drones in every task. The rows were
tuned (MPCOF, geometric) without the error, R3-B was trained with it and is shown its value. Whether +-10 % of the command is a realistic size was not examined here.

## 9. Recommendation, for Luiz to decide

**The standard table should carry the error for every row**, or for none; one condition for all is what makes the rows comparable, and with it for all nothing already read of R3-B is lost. The learned rows get it from the same scorer
argument as R3-B. State it as "the hover command is wrong by up to 10 %, the thrust by -19 to +21 %".

Cost: the three rows here are done. PID tuned and MPCOF est-fed fly with the same switch, about 6 minutes each with their gate. PID stock firmware and LQI have no switch yet (the scorer refuses them): a small Rust addition and a wheel.
Then the table's readers must point to the new files. For the final read on 35 new drones it costs nothing more: the option is on in the call.

## 10. Files

`controller/hover_error.rs` (+ `hover_error_tests.rs`), `mismatch/classical_thrust_error.py` (reader, gates), `mismatch/classical_thrust_error_table.py`, `scripts/ctrl215_classical_thrust_error.sh`, tests
`tests/control_bench_ctrl215_classical_thrust_error_test.py`. Wheel `wnn7/site215_hover_error`. Reads, gates and logs `logs/controller/ctrl215/`.
Tests: cargo 733 passed (200 Metal / GPU tests skipped on purpose: no GPU while two trainings fly; no Metal code changed), control_bench 406 passed.
