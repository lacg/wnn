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
