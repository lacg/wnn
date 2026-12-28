# CTRL-205: drones that differ from the model (R3-B against the tuned MPCOF)

Written 28/12/2026, before any flight of the grid was read (Plane CTRL-205; Luiz: yes, 28/12). No training. TEST drones, development evidence:
the published version flies later on 35 new drones, which this test never touches.

## 1. Question

MPCOF plans with a nominal model of the drone. R3-B has no model in flight, but learned in the simulator over a range. Does R3-B hold up further from
the nominal drone than MPCOF? Either answer is a result.

## 2. What each controller knows (checked in the code and on the scorer calls)

| | MPCOF tuned (row B88 + altitude integral) | R3-B |
|---|---|---|
| mass | nominal 39.3 g always (`af_pid_hover_n`) | nominal 39.3 g always (`anchor_mass`); the true mass is never given to either |
| motor loss, inertia, torque scale | nominal | none given |
| motor lag | 0.25 s in its model (tuned; the true nominal is 0.20 s) | its own actuator twin at 0.20 s |
| command delay, sensor noise | not in the model | not given |
| steady push | estimates one in flight (offset-free observer) | an integral on the height, none on a torque |
| thrust command offset | **ignores it** (same flights bit for bit without it) | **receives a random ±10 % per flight** as its starting thrust |
| trained on | – | mass 0.62 to 1.38, each motor 0.8 to 1.2, torque scale ±20 %, lag 0.20 s only, no delay, noise x1, no push |

The last-but-one row is a handicap that only R3-B carries. Both may change the thrust command by at most 0.25 around their hover value (0.694). So MPCOF can balance
0.41 to 1.85 of the nominal mass, and R3-B, in its worst flights, only 0.55 to 1.59. Section 5's secondary read removes the offset, to separate the two effects.

Added 28/12/2026, after MPCOF's rows were read: those ranges are what the thrust can balance, not what stays within 1 m. MPCOF's height loop is a proportional-derivative law with a slow integral
(`altitude_pd.rs`, `altitude_integrator.rs`), told the nominal mass. From that law, before the integral builds up, a wrong mass parks the drone 1.44 m high at x0.5 and 1.30 m low at x1.6, but only
1.04 m at x0.62 and 0.86 m at x1.38. So its losses at x0.5 and x1.6 are expected from the height loop and say little about its attitude planning (computed from the law, not measured in flight).

## 3. Levels (fixed; chosen from the physics and the training range, not from results)

Every direction but the last starts from the **exact** nominal drone (no motor wear, no mass, inertia or torque spread, lag 0.20 s, no delay, datasheet noise)
and changes one thing. Bold = outside R3-B's training.

| direction | levels | note |
|---|---|---|
| lighter, mass x | 0.8, 0.62, **0.5, 0.4** | on board from the first step |
| heavier, mass x | 1.2, 1.38, **1.6, 1.8** | thrust-to-weight 1.73, 1.50, 1.30, 1.15; nominal 2.075, so **nobody can fly at x2.075 or more** |
| thrust loss, each motor of a drone loses up to | 0.20, **0.36, 0.50, 0.65** | drawn per drone. At 0.65, 17 of 35 drones have a motor too weak to hover level on four equal thrusts |
| motor lag, s | **0.3, 0.4, 0.6, 0.8** | |
| command delay, ms | **10, 16, 24, 32** | 32 is the simulator's limit |
| sensor noise x | **2, 4, 8, 16** | gyro and accelerometer; the position sensor stays the standard one |
| steady push: centre of gravity off by mm | **2, 5, 10, 20** | a constant roll torque of 0.8, 1.9, 3.9, 7.7 mN·m; the most the motors can give is 20 |
| everything at once, x the all-in cell | **0.5, 1, 1.25, 1.5, 2** | 1 = the standard cell; 2 = mass ±76 %, motor loss to 72 %, lag 0.12 to 0.28 s, noise x1.4, inertia and torque ±40 %, delay 16 to 24 ms. Thrust-to-weight stays at 1.44 or more, as in the standard cell |

**Wind is missing.** The simulator has no wind force, and adding one is Rust work and a new wheel. The push is a torque, not a wind.

## 4. Flights

- Tasks: hold 10 s; figure-8 at T = 5.5 and 3.5 s. Mocap sensing, the standard scorers, reference, laps and tilt limit.
- Controllers: MPCOF tuned; R3-B at 15 000 it, CTRL-190 s1 to s9, CTRL-187 s1 to s9, CTRL-196 arm A for the seeds that exist at the time. CTRL-204's fair PID and geometric controller fly
  through `mismatch/classical_read.py --id ID` once they are in `controller_ids.RIVALS`, and appear in the tables by themselves.
- 35 TEST drones x 20 flights = 700 per level, task and seed; the same flights for every controller. One flight is 0.14 points; at 95 % a row of one controller has a sampling error of about
  0.8 points. x1 of "everything" is not flown again for R3-B: it is the published read, 100 flights per drone.

## 5. Reading, fixed now

- **succ %** = the flight never leaves the reference by more than 1 m. Per level: mean and SD over the seeds.
- **Where a controller falls:** the first level, going outward, whose succ % (R3-B: mean over seeds) is below 95 %. R3-B "holds up further" in a direction and task when it falls at a later level than MPCOF;
  "the same" when at the same level; "less far" when earlier. All 24 (8 directions x 3 tasks) are printed. "Everything at once" is the main one.
- **Drone by drone:** MPCOF is one deterministic row, so its flights are not 700 independent trials of a method, nor are seeds x flights for R3-B. At each level: on how many of the 35 drones R3-B's mean over
  its seeds is better or worse than MPCOF, and how many of its seeds are better overall. No p-value over pooled flights.
- **Secondary:** the mass direction for CTRL-190 without the ±10 % thrust offset. It explains, it does not replace the main read.
- CTRL-190 and CTRL-187 were compared on these same 35 drones before, so the numbers lean their way; MPCOF was tuned on other (VAL) drones.
- No level is added or dropped after the first result. A direction where nobody falls is reported as such.

## 6. Parity gate

The all-in cell, rebuilt as "everything x1" at 100 flights per drone, must repeat the published reads before anything flies: R3-B (CTRL-190 s1, CTRL-187 s9, CTRL-196 s1) the same lost flights on every
drone in all three tasks, MPCOF the table's lost flights and attitude error. Before this file was written MPCOF had passed (0 / 5 / 18 of 3 500), and so had the CTRL-204 slot with the
untuned MPCOF (0 / 24 / 1 140). The launcher repeats the gate and stops if it fails.

Added 28/12/2026, after the launch:

- **Hold, 0.4355 against 0.4360 deg: rounding only.** The published hold row was read off a log line that prints 3 decimals (0.436); this read keeps 6 (0.435519). The published test, run again on
  the same drones, prints 0.436 and the same position error to 6 decimals (0.149747), and its 35 input files equal the published builder's. No flight differs.
- **How MPCOF is compared.** The copy that is running compares the total of lost flights and the attitude error within 0.0006 deg. The figure-8 rows also keep a flight-by-flight file, and against it
  the lost flights are the same on every drone (T = 5.5 s and 3.5 s). The hold row holds only its total, which is 0, so every drone is 0 too. The next copy of the launcher compares per drone, and
  the attitude error to every published decimal.
- A stop file during the gate made the running copy print "PARITY FAILED" (`driver_second_start.out`, no read differed). The next copy says "stopped by request" and keeps PARITY FAILED for a difference.

## 7. Files

`src/wnn/control_bench/mismatch/` (levels, plan, readers, tables, chart); the cells resolve through `scoring/stress_cells.py`, whose existing cells do not change; MPCOF flies through the cargo test
`rival_probe_tests::test_units_b88_mismatch_rows`. Launcher `scripts/ctrl205_mismatch.sh`, from the frozen copy `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/src_ctrl205_two`, two reads at a time. Output `logs/controller/ctrl205/`.
