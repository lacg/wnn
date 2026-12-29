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
- Controllers: MPCOF tuned; R3-B at 15 000 it, CTRL-190 s1 to s9, CTRL-187 s1 to s9, CTRL-196 arm A for the seeds that exist at the time. CTRL-204's rows fly
  through `mismatch/classical_read.py --id ID` (section 7).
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

## 7. Three more rows (added 28/12/2026 18:34 EST, before any of them flew a level; MPCOF's rows and part of R3-B's had been read)

CTRL-204's controllers (docs/ctrl204_fair_pid_prereg.md, gains frozen in `fair/frozen.py`, tuned on other drones), on the same 33 levels, 3 tasks and 20 flights per drone as MPCOF:

| row | id | what it is |
|---|---|---|
| PID tuned | `fpid` | position PID over the firmware's attitude and rate PID, 9 gains and the height loop tuned |
| Geometric tuned | `fgeo` | rotation-error controller over the firmware rate PID, same information, tuned |
| PID untuned + tilt correction | `pidabp` | the old PID row's gains, only the tilt-sensor correction added. In CTRL-204 a side read; here a row |

**What each is told.** All three: the nominal constants only, never the drone's true ones: hover thrust from the nominal mass (39.3 g), nominal thrust constant and nominal rotor drag; no motor lag, motor
loss, delay, noise level or push. The PIDs' gains are fixed numbers that use no inertia, and so are the gains of the geometric row, which flies over the rate PID. Measured: the same attitude estimate, gyro,
mocap position and velocity, path ahead (at most 0.15 s) and predicted tilt-sensor error as MPCOF and R3-B. In flight they estimate nothing but their own integrals: height; attitude and rate
(PID) or rotation error and rate (geometric), which can hold a steady push; position only on `fpid`. None gets R3-B's random ±10 % thrust offset.

**The height loop, and what is expected from it.** All three use MPCOF's height law with the same integral, and the height loop's own speed: 2 rad/s for MPCOF and `pidabp`, 5.01 for `fpid`, 5.73 for
`fgeo`. A wrong mass parks the drone off by (missing acceleration / speed squared) until the integral catches up. Computed from the laws, in m; more than 1 m is a lost flight:

| mass x | 0.4 | 0.5 | 0.62 | 0.8 | 1.2 | 1.38 | 1.6 | 1.8 |
|---|---|---|---|---|---|---|---|---|
| MPCOF, `pidabp` | 1.80 | 1.44 | 1.04 | 0.52 | 0.47 | 0.86 | 1.30 | 1.68 |
| `fpid` | 0.29 | 0.23 | 0.17 | 0.08 | 0.07 | 0.14 | 0.21 | 0.27 |
| `fgeo` | 0.18 | 0.15 | 0.11 | 0.06 | 0.06 | 0.11 | 0.18 | 0.24 |

Thrust limits: `fpid` and `pidabp`, as MPCOF, can balance mass x0.41 to x1.85; `fgeo` limits the acceleration instead, x0.28 to x1.72. So the prediction is: `pidabp` loses flights where MPCOF does
(x0.5, x1.6), although it has no planner; `fpid` and `fgeo` do not lose them there for this reason; at x0.4 `fpid`, and at x1.8 `fgeo`, are past their thrust limit. If `pidabp` holds where MPCOF
falls, the explanation in section 2 is wrong.

**Reading.** The rule of section 5 unchanged: first level below 95 %, all 24 comparisons printed, for each row against MPCOF and against R3-B. `fpid` and `fgeo` start lower: at x1 of "everything" they
keep 98.1 to 99.6 % of the flights, MPCOF 99.5 % or more. Each is one deterministic row, like MPCOF.

**Parity gate for them.** "Everything x1" at 100 flights per drone must repeat CTRL-204's TEST read: hold, the lost flights on every drone and the attitude error; figure-8, whose files keep only totals, the
standard scorer flies it again, must first repeat the file's total and attitude error, and then the lost flights must agree on every drone.
Before this section was written only plumbing had run: two drones, the gate's cell equal on both, and every level started without its result being printed.

**Launcher.** The same script from the new frozen copy `wnn7/src_ctrl205_fair`, started as `after PID`: it waits for the running launcher to end, then repeats the whole gate, flies these rows with CTRL-204's wheel
(`wnn7/site204_fairpid`, same ABI 118) and everything else with the first one, and rewrites the tables and the chart. Two reads at most.

## 8. Files

`src/wnn/control_bench/mismatch/` (levels, plan, readers, tables, chart); the cells resolve through `scoring/stress_cells.py`, whose existing cells do not change; MPCOF flies through the cargo test
`rival_probe_tests::test_units_b88_mismatch_rows`. Launcher `scripts/ctrl205_mismatch.sh`, from the frozen copies `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/src_ctrl205_two` (sections 1 to 6) and `src_ctrl205_fair` (section 7), two reads at a time. Output `logs/controller/ctrl205/`.

## 9. TEST results (complete 28/12/2026 21:41 EST; no read failed)

The gate passed on all 21 reads (7 controllers or memories x 3 tasks), each identical on every drone. CTRL-190 n=9, CTRL-187 n=9, CTRL-196 arm A n=3 (s2 and s3 were ready in time).
Chart: `docs/figures/ctrl205_mismatch.png`.

**Where each row falls below 95 %, against MPCOF tuned, over the 24 comparisons of section 5:**

| row | further | the same | less far | further in | less far in |
|---|---|---|---|---|---|
| R3-B, CTRL-190 | 3 | 15 | 6 | heavier (hold); lag (hold, T 5.5) | lighter, delay (T 5.5, 3.5); noise, everything (T 3.5) |
| R3-B, CTRL-187 | 3 | 13 | 8 | as CTRL-190 | as CTRL-190, and lag, push (T 3.5) |
| R3-B, CTRL-196 A | 2 | 19 | 3 | lag (hold, T 5.5) | delay, noise, everything (T 3.5) |
| PID tuned | 4 | 14 | 6 | heavier (all three); delay (T 3.5) | lag (all three); push (hold, T 5.5); everything (T 3.5) |
| Geometric tuned | 5 | 13 | 6 | lighter (all three); heavier, delay (T 3.5) | lag, push (all three) |
| PID untuned + tilt correction | 3 | 21 | 0 | lag (hold, T 5.5); everything (hold) | none |

**The main direction, everything at once.** On the hold and at T = 5.5 s R3-B and MPCOF fall at the same level (x1.5); beyond it R3-B keeps more flights (x2, hold: 53.4, 53.0 and 58.7 % for CTRL-190,
CTRL-187 and CTRL-196, against 36.6 %). At T = 3.5 s R3-B falls earlier, at x1.25 (88.3, 81.6 and 93.5 % against 95.4 %), and stays below.

**What it says**

- **R3-B does not hold up better than MPCOF in general.** It is better with slow motors and, on the hold and at T = 5.5 s, with a heavy drone. It is worse on the fast figure-8 with
  delay, noise and everything at once; both 9-seed arms are also worse on a light drone inside their own training range (x0.62: 93.3 and 92.9 % at T = 5.5 s, MPCOF 100).
- **The old PID with only the tilt correction does as well as any row.** It never falls earlier than MPCOF, and in "everything at once" from x1 to x1.5 it has the highest succ % in all three tasks. Compared with
  CTRL-196 A, R3-B's best arm, it falls later in 4 comparisons, at the same level in 20 and never earlier.
- **Tuning traded away tolerance.** The tuned PID and geometric rows fall first with slow motors (0.6 s: 60.0 and 63.4 % on the hold, every other row 100) and with a steady push. Their fast height loop pays with a wrong mass.
- **Sensor noise separates nobody on the hold or at T = 5.5 s** (100 % everywhere), and nobody flies a push of 20 mm.
- **Seeds differ a lot at the edge.** At T = 3.5 s, noise x8, CTRL-187's nine memories keep 0.4 to 100 %. CTRL-196 A is steadier there (99.9 to 100 %) but has only 3 seeds.

**The height-loop prediction of section 7: confirmed for MPCOF.** `pidabp`, which has MPCOF's height loop and no planner, falls with it: x0.5 0.0 % for both in all tasks; x1.6 12.9 / 29.0 / 66.1 % against MPCOF's
13.1 / 32.6 / 68.1 %. So R3-B's lead over MPCOF at x0.5 (all tasks) and x1.6 (hold, T = 5.5 s; at T = 3.5 s MPCOF leads) is a lead over that height loop, not over predictive control, and it must be written that way. `fgeo` holds x0.5 and x0.4 (99.9 % or more), `fpid` holds x1.6 (100 %); `fgeo` at
x1.8 and `fpid` at x0.4 keep none, past their thrust limits as computed. Not predicted: `fpid` loses flights at x0.5 (79.1 / 74.7 / 60.6 %) and `fgeo` at x1.6 on the hold (88.1 %) and at T = 5.5 s (94.1 %); the height law does not
explain these and the cause was not looked for.

**Without the ±10 % thrust offset (secondary, CTRL-190).** On the hold R3-B rises from 96.3 to 100 % at x1.6, from 50.7 to 92.4 % at x1.8 and from 55.6 to 73.4 % at x0.5. At T = 5.5 s, x1.6 rises from 90.7 to 100 %. At T = 3.5 s, x1.6 does not move
(27.1 and 28.4 %). So the offset costs R3-B part of its margin in slow flight; the fast-flight loss is something else.

**Limits**

- The 95 % rule is coarse: CTRL-196 A at x1.6 on the hold keeps 94.9 % and counts as falling with MPCOF, which keeps 13.1 %. Read the levels, not only the count.
- MPCOF, the PIDs and the geometric controller are one deterministic row each; no significance is claimed.
- These 35 drones were already used to compare the R3-B arms, and `pidabp` became a row after its CTRL-204 TEST read was seen (100 % everywhere), so both lean upwards. A paper needs the final read on fresh drones.
- `pidabp` and MPCOF could be given a faster height loop; that was not tried, and it would remove part of the mass losses.
- No wind force; the push is a torque.

All tables, as printed by `python -m wnn.control_bench.mismatch.report`:

```
CTRL-205: succ % (never more than 1 m off) on drones that differ from the model. TEST, 35 drones x 20 flights per level and seed; x1 of 'everything at once' = the standard
all-in read, 100 flights per drone. ± = SD over the seeds. * = outside what R3-B trained on. 'exact' = the drone every model describes.
  mass_light: R3-B trained on 0.62 to 1.38; MPCOF's design value 1.0
  mass_heavy: R3-B trained on 0.62 to 1.38; MPCOF's design value 1.0
  wear: R3-B trained on 0 to 0.2; MPCOF's design value 0
  lag: R3-B trained on no such change; MPCOF's design value 0.25
  delay: R3-B trained on no such change; MPCOF's design value 0
  noise: R3-B trained on no such change; MPCOF's design value none
  push: R3-B trained on no such change; MPCOF's design value 0, but it estimates a steady push in flight
  all: R3-B trained on the mass and torque spread of x1 and about half its motor loss, never its lag spread, delay or extra noise; MPCOF's design value 0

FIRST LEVEL BELOW 95 % | hold 10 s ('> x' = still above at the last level x)
controller                           mass_light  mass_heavy  wear    lag  delay  noise  push  all
─────────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                                 0.5         1.6   0.5    0.8     32   > 16    20  1.5
PID tuned                                   0.5         1.8   0.5    0.6     32   > 16    10  1.5
Geometric tuned                           > 0.4         1.6   0.5    0.6     32   > 16    10  1.5
PID untuned + tilt corr.                    0.5         1.6   0.5  > 0.8     32   > 16    20    2
R3-B 10 s flights (CTRL-190), n=9           0.5         1.8   0.5  > 0.8     32   > 16    20  1.5
R3-B (CTRL-187), n=9                        0.5         1.8   0.5  > 0.8     32   > 16    20  1.5
R3-B 128 starts (CTRL-196 A), n=3           0.5         1.6   0.5  > 0.8     32   > 16    20  1.5

FIRST LEVEL BELOW 95 % | figure-8, T = 5.5 s ('> x' = still above at the last level x)
controller                           mass_light  mass_heavy  wear    lag  delay  noise  push  all
─────────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                                 0.5         1.6   0.5    0.8     32   > 16    20  1.5
PID tuned                                   0.5         1.8   0.5    0.6     32   > 16    10  1.5
Geometric tuned                           > 0.4         1.6   0.5    0.6     32   > 16    10  1.5
PID untuned + tilt corr.                    0.5         1.6   0.5  > 0.8     32   > 16    20  1.5
R3-B 10 s flights (CTRL-190), n=9          0.62         1.6   0.5  > 0.8     24   > 16    20  1.5
R3-B (CTRL-187), n=9                       0.62         1.6   0.5  > 0.8     24   > 16    20  1.5
R3-B 128 starts (CTRL-196 A), n=3           0.5         1.6   0.5  > 0.8     32   > 16    20  1.5

FIRST LEVEL BELOW 95 % | figure-8, T = 3.5 s ('> x' = still above at the last level x)
controller                           mass_light  mass_heavy  wear  lag  delay  noise  push   all
────────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                                 0.5         1.6   0.5  0.8     24   > 16    20   1.5
PID tuned                                   0.5         1.8   0.5  0.6     32   > 16    20  1.25
Geometric tuned                           > 0.4         1.8   0.5  0.6     32   > 16    10   1.5
PID untuned + tilt corr.                    0.5         1.6   0.5  0.8     24   > 16    20   1.5
R3-B 10 s flights (CTRL-190), n=9          0.62         1.6   0.5  0.8     16      8    20  1.25
R3-B (CTRL-187), n=9                       0.62         1.6   0.5  0.6     16      4    10  1.25
R3-B 128 starts (CTRL-196 A), n=3           0.5         1.6   0.5  0.8     16     16    20  1.25

LIGHTER, mass x nominal | hold 10 s
controller                                exact         0.8        0.62       0.5 *     0.4 *
─────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0         0.0       0.0
PID tuned                                 100.0       100.0       100.0        79.1       0.0
Geometric tuned                           100.0       100.0       100.0       100.0     100.0
PID untuned + tilt corr.                  100.0       100.0       100.0         0.0       0.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0   98.2 ±2.1  55.6 ±10.7  4.6 ±4.1
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0   97.6 ±3.0  53.9 ±16.2  6.1 ±6.4
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  47.8 ±28.1  5.8 ±6.3

LIGHTER, mass x nominal | figure-8, T = 5.5 s
controller                                exact         0.8       0.62       0.5 *     0.4 *
────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0      100.0         0.0       0.0
PID tuned                                 100.0       100.0      100.0        74.7       0.0
Geometric tuned                           100.0       100.0      100.0       100.0      99.9
PID untuned + tilt corr.                  100.0       100.0      100.0         0.0       0.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  93.3 ±4.9  26.3 ±16.5  0.0 ±0.0
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  92.9 ±5.9  31.6 ±19.6  0.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  99.3 ±0.9  39.7 ±37.4  1.2 ±1.1

LIGHTER, mass x nominal | figure-8, T = 3.5 s
controller                                exact         0.8       0.62       0.5 *     0.4 *
────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0      100.0         0.0       0.0
PID tuned                                 100.0       100.0      100.0        60.6       0.0
Geometric tuned                           100.0       100.0      100.0       100.0      99.9
PID untuned + tilt corr.                  100.0       100.0      100.0         0.0       0.0
R3-B 10 s flights (CTRL-190), n=9     99.8 ±0.5   99.5 ±1.4  93.9 ±4.5  19.1 ±13.7  0.0 ±0.0
R3-B (CTRL-187), n=9                  98.2 ±4.7   99.3 ±1.5  91.0 ±7.2  18.0 ±15.8  0.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  98.8 ±1.1  39.3 ±36.8  0.0 ±0.0

HEAVIER, mass x nominal | hold 10 s
controller                                exact         1.2        1.38      1.6 *      1.8 *
─────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       13.1        0.0
PID tuned                                 100.0       100.0       100.0      100.0       61.7
Geometric tuned                           100.0       100.0       100.0       88.1        0.0
PID untuned + tilt corr.                  100.0       100.0       100.0       12.9        0.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  96.3 ±0.4  50.7 ±2.1
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  95.9 ±0.6  48.3 ±4.8
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  94.9 ±1.2  49.0 ±2.8

HEAVIER, mass x nominal | figure-8, T = 5.5 s
controller                                exact         1.2        1.38      1.6 *       1.8 *
──────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       32.6         0.0
PID tuned                                 100.0       100.0       100.0      100.0        66.9
Geometric tuned                           100.0       100.0       100.0       94.1         0.0
PID untuned + tilt corr.                  100.0       100.0       100.0       29.0         0.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  90.7 ±0.8  27.4 ±11.0
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  89.2 ±1.8  12.2 ±12.1
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  89.8 ±0.7  26.9 ±19.9

HEAVIER, mass x nominal | figure-8, T = 3.5 s
controller                                exact         1.2        1.38       1.6 *     1.8 *
─────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0        68.1       0.0
PID tuned                                 100.0       100.0       100.0       100.0       0.0
Geometric tuned                           100.0       100.0       100.0       100.0       0.0
PID untuned + tilt corr.                  100.0       100.0       100.0        66.1       0.0
R3-B 10 s flights (CTRL-190), n=9     99.8 ±0.5   99.9 ±0.3   99.0 ±1.7  27.1 ±16.0  0.0 ±0.0
R3-B (CTRL-187), n=9                  98.2 ±4.7  100.0 ±0.1   95.8 ±3.8   8.1 ±14.5  0.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  31.1 ±19.8  0.0 ±0.0

THRUST LOSS, each motor loses up to | hold 10 s
controller                                exact         0.2      0.36 *      0.5 *     0.65 *
─────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       88.0       37.1
PID tuned                                 100.0       100.0        99.1       70.4       34.6
Geometric tuned                           100.0       100.0       100.0       85.6       43.1
PID untuned + tilt corr.                  100.0       100.0       100.0       86.0       36.4
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0   99.9 ±0.2  80.8 ±3.4  38.3 ±2.7
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  80.5 ±2.8  38.1 ±2.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  83.0 ±2.4  38.8 ±1.1

THRUST LOSS, each motor loses up to | figure-8, T = 5.5 s
controller                                exact         0.2      0.36 *      0.5 *     0.65 *
─────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       85.3       36.0
PID tuned                                 100.0       100.0        98.9       67.7       33.3
Geometric tuned                           100.0       100.0       100.0       84.4       40.0
PID untuned + tilt corr.                  100.0       100.0       100.0       82.1       35.6
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0   99.9 ±0.2  75.0 ±2.7  35.8 ±2.3
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0   99.9 ±0.2  74.2 ±2.9  34.8 ±3.6
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  76.3 ±2.2  36.6 ±1.3

THRUST LOSS, each motor loses up to | figure-8, T = 3.5 s
controller                                exact         0.2     0.36 *      0.5 *     0.65 *
────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0      100.0       69.0       34.3
PID tuned                                 100.0       100.0       95.9       52.9       27.3
Geometric tuned                           100.0       100.0      100.0       62.0       31.4
PID untuned + tilt corr.                  100.0       100.0      100.0       68.6       34.3
R3-B 10 s flights (CTRL-190), n=9     99.8 ±0.5   99.9 ±0.4  98.4 ±1.4  59.9 ±3.0  26.9 ±2.6
R3-B (CTRL-187), n=9                  98.2 ±4.7   99.4 ±1.6  97.0 ±2.9  56.8 ±4.2  24.5 ±3.4
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  98.9 ±0.9  57.6 ±1.6  24.9 ±1.3

MOTOR LAG, settling time s (nominal 0.20) | hold 10 s
controller                                exact       0.3 *       0.4 *       0.6 *       0.8 *
───────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       100.0        29.1
PID tuned                                 100.0       100.0       100.0        60.0         0.0
Geometric tuned                           100.0       100.0       100.0        63.4        13.7
PID untuned + tilt corr.                  100.0       100.0       100.0       100.0       100.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0   99.9 ±0.1
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0   99.8 ±0.1

MOTOR LAG, settling time s (nominal 0.20) | figure-8, T = 5.5 s
controller                                exact       0.3 *       0.4 *       0.6 *       0.8 *
───────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0        99.9        17.6
PID tuned                                 100.0       100.0       100.0        59.0         0.0
Geometric tuned                           100.0       100.0       100.0        63.0        10.3
PID untuned + tilt corr.                  100.0       100.0       100.0       100.0        96.4
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0   99.9 ±0.2
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0   99.7 ±0.5

MOTOR LAG, settling time s (nominal 0.20) | figure-8, T = 3.5 s
controller                                exact      0.3 *      0.4 *      0.6 *       0.8 *
────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0      100.0      100.0       97.1         7.7
PID tuned                                 100.0      100.0       99.9       56.4         0.0
Geometric tuned                           100.0      100.0      100.0       59.0         0.3
PID untuned + tilt corr.                  100.0      100.0      100.0      100.0        85.4
R3-B 10 s flights (CTRL-190), n=9     99.8 ±0.5  99.7 ±0.6  99.6 ±1.0  98.2 ±2.9  89.7 ±10.9
R3-B (CTRL-187), n=9                  98.2 ±4.7  97.3 ±6.0  96.8 ±6.8  93.8 ±8.3  82.6 ±12.3
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  99.9 ±0.2  99.7 ±0.5  98.2 ±2.9  82.9 ±25.2

COMMAND DELAY, ms | hold 10 s
controller                                exact        10 *        16 *       24 *      32 *
────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0      100.0       0.0
PID tuned                                 100.0       100.0       100.0      100.0       0.0
Geometric tuned                           100.0       100.0       100.0      100.0       1.0
PID untuned + tilt corr.                  100.0       100.0       100.0      100.0       0.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  99.6 ±0.9  4.6 ±2.7
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  97.3 ±4.8  2.7 ±1.5
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  99.9 ±0.2  4.7 ±1.9

COMMAND DELAY, ms | figure-8, T = 5.5 s
controller                                exact        10 *        16 *        24 *      32 *
─────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       100.0       0.0
PID tuned                                 100.0       100.0       100.0       100.0       0.0
Geometric tuned                           100.0       100.0       100.0       100.0       0.0
PID untuned + tilt corr.                  100.0       100.0       100.0       100.0       0.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  53.6 ±30.8  0.0 ±0.0
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  33.4 ±22.0  0.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0   98.7 ±1.2  0.0 ±0.0

COMMAND DELAY, ms | figure-8, T = 3.5 s
controller                                exact        10 *        16 *      24 *      32 *
───────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       1.0       0.0
PID tuned                                 100.0       100.0       100.0     100.0       0.0
Geometric tuned                           100.0       100.0       100.0     100.0       0.0
PID untuned + tilt corr.                  100.0       100.0       100.0       0.0       0.0
R3-B 10 s flights (CTRL-190), n=9     99.8 ±0.5   99.8 ±0.4  59.9 ±33.2  0.0 ±0.0  0.0 ±0.0
R3-B (CTRL-187), n=9                  98.2 ±4.7   96.7 ±7.9  60.5 ±33.0  0.0 ±0.0  0.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.1  87.7 ±17.2  0.0 ±0.0  0.0 ±0.0

SENSOR NOISE (gyro and accelerometer), x datasheet | hold 10 s
controller                                exact         2 *         4 *         8 *        16 *
───────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       100.0       100.0
PID tuned                                 100.0       100.0       100.0       100.0       100.0
Geometric tuned                           100.0       100.0       100.0       100.0       100.0
PID untuned + tilt corr.                  100.0       100.0       100.0       100.0       100.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0

SENSOR NOISE (gyro and accelerometer), x datasheet | figure-8, T = 5.5 s
controller                                exact         2 *         4 *         8 *        16 *
───────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       100.0       100.0
PID tuned                                 100.0       100.0       100.0       100.0       100.0
Geometric tuned                           100.0       100.0       100.0       100.0       100.0
PID untuned + tilt corr.                  100.0       100.0       100.0       100.0       100.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0

SENSOR NOISE (gyro and accelerometer), x datasheet | figure-8, T = 3.5 s
controller                                exact         2 *         4 *         8 *      16 *
─────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       100.0     100.0
PID tuned                                 100.0       100.0       100.0       100.0     100.0
Geometric tuned                           100.0       100.0       100.0       100.0     100.0
PID untuned + tilt corr.                  100.0       100.0       100.0       100.0     100.0
R3-B 10 s flights (CTRL-190), n=9     99.8 ±0.5   99.8 ±0.5   99.7 ±0.9  83.7 ±19.7  0.1 ±0.3
R3-B (CTRL-187), n=9                  98.2 ±4.7   97.7 ±6.0  94.7 ±11.7  35.8 ±38.2  0.1 ±0.3
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0   99.9 ±0.1  3.8 ±3.4

STEADY PUSH, centre of gravity off by mm | hold 10 s
controller                                exact         2 *         5 *        10 *      20 *
─────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       100.0       0.0
PID tuned                                 100.0       100.0       100.0        92.9       0.0
Geometric tuned                           100.0       100.0       100.0        83.3       0.0
PID untuned + tilt corr.                  100.0       100.0       100.0       100.0       0.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0   99.4 ±1.0  0.0 ±0.0
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.1  0.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0   99.8 ±0.3  0.0 ±0.0

STEADY PUSH, centre of gravity off by mm | figure-8, T = 5.5 s
controller                                exact         2 *         5 *        10 *      20 *
─────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       100.0       0.0
PID tuned                                 100.0       100.0       100.0        94.1       0.0
Geometric tuned                           100.0       100.0       100.0        86.4       0.0
PID untuned + tilt corr.                  100.0       100.0       100.0       100.0       0.0
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.1  0.0 ±0.0
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  0.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.1  0.0 ±0.0

STEADY PUSH, centre of gravity off by mm | figure-8, T = 3.5 s
controller                                exact         2 *         5 *        10 *      20 *
─────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       100.0       0.0
PID tuned                                 100.0       100.0       100.0        96.4       0.0
Geometric tuned                           100.0       100.0       100.0        88.9       0.0
PID untuned + tilt corr.                  100.0       100.0       100.0       100.0       0.0
R3-B 10 s flights (CTRL-190), n=9     99.8 ±0.5   99.9 ±0.2   99.9 ±0.2   97.7 ±4.3  0.0 ±0.0
R3-B (CTRL-187), n=9                  98.2 ±4.7   98.3 ±4.5   98.8 ±2.9  81.1 ±19.7  0.0 ±0.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  0.0 ±0.0

EVERYTHING AT ONCE, x the all-in cell | hold 10 s
controller                                exact       0.5 *         1 *     1.25 *      1.5 *        2 *
────────────────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0       100.0       99.4       88.9       36.6
PID tuned                                 100.0       100.0        98.7       95.7       87.9       49.9
Geometric tuned                           100.0       100.0        99.6       97.3       91.1       61.9
PID untuned + tilt corr.                  100.0       100.0       100.0      100.0       95.4       57.6
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0  100.0 ±0.1  99.0 ±0.9  92.0 ±3.1  53.4 ±5.8
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  99.3 ±0.5  92.5 ±2.3  53.0 ±5.0
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  99.4 ±0.1  93.6 ±0.6  58.7 ±1.4

EVERYTHING AT ONCE, x the all-in cell | figure-8, T = 5.5 s
controller                                exact       0.5 *         1 *     1.25 *      1.5 *        2 *
────────────────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0       100.0        99.9       97.6       85.4       34.4
PID tuned                                 100.0       100.0        98.4       95.7       86.9       45.9
Geometric tuned                           100.0       100.0        99.5       97.4       90.4       59.9
PID untuned + tilt corr.                  100.0       100.0       100.0       99.9       92.9       55.1
R3-B 10 s flights (CTRL-190), n=9    100.0 ±0.0  100.0 ±0.0   99.9 ±0.2  98.7 ±1.2  88.3 ±4.4  43.7 ±5.4
R3-B (CTRL-187), n=9                 100.0 ±0.0  100.0 ±0.0  100.0 ±0.1  98.3 ±1.4  87.9 ±4.3  42.2 ±6.7
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  99.1 ±0.3  92.1 ±1.2  50.8 ±3.1

EVERYTHING AT ONCE, x the all-in cell | figure-8, T = 3.5 s
controller                                exact      0.5 *        1 *     1.25 *       1.5 *        2 *
───────────────────────────────────────────────────────────────────────────────────────────────────────
MPCOF tuned                               100.0      100.0       99.5       95.4        79.0       26.9
PID tuned                                 100.0      100.0       98.1       94.3        78.9       35.7
Geometric tuned                           100.0      100.0       99.1       97.0        89.3       55.3
PID untuned + tilt corr.                  100.0      100.0      100.0       99.4        90.7       47.7
R3-B 10 s flights (CTRL-190), n=9     99.8 ±0.5  99.8 ±0.3  98.8 ±1.1  88.3 ±4.2   61.3 ±6.3  12.7 ±3.4
R3-B (CTRL-187), n=9                  98.2 ±4.7  99.0 ±2.4  95.7 ±5.1  81.6 ±9.8  54.6 ±11.5   9.8 ±4.7
R3-B 128 starts (CTRL-196 A), n=3    100.0 ±0.0  99.8 ±0.3  99.5 ±0.7  93.5 ±3.9   69.7 ±9.4  19.4 ±5.5

LIGHTER, mass x nominal | hold 10 s: drones better/worse than MPCOF, s = seeds better
controller                            exact     0.8     0.62      0.5      0.4
──────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/29 s0  35/0 s9  35/0 s8
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/33 s0  35/0 s9  35/0 s7
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0   0/0 s0  35/0 s3  33/0 s2

LIGHTER, mass x nominal | figure-8, T = 5.5 s: drones better/worse than MPCOF, s = seeds better
controller                            exact     0.8     0.62      0.5      0.4
──────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/35 s0  35/0 s9   1/0 s1
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/35 s0  35/0 s7   0/0 s0
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/12 s0  35/0 s2  17/0 s2

LIGHTER, mass x nominal | figure-8, T = 3.5 s: drones better/worse than MPCOF, s = seeds better
controller                             exact      0.8     0.62      0.5     0.4
───────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/11 s0  0/20 s0  0/35 s0  35/0 s9  0/0 s0
R3-B (CTRL-187), n=9                 0/35 s0  0/25 s0  0/35 s0  35/0 s7  0/0 s0
R3-B 128 starts (CTRL-196 A), n=3     0/0 s0   0/0 s0  0/17 s0  35/0 s3  0/0 s0

HEAVIER, mass x nominal | hold 10 s: drones better/worse than MPCOF, s = seeds better
controller                            exact     1.2    1.38      1.6      1.8
─────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/0 s0  35/0 s9  35/0 s9
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0  35/0 s9  35/0 s9
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0  35/0 s3  35/0 s3

HEAVIER, mass x nominal | figure-8, T = 5.5 s: drones better/worse than MPCOF, s = seeds better
controller                            exact     1.2    1.38      1.6      1.8
─────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/0 s0  35/0 s9  35/0 s9
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0  35/0 s9  35/0 s8
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0  35/0 s3  35/0 s3

HEAVIER, mass x nominal | figure-8, T = 3.5 s: drones better/worse than MPCOF, s = seeds better
controller                             exact     1.2     1.38      1.6     1.8
──────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/11 s0  0/6 s0  0/27 s0  0/35 s0  0/0 s0
R3-B (CTRL-187), n=9                 0/35 s0  0/2 s0  0/34 s0  0/35 s0  0/0 s0
R3-B 128 starts (CTRL-196 A), n=3     0/0 s0  0/0 s0   0/0 s0  0/35 s0  0/0 s0

THRUST LOSS, each motor loses up to | hold 10 s: drones better/worse than MPCOF, s = seeds better
controller                            exact     0.2    0.36      0.5    0.65
────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/2 s0  4/12 s0  4/6 s7
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0  4/10 s0  4/5 s6
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0   4/8 s0  3/1 s3

THRUST LOSS, each motor loses up to | figure-8, T = 5.5 s: drones better/worse than MPCOF, s = seeds better
controller                            exact     0.2    0.36      0.5    0.65
────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/3 s0  3/14 s0  1/7 s7
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/3 s0  2/11 s0  1/7 s3
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0  4/10 s0  1/2 s1

THRUST LOSS, each motor loses up to | figure-8, T = 3.5 s: drones better/worse than MPCOF, s = seeds better
controller                             exact      0.2     0.36      0.5    0.65
───────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/11 s0   0/7 s0  0/14 s0  1/17 s0  0/9 s0
R3-B (CTRL-187), n=9                 0/35 s0  0/24 s0  0/21 s0  1/21 s0  0/8 s0
R3-B 128 starts (CTRL-196 A), n=3     0/0 s0   0/0 s0   0/2 s0  1/10 s0  0/6 s0

MOTOR LAG, settling time s (nominal 0.20) | hold 10 s: drones better/worse than MPCOF, s = seeds better
controller                            exact     0.3     0.4     0.6      0.8
────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/0 s0  0/0 s0  35/0 s9
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0  0/0 s0  35/0 s9
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0  0/0 s0  35/0 s3

MOTOR LAG, settling time s (nominal 0.20) | figure-8, T = 5.5 s: drones better/worse than MPCOF, s = seeds better
controller                            exact     0.3     0.4     0.6      0.8
────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/0 s0  1/0 s9  35/0 s9
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0  1/0 s9  35/0 s9
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0  1/0 s3  35/0 s3

MOTOR LAG, settling time s (nominal 0.20) | figure-8, T = 3.5 s: drones better/worse than MPCOF, s = seeds better
controller                             exact      0.3      0.4       0.6      0.8
─────────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/11 s0  0/12 s0  0/19 s0  16/19 s7  35/0 s9
R3-B (CTRL-187), n=9                 0/35 s0  0/35 s0  0/35 s0   5/29 s5  35/0 s9
R3-B 128 starts (CTRL-196 A), n=3     0/0 s0   0/3 s0   0/6 s0  15/11 s2  35/0 s3

COMMAND DELAY, ms | hold 10 s: drones better/worse than MPCOF, s = seeds better
controller                            exact      10      16       24       32
─────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/0 s0  0/19 s0  35/0 s9
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0  0/35 s0  35/0 s9
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0   0/2 s0  35/0 s3

COMMAND DELAY, ms | figure-8, T = 5.5 s: drones better/worse than MPCOF, s = seeds better
controller                            exact      10      16       24      32
────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/0 s0  0/35 s0  0/0 s0
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0  0/35 s0  0/0 s0
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0  0/19 s0  0/0 s0

COMMAND DELAY, ms | figure-8, T = 3.5 s: drones better/worse than MPCOF, s = seeds better
controller                             exact       10       16      24      32
──────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/11 s0  0/10 s0  0/35 s0  0/5 s0  0/0 s0
R3-B (CTRL-187), n=9                 0/35 s0  0/35 s0  0/35 s0  0/5 s0  0/0 s0
R3-B 128 starts (CTRL-196 A), n=3     0/0 s0   0/1 s0  0/35 s0  0/5 s0  0/0 s0

SENSOR NOISE (gyro and accelerometer), x datasheet | hold 10 s: drones better/worse than MPCOF, s = seeds better
controller                            exact       2       4       8      16
───────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/0 s0  0/0 s0  0/0 s0
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0  0/0 s0  0/0 s0
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0  0/0 s0  0/0 s0

SENSOR NOISE (gyro and accelerometer), x datasheet | figure-8, T = 5.5 s: drones better/worse than MPCOF, s = seeds better
controller                            exact       2       4       8      16
───────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/0 s0  0/0 s0  0/0 s0
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0  0/0 s0  0/0 s0
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0  0/0 s0  0/0 s0

SENSOR NOISE (gyro and accelerometer), x datasheet | figure-8, T = 3.5 s: drones better/worse than MPCOF, s = seeds better
controller                             exact        2        4        8       16
────────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/11 s0   0/8 s0  0/15 s0  0/35 s0  0/35 s0
R3-B (CTRL-187), n=9                 0/35 s0  0/35 s0  0/35 s0  0/35 s0  0/35 s0
R3-B 128 starts (CTRL-196 A), n=3     0/0 s0   0/0 s0   0/0 s0   0/1 s0  0/35 s0

STEADY PUSH, centre of gravity off by mm | hold 10 s: drones better/worse than MPCOF, s = seeds better
controller                            exact       2       5       10      20
────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/0 s0  0/20 s0  0/0 s0
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0   0/2 s0  0/0 s0
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0   0/4 s0  0/0 s0

STEADY PUSH, centre of gravity off by mm | figure-8, T = 5.5 s: drones better/worse than MPCOF, s = seeds better
controller                            exact       2       5      10      20
───────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/0 s0  0/2 s0  0/0 s0
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/0 s0  0/0 s0  0/0 s0
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0  0/1 s0  0/0 s0

STEADY PUSH, centre of gravity off by mm | figure-8, T = 3.5 s: drones better/worse than MPCOF, s = seeds better
controller                             exact        2        5       10      20
───────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/11 s0   0/6 s0   0/5 s0  0/34 s0  0/0 s0
R3-B (CTRL-187), n=9                 0/35 s0  0/35 s0  0/29 s0  0/35 s0  0/0 s0
R3-B 128 starts (CTRL-196 A), n=3     0/0 s0   0/0 s0   0/0 s0   0/0 s0  0/0 s0

EVERYTHING AT ONCE, x the all-in cell | hold 10 s: drones better/worse than MPCOF, s = seeds better
controller                            exact     0.5       1     1.25       1.5        2
───────────────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  0/3 s0  3/10 s2  20/11 s8  27/3 s9
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  0/2 s0   3/8 s3  20/10 s8  26/4 s9
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  0/0 s0   3/5 s0   20/6 s3  28/2 s3

EVERYTHING AT ONCE, x the all-in cell | figure-8, T = 5.5 s: drones better/worse than MPCOF, s = seeds better
controller                            exact     0.5       1     1.25       1.5         2
────────────────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/0 s0  0/0 s0  2/5 s8  7/12 s8  22/12 s8   21/8 s8
R3-B (CTRL-187), n=9                 0/0 s0  0/0 s0  2/5 s8  7/10 s8  21/11 s7  19/11 s7
R3-B 128 starts (CTRL-196 A), n=3    0/0 s0  0/0 s0  2/0 s3   8/2 s3   24/7 s3   27/2 s3

EVERYTHING AT ONCE, x the all-in cell | figure-8, T = 3.5 s: drones better/worse than MPCOF, s = seeds better
controller                             exact      0.5        1     1.25       1.5        2
──────────────────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9    0/11 s0  0/12 s0  3/31 s4  2/32 s0   2/31 s0  6/20 s0
R3-B (CTRL-187), n=9                 0/35 s0  0/24 s0  0/35 s1  0/35 s0   2/32 s0  3/26 s0
R3-B 128 starts (CTRL-196 A), n=3     0/0 s0   0/4 s0  3/14 s2  6/20 s1  10/22 s0  9/20 s0

MASS WITHOUT THE ±10 % THRUST OFFSET (secondary) | hold 10 s
controller                                            exact         0.8       0.62         0.5       0.4         1.2        1.38         1.6        1.8
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9, offset off    100.0 ±0.0  100.0 ±0.0  99.8 ±0.3  73.4 ±13.4  0.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.0  92.4 ±7.5

MASS WITHOUT THE ±10 % THRUST OFFSET (secondary) | figure-8, T = 5.5 s
controller                                            exact         0.8       0.62         0.5       0.4         1.2        1.38         1.6        1.8
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9, offset off    100.0 ±0.0  100.0 ±0.0  98.2 ±2.0  31.6 ±25.0  0.0 ±0.0  100.0 ±0.0  100.0 ±0.0  100.0 ±0.1  8.2 ±13.1

MASS WITHOUT THE ±10 % THRUST OFFSET (secondary) | figure-8, T = 3.5 s
controller                                           exact         0.8       0.62         0.5       0.4         1.2        1.38         1.6       1.8
─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
R3-B 10 s flights (CTRL-190), n=9, offset off    99.9 ±0.2  100.0 ±0.0  97.7 ±3.0  27.3 ±26.7  0.0 ±0.0  100.0 ±0.0  100.0 ±0.0  28.4 ±42.6  0.0 ±0.0
```
