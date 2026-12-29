# CTRL-215: is R3-B's hover thrust error realistic?

29/12/2026 (Plane CTRL-215; Luiz: "if the random hover thrust error is realistic, we should add it to the classical controllers"). Reading and arithmetic only: no controller flown, no TEST or VAL drone read,
no training. Follows `docs/ctrl215_classical_thrust_error.md`, whose section 8 left this point open.

## 1. Answer

- **Not as it stands.** +-10 % of the command is -19 to +21 % of thrust. For a Crazyflie 2.1 brushless with its default firmware (it corrects for battery voltage) the evidence supports about **+-5 % of thrust, +-10 % at
  most**, that is +-2.5 to +-5 % of the command. Without the correction, a whole battery gives about -16 to -24 % from start to end: +-8 to +-12 % around the middle, still about half of today's range.
- **It counts the same thing twice.** Every drone here already carries an unknown mass and unknown motor wear. At hover a wrong thrust and a wrong mass are the same error, and those two already
  cover more than the measured thrust errors.
- **R3-B is told the value of its error** (`coll_cmd` input). On a real drone nobody knows it. So it is a varied starting command, not a model of an unknown thrust error.
- **Recommendation: (c), no row carries it in the scored test** (section 6).

## 2. What the simulator already has

| error | size in the standard test | known to the controller? | where |
|---|---|---|---|
| mass | x U(0.62, 1.38) per flight | no | `scoring/stress_cells.py` `ALL_LEVELS` |
| motor wear (thrust factor of each motor, loss only) | x U(0.64, 1.00) per motor, fixed per drone | no | same; `motor_asym` in `controller.rs` |
| limit on the two together | weakest-motor thrust-to-weight >= 1.44, flights below are redrawn | - | `tw_floor` |
| R3-B's `c` | command x U(0.9, 1.1) per flight | **yes, R3-B; ignored by the rest** | `control/training.py`, `stage1.rs` |
| battery voltage | **not simulated**: a search of `src/wnn/control`, `control_bench` and the controller crate for battery / voltage / vbat / sag finds nothing | - | - |

**Where the 10 % comes from.** `training.py` describes `collective_cmd_jitter` as "commanded-collective variation", so that a controller does not only ever see hover. It cites no source. It was a training
variety, and was read as a "hover thrust error" only later. The brushless numbers elsewhere are sourced (THRUST_MAX 0.2 N, mass 39.3 g); this one is not.

**The simulated command stands for the compensated one.** `thrust = 0.2 N x pwm²`, with `pwm² = counts / 65535` (`docs/disturbance_param_sources.md`, "The unit mapping"). In the firmware those counts are a
force request, turned into a motor voltage with the measured battery voltage afterwards. The error to model is therefore what is left after that correction.

## 3. Double counting

At level hover the vertical motion depends on one number only: thrust at the assumed command divided by weight = mean(wear) x (1 + c)² / mass factor. A drone cannot tell a weak battery from a heavy load by hovering.

That number minus 1, from 3 million random draws of the distributions above (own random seed, no project drone):

| | mean | SD | 5 % to 95 % | extremes | further than 20 % off |
|---|---|---|---|---|---|
| mass + wear (classical rows today) | +1.8 % | 15.7 % | -20 to +30 % | -30 to +58 % | 21 % of flights |
| with `c` at +-10 % of the command (R3-B today) | +2.1 % | 19.7 % | -27 to +38 % | -43 to +89 % | 32 % of flights |
| with an extra +-5 % of thrust instead | +1.8 % | 16.0 % | -21 to +30 % | -33 to +64 % | 21 % of flights |

So the classical rows already fly with a hover thrust that is typically 16 % wrong. A realistic extra error changes almost nothing (15.7 to 16.0 %); today's adds a quarter.

**Where `c` is not the same as mass or wear:** it moves only the starting command, not the strength of each correction or the maximum thrust; and it can point upwards, while wear only loses thrust (a light drone does point upwards).
**What wear leaves out:** the fall during a flight. Over 10 s it is small: in the Bitcraze flight below, 12.5 % of command over about 270 s, or 0.5 % per 10 s.

## 4. Measured

Sources opened on 29/12/2026. "Read from the plot" and "computed" are ours, not the authors' numbers.

**Battery, brushless, no compensation**
- Bitcraze firmware pull request 1526, comment of 22/09/2025 (tobbeanton): stock brushless with 40 g of weights, 73 g in all. Text: 75 % command at about 3.5 V at the start, 90 % at about 3.0 V at the end.
  Its plot, read by eye: about 48 000 counts at 3.75 V, 54 000 at 3.35 V (the firmware's low-battery level), 58 500 at the end. **+12.5 % of command down to low battery, about +20 % to empty.** Nearly twice our weight, so more sag than ours.
- Computed from the firmware's own curve (`platform_defaults_cf21bl.h`, VMOTOR2THRUST0..3) at our hover, 0.0964 N per motor: thrust goes with voltage to the power 1.57. At a fixed duty, 3.75 to 3.35 V gives
  **-16 %**, 4.0 to 3.35 V gives **-24 %**. In our command units, +-4 to +-7 % around the middle.
- Bitcraze blog, "Keeping Thrust Consistent as the Battery Drains", 20/10/2025: "a dropping battery voltage means a dropping thrust for the same command". No percentage given.

**Battery, brushless, with compensation**
- The firmware documentation, "Battery Compensation": on by default for the Crazyflie 2.1 Brushless; `motors.c` `motorsCompensateBatteryVoltage` does it. Merged on 31/10/2025: older firmware does not have it for this drone.
- The blog's "Thrust Verification" plot, read by pixel: around our hover command (28 000 to 35 000 counts) the points lie mostly within -3 to +2 % of the ideal line, extremes +-5 %; at 20 000 to 24 000 counts they are
  3 to 6 % high; above 36 000 within about +-3 %. One thrust stand, so this holds no unit-to-unit spread.

**Unit to unit, brushless**
- Same pull request, comment of 25/09/2025 (ratheron): "some motors have slightly different thrust curves", two drones. Read by pixel from the plot: the used drone gives **about 6 to 8 % less** at the same motor voltage.
  This is an upper estimate (outer edges of the clouds), and it is two drones, not a spread. No published spread over many units was found.
- Same thread: one team's flight value was judged "a large gap" from another's curve (about 0.64 N against 73 g, 0.72 N: 11 %), not explained there. Two other checks did land on the curve.

**Crazyflie 2.x with brushed motors (not our drone)**
- Lambert 2019 (arXiv:1901.03737), section VII: hover commands of the motors "shift by over 10% following a collision". Appendix A: "a clear inverse relationship" of battery voltage and thrust, no number.
- Neural-Swarm (arXiv:2003.02992): calibrates **each** Crazyflie on a load cell against battery voltage, because single-motor models "are not very accurate".
- Kooi and Babuška (arXiv:2103.09043), section V-B: height offset in the real flights; hover command raised by hand from 42 000 to 48 000, **+14 %**, for "a slight inaccuracy of the motor thrust equation".
- NanoBench (arXiv:2603.09908): four hover flights from about 4.2 to 3.1 V, meant for exactly this question; the paper gives no loss in percent, and the flight files were not analysed here.

**Our own firmware gives one more:** its height controller starts from `PID_VEL_THRUST_BASE` 30 000, which on the compensated curve is 95.0 % of the 39.3 g weight. Bitcraze itself ships a 5 % error and leaves it to the integral.

## 5. What others train with

| source | drone | thrust range | mass range beside it |
|---|---|---|---|
| Sánchez Roncero 2026, arXiv:2609.37316, Table II | **CF brushless, 38 g, compensation on** | **+-5 % shared by the motors, +-3 % per motor**; battery simulated apart from it | +-5 % |
| Gräfe 2026, arXiv:2603.05944, section VI-A | **CF brushless** | **+-20 %** "motor thrusts and torques scalings"; conclusion: 10 to 20 % "effectively bridges" the gap | +-10 % |
| Molchanov 2019, arXiv:1903.04628, Table I and results rows 6 to 8 | CF 2.0 and two larger | thrust-to-weight U(1.8, 2.5), nominal 1.9; around nominal, 20 % best of 10 / 20 / 30 % | in the same draw |
| SimpleFlight (Chen 2025), arXiv:2412.11764, Table II | CF 2.1 | tests +-10 and +-30 %. A thrust constant 30 % wrong: 0.107 m; calibrated and +-10 %: 0.034 m. Its rule: measure thrust and mass, randomise only what cannot be measured | the same two sizes |
| Kaufmann 2022, arXiv:2202.10796, Table II | 0.77 kg | thrust constant **+-0 %** | +-30 % |
| Eschmann 2024, arXiv:2311.13081 | CF 2.1 | none; names battery level as future work | none |
| AirGym, arXiv:2504.15129, section IV-C | larger, PX4 | a test, not a range: +-20 % hover throttle leaves the height -0.64 / +0.43 m off with their policy | - |

**The point that decides it:** two groups with our drone use +-5 % and +-20 % of thrust, but beside a mass of only +-5 and +-10 %. Kaufmann has the large mass range and no thrust range. We have mass +-38 % and wear down to -36 %
already. No source opened puts +-20 % of thrust on top of errors that large. Gräfe's +-20 % shows that today's size alone is within training practice; it is a training margin, not a measured error.

**Not found:** thrust loss in percent over a flight at our weight; hover command against voltage with compensation on, in flight; thrust spread over a batch of Crazyflies. A drone with a power supply or a few batteries would settle all three.

## 6. Recommendation

| choice | for | against | new reads |
|---|---|---|---|
| (a) all rows, today's size | nothing of R3-B is lost | two to four times too large, counted twice, and R3-B alone is told the value | none for the three classical rows; LQI needs Rust and a read |
| (b) all rows, realistic size: +-2.5 % of command (+-5 % of thrust) | defensible size | still counted twice; effect too small to see (section 3) | every R3 row, and the classical rows again |
| **(c) no row carries it** | one condition for all; every remaining error is unknown to every row; mass and wear cover it | R3-B was trained with it, and flies slightly outside its training habit | see below |

**(c).** The base is done: CTRL-210 read R3-B 128 starts (CTRL-196 A, n = 3) without the error, also CTRL-187 and CTRL-190 (n = 9 each), and the published classical rows, LQI included, never had it. Still to read without it: each contender the
one table shows (CTRL-207, 208, 209, 211, 212, 216) once trained; no new training. The reader and gate exist (`mismatch/no_thrust_error.py`). The final read on 35 new drones: error off for all.

**What (c) changes, stated so that it is not chosen for its result:** almost nothing for the base. Succ at T = 3.5 s 99.49 to 99.51 %, hold position 0.110 to 0.112 m. At T = 5.5 s RMSExyz becomes 0.125 m against MPCOF's 0.116 m; under (a) it is 0.119
against 0.129 m. So (c) is the less favourable choice for R3-B there. CTRL-190 gains 0.53 points of succ at T = 3.5 s.

**In the paper:** training may keep the varied command as it is; it needs no claim of realism. Say: "every controller assumes the nominal hover thrust; the true mass (+-38 %) and the motors' thrust loss (up to 36 %)
are unknown to all, so the assumed hover thrust is wrong by 16 % (SD), which is more than the battery and unit differences we found measured."

If Luiz prefers (a), its results stand, but it should be called a stress test and not a realistic error, and the text must say that R3-B sees the value.
