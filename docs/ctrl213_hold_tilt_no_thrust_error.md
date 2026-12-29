# CTRL-213: why R3-B holds slightly less level without its random thrust error

Sections 1 to 5 written 29/12/2026, before any flight of this story (Plane CTRL-213; Luiz asked for it, 29/12). No training, no fix, no change to production code, no TEST or VAL flight.

## 1. The fact to explain

CTRL-210 (`docs/ctrl210_no_thrust_error.md`): on the 10 s hold the tilt is larger WITHOUT the random error on the hover thrust, on 18 of 21 R3-B memories. CTRL-190 0.765 to 0.828 deg (9 of 9), CTRL-196 arm A 0.382 to 0.394 (3 of 3),
CTRL-187 0.399 to 0.411 (6 of 9). Tilt = the angle between the thrust axis and the vertical (world frame), averaged over 8 to 10 s of every flight.

## 2. What the code says, read before any flight

The error `c` reaches the policy in TWO ways (`stage1.rs` collective_pwm, `episode_regime.rs` anchor_controller and feed_live_obs):

1. **The thrust itself.** The thrust command is `nominal hover command x (1 + c)` plus what the policy adds. `c` is +-10 % of the motor COMMAND; thrust goes with its square, so the thrust is off by -19 to +21 %.
2. **An input.** The same number, constant for the whole flight, is the input `coll_cmd` of the policy, cut into 11 intervals by 10 cuts. Without the error every flight of every drone sits in ONE interval. With it, the flights spread over all 11.

So "without the error" also means "always the same value on one input", and the two can be separated: the cuts of that one input can be moved in the scorer's call so that the policy is SHOWN another value than the one it flies with.

## 3. Questions and how each is answered

| question | measure |
|---|---|
| Does the effect exist outside TEST? | A against B below, per memory; if not, that is the finding |
| Average or a few flights? | the distribution of the paired per-flight difference; share of flights worse; the mean without the 5 % largest |
| Lean or oscillation? | per flight, over 8 to 10 s: the mean lean vector (body-axis thrust direction seen in the world) and the rms around it, in the bands under 1, 1 to 10 and over 10 Hz; the main frequency between 1 and 8 Hz over 4 to 10 s |
| Which part of the flight? | tilt per second of flight |
| Thrust route or input route? | the 2 x 2 below |
| Is zero special? | fixed errors -10, -5, -2, -0.1, 0, +0.1, +2, +5, +10 %; and every one of the 11 intervals shown at zero error |
| Does a non-zero error cancel a real mismatch? | tilt against (command needed for this mass and motor wear) / (command at the start), at fixed error and across errors |
| Cells visited, and written? | the policy's own inputs recorded on the training simulator, with and without the error; then, on the SAME recorded states, the `coll_cmd` bits replaced by those of each interval |
| Does the mean over uniform +-10 % give the standard number? | the 11 intervals weighted by their width against the standard condition |

The 2 x 2, the same flights in all four:

| | shown: the random value | shown: zero |
|---|---|---|
| **flown: the random error** | A (the standard) | C |
| **flown: zero** | D | B (CTRL-210's condition) |

Input route = C - A and B - D. Thrust route = B - C and D - A.

## 4. Flights

- **Drones:** 35 units, seeds 99770001 to 99770035: not TEST (99990101 to 99990135), not the reserved block up to 99990400, not a VAL or training seed (the script refuses otherwise). **They are used up by this study: the final 35 fresh drones must be others.**
- **Cell:** the standard all-in cell, 10 s hold, mocap. Everything but the error and the shown value is the captured production call, bit for bit.
- **Memories:** CTRL-196 A s1 to s3, CTRL-190 s1 to s5, CTRL-187 s1 to s3, all at 15 000 it. A to D: 100 flights per drone; the sweeps: the first 40.
- **Gates:** the tilt from the traces equals the standard attitude reader's on the same drone; showing the interval a flight is in anyway changes nothing, bit for bit.
- **Intervals:** 95 %, by resampling the 35 drones. Drones, not flights, are the independent unit; whether it holds across trainings is read from the memories' signs.

## 5. Read as

- *Input route:* C - A and B - D carry the effect and B - C, D - A do not. *Thrust route:* the reverse.
- *Zero is special* only if +-0.1 % is on zero's side and +-2 % is not, beyond what the interval edges explain. A step at a cut is the input route, not a special zero.
- *A mismatch is cancelled* if the tilt is lowest where the start command matches the needed one, over drones and masses.
- The effect is 3 to 8 % of the tilt; a mechanism that moves the tilt by less than that, or in the wrong direction, does not explain it.

Files: `mismatch/thrust_error_probe.py` (flights), `mismatch/thrust_error_report.py` (numbers), output `logs/controller/ctrl213/`. Wheel `wnn7/site118_path`, CPU only, nice 15, one process, 4 threads.

### 5.1 Added 29/12/2026 12:58 EST, after the flights of section 4 were read, before its own flights

- Section 4's list was cut to nine memories to save time: CTRL-196 A s1 to s3, CTRL-190 s1 to s4 and s7 (s7 in place of s5, because it carries the largest effect in CTRL-210), CTRL-187 s1.
- The input route won in the arms that show the effect, so one more pair of conditions asks WHICH neurons carry it: the random error flown, and only the thrust neurons shown zero (E), or only the roll, pitch and heading neurons (F). Against A and C.
  The wires of the thrust neurons are moved to a row no neuron reads, with the same cuts. Gate: both groups shown the true interval changes nothing, bit for bit.

## 6. Result (29/12/2026; nine memories, 6 conditions x 3 500 flights and 24 x 1 400 each)

**The answer:** it is not the thrust. The policy also READS its starting thrust command as an input, and without the error that input sits in the same middle interval in every flight; there these memories wobble a little more than on average.
The roll, pitch and heading neurons that read this input carry it. Zero error is one point on a curve with steps, not a special point.

### 6.1 The effect exists outside TEST, with the same size per memory

Hold tilt, deg, mean over 35 drones x 100 flights; in brackets the 95 % interval over drones.

| memory | A standard | B no error | B - A | B - A on TEST (CTRL-210) |
|---|---|---|---|---|
| CTRL-196 A s1 | 0.322 | 0.332 | +0.010 (+0.007 to +0.014) | +0.009 |
| CTRL-196 A s2 | 0.506 | 0.517 | +0.011 (-0.003 to +0.027) | +0.010 |
| CTRL-196 A s3 | 0.475 | 0.488 | +0.013 (+0.003 to +0.023) | +0.016 |
| CTRL-190 s1 | 0.738 | 0.847 | +0.109 (+0.072 to +0.150) | +0.071 |
| CTRL-190 s2 | 0.432 | 0.445 | +0.013 (+0.003 to +0.022) | +0.010 |
| CTRL-190 s3 | 1.096 | 1.144 | +0.048 (+0.022 to +0.076) | +0.055 |
| CTRL-190 s4 | 1.542 | 1.645 | +0.103 (+0.057 to +0.174) | +0.076 |
| CTRL-190 s7 | 1.940 | 2.181 | +0.242 (+0.207 to +0.275) | +0.250 |
| CTRL-187 s1 | 0.481 | 0.477 | -0.004 (-0.020 to +0.011) | -0.005 |

So it belongs to the memory, not to the drones: the stored TEST reads and 35 other drones agree on every memory, the one without the effect included.

### 6.2 Which route (measured)

| memory | input route: C - A / B - D | thrust route: B - C / D - A |
|---|---|---|
| CTRL-196 A s1 | +0.020 / +0.006 | -0.010 / +0.004 |
| CTRL-196 A s2 | 0.000 / +0.017 | +0.010 / -0.007 |
| CTRL-196 A s3 | +0.016 / +0.038 | -0.003 / -0.025 |
| CTRL-190 s1 | +0.126 / +0.095 | -0.016 / +0.015 |
| CTRL-190 s2 | 0.000 / +0.016 | +0.013 / -0.003 |
| CTRL-190 s3 | +0.056 / +0.056 | -0.008 / -0.008 |
| CTRL-190 s4 | +0.112 / +0.060 | -0.009 / +0.043 |
| CTRL-190 s7 | +0.235 / +0.248 | +0.007 / -0.006 |
| CTRL-187 s1 | +0.009 / -0.011 | -0.014 / +0.007 |

- **Mean of the two estimates, five CTRL-190 memories: input +0.100, thrust +0.003 of a total of +0.103 deg.** CTRL-196 A: input +0.016, thrust -0.005 of +0.011.
- On CTRL-190 s2 and CTRL-196 A s2 the effect is about 0.01 deg and the two estimates of a route disagree; there the split is not settled.
- **Which neurons (5.1), CTRL-190 s1, s3, s4, s7:** only the thrust neurons shown zero: +0.008, +0.004, -0.023, -0.051. Only the roll, pitch and heading neurons: +0.071, +0.037, +0.094, +0.238, that is 56, 66, 84 and 101 % of C - A.
  12 to 28 % of the roll and pitch neurons have a wire on this input, against 95 to 98 % of the thrust neurons. On CTRL-196 A and CTRL-187 the parts are 0.02 deg or less and show no pattern.

### 6.3 The other questions

- **Is zero special? No.**
  - +-0.1 % sits in zero's interval and behaves like zero: 0.001 to 0.040 deg away, both signs. That spread is the noise of this measurement (the smallest change makes a wobbling flight take another course), so differences of 0.01 deg on 1 400 flights mean nothing.
  - What counts is the shown interval. At zero thrust error, tilt over the 11 shown intervals (from -10 % to +10 %; zero's interval in bold):

  | memory | tilt, deg |
  |---|---|
  | CTRL-190 s7 | 1.96 1.86 1.88 2.22 2.20 **2.19** 2.12 1.78 1.73 1.69 1.68 |
  | CTRL-190 s1 | 0.55 0.53 0.56 0.79 **0.85** 0.81 0.76 0.79 1.02 0.87 0.77 |
  | CTRL-190 s4 | 1.36 1.61 1.50 1.49 1.66 **1.70** 1.56 1.60 1.68 1.75 1.60 |
  | CTRL-190 s3 | 1.03 1.04 1.06 1.08 1.13 **1.16** 1.13 1.20 1.22 1.19 0.65 |
  | CTRL-196 A s3 | 0.50 0.52 0.53 0.50 0.50 **0.49** 0.48 0.44 0.46 0.45 0.37 |

  - The steps lie at the cuts (CTRL-190 s7: 2.12 to 1.78 at +3.4 %, 1.88 to 2.22 at -3.9 %). With zero shown, really flying -10 to +10 % moves the tilt of s7 by 0.07 deg in all, against 0.55 for the shown value.
  - Zero's interval is above the memory's own average on 8 of 9 memories, and is the worst on none (5th to 10th of 11 from the best).
- **The mean over +-10 %:** the 11 intervals weighted by their width give 0.749 / 0.432 / 1.088 / 1.586 / 1.943 on CTRL-190 against 0.739 / 0.431 / 1.093 / 1.591 / 1.979 for the standard condition on the same flights. It reproduces the standard number.
- **Average or a few flights?** The average. 54 to 60 % of the flights are worse on the CTRL-190 memories, on 26 to 35 of 35 drones; without the 5 % largest changes 55 to 112 % of the effect stays.
- **Lean or oscillation?** Oscillation. s7: the rms around the mean goes from 2.28 to 2.56 deg, the mean lean from 0.37 to 0.39. The main frequency is 1.1 to 1.9 Hz on CTRL-190 (2.3 to 2.4 Hz on CTRL-196 A s1) and does not change. It is the slow wobble already known, a little larger; not a new one, and here not at 3 Hz.
- **When?** Not at the start: in the first two seconds B is within 0.07 deg, mostly slightly better. The difference appears after 2 to 4 s, when the wobble is all that is left, and stays to the end.
- **Mass and wear:** no. The tilt change from flying the error (C - B) does not follow how much of the mismatch between start thrust and needed thrust the error removes (correlation -0.05 to +0.11). A non-zero error does not cancel anything that matters after 8 s: the height loop has long corrected the thrust.
- **Cells:** without the error the hold visits FEWER distinct cells (17 to 29 % fewer), but not less written ones: 0.1 to 1.1 points MORE of the reads hit a written cell, on 9 of 9 memories. So "less trained cells at zero" is ruled out.

### 6.4 Measured and inferred

- **Measured:** everything in 6.1 to 6.3.
- **Inferred:** a memory has slightly different roll and pitch responses for each interval of this input, because a neuron with a wire on it uses other cells. Nothing in training asks these to be equal, so some intervals wobble more. On s7 this is visible in the recordings (roll commands about 7 % larger in the
  intervals with the larger wobble); on the other memories the size of the commands does not explain the curve.
- **Not settled:** why the middle is on the worse side on 8 of 9 memories and on 18 of 21 on TEST. Every interval gets about as many training flights, so it is not a lack of flights. The middle reads slightly more written cells, which would fit "more written, stronger response, more wobble", but that link holds clearly on s7 only.

### 6.5 What it suggests

- **For the paper:** "R3-B starts from a thrust that is off, the rivals do not" stays true and stays a handicap in fairness terms, but it is not the reason for R3-B's hold or tilt gap. Two details for the wording: the error is +-10 % of the motor COMMAND, so -19 to +21 % of the THRUST; and the policy is not blind to it, because it
  reads the starting command as an input (in 11 steps of 1 to 3 %).
- **For training (a suggestion, not built):** the roll, pitch and heading neurons have no use for this input in the physics of a hold: once the height is right it says nothing about the attitude. Taking it away from them (the thrust neurons keep it) would remove this scatter and free their wires. Expected gain: small, at most the 0.01 to 0.25 deg seen here;
  the wobble itself, 0.3 to 2 deg, stays. It is a clean-up, not the way to close the gap.
- Reading the tilt "without the error" as better or worse says little about a recipe: it samples one interval of eleven.

### 6.6 Limits

Nine of 21 memories. The cell counts come from the training simulator, not from the scored flights. The 35 drones 99770001 to 99770035 are used up. Numbers: `logs/controller/ctrl213/report.yaml`.
