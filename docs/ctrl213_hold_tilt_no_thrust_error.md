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
