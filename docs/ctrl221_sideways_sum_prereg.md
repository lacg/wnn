# CTRL-221: R3-B with the running sum of its sideways position error (prereg)

**Status: FROZEN** (29/12/2026 17:20 EST). Luiz ruled (b): 15 s training flights with the wide cuts, and a base with 15 s flights and no sum. Nothing had been trained beyond 200-iteration smoke tests, and no VAL or TEST drone flown with it, when it froze.

Every number in sections 3 to 6 comes from **private drones** (seeds from 221500001 on) that no training, tuning, VAL or TEST pool uses, or from the smoke tests.

## 1. The question

The ordinary day gives every flight a constant attitude error. The drone holds a wrong level and stands off its point. A running sum of the sideways error removes that on the classical rows
(CTRL-220). R3-B has no memory of a standing sideways offset. Does the same sum, given as an input, take the offset away?

**Evidence against:** CTRL-131 gave a teacher-trained controller two rows of the same kind, with a leak. It was not adopted: the hold got worse.

## 2. The one change

CTRL-219's R3-B, command for command, plus `--sideways-sum near`: two inputs, `e_x_i` and `e_y_i` (world x and world y).

- **The sum:** S <- S + error x 1 ms at every physical step. The error is the reference minus the **measured** position, what the position sensor gives, in training and in flight.
- **Reset:** zero at the start of each flight. **Bound:** 1 m s per axis. **Wait:** it stands still while the lean hint is at its tilt limit.
- The add, the bound and the wait are the shared code of the classical rows (`sideways_integral.rs`).
- **It follows the height sum** in sensing, step, reset, bound and wait. One difference: the height sum is folded into the height hint, this one is two inputs of its own.
- No observer, no teacher, nothing of the MPCOF model.
- **Wires:** each neuron keeps its 24 wires. Some move to the new rows, only inside their own group: world x with pitch, world y with roll. The other inputs, their cuts and all draws stay.

| | CTRL-219 | CTRL-221 |
|---|---|---|
| inputs | 36 | 38 |
| cuts | 360 | 380 |
| neurons x wires | 256 x 24 | 256 x 24 |

The 20 new cuts cost 80 bytes. The number of memory cells is learned, so its KB is known only after training. After 200 iterations it was 4 122 cells against 4 031.

## 3. How the cuts were chosen

The three CTRL-196 memories (15 000 iterations) flew the ordinary day with the sum computed and read by no neuron (`teacher_free/sum_range.py`). These memories do not correct the offset and were
trained on the older conditions, so the values are what an R3-B sees before it learns to use the sum. Size of the sum, m s, both axes, three memories:

| flights | 50 % below | 90 % below | 95 % below | 99 % below | largest |
|---|---|---|---|---|---|
| training mix, 5 s (900 flights) | 0.18 | 0.44 | 0.52 | 0.70 | 1.00 |
| training mix, 15 s (600 flights) | 0.32 | 1.11 | 1.42 | 1.94 | 3.03 |

These pool the values read at every full second. Cuts: five per side, even steps in log, the same for every seed.

- **near**, for 5 s training flights: 0.05, 0.089, 0.158, 0.281, 0.5. Bound 1. 5.9 % of the training values lie beyond the last cut.
- **wide**, for 15 s training flights: 0.05, 0.115, 0.265, 0.609, 1.4. Bound 2. 5.3 % beyond the last cut.

`near` cannot use the wide cuts: 2.4 % of the values of a 5 s flight pass 0.609 and none passed 1.4, so those cells would hardly be trained. The price of `near` shows in flight, where the sum grows longer.
Share of the values beyond 0.5, uncorrected: hold 25 %, T=15 76 %, T=5.5 42 %, T=3.5 23 %. Beyond the last cut the memory sees only "large".

## 4. Is a 5 s training flight long enough?

**Barely. Three looks say the sum carries little new information in 5 s.**

**The sum against the later offset.** Hold, 200 flights per memory. How much of the offset at 16 to 20 s is explained (R2) by the inputs at a given time; range over the three memories:

| time | the sum alone | the present error alone | both |
|---|---|---|---|
| 3 s | 0.05 to 0.16 | 0.30 to 0.64 | 0.31 to 0.65 |
| 5 s | 0.23 to 0.47 | 0.70 to 0.83 | 0.70 to 0.83 |
| 10 s | 0.70 to 0.81 | 0.80 to 0.95 | 0.85 to 0.95 |
| 15 s | 0.85 to 0.91 | 0.79 to 0.94 | 0.88 to 0.95 |
| 20 s | 0.92 to 0.95 | 0.87 to 0.95 | 0.94 to 0.98 |

Up to 5 s the sum adds nothing to the error R3-B already reads. **The cause is the start:** the flight begins up to 0.5 m off, and the way in leaves about 0.14 m s in the sum after 1 s. The standing
offset, 0.07 to 0.09 m, needs about 2 s to add as much. The limit of this look: these memories do not use the sum. Once one does, the error shrinks and the sum is what holds the correction.

**The PID with the same sum.** Hold, 8 private drones, position error over the last fifth of the flight, m, with CTRL-220's tuning of `pidabp`:

| flight | without | with | less by |
|---|---|---|---|
| 5 s | 0.262 | 0.235 | 10 % |
| 10 s | 0.210 | 0.180 | 14 % |
| 15 s | 0.194 | 0.132 | 32 % |
| 20 s | 0.186 | 0.104 | 44 % |

A law that already knows how to use the sum gains 10 % in 5 s. That is the reward the training can find.

**The credit.** The discount is 0.99 per 10 ms decision, so a decision is credited for about 1 s. The memory therefore cannot learn "let the sum build up now for later". It can learn "with this sum, lean this way", if the
sum tells something in the flights it sees.

Other options of the arm:

- **128 starts:** no conflict in the code; every start begins its own sum at zero. The start offset is the disturbance described above.
- **Figure-8:** no conflict. The sum takes the path minus the measured position. On T=15 the uncorrected sum passes the bound of 1 for 62 % of the values.
- **Finer cuts:** the two work together (tested); not used here.

## 5. Ruled: (b)

1. **The training flight.** (a) Fly `near` with 5 s as specified: one change against CTRL-219, but a "no" would not say whether the sum fails or the flight is too short.
   (b) The smallest fix: `--episode-s 15 --sideways-sum wide`. This is a second change, so it needs its own base, CTRL-219 with `--episode-s 15`, three seeds. Proposed: (b).
2. **Or fold the sum into the lean hint,** as the height sum is. The formula then does the correcting and little has to be learned. But it makes the hint stronger, while the plan leans to replacing the hints. Not proposed.

Not proposed either: starting the sum at a drawn value in training. A drawn sum says nothing about the flight's attitude error, so it would teach the memory to ignore the input.

## 6. Time and memory

| | base (option off) | near, 5 s | wide, 15 s |
|---|---|---|---|
| smoke test, 200 iterations, 4 threads, busy box | 57 to 59 s | 60 s | 101 s |
| memory, most | 2.3 GB | 2.3 GB | 2.3 GB |
| 15 000 iterations | 2.8 h at CTRL-219 s1's pace | about 2.9 h (estimate) | about 8 to 9 h (estimate: three times the steps) |

The smoke tests are plumbing: at 200 iterations most flights are still lost, so the 15 s run is not yet three times longer. After them come four TEST reads per seed, as in CTRL-219.

## 7. The run

Two arms on the ordinary day, both CTRL-219's R3-B with `--episode-s 15`; one of them also `--sideways-sum wide`. Sections 1 to 4 describe the option; where section 2 says `near`, the run uses `wide` (bound 2 m s).

- Specs `experiments/controller/ctrl221_sum.toml` (`ctrl221r3bds`) and `ctrl221_base.toml` (`ctrl221r3bdl`). Launcher `scripts/ctrl221_sideways_sum.sh sum|base PID...`; `dry sum|base` shows the plan and flies nothing.
- **Seed 1 of both first.** Seeds 2 and 3 of both fly only if the sum helps on seed 1: hold position or an RMSExyz better, success no worse. Then the queue lines of the specs become s2, s3.
- They start after CTRL-219's three seeds.
- Wheel `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site221_sum`, ABI 118. `src/wnn/control` stays at tree 355feb44d7adef3ba2c1c96aee06674342066535.
- 25 000 iterations at most, patience 6; the 15 000-iteration memory is read once on TEST in the four tasks. No VAL read.
- Compared: with the sum against without it at 15 s, the same seed; and the 15 s base against CTRL-219 (5 s), which says what longer flights do. Judged on the whole row: success, position error or RMSExyz, tilt, heading.

## 8. Checks

- **Off is the old wheel.** Main's code with `site219_day2` against this code with `site221_sum`: two trainings of 200 iterations (s1, s3) give the same cells, wires, cuts and history except the seconds per iteration;
  the saved settings gain only `sideways_sum: none`. 32 reads (two memories, MPCOF, PID + tilt correction; four tasks; two private drones) are identical.
- **Training, CPU scorer and Metal agree** bit for bit with the sum on: free, waiting and at the bound (`ctrl221_sideways_sum_tests.rs`, 7 tests).
- The rows equal the bounded sum of the measured error, and the other inputs read the same with and without them (`tests/control_bench_ctrl221_sideways_sum_test.py`).
- A wheel without the option refuses it.
- The Rust suite passes (952 tests, 39 ignored). So do the control bench tests; three older ones list every setting by name and got the new one.

## 9. Result, seed 1 (30/12/2026 04:00 EST; TEST, 35 drones x 100 flights, n = 1)

| | hold succ % | tilt stable % | tilt ° | hold pos m | figure-8 succ %, T = 15 / 5.5 / 3.5 s | RMSExyz m, T = 15 / 5.5 / 3.5 s | training |
|---|---|---|---|---|---|---|---|
| 15 s flights with the sum | 100.00 | 92.57 | 3.20 | 0.132 | 100.00 / 100.00 / 99.63 | 0.110 / 0.091 / 0.110 | 6.9 h |
| 15 s flights, no sum (its base) | 100.00 | 98.69 | 1.27 | 0.218 | 100.00 / 100.00 / 100.00 | 0.206 / 0.159 / 0.139 | 7.2 h |
| CTRL-219 s1, 5 s flights | 100.00 | 97.69 | 1.90 | 0.121 | 100.00 / 100.00 / 99.94 | 0.110 / 0.109 / 0.140 | |

- **The sum does what it was added for:** against its base it is closer in the hold and on all three paths. It leans more, and the T = 3.5 success is lower.
- **15 s flights without the sum are further off** than 5 s flights in the hold and at T = 15 and 5.5; at T = 3.5 they are equal.
- Against the 5 s flights, the sum is closer only at T = 5.5 and 3.5.
- **The rule of section 7** (position better, success no worse) is not met, because of the T = 3.5 success. Seeds 2 and 3 were not started. **Closed at seed 1, not adopted (Luiz, 30/12/2026).**
