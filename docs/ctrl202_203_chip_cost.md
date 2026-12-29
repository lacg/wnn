# What R3-B, MPCOF and PID cost on the flight chip (CTRL-202, CTRL-203)

28/12/2026. R3-B memories: CTRL-187 s1 to s9, CTRL-190 s1 to s9, CTRL-196 arm A s1, at 15 000 iterations. MPCOF is the tuned row of
the tables. PID (old) is the firmware cascade of the tables. PID corrected, PID tuned and geometric are CTRL-204's `pidabp`, `fpid` and `fgeo`,
with its frozen gains.

**In short**

- **The corrected PID is the cheapest controller here that keeps its flights.** The old PID's gains plus the tilt-sensor-error correction, in f32: 3 100
  instructions per 10 ms in every flight, average and worst alike, and 6.4 KB. Flown in f64, it kept 100 % of the flights in every TEST task (CTRL-204) and in both starts below.
  R3-B and MPCOF f32 need about 4 times that on average and 18 and 41 times that at worst.
- **Memory: MPCOF and the PIDs win.** R3-B's full memory is 166 KB (CTRL-187), not the 10 KB the table showed, because that figure left the
  addresses out. It packs into 49 KB with the same commands, still twice the f32 MPCOF (25 KB).
- **Average time: R3-B fast and MPCOF f32 are close.** MPCOF is ahead by 15 % on the hold and 2 % on the fast figure-8. R3-B is ahead by 3 % after the small
  start and 11 % after the 60° start.
- **Worst case: R3-B fast needs about half of MPCOF f32**, now on the same flights: 56 407 instructions against 125 952 from the 60° start. Two limits: it needs
  the fast tables (111 KB; with the small ones R3-B's worst, 177 747, is above MPCOF's), and **R3-B recovered less often**: 80 to 95 % of those flights against 100 % for
  MPCOF, both PIDs and the geometric controller.
- New lookup tables make R3-B 6 times cheaper per window than before (83k to 12-14k) with bit-identical commands.

## Memory (CTRL-203)

KB of flash, mean over the seeds (range). Tables only; the controller code is 4 to 5 KB more in every layout.

| Layout, all lossless | CTRL-187 (9 seeds) | CTRL-190 (9 seeds) | CTRL-196 arm A (s1) |
|---|---|---|---|
| Cells only, 2 bits each (the old KB column) | 9.5 | 10.0 | 16.9 |
| **Plain: 4-byte address per cell, wiring, cuts** | **166** (157-173) | **175** (163-182) | **285** |
| Elias-Fano addresses (`wnn_pef.h`) | 101 (96-104) | 105 (100-109) | 157 |
| Rank, fast | 111 (106-115) | 116 (110-120) | 176 |
| **Rank, small** | **49** (47-51) | **52** (50-53) | **67** |

Everything each controller needs, in KB, controller code included. The C library is not counted for anyone.

| Controller | Tables and constants | Code | Flash, total | RAM |
|---|---|---|---|---|
| R3-B, rank small (CTRL-187 s1) | 50.6 | 5.0 | 55.6 | 2.1 |
| R3-B, rank fast (CTRL-187 s1) | 115.4 | 4.7 | 120.1 | 2.1 |
| MPCOF f64 / f32 | 34.6 / 18.6 | 7.3 / 6.5 | 41.9 / 25.2 | 13.5 / 7.0 |
| PID, old, f64 / f32 | 0.7 / 1.6 | 2.6 / 3.0 | 3.3 / 4.6 | 0.3 / 0.3 |
| **PID corrected, PID tuned, geometric** (one C file for all three), f64 / f32 | 0.8 / 1.7 | 4.9 / 4.7 | 5.7 / 6.4 | 0.5 / 0.4 |

- The first estimate of 300 KB holds for the CTRL-196 memory (285 KB), not for CTRL-187 and CTRL-190. The 42 KB for MPCOF is right for f64, code included.
- Every stored cell is TRUE and an unwritten cell reads FALSE, so there are no FALSE cells to drop. No stored address is unreachable.
- Everything fits the STM32H743's 2 MB.

**How it got smaller.** A neuron reads 24 "is x above this cut" bits. If x is above a cut it is above every lower one, so most of the 2^24
addresses can never occur. Counting how many cuts are passed per input gives one number, the rank, below 2^19, that names the same cell. Small
stores the gaps between ranks in a few bits each. Fast stores 16-bit words in a hash table that needs at most three reads.

## Time (CTRL-202)

Instructions per 10 ms window (ten 1 kHz ticks, one decision), Cortex-M4F in QEMU. R3-B is CTRL-187 s1. Hold and figure-8 are 10 recorded TEST flights each.
"Worst" is the worst window, start included. Bold is f32 against f32.

| Controller | Hold: mean | Hold: worst | Figure-8, T = 3.5 s: mean | Figure-8: worst | Small start (5°): mean | Small start: worst | Upset start (60°): mean | Upset: worst |
|---|---|---|---|---|---|---|---|---|
| R3-B, plain tables (before) | 83 142 | 83 460 | 83 184 | 83 542 | 83 173 | 83 486 | 83 165 | 83 465 |
| **R3-B, rank fast** | **13 952** | **55 933** | **12 754** | **56 769** | **11 777** | **56 034** | **11 772** | **56 407** |
| R3-B, rank small | 54 409 | 184 167 | 43 423 | 185 739 | 36 148 | 181 397 | 34 814 | 177 747 |
| MPCOF f64 (as flown) | 127 947 | 130 123 | 138 131 | 141 689 | 128 402 | 1 145 572 | 147 890 | 2 282 282 |
| **MPCOF f32** | **12 170** | **12 170** | **12 471** | **12 480** | **12 192** | **67 098** | **13 238** | **125 952** |
| PID corrected, f64 (as flown) | 15 904 | 16 145 | 16 873 | 18 741 | 15 925 | 16 145 | 15 921 | 16 171 |
| **PID corrected, f32** | **3 067** | **3 068** | **3 079** | **3 090** | **3 067** | **3 068** | **3 067** | **3 068** |
| PID tuned, f64 (as flown) | 16 776 | 18 146 | 30 760 | 38 823 | 16 836 | 19 421 | 16 961 | 20 384 |
| **PID tuned, f32** | **3 117** | **3 136** | **3 515** | **3 781** | **3 117** | **3 137** | **3 117** | **3 138** |
| Geometric, f64 (as flown) | 85 390 | 90 184 | 103 009 | 112 125 | 85 486 | 87 210 | 85 711 | 95 972 |
| **Geometric, f32** | **4 998** | **5 095** | **5 441** | **5 688** | **4 999** | **5 050** | **5 005** | **5 608** |
| PID, old, f64 (as flown) | 29 412 | 29 950 | 138 397 | 160 284 | not flown | not flown | not flown | not flown |
| **PID, old, f32** | **2 370** | **2 370** | **5 407** | **5 510** | not flown | not flown | not flown | not flown |

The old PID loses every flight of that figure-8 (0 % succ), so its cost there is that of flights that go wrong. The corrected one costs less than the old one
in f64 because its position law runs once per decision (100 Hz), not every tick.

### The two starts

The same 20 flights for every controller: the same drones, start, weather and noise, 200 decisions of cost recorded, then flown on to 10 s to see who stays. Succ is
the tables' rule, never more than 1 m from the hover point. These are cost recordings on CTRL-51's episodes, not TEST drones and not a table result.

| Controller | Small start: succ % | Small start: mean / worst / longest tick | Upset start: succ % | Upset start: mean / worst / longest tick |
|---|---|---|---|---|
| R3-B, CTRL-187 s1, rank fast | 100 | 11 777 / 56 034 / 51 021 | 85 | 11 772 / 56 407 / 51 340 |
| R3-B, CTRL-190 s1, rank fast | 100 | 11 784 / 56 141 / 51 128 | 80 | 11 739 / 56 700 / 51 633 |
| R3-B, CTRL-196 arm A s1, rank fast | 100 | 11 888 / 56 238 / 51 225 | 95 | 11 983 / 56 733 / 51 666 |
| R3-B, CTRL-187 s1, rank small | 100 | 36 148 / 181 397 / 176 384 | 85 | 34 814 / 177 747 / 172 707 |
| R3-B, CTRL-190 s1, rank small | 100 | 35 971 / 179 439 / 174 399 | 80 | 34 729 / 183 004 / 177 991 |
| R3-B, CTRL-196 arm A s1, rank small | 100 | 36 914 / 187 265 / 182 252 | 95 | 37 472 / 181 099 / 176 059 |
| R3-B, CTRL-187 s1, plain | 100 | 83 173 / 83 486 / 78 419 | 85 | 83 165 / 83 465 / 78 425 |
| R3-B, CTRL-190 s1, plain | 100 | 83 407 / 83 666 / 78 640 | 80 | 83 386 / 83 665 / 78 625 |
| R3-B, CTRL-196 arm A s1, plain | 100 | 84 881 / 85 139 / 80 099 | 95 | 84 885 / 85 213 / 80 173 |
| MPCOF f32, true attitude (first recording) | 100 | 12 192 / 67 098 / 61 780 | 100 | 13 238 / 125 952 / 120 634 |
| MPCOF f32, estimated attitude (as in the tables) | 100 | 12 192 / 67 098 / 61 780 | 100 | 13 036 / 115 433 / 110 127 |
| MPCOF f64, true attitude (first recording) | 100 | 128 402 / 1 145 572 / 1 095 207 | 100 | 147 890 / 2 282 282 / 2 231 543 |
| MPCOF f64, estimated attitude (as in the tables) | 100 | 128 412 / 1 145 780 / 1 095 416 | 100 | 144 223 / 2 091 247 / 2 040 722 |
| PID corrected f32 | 100 | 3 067 / 3 068 / 786 | 100 | 3 067 / 3 068 / 786 |
| PID tuned f32 | 100 | 3 117 / 3 137 / 855 | 100 | 3 117 / 3 138 / 856 |
| Geometric f32 | 100 | 4 999 / 5 050 / 1 340 | 100 | 5 005 / 5 608 / 1 458 |

- The first MPCOF recordings fed it the true attitude. Fed the estimate, as its table row and as R3-B and the PIDs are, its worst upset window is 8 % lower. R3-B fast
  still needs about half.
- R3-B's lost flights leave the 1 m limit within the first second, except one at 6.2 s (CTRL-190). Some come back later: 90, 90 and 100 % were within 1 m again over the last 2 s.

### Decision tick and time

Time is an **estimate**: instructions x 1.5 cycles, the CTRL-51 figure for an M4F. The 480 MHz column only scales the clock; the H743's M7 core was not modelled.
"Max" is over the four recorded flight sets.

| Controller | Decision tick, mean (hold) | Decision tick, max | Soft-double calls per window (hold) | 168 MHz: window / longest tick | 480 MHz: window / longest tick |
|---|---|---|---|---|---|
| R3-B, plain tables | 78 113 | 78 466 | 0 | 742 / 701 µs | 260 / 245 µs |
| **R3-B, rank fast** | 8 924 | 51 729 | 0 | 125 / 462 µs | 44 / 162 µs |
| R3-B, rank small | 49 381 | 180 699 | 0 | 486 / 1613 µs | 170 / 565 µs |
| MPCOF f64 | 75 664 | 2 231 543 | 2 070 | 1142 / 19 924 µs | 400 / 6974 µs |
| **MPCOF f32** | 6 834 | 120 634 | 0 | 109 / 1077 µs | 38 / 377 µs |
| PID corrected f64 | 12 969 | 15 806 | 214 | 142 / 141 µs | 50 / 49 µs |
| **PID corrected f32** | 785 | 808 | 0 | 27 / 7 µs | 10 / 3 µs |
| PID tuned f64 | 13 841 | 35 419 | 224 (421 on the figure-8) | 150 / 316 µs | 52 / 111 µs |
| **PID tuned f32** | 835 | 1 499 | 0 | 28 / 13 µs | 10 / 5 µs |
| Geometric f64 | 28 787 | 53 207 | 1 576 (1 799 on the figure-8) | 762 / 475 µs | 267 / 166 µs |
| **Geometric f32** | 1 308 | 1 998 | 0 | 45 / 18 µs | 16 / 6 µs |
| PID, old, f64 | 3 032 | 16 268 | 330 (1 793 on the figure-8) | 263 / 145 µs | 92 / 51 µs |
| **PID, old, f32** | 328 | 642 | 0 | 21 / 6 µs | 7 / 2 µs |

- **R3-B's worst window is the first one of a flight**, when it looks everything up once. After that the worst was 22 093 (hold), 20 482 (figure-8), 21 521 (small
  start) and 24 710 (upset); MPCOF f32 still reaches 113 038 after the first window of an upset flight. A made-up test that makes every input jump between +100 and
  -100 at every decision costs R3-B fast 80 798 at worst, 72 839 after the start; small 215 240.
- **MPCOF's limits did not bind on the figure-8 at T = 3.5 s**: its solver ran in none of the 15 000 decisions, so that flight costs the same as
  a hold. It ran in 2 of 4000 decisions from the small start and in 130 of 4000 from the upset start; those are its worst cases.
- **f32 against f32 is the fair comparison.** R3-B flies in f32. The rivals flew their outer laws in f64; in f32 their commands are not bit-identical.
  On the same recorded inputs the f32 rate command stays within 0.000004 rad/s (MPCOF), 0.000001 (PID corrected), 0.000009 (PID tuned) and 0.000006 (geometric) of the
  flown one. No flight was scored with the f32 versions.
- CTRL-51 gave MPCOF f32 41 600 per window. That was before ABI 114 moved the rate loop from f64 to f32. The new number replaces it.

## Who is charged for what

| | R3-B | MPCOF | PID corrected / tuned, geometric | PID, old |
|---|---|---|---|---|
| Every tick (1 kHz) | altitude integrator, attitude-bias predictor, tilt reference, leaky integrals | altitude integrator, attitude-bias predictor, disturbance observer, its copy of the rate loop | altitude integrator, attitude-bias predictor | altitude integrator, altitude and position laws |
| Every decision (100 Hz) | inputs, lookup, decode | altitude and position laws, plan, limits | altitude and position laws with drag and lead | |
| At 500 Hz | | | attitude loop | attitude loop |

Left out for all: attitude estimate and angles, position and velocity measurement, the reference path, the inner rate loop, initialisation.
R3-B has no disturbance observer.

## Proof

- The recorded R3-B flights and the MPCOF figure-8 flights are the TEST flights of the tables: re-flying them gave the same results exactly (MPCOF
  against a re-run at ABI 118). MPCOF and PID holds and the PID figure-8 have no stored result per drone to check against.
- The hold flights of PID corrected, PID tuned and geometric are their CTRL-204 TEST flights: all 15 drone results came back identical. Their figure-8 has no stored
  result per drone.
- The starts: the MPCOF recordings came back byte for byte before anything else was flown, and all controllers take the same episodes from the same code. R3-B is flown
  by the scorer's own controller and call, whose TEST drone came back identical in the same run.
- R3-B in C, on the PC and on the M4: all four layouts, three memories, 990 000 ticks per layout. Inputs, all 256 cells, commands and motors equal the
  Rust bits. MPCOF f64 and old PID f64: motors equal the Rust bits on every recorded tick. PID corrected, PID tuned
  and geometric f64, 330 000 ticks each, on the PC and on the M4: target, rate command, collective and motors equal the Rust bits on every tick.
- For all 19 memories the tables decode back to the original addresses. The replay covers s1 of each story.
- Twelve deliberately broken copies of the C were all noticed (`mcu/ctrl202/mutants.sh`).
- The older parity test (`mcu/parity/test_cascade_parity.py`) had 9 strict cases broken since ABI 114, because the C still used the system's atan2
  and an f64 rate loop. It passes again.

## Limits

- **The old PID row is not a fair rival**: it lacks the tilt-sensor-error correction and is untuned (CTRL-204, `docs/ctrl204_fair_pid_prereg.md`). Compare with the corrected,
  tuned and geometric rows.
- **PID corrected is a side read of CTRL-204, not one of its two tuned rivals.** It flies further off the path than the tuned ones (0.154 m against 0.042 m at T = 3.5 s) and a little
  further than R3-B (0.134 m). PID tuned kept 98.7 % of the hold flights and geometric 99.6 %.
- One start set of 20 flights and one seed per R3-B story. The upset succ % is a small sample, and none of these drones is a TEST drone.
- QEMU counts instructions, not cycles. Flash wait states, cache and branch cost are not in these numbers. No energy claim is made.
- Every worst case here is the worst seen, not a proven bound.
- "Fast" costs memory (111 KB), "small" costs time (3 to 4 times fast). No layout is best at both.

## Run it

`mcu/ctrl202/record_ticks.py` (record), `starts_table.py` (the starts' succ), `r3b_model.py`, `render_rivals.py` and `render_fair.py` (headers), `pack_ticks.py`, `host_replay.sh`, `run_bench.sh`,
`summarize_bench.py`, `memory_table.py`. Raw results: `mcu/ctrl202/m4_runs.txt`, `host_parity.txt`, `starts.txt`, `r3b_memory.yaml`.
