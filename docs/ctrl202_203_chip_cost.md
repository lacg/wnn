# What R3-B, MPCOF and PID cost on the flight chip (CTRL-202, CTRL-203)

28/12/2026. R3-B memories: CTRL-187 s1 to s9, CTRL-190 s1 to s9, CTRL-196 arm A s1, at 15 000 iterations. MPCOF is the tuned row of
the tables. PID is the firmware cascade of the tables.

**In short**

- **Memory: MPCOF and PID win.** R3-B's full memory is 166 KB (CTRL-187), not the 10 KB the table showed, because that figure left the
  addresses out. It packs into 49 KB with the same commands, still twice the f32 MPCOF (25 KB).
- **Average time: MPCOF f32 is slightly ahead of R3-B** (2 % on the fast figure-8, 15 % on the hold), and PID f32 beats both.
- **Worst case: R3-B beats MPCOF f32**, 81k instructions in a made-up test against 126k in the recorded flights (simulated, 60° upset start). PID is the lowest.
- New lookup tables make R3-B 6 times cheaper per window than before (83k to 13-14k) with bit-identical commands.

## Memory (CTRL-203)

KB of flash, mean over the seeds (range). Tables only; the controller code is 4 to 5 KB more in every layout.

| Layout, all lossless | CTRL-187 (9 seeds) | CTRL-190 (9 seeds) | CTRL-196 arm A (s1) |
|---|---|---|---|
| Cells only, 2 bits each (the old KB column) | 9.5 | 10.0 | 16.9 |
| **Plain: 4-byte address per cell, wiring, cuts** | **166** (157-173) | **175** (163-182) | **285** |
| Elias-Fano addresses (`wnn_pef.h`) | 101 (96-104) | 105 (100-109) | 157 |
| Rank, fast | 111 (106-115) | 116 (110-120) | 176 |
| **Rank, small** | **49** (47-51) | **52** (50-53) | **67** |

For comparison, tables plus code: MPCOF f64 41.8 KB, MPCOF f32 25.1 KB, PID f32 4.6 KB. R3-B, CTRL-187 s1: 55.6 KB small, 120 KB fast.
RAM: R3-B 2.2 KB, MPCOF 13.8 KB (f64) or 7.2 KB (f32), PID 0.3 KB. The C library is not counted for anyone.

- The first estimate of 300 KB holds for the CTRL-196 memory (285 KB), not for CTRL-187 and CTRL-190. The 42 KB for MPCOF is right for f64, code included.
- Every stored cell is TRUE and an unwritten cell reads FALSE, so there are no FALSE cells to drop. No stored address is unreachable.
- Everything fits the STM32H743's 2 MB.

**How it got smaller.** A neuron reads 24 "is x above this cut" bits. If x is above a cut it is above every lower one, so most of the 2^24
addresses can never occur. Counting how many cuts are passed per input gives one number, the rank, below 2^19, that names the same cell. Small
stores the gaps between ranks in a few bits each. Fast stores 16-bit words in a hash table that needs at most three reads.

## Time (CTRL-202)

Instructions per 10 ms window (ten 1 kHz ticks, one decision), Cortex-M4F in QEMU. R3-B is CTRL-187 s1; CTRL-190 and CTRL-196 s1 are within
6 %. Hold and figure-8 are 10 recorded TEST flights each. "Worst" is the worst window, start included.

| Controller | Hold: mean | Hold: worst | Figure-8, T = 3.5 s: mean | Figure-8: worst | Upset start (60°): mean | Upset: worst |
|---|---|---|---|---|---|---|
| R3-B, plain tables (before) | 83 142 | 83 460 | 83 184 | 83 542 | not flown | made-up: 83 252 |
| **R3-B, rank fast** | **13 952** | **55 933** | **12 754** | **56 769** | not flown | **made-up: 80 798** |
| R3-B, rank small | 54 409 | 184 167 | 43 423 | 185 739 | not flown | made-up: 215 240 |
| MPCOF f64 (as flown) | 127 948 | 130 124 | 138 113 | 141 671 | 147 891 | 2 282 283 |
| **MPCOF f32** | **12 175** | **12 175** | **12 462** | **12 471** | **13 243** | **125 957** |
| PID f64 (as flown) | 29 432 | 29 970 | 138 227 | 160 114 | not flown | not flown |
| **PID f32** | **2 430** | **2 430** | **5 327** | **5 440** | not flown | not flown |

MPCOF from a small start (5°): f64 128 403 mean, 1 145 573 worst; f32 12 197 mean, 67 103 worst.

The decision tick, soft-double calls, and time. Time is an **estimate**: instructions x 1.5 cycles, the CTRL-51 figure for an M4F. The 480 MHz
column only scales the clock; the H743's M7 core was not modelled.

| Controller | Decision tick, mean (hold) | Decision tick, max (all flights) | Soft-double calls per window | 168 MHz: window / longest tick | 480 MHz: window / longest tick |
|---|---|---|---|---|---|
| R3-B, plain tables | 78 113 | 78 466 | 0 | 742 / 701 µs | 260 / 245 µs |
| **R3-B, rank fast** | 8 924 | 51 729 | 0 | 125 / 462 µs | 44 / 162 µs |
| R3-B, rank small | 49 381 | 180 699 | 0 | 486 / 1613 µs | 170 / 565 µs |
| MPCOF f64 | 75 665 | 2 231 544 | 2 070 | 1142 / 19 924 µs | 400 / 6974 µs |
| **MPCOF f32** | 6 839 | 120 639 | 0 | 109 / 1077 µs | 38 / 377 µs |
| PID f64 | 3 034 | 16 251 | 330 (1 793 on the figure-8) | 263 / 145 µs | 92 / 51 µs |
| **PID f32** | 334 | 635 | 0 | 22 / 6 µs | 8 / 2 µs |

- **R3-B's worst window is the first one of a flight**, when it looks everything up once. After that the worst was 22 093 (hold) and 20 482
  (figure-8). The made-up test makes every input jump between +100 and -100 at every decision; its worst after the start is 72 839.
- **MPCOF's limits did not bind on the figure-8 at T = 3.5 s**: its solver ran in none of the 15 000 decisions, so that flight costs the same as
  a hold. It ran in 2 of 4000 decisions from the small start and in 130 of 4000 from the upset start; those are its worst cases.
- **f32 against f32 is the fair comparison.** R3-B flies in f32. MPCOF and PID flew their outer laws in f64; in f32 their commands are not bit-identical.
  On the same recorded inputs the f32 MPCOF rate command stays within 0.000004 rad/s of the flown one. No flight was scored with it.
- CTRL-51 gave MPCOF f32 41 600 per window. That was before ABI 114 moved the rate loop from f64 to f32. The new number replaces it.

## Who is charged for what

| | R3-B | MPCOF | PID |
|---|---|---|---|
| Every tick (1 kHz) | altitude integrator, attitude-bias predictor, tilt reference, leaky integrals | altitude integrator, attitude-bias predictor, disturbance observer, its copy of the rate loop | altitude integrator, altitude and position laws |
| Every decision (100 Hz) | inputs, lookup, decode | altitude and position laws, plan, limits | attitude loop, at 500 Hz |

Left out for all three: attitude estimate and angles, position and velocity measurement, the reference path, the inner rate loop, initialisation.
R3-B has no disturbance observer.

## Proof

- The recorded R3-B flights and the MPCOF figure-8 flights are the TEST flights of the tables: re-flying them gave the same results exactly (MPCOF
  against a re-run at ABI 118). MPCOF and PID holds and the PID figure-8 have no stored result per drone to check against. PID loses every flight of
  the T = 3.5 s figure-8, so its cost there is that of flights that go wrong.
- R3-B in C, on the PC and on the M4: all four layouts, three memories, 750 000 ticks per layout. Inputs, all 256 cells, commands and motors equal the
  Rust bits. MPCOF f64 and PID f64: motors equal the Rust bits on every recorded tick.
- For all 19 memories the tables decode back to the original addresses. The replay covers s1 of each story.
- Seven deliberately broken copies of the C were all noticed (`mcu/ctrl202/mutants.sh`).
- The older parity test (`mcu/parity/test_cascade_parity.py`) had 9 strict cases broken since ABI 114, because the C still used the system's atan2
  and an f64 rate loop. It passes again.

## Limits

- **The PID measured here is the old one**, without the tilt-sensor-error correction and untuned. With the correction PID keeps every flight at T = 3.5 s (CTRL-204,
  `docs/ctrl204_fair_pid_prereg.md`). The corrected PID, the tuned PID and the geometric controller have not been measured on the chip; the correction adds the attitude-bias predictor.
- QEMU counts instructions, not cycles. Flash wait states, cache and branch cost are not in these numbers. No energy claim is made.
- R3-B was not flown from the 60° upset, so its upset cells hold a made-up test. It shows what the lookup can cost, not that R3-B recovers.
- MPCOF's worst case is the worst seen, not a proven bound.
- "Fast" costs memory (111 KB), "small" costs time (3 to 4 times fast). No layout is best at both.

## Run it

`mcu/ctrl202/record_ticks.py` (record), `r3b_model.py` and `render_rivals.py` (headers), `pack_ticks.py`, `host_replay.sh`, `run_bench.sh`,
`summarize_bench.py`, `memory_table.py`. Raw results: `mcu/ctrl202/m4_runs.txt`, `host_parity.txt`, `r3b_memory.yaml`.
