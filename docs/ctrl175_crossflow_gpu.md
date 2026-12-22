# CTRL-175: the CTRL-172 Crazyflow matrix inside Rust and Metal (controller ABI 116)

`score.py --backend metal | cpu` flies every unit still missing of a (cell, controller, task) in one go, with no per-step
host crossing, and writes the same records plus `backend`. The default stays `python` (the per-step loop on JAX).

| what | flown by |
|---|---|
| TWTMMG, MLP (mlptrc5), SF-PPO (mlptrsfr) | Metal |
| MPCOF B88, MPCOF A, PID, LQI | the Rust CPU twin (no kernel carries these laws) |
| plants: home, home_h2, crazyflow (arm A), crazyflow_rate, crazyflow_rate_shipped (arm B) | both |
| crazyflow_mellinger (XM0, XM1p; 280 units) | the per-step Python loop |

## Gates

1. **CPU twin == Metal, bit for bit**, full episodes, hold and figure-8, both arms, all three heads: `ctrl175_twin_tests`,
   `ctrl175_head_tests`. Whole controller cargo suite: 877 passed, 0 failed (38 ignored).
2. **Home plant == the per-step loop**, every record field, 7 controllers x home and home_h2: `tests/test_ctrl175_crossflow_gpu.py`.
   `score.py` repeats it on 4 episodes of the first unit of every home cell before it records anything.
3. **Port against the real Crazyflow 0.4.0** (`port_gap.py`, seeds that are not TEST units).
   - One step from identical states, 11 controller x plant x task combinations, 15.6 M world-steps. Largest gap: quaternion
     1.8e-7, body rate 3.8e-6 rad/s, position 9.5e-7 m, velocity 9.5e-7 m/s, rotor 0.002 rpm, specific force 5.9e-3 m/s^2
     (the velocity change of one step divided by 1 ms). In ulp of the block's largest entry: quaternion 3, position 1, rotor 2.
     Body rate, velocity and specific force reach 1351, 63 and 1883, where the value itself is near zero.
   - Whole episodes flown closed-loop by each: the rounding is amplified by the flight. Success verdicts that differ, of 100:

     | flight | flips | net |
     |---|---|---|
     | TWTMMG, arm A: hold10, T5.5, T3.5 | 0, 0, 0 | 0 |
     | TWTMMG, arm B and B as shipped: hold10, T3.5 | 0, 0, 0, 0 | 0 |
     | SF-PPO, PID (arm A), LQI (arm B): T3.5 | 0, 0, 0 | 0 |
     | MLP, arm A, T3.5, 5 units | 7, 4, 6, 3, 1 | -1, 0, +2, -1, -1 (sum -1 of 500) |

     The MLP at T=3.5 flies close to its limit, so an ulp decides some episodes; the flips go both ways. Crash-class labels
     also move: 2, 3, 0, 2, 11 episodes on those 5 units, 2 on PID, 0 elsewhere.

## Bugs found by the gates

- Arm B's Mellinger rate loop ran at 1 kHz in the first Rust / Metal version; the simulator ticks it at 500 Hz and holds the
  command. Rotor gap per step 212 rpm before, 0.002 rpm after. CPU == Metal could not show it: both copies were wrong.
- Metal seeded the attitude estimate and the yaw heading from a renormalised q0 (the CPU: verbatim). Fixed in the kernel.
- `step_full_state_track` still summed base + collective in f64 after CTRL-173 moved the hold law to f32. Fixed.
- The G-H1b trace re-flew all 100 episodes to trace 4 of them. `track_trace_only` flies only those: same bytes, 7 to 35 times
  faster.

## Throughput

Whole `fly_cell` calls, 35 units, home gate and record writing included, with the live pilot running; units/s, mean of X1 and H1:

| controller | hold10 | T15 | T5.5 | T3.5 |
|---|---|---|---|---|
| TWTMMG (Metal) | 2.3 | 1.6 | 2.3 | 3.0 |
| MLP (Metal) | 3.3 | 1.2 | 2.5 | 3.3 |
| SF-PPO (Metal) | 4.8 | 2.0 | 3.9 | 4.8 |
| MPCOF B88 (CPU, 3 threads) | 3.3 | 0.8 | 1.7 | 2.3 |
| PID (CPU, 3 threads) | 4.0 | 0.9 | 2.1 | 2.9 |

The flight alone is faster (TWTMMG hold10 10.9 units/s, SF-PPO 17.0); building the calls and the gate take the rest. The
per-step loop took 17 to 18 s per TWTMMG hold10 unit and 135 s per MLP hold10 unit.

Projection for the 21,940 units, from these times (a 10-unit cell costs about 60 % of a 35-unit one on Metal):

- the 15 WNN / MLP / SF-PPO controllers on Metal: about 2.2 h in one process
- the 4 rivals on 3 CPU threads: about 0.8 h, beside the Metal process
- Crazyflow's Mellinger, 280 units on the Python loop (33 s per hold10 unit, 178 s per T15 unit; T5.5 and T3.5 estimated from
  their length): about 6.5 h in one process, so it needs splitting over several to finish with the rest
