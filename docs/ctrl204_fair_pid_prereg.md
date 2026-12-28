# CTRL-204: a fair PID and a geometric controller for the one controller table (prereg)

**Written 28/12/2026, before any tuning run and before any TEST read of the new rows.** The gains are frozen in a second commit
(section 6, `src/wnn/control_bench/fair/frozen.py`), before TEST. Before this commit the new controllers had flown one tuning drone
(1761778187) once, with hand-set gains, to measure their cost and check that they fly.

## 1. What each row receives today (read from the code)

All rows: the same estimated attitude (Mahony), gyro, lab-mocap position and velocity, 40 deg tilt limit on the figure-8, 1 kHz plant.

| row | tilt-sensor-error correction | path velocity, acceleration, 0.15 s lead | rotor-drag term in the path tilt | altitude integral | gains tuned | plant knowledge |
|---|---|---|---|---|---|---|
| PID (old row) | **no** | yes | yes, nominal constant | yes (pi) | **no**: position law 1 rad/s, firmware attitude and rate gains | nominal mass (hover thrust), drag |
| LQI | **no** | yes | yes, nominal | yes (pi) | no | nominal mass, inertia, motor lag, drag |
| MPCOF est-fed | **no** | yes | yes, nominal | yes (pi) | no | nominal mass, inertia, motor lag, drag |
| MPCOF tuned | yes | yes | yes, nominal | yes (pi) | yes (CTRL-88, 160 settings) | nominal mass, inertia, motor lag, drag |
| R3-B | yes (`--obs-att-bias-pred`, taken out of its roll / pitch error inputs) | yes (`ar_x`, `ar_y`, velocity error) | not given; learned from flights | yes, inside its altitude-error input | trained | none given; its lean hint is the same 1 rad/s law |

- Correction: `rival_probe.rs compensated_target` (MPCOF tuned), `att_bias_pred.rs` (the filter itself, shared with R3-B). The motor-level
  branch of `rival_pilot.rs decide` never calls it, so the old PID cannot have it.
- Path terms: `track_law.rs` (every classical row). R3-B sees `RefTable::student_obs`.
- "Nominal" = the same constant on every drone; no row is told its own drone's mass, wear, inertia or bias.

So the old PID lacks two things: the correction, and any tuning. It does not lack path information.

## 2. The three new rows

1. **PID, fair** (`fpid`). Position PID with velocity and acceleration ahead, 100 Hz (the firmware's position rate and R3-B's decision rate):
   `a = a_ref(t+L) + k_d v_ref(t+L) + w^2 e + 2 z w ev + k_i int(e)`, exact tilt map, 40 deg limit; altitude PD with the shared integral; the
   correction added to the tilt target; then the firmware attitude PID and rate PID (500 Hz), whose gains may be scaled.
2. **Geometric controller** (`fgeo`). Lee, Leok, McClamroch, "Geometric tracking control of a quadrotor UAV on SE(3)", CDC 2010, eq. (10), (11), (16);
   Mellinger and Kumar, ICRA 2011, is the same error with diagonal gains; the attitude integral is Goodarzi, Lee, Lee, ECC 2013. Same outer
   loop; thrust `m F.b3`; rotation error on SO(3). Two published inner loops are searched as one controller: Lee's moment straight to the
   motors, or the rotation error as a rate setpoint for the firmware rate PID. The term with the path's snap is left out (R3-B is not given it).
3. **Stock firmware position PID** (`fwpid`). `position_controller_pid.c` at crazyflie-firmware 65483228, every gain and limit as shipped (20 deg
   limit, no path velocity or acceleration, no correction, no scorer altitude integral: it has its own). Not tuned: it answers "what does the drone ship with".

Information rule (docs/ctrl_rival_row_ruling.md): 1 and 2 get what R3-B gets. `L` may not exceed 0.15 s (the Rust refuses it). They also use the
**nominal** mass, inertia, thrust and drag constants, because MPCOF does and the comparator rule is "the same as MPCOF"; R3-B is given none of
these. The drag constant could matter, so section 5 reads the rows without it too.

## 3. Tuning

- **Drones:** CTRL-88's 20 tuning drones, 1761778187 to 1761778206. TEST (99990101 to 99990135) is never flown while tuning.
- **Tasks:** the four table tasks, all perturbations, mocap: hold 10 s; figure-8 at T = 15, 5.5, 3.5 s. One gain set for all four.
- **Score** (lower is better): the mean over the four tasks of `succ * pos + (1 - succ) * 1.0 m`; `succ` and `pos` are the table's own (hold: succ of
  the literature rule and its position error; figure-8: succ % and RMSExyz of kept flights). A lost flight counts as 1 m.
- **Budget:** 160 settings per controller, as MPCOF had: 64 space-filling (Halton; the geometric controller 32 per inner loop; the first is the
  shipped or hand-set one), then three rounds of 32 around the best three (step 15 %, 8 %, 4 % of each range). These fly the first 5 drones x 100
  flights x 4 tasks. The best 16 then fly all 20 drones; the lowest score there is the choice. No other rule, no hand edits.
- **Workers (added 28/12 17:03 EST, during the PID's round 2):** 2 processes instead of 4 because the box was overloaded. The search is deterministic and was
  continued from its saved rounds; settings and flights are unchanged.
- **Edges:** if the choice sits on the end of a range that is not a natural limit (0, or the 0.15 s lead), one extra round of 32 with that range
  doubled is flown and the final repeated; it is reported.
- **Ranges** (`fair/search_space.py`): position loop 0.8 to 6 rad/s, damping 0.6 to 1.6, integral 0 to 0.4 (of w^3), lead 0 to 0.15 s, rate feed-forward 0 to 1,
  altitude loop 1 to 6 rad/s; PID: attitude kp x0.5 to 4, ki x0 to 4, yaw x0.3 to 3, rate PID x0.5 to 2.5; geometric, moment: 8 to 45 rad/s, damping 0.5
  to 1.6, integral 0.05 to 1, yaw 3 to 25 rad/s; geometric over the rate PID: 3 to 24 rad/s, integral 0 to 0.4, yaw 1.5 to 12 rad/s, rate PID x0.5 to 2.5.

## 4. The TEST read (once)

The standard scorers, 35 TEST drones x 100 flights, all perturbations, mocap: `scoring/allin.py` hold 10 s, `scoring/track.py` T = 15, 5.5, 3.5 s, then the
attitude columns (`level_attitude.py`, `path_attitude.py`). Rows `fpid`, `fgeo`, `fwpid`. No bar and no adoption: these are comparator rows, whatever they say,
and a new row that beats R3-B or MPCOF is reported as such.

## 5. Side reads on TEST, same day, never in the one table

- `pidabp`: the old PID's gains with only the correction added. It tells how much of the old row's loss was information and how much tuning.
- `fpid_nodrag`, `fgeo_nodrag`: the frozen gains without the drag constant (figure-8 only; the hold has no path). If succ or position moves clearly, both are shown.

## 6. Frozen gains

Frozen 28/12/2026 18:06 EST, before any TEST read of the new rows; `fair/frozen.py` holds the exact values. 160 settings per controller, no edge rule needed
(the geometric position integral ended at 0, a natural limit). Candidates: `logs/controller/ctrl204/tune_pid.yaml`, `tune_geometric.yaml`.

| gain | PID | geometric |
|---|---|---|
| position loop, rad/s; damping; integral (of w^3) | 3.66; 1.54; 0.28 | 3.09; 1.20; 0 |
| lead used, s; path tilt-rate feed-forward | 0.115; 0.46 | 0.098; 0.28 |
| altitude loop, rad/s | 5.01 | 5.73 |
| attitude | firmware kp x0.92, ki x0.13, yaw x0.66 | 6.12 rad/s, integral 0.094, yaw 2.19 rad/s |
| inner loop | firmware rate PID x0.63 | firmware rate PID x0.97 |

The geometric search chose the rotation error over the firmware rate PID. Lee's moment straight to the motors was far worse for every setting tried: with a 0.2 s
rotor lag and worn motors it has no inner rate loop to hold the constant torque error.

## 7. Code and proofs asked before TEST

- Opt-in: `score_classical_baseline(fair_rival=None)` is the shipped scorer; the old PID, MPCOF est-fed and MPCOF tuned TEST rows must reproduce on the new wheel.
- The new code is in the controller crate (`fair_rival.rs`, `fair_outer.rs`, `fair_pilot.rs`, `geometric_att.rs`, `firmware_position.rs`), ABI 118 unchanged, in its own
  site folder `wnn7/site204_fairpid`; no live wheel is touched and `src/wnn/control` does not change.

## 8. TEST results (28/12/2026, 18:07 to 18:22 EST; 35 drones x 100 flights, one read)

The figure-8 reads ran first. The hold reads stopped before flying anything (`allin.py` did not know the new ids); the name check was fixed and they ran at 18:22 with the same frozen gains.

| row | hold succ % | hold pos, m | figure-8 succ %, T = 15 / 5.5 / 3.5 s | RMSExyz, m |
|---|---|---|---|---|
| PID, old row | 100.00 | 0.145 | 100.0 / 64.8 / 0.0 | 0.167 / 0.696 / none |
| PID tuned (`fpid`) | 98.69 | 0.142 | 98.6 / 98.4 / 98.1 | 0.017 / 0.029 / 0.042 |
| Geometric tuned (`fgeo`) | 99.60 | 0.051 | 99.6 / 99.5 / 99.1 | 0.013 / 0.031 / 0.052 |
| PID stock firmware (`fwpid`) | 98.80 | 0.082 | 98.5 / 93.5 / 0.0 | 0.218 / 0.465 / none |
| MPCOF tuned | 100.00 | 0.150 | 100.0 / 99.9 / 99.5 | 0.075 / 0.116 / 0.168 |
| R3-B (CTRL-187, n=9) | 99.99 | 0.089 | 100.0 / 99.9 / 95.7 | 0.076 / 0.100 / 0.134 |
| side read: old PID gains + the correction (`pidabp`) | 100.00 | 0.146 | 100.0 / 100.0 / 100.0 | 0.068 / 0.116 / 0.154 |
| side read: PID tuned, no drag constant | | | 98.6 / 98.4 / 98.2 | 0.023 / 0.060 / 0.088 |
| side read: Geometric tuned, no drag constant | | | 99.6 / 99.5 / 99.1 | 0.029 / 0.057 / 0.073 |

- **The old row's failure was missing information, not the PID.** With only the tilt correction added, the same untuned gains keep every flight at every speed.
- **Tuning bought precision and paid in kept flights.** The score of section 3 lets 1 % of flights go for 1 cm; both searches used that. The PID's lost hold flights are on 7
  of the 35 drones (10 to 11 of 100 on the worst two), the geometric controller's on 4 of the same 7.
- **The drag constant** matters for precision only; without it both still fly closer to the path than MPCOF and R3-B at every speed.
