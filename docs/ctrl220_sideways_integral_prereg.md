# CTRL-220: does a sideways position integral help the PID and MPCOF rows? (prereg)

**Written 29/12/2026, before any tuning and before any VAL or TEST flight with it.** The numbers in sections 2 and 3 are plumbing looks on private drones (seeds from
219500001 on). No training, tuning, VAL or TEST pool uses them. The flight conditions are CTRL-219's ordinary day.

## 1. The question

The day gives every flight a constant attitude error. The controller holds a wrong level, so the drone is pushed sideways for good and stands off its point: 0.17 m per degree for a
position loop of 1 rad/s. A sum (integral) of the measured sideways position error takes such an offset away. Does it make a difference on the classical rows, and does MPCOF's
observer already do that job?

## 2. The observer does not cover it

From the code:

- `CascadeDhat::observe` (`cascade_dhat.rs`) takes two things: the gyro and the motor command of the last step. It compares the measured angular acceleration with the one the motors should give.
  Its estimate is an angular acceleration in body axes. No position, velocity or attitude goes in.
- `CtbrMpcOf::decide` (`ctbr_mpcof.rs`) uses that estimate only to correct the body-rate setpoint. The attitude target comes from the outer law, `RivalPilot::decide`, which is proportional and
  derivative in position (`position_loop.rs`, `track_law.rs`) and has no memory.
- The tilt correction (`probe_bias_comp`) predicts the error of the attitude filter from the velocity. It is not told the day's attitude error, and it reads no position.

A drone that stands still off its point has zero gyro and motors in balance. That is exactly what the observer sees at the point itself. So it cannot see the offset, whatever its gain.

From flights with the attitude error alone (4 private drones, 24 flights, sideways offset, mean over a window):

| row | gain | 8 to 10 s | 18 to 20 s |
|---|---|---|---|
| MPCOF tuned | 0 | 0.148 m | 0.149 m |
| MPCOF tuned | 0.2 | 0.100 m | 0.008 m |
| PID + tilt correction | 0 | 0.148 m | 0.149 m |
| PID + tilt correction | 0.2 | 0.101 m | 0.008 m |

Without the sum the two rows stand equally far off.

## 3. What is added

One formula for every row (`sideways_integral.rs`), taken out of `fair_outer.rs`: wanted acceleration += k_i x sum of (reference - measured position), sideways in the world frame, k_i = gain x w^3
with w the row's position loop. It is summed once per outer decision (10 ms), asks for at most 2 m/s^2 per axis, waits while the tilt limit binds, and starts each flight at zero.

- **MPCOF tuned:** `probe_xy_ki`, added to its outer law on the hold and on the path. Planner, observer and thrust law are untouched.
- **PID + tilt correction:** its existing `xy_ki`, now a named tuning (`pidabp`).
- **PID tuned, geometric tuned:** they have the gain in their search since CTRL-204.
- Gain 0 is the row as it was, bit for bit. LQI gets nothing: it is a row without tilt correction and is not tuned.

The whole day, 5 private drones, 500 flights per number, 100 % success everywhere. Hold = position error, m. The others = RMSExyz, m. Score = the tuning score.

| row | gain | hold | T=15 | T=5.5 | T=3.5 | score |
|---|---|---|---|---|---|---|
| MPCOF tuned | 0 | 0.201 | 0.172 | 0.185 | 0.208 | 0.192 |
| MPCOF tuned | 0.2 | 0.171 | 0.072 | 0.116 | 0.158 | 0.130 |
| MPCOF tuned | 0.4 | 0.172 | 0.073 | 0.114 | 0.154 | 0.128 |
| MPCOF tuned | 0.8 | 0.176 | 0.077 | 0.125 | 0.166 | 0.136 |
| PID + tilt correction | 0 | 0.203 | 0.172 | 0.188 | 0.199 | 0.191 |
| PID + tilt correction | 0.2 | 0.174 | 0.075 | 0.124 | 0.152 | 0.131 |
| PID + tilt correction | 0.4 | 0.175 | 0.076 | 0.123 | 0.150 | 0.131 |
| PID + tilt correction | 0.8 | 0.179 | 0.080 | 0.135 | 0.164 | 0.140 |

So the expected answer is yes, it helps, most on the slow path. The gain is still chosen on the tuning drones, not from this table. The table did set one thing: these two rows search 0 to 0.8, not
0 to 0.4, because their best lies near 0.3. The other two keep 0 to 0.4.

Tilt error on the same day, degrees, 10 private drones (hold / T=15 / T=5.5 / T=3.5): MPCOF tuned 0.17 / 0.26 / 0.93 / 2.80 without and 0.23 / 0.29 / 0.95 / 2.82 with gain 0.3; PID + tilt
correction 0.08 / 0.20 / 1.00 / 1.92 and 0.15 / 0.23 / 1.02 / 1.92. The sum costs under 0.1 degree, because at 8 to 10 s it is still moving the drone back.

## 4. The tuning

Program, score, drones and budget are CTRL-204's (`fair/tune.py --cell day`): tuning drones 1761778187 to 1761778206, score = mean over the four tasks of success x position error + lost share x 1 m.

- **MPCOF, PID, geometric:** 160 settings on 5 drones, then 16 finalists on all 20 (stage `final`). MPCOF's search now has five gains, the new one among them.
- **New last stage, `without`:** the same finalists fly again on the 20 drones with the integral set to 0. So 0 is always tried, whatever the search did, and both versions are chosen the same way.
- **PID + tilt correction:** only the integral gain moves, 17 even steps from 0 to 0.8, all on the 20 drones. Everything else stays as shipped. Its version without the sum is the present row.
- **Per row two versions are frozen:** *with* = the lowest score of `final`; *without* = the lowest score with gain 0.
- If the search itself ends at gain 0, there is one version and one read, and the answer for that row is "the tuning does not want it".
- The version for the paper's table is the one with the lower tuning score. TEST does not choose.
- The two versions of PID and geometric share their other gains, which were searched with the sum on. That leans a little towards *with*. MPCOF's other gains belong to its inner loop, so there it matters less.

Launcher: `scripts/detach_launch.py /dev/null REPO -- scripts/ctrl220_sideways_integral.sh PID...`. One tuning after another, 2 processes, nice 15. It reads no TEST and commits nothing. Started
again, it goes on after the last finished batch. Site: `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site220_integral` (ABI 118). Outputs: `logs/controller/ctrl220/tune_{pidabp,mpcof,pid,geometric}.yaml`.
These tunings take the place of the three in CTRL-219's section 7, point 3.

| tuning | measured, one setting on one drone, four tasks, 2 processes | settings x drones | whole tuning |
|---|---|---|---|
| `pidabp` | 2.5 s | 340 | 14 min |
| `mpcof` | 3.1 s | 1440 | 73 min |
| `pid` | 2.5 s | 1440 | 61 min |
| `geometric` | xy_omega 4.13869, xy_zeta 1.01371, xy_ki 0.32506, lead_s 0.03661, rate_ff 0.57142, z_omega 5.95964, att_omega 7.76615, att_ki 0.26564, yaw_omega 6.19709, rate_gain 0.71752 | xy_omega 4.1765, xy_zeta 0.9377, xy_ki 0, lead_s 0.02761, rate_ff 0.52855, z_omega 6, att_omega 7.73634, att_ki 0.35742, yaw_omega 3.80599, rate_gain 0.68617 | without | 1a312cdcef40 | FROZEN 29/12/2026 |
| `geometric` | 2.7 s | 1440 | 65 min |

Together about 3 h 35 min, measured with 8 settings spread over the search on 2 private drones while the other trainings ran.

## 5. The TEST read

After the choices are frozen in a commit: one read per frozen version and task, 35 drones x 100 flights.
`python -m wnn.control_bench.ordinary_day.read --tuned logs/controller/ctrl220/tune_C.yaml --sum with|without --name NAME --task hold|15|5.5|3.5 --out-dir logs/controller/ctrl220/data/test`, same site. That is
at most 8 versions, 32 reads. The reader refuses a second read of the same name.

What counts as a difference, per row, *with* against *without* on the same drones and flights (**proposed, not ruled**):

| number | better when |
|---|---|
| hold position error | at least 0.01 m lower, and lower on at least 25 of the 35 drones |
| RMSExyz, each T | at least 0.01 m lower, and lower on at least 25 of the 35 drones |
| success %, each task | at least 0.5 points higher |
| tilt error, each task | at least 0.1 deg lower |

"Worse" is the same with the signs turned. (25 of 35 is a two-sided sign test at p = 0.02.) All four numbers are shown for all versions, whichever way they go.
**The sum makes a difference** when hold position or an RMSExyz gets better and success gets worse nowhere. The observer already covers it if MPCOF shows no difference and the PID rows do.

## 6. Limits

- **A 10 s hold is short for it.** The sum also collects the way in from the start (about 1 m s) and must pay that back, so it settles in 10 to 20 s. In section 2 it has taken away a third of the offset at 8 to 10 s and
  nearly all of it at 18 to 20 s. The hold therefore shows only part of the gain, and its level tilt can look slightly worse because the drone is still moving. The paths last four laps (60, 22 and 14 s).
- The tuning score uses the same 10 s hold, so it leans to gains that settle fast.
- The day's attitude error is constant. An integral is the right tool for exactly that; it does less against an error that wanders.
- R3-B has no such sum among its inputs. A classical row with it is told something R3-B is not: the history of the position error. That belongs next to the table.

## 7. Checks

- Rust: 983 tests, 944 passed, 0 failed, 39 ignored (the same 39 as before). Five are new: nothing summed is the shipped law; the sign; the wait at the tilt limit and the bound; off is the shipped scorer to the
  bit; the observer reads nothing of a standing offset.
- Six rows (MPCOF tuned, PID + tilt correction, PID tuned, geometric tuned, LQI, a trained WNN), hold and T=3.5, day and the old conditions: the new wheel and CTRL-219's give the same bits.
- The classical rows are flown on the CPU only; there is no Metal path for them. The learned controllers' CPU and Metal paths are not touched, and their parity tests pass.
- Python: the 431 tests of `tests/control_bench_*` pass, 16 of them in the new file. `src/wnn/control` is untouched.

## 8. Frozen choices, before their TEST read

Lowest tuning score of each version (section 4). "Paper version" = the lower of the two scores. `scripts/ctrl220_test_reads.sh` reads only rows marked here. `pidabp` is one of two PID candidates: `pid` is still tuning, and the
lower tuning score of the two becomes the paper's PID row.

| row | with the sum | without it | lower score | tuning file, sha256 | status |
|---|---|---|---|---|---|
| `pidabp` | xy_ki 0.3 | xy_ki 0 (as shipped) | with | ce506125c6d6 | FROZEN 29/12/2026 |
| `mpcof` | model_lag_s 0.22447, att_weight 116.63033, rate_weight 0.89637, observer_gain 0.02052, xy_ki 0.31042 | model_lag_s 0.19389, att_weight 124.028, rate_weight 0.78372, observer_gain 0.02, xy_ki 0 | with | a8c56c3ae140 | FROZEN 29/12/2026 |
| `pid` | xy_omega 3.94505, xy_zeta 1.48618, xy_ki 0.28436, lead_s 0.1179, rate_ff 0.50535, z_omega 5.45504, att_kp 0.7905, att_ki 0, yaw_kp 0.58749, rate_gain 0.52595 | xy_omega 3.94505, xy_zeta 1.48618, xy_ki 0, lead_s 0.1179, rate_ff 0.50535, z_omega 5.45504, att_kp 0.7905, att_ki 0, yaw_kp 0.58749, rate_gain 0.52595 | with | 3a6a6741678e | FROZEN 29/12/2026 |

The paper's PID row, by the lower tuning score of the two candidates: **`pid`**, decided before `pid` was read on TEST (`pidabp` had been read at 16:08; the rule was written before either).
