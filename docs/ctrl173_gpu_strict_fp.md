# CTRL-173: CPU and Metal closed-loop rollouts made bit-identical (controller ABI 114)

Plane: CTRL-173. Branch `ctrl173-gpu-strict-fp` off main b470b385a (controller ABI 107).
ABI numbering: 108/109 = ctrl168-dwc (merged to main as 109), 110 = ctrl172 (reserved on that branch), **111 = this**.
Function constant 18 = `FC_TRAJ` (test-only trajectory capture; FC 16 = WOB, FC 17 = FC_DWC on ctrl168).

## Finding

The house rule: a CPU/GPU mismatch is fixed now. CTRL-168 found that the CPU and Metal scorers did not fly the
same episodes. On one DWC seed, 1 of 3500 all-in episodes flipped (succ 6.37 vs 6.40 %). The new trajectory test
(below) measured the gap on the main tree: **0 of 4 episodes bit-identical, every one diverging at step 0**.

## Root causes (each one localized by the per-step trace, in the order they were removed)

| # | Op that differed | CPU | Metal (before) | Fix |
|---|---|---|---|---|
| 1 | Library compile | IEEE, no FMA (Rust never contracts) | fast-math (approximate divide/sqrt/transcendentals, FMA contraction) | `rollout_compile_options()`: fast-math off for scorer, trainer, BPTT walker; `#pragma METAL fp contract(off)` in `controller_rollout.metal` |
| 2 | RK4 | `((k1 + 2k2) + (2k3 + k4)) * dt/6`, per-episode inertia `I*s` | other sum order, `torque / s` | the CPU's order and the scaled inertia in `derivatives(I)` |
| 3 | Transcendentals | Apple libm (NOT correctly rounded, measured: e.g. cos 454k, sin 1.04M, atan2 2.9M of the tested inputs) | Metal's own | shared basic-op functions: `ram_core::det_math` (Rust) = `common.metal wnn_det_*` (Metal): atan2, asin, acos, ln, sin/cos (Cody-Waite), Box-Muller. Used by gyro/position noise, feature tilt/roll/pitch estimates, yaw, attitude-error acos, firmware-PID euler |
| 4 | `metal::cross` | three products and a subtract | library routine, different rounding (z of ω × Iω) | `cross3` spelled out (plant, overactuated torques) |
| 5 | Firmware PID (the cascade's inner rate loop: `Lpf2p`, `PidCh`, mixer, hover, transport) | **f64** | f32 (Metal has no f64) | the CPU's PID arithmetic is **f32**. This is the firmware's own precision (`pid.c`/`filter.c` are `float`) and the MCU's. The f64 public API stays (lossless widening), so the MPC/privileged shadow models are untouched |
| 6 | Teacher collective `step_with_collective` | `f32(base + d)` in f64 | n/a (student: `f32(base) + f32(d)`) | composed in f32. Restores the ABI 38 label-replay identity (it was 1 ulp off after #5) |

Why the CPU stopped being the reference in #3 and #5: in both places the CPU was the side that could not be
reproduced. For #3, libm is not correctly rounded and Metal cannot call it. For #5, the shipped firmware is f32
and Metal has no f64. Everywhere else the CPU stays the reference and the GPU was changed.

Not converted, all off the WNN student's flown path: the CPU-only teacher position loop (`position_loop.rs`, f64),
the legacy single-loop PID and allocator rivals (`pid_step`/`alloc_step`, whose CPU twin is the f64
`quat_to_euler_f64`), WOB measurement (f64 on the CPU), `shape_gamma` pow, and `sf_reward` exp. Those are the
GPU-only rival/diagnostic paths. Published rival rows are CPU-scored, so none of these reach a published number.
Follow-up: CTRL-173b if any of them ever needs to be GPU-scored.

## Parity (pure Rust, `cargo test -p ram_controller --lib --no-default-features`)

`ctrl173_strict_fp_tests.rs` compares the CPU scorer's per-step trace (TrajTrace: q, ω, position, velocity, the
observed gyro and the motor command, 20 floats per step) with the kernel's FC_TRAJ capture, bit for bit, over
full 2000-step episodes:

- `..._allin_hold_bit_identical`: cascade student, all-in plant (jitter, lag range, mocap, all weather), seeds
  777/779. Result: **4/4 + 4/4 bit-identical**.
- `..._allin_track_bit_identical`: the same on the figure-8. Result: **4/4**.
- `..._ctrl54_students_bit_identical`: the four CTRL-54 direct-PWM students (estimator on/off, action repeat
  1/10), 48 episodes each. Result: **48/48 for every student**.
- `ctrl54_..._without_forks` (renamed): it used to tolerate rare forks; it now asserts zero.

Full suite: controller 824 passed / 0 failed / 36 ignored; `ram_core` 321 / 0; `cargo check --workspace` clean.

### Part 2: the records are byte-identical too (same ABI 114)

The last gap was the per-episode metric sums (CPU f64, kernel f32). It is closed:

- `episode_acc.rs` (`EpisodeAcc`) is the kernel's per-episode f32 accumulation, term for term and in its order
  (reward terms, err / steady / mid windows, transients, effort, position). `row_agg.rs` (`RowAgg`) is ONE f64
  host fold of the per-episode values, used by `cpu_score` AND by the Metal readback. So the 20-metric row is the
  same bytes on either device.
- The all-in sinks run on the GPU: `score_controllers_metal(axis_out=, fail_out=, fail_m=, lit_out=)`
  (FC_ALLIN(19), `allin_sinks.rs`). The kernel emits f32 per-episode sums and counts; the host folds them
  through the CPU's own `AxisAcc` / `TrackFailAcc::push_episode`. One dispatch carries every sink (sf, wobble,
  all-in).
- GPU-only rival and diagnostic paths, now on det arithmetic with CPU twins and parity tests: the legacy
  attitude PID (`AttitudePidRs` f32, det euler), the allocator baseline, the wobble sample (det euler, f32 hold
  reference), `sf_reward` (det exp, f32 return), `shape_gamma` (det pow). The CTRL-172 flight stack's trace
  scorer reduces through `EpisodeAcc`, so its home gate stays bit-exact.
- Tests: `ctrl173_allin_sink_tests.rs` (row + episode tail + axes + fail + lit, NaN-canonical bytes, `fail_m`
  1 m and 1e3 m; hold s777/s779, track, the CTRL-54 students); `ctrl173_strict_fp_tests` also asserts the rows.
- Python, through the real long scorer (`long_score.score_wnn(device=)`, `scoring/device_identity.py`): TWTMMG
  s1, all-in 10 s, unit 99990101, CPU vs Metal cache row **BYTE-IDENTICAL** (err 0.80949824389504188°, steady
  0.6695455609801122°, pos 0.16784183658659457 m, 100/100 succ).

**Follow-up (controller ABI 115): the two open items are fixed.**

1. The quad E5 PID residual has a CPU scorer path. `residual_baseline.rs` (`ResidualBaseline`: Alloc | Pid |
   Firmware) is the one baseline type `rollout_one_core` composes on; `score_controllers_cpu` takes
   score_controllers_metal's kwargs (`residual_enabled`, `pid_gains`, `af_pid_*`), built by the same arguments
   (`metal_controller::e5_residual_cfg` / `ResidualBaseline::e5`). Compose-then-hold at action_repeat > 1 is
   twinned (a hold re-emits the last composed command), so the allocator's action_repeat == 1 refusal is lifted.
   The CPU refuses what Metal refuses (residual + CTBR / track / sf_out). The parity test found a real fork: the
   kernel's cascade timestep was `dt · decimation` in f32 (0.010000001 at 100 Hz) where the CPU stage uses
   `1 / attitude_hz` (0.01); the host now hands the kernel the CPU stage's own f32 (`RolloutParams.pidfw_dt`), which
   also fixes the CTBR inner stage off 500 Hz. `ctrl173_residual_tests.rs`: PID, firmware 500 Hz and 100 Hz on the
   four CTRL-54 students (action repeat 1 and 10, 48 episodes): trajectories and rows bit-identical.
2. The tracking sink (`track_out`, `ref_table.rs TrackEpisode`) is the kernel's f32 `trk_s` reduction on the CPU
   too. `ctrl101_metal_tests::assert_track_parity` is now bit-exact (rows + every sink float; was a tolerance).
   Python, through the real track scorer (`track.score_wnn(device=)`, `device_identity.py --track T`): TWTMMG s1,
   all cell, unit 99990101, figure-8 T = 5.5 and T = 3.5 (4 laps): CPU vs Metal sink (800 floats) and
   (err, steady, trk_fail) **BYTE-IDENTICAL**; the all-in 10 s row stays byte-identical on 115.

Full suite after the rebase onto main (ABI 113 → 114): controller 863 passed / 0 failed / 37 ignored;
`ram_core` 326 / 0; `cargo check --workspace` clean (pre-existing dead-code warnings only); Python controller
tests 260 passed, 2 environment-only failures (the crazyflow probe venv; skipped on main's old live wheel).

## Speed cost

`ctrl173_strict_fp_speed_cost` (ignored bench) times 64 genomes × 48 episodes × 2000 steps, best of 3, with the
IDS flow running beside it. Strict is **1.18× to 1.29×** the fast-math kernel time (0.104 s vs 0.082–0.088 s).

## Lineage impact

Every CPU trajectory moves at the ulp level. The causes are the det transcendentals (noise draws included) and
the f32 firmware PID. So all flag-off lineage pins were re-pinned, each marked `RE-PINNED 21/12/2026 CTRL-173
(ABI 114)` (Luiz ruled the lineage move 21/12 ~09:00), with the old values (or the base commit) kept beside them.

On the base seed TWTMMG s1 (all-in, mocap, 35 TEST units × 100 episodes, production CPU scorer, ABI 114 wheel
unpacked to a scratch site, scratch cache):

| metric | published cache (ABI 102) | ABI 114 (part 1) |
|---|---|---|
| succ % / fails | 100.00 / 0 of 3500 | 100.00 / 0 of 3500 |
| err deg | 1.0336 | 1.0334 |
| steady deg | 0.8367 | 0.8381 |
| pos m | 0.1554 | 0.1554 |

No episode outcome moved on the base seed. Low-succ controllers (DWC, rivals near the T/W edge) can flip a few
episodes, at fork level.

**Which published numbers would move on a re-score (nothing re-scored):**

1. Every CPU-scored cache moves at fork level: all-in (`ctrl83/data`), track (`ctrl101/data`), the stress cells,
   and the rival rows (PID, LQI, MPCOF eq-info: their noise draws change).
2. Every GPU-trained lineage. phased_ga training is GPU (GA fitness, stage select, `--select-tail`), and DAgger
   training runs on the CPU, whose features and noise moved. So a `--gate` flag-off reproduction of an ABI ≤ 110
   parent fails by construction. This is a lineage move, and it is Luiz's call.
3. **No published cache was GPU-scored.** `long_score`, `cell_score`, `allin_pos` and `track` capture
   `score_controllers_cpu`, and the experiment driver's scoring env pins `WNN_CONTROLLER_GPU_EVAL=0`. The
   GPU-scored numbers are training-time only: gen-lines, VAL stage select, `--select-tail`, the run-log held-out
   lines, and `teacher_free/mga_train` when its device is gpu.

## Proposal (not applied): pick the scoring device from the IDS worker state

This is only legal from ABI 114 on, because the trajectories are identical on both devices.

- A `ScoringDevice` (`wnn.control_bench`) reads the dashboard's running flows (`GET /api/flows`, status
  running). If none are running, it picks gpu; otherwise cpu. If controller ABI < 114, it always picks cpu.
- Decide per TEST unit, not per job. Because the result is device-independent, a job may switch mid-way when an
  IDS flow starts, and the CPU takes over at the next unit.
- Record `device` per unit in the cache summary (audit trail).
- The last gap (per-episode sums) is closed in part 2 above: the all-in cache row is byte-identical on either
  device.
- Training (`driver.train_env`) uses the same picker instead of always taking the GPU.

## Deploy

Controller wheel only (`ram_controller`, ABI 114; drafted as 111, main took 112/113 first). The `ram_core` additions (`det_math`) and the new
`common.metal` inline functions are unused by the worker, so the IDS worker wheel needs no swap. Its next
rebuild picks them up unchanged. Stage `src/wnn/control/_accel.py` (EXPECTED_ABI 114) with the wheel. Never
install while a controller chain is armed.

## MCU follow-up

The MCU C port of the student features should use the same det atan2/acos (`det_math` is basic IEEE ops only,
so it ports verbatim).
