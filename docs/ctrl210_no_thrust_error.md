# CTRL-210: the standard TEST without R3-B's random thrust error

Written 28/12/2026, before any read of this condition (Plane CTRL-210; Luiz: yes, 28/12). No training. TEST drones, development evidence.

## 1. Question

Each flight R3-B starts with a hover thrust that is wrong by a random amount of up to 10 % (`collective_cmd_jitter` 0.1, uniform). MPCOF, the PIDs and the geometric controller get the exact
nominal hover thrust. How much of R3-B's gap to MPCOF tuned, and to the PID with the tilt correction, is this error?

## 2. The read

- **Memories, all at 15 000 it:** CTRL-187 R3-B s1 to s9, CTRL-190 R3-B s1 to s9, CTRL-196 with both hints s1 to s3. They were TRAINED with the error and are not changed.
- **Flights:** the standard ones, 35 TEST drones x 100 flights: hold 10 s, figure-8 at T = 15, 5.5 and 3.5 s, mocap, every perturbation. Only the error is off. Each memory is read once in this condition.
- **The switch is CTRL-205's** (`mm_all_1_c0`), with one repair made before any read. At exactly 0 the simulator set-up skips the random number of the thrust error, and the drone's MASS, drawn right after it, would
  become another one: not the same flights. The switch now uses 1e-300 in place of 0, which leaves the hover thrust the same to the last bit and every other draw where it was. Checked on one drone, hold and
  T = 3.5 s: of all the inputs of the scorer only the thrust error differs. CTRL-205's own reads used the switch at a fixed mass, where nothing is drawn after it, so its numbers stand.
- **Attitude columns:** the standard repeats of the same flights (`level_attitude.py`, `path_attitude.py`); a repeat whose position numbers move is refused.

## 3. Gate, before the first read

The same reader with the error ON must repeat the published read of CTRL-187 s3 on all four tasks: the hold's per-drone numbers bit for bit, the figure-8's lost flights and attitude error on every drone and
its pooled numbers. One difference and nothing is read. (s3 because it has lost flights in all four tasks: 1, 2, 1 and 325.)

## 4. Reading, fixed now

- The standard columns, with and without the error, side by side, on the same seeds, beside MPCOF tuned and the PID with the tilt correction (their published rows; neither carries the error).
- **Share of the gap explained**, per column: (with - without) / (with - rival). Given only where R3-B with the error is worse than the rival; where it is already level or better there is no gap to explain. More
  than 100 % means that R3-B without the error is better than the rival. Computed on the mean over the seeds; how many seeds move the same way stands beside it.
- **Expected:** hold position and height better, because the height loop starts right; little on the fast figure-8 (CTRL-205's secondary read: at mass x1.6, T = 3.5 s, nothing moved). Attitude columns: hardly any change.
- **What it is not:** a new row for the one table. The standard TEST keeps the error, and the paper's rows are read on 35 new drones. It also does not say what a memory TRAINED without the error would do.

## 5. Files

`mismatch/no_thrust_error.py` (reader and gate), `mismatch/no_thrust_error_table.py` (the table), launcher `scripts/ctrl210_no_thrust_error.sh` from the frozen copy `wnn7/src_ctrl210`, wheel `wnn7/site118_path`,
CPU only, nice 15, at most two processes. Output `logs/controller/ctrl210/`, which no standard table scans. Stop: `touch logs/controller/ctrl210/stop`.
