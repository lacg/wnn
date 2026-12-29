# CTRL-217: the one table without the hover thrust error, for every row

29/12/2026 (Plane CTRL-217). Luiz: the random hover thrust error is 0 % for every row of the one controller table. The classical and learned-rival rows never had it; the R3 rows did. Why: `docs/ctrl215_thrust_error_realism.md`.
TEST drones, development evidence.

## 1. What the table shows now

- **R3 rows come only from the TEST reads without the error.** CTRL-196 A was read that way in CTRL-210 (n = 3). CTRL-207 s1 and s2, CTRL-208 s2 and CTRL-209 s2 were read on 29/12. Every column was stored; nothing is missing.
- **A seed not yet read without the error is not counted,** and a line under the table names it. An arm with no such seed has no row. One split of the table code is one condition, so no mean can mix the two.
- **The memories were trained with the error,** and with an input that tells them its size. Only CTRL-218 trains without both. Its launcher reads it without the error itself, and its row appears after its first seed.
- **The reads with the error stay stored** (`--split r3-test`). A flow page shows the new condition where it exists. A row still in the old one says "with thrust error", and its parent is then shown in the old one too. The table of the runs has a column for it.

## 2. The reads

Per memory: first the gate (the same reader with the error ON repeats the published read on all four tasks), then each task once, then the attitude columns. All 16 gate checks were identical on every drone; no read failed.

## 3. The R3 rows, old and new

Figure-8 cells are T = 15 | 5.5 | 3.5 s. "with" and "without" pool the same seeds.

| arm | error | n | succ % | stable % | err ° | tilt ° | heading ° | pos m | fails |
|---|---|---|---|---|---|---|---|---|---|
| CTRL-196 A, the base | with | 3 | 100.00 | 100.00 | 0.575 | 0.382 | 0.349 | 0.110 | 0/10500 |
| | **without** | 3 | 100.00 | 100.00 | 0.584 | 0.394 | 0.348 | 0.112 | 0/10500 |
| CTRL-207 varied drones, s1 s2 | with | 2 | 100.00 | 99.41 | 0.869 | 0.549 | 0.530 | 0.116 | 41/7000 |
| | **without** | 2 | 100.00 | 99.95 | 0.786 | 0.468 | 0.520 | 0.116 | 3/7000 |
| CTRL-208 position cuts, s2 | with | 1 | 98.97 | 99.11 | 1.078 | 0.855 | 0.491 | 0.436 | 31/3500 |
| | **without** | 1 | 99.00 | 99.14 | 1.046 | 0.829 | 0.478 | 0.380 | 30/3500 |
| CTRL-209 near reward, s2 | with | 1 | 100.00 | 100.00 | 1.043 | 0.859 | 0.437 | 0.142 | 0/3500 |
| | **without** | 1 | 100.00 | 100.00 | 1.037 | 0.851 | 0.438 | 0.141 | 0/3500 |

| arm | error | succ % | RMSExyz m | MEDxyz m | RMSExy m | tilt vs path ° | heading ° |
|---|---|---|---|---|---|---|---|
| CTRL-196 A | with | 100.0, 100.0, 99.5 | 0.127, 0.119, 0.110 | 0.122, 0.112, 0.101 | 0.123, 0.114, 0.099 | 1.23, 2.72, 3.94 | 0.49, 0.71, 1.87 |
| | **without** | 100.0, 100.0, 99.5 | 0.130, 0.125, 0.111 | 0.124, 0.118, 0.102 | 0.126, 0.120, 0.100 | 1.25, 2.77, 3.91 | 0.50, 0.72, 1.84 |
| CTRL-207, s1 s2 | with | 100.0, 100.0, 100.0 | 0.113, 0.114, 0.133 | 0.105, 0.105, 0.121 | 0.102, 0.104, 0.118 | 1.62, 3.41, 4.59 | 0.54, 1.13, 3.06 |
| | **without** | 100.0, 100.0, 100.0 | 0.115, 0.118, 0.127 | 0.108, 0.109, 0.116 | 0.105, 0.108, 0.114 | 1.56, 3.41, 4.52 | 0.53, 1.12, 2.85 |
| CTRL-208, s2 | with | 99.0, 99.5, 99.1 | 0.041, 0.059, 0.068 | 0.037, 0.053, 0.061 | 0.027, 0.050, 0.050 | 1.48, 3.21, 4.48 | 0.70, 0.90, 2.41 |
| | **without** | 98.9, 99.4, 99.0 | 0.042, 0.059, 0.067 | 0.038, 0.054, 0.060 | 0.026, 0.050, 0.049 | 1.47, 3.23, 4.42 | 0.74, 0.87, 2.34 |
| CTRL-209, s2 | with | 100.0, 100.0, 99.7 | 0.107, 0.099, 0.107 | 0.103, 0.093, 0.100 | 0.103, 0.095, 0.097 | 1.29, 3.21, 4.51 | 0.57, 0.85, 2.23 |
| | **without** | 100.0, 100.0, 99.9 | 0.107, 0.099, 0.105 | 0.102, 0.092, 0.098 | 0.103, 0.094, 0.094 | 1.33, 3.17, 4.33 | 0.57, 0.87, 2.18 |

- **The changes are small.** The largest: CTRL-207 fails 3 holds of 7 000 instead of 41 (s1: 2 instead of 38), and CTRL-208's hold position goes from 0.436 to 0.380 m. Each rests on one seed.
- **The base is slightly worse without the error** (RMSExyz at T = 5.5 s: 0.119 to 0.125 m). For its hold tilt CTRL-213 found the cause in the input that tells it the error, not in the thrust.
- **The other rows did not move:** all nine classical and learned-rival rows are the same, cell by cell, as in `logs/controller/tick/ctrl.txt`.

## 4. New seeds

`scripts/ctrl217_no_thrust_error.sh wait` looks every minute for a finished normal TEST read of CTRL-207, 208, 209, 211, 212 and 216, and flies the gate and the read without the error, one process at a time (about 30 minutes per memory).
On 29/12 that leaves CTRL-207 s3 and CTRL-216 s2. A failure is listed in `logs/controller/ctrl217/failed` and not repeated. The reads go to `logs/controller/ctrl210/reads`.
