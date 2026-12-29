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

## 6. Result (29/12/2026; all 84 reads and 84 attitude reads done, none failed)

The gate passed on all four tasks before the first read. The table, as the script prints it:

```
CTRL-210: R3-B on the standard TEST, 35 drones x 100 flights per seed and task, with and without the random +-10 % error on its hover thrust. The rivals never carry it.
better on = seeds that are better without the error ('=k': k seeds the same). explained = the share of the gap to that rival that goes when the error goes; – = no gap, more than 100 % = R3-B is then ahead.

R3-B 128 starts (CTRL-196 A), n = 3 (s1, s2, s3)
task  column          with error   without  better on       MPCOF tuned explained  PID + tilt corr. explained
hold  succ %              100.00    100.00     0/3 =3            100.00         –            100.00         –
hold  stable %            100.00    100.00     0/3 =3            100.00         –            100.00         –
hold  err °                0.575     0.584        0/3             0.216      -3 %             0.261      -3 %
hold  tilt °               0.382     0.394        0/3             0.142      -5 %             0.078      -4 %
hold  heading °            0.349     0.348        2/3             0.133       0 %             0.238       1 %
hold  pos m                0.110     0.112        0/3             0.150         –             0.146         –
15    succ %              100.00    100.00     0/3 =3            100.00         –            100.00         –
15    RMSExyz m            0.127     0.130        0/3             0.075      -5 %             0.068      -5 %
15    tilt vs path °        1.23      1.25        1/3              0.18      -2 %              0.15      -2 %
15    heading °             0.49      0.50        0/3              0.37      -6 %              0.47     -30 %
5.5   succ %              100.00    100.00     0/3 =3             99.86         –            100.00         –
5.5   RMSExyz m            0.119     0.125        0/3             0.116    -186 %             0.116    -187 %
5.5   tilt vs path °        2.72      2.77        0/3              0.70      -2 %              0.74      -2 %
5.5   heading °             0.71      0.72        1/3              0.27      -1 %              0.51      -1 %
3.5   succ %               99.49     99.51     1/3 =2             99.49         –            100.00       6 %
3.5   RMSExyz m            0.110     0.111        2/3             0.168         –             0.154         –
3.5   tilt vs path °        3.94      3.91        1/3              2.74       2 %              1.55       1 %
3.5   heading °             1.87      1.84        3/3              1.44       6 %              1.48       7 %

R3-B (CTRL-187), n = 9 (s1, s2, s3, s4, s5, s6, s7, s8, s9)
task  column          with error   without  better on       MPCOF tuned explained  PID + tilt corr. explained
hold  succ %               99.99     99.99     1/9 =7            100.00       0 %            100.00       0 %
hold  stable %             99.99    100.00     1/9 =8            100.00      50 %            100.00      50 %
hold  err °                0.667     0.677        5/9             0.216      -2 %             0.261      -2 %
hold  tilt °               0.399     0.411        3/9             0.142      -5 %             0.078      -4 %
hold  heading °            0.442     0.444        5/9             0.133      -1 %             0.238      -1 %
hold  pos m                0.089     0.086        5/9             0.150         –             0.146         –
15    succ %               99.99    100.00     2/9 =7            100.00     100 %            100.00     100 %
15    RMSExyz m            0.076     0.074        8/9             0.075     188 %             0.068      31 %
15    tilt vs path °        1.05      1.03        8/9              0.18       2 %              0.15       2 %
15    heading °             0.50      0.51        2/9              0.37      -1 %              0.47      -5 %
5.5   succ %               99.95     99.97     4/9 =5             99.86         –            100.00      47 %
5.5   RMSExyz m            0.100     0.099        6/9             0.116         –             0.116         –
5.5   tilt vs path °        2.78      2.79        5/9              0.70      -0 %              0.74      -0 %
5.5   heading °             0.97      0.96        5/9              0.27       2 %              0.51       3 %
3.5   succ %               95.73     96.58        6/9             99.49      23 %            100.00      20 %
3.5   RMSExyz m            0.134     0.130        8/9             0.168         –             0.154         –
3.5   tilt vs path °        4.80      4.71        7/9              2.74       4 %              1.55       3 %
3.5   heading °             2.95      2.86        8/9              1.44       6 %              1.48       6 %

R3-B 10 s flights (CTRL-190), n = 9 (s1, s2, s3, s4, s5, s6, s7, s8, s9)
task  column          with error   without  better on       MPCOF tuned explained  PID + tilt corr. explained
hold  succ %               99.96     99.96     0/9 =8            100.00      -8 %            100.00      -8 %
hold  stable %             99.95     99.94     0/9 =6            100.00     -25 %            100.00     -25 %
hold  err °                1.023     1.081        0/9             0.216      -7 %             0.261      -8 %
hold  tilt °               0.765     0.828        0/9             0.142     -10 %             0.078      -9 %
hold  heading °            0.468     0.473        4/9             0.133      -1 %             0.238      -2 %
hold  pos m                0.137     0.138        1/9             0.150         –             0.146         –
15    succ %               99.95     99.96     2/9 =7            100.00      18 %            100.00      18 %
15    RMSExyz m            0.117     0.117        5/9             0.075      -0 %             0.068      -0 %
15    tilt vs path °        1.15      1.16        5/9              0.18      -1 %              0.15      -1 %
15    heading °             0.55      0.54        4/9              0.37       2 %              0.47       5 %
5.5   succ %               99.93     99.94     2/9 =7             99.86         –            100.00      14 %
5.5   RMSExyz m            0.122     0.123        4/9             0.116     -20 %             0.116     -20 %
5.5   tilt vs path °        2.76      2.76        5/9              0.70      -0 %              0.74      -0 %
5.5   heading °             0.98      0.98        5/9              0.27      -0 %              0.51      -1 %
3.5   succ %               98.82     99.35        7/9             99.49      80 %            100.00      45 %
3.5   RMSExyz m            0.131     0.129        6/9             0.168         –             0.154         –
3.5   tilt vs path °        4.21      4.20        4/9              2.74       1 %              1.55       0 %
3.5   heading °             2.37      2.33        8/9              1.44       4 %              1.48       4 %
```

succ % on the figure-8 is computed here from the exact flight counts. The read files round it near 100 (2 lost flights of 3 500 are stored as 99.9), so a few figures differ by up to 0.05 from the one table.

### 6.1 Reading

- **The error does not explain the hold, tilt or heading gaps.** Its share of them is between -10 and +7 %; the few larger figures have tiny gaps (below).
  - On the hold R3-B is slightly WORSE without it, and steadily so (tilt on 18 of 21 memories, err on 16, position on 15): tilt 0.382 to 0.394 deg (CTRL-196, worse on 3 of 3 seeds), 0.399 to 0.411 (CTRL-187, worse on 6 of 9), 0.765 to 0.828 (CTRL-190, worse on 9 of 9). They were trained with the error; why it helps them there was not looked into.
  - Tilt vs path at T = 3.5 s moves by 0.01 to 0.09 deg against a gap of 1.2 to 2.1 deg to MPCOF.
- **The one gap it does reach into is succ at T = 3.5 s:**

  | arm | with error, succ % | without, succ % | seeds better / equal / worse | MPCOF tuned |
  |---|---|---|---|---|
  | CTRL-196 A (n = 3) | 99.49 | 99.51 | 1 / 2 / 0 | 99.49 |
  | CTRL-187 (n = 9) | 95.73 | 96.58 | 6 / 0 / 3 | 99.49 |
  | CTRL-190 (n = 9) | 98.82 | 99.35 | 7 / 0 / 2 | 99.49 |

  - **One seed carries much of it.** s3 gains 5.03 points on CTRL-187 (90.71 to 95.74 %) and 2.69 on CTRL-190 (96.89 to 99.57 %). Without s3 the means go from 96.36 to 96.69 % and from 99.06 to 99.32 %.
  - **It is likely, not proven:** over the 21 memories 14 are better, 5 worse and 2 equal (two-sided sign test, p = 0.06).
  - On CTRL-196, the best of the three recipes, there is nothing to gain: 3 more flights of 10 500.
- **Small but steady on the fast figure-8:** heading at T = 3.5 s is better without the error on 19 of 21 seeds and RMSExyz on 16 of 21, by at most 0.09 deg and 0.004 m on the means.
- **Against section 4's expectation:** hold position did not get better (0.110 / 0.112, 0.089 / 0.086, 0.137 / 0.138 m), and the effect came on the fast figure-8, where little was expected.

### 6.2 Where the share means nothing, because the gap itself is tiny

- **succ and stable on the hold, and succ at T = 15 and 5.5 s:** a handful of flights. CTRL-187 loses 3 of 31 500 at T = 15 s with the error and 0 without ("100 %"), and 15 against 8 at T = 5.5 s ("47 %"). On the hold 1 flight makes CTRL-187's "50 %" (stable), and 4 flights CTRL-190's "-25 %" (stable).
- **succ at T = 3.5 s on CTRL-196:** 0.00 to 0.01 points from MPCOF; no share against MPCOF is given, and the "6 %" against the PID is 3 flights.
- **RMSExyz at T = 5.5 s:** CTRL-196 is 0.003 m from both rivals, so its 0.006 m reads as "-186 %"; CTRL-190 is 0.005 m away ("-20 %").
- **RMSExyz at T = 15 s on CTRL-187:** 0.001 m from MPCOF ("188 %") and 0.008 m from the PID ("31 %"); the change is 0.003 m.
- **Heading at T = 15 s against the PID:** a gap of 0.03 deg on CTRL-196 ("-30 %").

### 6.3 Limits

- The memories were TRAINED with the error. This shows what the error costs them on TEST, not what a controller trained without it could do.
- The TEST drones are the ones the arms were chosen on, so these are development numbers. The final ones come from 35 new drones.
- The shares are computed on means over 3 or 9 seeds, and the spread between seeds is larger than most of the changes.

### 6.4 What follows

The standard table keeps the error on. These numbers stand beside it as a second condition, not as new rows.

**Changed on 29/12/2026 (Luiz, CTRL-217):** the one table now shows the reads without the error, for every row; see `docs/ctrl217_no_thrust_error_table.md`.
