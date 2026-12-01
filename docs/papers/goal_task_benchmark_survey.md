# SURVEY — Which goal-following task do learned quadrotor low-level controllers report? (01/12/2026)

Question: for a Crazyflie-class learned low-level controller paper, pick the trajectory-tracking (and optionally
waypoint) benchmark that reviewers expect. All rows below were re-opened from the local PDFs on 01/12/2026. Values
are verbatim unless marked DERIVED. "Primary" = the task carrying the paper's headline table.

## Count table (19 controller/model papers + 3 benchmark suites)

| # | Paper | Vehicle / regime | Training task | Primary reported task | Shape / targets | Metric |
|---|---|---|---|---|---|---|
| 1 | Hwangbo 2017 (RA-L) | AscTec Hummingbird, real | go to origin from random state | WAYPOINT + recovery | "4 points at the vertices of a 1 m-by-1 m square" | qualitative ("minor tracking error") |
| 2 | Molchanov 2019 (IROS) | CF2.0 27 g + 2 larger, real | hover at goal [0,0,2] from random init | HOVER + TRAJ | figure-eight "5.5 s long", "up to 1.6 m/s, 5.4 m/s², 24 deg roll" | mean hover err eh, mean traj err et (m) |
| 3 | Eschmann 2024 (RA-L) | CF2.1 27 g, real | position control | POSITION (20 s) + TRAJ | Lissajous p(t)=[cos(2πt/T), sin(4πt/T)/2, const], T=15/5.5/3.5 s, 4 cycles | RMSE e (3-D) and exy; #success/10 |
| 4 | Eschmann 2025 RAPTOR | 10 real quads incl. CF, CF Brushless | position control (random init) | TRAJ (+ recovery) | same fig-8, 10 s and 5.5 s, "5 consecutive full loops with an initial linear ramp-up time of 1 s" | RMSE, RMSE w/o z, max velocity |
| 5 | Chen 2025 SimpleFlight (RA-L) | CF2.1, real | random polynomial + zigzag | TRAJ suite | fig-8 T=15/5.5/3.5 s; polynomial; pentagram 0.5/1 m/s; zigzag | MED (xy), mean(SD) |
| 6 | Huang 2023 DATT (CoRL) | CF2.1, real | random polynomial + zigzag | TRAJ | polynomials (10 s), zigzag waypoints in [−1,1] m | mean tracking error (m) |
| 7 | Kaufmann 2022 (ICRA) | 0.768 kg, sim + real | trajectory tracking | TRAJ | Hover, RandA–C, RaceA–C, Split-S; real + Circle, Lemniscate | avg position error (cm) |
| 8 | Zhang 2022 | multiple quads, real | hover at goal | HOVER (success rate) | goal hover; straight + circular demo | success %, height err, cmd-tracking err |
| 9 | Saj 2026 (VFS) | Crazyflie 2.X, Flow-deck EKF, real | hover at origin | POSITION HOLD + TRAJ | Lissajous fig-8 [A cos 2πt/T, B sin 4πt/T, zref], T=15/10/5/3 s | RMSE, max err, std, delay, phase |
| 10 | O'Connell 2022 Neural-Fly (Sci. Robotics) | 2.6 kg, real, wind tunnel | (adaptive control) | TRAJ | "2.5 m wide, 1.5 m tall figure-8 ... lap time of 6.28 s" | RMS and mean (cm) |
| 11 | Shi 2019 Neural Lander (ICRA) | larger quad, real | — | SETPOINT (take-off/landing) + cross-table traj | z setpoint | z error, drift |
| 12 | Torrente 2021 GP-MPC (RA-L) | 0.8 kg, sim + real | — | TRAJ | Random polynomial, Circle, Lemniscate, ramp up/down | RMSE vs vpeak |
| 13 | Salzmann 2023 RTN-MPC (RA-L) | agile quad, sim + real | — | TRAJ | Circle, Lemniscate (vmax to 18.1 m/s sim) | mean Euclidean distance |
| 14 | Bauersfeld 2021 NeuroBEM (RSS) | racing quad, sim closed loop | — | TRAJ | Lemniscate, Slanted Circle, Random Points, Race Track, Melon | positional RMSE |
| 15 | Tagliabue 2022 (tube-MPC imitation) | real multirotor | circle / step / eight, 7 s | TRAJ (+ hover in wind) | "eight-shaped trajectory, with velocities up to 3m/s" | success rate, MPC stage cost |
| 16 | Song 2023 (Sci. Robotics) | racing quad | gate progress | RACING | Split-S, Marv tracks | lap time, success % |
| 17 | Ferede 2025 | 3"/5" racing quads | gate racing | RACING | 7 gates, 1.5×1.5 m, "figure-eight track" | gates passed, % crash |
| 18 | Yu 2023 (MARL low-level) | sim (+PyBullet) | fixed goal | GOAL REACHING | "100 random starting points within a 50 cm3 cubic space" | avg position err (cm), heading err |
| 19 | Eduardo & Caarls 2022 | sim only | go to origin, start ≤1 m | WAYPOINT | 2-waypoint pick-up course | settling time, success %, completion time |
| B1 | Panerati 2021 gym-pybullet-drones | Crazyflie model | RL: take-off and hover r=−‖[0,0,1]−x‖² | (suite) | PID circle demo | — |
| B2 | Yuan 2022 safe-control-gym | Crazyflie model | — | (suite) stabilization + tracking | circle / sinusoid / lemniscate / square | RMSE |
| B3 | Xu 2023 OmniDrones | CF/Hummingbird/Firefly | — | (suite) Hover / Track / FlyThrough / Formation | specs not in paper | — |

**Tally (rows 1–19, a paper may count twice when it has two co-primary tasks):**
- Trajectory tracking as primary or co-primary: **12/19** (#2,3,4,5,6,7,9,10,12,13,14,15). Of these, **11/12** include a
  figure-eight/lemniscate. DATT is the exception: random polynomial + zigzag only.
- Hover / position-hold / goal / setpoint as primary or co-primary: **8/19** (#1,2,3,8,9,11,18,19). In #2, #3 and #9 it is
  co-primary with a trajectory.
- Waypoint with an acceptance criterion: **1/19** (#19, sim only). Hwangbo's waypoint run (#1) is qualitative.
- Racing (gates): **2/19** (#16, #17).
- Crazyflie-class subset (#2,3,4,5,6,9 + suites): **6/6** report the SAME Lissajous figure-eight lineage or random
  polynomial/zigzag tracking.

## Crazyflie-scale trajectory spec (the lineage)
- Molchanov 2019: figure-eight "(to be executed in 5.5 s)", "up to 1.6 m/s, 5.4 m/s2 , 24 deg roll angle; 5.5 s long". Mellinger baseline 0.11 m mean err.
- Eschmann 2024: p(t) = [cos(2πt/T), sin(4πt/T)/2, const], T = 15 / 5.5 / 3.5 s, "complete 4 subsequent cycles or
  report a failed attempt if the quadrotor crashes". Table III RMSE e/exy (m): PID 0.23/0.22, 0.72/0.72, 0.88/0.87;
  Geometric 0.06/0.04, 0.16/0.16, 0.36/0.36; INDI 0.21/0.21, 1.13/1.13, 1.04/1.04; Ours 0.08/0.08, 0.17/0.15, 0.24/0.22.
- SimpleFlight 2025: same p(t) with z = 1, T = 15/5.5/3.5 s ↔ "maximum velocities of 0.6m/s, 1.6m/s, and 2.5m/s".
- RAPTOR 2025: 10 s and 5.5 s, 5 loops + 1 s ramp. Crazyflie RMSE 10 s 0.12 m, 5.5 s 0.19 m. 5.5 s ref of the dedicated
  policy "0.17 m and 0.15 m (with and without the z-axis)".
- Saj 2026 (Flow deck, slung 4.7 g payload): T = 15/10/5/3 s → RMSE 0.055/0.063/0.118/0.141 m, max err 0.108/0.112/0.192/0.220 m.
- DERIVED (mine): the shape is 2 m × 1 m (x∈[−1,1], y∈[−0.5,0.5]). Peak speed = √2·2π/T → 0.59/1.62/2.54 m/s, consistent with the printed values.

Larger drones (do NOT mix with the CF numbers): Neural-Fly 2.5 m × 1.5 m fig-8 at 6.28 s (2.6 kg). L1Quad (0.62 kg)
fig-8 x=2 sin(vt/2.51), y=1.5 sin(2vt/2.51), vmax 0–3 m/s and circle r = 1 m at 0.5–2.5 m/s. Torrente/Salzmann/NeuroBEM
circle + lemniscate at 2–18 m/s.

## Waypoint / goal specs found
- Eduardo & Caarls 2022 (sim): start ≤1 m from target, acceptance "at most 0.15 m" + attitude RMSE < 0.15 rad and
  rate RMSE < 0.15 rad/s; metrics settling time, position error, success %, course completion time.
- DATT / SimpleFlight zigzag (Crazyflie): random waypoints x,y ∈ [−1, 1] m, leg times 0.5–1.5 s (DATT) / 1–1.5 s
  (SimpleFlight), straight-line references, scored by mean error (tracking, NOT reach-and-hold).
- Yu 2023: 100 random starts in a 50 cm cube → average position error. Zhang 2022: success if final height within 0.3 m of goal.
- Hwangbo 2017: 4 waypoints on a 1 m square, no number.
- NOT FOUND in any paper checked: dwell/hold-time criteria, targets-reached-per-minute, time-to-target distributions on hardware.
