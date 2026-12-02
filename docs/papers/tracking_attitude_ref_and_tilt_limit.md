# SURVEY: attitude reference map and tilt limit in quadrotor trajectory tracking (01/12/2026)

Context: CTRL-101 figure-8 tracking (design `docs/ctrl101_trajectory_tracking_design.md`, open decisions D2 and D5).
This survey answers two questions:

- **Q1.** When a tracking paper derives a reference attitude (tilt) from the desired acceleration, or reports an
  attitude error, does it use the EXACT thrust-vector / differential-flatness map or the LINEARISED small-angle map
  (θ ≈ a_x/g, φ ≈ −a_y/g)?
- **Q2.** What tilt limit do these papers use for figure-8 or aggressive tracking on small quadrotors?

Every value below was read in this run from the local PDF or source file. Values are verbatim unless they are
marked **DERIVED**, which means my own arithmetic with the formula shown.

## Sources opened in this run

| Key | Citation | Local copy |
|---|---|---|
| MK11 | D. Mellinger, V. Kumar, "Minimum snap trajectory generation and control for quadrotors", ICRA 2011, pp. 2520–2525. [IEEE 5980409](https://ieeexplore.ieee.org/abstract/document/5980409). PDF copy read from a [ULisboa course page](https://elearning.ulisboa.pt/pluginfile.php/556974/mod_page/content/2/05980409.pdf). It is an IEEE Xplore download. | `papers/mellinger2011_minimum_snap.pdf` |
| LLM10 | T. Lee, M. Leok, N. H. McClamroch, "Control of Complex Maneuvers for a Quadrotor UAV using Geometric Methods on SE(3)", [arXiv:1003.2005v4](https://arxiv.org/abs/1003.2005). This is the arXiv version of the CDC 2010 geometric tracking paper. | `papers/lee2010_geometric_tracking_se3.pdf` |
| F18 | Faessler, Franchi, Scaramuzza, RA-L 2018 (rotor drag flatness) | `papers/faessler2018_rotor_drag_flatness.pdf` (already had [summary](faessler2018_rotor_drag_flatness.md)) |
| S22 | S. Sun, A. Romero, P. Foehn, E. Kaufmann, D. Scaramuzza, "A Comparative Study of Nonlinear MPC and Differential-Flatness-Based Control for Quadrotor Agile Flight", IEEE T-RO 2022, [arXiv:2109.01365v6](https://arxiv.org/abs/2109.01365) | `papers/sun2022_nmpc_vs_dfbc.pdf` |
| P17 | Preiss et al., Crazyswarm, ICRA 2017 | `papers/preiss2017_crazyswarm.pdf` ([summary](preiss2017_crazyswarm.md)) |
| M19 | Molchanov et al., Sim-to-(Multi)-Real, IROS 2019 | `papers/molchanov2019_sim_to_multi_real.pdf` |
| E24 | Eschmann et al., Learning to Fly in Seconds, RA-L 2024 | `papers/eschmann2024_learning_to_fly_in_seconds.pdf` |
| K22 | Kaufmann et al., Benchmark of learned control policies, ICRA 2022 | `papers/kaufmann2022_benchmark_learned_control_policies.pdf` |
| H23 | Huang et al., DATT, CoRL 2023 | `papers/huang2023_datt.pdf` |
| C25 | Chen et al., SimpleFlight, RA-L 2025 | `papers/chen2025_simpleflight.pdf` |
| SO23 | Song et al., Reaching the limit (Sci. Robotics 2023) | `papers/song2023_optimal_control_vs_rl_racing.pdf` |
| L16 | Luis & Le Ny 2016, nanoquad LQT (CF2.0) | `papers/luis2016_nanoquad_trajectory_controller.pdf` |
| FW | bitcraze/crazyflie-firmware @ `654832287780`: `controller_mellinger.c`, `controller_lee.c`, `controller_brescianini.c` and `supervisor.c` were fetched in this run. `position_controller_pid.c` and the platform defaults were already there. | `papers/bitcraze_fw_654832287780/` |

## Master table

"Exact" means z_B,des = a_des/‖a_des‖ (equivalently F_des/‖F_des‖). That is the thrust-direction / flatness map.
The Euler form (pitch = atan2(a_x, g+a_z), roll = asin(−a_y/‖a+g‖)) is the same map in angle coordinates.

| Paper | Regime / platform | Attitude reference map | Attitude error definition | Reports attitude error during tracking? | Tilt limit | Tilt actually reached |
|---|---|---|---|---|---|---|
| MK11 | real, AscTec Hummingbird, Vicon | **Exact**: z_B,des = F_des/‖F_des‖ (p. 2522) | SO(3): e_R = ½(R_desᵀR − RᵀR_des)^∨ (p. 2522), "the major departure from [15] where the angular errors were computed using the small angle assumption" | **No.** Fig. 4 and Fig. 6 show position error (m) and velocity only | **None stated** | "pitch angle of 60◦" (hoop); "roll and pitch angles of up to 40◦" (3 gaps, 4 s) |
| LLM10 | **sim only**, 4.34 kg model | **Exact**: b3c = −(−kx ex − kv ev − mge3 + mẍd)/‖·‖ (eq. 23) | SO(3): e_R = ½(R_cᵀR − RᵀR_c)^∨ (eq. 21); Ψ = ½tr[I − R_cᵀR] | **Yes** (sim): Fig. 4(a) and Fig. 6(a) "Attitude error function Ψ" | **None.** Designed for almost-global attitude, recovery from upside down | initial error "178◦"; 720° and 360° flips |
| F18 | real, 610 g 6-inch racing quad, OptiTrack | **Exact + drag**: a_des = a_fb + a_ref − a_rd + g z_W (31); z_B,des = a_des/‖a_des‖ (33) | not defined in the paper (attitude controller cited to [16]) | **No.** Table I: max(‖Ep‖), σ(‖Ep‖), Ea (RMS position), all in cm | **None stated** | DERIVED ≈42° on the circle (see below) |
| S22 | sim (Agilicious) + real 0.75 kg | **Exact**: T_d z_B,d = ξ̈_d − g − R f_a/m (14); x_C,d, y_B,d, R(q_d) (15–17). Tilt-prioritised attitude control | reduced-attitude q_e,red + yaw q_e,yaw (25 ff.) | **No.** "we use the root mean square error (RMSE) of position and heading as the precision metric" (§VI-B) | **None** on tilt. Per-rotor thrust (u_min, u_max) = (0, 8.5) N (Table II); crash = outside reference bbox ± b = 5 m | a_max up to 40 m/s² feasible (Table III) |
| P17 Crazyswarm | real CF2.0, Vicon, 49 vehicles | **Exact** (Mellinger [16] + integrals): F_des = Kp ep + Ki∫ep + Kv ev + mg + m p̈_des (5); "R_des is a function of F_des and ψ_des" | SO(3) e_o = ½(R_desᵀR − RᵀR_des)^∨ (§IX) | **No.** "Avg. Euclidean Tracking Error [cm]" (Fig. 4) | **None stated** | figure-8, "1.5 m/s maximum speed ... reaching a maximum roll angle of 20 deg" (§XI-B) |
| FW Mellinger (CF) | firmware | **Exact**: `z_axis_desired = vnormalize(target_thrust)` where target_thrust = m·acc_sp + kp e + kd ė + ki∫e, z part + g (`controller_mellinger.c:183-193`) | SO(3) eR "(no 1/2 as in the paper)" (`:250`) | n/a | **None on tilt.** Only i-term ranges (`i_range_xy = 2.0`) and moment clamp ±32000 (`:307-309`) | — |
| FW Lee (CF) | firmware | **Exact**: `zdes = vnormalize(F_d)` (`controller_lee.c:163`) | geometric | n/a | **None on tilt.** pos/vel error clamp `Kpos_P_limit = 100`, `Kpos_D_limit = 100` (`:57-59`) | — |
| FW Brescianini (CF) | firmware | **Exact**: `zI_des = vnormalize(accDes)` (`controller_brescianini.c:240`) | thrust-direction angle α = acos(·) | n/a | **None on tilt.** Collective limit `coll_max = 18` m/s² with thrust-reduction fairness 0.25 (`:71-75`) → DERIVED max tilt at a_z = 0: arccos(9.81/18) = 57.0° | — |
| FW PID (CF default) | firmware | **Linear, no map**: velocity PID output IS the angle in deg (kp 25 deg/(m/s)); NO acceleration feed-forward ([crazyflie_position_pid_firmware.md](crazyflie_position_pid_firmware.md)) | Euler-angle PID | n/a | **±20° per Euler axis** (`PID_VEL_ROLL/PITCH_MAX 20.0f`, `rpLimitOverhead = 1.10`) → DERIVED combined tilt with both saturated: arccos(cos²20°) = 28.0° | — |
| M19 | real CF2.0 + 2 larger, RL → motor thrusts | **None.** The policy has no attitude reference. Fig-8 is tracked by moving the goal | ē_θ = arccos R(3,3) (eq. 15), i.e. tilt from **upright**, not from a reference | **No for the fig-8** (mean position error only, §VI-B). ē_θ is reported for HOVER only (Tables III/IV) | **None stated** | fig-8: "up to 1.6 m/s, 5.4 m/s2 , 24 deg roll angle; 5.5 s long" |
| E24 | real CF2.1, RL → RPM | **None.** The policy is trained for position control. Tracking is "obtained by feeding into the policy an offset" (§VI) | — | **No.** Table III: RMSE e and e_xy (m) | **None stated** | T = 3.5 s: "up to 3 m s−1 and accelerations of up to 0.9 g" → DERIVED atan(0.9) = 42.0° if horizontal |
| K22 | sim + real 0.768 kg, RL (SRT/CTBR/LV) | **Reference full state.** "The reference information consists of ... the full rotation matrix of the reference" (§IV-A). The paper does not say how that rotation was generated | reward −(x − x_ref)ᵀQ(x − x_ref) includes attitude (eq. 5) | **No.** Tables V–VII: "Average positional tracking error in centimeter" | **None.** Termination only on crash "pz ≤ 0.0" | Table IV c_max 12.68–33.04 m/s² → DERIVED 39.3°–72.7° at a_z = 0 |
| H23 DATT | real CF2.1 (40 g, T/W "slightly under 2"), RL → CTBR | Policy: none. Baseline: **Exact**: z_fb = a_fb/‖a_fb‖ (6b) + tilt-prioritised attitude (6c) | ω_des = −K_R z_fb × z + ψ_fb z | **No.** Mean tracking error (m) | **None on tilt.** Bounded by T/W < 2 → DERIVED ≤ 60° at a_z = 0 | — |
| C25 SimpleFlight | real CF2.1, RL → CTBR | **None** (policy) | — | **No.** MED (xy) | **None on tilt.** DATT was retrained with "body rate: [−π, π]rad/s, acceleration: [0, 1.6g]" → DERIVED max tilt at a_z = 0: arccos(1/1.6) = 51.3° | fig-8 T = 3.5 s same shape as ours |
| SO23 | racing quad, RL → CTBR | **None.** The task is gate progress, with no reference trajectory | — | **No** (lap time, success %) | **None** | racing |
| L16 | real CF2.0, LQT (linearised about hover) | **Small-angle, ZERO reference**: "a small angle approach was taken meaning that the trajectory for angular velocities and angular positions was considered as zero throughout the whole trajectory" (§3.2.4) | linear LQT state error | **No.** RMS position (cm) | not found | slow (RMS 6.2 cm X) |

### DERIVED tilt numbers used in the table (formula: tilt = arccos(g / c) for a level-altitude turn, g = 9.81 m/s²)
- F18 circle "c = 13.24 m s−2" → 42.2°. Cross-check: a = v²/r = 4²/1.8 = 8.89 m/s², and atan(8.89/9.81) = 42.2°. F18
  lemniscate "c = 12.98 m s−2" → 40.9°. That one is approximate because the lemniscate has 1.3 m/s of z_B motion.
- K22 Table IV c_max: RandA 12.68 → 39.3°, RandB 13.54 → 43.6°, RandC 14.52 → 47.5°, RaceA 16.18 → 52.7°,
  RaceC 33.04 → 72.7°. These assume a_z = 0, which is not stated for those trajectories.
- S22 Table II: 4 × 8.5 N / (0.75 kg × 9.81) = T/W 4.62 → ≤ 77.5° at a_z = 0.
- M19 "5.4 m/s2" with "24 deg roll": the two printed numbers are not tied together by atan(5.4/9.81) = 28.8°. The
  5.4 m/s² probably includes an x component. The printed 24° is the one to cite.

## Q1 verdict: which attitude map

**Every model-based tracking controller in this set uses the EXACT thrust-vector map:** MK11, LLM10, F18, S22,
Crazyswarm P17, the CF firmware Mellinger, Lee and Brescianini controllers, and the DATT baseline. They do not use an
explicit atan2/asin Euler formula. They normalise the desired force or acceleration vector into z_B,des and build
R_des from it and the yaw. The resulting tilt is mathematically identical to pitch = atan2(a_x, g + a_z),
roll = asin(−a_y/‖a + g‖) at yaw 0. MK11 frames this explicitly as the point of the paper ("small angle
approximations cannot be justified for the roll and pitch", abstract), and its SO(3) e_R is "the major departure"
from the earlier small-angle version.

The small-angle / linear map appears only in near-hover designs. The stock Crazyflie PID makes the velocity-PID
output the angle directly (20° clamp, no acceleration feed-forward), and the LQT of L16 sets the attitude reference
to zero. Neither is used by the tracking literature as a reported attitude reference.

**Almost nobody reports an attitude-tracking error during trajectory tracking.**
- None of the hardware tracking papers here reports one (MK11, F18, S22, P17, M19, E24, K22, H23, C25, L16). They report position RMSE or mean error (S22 adds
  heading RMSE).
- The only attitude-error plots are LLM10 (simulation, Ψ against the computed R_c) and M19 (ē_θ = tilt from
  upright, hover only).
- Learned policies (M19, E24, C25, SO23) have no attitude reference at all. K22 penalises reference-attitude deviation
  in the reward but reports only position.

Implication for us (my inference, not a source claim):
- If CTRL-101 keeps attitude err/steady (G5) as a secondary column, define its reference with the exact map. That
  matches MK11, Crazyswarm and the firmware Mellinger.
- Label it as our own metric with no literature comparator.
- The headline comparison should be position RMSE.
- A linearised student-side law (D2) is defensible as an INPUT feature, because it is "the linearisation of the
  exact map". It should not be the scoring reference.

DERIVED, how big the linearisation error is on our figure-8 (using the design doc's peak |a| = 2.125·ω², ω = 2π/T):

| T (s) | peak |a| (m/s²) | exact atan(|a|/g) (°) | linear |a|/g (°) | linear − exact (°) |
|---|---|---|---|---|
| 15 | 0.37 | 2.18 | 2.18 | 0.00 |
| 5.5 | 2.77 | 15.79 | 16.20 | 0.41 |
| 3.5 | 6.85 | 34.92 | 40.00 | 5.08 |

The linear map over-tilts by about 5° at the T = 3.5 peak. It is negligible at T ≥ 5.5.

## Q2 verdict: tilt limit

**No source in this set imposes an explicit tilt-angle limit for tracking, except the stock Crazyflie PID position
controller.** That controller clamps each Euler axis at ±20°; with both axes saturated the combined tilt is 28.0°
(DERIVED).
- **Geometric controllers:** MK11, LLM10, F18, S22, Crazyswarm, and the firmware Mellinger and Lee are unconstrained
  in tilt. They are limited implicitly by thrust: S22 by per-rotor u_max; the firmware Brescianini by coll_max 18 m/s²
  (≈ 57° DERIVED); DATT by T/W < 2.
- **Learned policies:** M19, E24, K22, C25, DATT and SO23 have no tilt constraint. RAPTOR even trains from initial
  tilts up to 90°, per the existing [RAPTOR summary](eschmann2025_raptor_foundation_policy.md).
- **Crazyflie figure-8 reality:**

  | Source | Vehicle | Peak attitude reached |
  |---|---|---|
  | Crazyswarm | CF2.0 | 20° roll, 1.5 m/s fig-8 |
  | M19 | CF2.0 | 24° roll, 5.5 s fig-8 |
  | E24 | CF2.1 | 0.9 g → about 42° at T = 3.5 s (DERIVED) |

  The same T = 3.5 s Lissajous is our CTRL-101 fast case (34.9° nominal).
- **Hardware:** MK11 reached 40° on its 4 s run and 60° on the hoop run. F18 flew about 42°.
- **Not a tilt limit:** the firmware supervisor's tumble check (`supervisor.c:304-350`). It fires when body acc.z
  < `SUPERVISOR_TUMBLE_CHECK_ACCEPTED_TILT_ACCZ 0.5f` g for `..._TILT_TIME 1000` ms. The comment reads "60 degrees
  tilt (when stationary)". In a coordinated turn the body-z specific force is ≥ 1 g, so it does not trigger in
  tracking flight.
- **Bottom line:**
  - "Unconstrained in angle, bounded by thrust" is the norm.
  - 30° and 40° are not literature conventions.
  - A 40° clamp (D5) is more permissive than every Crazyflie fig-8 attitude actually reported (20°, 24°, and ~42°
    DERIVED). It is not binding on our nominal T = 3.5 peak (34.9°).
  - A 30° clamp would be stricter than the published geometric baselines, which have no clamp. The 20° PID clamp is
    the documented reason the stock PID is the worst classical row in E24 Table III: 0.88 m at T = 3.5 vs Mellinger
    0.36 m. That causal reading is mine, not E24's.

## Absent from every source checked (findings)
- No paper reports an attitude-tracking RMSE against a flatness-derived reference on real hardware during
  figure-8/lemniscate tracking.
- No paper states a "max tilt" parameter for its tracking controller, apart from the CF PID 20°.
- K22 does not say how its reference rotation matrices were generated. Its references include [25] = Faessler 2018,
  but the link is not stated in the text read.
- E24 does not state which implementation of PID / geometric [8] / nonlinear [36] / INDI [37] it ran. The citations
  are MK11, Brescianini 2013 and Smeur 2016. The paper text read here does not say "Crazyflie firmware".
- No tilt-limit or termination-angle value for E24 training was found in the main text ("tight box around the
  origin", no numbers).
- Molchanov's 24° roll is printed without the yaw convention or how it was measured.

## Caveats (regimes)
- MK11, F18, S22 and K22 are 0.6–0.8 kg+ vehicles (F18, K22, S22), or a Hummingbird (MK11). The CF-class rows are
  P17, M19, E24, H23, C25 and L16. Do not transfer the tilt magnitudes of the racing quads to the CF.
- LLM10 is simulation only. S22's headline tables are simulation (with real flights added).
- "Exact" in the firmware controllers includes the feedback terms inside the normalised vector. The reference tilt
  from a_ref alone (feed-forward) is the same map applied with zero error.
