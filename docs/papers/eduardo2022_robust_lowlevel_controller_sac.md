# Eduardo & Caarls 2022 — Designing a Robust Low-Level Agnostic Controller for a Quadrotor with Actor-Critic RL

Guilherme Siqueira Eduardo, Wouter Caarls (PUC-Rio). arXiv:2210.02964v1 (6 Oct 2022).
PDF: `papers/eduardo2022_robust_lowlevel_controller_sac.pdf`.

**Relevance.** This is the only paper in the 01/12/2026 sweep that defines a WAYPOINT protocol with an explicit
acceptance radius plus a stability condition, and scores it with settling time, success %, and course-completion
time. Regime: SIMULATION ONLY. Generic quadrotor with randomized propeller diameter, arm length, hub size and mass.
No aerodynamics. SAC policy outputs rotor angular velocities. Test adds sensor noise and motor command delay.
Baselines: cascade (learned outer + PID) and pose PID with optimized gains.

## Verbatim extraction
- Training (4.1): "The task for the quadrotor during training is to navigate towards the origin, starting from a
  random point." Sec. 4.2: "RL controllers are trained using starting points 1 meter apart at most from the waypoint target".
- Evaluation course: "two waypoints in an enclosed 3D space, one near the bottom ... and another near the top ...
  Upon reaching this target, the vehicle "picks up" a simulated payload ... Finally ... returns empty to the bottom
  waypoint." Payload = "+30% of its current mass" and "+10 centimeters" hub radius.
- Acceptance: "The quadrotor is considered to have reached a waypoint when it is at most 0.15 m from its destination
  ... For the quadrotor to be considered stable, the root mean squared errors of its angular positions and rates must
  be below a threshold ... 0.15, where angular positions are measured in radians and angular rates ... in rad/s."
- Long legs: "if the vector that points from the quadrotor towards the target waypoint is grater than 1 meter, it is
  clipped to this maximum length".

Table 6 (waypoint guidance task, mean (SD), 100 successful samples; % = success rate):

| Controller | Settling time (s) | Longitudinal pos. err (m) | Vertical pos. err (m) |
|---|---|---|---|
| Fully learned (100%) | 6.21 (4.38) | 0.022 (0.011) | 0.016 (0.008) |
| Cascade (93.5%) | 11.35 (2.23) | 0.057 (0.036) | 0.040 (0.026) |
| Pose PID (95.2%) | 11.05 (0.99) | 0.039 (0.025) | 0.027 (0.017) |

Table 7 (course completion time, s, 95% CI): Fully learned (65.8%) 9.470 ± 1.713; Cascade (41.3%) 13.364 ± 4.370;
Pose PID (49.0%) 25.319 ± 1.250.

## Absent
- No real hardware. No Crazyflie-specific parameters in the eval.
- No dwell/hold time (acceptance = distance plus attitude-RMSE stability). No targets-per-minute metric.
- No trajectory-tracking (time-parameterized) task for the learned controller. Only the pose PID follows a generated trajectory.
