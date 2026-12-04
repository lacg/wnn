# Huang et al. 2023 — DATT: Deep Adaptive Trajectory Tracking for Quadrotor Control

Kevin Huang, Rwik Rana, Alexander Spitzer, Guanya Shi, Byron Boots. CoRL 2023. arXiv:2310.09053.
PDF: `papers/huang2023_datt.pdf`.

**Relevance.** This is a Crazyflie 2.1 learned controller (RL, PPO) whose primary task is 3-D/xy trajectory tracking of
RANDOM references: smooth degree-5 polynomials and "infeasible" zigzags through random waypoints. Its zigzag is
the closest Crazyflie-scale "waypoint" generator. Regime: real CF2.1 with 20 mm motors, offboard controller at 50 Hz,
mocap. Compared against nonlinear tracking, L1, MPC and L1-MPC.

## Verbatim extraction
- Task/metric (Sec. 2.1): "3-D trajectory tracking problem with the desired trajectory pd1 ... pdT , with average
  tracking error as the performance metric: 1/T Σ ∥pt − pdt∥. We do not have any assumptions on the desired
  trajectory pd. In particular, pd is not necessarily differentiable or smooth."
- Yaw: "For simplicity, we assume the desired yaw for all trajectories is zero."
- Training refs: "xy-planar smooth and infeasible reference trajectories ... The average speed of the infeasible
  trajectories is approximately 2 m/s." Simulator "effectively runs at 50 Hz, with dt = 0.02".
- App. C.1: polynomials "start at x = 0 and y = 0, and return to the origin after 10 s, corresponding to our episode length."
- App. C.2 zigzag: "randomly selecting time intervals between 0.5 and 1.5 seconds, randomly generating waypoints after
  each time interval, and linearly connecting each waypoint. The waypoints can vary from −1 m to 1 m in both the x and y directions."
- Eval protocol (4.4): "Each controller is run 2 times on the same bank of 10 random zigzag trajectories and 10 random polynomials."
- Disturbances: force perturbation "[−3.5 m/s2 , 3.5 m/s2 ]" + Brownian random walk Σ = 0.01I (training). Real: fans + cardboard plate.

Table 1 (tracking error [m], no disturbance): Nonlinear 0.098±0.012 / crash; L1 0.091±0.009 / crash;
MPC 0.104±0.009 / 0.183±0.027; L1-MPC 0.088±0.010 / 0.181±0.031; DATT (d̂=0) 0.054±0.013 / 0.089±0.026;
DATT 0.049±0.017 / 0.083±0.023 (smooth / infeasible). Inference ms: 0.21, 0.93, 12.62, 13.10, 2.41, 3.17.
"crash indicates a crash for all ten trajectory seeds."

Table 2 (with plate / plate+wind): DATT smooth 0.063±0.052 / 0.095±0.053, infeasible 0.122±0.041 / 0.161±0.056;
L1-MPC 0.121±0.010 / 0.181±0.04 / 0.216±0.028 / 0.243±0.026; L1 adaptive 0.163±0.013 / 0.184±0.020 / crash / crash.

## Absent
- No figure-eight / circle / lemniscate benchmark in the tables (polygons/stars only shown qualitatively in Fig. 1).
- No goal-reaching task, no acceptance radius, no dwell, no time-to-target.
- No RMSE (mean error only), no max error. Crash is reported only as all-or-nothing per method.

## Policy selection & result counting (04/12/2026)
Read in this run from the local PDF.
- **Checkpoint.** §4.1: "We train the policy using PPO for a total of 20M steps." Fixed budget; last/best not stated.
  Appendix A Table 3 ablations "after 15M training steps".
- **Seeds.** Main policy: not stated. Appendix A: "5 runs were attempted for each ablation" (Table 3 mean ± sd).
- **Failure.** "crash" in Table 1 "indicates a crash for all ten trajectory seeds"; Table 3 "Failed indicates the drone
  diverges from the reference trajectory". Training termination: not stated (episodes "500 steps, corresponding to 10
  seconds", §4.1). No attitude limit.
- **Tracking metric.** §2.1: average tracking error (1/T)Σ‖p_t − p_t^d‖ (3-D). §4.4: "Each controller is run 2 times on
  the same bank of 10 random zigzag trajectories and 10 random polynomials." Handling of partially crashed sets: not
  stated (only all-crash = "crash").
- **Reward attitude term.** Eq. (3b): r = ‖p_t − p_t^d‖ + 0.5‖ψ_t‖ + 0.1‖v_t‖ (as printed, a cost) — yaw term only, no
  tilt term.
