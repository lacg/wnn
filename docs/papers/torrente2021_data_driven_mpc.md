# Torrente, Kaufmann, Föhn, Scaramuzza 2021 — Data-Driven MPC for Quadrotors (GP-MPC)

IEEE RA-L (accepted Feb 2021). arXiv:2102.05773. PDF: `papers/torrente2021_data_driven_mpc.pdf`.

**Relevance.** This is the reference "data-driven / learned-model MPC" paper. Its benchmark is TRAJECTORY TRACKING of 3
references (Random polynomial, Circle, Lemniscate), scored by position RMSE as a function of peak speed. Regime:
custom 0.8 kg quadrotor, thrust-to-weight 5:1; simplified sim, Gazebo, and real flight. Large-drone and high-speed
(up to ~14–18 m/s): NOT Crazyflie scale.

## Verbatim extraction
- "the quadrotor executes three different trajectories (Random, Circle, Lemniscate) ... The lemniscate trajectory
  lies in the horizontal plane" (closed-form equation garbled in text extraction. The Fig. 3 axes show the lemniscate
  spanning roughly x −10…0 m, y −2…2 m and the circle roughly ±4 m — READ FROM PLOT, uncertain).
- Fig. 3 caption: "Left: single-loop randomly-generated polynomial trajectory with motion along all axes ... Both
  [circle, lemniscate] have zero translation along the z axis, tracking starts at 0 velocity, ramps up until reaching
  a peak, and ramps down back to hover."
- "We use a custom quadrotor that weighs 0.8kg and has a thrust-to-weight ratio of 5:1."
- Table I (sim, closed-loop RMSE [mm] vs vpeak [m/s]; Ideal / Nominal / RDRv / GP-MPC): Circle 4: 0.1/114.1/18.1/16.1;
  8: 0.4/241.2/56.9/25.4; 12: 1.2/338.3/93.0/28.4. Lemniscate 4: 0.3/104.0/15.5/16.3; 8: 1.5/157.7/32.3/20.3;
  12: 4.2/212.4/60.6/24.4. Abstract: "up to 70% reduction in trajectory tracking error at high speeds", "speeds of up to 14m/s and accelerations beyond 4g".

## Absent
- No waypoint or goal-reaching task. No success/crash-rate metric. No Crazyflie-scale run. Yaw reference not stated.
