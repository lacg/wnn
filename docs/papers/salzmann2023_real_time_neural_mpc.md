# Salzmann et al. 2023 — Real-time Neural MPC (RTN-MPC)

Tim Salzmann, Elia Kaufmann, Jon Arrizabalaga, Marco Pavone, Davide Scaramuzza, Markus Ryll. IEEE RA-L (accepted
Jan 2023). arXiv:2203.07747. PDF: `papers/salzmann2023_real_time_neural_mpc.pdf`.

**Relevance.** This is the reference "neural-network dynamics inside MPC" paper. Its benchmark is fixed Circle +
Lemniscate trajectory tracking, scored by mean Euclidean distance. Regime: agile larger quadrotor (Jetson Xavier NX
on board, low-level PID tracks body rates), speeds up to 18.1 m/s in sim and 14 m/s real. NOT Crazyflie scale.

## Verbatim extraction
- "During evaluation we track two fixed evaluation trajectories, Circle and Lemniscate, and measure the performance
  based on the reference position tracking error. As such, we report the (Mean) Euclidean Distance between the
  reference trajectory and the tracked trajectory as error." "Result statistics are reported over 5 runs per experiment."
- Sim table header: Circle vavg 2/4.5/7/9.5/12 m/s ↔ vmax 2.1/4.8/7.5/10.2/12.8 m/s; Lemniscate vavg 2/4.5/7/9.5/12 ↔
  vmax 2.9/5.9/10.5/14.0/18.1 m/s.
- Real table (error [mm]; Circle vmax 10 m/s, Lemniscate 14 m/s): Nominal 321 / 359; GP-20 66±4 / 260±11;
  N-3-32-Naive crash / crash; N-3-32-Ours 59±6 / 117±9.

## Absent
- No waypoint/goal task, no RMSE (mean distance only), no success-rate column (crash shown inline). Shape sizes not
  stated in the extracted text.
