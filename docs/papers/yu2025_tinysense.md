# Yu 2025 — TinySense: A Lighter Weight and More Power-efficient Avionics System for Flying Insect-scale Robots

Yu, Z., Tran, J., Li, C., Weber, A., Talwekar, Y. P., Fuller, S. arXiv:2501.03416 (v3 read) — https://arxiv.org/abs/2501.03416
Local PDF: `papers/yu2025_tinysense.pdf`.

**Relevance.** This is the only source found that gives a measured RMSE of the STOCK Crazyflie Flow deck v2 + onboard EKF estimate vs mocap
for velocity and altitude, the states an outer loop consumes.
**Regime:** a real Crazyflie 2.0 with Flow deck v2 (optic flow + laser rangefinder), stock EKF, indoors and wind-free. Ground truth is OptiTrack
Flex 13 ×12 at 120 Hz ("spatial accuracy ± 0.20 mm"), and mocap velocity is by numerical differentiation. The Crazyflie estimates were streamed
"over Bluetooth at its maximum rate of 30 Hz". The manoeuvre is a rise to 1 m, 1 m forward at 1 m/s, and descent; there were 3 trials.

## Verbatim extraction — TABLE III "Root Mean Squared Error (RMSE) of estimates relative to mocap system"

| | velocity vx (m/s) | pitch angle θ (deg) | altitude z (m) |
|---|---|---|---|
| Crazyflie | 0.075 ± 0.009 | 1.619 ± 0.267 | 0.021 ± 0.001 |
| TinySense | 0.186 ± 0.015 | 1.573 ± 0.166 | 0.136 ± 0.026 |

- TinySense altitude comes from a pressure sensor (barometer): "The pressure sensor showed negligible drift over a 60-second period".
  A pressure increase when the propellers spin up shows as an altitude drop, so altitude was ignored for the first 1.8 s after liftoff.

## Absent
Horizontal POSITION error or drift of the flow estimate; vy and vz error; latency; the meaning of ± (std vs SE across 3 trials is unstated);
any Crazyflie barometer-only altitude number.
