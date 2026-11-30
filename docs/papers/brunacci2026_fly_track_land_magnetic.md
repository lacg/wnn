# Brunacci 2026 — Fly, Track, Land: Infrastructure-less Magnetic Localization for Heterogeneous UAV–UGV Teaming

Brunacci, V., Plozza, D., De Angelis, A., Magno, M., Polonelli, T. arXiv:2603.08926 — https://arxiv.org/abs/2603.08926
Local PDF: `papers/brunacci2026_fly_track_land_magnetic.pdf`.

**Relevance.** This is a measured 3-D RMSE of the stock Crazyflie 2.1 **Flow deck v2 + onboard EKF position estimate vs Vicon**
("pBest is the onboard position estimate and pBGT is the ground truth", eq 8). It also gives a qualitative drift failure after a 0.6 m excursion.
**Regime:** a real Crazyflie 2.1 hovering at 45 cm over a UGV docking pad, then landing. Short flights. The pad and UGV may degrade flow texture; the paper does not say.

## Verbatim extraction — Table 3 (S1, static UGV; "Values represent RMSE in centimeter")
- Hovering, Flow column, tests 1–10: 4.56, 4.55, 2.56, 5.36, 5.46, 3.24, 1.28, 2.58, 6.93, 0.65; **Mean 3.72**; SC 100%.
- in-out (takeoff, fly 0.6 m ahead, fly back, land), Flow: tests 1–5 "FAIL", **SC 0%**. Text: "the Flow-only baseline repeatedly violates
  the safety geofence (>0.5 m error) before a landing can be attempted".
- Failure rule: "the instantaneous position error exceeds 0.5 m".
- Table 2 "Firmware rate 30 Hz" (this is the magnetic pipeline, not the flow sensor). The magnetic inversion runs at 20 Hz.

## Absent
Drift rate per second or per metre; per-axis split for Flow; velocity error; latency; flow-sensor rate; and why 0.6 m out-and-back
exceeds 0.5 m (no texture or height analysis).
