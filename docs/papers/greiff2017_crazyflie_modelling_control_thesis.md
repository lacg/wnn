# Greiff 2017 — Modelling and Control of the Crazyflie Quadrotor for Aggressive and Autonomous Flight by Optical Flow Driven State Estimation

Greiff, M. (2017). Master's thesis, Lund University (Dept. Automatic Control, TFRT-6026).
Local PDF: `papers/greiff2017_crazyflie_modelling_control_thesis.pdf` (already in the store; only §6.5 was re-read 30/11/2026).

**Relevance.** This is the early primary description of the Crazyflie flow+laser EKF measurement model, with one real-flight readout.
**Regime:** a real Crazyflie 2.0 with a prototype board (PMW3901-class flow + **VL53L0x**, i.e. the Flow deck v1 era, not v2's VL53L1x).
It was flown for 50 s; the scalar-update EKF in the Bitcraze firmware lineage was used.

## Verbatim extraction (§6.5 "Optical flow and laser positioning")
- Laser driver: "long ranging mode of the laser ranging sensor at a rate of 100 Hz with outlier rejection"; "only measurements 0 < h < 2 [m] were considered feasible".
- Flow driver step (i): "the accumulated pixel counts at 100 [Hz]".
- Laser noise model: "σh = 0.003 [m] and αh ≈ 3 ... such that the maximum uncertainty at poor lighting, bad reflectance and high altitude becomes 10σh".
- Flow noise: "σ²∆x = σ²∆y ≈ 0.3 [pixels/s] and α∆n ≈ 5/3" (as printed).
- Real-time study: "the standard deviation of the elevation estimate is typically √V[ẑ] ≈ 5.2 [cm] in the UWB case and √V[ẑ] ≈ 1.6 [cm]
  while hovering using the laser and optical flow sensor." It also says both "yield constant offsets in the decimetre range due to the noise caused by the motors".
- xy drift: "in the optical flow, the estimates exhibit a linear drifting behaviour on account of being unobservable ... and drift in a linear
  fashion if attempting to stand perfectly still." **No drift rate is quantified.**
- Yaw: "a constant offset of 10° during a 10 [m] flight in the xy-plane results in positional errors up to 1.6[m]".

## Absent
Ground-truth comparison for flow xy (no mocap error table in §6.5); drift rate in m/s or %/distance; velocity-estimate error; latency.
It is unclear whether √V[ẑ] is the filter's covariance or the empirical spread; the text reads as "standard deviation of the elevation estimate".
