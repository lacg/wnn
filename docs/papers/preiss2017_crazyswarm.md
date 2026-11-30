# Preiss 2017 — Crazyswarm: A Large Nano-Quadcopter Swarm

Preiss, J. A., Hönig, W., Sukhatme, G. S., Ayanian, N. (2017). *Crazyswarm: A Large Nano-Quadcopter Swarm.*
ICRA 2017, DOI 10.1109/ICRA.2017.7989376. The preprint was read from whoenig.github.io/publications/2017_ICRA_Preiss_Hoenig.pdf.
Local PDF: `papers/preiss2017_crazyswarm.pdf`.

**Relevance.** This is the primary source for MEASURED end-to-end latency of the mocap→radio→Crazyflie pipeline. It also gives
the radio packet-loss statistics and the hover-error vs position-update-rate curve.
**Regime:** a real Crazyflie 2.0 (33 g with the marker deck) and a Vicon Vantage system with 24 cameras. Poses are broadcast over
Crazyradio PA and fused with the IMU in an onboard error-state EKF at 500 Hz. The position controller also runs at 500 Hz.

## Verbatim extraction
- Fig. 2: Object Tracker (ICP) at "(100 Hz)"; onboard Controller at "(500 Hz)". "Planning, state estimation, and control run onboard each vehicle at 500 Hz."
- §VI: the "filter is driven by IMU measurements at 500 Hz and estimates the states (p, v, q)". It runs an error-state EKF, and "The motion-capture system directly measures p and q".
- §VIII: "external pose estimates are send at a high fixed rate every 10 ms". Positions are sent as "24-bit fixed-point numbers" and the quaternion is compressed to 32 bits.
- §XI-A Latency: "Estimated total latency ranges from 8 ms to 23 ms. ... the actual latency is a fixed 3 ms longer than the estimated numbers,
  resulting in an actual latency of 26 ms for the full 49-vehicle swarm." The motion-capture system accounts for "up to 14 ms for the 49-robot case".
  Fig. 3 caption: "Software-estimated latency ... The actual latency is 3 ms higher in all cases."
  Method: a sudden yaw change; the delay is measured between the onboard IMU response and the external measurement change, read via JTAG.
  The UTIL paper (Zhao 2022, §4.3.3) reads this as "the reported latency for a single vehicle is approximately 11 ms".
- TABLE I "CONSECUTIVE PACKETS DROPPED" (10000 packets to 6 CFs; "Delay" = repeat interval of a repeated command, NOT a latency). Columns are the number of consecutive drops (0, 1, 2, 3, 4, 5+):
  delay 3 ms: 54458 / 2 / 280 / 1174 / 0 / 0; delay 10 ms: 51755 / 4111 / 4 / 1 / 0 / 0.
- §XI-B: figure-8, "0.76 m/s average speed and 1.5 m/s maximum speed". The tracking error "is below 2 cm per quadcopter even when the whole swarm is flying".
- TABLE II "HOVER POSITION ERROR AS A FUNCTION OF POSITION UPDATE RATE":

| Position Rate [Hz] | 100 | 10 | 5 | 3.33 | 2.5 | 2 |
|---|---|---|---|---|---|---|
| Avg. Tracking Error [cm] | 0.58 | 0.68 | 0.91 | 1.48 | 1.95 | 2.18 |

- §IV: Vicon "typical position errors are less than one millimeter".

**Derivation (mine):** 1 vehicle → 8 ms estimated + 3 ms = 11 ms measured. At 100 Hz control this is ≈ 1.1 control steps.

## Absent
Noise std of the onboard EKF position or velocity estimate (only TRACKING error vs reference is reported); per-axis split;
EKF tuning values (the paper defers to GitHub).
