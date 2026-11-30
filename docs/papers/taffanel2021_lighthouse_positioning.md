# Taffanel 2021 — Lighthouse Positioning System: Dataset, Accuracy, and Precision for UAV Research

Taffanel, A., Rousselot, B., Danielsson, J., McGuire, K., Richardsson, K., Eliasson, M., Antonsson, T., Hönig, W. (2021).
*Lighthouse Positioning System: Dataset, Accuracy, and Precision for UAV Research.* ICRA 2021 workshop
"Robot Swarms in the Real World". arXiv:2104.11523 — https://arxiv.org/abs/2104.11523
Local PDF: `papers/taffanel2021_lighthouse_positioning.pdf` (read via pdftotext, 30/11/2026).

**Relevance.** This is the primary measured source for the Crazyflie Lighthouse (LH1/LH2) position
estimate when it is computed ONBOARD (crossing beam or the onboard EKF), against Qualisys mocap.
**Regime:** a real Crazyflie 2.x with the Lighthouse deck. Ground truth is Qualisys Miqus M3 at 300 Hz.
The scenarios are stationary, hand-moved on a rod, and flight at 0.25 or 0.5 m/s. The numbers are position only:
the paper reports no velocity and no latency.

## Verbatim extraction

TABLE III "PRECISION/JITTER AND SAMPLE FREQUENCY" (stationary setting):

| | LH1 C.B. | LH1 EKF | LH2 C.B. | LH2 EKF | MoCap |
|---|---|---|---|---|---|
| Freq. [Hz] | 30 ± 2.4 | N.A. | 34 ± 18 | N.A. | 300 ± 0.1 |
| Jitter [mm] | 0.6 | 3.9 | 0.3 | 0.7 | 0.1 |

- Jitter definition (eq 15): the RMS of the difference between CONSECUTIVE position samples, `P = sqrt(1/|D| Σ ||p_i − p_{i+1}||²)`.
  This is a sample-to-sample metric, not the std about the truth.
- "For the EKF estimation, the sample frequency is arbitrary and data from LH is considered in the filter as soon as it is observed."
- "the precision is worse when using the EKF compared to the crossing beam ... This indicates that the jitter induced by the IMU
  measurements or by the process noise is higher than the jitter induced by the LH."
- Accuracy (Fig. 6, §V): "The mean and median Euclidean error is in all cases in the low centimeter (2 cm to 4 cm) range.
  ... during flight they are in the worst case about 5 cm. Larger outliers ... for the external motion case (up to 18 cm)
  with the crossing beam state estimator."
- Conclusion (§VI): "accuracy ... is about 1 cm in the average case with outliers up to 5 cm during flight".
  **Internal inconsistency:** §V says 2–4 cm and §VI says about 1 cm. Quote both; Fig. 6's y-axis runs 0–0.175 m.
- Flight scenario: "randomly sampled position setpoints with two desired velocities (0.25 m/s and 0.5 m/s)".
- Onboard logging: gyro and accelerometer at 100 Hz; LH angles and estimated position as event streams.
- Mocap latency note (§IV-A): "the motion capture system has some additional latency of unknown source". The authors searched
  offsets of ±100 ms for the alignment. No value is reported.

Bitcraze docs (system/positioning/lighthouse page, fetched 30/11/2026) add: V1 "30Hz" with 2 base stations; V2 "about 50Hz";
absolute accuracy "better than 10 cm" and relative precision "better than 1 mm" in a 5x5 m space.

## Absent
End-to-end latency (sensor to estimate); velocity-estimate noise; altitude broken out from 3-D error;
per-axis std about the truth; EKF tuning values; any error-vs-speed relationship beyond two speeds.
