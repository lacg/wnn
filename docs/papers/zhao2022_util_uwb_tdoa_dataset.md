# Zhao 2022/2024 — UTIL: An Ultra-wideband Time-difference-of-arrival Indoor Localization Dataset

Zhao, W., Goudar, A., Qiao, X., Schoellig, A. P. *UTIL: An Ultra-wideband Time-difference-of-arrival Indoor Localization Dataset.*
arXiv:2203.14471 (the version read is the IJRR-formatted one, published as IJRR 2024, DOI 10.1177/02783649241230640).
Dataset: https://utiasdsl.github.io/util-uwb-dataset/. Local PDF: `papers/zhao2022_util_uwb_tdoa_dataset.pdf`.

**Relevance.** This is a primary measured source for UWB (Bitcraze Loco Positioning, TDoA2 and TDoA3) position-estimate error on a
Crazyflie-class vehicle against Vicon. It also restates the Crazyswarm latency.
**Regime:** a custom quad on a Crazyflie Bolt with the LPS UWB tag and the Flow deck. Ground truth is Vicon at 200 Hz.
**The Table 4 numbers come from an OFFLINE ESKF / batch estimator fed IMU + UWB TDOA (with chi-square outlier rejection).
They are NOT the stock onboard Crazyflie EKF output.** The value is 3-D position RMSE.

## Verbatim extraction
- §4.3.3: "the reported latency for a single vehicle is approximately 11 ms" (citing Preiss 2017 §XI-A for the mocap relay).
- §4.3.4: "We operated the motion capture system at a fixed sample frequency of 200 Hz and sent the measured quadrotor pose to the onboard error-state ..." (the sentence continues past the page break).
- Table 4 "Root-mean-square errors (RMSEs) in meters ... using IMU and UWB TDOA measurements", ESKF / Batch (selected rows; m = manual flight):

| Const. / seq | TDOA2 ESKF | TDOA2 Batch | TDOA3 ESKF | TDOA3 Batch |
|---|---|---|---|---|
| 1 / 1 | 0.108 | 0.097 | 0.144 | 0.099 |
| 1 / 2 | 0.122 | 0.107 | 0.144 | 0.104 |
| 1 / 6 | 0.123 | 0.107 | 0.135 | 0.103 |
| 2 / 1 | 0.103 | 0.098 | 0.114 | 0.082 |
| 2 / 4 | 0.094 | 0.081 | 0.121 | 0.074 |
| 3 / 1 | 0.245 | 0.127 | 0.232 | 0.144 |
| 3 / 6 | 0.193 | 0.085 | 0.211 | 0.099 |
| 4 / 1.1 (static obstacles) | 0.201 | 0.176 | 0.207 | 0.146 |
| 4 / 3.1 | 0.919 | 0.788 | 0.742 | 0.563 |
| 4 / 6.3 (dynamic obstacle) | 0.517 | 0.451 | 0.578 | 0.487 |

  Full ranges: Const. 1–2 ESKF TDOA2 0.094–0.123 m, TDOA3 0.114–0.149 m; Const. 3 ESKF 0.189–0.355 m; Const. 4 ESKF 0.168–0.919 m.
- Text: "approximate positioning error of 10 cm in obstacle-free environments (constellations #1, #2, and #3)". In constellation #4
  the performance "deteriorates greatly, primarily due to obstacle-induced measurement errors."

Bitcraze LPS docs (fetched 30/11/2026): the system "has an accuracy in the 10 cm range". TWR is the "most accurate mode";
TDoA2's accuracy is comparable to TWR inside the anchor space. Rates are not stated on that page, and the TDoA3 protocol page gives no rate either.

## Absent
UWB update rate in Hz (not in the text I read); end-to-end UWB latency; velocity-estimate error; per-axis (z vs xy) split;
the STOCK onboard Crazyflie EKF error (Mueller et al. 2015 ICRA was not readable in this run: the scispace mirror returned nothing).
