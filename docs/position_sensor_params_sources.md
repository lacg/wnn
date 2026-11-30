# Position / velocity / altitude measurement noise + delay — sourced parameters (Crazyflie-class)

Compiled 30/11/2026 for the outer-loop sensor model (CF2.1 class, 100 Hz outer loop). Per-paper notes with verbatim
extraction and absent-lists are in `docs/papers/` (slugs below). PDFs are in `papers/`, which is gitignored.

**Legend.** Q = quoted from the source. D = my derivation (formula shown). I = inferred, no source; it is a placeholder for a sweep.
**Metric warning.** The sources measure different things: 3-D Euclidean error, RMSE, sample-to-sample jitter, and the EKF's assumed R.
None of them is "per-axis std of the onboard estimate about the truth", which is the exact quantity a sim noise model wants.
Treating an RMSE as a per-axis std is itself a D step. For an isotropic, zero-mean error, σ_axis = RMSE_3D/√3.

## Table

| Source system | Quantity | Value | Rate | Latency | Citation (+ where) | Regime |
|---|---|---|---|---|---|---|
| (a) Vicon mocap → Crazyradio → onboard EKF | raw mocap position error | "less than one millimeter" (Q) | Vicon tracker 100 Hz, broadcast "every 10 ms" (Q) | 8–23 ms software-estimated, actual = est. + 3 ms; **26 ms at 49 CFs**; 1 CF → 11 ms (D: 8 + 3) | Preiss 2017 §IV, §VIII, §XI-A, Fig. 3 — `preiss2017_crazyswarm.md` | real CF2.0, 33 g, Vicon ×24, EKF at 500 Hz |
| (a) same | single-vehicle latency (restated) | "approximately 11 ms" (Q) | Vicon at 200 Hz (Q) | 11 ms | Zhao 2022 (UTIL) §4.3.3–4.3.4 — `zhao2022_util_uwb_tdoa_dataset.md` | CF Bolt quad, Crazyswarm stack |
| (a) same | radio drops | at a 10 ms repeat: 51755× 0-run, 4111× 1-run, 4× 2-run, 1× 3-run, 0× ≥4 (Q) | — | — | Preiss 2017 Table I | 6 CFs, 10000 pkts |
| (a) same | hover TRACKING error vs update rate | 0.58 / 0.68 / 0.91 / 1.48 / 1.95 / 2.18 cm at 100 / 10 / 5 / 3.33 / 2.5 / 2 Hz (Q) | — | — | Preiss 2017 Table II | closed-loop control error, not estimate noise |
| (a) Qualisys (reference) | jitter (RMS of consecutive diffs) | 0.1 mm (Q) | 300 ± 0.1 Hz (Q) | "additional latency of unknown source" (Q) | Taffanel 2021 Table III, §IV-A | Miqus M3 |
| (a) firmware | EKF assumed ext-pos std (R) | `extPosStdDev = 0.01` m; `extQuatStdDev = 4.5e-3` (Q) | — | — | crazyflie-firmware `crtp_localization_service.c` — `bitcraze_firmware_estimator_noise_defaults.md` | tuning, not measured |
| (b) Lighthouse, onboard | 3-D Euclidean error vs mocap | mean/median "2 cm to 4 cm"; flight outliers "about 5 cm"; hand-moved up to 18 cm (Q §V). §VI says "about 1 cm in the average case" (Q; inconsistent with §V) | LH1 C.B. 30 ± 2.4 Hz, LH2 C.B. 34 ± 18 Hz, EKF "arbitrary" (Q, Table III); docs: V1 30 Hz, V2 ~50 Hz | **not reported** | Taffanel 2021 Table III, Fig. 6, §V–VI — `taffanel2021_lighthouse_positioning.md` | real CF, flight at 0.25–0.5 m/s |
| (b) Lighthouse, onboard | jitter of the EKF estimate | LH1 3.9 mm, LH2 0.7 mm (C.B.: 0.6 / 0.3 mm) (Q) | — | — | Taffanel 2021 Table III | stationary |
| (c) UWB LPS TDoA2 | 3-D RMSE, offline ESKF IMU+UWB | 0.094–0.123 m (const. 1–2), 0.189–0.335 m (const. 3), 0.168–0.919 m (cluttered const. 4) (Q) | not reported | not reported | Zhao 2022 Table 4 | **offline** ESKF, not the stock onboard EKF |
| (c) UWB LPS TDoA3 | same | 0.114–0.149 m (const. 1–2), 0.204–0.355 m (const. 3), 0.163–0.845 m (const. 4) (Q) | n.r. | n.r. | Zhao 2022 Table 4 | same |
| (c) UWB LPS (any) | vendor accuracy | "accuracy in the 10 cm range" (Q) | n.r. | n.r. | Bitcraze LPS docs page | vendor claim |
| (c) UWB TWR | altitude estimate spread | √V[ẑ] ≈ 5.2 cm (Q) | — | — | Greiff 2017 §6.5 — `greiff2017_crazyflie_modelling_control_thesis.md` | CF2.0 hover; covariance vs empirical unclear |
| (d) Flow deck v2 + stock EKF | vx RMSE vs OptiTrack | **0.075 ± 0.009 m/s** (Q) | estimates streamed at 30 Hz (a logging limit) | n.r. | Yu 2025 (TinySense) Table III — `yu2025_tinysense.md` | CF2.0, 1 m alt, 1 m/s pass, 3 trials |
| (d) Flow deck v2 + stock EKF | altitude z RMSE | **0.021 ± 0.001 m** (Q) | — | n.r. | Yu 2025 Table III | same |
| (d) Flow + laser (VL53L0x, v1 era) | altitude estimate spread, hover | √V[ẑ] ≈ 1.6 cm (Q); "constant offsets in the decimetre range due to the noise caused by the motors" (Q) | laser 100 Hz, flow 100 Hz (Q) | n.r. | Greiff 2017 §6.5 | CF2.0, 50 s flight |
| (d) Flow deck v2 + stock EKF | 3-D position RMSE, hover at 45 cm | mean **3.72 cm**, range 0.65–6.93 cm, 10 trials (Q) | — | n.r. | Brunacci 2026 Table 3 — `brunacci2026_fly_track_land_magnetic.md` | CF2.1 over a UGV pad |
| (d) Flow deck v2 + stock EKF | drift after a 0.6 m out-and-back | ">0.5 m error" geofence violated, 0/5 succeeded (Q) | — | — | Brunacci 2026 Table 3, §6.1 | same (texture not reported) |
| (d) Flow | xy drift character | "drift in a linear fashion if attempting to stand perfectly still" (Q); no rate given | — | — | Greiff 2017 §6.5 | — |
| (d) firmware | EKF assumed flow std / ToF std | flow 2.0 px fixed (Q); ToF `0.0025·(1+exp(k(h−2.5)))` m, k = ln(80)/1.5 → ≈ 2.5 mm at h ≤ 1 m (D) | flow loop 10 ms → ~100 Hz (D); ToF 25 ms → 40 Hz (D) | n.r. | firmware `flowdeck_v1v2.c`, `zranger2.c` | tuning, not measured |
| Barometer (TinySense, not the CF baro) | altitude RMSE | 0.136 ± 0.026 m; "negligible drift over a 60-second period" (Q) | 100 Hz | n.r. | Yu 2025 Table III | sub-gram avionics; a proxy only |

**Not found in any source read in this run:**
- vertical-velocity (vz) error for any system;
- velocity-estimate noise under mocap or Lighthouse;
- latency for Lighthouse, UWB or Flow deck;
- a flow-deck drift rate in m/s or % of distance;
- the stock onboard-EKF UWB error. Mueller, Hamer and D'Andrea (ICRA 2015) was not readable here: the mirror returned an empty page.
- Crazyflie barometer-only altitude noise.

## Recommended DEFAULTS (per axis, Gaussian, applied to the 100 Hz controller inputs)

### (1) "Lab mocap" (Vicon/OptiTrack → Crazyradio → onboard EKF)
- **Delay: 1 control step (10 ms).** D: Preiss's measured single-vehicle latency is 11 ms (8 ms est. + 3 ms; UTIL restates ≈ 11 ms). 11 ms / 10 ms = 1.1 steps, rounded to 1.
  Use 2 steps (26 ms is the 49-CF measurement → 2.6) as the stress setting.
- **Position x, y, z: σ = 1 mm white.** D/I: Vicon error is "<1 mm" (Preiss §IV); Qualisys jitter is 0.1 mm (Taffanel Tab. III).
  The onboard EKF adds jitter above the raw source: Lighthouse EKF 0.7–3.9 mm vs C.B. 0.3–0.6 mm. So 1 mm is a floor, and 4 mm is the stress value. The 1 cm firmware R (`extPosStdDev`) is a tuning assumption; do NOT use it as the truth noise.
- **Velocity vx, vy, vz: σ = 0.01 m/s.** **I (unsourced placeholder).** No paper reports the EKF velocity noise under mocap. It must be well below the Flow-deck 0.075 m/s. Sweep {0.005, 0.01, 0.03}.
- **Update rate 100 Hz**, so there is no sample-and-hold at our rate (Q: broadcast every 10 ms).
- Optional dropout: hold the last value for 1-step drops at ≈ 7 % per packet (D: 4111/(51755+4111+4+1) = 7.4 % of logged runs were single drops in Preiss Table I, 10 ms row). Runs of ≥ 4 drops were never seen.

### (2) "Self-contained onboard" (Flow deck v2 + stock EKF)
- **Altitude z: σ = 2 cm** (Q: TinySense RMSE 0.021 m; Greiff hover √V[ẑ] 1.6 cm). Optional constant bias drawn per episode: U(−0.1, 0.1) m. This is I, based on Greiff's "decimetre range" offsets.
- **Horizontal velocity vx, vy: σ = 0.075 m/s** (Q: TinySense vx RMSE; RMSE→σ assumes zero-mean, D). **vz: σ = 0.075 m/s** (I: no source, reuse the horizontal value).
- **Horizontal position x, y: a random walk = the integral of the injected velocity error, NOT independent white noise.** D: the flow estimate is dead reckoning (Greiff §6.5; Bitcraze blog).
  Sanity check: with white σ_v = 0.075 m/s at dt = 0.01 s, σ_x(t) = σ_v·√(dt·t) ≈ 2.4 cm at t = 10 s. This is the same order as Brunacci's 3.72 cm hover RMSE.
  Brunacci's >0.5 m error after a 1.2 m out-and-back implies a distance-proportional (scale-factor or yaw) term that white velocity noise cannot produce. Add a per-episode velocity scale error, ε ~ U(−s, s), and sweep s ∈ {0, 0.05, 0.10}. This is I: no source quantifies it.
- **Delay: 1 step (10 ms)** — **I.** No source measures flow-deck latency. The flow loop sleeps 10 ms (~100 Hz) and the ToF is 40 Hz (firmware, D). Hold z for 4 steps between ToF updates if modelling the rate.
