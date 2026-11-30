# Bitcraze crazyflie-firmware — estimator measurement-noise DEFAULTS (Flow deck, ToF, external pose)

Source: github.com/bitcraze/crazyflie-firmware, master at commit 654832287780a9cd572f4585e126c83653ca4017 (fetched 30/11/2026).
Files: `src/deck/drivers/src/flowdeck_v1v2.c`, `src/deck/drivers/src/zranger2.c`, `src/modules/src/crtp_localization_service.c`,
`src/modules/src/kalman_core/mm_flow.c`, `mm_tof.c`.

**Relevance / caveat.** These are the EKF's ASSUMED measurement std (R matrix) and the driver rates. They are **tuning constants, not measured
estimate noise**. They tell us the rates and noise structure the real estimator uses.

## Verbatim
- flowdeck_v1v2.c: `static float flowStdFixed = 2.0f;` (param doc: "Set standard deviation flow measurement (default: 2.0f)"), in pixels.
  The adaptive option is off by default (`useAdaptiveStd = false`), with fit `stdFlow=0.0007984f *shutter_f + 0.4335f`.
  The task loop is `vTaskDelay(10);` and then `pmw3901ReadMotion`.
- zranger2.c (VL53L1x, Flow deck v2): `VL53L1_SetMeasurementTimingBudgetMicroSeconds(&dev, 25000);` and the loop is `vTaskDelayUntil(&lastWakeTime, M2T(25));`.
  Noise model: `expPointA = 2.5f; expStdA = 0.0025f; // STD at elevation expPointA [m]`, `expPointB = 4.0f; expStdB = 0.2f;`,
  `stdDev = expStdA * (1.0f + expf( expCoeff * (distance - expPointA)))`, `expCoeff = logf(expStdB / expStdA) / (expPointB - expPointA)`.
  Outliers: "outliers typically occur as >8 [m] measurements".
- crtp_localization_service.c (mocap / external position over radio): `static float extPosStdDev = 0.01;` and `static float extQuatStdDev = 4.5e-3;`.

## Derivations (mine)
- Flow loop ≈ 100 Hz: 10 ticks, and `src/config/FreeRTOSConfig.h` has `#define configTICK_RATE_HZ_RAW  1000` (verified at the same commit), so 10 ms. This is a sleep, not a period, so the true rate is slightly below 100 Hz.
- ToF: 25 ms → 40 Hz.
- ToF assumed std: at h = 0.5 m, coeff = ln(80)/1.5 = 2.921 /m, so std = 0.0025·(1+e^{−5.84}) ≈ 0.0025 m. At h = 1.0 m it is ≈ 0.00253 m.
  At h = 3.0 m it is 0.0025·(1+e^{1.46}) ≈ 0.0132 m.

## Absent
Measured estimate noise; latency; Lighthouse/UWB R values (not opened).
