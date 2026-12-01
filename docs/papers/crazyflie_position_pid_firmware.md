# Bitcraze crazyflie-firmware: the stock PID POSITION controller (position → velocity → attitude)

**Source.** github.com/bitcraze/crazyflie-firmware, master at commit
[`654832287780a9cd572f4585e126c83653ca4017`](https://github.com/bitcraze/crazyflie-firmware/tree/654832287780a9cd572f4585e126c83653ca4017)
(30/11/2026, `git describe` = `2026.08-106-g65483228`). This is the same commit as
[bitcraze_firmware_estimator_noise_defaults.md](bitcraze_firmware_estimator_noise_defaults.md). Fetched and read 01/12/2026.
None of the files below changed between release tag `2026.08` and this commit (`git log 2026.08..HEAD` on these paths shows only an
unrelated Flapper-defaults commit). So **tag 2026.08 is equivalent for this controller**.
- `position_controller_pid.c`: last touched at 42f1a94b.
- `platform_defaults_cf21bl.h`: last touched at 77d5abbd (29/10/2025).

Local snapshot (gitignored): `papers/bitcraze_fw_654832287780/` has 13 files, named by path with `/`→`_`.

**Matching the existing port.** `pid_firmware.rs` / `pid_firmware.py` and `docs/disturbance_param_sources.md` S8 cite
`crazyflie-firmware@master` with `platform_defaults_cf21bl.h` (CF2.1 Brushless, `CF_MASS 0.0393f`, `THRUST_MAX 0.2f`). They have no
pinned commit. At this commit, cf21bl has the same attitude/rate gains as S8 (`PID_PITCH_KP 6.0`, `KI 3.0`, `PID_YAW_KD 0.35`, ...).
This record therefore uses **cf21bl** and gives brushed cf2 values only where they differ.

**Relevance.** This is CTRL-101 D10 (`docs/ctrl101_trajectory_tracking_design.md` §4): the PID rival on figure-8 tracking must be
the firmware's own outer loop, not our derived outer loop. **Regime:** real-vehicle firmware. Its inputs are the EKF state estimate
(position in m, velocity in m/s in the WORLD frame, attitude in degrees with legacy pitch sign) and a commander setpoint. Its
outputs are attitude setpoints (deg) and thrust (uint16 counts) for the attitude/rate cascade we already ported.

## 1. Selection: PID is the default controller for cf21bl

- `configs/cf21bl_defconfig` contains only `CONFIG_PLATFORM_CF21BL=y`, `CONFIG_MOTORS_REQUIRE_ARMING=y` and
  `CONFIG_MOTORS_ESC_PROTOCOL_DSHOT=y`. It sets no controller option and no `CONTROLLER_PID_FILTER_ALL`.
- `src/modules/src/Kconfig`: the controller choice has `default CONFIG_CONTROLLER_AUTO_SELECT`.
- `controller.c:14`: `#define DEFAULT_CONTROLLER ControllerTypePID`.
- In the AutoSelect branch, `controller.c:46-61` falls through to `selectedController = DEFAULT_CONTROLLER;`.
- `CONTROLLER_PID_FILTER_ALL` and `CONTROLLER_PID_IMPROVED_BARO_Z_HOLD` are `bool` with no default and are not set for cf21bl.
  Only `flapper_defconfig` sets them. So the **non-BARO branches apply**, and the LPF acts on the D term only (`pid.c:93-101`).

## 2. Loop rates (`src/modules/interface/stabilizer_types.h`)

```
364 #define RATE_1000_HZ 1000
371 #define RATE_MAIN_LOOP RATE_1000_HZ
372 #define ATTITUDE_RATE RATE_500_HZ
373 #define POSITION_RATE RATE_100_HZ
374 #define RATE_HL_COMMANDER RATE_100_HZ
377 #define RATE_DO_EXECUTE(RATE_HZ, TICK) ((TICK % (RATE_MAIN_LOOP / RATE_HZ)) == 0)
```
`position_controller_pid.c:72`: `#define DT (float)(1.0f/POSITION_RATE)`. This gives 0.01 s for all six position/velocity PIDs.

Call order inside `controllerPid` (`controller_pid.c`):
1. Yaw setpoint update, at ATTITUDE_RATE (`:85-113`).
2. `if (RATE_DO_EXECUTE(POSITION_RATE, stabilizerStep)) { positionController(&actuatorThrust, &attitudeDesired, setpoint, state); }`
   (`:115-117`).
3. Attitude PID, then rate PID, at ATTITUDE_RATE (`:119-159`).
4. `control->thrust = actuatorThrust;` (`:161`) on every tick.

So on ticks where tick % 10 == 0, the position loop runs **before** the attitude loop of the same tick. Between those ticks,
`attitudeDesired.roll/pitch` and `actuatorThrust` are **held** (they are static variables).

## 3. Gains, limits and filters (cf21bl, verbatim)

From `src/platform/interface/platform_defaults_cf21bl.h:113-156`:

```
113 #define PID_VEL_X_KP 25.0f          139 #define PID_POS_X_KP 2.0f
114 #define PID_VEL_X_KI 1.0f           140 #define PID_POS_X_KI 0.0f
115 #define PID_VEL_X_KD 0.0f           141 #define PID_POS_X_KD 0.0f
116 #define PID_VEL_X_KFF 0.0f          142 #define PID_POS_X_KFF 0.0f
118 #define PID_VEL_Y_KP 25.0f          144 #define PID_POS_Y_KP 2.0f
119 #define PID_VEL_Y_KI 1.0f           145 #define PID_POS_Y_KI 0.0f
120 #define PID_VEL_Y_KD 0.0f           146 #define PID_POS_Y_KD 0.0f
121 #define PID_VEL_Y_KFF 0.0f          147 #define PID_POS_Y_KFF 0.0f
123 #define PID_VEL_Z_KP 25.0f          149 #define PID_POS_Z_KP 2.0f
124 #define PID_VEL_Z_KI 15.0f          150 #define PID_POS_Z_KI 0.5f
125 #define PID_VEL_Z_KD 0.0f           151 #define PID_POS_Z_KD 0.0f
126 #define PID_VEL_Z_KFF 0.0f          152 #define PID_POS_Z_KFF 0.0f
128-131 *_BARO_Z_HOLD: KP 3.0 KI 1.0 KD 1.5 KFF 0.0   (NOT active on cf21bl, see §1)
133 #define PID_VEL_ROLL_MAX 20.0f
134 #define PID_VEL_PITCH_MAX 20.0f
135 #define PID_VEL_THRUST_BASE 30000.0f
136 #define PID_VEL_THRUST_BASE_BARO_Z_HOLD 38000.0f   (not active)
137 #define PID_VEL_THRUST_MIN 20000.0f
154 #define PID_POS_VEL_X_MAX 1.0f
155 #define PID_POS_VEL_Y_MAX 1.0f
156 #define PID_POS_VEL_Z_MAX 1.0f
```
**Brushed cf2 differences** (`platform_defaults_cf2.h`): `PID_VEL_THRUST_BASE 36000.0f` (:154). Every other position/velocity value
listed above is the same as cf21bl.

From `src/platform/interface/platform_defaults.h:122-147`. These are `#ifndef` defaults and cf21bl does not override them:
`PID_POS_XY_FILT_ENABLE true`, `PID_POS_XY_FILT_CUTOFF 20.0f`, `PID_POS_Z_FILT_ENABLE true`, `PID_POS_Z_FILT_CUTOFF 20.0f`,
`PID_VEL_XY_FILT_ENABLE true`, `PID_VEL_XY_FILT_CUTOFF 20.0f`, `PID_VEL_Z_FILT_ENABLE true`, `PID_VEL_Z_FILT_CUTOFF 20.0f`,
`PID_VEL_Z_FILT_CUTOFF_BARO_Z_HOLD 0.7f`. Also `YAW_MAX_DELTA 0.0f` (:119).

From `src/utils/interface/pid.h:33-34`: `#define DEFAULT_PID_INTEGRATION_LIMIT 5000.0` and `#define DEFAULT_PID_OUTPUT_LIMIT 0.0`.
`positionControllerInit` uses `pidInit`, which sets `iLimit = DEFAULT_PID_INTEGRATION_LIMIT` (`pid.c:48`). The position
controller never calls `pidSetIntegralLimit`, so **all six integrators are clamped at ±5000**. In practice they are unclamped.

Constants in `position_controller_pid.c`:
```
61  static float rLimit = PID_VEL_ROLL_MAX;
62  static float pLimit = PID_VEL_PITCH_MAX;
63  static float rpLimitOverhead = 1.10f;
65  static float xVelMax = PID_POS_VEL_X_MAX;
66  static float yVelMax = PID_POS_VEL_Y_MAX;
67  static float zVelMax = PID_POS_VEL_Z_MAX;
68  static float velMaxOverhead = 1.10f;
70  static const float thrustScale = 1000.0f;
```

### Effective table

| loop | in → out (units) | kp | ki | kd | kff | output limit | i-limit | rate |
|---|---|---|---|---|---|---|---|---|
| pos X, Y (body-yaw frame) | m → m/s | 2.0 | 0 | 0 | 0 | ±1.0·1.10 = **±1.1 m/s** | 5000 | 100 Hz |
| pos Z (world) | m → m/s | 2.0 | 0.5 | 0 | 0 | ±max(1.0, 0.5)·1.10 = **±1.1 m/s** | 5000 | 100 Hz |
| vel X (body-yaw) | m/s → pitch **deg** | 25.0 | 1.0 | 0 | 0 | ±20·1.10 = 22°, then clamped to **±20°** | 5000 | 100 Hz |
| vel Y (body-yaw) | m/s → roll **deg** | 25.0 | 1.0 | 0 | 0 | ±22°, then clamped to **±20°** | 5000 | 100 Hz |
| vel Z (world) | m/s → thrustRaw (×1000 counts) | 25.0 | 15.0 | 0 | 0 | ±UINT16_MAX/2/1000 = **±32.7675** | 5000 | 100 Hz |
| thrust | counts | base **30000** (cf2: 36000) | min **20000** | then constrain [0, 65535] | | | | |
| D-term LPF | lpf2p 20 Hz at fs = 100 Hz, enabled | **no effect, since every kd = 0** | | | | | | |

## 4. Control law (verbatim code)

`position_controller_pid.c:193-234` (position stage):
```c
196  this.pidX.pid.outputLimit = xVelMax * velMaxOverhead;
197  this.pidY.pid.outputLimit = yVelMax * velMaxOverhead;
200  this.pidZ.pid.outputLimit = fmaxf(zVelMax, 0.5f)  * velMaxOverhead;
202  float cosyaw = cosf(state->attitude.yaw * (float)M_PI / 180.0f);
203  float sinyaw = sinf(state->attitude.yaw * (float)M_PI / 180.0f);
205  float setp_body_x = setpoint->position.x * cosyaw + setpoint->position.y * sinyaw;
206  float setp_body_y = -setpoint->position.x * sinyaw + setpoint->position.y * cosyaw;
208  state_body_x = state->position.x * cosyaw + state->position.y * sinyaw;
209  state_body_y = -state->position.x * sinyaw + state->position.y * cosyaw;
211  float globalvx = setpoint->velocity.x;
212  float globalvy = setpoint->velocity.y;
215  Axis3f setpoint_velocity;
216  setpoint_velocity.x = setpoint->velocity.x;
217  setpoint_velocity.y = setpoint->velocity.y;
218  setpoint_velocity.z = setpoint->velocity.z;
219  if (setpoint->mode.x == modeAbs) {
220    setpoint_velocity.x = runPid(state_body_x, &this.pidX, setp_body_x, DT);
221  } else if (!setpoint->velocity_body) {
222    setpoint_velocity.x = globalvx * cosyaw + globalvy * sinyaw;
223  }
224  if (setpoint->mode.y == modeAbs) {
225    setpoint_velocity.y = runPid(state_body_y, &this.pidY, setp_body_y, DT);
226  } else if (!setpoint->velocity_body) {
227    setpoint_velocity.y = globalvy * cosyaw - globalvx * sinyaw;
228  }
229  if (setpoint->mode.z == modeAbs) {
230    setpoint_velocity.z = runPid(state->position.z, &this.pidZ, setpoint->position.z, DT);
231  }
233  velocityController(thrust, attitude, &setpoint_velocity, state);
```
`position_controller_pid.c:236-267` (velocity stage):
```c
239  this.pidVX.pid.outputLimit = pLimit * rpLimitOverhead;
240  this.pidVY.pid.outputLimit = rLimit * rpLimitOverhead;
242  this.pidVZ.pid.outputLimit = (UINT16_MAX / 2 / thrustScale);
247  state_body_vx = state->velocity.x * cosyaw + state->velocity.y * sinyaw;
248  state_body_vy = -state->velocity.x * sinyaw + state->velocity.y * cosyaw;
251  attitude->pitch = -runPid(state_body_vx, &this.pidVX, setpoint_velocity->x, DT);
252  attitude->roll = -runPid(state_body_vy, &this.pidVY, setpoint_velocity->y, DT);
254  attitude->roll  = constrain(attitude->roll,  -rLimit, rLimit);
255  attitude->pitch = constrain(attitude->pitch, -pLimit, pLimit);
258  float thrustRaw = runPid(state->velocity.z, &this.pidVZ, setpoint_velocity->z, DT);
260  *thrust = thrustRaw*thrustScale + this.thrustBase;
262  if (*thrust < this.thrustMin) {
263    *thrust = this.thrustMin;
264  }
266  *thrust = constrain(*thrust, 0, UINT16_MAX);
```
`runPid` (`:183-188`) calls `pidSetDesired` and then `pidUpdate(&axis->pid, input, false)`.

`src/utils/src/pid.c:58-145` `pidUpdate` (the same function the attitude/rate port already mirrors):
```c
 62  pid->error = pid->desired - measured;
 72  pid->outP = pid->kp * pid->error;
 82  float delta = -(measured - pid->prevMeasured);
 97      pid->deriv = lpf2pApply(&pid->dFilter, delta / pid->dt);   // enableDFilter branch
105  pid->outD = pid->kd * pid->deriv;
108  pid->integ += pid->error * pid->dt;
113    pid->integ = constrain(pid->integ, -pid->iLimit, pid->iLimit);
116  pid->outI = pid->ki * pid->integ;
119  pid->outFF = pid->kff * pid->desired;
139    output = constrain(output, -pid->outputLimit, pid->outputLimit);
142  pid->prevMeasured = measured;
```
- The integrator updates before the output clamp, and the only clamp is iLimit. So there is **no conditional anti-windup**.
- `kff` multiplies the loop's own **desired** value (`kff·desired`). It is not a separate velocity or acceleration channel, and
  every kff is 0.

### As equations (my transcription, same content)

Let ψ be the **estimated** yaw (rad, from `state->attitude.yaw` in deg), and let R(ψ)ᵀ map world xy into the yaw-aligned body
frame: [xb; yb] = [cψ sψ; −sψ cψ]·[x; y]. Each step below runs once per 10 ms, with dt = 0.01.

```
v_cmd,x = sat_1.1( 2.0·(xb_ref − xb) )                           (no I, no D)
v_cmd,y = sat_1.1( 2.0·(yb_ref − yb) )
v_cmd,z = sat_1.1( 2.0·(z_ref − z) + 0.5·∫(z_ref − z)dt )
θ_legacy,cmd [deg] = clamp_20( −sat_22( 25·(v_cmd,x − vb_x) + 1.0·∫(v_cmd,x − vb_x)dt ) )
φ_cmd        [deg] = clamp_20( −sat_22( 25·(v_cmd,y − vb_y) + 1.0·∫(v_cmd,y − vb_y)dt ) )
T [counts] = clamp_[0,65535]( max( 20000, 1000·sat_32.7675( 25·(v_cmd,z − v_z) + 15·∫(v_cmd,z − v_z)dt ) + 30000 ) )
ψ_cmd = setpoint yaw (modeAbs; HL commander) → attitude PID (already ported)
```
Here vb = R(ψ)ᵀ·v_world,xy and v_z is the world vertical velocity.

## 5. Feed-forward: what the stock code uses (the answer to D10)

**For a trajectory setpoint, the position controller ignores the reference velocity, acceleration and jerk.**
- The high-level commander (`crtp_commander_high_level.c:374-397`) fills `position`, `velocity`, `attitude.yaw`, `attitudeRate`,
  `acceleration` and `jerk`. It sets `mode.x = mode.y = mode.z = modeAbs`, `mode.roll = mode.pitch = modeDisable`,
  `mode.yaw = modeAbs` and `mode.quat = modeDisable`.
- With `modeAbs`, `position_controller_pid.c:216-220` first copies `setpoint->velocity`. Line 220 then **overwrites** it with the
  position-PID output. So `setpoint->velocity` only matters in `modeVelocity`.
- `grep acceleration|jerk` over `controller_pid.c`, `position_controller_pid.c` and `attitude_pid_controller.c` returns
  **no matches**. The PID controller never reads acceleration or jerk.
- `attitudeRate.roll/pitch` from the HL commander is not used, because `mode.roll/pitch == modeDisable`
  (`controller_pid.c:134-139` only overrides in modeVelocity).
- The kff terms are all 0.0 on cf21bl. Even if nonzero, kff_pos would multiply the desired **position** (`pid.c:119`), not a
  velocity.

So the faithful PID row on a moving reference is **pure feedback on position**, with an internal velocity loop and no FF.
(Compare: `controller_mellinger.c` and `controller_lee.c` are separate controllers. They were not opened for this record.)

## 6. Frames and signs

- **Position and velocity:** the state is in the world frame. The yaw rotation uses the **estimated** yaw, not the setpoint yaw
  (`:202-209`, `:245-248`). Z is not rotated.
- **Legacy pitch sign:** `stabilizer_types.h:178`: `attitude_t attitude; // deg (legacy CF2 body coordinate system, where pitch is
  inverted)`. The EKF writes `.pitch = -pitch*RAD_TO_DEG` (`kalman_core.c:807`); roll and yaw are not negated.
  - The velocity stage emits `attitude->pitch = -runPid(vx…)` in that same legacy convention. It is fed straight to
    `attitudeControllerCorrectAttitudePID(state->attitude.roll, state->attitude.pitch, …)` (`controller_pid.c:129-131`).
  - Rate stage: `attitudeControllerCorrectRatePID(sensors->gyro.x, -sensors->gyro.y, sensors->gyro.z, …)` (`:142`), followed by
    `control->yaw = -control->yaw;` (`:149`).
- **Sign check (my derivation, using the right-handed body frame x-forward, y-left, z-up):**
  - Pitch: positive standard pitch puts the nose down and accelerates +x. Legacy pitch = −standard. If vx is too low,
    runPid > 0, so legacy pitch < 0, so standard pitch > 0 and the vehicle accelerates +x. ✓
  - Roll: positive roll tilts thrust toward −y. If vy is too low, runPid > 0, so roll < 0 and the vehicle accelerates +y. ✓
  - A port that holds attitude in standard SI convention must negate pitch once at the boundary, exactly as the EKF does.
- **Yaw:** `mode.yaw == modeAbs` gives `attitudeDesired.yaw = setpoint->attitude.yaw` and then `capAngle` (`:104-112`).
  `YAW_MAX_DELTA 0.0f` means no clamp toward the current yaw.
- **Tilt limit is per Euler axis:** roll and pitch are each limited to ±20°. Simultaneous saturation gives a combined tilt above
  20°. It is not a cone limit.
- **Reset:** `setpointModeChanged` is zero-initialised, so the first tick calls `controllerPidReinitialize`. That function calls
  `pidReset(pidX, x)`, `pidReset(pidVX, 0)` and so on (`position_controller_pid.c:269-277`), which zeroes integ and sets
  prevMeasured. `control->thrust == 0` also reinitialises (`controller_pid.c:163-175`).

## 7. Derivations (mine, not in the source)

1. **Thrust base vs hover (cf21bl).** The S8 mapping (counts linear in per-motor force, `THRUST_MAX 0.2f` N) gives:
   - Hover counts = m·g/(4·THRUST_MAX)·65535 = 0.0393·9.81/0.8·65535 = **31582**.
   - `thrustBase 30000` gives 0.3662 N = **95.0 % of weight**. The vz integrator must supply ≈ 1582 counts, i.e. ∫e_vz ≈ 0.105 m.
   - `thrustMin 20000` gives 0.244 N = 63.3 % of weight.
   - This mapping depends on `CONFIG_ENABLE_THRUST_BAT_COMPENSATED`. Root `Kconfig:86-89` has `default y` for PLATFORM_CF2 ||
     PLATFORM_CF21BL, so it is on for this target.
2. **Velocity-loop gain in SI.** 25 deg/(m/s) = 0.4363 rad/(m/s). With small angles, a ≈ g·θ, which gives about 4.28 s⁻¹ of
   acceleration per m/s of velocity error, ignoring the attitude lag. The position-loop gain is 2 s⁻¹.
3. **Saturations vs the CTRL-101 figure-8** (reference kinematics from the design doc §1):
   - Peak reference speed is 0.59 / 1.62 / 2.54 m/s at T = 15 / 5.5 / 3.5 s. The **1.1 m/s velocity-command cap** therefore binds
     at T = 5.5 and T = 3.5.
   - The 20° per-axis clamp covers a ≈ g·tan20° = 3.57 m/s² per axis. That covers T = 5.5 (peak 2.77 m/s²) but not T = 3.5 (peak
     |a| 6.85 m/s², 34.9°).
   - With P-only position feedback and no FF, a ramp in the reference leaves a steady following lag of about v_ref/2.0 s⁻¹
     (0.30 m at 0.59 m/s) before the cap. This is a property of the stock controller, not a porting error.

## 8. Porting ambiguities to resolve (flagged, not decided)

1. **Rate scheduling in a 1 ms sim.**
   - Run the position stage when tick % 10 == 0 with dt = 0.01, before that tick's attitude update. Hold the attitude setpoint and
     thrust for the other 9 ticks.
   - The existing `pid_firmware.rs` cascade runs attitude and rate at 500 Hz on ticks % 2 == 0, so the phase must align: position
     tick ⊂ attitude ticks.
   - Using dt = 0.001 with every-tick updates would scale ki·∫ correctly but change the D filter and the sample-and-hold.
     **Not faithful.**
2. **Units.**
   - The position/velocity PIDs work in m and m/s.
   - The output is legacy degrees (with pitch negated) plus uint16 thrust counts. Convert once at the boundary, as `_SiGains` does.
   - Thrust is counts → N via S8 (counts/65535·THRUST_MAX per motor). Note that the legacy thrust enters the mixer per motor
     (`m_i = thrust ± r ± p ± yaw`), so `thrust` is the per-motor count.
3. **cf21bl vs cf2 thrustBase** (30000 vs 36000). Use cf21bl to match the plant and the existing port. A mismatched base only
   shifts the vz integrator's work.
4. **State source.** The firmware feeds EKF estimates (world velocity, estimated yaw). Our rows define "privileged vs est-fed"
   (row B / row A). Decide which state the PID row reads, and say so; that decides whether the yaw rotation uses true or estimated
   ψ.
5. **Integrator windup.** iLimit is 5000 and the integrator keeps integrating while the output saturates at 1.1 m/s, 20° or the
   thrust rails. Port that as-is. Do not add anti-windup.
6. **D-term LPF.** It is enabled (20 Hz at fs 100 Hz) but multiplied by kd = 0. It is a no-op, so it can be omitted with no change
   in behaviour. If ported, `lpf2p` at a 20 Hz cutoff with fs = 100 Hz is valid (cutoff < fs/2).
7. **Setpoint path.** Use the HL-commander path (`modeAbs` x/y/z/yaw, roll/pitch `modeDisable`). The vel/acc fields can be filled
   but are ignored. A `modeVelocity` path (velocity setpoint) would be a different, non-stock-trajectory row.
8. **The 0.5 m/s floor on the z output limit** (`fmaxf(zVelMax, 0.5f)`) is inactive at zVelMax = 1.0.

## Absent (searched, not present at this commit)
- Velocity or acceleration feed-forward in the PID position path for modeAbs setpoints (see §5).
- Any use of `setpoint->acceleration` or `jerk` by the PID controller.
- Tilt compensation of thrust (no 1/cos(tilt) term; thrust is base + vz-PID).
- Anti-windup beyond the ±5000 iLimit.
- Explicit integral limits per position/velocity axis (`pidSetIntegralLimit` is never called in `position_controller_pid.c`).
- A combined tilt-cone limit (limits are per Euler axis).
- Any documented tracking performance numbers (the firmware has none; Eschmann Table III is the literature number).
