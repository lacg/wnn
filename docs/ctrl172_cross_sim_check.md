# CTRL-172: cross-simulator feasibility check (train in ours, test in theirs)

Status: FEASIBILITY CHECK ONLY. No code changed, nothing installed into a project venv, no run launched.
Written 20/12/2026 by the flight-dynamics agent. Plane story CTRL-172 is not updated by this document.

Goal (Luiz 20/12/2026): fly the trained WNN quadrotor controller in a second, independent simulator, for
the ICML 2027 paper. It answers the review question "one task, overfitted to your own simulator" and
rehearses sim-to-real.

Tags used throughout (the convention from docs/ctrl86_x500_airframe_plan.md):
- **[S]** sourced: read in this run from a pinned commit, cited inline.
- **[D]** derived: computed here from [S] numbers by a stated formula.
- **[A]** assumed or estimated: no source read. Named as such.
- **[V]** to verify in the step that implements it.

Sources read in this run. Each was cloned into the session scratchpad and read as data, never executed.

| repo | URL | commit read |
|---|---|---|
| gym-pybullet-drones | https://github.com/utiasDSL/gym-pybullet-drones (the README and pyproject now point to `learnsyslab/gym-pybullet-drones`) | `8d9fb0eeac092b600cd6c646f6301a4d3e31d47d` (19/12/2026), v2.2.0 |
| crazyflow | https://github.com/learnsyslab/crazyflow | `9e85b645e20def1cce7c7da840e8bd6d2fe4b487` (14/12/2026) |
| drone-models | https://github.com/learnsyslab/drone-models | `6c72a9549bce9288203fa7cb54ef6670377ef3ef`. Deprecated: "All models have been integrated into crazyflow" |
| l2f (RLtools, Learning to Fly in Seconds) | https://github.com/rl-tools/l2f | `3c06519920394af8d8505df99881b639de8e13ac` (30/10/2025) |
| crazyswarm2 (`crazyflie_sim`) | https://github.com/IMRCLab/crazyswarm2 | `71c633c0ca00e89574e53ea3455f7209bbb55aa7` (11/12/2026) |

Aerial Gym was not evaluated in this run. No claim is made about it.

---

## 0. Verdict

**Feasible.** The best second simulator is **Crazyflow** (learnsyslab, Schoellig group, the successor
to gym-pybullet-drones). gym-pybullet-drones also works, but it fits our controller worse.

- **Crazyflow** ships a **Crazyflie 2.1 Brushless** model (`cf21B_500`, its default drone). Its
  parameters were identified by another lab: mass, inertia, thrust and torque curves, nonlinear
  asymmetric rotor dynamics, and drag. It accepts our command at two levels: **rotor RPM** (our rate
  loop and mixer on their plant) and **body rate + collective thrust** (their firmware-derived
  Mellinger rate loop). It is batched over worlds, MIT-licensed, supports macOS arm64 in its own
  pixi config, and is actively maintained (56 commits since 01/09/2026).
- **gym-pybullet-drones** has the best name recognition (Panerati et al., IROS 2021). It ships only
  a **Crazyflie 2.0** (27 g) URDF. Its native interface is RPM only. CTBR exists only through
  Betaflight SITL, which is Ubuntu-only. It has no motor dynamics, no sensor noise and no latency.
  Its angular velocity is in the WORLD frame. On Python 3.11 or newer, pybullet has to be built from
  source. It works as an optional third check: "a different airframe in a different engine".
- **The real cost is on our side.** Today the WNN cascade (features, Mahony, WNN, CTBR, firmware rate
  PID, mixer) runs only inside `AttitudeSim`'s episode loop in Rust. We need a plant-agnostic,
  batched "flight stack" step API in `ram_controller`, and every rival needs the same API. The C
  twin `mcu/wnn_cascade.c` cannot stand in for it: `scripts/export_controller_c.py` refuses the
  current base's tracking inputs (`obs_vel_err_xy`, `obs_acc_ref_xy` and the ABI-86 tail rows).

**Estimated cost: 9-10 agent-days for Crazyflow, plus about 2 if gym-pybullet-drones is added (§6).**

---

## 1. Frames and conventions (named once; every later claim uses them)

| | ours (`controller.rs`) | Crazyflow (`first_principles`) | gym-pybullet-drones |
|---|---|---|---|
| world | z up, gravity `(0,0,-9.81)` | z up, `gravity_vec = [0,0,-9.81]` [S] `dynamics/params.toml` | z up, `G = 9.8` [S] `BaseAviary.py:74,481` |
| body | FLU | FLU (motor 0 at (+x, −y)) [S] `drones/cf21B_500.xml` sites | FLU (prop0 at (+0.028, −0.028)) [S] `cf2x.urdf` |
| quaternion | (w, x, y, z), body-to-world | **(x, y, z, w)**, scipy order, body-to-world [S] `first_principles/dynamics.py` docstring | **(x, y, z, w)**, pybullet order |
| angular velocity | BODY | **BODY** [S] `sim/data.py:35` | **WORLD**: `p.getBaseVelocity` [S] `BaseAviary.py:521`. Under `Physics.DYN` it is stored as `R·ω_body` [S] `:862` |
| linear velocity | WORLD | WORLD [S] `sim/data.py:33` | WORLD |
| accelerometer | specific force `= −R_wbᵀ·g_world` (+g on body z at hover) | **none**. Must be synthesised: `f_b = Rᵀ(v̇ − g_world)` from the dynamics derivative | **none**. `v̇` from finite differences of the world velocity |
| mixer | '+' with `L = r·√2`, motors 0 front, 1 right, 2 rear, 3 left; yaw `k(T0−T1+T2−T3)` | **true X**: rows roll `(−1,−1,+1,+1)·a`, pitch `(−1,+1,+1,−1)·a`, yaw `(−1,+1,−1,+1)·τ_i`, `a = 0.035355 m` [S] | **true X**, same motor layout. Yaw `(−1,+1,−1,+1)·km·rpm²` [S] `BaseAviary.py:_physics` |
| disturbance input | gust torque (OU) in BODY | `dist_f` and `dist_t` in **WORLD**, on the CoM [S] | `applyExternalForce` (frame per call) |

Load-bearing consequences for the bridge. Each one is a sign-bug class and gets its own static test (§5, B4):
1. **Mixer.** Our rate loop ends in a '+' mixer. Their plant is X. The bridge needs an **X mixer**
   whose torque per axis command equals our '+' mixer's in the linear regime. With `a = L/2` that
   means ±u/2 per motor per axis, so `τ_x = L·u`, the same as '+'. Saturation differs: X spreads one
   axis over four motors. That difference is real hardware behaviour; the Crazyflie firmware
   mixer is X. No X mixer exists in our code (`overactuated.rs` has only `quad_plus`).
2. **Quaternion order.** Their (x, y, z, w) against our (w, x, y, z) is one reorder at the boundary
   and nowhere else.
3. **Gyro frame (gym-pybullet-drones only).** `ω_body = R_wbᵀ·ω_world` before the gyro model.
   Feeding their world-frame `ang_v` as a body gyro would corrupt every rate-loop input once the
   vehicle tilts.
4. **Accelerometer.** Specific force, not acceleration: `f_b = R_wbᵀ·(v̇_w − (0,0,−g))`. If the sign
   is backwards, the Mahony roll/pitch reference inverts.

---

## 2. Airframe parameters vs our cf21_brushless

Ours: `src/wnn/control/airframe.py` `_CF21_BRUSHLESS` (firmware `platform_defaults_cf21bl.h`), rotor
drag `phased_ga.DEFAULT_ROTOR_DRAG`, motor lag `phased_ga.AIRFRAME_MOTOR_LAG_S`.

| quantity | ours (cf21_brushless) | Crazyflow `cf21B_500` [S] `dynamics/first_principles/params.toml` | gym-pybullet-drones `cf2x` [S] `assets/cf2x.urdf` | Gräfe 2026 (CF2.1 BL, `docs/papers/grafe2026_model_crazyflie_brushless.md`) |
|---|---|---|---|---|
| vehicle | CF2.1 Brushless | **CF2.1 Brushless** | CF2.0 (brushed) | CF2.1 Brushless |
| mass | 0.0393 kg (firmware `CF_MASS`) | **0.0434 kg** (+10.4 %). Their Mellinger config keeps 0.0393 with the comment "The controller is using the wrong mass by default" | 0.027 kg | 0.044 kg with guards, 0.040 kg without |
| inertia Ixx/Iyy/Izz | 3.004 / 3.019 / 5.304 e-5 kg·m² **[D, our assumption]**: scaled from the measured 2.x | **2.5 / 2.8 / 4.9 e-5** (ratio to ours 0.83 / 0.93 / 0.92, **inside our all-in ±20 %**) | 1.4 / 1.4 / 2.17 e-5 (ratio 0.47 / 0.46 / 0.41) | 3.3 / 3.6 / 5.9 e-5 with guards; 1.8 / 2.4 / 3.0 e-5 without |
| ↳ internal inconsistency | | their MuJoCo XML says `diaginertia 2.3951e-5 2.3951e-5 3.2347e-5` [S] `drones/cf21B_500.xml:52`. The dynamics read params.toml [V] | | |
| motor geometry | radius 0.050 m → '+' arm L = 0.0707 m | X, axis offset a = 0.035355 m (= 0.050/√2, **same geometry**) | X, radius 0.0397 m (a = 0.028) | ℓ = 7.07 cm |
| max thrust per motor | 0.2 N (`THRUST_MAX`) | 0.2 N at 21 661 RPM [D] | 0.149 N [D]: t2w 2.25 · m·g / 4 | |
| thrust law | `k·pwm²`, pwm ≡ ω/ω_max | `k1·rpm + k2·rpm²`, k1 = −3.133e-7, k2 = 4.407e-10. Not purely quadratic; the file marks it `# TODO` | `kf·rpm²`, kf = 3.16e-10 | |
| T/W | 2.075 [D] | 1.879 [D] (above the all-in floor of 1.44) | 2.25 | |
| hover command | pwm 0.694 | rpm/rpm_max = 0.734 [D] | | |
| roll authority (max torque / Ixx) | 470.8 rad/s² | 565.7 rad/s² [D] (×1.20) | 597.5 rad/s² [D] (×1.27) | |
| yaw torque / thrust | 0.00569 m (`THRUST2TORQUE`) | 0.00611 m at hover [D], from the fitted torque curve | km/kf = 0.0251 m | |
| motor dynamics | first order on pwm, τ = 50 ms (T = 0.20 s; all-in τ 40-60 ms) | **nonlinear, asymmetric**, on RPM: `ω̇ = a(c−ω) + b(c²−ω²)` rising, `(c', d')` falling. Small-signal at hover: **τ_up ≈ 57 ms, τ_down ≈ 62 ms** [D] | **none**: the commanded RPM is applied instantly. The README's own TODO: "Add motor delay" | τ = 50 ms |
| rotor and prop gyroscopics | none | prop inertia 38.93e-9 kg·m², gyroscopic and reaction torque included | none | Jm = 0.5e-7 |
| drag | linear rotor drag, k_d = 0.78 1/s in xy, ~0 in z (Folk 2026) | drag matrix diag 0.0216 / 0.0216 / 0.0248 N/(m/s) → **0.50 / 0.50 / 0.57 1/s** [D] | `PYB_DRAG` only: Forster 2015, scales with Σω → 0.21 1/s at hover [D]. Default `Physics.PYB` has no drag | |
| ground effect | none (episodes fly at altitude) | none in the dynamics; MuJoCo floor clip only | `PYB_GND` (Shi 2019 form), optional | |
| idle floor | none (pwm_min 0) | the RPM command is clipped to [0, rpm_max] [S] `sim.py:rotor_vel_limits` (`thrust_min` 0.0214 N is not applied in RPM mode) | [0, MAX_RPM] | |

Physics reading:
- **Crazyflow flies the same vehicle with an independently identified parameter set.** Every
  difference is inside our all-in randomisation: mass +10 % (all-in ±38 %), inertia −7 to −17 %
  (±20 %), and T/W 1.88 (floor 1.44). The exception is the rotor lag: their 57-62 ms sits at and
  just past our upper bound of 60 ms. The **model structure** also differs: true X, a non-quadratic
  thrust curve, nonlinear asymmetric rotor dynamics, prop gyroscopics, z drag and a different
  integrator. That is what makes the test meaningful. It probes implementation and structure, not
  only parameter values.
- **Side benefit.** Our cf21 inertia is the one unsourced number in `airframe.py`. Three independent
  values now bracket it: Crazyflow 2.5e-5, Gräfe 1.8-3.3e-5, ours 3.0e-5 (roll). The paper can
  state that the sensitivity is covered.
- **gym-pybullet-drones cf2x** is a different vehicle. Its inertia (×0.47) is far outside our
  training distribution. A flight there is an "unseen airframe" claim, which is stronger and
  riskier than a cross-simulator claim. Our airframe lineage A (`cf2x_urdf`) already carries these
  URDF numbers, so the same airframe can also be flown in OUR sim to separate the engine difference
  from the airframe difference (§5, the 2×2).

---

## 3. Command interface and the bridge

### 3.1 What each simulator accepts

| | rotor speed | force / torque | body rate + collective (CTBR) | attitude |
|---|---|---|---|---|
| Crazyflow (`first_principles`) | **`Control.rotor_vel`**, RPM, ≥500 Hz recommended | `force_torque` [N, N·m BODY] | **`Control.body_rate`** `[wx, wy, wz, thrust N]`, BODY rad/s, 500 Hz default. Inner loop = Mellinger `body_rate2force_torque`, gains `kw 20000/20000/12000` etc. [S] `control/mellinger/params.toml`, fuzz-tested against `cffirmware` [S] `tests/fuzzing/test_mellinger.py` | `attitude` (default control mode), `state` (Mellinger position loop, 100 Hz) |
| gym-pybullet-drones | **`CtrlAviary`**: RPM clipped to [0, MAX_RPM] [S] `CtrlAviary.py:144` | | only `BetaAviary` → Betaflight SITL over UDP, **Ubuntu only**. `CTBRControl.py` is a CTBR *producer* for it, not a rate loop | `DSLPIDControl` (attitude PID → RPM, tuned to cf2x) |

### 3.2 The bridge we need (primary: our inner loop on their plant)

```
their truth state ──► [bridge, ours] sensor models: gyro (ADIS16448 σ, bias walk), accel (specific force + σ),
                      mocap pos/vel (PosSensorConfig "mocap"), control latency FIFO (8-12 ms)
                  ──► FlightStack.step (Rust, batched): Mahony → features → WNN outer (100 Hz, held)
                      → firmware rate PID 500 Hz (pid_firmware.rs, sourced cf21bl gains) → X mixer → pwm
                  ──► actuator map pwm → RPM: rpm = pwm · rpm_max (ω ∝ pwm, our convention) ──► their plant 1 kHz
```

- **Primary arm A (our inner loop).** This is the controller exactly as trained and as it would fly
  on the vehicle: the WNN's teacher, labels and inner loop are the firmware rate PID. Crazyflow
  `Control.rotor_vel` at `freq = 1000` Hz.
- **Secondary arm B (foreign inner loop).** WNN CTBR → Crazyflow `Control.body_rate`, so their
  Mellinger rate loop runs at 500 Hz. Collective: our pwm becomes newtons through their thrust curve
  at rpm = pwm·rpm_max. This arm measures whether the outer policy survives a rate loop it was never
  trained over. It is a harder claim and is reported as such.
- **Actuator map.** I recommend the raw ω-proportional map `rpm = pwm·rpm_max`, so their
  non-quadratic thrust curve applies untouched (at our hover pwm 0.694 it gives 0.0949 N against
  our 0.0963 N). The alternative inverts their curve to match our `k·pwm²` exactly. That hides part
  of their model and is the less independent choice.
- **Collective anchor.** Our TEST anchors the collective on the TRUE episode mass (`stress_cells.py`
  D2, `EpisodeConfig.anchor_mass = "true"`). That is privileged information a real vehicle lacks.
  In the foreign sim the anchor must be our nominal belief (0.0393 kg → pwm 0.694). On Crazyflow
  that leaves a 10.8 % hover thrust deficit [D] for the altitude integral to trim. To keep the
  comparison paired, the home sim is re-scored with `--anchor-mass nominal` (it exists,
  `training.py:527`).

### 3.3 What exists, and what does not, on our side

- `WnnController` (`controller.rs:4580`) has a per-step API, but `compute_features`
  (`controller.rs:7479`) is an `AttitudeSim` method. The estimator, the integrators, the tracking
  rows and the CTBR inner stage (`ctbr.rs CtbrInner::fly`) are all driven from inside the episode
  loop. **No plant-agnostic step exists.**
- `mcu/wnn_cascade.c` + `wnn_ratefw.c` are a bit-exact C twin with exactly the right interface
  (`wnn_tick(gyro, accel, target, vert, horiz, rate_integ, applied_prev, rate_err)`). The exporter
  refuses the current base, though: `obs_vel_err_xy`, `obs_acc_ref_xy`, `obs_pos_err_xy_i`,
  `obs_outer_twins`, `obs_accz_twin` and `obs_thrust_err` are in `_UNPORTED_BOOL`
  (`scripts/export_controller_c.py:249`). The rivals have no C twin at all.
- Rivals: `AttitudePidRs`, `AttitudeLqiRs`, `AttitudeMpcOfRs` are pyclasses, but the row-B
  MPCOF eq-info cascade (position law, tuned, alt-I) is assembled in the cargo probe
  (`rival_probe.rs`), not as a stepping object.

**So the bridge is a new Rust `FlightStackBatch`** in `ram_controller`. It is built FROM the existing
`AttitudeSim` code paths, not reimplemented. Its gate is an identity: a Python-driven loop running
`FlightStackBatch` on OUR plant (exposed as a stepping plant) must reproduce the internal scorer's
all-in numbers bit-exactly, on CPU and Metal. Only after that gate does it face a foreign plant.

---

## 4. Rates, latency, noise, disturbances

| | ours | Crazyflow | gym-pybullet-drones |
|---|---|---|---|
| physics rate | 1 kHz, midpoint/RK | `freq` 500 Hz default, settable; integrators `euler` (default), `rk4`, `symplectic_euler` [S] `sim/integration.py` | `pyb_freq` 240 Hz default (Bullet), or `Physics.DYN` explicit Euler; `ctrl_freq` must divide it |
| inner / outer loop | 500 Hz firmware rate PID / 100 Hz WNN | their controllers: state 100, attitude, body_rate and force_torque 500 Hz | DSL PID at `ctrl_freq` |
| motor lag | τ 50 ms; all-in U(40, 60) ms | identified, asymmetric, ~57-62 ms; per-motor and per-world batchable | none |
| sensor noise | ADIS16448 gyro σ 1.07e-2 rad/s, accel σ 0.126 m/s², gyro bias walk 3.88e-5; all-in ×1.2 | **none** (the state is truth) | **none** |
| latency | all-in 8-12 ms observation latency | **none** | **none** |
| position sensor | mocap σ 1 mm / 1 cm/s, 10 ms delay, 7 % drop | none | none |
| disturbances | OU gust torque (BODY), torque-scale jitter, motor wear | `dist_f`, `dist_t` (WORLD) via a step-pipeline stage [S] `docs/user-guide/pipelines.md:215`; **every parameter batchable per world, per drone and per motor** (mass, J, L, rpm2thrust, rpm2torque, rotor_dyn_coef) [S] `pipelines.md:163` | external forces via the pybullet API, by hand |

**Can our perturbation set be reproduced?** On Crazyflow, yes, nearly all of it, through THEIR
parameters rather than ours.

| all-in item | how on Crazyflow | fidelity |
|---|---|---|
| wear: per-motor thrust U(0.64, 1.00) per unit | scale `rpm2thrust` (and `rpm2torque`, which our wear also scales through k_drag) per motor, per world | exact in form |
| mass ±38 % per episode | `mass` per world, around THEIR nominal 0.0434 | relative to their nominal |
| inertia diag U(0.8, 1.2) | `J` per world, around their J | relative |
| lag U(0.16, 0.24) s | scale `rotor_dyn_coef` by U(0.8, 1.2)⁻¹ around their identified dynamics | relative (their nominal is slower than ours) |
| T/W ≥ 1.44 floor | resample, as `stress_cells.py` does | exact |
| noise ×1.2, latency 8-12 ms, mocap | bridge-side, our sensor model (their sim has none) | ours, disclosed |

So there are two reportable cells per simulator: **their defaults** (truth sensors, no latency, their
nominal plant) and **all-in on their parameters**. Our sensor and latency models are ours in both
simulators. The paper must say so.

gym-pybullet-drones: noise and latency go in the bridge. Mass, inertia and per-motor kf need URDF
edits or per-call parameter patching, and lag needs a buffer the README lists as a TODO. Reproducible,
but every piece is ours, which weakens the independence argument for the perturbation cell.

---

## 5. Proposed protocol

### 5.1 Cells

| cell | plant | sensors | purpose |
|---|---|---|---|
| **X0** their defaults | Crazyflow `cf21B_500` nominal | truth, no latency | the simulator exactly as its authors ship it |
| **X0s** nominal + our sensing | nominal | ADIS16448 ×1.0 + mocap + 10 ms latency | the deployment-realistic nominal |
| **X1** all-in on their plant | §4 table, 35 units × 100 eps | all-in sensing (×1.2, 8-12 ms) | the like-for-like counterpart of our standard table |
| **H1** home control | our sim, all-in, `--anchor-mass nominal` | same | pairs X1 (the anchor confound removed) |
| **H2** home with their parameters | our sim with a new sourced preset `cf21B_crazyflow` (mass, J, '+'-equivalent arm, thrust at our quadratic fit, asymmetric lag τ 57/62 ms through `motor_lag_down_s`) | all-in | **decomposition**: H1→H2 is the parameter mismatch, H2→X1 the model-structure and implementation mismatch |

Optional gym-pybullet-drones cells: G0 (stock `cf2x`, `Physics.PYB`, their defaults) and G1 (cf2x +
our sensing + `PYB_GND_DRAG`), each paired with our sim flying `cf2x_urdf` (the 2×2 {engine} ×
{airframe}).

### 5.2 Tasks and metrics (unchanged, computed by our scorers)

- **Hold, 10 s** (the all-in standard): succ % (stable), err, steady, pos (all eps and non-failed),
  fails.
- **Figure-8 at T = 15 / 5.5 / 3.5 s**, 1 s ramp + 4 laps, horizontal in WORLD xy (our `RefTraj`, not
  Crazyflow's vertical `figure_8_env`): trk succ % at the frozen bars 5.25 / 8.63 / 17.14°, RMSE xy.
- Metrics come from the logged truth traces through a Rust trace-scoring entry point that reuses the
  scorer's own reductions. Never a Python re-implementation (CLAUDE.md: no Python shortcuts).
- Initial conditions: our TEST draws (`episode_regime.rs`), keyed on the same seeds, written into
  their state at reset.

### 5.3 Controllers flown

All of them go through the identical bridge, sensor model and anchor rule:
- **WNN base TWTMMG, s1-s5** (n = 5, the adopted base).
- **MPCOF eq-info tuned + alt-I (row B), THE comparator.** Its internal model stays OUR nominal
  cf21_brushless. It is not re-derived from their parameters, because the WNN is not retrained.
- **PID** (firmware cascade, sourced gains), **LQI**, **MLP** (the paired 2×64 head; the
  equal-memory heads if cheap), **PPO** (if a trained policy exists in `control_bench/rivals`).
- **Their own Mellinger** (`Control.state`, their tuned firmware port, no bridge, their sensing).
  This is the outside anchor: the simulator authors' own controller on their own plant.

### 5.4 Episodes

- X1 / H1 / H2: 35 units × 100 eps = 3500 per controller per task, the standard-table size.
- X0 / X0s: 1000 eps (a single nominal unit, IC draws only).
- Throughput [A]: Crazyflow on CPU with 3500 worlds batched, 10 k physics steps per 10 s episode,
  plus one batched Rust step per tick. Roughly tens of seconds per controller × task × cell. The
  whole matrix (≈ 11 controllers × 4 tasks × 3 foreign cells) fits in about an hour of wall clock.
  The figure-8 at T = 15 is 61 s per episode, so it is the long pole.

### 5.5 What counts as a pass (to pre-register; significance belongs to `experiment-design`)

The classical rivals have no training, so their home→foreign change measures pure plant mismatch.
The WNN's change is judged against that yardstick:
- **P1 (no simulator overfit).** On X1 vs H1, the WNN's change in hold succ % and in each T's trk
  succ % is no worse than the worse of PID's and MPCOF's changes, on at least 4 of 5 seeds. The same
  holds for err and pos, read on the whole vector.
- **P2 (ranking preserved).** The WNN's standing against PID, LQI, MLP and MPCOF on the standard
  columns keeps its home direction.
- **P3 (no new failure mode).** No crash class appears in X1 that is absent in H1 (for example an
  altitude runaway from the anchor deficit).
- A FAIL is reported as a finding, never dropped. Arm B (foreign inner loop) and the
  gym-pybullet-drones cf2x cells are report-only context and are not part of the pass.

---

## 6. Cost (agent-days, realistic) and risks

| # | item | agent-days |
|---|---|---|
| 1 | prereg + frozen parameter table + frames/sign tests spec (this doc → prereg) | 0.5 |
| 2 | `FlightStackBatch` in `ram_controller`: WNN cascade (features, Mahony, CTBR, firmware rate PID, mixer, sensor + latency + mocap models) as a plant-agnostic batched step; our plant exposed as a stepping plant; **identity gate** = bit-exact vs the internal all-in scorer, CPU + Metal; ABI bump, flag-off identical | 3.0-3.5 |
| 3 | rivals through the same API: PID (0.3), LQI (0.3), MPCOF row B (1.0), MLP (0.3), PPO (0.3) | 2.0 |
| 4 | Crazyflow bridge (separate venv; Python orchestration only): reset from our IC draws, X mixer + static sign tests (pure roll / pitch / yaw command → sign and magnitude of the body torque equal to ours; hover drift-free), quaternion reorder, specific force from the derivative, per-world parameter randomisation | 1.5 |
| 5 | Rust trace scorer (truth traces → standard metrics), gated on our own traces = the scorer's numbers | 0.75 |
| 6 | `cf21B_crazyflow` airframe preset (sourced) + H2; runs + scoring babysitting | 0.75 |
| 7 | write-up (paper paragraph + table) | 0.5 |
| | **Crazyflow total** | **9-10** |
| 8 | optional: gym-pybullet-drones (pybullet source build on py 3.13 in its own venv, unbatched loop or a process pool, gyro frame rotation, cf2x 2×2 with our `cf2x_urdf`) | +2 |

Risks:
1. **The FlightStack extraction is the critical path.** `compute_features` and the CTBR stage are
   woven into a ~10k-line `controller.rs`. The identity gate is non-negotiable. Without it a foreign
   number cannot be told apart from a refactor bug.
2. **Sign conventions** (§1): X vs '+', yaw spin direction, xyzw, world-frame `ang_v` (gpd),
   specific-force sign. One pinned static test each, written before any flight.
3. **Anchor confound.** Our TEST's true-mass anchor is privileged. Without H1 (nominal anchor at
   home), a foreign drop would be blamed on the simulator when it is really the anchor.
4. **Crazyflow parameter caveats.** The inertia in params.toml disagrees with their own MuJoCo XML
   [V which one the first-principles step reads], and the thrust curve is marked `# TODO` in the
   file. The `cf21B_500` numbers are a third party's identification without published uncertainty
   in the files read. Cite the commit; do not claim ground truth.
5. **Independence has limits.** Crazyflow is a Newton-Euler rigid-body model like ours, with no
   blade-element aerodynamics and no CFD. The honest claim is cross-implementation and
   cross-parameter transfer on the same vehicle, a rehearsal, not sim-to-real evidence. Both
   simulators come from one lab family (UTIAS/learnsyslab), so they are not independent of each other.
6. **Rotor lag slightly beyond training.** Their τ 57-62 ms sits at and past our upper τ of 60 ms.
   The cascade should be insensitive to it (`docs/ctrl_cascade_design.md` §1.4: the rate loop hides
   the lag from the outer loop), but any T = 3.5 loss should be checked against it first.
7. **Environment.** Python 3.13 (our venvs) against Crazyflow `requires-python >= 3.12`, jax
   (`!= 0.10.2`), mujoco ≥ 4.0 on macOS arm64 [V wheel availability]. A dedicated venv on the WD
   volume, never the project venv. gym-pybullet-drones needs `CFLAGS="-Dfdopen=fdopen" pip install
   pybullet` on macOS [S] README.
8. **Maintenance.** Both repos are active (gym-pybullet-drones 38 commits since 01/01/2026, Crazyflow
   56 since 01/09/2026). Pin the commit in the prereg. Upstream moves after the pin do not matter.

### Alternatives considered

- **l2f / RLtools** [S] `rl-tools/l2f` README: Python bindings of the Learning-to-Fly simulator
  (Eschmann 2024), MIT, `requires-python >= 3.8`, macOS build flags present in `setup.py`. Its
  Crazyflie is the 27 g brushed CF2.x (`docs/papers/eschmann2024_learning_to_fly_in_seconds.md`), and
  its action is RPM only. Usable as a third simulator, but no CF2.1 Brushless and no CTBR. Lower
  priority than Crazyflow.
- **Crazyswarm2 `crazyflie_sim`** [S] `crazyflie_sim/backend/np.py`, `crazyflie_sil.py`: CF2.x
  (34 g, 2.x inertia), 0.5 ms step, the real firmware controllers through `cffirmware` bindings,
  but it requires ROS 2. Firmware-in-the-loop is attractive for the sim-to-real rehearsal, but ROS 2
  on macOS and the absence of a brushless model make it a poor fit now.
- **Bridge via the C twin** (`mcu/wnn_cascade.c` through ctypes) instead of a Rust FlightStack. It
  would double as a deployment rehearsal, because the C is what flashes onto the H743. It needs the
  tracking and tail rows ported to C and covers no rival. Recommended as the follow-up once the
  paper path exists, not as the paper path itself.

---

## 7. Decisions for Luiz

| # | decision | recommendation |
|---|---|---|
| D1 | primary foreign simulator | **Crazyflow `cf21B_500`** (same vehicle, independent sys-ID, CTBR + RPM, batched, macOS) |
| D2 | gym-pybullet-drones | optional third check (stock cf2x = unseen airframe + engine, report-only), after Crazyflow passes |
| D3 | inner loop | **arm A** our firmware rate PID + X mixer → RPM (pass/fail); arm B their Mellinger body-rate loop (report-only) |
| D4 | collective anchor | **nominal** in the foreign sim + H1 home re-score with `--anchor-mass nominal` |
| D5 | actuator map | **raw `rpm = pwm·rpm_max`** (their thrust curve untouched) |
| D6 | perturbations | report both: their defaults (X0) and all-in on their parameters (X1), with our sensing disclosed |
| D7 | bridge | **Rust `FlightStackBatch`** with a bit-exact identity gate on our own plant; the C-twin bridge later |

---

## 8. Implementation status (20/12/2026, branch `ctrl172-crossflow`, controller ABI 109)

Luiz approved D1-D7 on 20/12. ABI 108 belongs to CTRL-168 (the DWC head) and merges first, so this branch is
numbered 109. It is built on `ctrl171-dedupe` (ABI 107) and will be rebased onto the DWC branch once that lands.

### 8.1 Where the code lives, and why there is no parallel stack

| piece | file | what it is |
|---|---|---|
| episode arming | `controller/episode_arm.rs` | moved verbatim out of BOTH scorers (`cpu_score::rollout_one_sf`, `dagger_train::score_classical_baseline_core`): reset, the stage-1 plant, the sensor, the reference, the disturbance |
| WNN decision | `controller/wnn_pilot.rs` | the scorer's per-step read-IMU → observations → `WnnController::step`, moved verbatim; the MLP / SF-PPO (and later DWC) heads ride the same `WnnController` slot |
| rival decision | `controller/rival_pilot.rs` | the rival scorer's loop body (PID, LQI, MPCOF A/C, and B/B88 through `RivalProbe`) moved verbatim |
| sensor head and noise tail | `AttitudeSim::sensing_head` / `noise_tail` | `step()` split into its parts, so the stack's shadow sim advances the sensor state on imported truth |
| trace scorer | `controller/trace_score.rs` | the CTRL-103 trace reducer, promoted out of the tests: per-episode err / steady / pos / hold-pos / stable from the scorer's own trace rows |
| the stack | `flight_stack_shared.rs`, `flight_world.rs`, `flight_recorder.rs`, `flight_stack_batch.rs` | `FlightStackBatch`: one world = a shadow `AttitudeSim` armed like the scorer's plant + the pilot + the scorer's own `TrackTrace` / `TrackRecord` / `TrackFailAcc`; the latency ring lives in the stack, while the plant owns clamp, lag and thrust; rayon over worlds |
| our plant as a stepping plant | `home_plant_batch.rs` | `HomePlantBatch`, the home-gate plant |
| X remix | `x_remix.rs` | `PlusToXRemix`, the '+' command's wrench re-solved on the X frame under our thrust model (unsaturated: identical thrust and torques) |
| scorer hand-off | `score_controllers_cpu(flight_stack_out=)`, `score_classical_baseline(flight_stack_out=, probe_bias_comp=, probe_mpc_weights=, probe_observer_gain=)` | a stack exists ONLY as a production scorer call re-issued with `flight_stack_out`, so it flies the call's parsed configuration verbatim; rows B / B88 are now reachable from Python |
| Python bridge | `src/wnn/control_bench/crossflow/` | `stack_call` (the long scorer's TEST-unit capture, re-issued), `home_loop`, `crazyflow_plant` (frames, X remix, D4-D6), `smoke`, `score` |

Everything lives in `ram_controller`: it reuses that crate's controller and rollout code, and only the controller
wheel changes, so no worker swap is needed. All defaults are ABI 107 bit-identical: the full `ram_controller` suite
passes, 831 tests with 0 failures, every identity pin and CPU/GPU parity sweep included. The stack runs on the CPU
path. That path is pinned to Metal by the existing `cpu_fallback_matches_gpu` sweeps, so no separate Metal stack
was built.

### 8.2 Home gate (bit-exact): PASS

- **cargo** `ctrl172_flight_stack_tests` (fixtures, every all-in perturbation on: per-episode lag and inertia,
  8-12 ms latency, mocap, gust, gyro noise + bias walk, accel noise, obs delay, dropout, torque-scale jitter).
  Every per-step trace row (37 floats: TRUE position / velocity / attitude, the commanded pwm, the held setpoint,
  the measured altitude input, the attitude error, the window and verdict columns) matches bit for bit:
  - the WNN, hold and figure-8: 2000 rows each;
  - PID, LQI and MPCOF rows A, B, B88 and C, hold and figure-8: 2400 rows each.

  On the same runs:
  - the trace scorer reproduces the WNN row's err / stable / steady / pos / hold-pos, and each rival episode's
    err and verdict, bit for bit;
  - the exported disturbance torque equals the one the plant applies, bit for bit.

  Negative control: removing the stack's latency ring breaks the gate at row 2.
- **Python** `tests/test_ctrl172_flight_stack.py` (production path: TEST unit 1, the floored all-in cell under
  the standard `ALLIN_POS_SENSOR=mocap` read, the run's own argv, the PyO3 surface, the Python loop):
  **18 of 18 bit-exact**. That is TWTMMG s1, the standard MLP head (`mlptrc5_s1`), SF-PPO (`mlptrsfr_s1`), PID,
  LQI and MPCOF A / B / B88 (alt-I pi) / C, each on hold 3 s and figure-8 T = 5.5. Two more tests fly the clean
  X0 / H0 variant through the stack (TWTMMG s1, PID). Earlier runs of this gate used truth position sensing;
  the 20/12 v2 run is under mocap: 24 of 24 passed with the sign tests.
- **G-H1b in the runner.** `score` checks every H1 batch the same way (stack trace == the scorer's trace, all
  episodes) before it records it. The 4-episode scratch pilot passed for PID, LQI and TWTMMG s1.
- **Frames vs Crazyflow itself** `tests/test_ctrl172_crazyflow_signs.py`: 4 of 4. Hover does not rotate the
  body, and a pure roll, pitch or yaw command keeps its sign and magnitude through their own dynamics function
  with no cross-axis leak.

### 8.3 Smoke (plumbing only, not a result)

TEST unit 1 of the all-in cell, 4 episodes, hold 3 s and figure-8 T = 5.5 (one lap), on our plant and on
Crazyflow through the same stacks. Every controller flew end to end and nothing diverged on Crazyflow.

| controller | hold err home → Crazyflow | fig-8 err home → Crazyflow |
|---|---|---|
| TWTMMG s1 | 0.88° → 0.83° | 3.46° → 3.46° |
| MPCOF B88 + alt-I | 1.00° → 2.40° | 3.53° → 4.73° |
| MPCOF A | 1.33° → 2.87° | 16.10° → 18.23° |
| PID | 1.94° → 1.96° | 18.62° → 20.26° |
| LQI | 10.42° → 7.70° | 27.08° → 24.51° |
| MLP (mlptrc) | 12.63° → 21.93° | 15.40° → 21.72° |
| SF-PPO | 9.98° → 15.44° | 9.99° → 17.34° |

Four episodes on one unit. Nothing may be read from these numbers. Raw file:
`/Volumes/20260401-WDBlack-SN850X-2TB/wnn/crossflow_runs/ctrl172_smoke_all.yaml`. That smoke ran with truth
position sensing and the superseded `mlptrc_s1`. It was re-flown on 20/12 under mocap with `mlptrc5_s1`:
`.../crossflow_runs/ctrl172_smoke_all_mocap.yaml`.
- TWTMMG: hold 0.81 → 0.84°, figure-8 3.39 → 3.38°.
- B88: hold 1.02 → 2.46°, figure-8 3.40 → 4.59°.
- `mlptrc5`: hold 14.17 → 21.93°.
- No divergence.

Both smokes are disclosed in the prereg (§7, M12). The foreign determinism check gave identical records on two scratch runs (4 episodes, X1, TWTMMG s1): hold10 on
an off-list unit, and figure-8 T = 3.5 on TEST unit 1. THE gate is the full 100-episode unit on the frozen commit.

### 8.4 Findings while building it

1. **D4 needs no extra home re-score.** Both the base run (`l2bnmp_…twtmmg`) and the rivals' reference run
   (`l2bnm_s1`) already fly `anchor_mass = nominal` (the "nm" in the tag). H1 is therefore the standard all-in
   read. Since the stack on our plant is bit-identical to the scorer, H1 can come from the existing caches.
2. **EPISODE_PLANT lag encoding.** A lag-down of 0 means symmetric, and a lag-up of 0 means off. The first
   bridge divided by the 0 and produced NaN rotor coefficients. Fixed (`crazyflow_plant.lag_ratios`).
3. **Payload cells are refused.** The stack does not export the mid-episode mass schedule. The primary cells
   (`nom`, `all`) have no payload.
4. **X0 / H0 now exist as a clean variant.** `stack_call.clean_ec` applies to `nom`: no W2 disturbance, truth
   position, no latency. Spec cells H0 / X0 (report-only), each with a home twin. X0s also gained its home twin H0s.
5. **T/W floor on their plant.** `all` floors T/W ≥ 1.44 on OUR thrust. Their nominal T/W is 1.879 against our
   2.075, so the floor maps to 1.304 on theirs. Census (`crossflow/tw_census.py`,
   `experiments/controller/ctrl172_tw_census.yaml`):
   - **840 of 3500 episodes (24.00 %) are below 1.44**; minimum 1.304; all 35 units affected, 14-33 per unit.
   - The draws are identical across controllers (checked).
   - The primary keeps the paired episodes. The prereg pre-registers the paired T/W ≥ 1.44 subset as the secondary
     (§5.2).
   - Each record carries `foreign_tw`.
6. **MLP payloads on this machine (CORRECTED 20/12).** The first version of this finding was wrong.
   - The standard table's MLP head `mlptrc5_s1..s5` (2 × 555) is in `logs/controller/ctrl108/data`.
   - SF-PPO `mlptrsfr_s1..s5` is in `ctrl110/data`.
   - Only `mlptrsfa` (SF DAgger) is absent.
   - The Crazyflow venv's `BenchPaths` resolves to `/Users/lacg/wnn/logs/controller` (checked).
   - The spec flies `mlptrc5` and `mlptrsfr` at s1-s5. Both heads pair with `l2bnmp_mocap_tr` and fly that run's
     argv.
7. **Our wear factors follow '+' motor order.** On the X frame, motor j gets wear factor j (a per-motor random
   spread; the indices name different physical positions).

### 8.5 Built 21/12/2026 (after the freeze; report-only cells, gates, readers)

The prereg froze as v3 on 21/12 (Luiz's rulings, prereg §9). Built since, all on ABI 109 (no new ABI: the branch is
unmerged and no lineage flies 109 yet):

| piece | where | test |
|---|---|---|
| G-B88: probe re-run == the standard B88 cache, Python-built B88 trace == the probe's, bit for bit | `crossflow/gb88.py`, wired into `gh1.py` | `tests/test_ctrl172_gb88.py` (trace compare, venv guard) |
| G-H1b over > 32 episodes: the scorer trace is re-issued in chunks of `TRACE_MAX_EPS` (the 4-episode pilots never hit the limit; a 100-episode H1 batch would have refused) | `stack_call.UnitCall.trace` | `test_ctrl172_h2_perfect.py` (40 episodes, one batch) |
| per-episode fail / LIT sums (the §5.2 subset needs per-episode hold success) | Rust `fail_per_world` / `lit_per_world`; records `fail_episodes`, `lit_episodes` | same |
| H1p / X1p perfect sensing: the cell's physics kept, sensing dropped (no noise, bias walk, dropout, obs delay; truth position; 0 latency) | `stack_call.perfect_ec`, spec cells | episode draws identical to `all` except the latency column; G-H1b passes on H1p |
| H2: `cf21B_crazyflow` preset (their params at our structure, hover-fit thrust, lag τ 57 / 62 ms, drag 0.50 1/s) as factors on the armed plant | `airframe.py` (unflyable as an airframe), Rust `plant_rescale.rs` + `HomePlantBatch.rescale`, `crossflow/h2.py`, `h2_plant.py` | preset recomputed from their params; ones = identity, bit-exact |
| arm B (XB1): the stack's held CTBR setpoint behind the control latency → their `Control.body_rate` | Rust `setpoint_delay.rs` + `FlightStackBatch.setpoint`; `crazyflow_rate_plant.py` (shared base with arm A) | arm A byte-identical to a pre-refactor golden; thrust map; hover; NaN refusal |
| their Mellinger (XM0 / XM1p) on our reference, measured through a pid passenger stack | `FlightStackBatch.reference_now`; `crazyflow_mellinger_plant.py` | short hold stays on target |
| results tables in the standard style + P1 / §5.2 / P2 / P3 / T/W / alt_steady, YAML document | `crossflow/table.py` (+ readers) | `tests/test_ctrl172_table.py` |

Open points raised (not silently fenced): PID and LQI are motor-level in the stack, so they have no setpoint for arm
B (prereg §3.1 erratum; the fix would export the PID cascade's internal rate setpoint). Their `Control.body_rate` keeps
the Mellinger attitude terms (kR, ki_m) on as shipped: whether that fights our outer policy's tilt commands is a
flight-dynamics question, so XB1 is read as "their inner loop as shipped".

### 8.5b ABI order and the pilot's path to main (21/12/2026)

- **ABI numbers (coordinated here, not by collision):** 107 = CTRL-171 dedupe (in main since a4c4be2fb); **108 =
  CTRL-168 DWC** (`ctrl168-dwc`, `EXPECTED_ABI = 108`; another agent is adding its Metal path); **109 = this branch**.
  This branch is rebased onto origin/main (ABI 107 + CTRL-170) and will be rebased onto DWC when DWC merges; if DWC's
  number moves, this branch renumbers to DWC + 1. ABI 109 adds only report-only exports (FlightStackBatch, its
  setpoint / reference / per-world sums, HomePlantBatch.rescale, PlusToXRemix, the probe kwargs); all defaults stay
  ABI-107 bit-identical (cargo 833 passed).
- **Path to the pilot:** (1) DWC (108) merges into main; (2) rebase, rebuild the Crazyflow-venv wheel, re-run the
  cargo + pytest gates; (3) merge into main behind the lineage gate, NOT while a queue imports main's `src` with an
  older pinned wheel (the CTRL-170 queue flies from main with its ABI-107 site wheel: an `EXPECTED_ABI` move under it
  breaks its next child); (4) `scripts/ctrl172_pilot.sh` from main once a heavy-runner slot is free: G-H1a / G-B88
  for every controller × task, the M10 determinism unit, the matrix, the unseal; then `crossflow.table`.

### 8.6 Decisions for Luiz

The experiment-design review (`docs/ctrl172_prereg_review.md`) is folded into `docs/ctrl172_prereg.md` **DRAFT v2**,
which is ready for Luiz's freeze. Its open items:
- **δ = 1.0 pp** on every task (≥ 3 × the largest home between-seed SD, 0.325 pp at T = 3.5; prereg §5.1), or a
  substantive figure.
- **The pilot order:** s1-s5 pilot (EXPLORATORY) after the freeze, then the n = 30 fresh set (confirmatory).

The earlier §8.6 items are settled by the review:
- T/W: paired primary + the paired subset secondary.
- X0: report-only with H0.
- MLP rows: `mlptrc5` / `mlptrsfr` s1-s5.
