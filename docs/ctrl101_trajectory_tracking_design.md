# CTRL-101 — Goal-following tasks: figure-8 TRAJECTORY TRACKING (primary) + WAYPOINT acquisition (second)

**Status: DESIGN + PREREG DRAFT (01/12/2026). Nothing is implemented and nothing has been run.** Luiz (01/12/2026) made
this the main controller work. Inputs: the literature survey `docs/papers/goal_task_benchmark_survey.md` (plus the
digests in `docs/papers/`) and the spec adopted on Plane CTRL-101. CTRL-102 (the training-horizon ladder,
`docs/ctrl102_training_horizon_ladder_prereg.md`) is flying and feeds §5. All file:line references are to the tree at
`e830b9d0`.

Conventions used throughout:
- **Frames.** Position, velocity and acceleration (reference and vehicle) are in the **WORLD** frame: x forward, y left,
  z up. Gravity is (0, 0, −g) in WORLD. Attitude is ZYX Euler (roll φ, pitch θ, yaw ψ). Every new input is a WORLD
  quantity, and it maps onto the body roll/pitch banks only because yaw is held at 0 (the same caveat the existing
  e_x/v_x rows carry, `src/wnn/control/feature_layout.py:68`).
- **Sign geometry**, from `position_loop.rs:96-110`: +pitch tips the thrust toward +x and +roll tips it toward −y.
- **Errors are reference − state** (the existing convention: `e = target − position`, `position_loop.rs:99`).
- Train/val/test follows CLAUDE.md: TRAIN fits, VAL selects (`--val-units`), TEST is reported once (35 CF2.1 units
  99990101–99990135).

---

## 0. One-paragraph physics verdict

Today the WNN regulates to a **fixed point**: every site that forms the horizontal error hard-codes the target as the
origin (`err = −position`). Tracking a moving reference needs three things the current observation does not carry.
(1) **The error to p_ref(t).** This only changes the value of the existing e_x/e_y rows. (2) **The velocity error
v_ref − v.** It cannot be recovered from the current rows: the student sees e_p and the absolute v, and has no way to
form the derivative of e_p. Without it, the damping term of any tracking law acts against the reference instead of
around it. (3) **The reference acceleration a_ref.** This is the feed-forward. Today's derived position loop has
ωn = 1 rad/s (`position_loop.rs:28-30`). At T = 3.5 s the figure's x-harmonic is 1.8 rad/s and its y-harmonic is
3.6 rad/s, so a feedback-only law cannot follow it. This is the mechanism behind the 0.72–0.88 m PID RMSE in
Eschmann Table III. a_ref is reference information, not a model, so it is in scope under the model-free rule. A
second physics finding: **the fast figure-8 breaks two of today's teacher constants.** Its peak acceleration
(6.85 m/s², at a WORLD tilt of 34.9°) exceeds the 30° tilt clamp (`pos_max_tilt_rad` 0.5236,
`classical_baseline.py:172`). The altitude PD also has no tilt compensation (`altitude_pd.rs:12-16` assumes cos θ ≈ 1),
so the vehicle loses about 18 % of its vertical thrust at the peak. Both must change for the teacher before any
student is trained (§3).

### Reference kinematics (DERIVED; ω = 2π/T, figure 2 m × 1 m)

| T (s) | peak v (m/s) = √2·ω | peak \|a\| (m/s²) = 2.125·ω² | peak a_y (m/s²) = 2ω² | tilt at peak \|a\| = atan(\|a\|/g) | thrust/weight at peak | 4-lap episode (1 s ramp + 4T) |
|---|---|---|---|---|---|---|
| 15  | 0.59 | 0.37 | 0.35 | 2.2°  | 1.001 | 61 s (61 000 steps) |
| 5.5 | 1.62 | 2.77 | 2.61 | 15.8° | 1.04  | 23 s (23 000 steps) |
| 3.5 | 2.54 | 6.85 | 6.45 | 34.9° | 1.22  | 15 s (15 000 steps) |

(|a|² = ω⁴(cos²θ + 4 sin²2θ), maximum 17²/64·ω⁴, so |a|max = 2.125·ω².) The CF2.1 Brushless has nominal T/W
4·0.2 / (0.0393·9.81) = 2.07 (`airframe.py` `_CF21_BRUSHLESS`). The all-in cell floors equal-thrust T/W at 1.44
(`logs/controller/ctrl83/cells.py:45`). At T = 3.5 the figure therefore uses up to 1.22 / 1.44 = 85 % of the weakest
admissible unit's uniform thrust, which leaves about 15 % for attitude torque. **All-in at T = 3.5 is near the
feasibility edge by construction.** Saturation fails there are a property of the task, not of a controller, and every
row will show them (§6 reports them as such).

---

## 1. Reference generation

### 1.1 Definition (one Rust function, f64)

New module `controller/ref_traj.rs` (`RefTraj`) is THE definition. For the figure-8 with per-episode parameters
(T, phase φ0, direction d = ±1, rotation ψ_r, ramp t_r):

```
P(s)   = R(ψ_r) · ( [cos ω(s+φ0), ½·d·sin 2ω(s+φ0)] − [cos ωφ0, ½·d·sin 2ωφ0] )     (WORLD xy; P(0) = 0)
P'(s)  = R(ψ_r) · ω  [−sin ω(s+φ0),  d·cos 2ω(s+φ0)]
P''(s) = R(ψ_r) · ω² [−cos ω(s+φ0), −2d·sin 2ω(s+φ0)]
time warp (the 1 s ramp from hover), τ = t/t_r:
  ṡ = 3τ² − 2τ³,  s = t_r(τ³ − τ⁴/2),  s̈ = 6(τ − τ²)/t_r      for t < t_r
  ṡ = 1,          s = t − t_r/2,       s̈ = 0                    for t ≥ t_r
p_ref(t) = P(s),  v_ref = P'(s)·ṡ,  a_ref = P''(s)·ṡ² + P'(s)·s̈,  z_ref = target_altitude (constant),  yaw_ref = 0
```

- **Shift so that p_ref(0) = 0.** The literature figure is centred on the origin and starts at (1, 0). Our episodes
  start near the origin (the `xy_offset` draw, `episode_regime.rs:127-138`). Subtracting P(0) makes the existing start
  draw the initial tracking error, and TEST starts the vehicle exactly on the reference. Every metric and every input is
  a difference, so this translation changes nothing.
- **The ramp is a C² time warp** (smoothstep on ṡ). RAPTOR's "1 s linear ramp-up" is a ramp of speed. A linear ṡ
  would put a step in a_ref at t = 0 and at t = t_r. The smoothstep keeps a_ref continuous, which keeps the
  feed-forward input from kicking. Over the ramp the vehicle covers s = t_r/2 = 0.5 s of reference time. Every metric
  window starts at t_r (§6), so the ramp is never scored.
- The **waypoint** reference (§7) is the second `RefTraj` kind: piecewise-constant p_ref with v_ref = a_ref = 0.
- **Hold is the degenerate kind** (P ≡ 0). With tracking off, nothing is constructed (§8.3).

### 1.2 Where it lives, and CPU/GPU parity: host-built f32 TABLES, not in-kernel trigonometry

**Decision: the reference is precomputed on the host, in f64 by `RefTraj`, cast once to f32 into a per-step table
[p_ref_x, p_ref_y, v_ref_x, v_ref_y, a_ref_x, a_ref_y], and every consumer reads that table.** Consumers are the CPU
rollouts, the Metal kernels, the teacher, the scorer and the recorder.

Why: the Metal rollout parity is aggregate, not per-step, because transcendental and op-order differences compound
(`controller_rollout.metal:18-19`). The pieces that must be exact are pinned exact with `math_mode(safe)` and only
arithmetic (Mahony, `controller_rollout.metal:779-795`; `metal_controller.rs:2937`). In-kernel sin/cos would be a new
non-exact source in the student's INPUT path. A shared f32 table is bit-identical on both sides by construction, needs
no polynomial sincos twin, and costs very little:
- TEST/VAL: every episode of a call flies the same reference (phase 0, ψ_r = 0, d = +1), so there is ONE table per T,
  shared by all units and episodes. The largest is 61 000 × 6 × 4 B = 1.46 MB (T = 15).
- TRAIN / fitness-eval: the reference is randomised per episode (§1.3) on 2 s episodes, so a fold of 100 episodes ×
  2000 steps × 6 × 4 B = 4.8 MB. Genomes share episodes (CRN), so the table is per episode, not per genome.

The table is indexed by the **physical step** (1 kHz), because `compute_features` runs on every physical step including
holds. The student decides every 10 steps (ctbr, `--action-repeat 10`).

**Mocap delay is physically right as is.** The student forms `e = p_ref(t) − p_meas`, where p_meas is the CTRL-100
sensor output (10 ms delay, `episode_regime.rs:181-186`). The reference is on the controller's own clock, which is
what a real offboard stack does. At 2.5 m/s the 10 ms stale measurement shows as about 25 mm of apparent lag, the same
for every arm that reads the sensor.

### 1.3 Per-episode randomisation (TRAIN only) vs the fixed TEST set

| | TRAIN (DAgger rollouts + GA fitness folds) | VAL (stage-select) | TEST (the read) |
|---|---|---|---|
| kind mix | 25 % hold (P ≡ 0), 75 % figure-8 [OPEN D3] | figure-8 at the TEST T set + hold | figure-8 T ∈ {15, 5.5, 3.5}; waypoint set (§7) |
| T | log-uniform [3.5, 20] s | {15, 5.5, 3.5} | {15, 5.5, 3.5} |
| phase φ0 | U[0, T) — 2 s episodes see every part of the lap across the fold | U[0, T) | 0 |
| direction d / rotation ψ_r | ±1 / U[0, 2π) (x and y are the same physics rotated 90° on the '+' quad) | +1 / 0 | +1 / 0 |
| start | 75 % ON the reference AT SPEED: p0 = P(φ0) + jitter(xy_offset), v0 = v_ref(φ0) + jitter(init_vxy) via `set_horizontal_state` (`controller.rs:1240`); 25 % from hover with the 1 s ramp | ramp from hover | hover on p_ref(0), 1 s ramp |
| horizon | the CTRL-102 winner (§5) | 10 s (≈ 3 laps at 3.5, 0.6 lap at 15) [OPEN D6] | 1 s + 4 laps |

RNG discipline: the new draws (kind, T, φ0, d, ψ_r, ramp/at-speed) are taken **after** the collective-jitter draw in
`draw_translation_episode` (`episode_regime.rs:109-145`). They are gated on the tracking flag, so with tracking off
the loop RNG sequence is untouched. This is the ABI-48 `init_vxy` pattern (`episode_regime.rs:133-136`). The rival
scorers draw their ICs from the pool seed via `sample_horizontal_ics_flat` (`training.py:1126`, used at
`classical_baseline.py:163-173`). The TEST reference is fixed, so rivals need the table only, not new draws.

### 1.4 How the all-in perturbations combine with tracking

THE read is **both** [OPEN D1, recommended as written]:
- **Nominal tracking** = the literature-comparable table: the nominal CF2.1 plant, lab-mocap sensing
  (`pos_sensor_config.PRESETS["mocap"]`), no stress. This is the cell `nom` (cells.py) with the tracking reference.
  This is the table placed beside Eschmann/SimpleFlight/RAPTOR (context only: they are real flights, §6.3).
- **All-in tracking** = our robustness standard: cell `all` (wear U(0.64, 1.00), mass ±38 %, lag T_e U(0.16, 0.24),
  noise ×1.2, inertia ±20 %, latency 8–12 ms, T/W ≥ 1.44 floor, `cells.py:20-54`), every perturbation per episode,
  35 TEST units, with the tracking reference instead of hold.

The all-in machinery needs no change. Its perturbation draws are keyed on the episode slot (`dist_seed + e`), and the
T/W floor resamples from the same pool, so tracking only swaps the reference table and the episode length. The ≥ 30
units rule is met (35). The **hold** all-in at 10 s stays the standard for position hold, and every tracking arm is
also read on it (§9: "not worse elsewhere").

---

## 2. What the WNN observes (model-free)

The existing thermometer encoding with receptive fields is used unchanged. Thresholds are fit on the flown distribution
(`controller.rs:7164-7168` comment). **Values are raw world-frame SI and never hand-scaled.**

| row(s) | value (WORLD) | status | family (`feature_layout.py`) | expected range: hold / fig-8 nominal / fig-8 all-in |
|---|---|---|---|---|
| e_x, e_y | p_ref − p_meas | EXISTING rows, VALUE changes (p_ref ≡ 0 when off) | PITCH / ROLL (`feature_layout.py:89`) | ±0.5 m (start) / ±0.3 m / ±0.6 m |
| v_x, v_y | v_meas (absolute) | EXISTING, unchanged — needed by `--obs-att-bias-pred` (its motion input is the ABSOLUTE horizontal velocity, `controller.rs:2112-2125`) and physically by rotor drag | PITCH / ROLL | ±0.5 / ±2.6 / ±3 m/s |
| **ev_x, ev_y** | v_ref − v_meas | **NEW** `--obs-vel-err-xy` | PITCH / ROLL | ±0.5 / ±0.5 / ±1.0 m/s |
| **ar_x, ar_y** | a_ref | **NEW** `--obs-acc-ref-xy` | PITCH\|THRUST / ROLL\|THRUST (the collective needs \|a\| for the 1/cos θ thrust) | 0 / ±3.3 (x), ±6.5 (y) m/s² / same |
| alt_err, vz | z_ref − z_meas, vz | unchanged (z_ref constant) | THRUST | unchanged |
| roll_err, pitch_err (`--obs-tilt-ref-err`, in the base recipe) | VALUE changes: the tilt law becomes the tracking law, see below | existing rows | ROLL / PITCH | — |

**Observability argument for each new row:**
- ev is REQUIRED. With only (e_p, v), the student can form the damping term −v but not v_ref − v. v_ref is the time
  derivative of a signal it sees only through e_p, and the WNN has no differencing input. Without ev, a tracking WNN
  damps toward zero velocity, which means steady lag on a moving reference.
- ar is the feed-forward. Without it, the only route to the needed tilt is the error itself, i.e. tracking by lag.
  It costs 2 rows and is the single largest expected effect. An ablation arm without ar is in §9 to make the
  observability claim measurable.
- **No preview row in the base design.** a_ref(t + τ) or p_ref(t + τ) would be legitimate reference information and
  some learned trackers in the literature consume future references. This is OPEN D4. The digests on file do not state
  which inputs Eschmann/SimpleFlight's policies read, so we make no claim about their information set.

**The `--obs-tilt-ref-err` law under tracking** (`tilt_ref_err.rs:58-63`, Metal `tilt_ref_rp`
`controller_rollout.metal:756`, call site `:1444`):

```
today:    pitch_ref = clamp((ωn²·e_x − 2ζωn·v_x)/g),           roll_ref = clamp(−(ωn²·e_y − 2ζωn·v_y)/g)
tracking: pitch_ref = clamp((a_ref_x + ωn²·e_x + 2ζωn·ev_x)/g), roll_ref = clamp(−(a_ref_y + ωn²·e_y + 2ζωn·ev_y)/g)
```

This stays pure arithmetic, so Metal stays exact. Its only constant is g, the same as today. It is the student-side
twin of the teacher's flatness feed-forward (§3), linearised; the WNN learns the residual. **For flag-off bit-identity
the tracking expression is a separate branch, taken only when tracking is on.** Folding it in algebraically
(0 + x, c·(−v)) would be value-identical but can flip the sign of a zero.

**Model-free check.** Every new input is the reference (given) or a difference of the reference and a measured state.
No observer and no MPC output enters the WNN. The tilt law in `--obs-tilt-ref-err` is the already-adopted fixed
kinematic law with g, now with the reference's own acceleration added. **Luiz should confirm that a_ref inside this law
is in scope (OPEN D2).** If not, the law keeps its current form on (e, ev) and a_ref reaches the student only as the
raw ar rows.

### 2.1 Layout consumers that must change together (Hard Rule 2)

New rows go at the **canonical end, after the att-bias block** (`controller.rs:7181-7194` append order: horizontal →
cascade → att_bias). Every pre-existing layout is then byte-identical with the flags off.

1. `controller.rs:3119-3129` — `num_extra` count (+2 per new flag).
2. `controller.rs:7181-7194` — `compute_features` push order, plus a new `ref_obs: [f32; 4]` = [ev_x, ev_y, ar_x, ar_y]
   beside `horiz_obs`, with setter `set_reference_obs` beside `set_horizontal_obs` (`controller.rs:4921`).
3. Replay/record: `controller.rs:2705` (replay re-applies `horiz_obs`) needs the `ref_obs` twin. `record_ops.rs:343`
   records it. Metal replay reads `controller_rollout.metal:3375`, `:3613` gain the 4 values.
4. Metal live features: `controller_rollout.metal:1418-1429` (writer), `:2249-2257` (live horiz fill, today `−ps_io[0]`),
   `:1444` (tilt law).
5. `MAX_FEATURES = 40` (`controller_rollout.metal:30`) and `kernel_feature_dims_ok` (`abi32_tests.rs:625-626`). The
   production vector is about 26–28 today, so +4 fits, but the host check must be exercised in a test at the widest
   legal set.
6. Python: `ControllerSpec.num_features` (`evaluator.py:487`), `arch_shape_from_spec` / prefix offset
   (`evaluator.py:1939-1955`, the 9-vs-10 mis-slice class of bug), `feature_layout.py:204-205` (`_BLOCKS`, names
   ev_x/ev_y/ar_x/ar_y, families, `ZERO_REFERENCED`), `tests/controller_feature_layout.py` (COUNT + POSITION sentinels).
7. Receptive fields take families from `feature_layout.py` (`receptive_fields.rs:12-13`), so there is no Rust change,
   but the THRUST bit on ar rows must be in the table.
8. **Threshold calibration.** `--calib-episodes 200` flies the teacher. If the calibration sampler flies hold episodes
   only, ar_x/ar_y are constant 0 and `--drop-constant-features` (in the base recipe) silently DROPS them, so the arm
   trains blind to the feed-forward while appearing to work. The calibration regime must fly the TRAIN reference mix.
   A guard should refuse a run whose enabled ref rows calibrate to a constant.
9. MCU exporter (`mcu/`, H743 header generation): the feature twin is needed only when a tracking winner is exported
   (not needed for the paper's sim read).

---

## 3. Teacher: the privileged MPCOF cascade tracking a reference

What exists. The teacher is a disclosed cascade. A position loop gives a tilt reference
(`PositionLoop::tilt_ref`, `position_loop.rs:104-110`), and MPCOF is the outer attitude loop producing body-rate
setpoints over the firmware rate PID (`ctbr_mpcof.rs:1-49`, horizon 20 outer steps = 0.2 s at 100 Hz,
`ctbr_mpcof.rs:44`). The privileged arming knows the true plant (`privileged.rs`). The altitude PD gives the
collective. The DAgger label is [collective deviation, p, q, r] (`episode_regime.rs:255-282` `expert_ctbr`). **MPCOF
plans attitude only, per axis.** Its QP regulates x − x_ss(d̂) with a reference held constant over the horizon
(`ctbr_axis_mpc.rs:232-251`). It cannot use a position preview without a translational model.

**TT-0 (recommended, the teacher for the first arm): feed-forward + velocity-error position law, exact flatness map.**
Change only the position stage, at every site that calls `tilt_ref(−x, vx, −y, vy)`:

```
a_des = a_ref + ωn²·(p_ref − p) + 2ζωn·(v_ref − v)                        (WORLD xy; a_des,z = altitude PD's az)
n     = |a_des + g·ẑ|
pitch_ref = atan2(a_des,x, g + a_des,z),  roll_ref = asin(−a_des,y / n)   (yaw 0; ZYX — consistent with
                                                                          +pitch→+x, +roll→−y; the existing
                                                                          small-angle law is its linearisation)
collective ff = anchor_pwm · (√(n/g) − 1)                                  (thrust ∝ pwm²; the 1/cos θ term the
                                                                          altitude PD lacks, altitude_pd.rs:12-16)
tilt clamp for tracking: ≥ 40° [OPEN D5]; 30° clips the T = 3.5 peak (34.9°) by construction
```

The teacher runs on CPU (f64), so atan2/asin cost no parity. The teacher is privileged and the student never sees this
law. It uses the TRUE state, as today (`episode_regime.rs:270-276` reads `sim.position_xy_rs()`). DAgger labels are
otherwise unchanged: same bank vector, same decision ticks, same hold.

Sites: `episode_regime.rs:230-240` (`expert`) and `:270-277` (`expert_ctbr`), `optimal.rs:2346-2363`
(`step_full_state`), `position_score.rs:300-312` (the teacher/rival scorer), `dagger_train.rs:4934` and `:4976`
(probe sites). One new `PositionLoop::tilt_ref_track(e, ev, a_ref, az)` is the definition. The old `tilt_ref` stays
for hold, bit for bit.

**TT-1 (conditional): MPC preview.** Give the axis MPC a stage-wise reference θ_ref,k, ω_ref,k over its 20-step horizon
(from a_ref and jerk_ref at t + k·10 ms through the same flatness map). In the condensed QP this adds a term to the
linear part, g = g_map·x̃0 + G_ref·r, where G_ref (N × N·NS) is built next to `g_map` in `condense_horizon`
(`ctbr_axis_mpc.rs:194-215`). Test: the unconstrained first move must equal a brute-force finite-horizon LQ-tracking
solve. Cost is about 150 lines + tests. **The preview horizon is 0.2 s**, the scale of the motor lag (τ = 50 ms) and
the attitude loop, so the expected gain over TT-0 is small. **Build TT-1 only if the Stage-0 teacher probe (§9) shows
TT-0 phase lag dominates its error** (gate: TT-0 nominal RMSE at T = 3.5 above the geometric controller's 0.36 m).
A cheaper middle step is a single-time lead, a_ref(t + τ_lead) in the teacher's feed-forward.

Waypoint teacher (§7): a step of up to 2.8 m saturates the PD at the tilt clamp, and a saturated PD overshoots. For
the waypoint kind only, add a speed limit, `v_des = clamp(ωn/(2ζ)·e_p, v_max)` and `a_des = 2ζωn(v_des − v)`. This
equals the PD when unsaturated. v_max = 1.0 m/s is OUR choice [OPEN D8].

---

## 4. Rivals on the same references

All rivals share the derived position loop today (`classical_baseline.py:163-173`: `pos_omega_n`, `pos_zeta`,
`pos_max_tilt_rad`). On the tracking task every rival flies the identical reference table, episodes, units and
perturbations.

| row | outer loop on tracking | inner | status |
|---|---|---|---|
| MPCOF eq-info, CTRL-88 TUNED row B (THE comparator) | TT-0 law (same as the teacher, non-privileged as row B is defined) | tuned MPCOF | sites in §3 + `rowb.py`/`rowb_long.py` fixture gets the table |
| MPCOF + preview (TT-1) | TT-1 | tuned MPCOF | only if TT-1 is built; reported as a separate, disclosed row (it sees 0.2 s of future reference the WNN does not) |
| est-fed MPCOF (row A) | TT-0 | MPCOF on the f32 Mahony (`position_score.rs:225-226`) | same sites |
| PID (stock firmware) | **the firmware's own position controller** (`position_controller_pid.c`: position PID → velocity PID → attitude) with its sourced gains and whatever velocity feed-forward the stock code applies, read from the pinned source, NOT chosen by us | the existing firmware attitude + rate cascade (`pid_firmware.rs:504`) | **NEW port.** Our derived outer loop on a firmware inner loop is not "the firmware PID" on a moving setpoint, and this is the literature's PID row (Eschmann Table III PID 0.23/0.72/0.88). Gains are never re-derived (memory `project_pid_not_airframe_retuned`). `paper-scout` fetches + digests the source at a pinned commit first. The current PID (derived outer) row stays as a diagnostic row. |
| LQI | TT-0 | LQI | same sites |
| MLP | the CTRL-84 recipe with the same new inputs | — | later (after the WNN arm reads) |

GPU path: the Metal kernels carry a firmware-PID rollout (`controller_rollout.metal:856-1000`). Rivals are scored on
CPU (`score_classical_baseline_core`, `dagger_train.rs:4449`). **The GPU PID path must refuse tracking until it is
ported**, so that no rival silently flies the origin target.

---

## 5. Training horizon

| choice | episode | cost per run (from CTRL-102 DRY: h2 0.9 h, h10 4.7 h, h30 14.0 h, h60 27.9 h ≈ 0.465 h per training-second) | memory |
|---|---|---|---|
| 4 laps at T = 15 | 61 s | ≈ 28 h | ≈ 18–20 GB (CTRL-102 h60 estimate) |
| 4 laps at T = 5.5 | 23 s | ≈ 11 h | ≈ 12 GB |
| 4 laps at T = 3.5 | 15 s | ≈ 7 h | ≈ 10 GB |
| **phase-randomised 2 s (the base)** | 2 s | ≈ 0.9 h (+ the tracking rows, est. +10–20 %) | as today |
| phase-randomised at the CTRL-102 winner | 10 s if h10 wins | ≈ 4.7 h | 8–10 GB |

**Recommendation: a FIXED training horizon equal to the CTRL-102 winner (2 s unless h10 is adopted), with no
lap-length training and no curriculum.** Reasoning:
- Phase randomisation plus at-speed starts (§1.3) give the whole lap as state coverage in 2 s windows. The tracking
  error dynamics with feed-forward are attitude-scale (≤ 1 s). The lap length is not a state the controller must
  remember.
- The only long-time states are the slow integrators (yaw-I leak 0.9995 ≈ 2 s, rate-I, the Mahony bias) and heading
  drift. CTRL-102 measures exactly those. CTRL-102 reads at the 10 s all-in hold, and its h30/h60 rungs were deferred
  until tracking exists (`ctrl102_..._prereg.md:3-6`). Once tracking lands, **a lap-length rung is one CTRL-102 rung
  re-flown with `--track`**, not a separate design.
- A long-horizon failure would be invisible in 2 s training. This is caught at VAL (10 s figure-8 episodes, §1.3) and
  by the 4-lap TEST, not by paying 7–28 h per run.

---

## 6. Metrics and scorer

### 6.1 Definitions (per episode; TRUE position, not the sensor; window W = [t_r, t_r + 4T])

- **RMSE 3-D** = √(mean_W ‖p_ref − p‖²), with z_ref = target_altitude. **RMSE xy** = the same on xy (Eschmann e and exy).
- **mean xy distance** = mean_W ‖p_ref,xy − p_xy‖ (SimpleFlight MED).
- **max error** = max_W ‖p_ref − p‖ (3-D) (Saj 2026 reports a max).
- **success** = no crash over the whole episode. **Crash** = `sim.is_unstable()` (|ω| > 50 rad/s or non-finite,
  `controller.rs:1584-1599`) **or** 3-D tracking error > 1.0 m at any step [OPEN D7]. This is a lost-track proxy for a
  real crash: the figure is only 1 m wide in y. There is no ground model, so a z floor is not part of it.
- Attitude err/steady (G5) are kept as secondary columns, measured against the tracking tilt reference. The G5
  reference (`att_err_ref.rs:94-100`, Metal `tilt_ref_quat` `controller_rollout.metal:765-767` used at `:2916`) must
  take the same table, or it penalises correct tracking tilt.

**Aggregation per (controller, cell, T):** success = episodes succeeded / episodes. RMSE/MED/max = the mean over
SUCCESSFUL episodes of the per-episode value (crashed episodes drift metres away and would swamp it, as with
`allin_pos.py`), plus the pooled RMSE over successful episodes for the literature table. stable-style flooring of
success follows the house rule (1 fail never prints 100 %).

### 6.2 Units, episodes, cost

- Nominal: the nominal unit, 100 episodes per T (episodes differ in sensor/weather seeds only; Eschmann used 10 trials).
- All-in: 35 TEST units × 100 episodes per T, the all-in standard [OPEN D9: drop to 20 if rival CPU cost bites].
  Cost: 3500 × (61 k + 23 k + 15 k) ≈ 3.5 × 10⁸ steps per controller. The 10 s all-in (3.5 × 10⁷ steps) takes about
  1–1.5 min on the GPU (CTRL-102 prereg), so this is ≈ 10–15 min per WNN controller. Rivals on CPU will dominate.

### 6.3 Scorer changes and tables

- **Per-episode output sink** on every scorer (WNN CPU `cpu_score.rs:848`, Metal scorer, `score_classical_baseline`,
  the row-B probe): [Σ‖e‖², Σ‖e_xy‖², Σ‖e_xy‖, max‖e‖, crash flag, crash step, n_W]. Today "no scorer has a per-episode
  pos output", so `allin_pos.py` recovers it by O(n²) prefix differencing. Max error and success-conditioned RMSE need
  it natively.
- Every origin-target metric site switches to the table: Metal `controller_rollout.metal:2932` (λ_pos reward),
  `:2939-2952` (pos3d, tail, dx/dy), `position_score.rs:320-322`, `rival_probe.rs:197-199` (`record_position`).
  The GA fitness pos term (`--fit-weight-pos`) then becomes tracking error automatically, which is the intended
  fitness for the tracking arm.
- Script: `logs/controller/ctrl101/track.py` (a sibling of `ctrl83/allin.py`: `score <controller> --kind fig8 --T 5.5
  --cell nom|all`, cache `data/<k>__track_<cell>_fig8_T<T>.json`, same reproduction gate).
  `scripts/ctrl_seed_table.py --experiment track [--cell nom|all]` prints one table per T: the MPCOF row-B reference on
  top, WNN arms per seed, rivals, MLP slot, columns `succ | RMSE3 | RMSExy | MEDxy | max | err | steady | fails`. Then
  a LITERATURE block, unpaired and marked "real flight, different hardware/sensing — context, not a comparison":
  Eschmann Table III RMSE e (m) RL 0.08/0.17/0.24, PID 0.23/0.72/0.88, geometric 0.06/0.16/0.36; SimpleFlight MED
  0.016/0.028/0.051 (100 Hz); RAPTOR 0.12 @ T=10, 0.19 @ T=5.5.

---

## 7. Waypoint protocol (OUR OWN — stated as such in the paper)

The survey found no Crazyflie-scale reach-and-hold benchmark with an acceptance or dwell criterion
(`goal_task_benchmark_survey.md`, "NOT FOUND"). This protocol is ours. It borrows the target distribution from
DATT/SimpleFlight zigzag and the acceptance thresholds from Eduardo & Caarls 2022.

- **Targets:** K = 6 waypoints per episode, (x, y) ~ U[−1, 1]² m relative to the start (DATT/SimpleFlight zigzag
  range), z = target_altitude [OPEN D8: z ± 0.25 m], with a minimum leg distance of 0.4 m (redraw).
- **Schedule: time-scheduled legs of L = 5 s** (the timeout). The reference holds each waypoint for L regardless of the
  vehicle, so p_ref is state-independent and precomputable. This is the same table mechanism as §1.2, with no
  scorer-side state machine in the reference path. v_ref = a_ref = 0 (a raw step: the controller plans its own transfer,
  which is the difference between acquisition and tracking).
- **Acceptance (Eduardo & Caarls 2022 thresholds + our dwell):** ‖p − p_wp‖ ≤ 0.15 m AND, over a dwell window
  D = 0.5 s held continuously, attitude RMSE < 0.15 rad (vs level/yaw 0) and body-rate RMSE < 0.15 rad/s.
- **Metrics:** success % (all K legs accepted, no crash); per-leg acceptance %; **time to target** = leg issue → start of
  the first accepting dwell window; **final error** = mean 3-D error over the last 0.5 s of the leg; overshoot = max
  distance past the target along the leg direction; crash as §6.1.
- **Training:** no new inputs. In a waypoint episode ev = −v and ar = 0. Episodes are hold-type with `--train-xy-offset`
  widened to 1.0–1.4 m plus one mid-episode setpoint jump at a random time. The teacher uses the speed-limited law (§3).
- Cells: nominal + all-in, 35 units, as §6.2.

---

## 8. Code plan

### 8.1 Files per crate (`ram_controller` wheel only; no `ram_core`, no worker swap)

**ABI:** `ABI_VERSION = 76` (`controller/lib.rs:797`), `EXPECTED_ABI = 76` (`src/wnn/control/_accel.py:251`).
**77 is already claimed by CTRL-88 part 2** (`docs/controller_status_tick_prompt.md:188`), so CTRL-101 takes
**ABI 78**, or the next free number at merge.

Rust (`src/wnn/ram/strategies/accelerator/controller/`):
| file | change |
|---|---|
| `ref_traj.rs` (NEW) | `RefTraj` (fig8 / waypoint / hold), f64 definition, `table_f32(steps, dt)`, ramp warp; unit tests (P(0)=0, C² at t_r, derivatives vs finite differences, peak speed √2·ω, peak \|a\| 2.125·ω²) |
| `dagger_train.rs` | `RewardGatedConfigPacked` (`:74`) tracking fields; probe sites `:4934`, `:4976`; `score_classical_baseline*` (`:4149`, `:4314`, `:4449`) take the table + sink |
| `episode_regime.rs` | gated draws after `:139`; `feed_live_obs` (`:167-187`) reads p_ref/v_ref/a_ref at step t; `expert`/`expert_ctbr` (`:230-277`) → `tilt_ref_track` + collective ff |
| `position_loop.rs` | `tilt_ref_track` (exact flatness, f64) + speed-limited waypoint law; the old `tilt_ref` untouched |
| `tilt_ref_err.rs` | the tracking branch of the student law (§2), f32, pinned to `tilt_ref_track`'s linearisation |
| `controller.rs` | `ref_obs` + `set_reference_obs`; `num_extra` (`:3129`); push order (`:7181-7194`); replay (`:2705`) |
| `cpu_score.rs` (`:384`), `record_ops.rs` (`:343`), `position_score.rs` (`:300-322`), `att_err_ref.rs` (`:94-100`), `rival_probe.rs` (`:197`) | origin → table; per-episode sink |
| `optimal.rs` | `step_full_state` (`:2346-2363`) tracking variant |
| `shaders/controller_rollout.metal` + `metal_controller.rs` | table buffer binding; `:2249-2257` live fill; `:1418-1430` feature writer; `:1444` tilt law branch; `:765-767`/`:2916` G5 ref; `:2932-2952` metrics; replay `:3375`, `:3613`; per-episode sink; PID-path refusal |
| `pid_firmware.rs` | the firmware position controller port (Phase B) |
| `ctbr_axis_mpc.rs` / `ctbr_mpcof.rs` | TT-1 preview (Phase B, conditional) |
| `lib.rs` | PyO3 surface + `ABI_VERSION = 78` |
| `ctrl101_tests.rs`, `ctrl101_flag_off_pins.rs` (NEW) | §8.2 |

Python (`src/wnn/control/`): `phased_ga.py` CLI (beside `--xy-offset` `:3524`, `--obs-tilt-ref-err` `:3605`,
`--train-xy-offset` `:4085`); `training.py` (EpisodeConfig fields, table build, VAL/TEST reference);
`evaluator.py` (`num_features`, `arch_shape_from_spec`); `feature_layout.py`; `classical_baseline.py` (`:163-173`
fields); `threshold_calibration.py` / calibration regime (fly the TRAIN mix, §2.1 item 8); `_accel.py` (`EXPECTED_ABI
= 78`). Scripts: `logs/controller/ctrl101/track.py`, `cells.py` ids, `scripts/ctrl_seed_table.py --experiment track`.

Proposed CLI (all default OFF ⇒ today's behaviour):
`--track {off,fig8,waypoint}` · `--track-T-range 3.5 20` · `--track-hold-frac 0.25` · `--track-ramp-frac 0.25` ·
`--track-ramp-s 1.0` · `--track-rotate` · `--track-max-tilt-deg 40` · `--track-teacher {ff,preview}` ·
`--obs-vel-err-xy` · `--obs-acc-ref-xy` · scorer `--track-test fig8:15,5.5,3.5 --track-laps 4`.
Refusals: `--track` needs `--translation --obs-pos-err-xy --obs-vel-xy`. `--obs-acc-ref-xy`/`--obs-vel-err-xy` need
`--track ≠ off`. A run whose enabled ref rows calibrate constant is refused.

### 8.2 Tests (pure Rust, in `cargo test -p ram_controller --lib --no-default-features`)

- **Flag-off pins (the position-hold base must not move):** (a) with every new flag off, the l2bnmp_mocap s1 winner's
  all-in 10 s hold read is bit-identical to its ABI-76 cache (the `ctrl83_flag_off_pins.rs` /
  `ctrl86_flag_off_pins.rs` pattern); (b) the loop RNG stream is identical over a full fold (no draws when off);
  (c) the feature vector is byte-identical (sentinel); (d) `tilt_ref`, `TiltRefErr`, G5 and the scorers are
  bit-identical with a zero table.
- **Parity:** the CPU and Metal per-step reads of the reference table are bit-exact (same f32 bits). The tracking
  feature rows CPU = Metal bit-exact on a recorded trajectory (tilt-law branch included). Aggregate rollout parity
  (the existing 14 suites' tolerance) is extended with a tracking-on sweep. Replay == live for `ref_obs`.
- **Physics:** `tilt_ref_track` realises a_des through the sim (the `tilt_realizes_the_requested_acceleration` pattern,
  `position_loop.rs:174`, now at 35° with the exact map). The collective ff holds altitude at a constant 30° bank.
  The TT-0 teacher tracks the nominal T = 15 figure under 5 cm RMSE (smoke). Sign tests per axis (+a_x → +pitch,
  +a_y → −roll).
- **Layout:** `tests/controller_feature_layout.py` COUNT + POSITION for every new flag combination. `kernel_feature_dims_ok`
  at the widest legal set.

### 8.3 Effort (implementation agent-days, excluding compute)

| phase | content | effort |
|---|---|---|
| A | `RefTraj` + tables, every feed/metric site CPU+Metal, new rows + layout consumers, TT-0 teacher + collective ff, per-episode sinks, Python flags/calibration, `track.py` + table, tests/pins | 6–8 d |
| B | firmware position-PID port (after sourcing) | 1.5–2 d |
| B' | TT-1 MPC preview (only if the Stage-0 gate says so) | 1.5 d |
| C | waypoint kind + speed-limited teacher + waypoint metrics | 1.5–2 d |
| compute | Stage-0 probe < 2 h; per tracking arm ≈ 1–1.2 h/seed at h2 (≈ 5.5 h at h10); scoring ≈ 15 min/WNN (GPU), rivals CPU hours | — |

---

## 9. Prereg skeleton (DRAFT — frozen only on Luiz's word)

> Filled in: `docs/ctrl101_trajectory_tracking_prereg.md` (READY-TO-FREEZE 02/12/2026; driver
> `logs/controller/ctrl101/queue_track.sh`). The skeleton below is kept as the draft it was.

**Hypothesis (tracking arm):** a WNN trained on the tracking mix with ev + ar inputs tracks the figure-8 better than the
hold-trained base fed the moving reference, across the whole vector, and is not worse on the 10 s hold all-in.

**Stage 0 — teacher/rival probe (no WNN training, deterministic, run once):** the TT-0 privileged teacher, row B, row A,
PID (firmware position port), LQI on nominal tracking T ∈ {15, 5.5, 3.5}. Gates before any WNN run: (G0a) the teacher
succeeds on 100 % of nominal episodes at T = 15 and 5.5; (G0b) teacher RMSE ≤ the PID row at every T; (G0c) if the
teacher's T = 3.5 RMSE is > 0.36 m (the geometric controller), build TT-1 before training. The probe reads the
nominal cell only. It is a teacher check, not a TEST read of any WNN.

**Arms (seeds s1–s3 first, then Luiz decides s4–s5; base seed 31337001+, TEST units 99990101–99990135, `--val-units 20
--select-tail p99`, K-fold 5):**
| arm | what it tests | recipe |
|---|---|---|
| T0 control | the hold-trained base on a moving setpoint (no retraining; e_x/e_y now read p_ref − p, no new rows) | l2bnmp_mocap sN winners, re-scored with `--track-test` |
| TR | tracking training + velocity-error + feed-forward inputs | l2bnmp_mocap + `--track fig8 --obs-vel-err-xy --obs-acc-ref-xy` (+ tilt-law tracking branch if D2 = yes), horizon = CTRL-102 winner |
| TR−a | does the feed-forward input carry the gain (observability claim) | TR without `--obs-acc-ref-xy` |
| rivals | row B (THE comparator), row A, PID (firmware position), LQI, [+TT-1 row B]; MLP later | §4 |

**Read rules (Luiz's house rules):** paired by seed vs T0 on all-in tracking at each T, whole vector (success/fails,
RMSE 3-D, RMSE xy, MED xy, max err, + attitude err/steady). ADOPT = consistently better in the expected direction
across seeds and T, and not worse elsewhere, including the 10 s hold all-in (stable/err/steady/pos/fails). No
magnitude bar. Flat or worse means not adopted. Nominal tracking is reported for the literature and does not decide
adoption [OPEN D1]. All-in T = 3.5 fails are expected for every row (§0) and are read relative to row B, not as
absolute failures. Significance and variance claims → `experiment-design` before the read.

**Frozen before TEST:** reference spec (shape, T set, 4 laps, 1 s smoothstep ramp, phase 0, d = +1, ψ_r = 0, z_ref),
crash definition and threshold, metric definitions and windows, aggregation (success-conditioned means + pooled RMSE),
units and episodes per cell, the arms' full argv (resolved-config hash, the CTRL-102 driver's pattern), the teacher
(TT-0 or TT-1 per the G0c gate), the training mix (D3), the VAL protocol (D6), the scorer script hash, and the
literature rows (context only).

---

## 10. Open decisions for Luiz

| # | decision | recommendation |
|---|---|---|
| D1 | THE tracking read: all-in tracking decides; nominal tracking reported for literature | yes, both reported; all-in decides |
| D2 | a_ref inside the adopted `--obs-tilt-ref-err` law (still g-only, no model, no observer) — in scope? | yes; if no, a_ref only as raw ar rows |
| D3 | TRAIN mix: 25 % hold / 75 % figure-8, T log-uniform [3.5, 20], 25 % ramp starts | as stated |
| D4 | a preview input for the WNN (a_ref(t+τ) or p_ref(t+τ)) — reference info, model-free | not in the first arm; an arm after TR reads |
| D5 | tracking tilt clamp ≥ 40° (30° clips T = 3.5 by construction) for teacher, rivals' derived outer loop and the student tilt law | 40° |
| D6 | VAL protocol: 10 s figure-8 episodes at the TEST T set + hold on the 20 VAL units | as stated |
| D7 | crash = `is_unstable` OR tracking error > 1.0 m | 1.0 m |
| D8 | waypoint details: K = 6, legs 5 s, dwell 0.5 s, teacher v_max 1.0 m/s, z fixed (or ±0.25 m) | as stated, z fixed |
| D9 | all-in tracking episodes per unit: 100 (standard) vs 20 (if rival CPU cost bites) | 100 |
| D10 | PID row = the ported firmware position controller, AS-IS (Luiz 01/12: stock 1.1 m/s cap, ±20° clamp, no ff; source docs/papers/crazyflie_position_pid_firmware.md); the derived-outer PID kept as diagnostic | yes |
| D11 | TT-1 MPC preview: build only behind the G0c gate | yes, gated |
| D12 | ABI 78 (77 is CTRL-88 part 2's) | 78, or the next free number at merge |

---

## Amendment 1 — Stage-0 results and the tracking law (Luiz 01/12/2026: option 2)

**Stage-0 probe** (`ctrl101_tests::ctrl101_stage0_probe`, cargo test only; commits 60d8cc95 + b5c681cb; nominal CF2.1,
mocap, 40° clamp, 100 eps/T; RMSE3 m):

| law | T = 15 | T = 5.5 | T = 3.5 |
|---|---|---|---|
| TT-0 as in §3 | 0.184 | 0.183 | 0.216 |
| TT-0 + drag ff (k = 0.78 1/s) | 0.022 | 0.119 | 0.257 |
| **TT-0 + drag ff + lead 0.15 s (ADOPTED)** | **0.0032** | **0.027** | **0.120** |
| TT-0 + lead 0.15 s, no drag ff | 0.195 | 0.250 | 0.276 |
| row B as in §3 | 0.183 | 0.183 | 0.203 |
| row B + drag ff | 0.019 | 0.101 | 0.210 |

Gates: G0a PASS (100 % at T = 15, 5.5); G0c TT-1 NOT built (0.216 < 0.36 m, and 0.120 with the adopted law); G0b
pending the firmware PID port (D10, Phase B). Row A and LQI lose track at T ≤ 5.5 (est-fed attitude bias under
sustained acceleration; row B's bias compensation holds).

**What §3 missed:** rotor drag. The nominal plant's drag (0.78 1/s) at the T = 15 cruise speed exceeds the reference's
peak acceleration; with ωn = 1 it becomes a ~0.18 m lag at every T. The lead only helps once drag is compensated;
τ = 0.15 s is best at every T (a fixed inner-loop delay, ~ the motor lag).

**ADOPTED tracking law (option 2):**
- Teacher (privileged) AND the model-based rivals (row B, row A, LQI): `a_ff = a_ref(t+τ) + k_d·v_ref(t+τ)`,
  τ = 0.15 s, k_d = the airframe rotor-drag constant (true plant for the teacher; the nominal airframe constant for
  rivals — eq-info, not privileged). The p and v error terms stay at time t.
- WNN: the `ar_x, ar_y` input rows read **a_ref(t+τ)**, same τ — information parity with the rivals (it is the same
  host table read 150 steps later). This supersedes D4 for the first arm. The student's tilt-reference law (D2) uses
  a_ref(t+τ) too, **without** a drag term (airframe constant = model; the WNN stays model-free and learns drag).
- Firmware PID: as-is (D10), no ff, no lead.
- Design ambiguities resolved in the probe and kept: collective ff for tilt only (a_z = 0 in n; altitude PD stays
  additive, no double count); under the clamp n = (g + a_z)/(cos φ cos θ); metric window (t_r, t_r + 4T] half-open;
  "nominal" = no perturbation draws (factors 1, nominal mass, noise ×1, mocap, real lag/drag), not the CTRL-83 `nom` cell.
- ABI: tracking = controller ABI 78 (77 reserved for CTRL-88 part 2; whichever merges first takes 77).

## Amendment 2 — exact attitude map everywhere, one 40° clamp, Phase A notes (Luiz 01/12/2026)

Rule: do what the literature does. Source: `docs/papers/tracking_attitude_ref_and_tilt_limit.md` (survey, 01/12/2026).
Every model-based tracking controller in it builds the reference attitude with the EXACT thrust-vector map
z_B,des = a_des/‖a_des‖ (Mellinger-Kumar 2011, Lee 2010, Faessler 2018, Sun 2022, Crazyswarm, the Crazyflie firmware
Mellinger / Lee / Brescianini). The small-angle form appears only in near-hover designs (the stock CF PID, L16). No
paper uses a 30° tilt limit: geometric and RL tracking are unconstrained by tilt, and the only fixed limit is the CF
PID's ±20° per axis. Our 40° clamp does not bind at the 34.9° nominal T = 3.5 peak. No tracking paper reports an
attitude error, so **attitude error (G5 err / steady) is OUR secondary metric, with no literature comparator. The
headline is position RMSE (3-D, xy) and MED.**

Changes (controller ABI 78, branch `ctrl101-tracking`):
1. **G5 reference under tracking = the exact map.** pitch = atan2(a_x, g + a_z), roll = asin(−a_y/n) (a_z = 0), on
   a = a(t+τ) + k_d·v(t+τ) + ωn²·e + 2ζωn·ev, clamped at the tracking clamp. It is built as an f32 quaternion straight
   from the thrust vector (only + − × ÷ √ copysign, `controller/track_g5.rs`), and the Metal twin
   (`track_g5_quat`, strict FP) is bit-identical (`ctrl101_metal_tests`). The error then goes through the shared
   normalise + acos, which has aggregate parity like the hold G5. **The §8.2(d) requirement "G5 bit-identical on a
   zero table with tracking ON" is dropped (it was over-strict):** under tracking the reference is the exact map,
   not the hold law's linearisation. Tracking OFF is unchanged bit for bit (flag-off pins + the 35-unit
   l2bnmp_mocap s1 all-in read).
2. **Student tilt-reference law (D2), tracking branch = the exact map**, g the only constant, no drag (the WNN stays
   model-free): pitch = atan2(a_x, g), roll = atan2(−a_y, √(a_x² + g²)), with a = (ar + ωn²·e) + 2ζωn·ev (no ar
   for the TR−a arm). atan2 = the bit-exact `atan2_det` (CPU == Metal). The hold branch is untouched.
3. **One clamp for every tracking row: 40°.** That covers the teacher, row A / B / B88, LQI, the derived-outer PID
   diagnostic, the student's law (`--track-max-tilt-deg 40` in training) and G5. The T0 control (a hold genome whose
   law was built at 30°) is read with a TEST-TIME override, `track.py --track-tilt-clamp-deg 40`
   (`wnn.control.tracking.tilt_clamp_override`). The default is the genome's own clamp, so nothing else changes. The
   override is recorded in the cache (`student_tilt_clamp`) and its file name (`__clamp40`). The exception is the
   firmware position PID (Phase B, as-is, ±20°).

Phase A implementation notes (where §1-§10 / Amendment 1 were wrong or ambiguous):
- **G5 form.** Phase A first used the LINEARISED tracking law for G5 to satisfy §8.2(d). That over-tilts the exact map
  by about 5° at the T = 3.5 peak. Superseded by change 1 above.
- **Tail-relative slots.** The tracking rows sit at the layout's very tail (§2.1). Every block that indexes back
  from the tail therefore subtracts the tracking rows (`trk_tail`, CPU + Metal): the cascade blocks, the bias
  predictor, the yaw trim / feed-forward.
- **Teacher on hold episodes.** With tracking ON, the hold-kind training episodes (zero table) also fly the tracking
  law (exact map + collective ff), not the hold small-angle law. That keeps one teacher law per run.
- **Collective-ff anchor.** It is the NOMINAL hover pwm, also for the privileged teacher (which uses the TRUE drag
  k_d).
- **T0 control clamp.** The T0 control's student law keeps its genome's 30° unless the read passes the override.
  Resolved by change 3.
- **"Nominal".** `track.py --cell nom` is the CTRL-83 `nom` cell (sensor noise ×1 + its weather). Amendment 1's
  "nominal" (no perturbation draws at all) exists only in the Stage-0 probe.
- Further Phase A deviations:
  - GA-search folds start from hover with the ramp, because the scorers' ICs carry no initial horizontal velocity;
    at-speed starts are trainer-only.
  - `--track-test` is parsed but the TEST read runs through `logs/controller/ctrl101/track.py`, not phased_ga's
    held-out report.

Follow-ups from the pre-deploy review (GO, 0 blockers):
- **Finding 2 (open, documented).** A randomised GA-search fold crosses PyO3 as a DENSE per-step f32 table: episodes ×
  (steps + 1 + lead) × 6 floats (`track_fold_tables`), once per pool call. At the 2 s base horizon this is about
  100 × 2151 × 6 × 4 B = 5 MB per call, which is fine. It grows linearly with the horizon: a 60 s (lap-length)
  tracking recipe would push about 150 MB per call, and a 4-lap T = 15 fold near the u32 indexing cap (which is now
  refused, finding 1). This gates long-horizon tracking recipes only. The fix is to pass the per-episode reference
  PARAMETERS (T, φ0, d, ψ_r, ramp, 5 floats per episode) and build the rows in Rust (CPU), or in the kernel from a
  per-episode table built host-side in Rust (Metal). Not needed for the 2 s / 10 s recipes.
- Fixed: finding 1. The lead is bounded (MAX_LEAD_S 1 s, MAX_LEAD_STEPS 10 000), and the row and float counts are
  checked (no wrap, u32 for the kernel) in `lead_steps`, `from_flat`, `ScorerRef::from_kwargs`,
  `track_reference_table` and `track_fold_tables`.
- Fixed: finding 3. Python asks Rust for every lead and step count (`track_lead_steps`, `track_step_count`:
  half away from zero); it no longer uses Python's half-to-even `round()`.
- Fixed: finding 4. `scripts/export_controller_c.py` refuses a genome with `obs_vel_err_xy` / `obs_acc_ref_xy`.
