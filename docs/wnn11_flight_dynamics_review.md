# WNN-11 — Flight-dynamics review of the feature-specialised-neuron design

Reviewer: flight-dynamics specialist, 09/12/2026. Read-only review (no source edits, no process touched).
Reviews `docs/wnn11_feature_specialised_neurons_design.md` (FSN) against the plant as implemented and the
TRPL2H5OTB10 (OTB10) recipe. Every frame is named; every number is from code or from a measured file cited inline.

## 0. Ground truth this review is built on (what the T bank actually reads)

OTB10 recipe (`logs/controller/ctrl48/..._trpl2h5otb10_full_s1.out` `[argv]`): CTBR, outer loop 100 Hz over the
firmware rate PID at 500 Hz, delta law `--delta-leak 0.7 --delta-max 0.6`, T range 0.25, `--alt-integral pi`,
`--anchor-mass nominal`, `--bits-per-feature 10`, quantile ladders on the flown regime, mocap
(`--alt-sensor-noise 0.001 0.01` = sigma_alt 1 mm, sigma_vz 0.01 m/s; 10 ms delay; 100 Hz ZOH; 7 % drop), L4C
(accel sigma 0.126 m/s^2 per sample, `training.py` `_L4_ACCEL_SIGMA`; per-motor wear +-20 %), `obs_pwm=off`.
Each output neuron sees the current frame only (`sn=0`, no full window), so "unit" = one feature row.

The seven T-family rows, with their real ladders (cuts from `logs/controller/ctrl116/diag/satobs_l2bnmp_mocap_trpl2h5otb10_s1.json`)
and saturation (share of samples past the outermost cut, s1/s2/s3):

| row | what it is (frame, units) | source | ladder (10 cuts) | past, hold | past, T=3.5 |
|---|---|---|---|---|---|
| `alt_err` | **PI-shaped**: e + (w/4)·I, e = z_ref − z_meas, WORLD z up, m; w = 2 rad/s (`position_score.rs` alt_omega_n), I clamp 0.4g/k_i ⇒ the I part alone can reach 0.98 m | `altitude_integrator.rs::shape`, `cpu_score.rs:500` | −0.36 … +0.40, step ~0.08 m | 0.1 / 0.0 / 3.1 % | 2.4 / 0.1 / 6.1 % (s3 p01 = −1.06 m) |
| `vz` | measured vz, WORLD up, m/s (raw, never shaped) | `pos_sensor.rs` m[5] | −0.127 … +0.122, step ~0.02 m/s (~2 sigma_vz) | 11 / 7 / 36 % | 34 / 35 / 41 % |
| `vz_o` | outer twin, SAME scalar as vz | `tail_extra.rs`, `outer_twins.py` | +-0.159 … +-0.7 log, constant inside +-0.159 | 0 % | 0-0.2 % |
| `acc_z` | **BODY** z specific force (support force, +g at hover), m/s^2 | IMU | 9.62 … 10.77; inner steps 0.05-0.07 m/s^2 = **0.5 sigma_accel** | **38 / 24 / 60 %** | **57 / 61 / 61 %** (p50 10.6-10.7, p99 13.2-13.4) |
| `coll_cmd` | the **per-episode constant** collective anchor = nominal hover·(1+c), c ~ U(+-0.1); NOT the current collective | `stage1.rs::collective_pwm`, the same value as `set_collective_anchor` | 0.636 … 0.753 pwm | (episode constant) | (episode constant) |
| `ar_x`, `ar_y` | a_ref(t+0.15 s), **WORLD** xy, m/s^2; figure is rotated per episode (`--track-rotate`) | `track_obs.rs` | log ladder +-0.1, 0.23, 0.71, 2.15, 6.5 | ≡ 0 | 0 % past, but **27 % (x) / 39 % (y) of samples sit in the single bin (2.15, 6.5]** per side |

Two facts that the design's altitude list (open question 4) gets wrong: there is **no altitude-integral row** (the
integral is folded into `alt_err` by the pi shaping), and **`coll_cmd` is not the collective the T bank is producing**
(with `obs_pwm=off` the student never observes its own current collective; `acc_z` is its only proxy, through the
50 ms motor lag).

Thrust demand on the figure-8 (`ref_traj.rs`: 2 m x 1 m, z_ref constant, yaw_ref 0): a = w^2·[cos, 2·sin 2] ⇒ at
T = 3.5 s |a| peaks at 6.44 m/s^2 (ar_y p99 = 6.44, matches), required specific force f_req = sqrt(g^2 + |a|^2) peaks at
11.73 m/s^2 (+19.6 % of g, tilt 33°), mean ~11.0 (+12 % DC); the oscillating part is at 2w and 4w (periods 1.75 and
0.88 s at T=3.5). Launch: anchor = nominal hover·(1+c) on a plant with mass +-15 % and per-motor wear +-20 % ⇒ the
t = 0 specific-force error is (1+c)^2·(k_eff/k_nom)·(m_nom/m) − 1, i.e. up to roughly +-40 %: of which `coll_cmd`
explains the (1+c)^2 part (+-21 %), and the rest (mass, wear = "T/W of the unit") is observable only through `acc_z`.

## 1. The definitive T-bank (collective) feature list and quanta

Quantum rule used: the smallest number of a unit's cuts whose spacing is (a) >= ~2 sigma of that row's noise (finer bits
flicker and only fragment addresses) and (b) <= the control-relevant step, expressed as the commanded vertical
acceleration a single bin edge changes (the teacher's own law: az = w^2·e_eff − 2·zeta·w·vz, w = 2, zeta = 1).

| unit | q (of 10) | justification | magnify? |
|---|---|---|---|
| `alt_err` | **6** | Noise negligible (1 mm vs 80 mm steps), so every cut is real information. It is the P term AND carries the integral trim (hold p50 is +0.15-0.17 m on s1/s3 = trim, not error). q=6 ⇒ ~0.13 m bins ⇒ 0.5 m/s^2 of az per edge (5 % g); q=10 would be 0.32 m/s^2. Highest-value altitude unit. | **yes** (the one to magnify) |
| `vz` + `vz_o` (ONE merged unit, 20 levels, see §5.1) | **8 merged** (≈4 inner + 4 outer, or vz 4 + vz_o 4 if kept split) | D term (4 m/s^2 per m/s). Inner cuts are 2 sigma_vz apart: all 10 would read noise; 4 inner ⇒ ~0.06 m/s = 6 sigma, 0.25 m/s^2 per edge, sign included. The twin carries 34-41 % of T=3.5 samples (the climb/sink runaway range), so it needs its own share: 2 cuts per side (e.g. +-0.23, +-0.48). | yes |
| `coll_cmd` | **4** | Episode constant; matters only before the integral has wound up (~1/(k_i-ish) ≈ 2 s = exactly the launch half of the crashes). One cut step 0.012 pwm = 3.4 % thrust; q=4 ⇒ ~10 % thrust bins. More does not pay: the integral absorbs the rest. | no (moderate) |
| `acc_z` | **3** | Noise-limited: inner cuts 0.06 m/s^2 apart = 0.5 sigma; useful resolution starts at ~2 sigma = 0.25 m/s^2 ⇒ 3 stratified cuts (≈9.71 / 9.95 / 10.4). Its real problem is RANGE (57-61 % of T=3.5 samples above 10.77 m/s^2, 24-60 % even in hold/launch): more bits inside the ladder buy nothing. | **NO — do not magnify; fix its range (§5.3)** |
| `ar_x`, `ar_y` | **2 each, outer levels only (+-2.15)**, and always TOGETHER | Thrust needs |a|^2 = ar_x^2 + ar_y^2 (rotated figure ⇒ magnitude split across x/y arbitrarily): f_req − g ≈ |a|^2/2g = 0.03 m/s^2 at 0.71, 0.23 at 2.15, 1.95 at 6.5. The six inner cuts (+-0.1/0.23/0.71) are thrust-irrelevant; the one useful cut is +-2.15 and the ±6.5 cut is the clamp (ar_x never crosses it). Stratified level choice would mostly pick useless inner cuts (§5.4). | **NO — not until the ladder/feature is fixed** |

**Yes, ar_x/ar_y belong with altitude** — but as a pair and only through their outer cuts. Physics: with the
thrust-vector map the student's own `roll_err`/`pitch_err` already use (`tilt_ref_err.rs::tilt_ref_track`,
a_cmd = ar + w^2·e + 2·zeta·w·ev), the collective must deliver f_ref = ||a_cmd + g·z_hat|| = sqrt(a_x^2 + a_y^2 + g^2)
(BODY z thrust along the commanded axis). A static RAM lookup can only compute that magnitude from a neuron that holds
both ar_x and ar_y. Today's T neurons hold both in 94-97 % of neurons but at ~3 random levels each, i.e. mostly the
irrelevant inner ones.

Redundancy flags: `vz`/`vz_o` are the same scalar (merge, §5.1 — not two correlated features). `alt_err` and
`coll_cmd` overlap only in steady state (both encode trim once the integral has wound up), not at launch. `alt_err`/`vz`/
`acc_z` are P/D/DD of one coordinate — not redundant.

Cross-family rows the T bank should be allowed to prefer (via the cross budget, not the family): `roll_err(_o)` with
`ar_y`, `pitch_err(_o)` with `ar_x` (§2, the tilt-error/vertical coupling).

## 2. Physics coupling table (prefer-together groups per bank)

Names are `feature_layout.py` names; `X*` = X merged with its outer twin `X_o` (§5.1). H/M/L = high/medium/low.
Note: for every H pair marked "x / x-dot", the two rows are (for a stationary signal) **uncorrelated** — they must come
from physics, a trace correlation will not find them (§4).

**T bank (collective; BODY-z thrust)**

| group | members | strength | mechanism |
|---|---|---|---|
| T1 vertical PD | `alt_err` – `vz*` | H (x / x-dot) | az = w^2·e_eff − 2·zeta·w·vz |
| T2 thrust state | `vz*` – `acc_z`; `acc_z` – `coll_cmd` | H | acc_z is the only observation of delivered thrust; acc_z vs the anchor at launch identifies the unit's T/W error |
| T3 turn feed-forward | `ar_x` – `ar_y` – `acc_z` | H (`ar_x`–`ar_y` must co-occur) | f_ref = sqrt(g^2 + |a|^2) vs delivered f |
| T4 trim | `coll_cmd` – `alt_err` | M | anchor offset (1+c)^2 vs the integral in `alt_err` |
| T5 tilt error | `ar_y` – `roll_err*`; `ar_x` – `pitch_err*` | M (H at T=3.5) | vertical = f·cos(theta): d/dtheta = −f·sin theta; at 33°, a 0.15 rad error = ~1 m/s^2 of vertical error, sign set by the bank direction. roll_err is 56-68 % past +-0.158 rad at T=3.5 |
| T6 | `alt_err` – `ar_*` | L-M | DC turn deficit (+12 % g mean) shows up in `alt_err` before the integral absorbs it |
| — | `e_*`, `v_*`, `ev_*`, `abp_*`, `gyro_*`, `acc_x/y` | L | enter thrust only through |a_cmd| (dominated by ar) or coning transients |

**p bank (roll rate cmd, BODY x; q bank is the mirror: pitch_err*, gyro_y*, pitch_i*, acc_x*, e_x, v_x, ev_x, ar_x, abp_p)**

| group | members | strength | mechanism |
|---|---|---|---|
| P1 attitude PD | `roll_err*` – `gyro_x*` | H (x / x-dot) | p_cmd from angle error, rate as damping/lead under 50 ms lag + 10 ms delay |
| P2 attitude PI | `roll_err*` – `roll_i*` | H | bias/wear rejection (MPCOF's offset-free role) |
| P3 feed-forward | `ar_y` – `gyro_x*`; `ar_y` – `roll_err*` | M | roll_err already contains ar_y (tilt_ref_track); ar_y's 0.15 s lead adds the reference roll RATE |
| P4 outer state | `e_y` – `v_y`; `ev_y` – `v_y` | M (x / x-dot) | position PD components (already folded into roll_err; useful only where roll_ref clamps at max tilt) |
| P5 drag / velocity | `acc_y*` – `v_y` | M | BODY specific force y ≈ −k_drag·v_body,y (rotor drag 0.78): same information in two frames; ±yaw caveat |
| P6 estimator bias | `abp_r` – `roll_err*` | M | roll_err is measured against target + abp; abp tells how much of it is estimator bias |
| P7 (roll only) | `ar_x` – `roll_err*` | L | roll_ref = atan2(−a_y, sqrt(a_x^2 + g^2)) depends on a_x; pitch_ref does not depend on a_y |
| cross | `acc_z` / `coll_cmd` | L | available horizontal force = f·sin(theta) |

**r bank (yaw rate cmd, BODY z)**

| group | members | strength | mechanism |
|---|---|---|---|
| R1 | `yaw_err` – `gyro_z` – `yaw_err_i` | H | yaw PI-D (already emergent: 6.7 b each, W/R 0.10) |
| R2 heading kinematics | `gyro_y*` – `ar_y` (bank angle) | M at T=3.5, L in hover | holding psi-dot = 0 in a bank needs r = −q·tan(phi): at phi = 33° r must track −0.65·q |
| R3 wear torque | `acc_z` / `coll_cmd` | L-M | with +-20 % per-motor wear the yaw drag torque changes with collective |

## 3. Default quantum for non-altitude features (p/q/r)

- **p/q: q = 2** for every plain unit (`e_*`, `v_*`, `ev_*`, `ar_*`, `abp_*`, `acc_x/y` source-only). One cut is a single
  threshold (sign-like); 2 is the minimum that grades a feature, and equals today's mean (1.66).
- **p/q twinned core units, merged (§5.1): q = 4 merged** (2 inner + 2 outer) for `roll_err*`, `gyro_x*`, `roll_i*`, and
  mirrors; `acc_y*`/`acc_x*` q = 3. A p/q generalist at these quanta is ~25 bits — inside the 24-floor/32-cap budget.
- **r: q = 6 for `yaw_err`, `gyro_z`, `yaw_err_i`** — i.e. today's emergent r neuron. With default 2 the FSN sampler
  would add unrelated units to r neurons and change the r bank, which is not what arm 1 tests; this would confound the
  altitude attribution. Leave r at status quo (or exclude r from FSN in arm 1).
- For zero-referenced rows (`ZERO_REFERENCED`) the quantum must be **sign-symmetric**: include the innermost cut on
  each side of 0 first, then mirror (§5.5). For a thermometer error row the sign is the most valuable single bit.
- Noise floor: `roll_err` inner cuts (+-1.4 mrad, +-3.5 mrad) are at or below the Mahony estimate's noise under L4C;
  `gyro_*` inner cut 0.026 rad/s is ~2.4 sigma_gyro. Stratified selection at q=2-4 naturally skips the innermost ones.

## 4. Open question 5: physics-only or physics + trace dependence for arm 1?

**For traces (DAgger records).** They see the regime actually flown, including the closed-loop agile manifold at T=3.5
and the teacher-induced structure (e.g. the controller keeps `alt_err` and `vz` on a sliding surface; ar and acc_z
co-vary through the thrust feed-forward). They can reveal couplings the table above misses (e.g. the trim coupling
`coll_cmd`–`alt_err` that only appears per episode).

**Against traces — physics arguments, in order of weight.**
1. **The statistic is wrong for control couplings.** For any stationary signal, x and x-dot are uncorrelated
   (E[x·x-dot] = d/dt E[x^2]/2 = 0). So |Spearman| scores the most important pairs — `alt_err`/`vz`, `roll_err`/`gyro_x`,
   `e`/`v` — near zero. Likewise `ar_x`/`ar_y` on a figure-8 are orthogonal harmonics (w and 2w), uncorrelated, yet
   they must be in one neuron for |a|. Correlation measures redundancy; a control law needs interaction.
2. **Closed-loop contamination.** A good loop regulates its error rows toward constants, which destroys their
   correlation with everything; a poor loop's dominant mode (e.g. the current controller's own limit cycle) inflates
   correlations that describe its failure, not the plant.
3. **Regime under-sampling.** The failing regime (saturated `acc_z`/`alt_err`, high-T/W launch) is rare in OTB10's own
   records; the trace table is weighted toward what OTB10 already does well.

NMI on the thermometer codes fixes (1) only partially (x / x-dot dependence is an amplitude ring, diluted by pooling
episodes of different amplitudes).

**Recommendation: arm 1 = physics-only (`--fs-corr domain`)**, with the table of §2. Make the choice testable instead
of argued:
- P1b computes three trace tables on the same records: |Spearman|, NMI, and a **label-aware synergy** per bank,
  I(f_a, f_b ; y_bank) − I(f_a ; y_bank) − I(f_b ; y_bank), with y_bank = the DAgger teacher label of that bank (the
  records carry it). Synergy is the quantity that says "these two must share a neuron".
- Gate (no flight cost): the physics H pairs of §2 must rank in the top quartile of the synergy table. If they do,
  a later `mix` arm uses synergy, not Spearman. If Spearman ranks T1/P1/T3 low (predicted), that is the documented
  reason it is never used.
- Only then fly `otb10fs_mix` vs `otb10fs`, paired, same seeds, whole vector (the offline-probe lesson stands: the
  data only sets a prior; the closed-loop scorer decides).

## 5. Physically wrong or risky in the design (altitude loop first)

**5.1 Outer twins must be merged with their source into ONE unit (design §3 says "OT rows are their own units").**
`vz` and `vz_o` are the same scalar, and the twin's cuts lie strictly outside the source's (m_1 = C·r > outer cut), so
the union is one monotone thermometer of 20 levels in a static order: [twin negative h, source 10, twin positive h].
As two units the design (a) overstates the reachable bound ((c1+1)(c2+1) instead of c1+c2+1), (b) splits one feature's
quantum arbitrarily and (c) needs a correlation entry for what is an identity. Applies to gyro, att, atti, acc and vz.
The builder should assert m_1 > the calibrated source outer cut per run (holds on OTB10: vz 0.159 > 0.122,
roll_err 0.201 > 0.158).

**5.2 FSN cannot fix rows that saturate, and the altitude rows saturate exactly in the crash regime.** A climb or
sink runaway puts `alt_err` past ~0.4 m (crash = 1 m; the teacher's PD keeps commanding up to w^2·e = 4 m/s^2 at 1 m;
the student's input freezes at 1.6), `acc_z` past 10.77 m/s^2 and `vz` past its inner ladder: every severity maps to the
same address. Also the pi shaping lets the integral consume up to ~1 m of `alt_err`'s ±0.4 m range on a high-trim
unit. Quanta add resolution inside ladders; they do not add range. Risk: arm 1 nulls for a reason unrelated to wiring.

**5.3 `acc_z` is mis-ranged for tracking and for launch, and the OT mechanism cannot fix it as is.** 57-61 % of T=3.5
samples and 24-60 % of hold samples (launch transients: p01 7.7, p99 11.7-12.2) are outside 9.62-10.77 m/s^2; inner
cuts are 0.5 sigma apart. The `acc` twin group covers only acc_x/acc_y, and `OuterTwins` mirrors its ladder around 0,
which is wrong for a row whose operating point is +g. This is the likely mechanism behind "higher-T/W units crash at
launch": a unit with >~10 % excess specific force is indistinguishable from one with 30 % (both read "≥10.77"), while
its vertical loop gain (b_z = 2g/pwm_hover, higher for high-T/W) is also higher. **Raised, not fenced (Rule 6b):** an
offset-centred `acc_z` extension (e.g. 10.8→13.5 and 9.6→7.7) or an `acc_z − g` row with a centred ladder. This is a
layout change: consumers that move together are `feature_layout.py` (FAMILY, ZERO_REFERENCED, blocks), `outer_twins.py`
(group + centre), `controller/tail_extra.rs` + the Metal twin, calibration ladder rules, `arch_shape_from_spec` /
`prefix_factor` (feature count), `export_controller_c.py`, `tests/controller_feature_layout.py`, the satobs/diagnostic
name lists, and the new `feature_quanta.py`.

**5.4 Per-unit quantum and "Stratified" level choice are the wrong granularity for `ar_*`.** The same unit needs all
levels in p/q (tilt feed-forward is ~linear in a at small a) but only the outer levels in T (thrust ∝ |a|^2). Make
`quantum` and a level preference **per (bank, unit)** (the RF already knows the bank), with a level policy
{Stratified, Outer, SignSymmetric}. Better still, raise a T-bank row that is the third component of the thrust-vector
map the student already uses for roll/pitch: f_ref = sqrt(a_cmd,x^2 + a_cmd,y^2 + g^2) (or f_ref − acc_z). It uses
only g and rows the student already reads — the same precedent as `tilt_ref_track` (Amendment 2) — so it is not an
observer/MPCOF part, but it is a separate lever and must not ride in the FSN arm.

**5.5 Random-phase Stratified at small q can drop the sign bit of an error row.** q=2 of 10 with phase 0 picks cuts
0 and 5 = (−0.127, +0.011) on `vz`: fine on one side, blind on the other. Rule for `ZERO_REFERENCED` units: always
include the innermost cut on each side, then mirror.

**5.6 Name hygiene in the design.** "z_err", "alt_integral" and "alt integral" (§3 and open question 4) are not rows;
the rows are `alt_err` (pi-shaped), `vz`, `vz_o`. `coll_cmd` is listed as an altitude candidate "?": it is one, but
as a per-episode anchor, quantum 4, not 5.

**5.7 Attribution risk: "altitude-dominated" does not mean "T bank at fault".** With `roll_err` 56-68 % past its
source ladder at T=3.5, an attitude error alone moves vertical acceleration by ~1-2.5 m/s^2 (T5). Before arm 1, a
cheap discriminating diagnostic on the existing track traces (truth, WORLD z): split the vertical acceleration error at
crash onset into (f − f_ref)·cos(theta) (thrust magnitude: T bank) and f_ref·(cos(theta) − cos(theta_ref)) (tilt: p/q
banks), and record the crash sign (climb vs sink) against the unit's mean motor wear. If the tilt term dominates,
magnifying altitude in T is the wrong lever. (Run mechanics: `controller`.)

**5.8 What is right in the design.** Concentrating bits on few correlated units (address density on thermometers),
the derived role, pad-left convention and one combined RF+FSN projection are physically sound; the BODY/WORLD
caveats of `feature_layout.py` still hold at |yaw| small, which the yaw loop maintains on the figure-8 (yaw_ref 0).

## Files

- `/Users/lacg/wnn/docs/wnn11_feature_specialised_neurons_design.md` (reviewed)
- `/Users/lacg/wnn/docs/wnn11_connectivity_diagnostic.md`
- `/Users/lacg/wnn/src/wnn/control/feature_layout.py`, `/Users/lacg/wnn/src/wnn/control/outer_twins.py`
- `/Users/lacg/wnn/src/wnn/ram/strategies/accelerator/controller/altitude_integrator.rs`, `stage1.rs`, `cpu_score.rs`,
  `episode_regime.rs`, `pos_sensor.rs`, `tilt_ref_err.rs`, `ref_traj.rs`, `controller.rs` (compute_features vertical block)
- `/Users/lacg/wnn/logs/controller/ctrl116/diag/satobs_l2bnmp_mocap_trpl2h5otb10_s{1,2,3}.json` (ladders, saturation)
