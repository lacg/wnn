# 3-D position precision: TWTM vs MPCOF (plain and alt-integral) vs SF-PPO (diagnosis, 13/12/2026)

READ-ONLY diagnosis (flight-dynamics) for Luiz's question of 12/12. No code, training or table-script change.

**Question.** Why is SF-PPO (PPO, SimpleFlight reward, no teacher) so much more precise in x, y and z? What is the
3-D gap of our WNN tracking base TWTM made of, and what is MPCOF's? Answered on the figure-8 track and on the all-in hold.

**Sibling work.** This extends `docs/ctrl148_tracking_precision_gap.md` (CTRL-148: xy, unit 99990101) to z and to
3-D, to the hold, and to survivorship. It does not redo what CTRL-148 settled:

- the WNN's xy error is a shrunken figure (gain 0.73-0.87), a position-loop deadband from the input ladders (arm A1);
- the residual xy bias is 6-11 cm (arm A2).

The hold-attitude gap is another agent's question (`docs/ctrl_hold_attitude_gap_twtm.md`) and is not touched here.

**Frames and signs.** All errors are in the WORLD frame, e = ref − p, z = altitude (e_z > 0 means below the
reference). Yaw is the WORLD heading from the true quaternion.

**MPCOF comparator (Luiz, 13/12).** The primary MPCOF row is **B88 + alt-integral `pi`**, the TWTM teacher's own
altitude-integral law (CTRL-103 `+ai-pi` re-score). Plain B88 is kept beside it.

## Data

| What | Source |
|---|---|
| 35-unit numbers | Production caches `logs/controller/ctrl101/data/*__track_all+pos-mocap-087307d6[+ai-pi]_fig8_T*.json` (TWTM μ n=3, SF-PPO μ n=5) and the all-in hold caches `logs/controller/ctrl83/data/*__all+pos-mocap-087307d6__10s.json` |
| Track traces | TEST unit 99990101, eps 0-15, `all` cell, mocap. TWTM s1 and SF-PPO s1 are the CTRL-148 traces. New: SF-PPO s4, and B88+ai-pi through the row-B cargo probe (scratch `TRACK_DATA`; it reproduces the cached 0.116 / 0.168 m). Failing unit 99990125 at T = 3.5 s: SF-PPO s1 and TWTM s1. |
| Hold traces | All-in 10 s, eps 0-31, unit 99990101 for TWTM s1, SF-PPO s2 and s4, MPCOF B88 (cargo probe; it reproduces the cached hold pos 0.349 m). Unit 99990121 (an SF-PPO hold-fail unit) for TWTM s1 and SF-PPO s4. |
| Survivorship | Per-episode production tracking sinks (`track.score_pc`, unchanged) of SF-PPO s1..s5 on 12 TEST units (99990101 + 3k, 1200 episodes per seed per T), matched against TWTM s1..s3's per-episode fail-probe dumps (same scorer, all 35 units) on identical (unit, episode) = identical ICs and perturbations |
| Perturbation draws | Per episode, from the row-B fixtures: mass, unit wear, equal-thrust T/W. Plant lag, inertia and latency come from the Rust draws, read through the wheel's exported `disturbance_episode_seed` / `counter_rng_uniform`. |

Scratch scripts and YAML outputs are in `/tmp/ctrl_gap_xyz/`.

**Run conditions.** Nothing under `logs/` was written. Every run used `nice 15`, `RAYON_NUM_THREADS=2` and the CPU
scorer. The C148Q GA and IDS flow 7752 were never touched.

**Naming note.** The table column "MEDxy" (and the ABI-94 "MEDxyz") is a **mean** distance (Σ‖e‖/n), not a median.
Both are given below where traces exist. On these controllers they differ by 0-6 cm.

## 1. The 3-D gap on the track (35 units)

```
figure-8   row                  succ %  RMSE3   RMSExy  MEDxy   z-rms*  z share of MS*
T=15       MPCOF B88 + ai-pi    100.0   0.075   0.058   0.043   0.048   41 %
           MPCOF B88 (plain)     99.9   0.332   0.058   0.043   0.327   97 %
           TWTM  mu n=3         100.0   0.170   0.151   0.138   0.078   21 %
           SF-PPO mu n=5         93.1   0.033   0.025   0.022   0.022   43 %
T=5.5      MPCOF B88 + ai-pi     99.9   0.116   0.084   0.063   0.080   47 %
           MPCOF B88 (plain)     99.8   0.341   0.084   0.063   0.331   94 %
           TWTM                  99.9   0.241   0.224   0.205   0.090   14 %
           SF-PPO                91.8   0.049   0.044   0.039   0.023   21 %
T=3.5      MPCOF B88 + ai-pi     99.5   0.168   0.130   0.111   0.107   40 %
           MPCOF B88 (plain)     99.3   0.369   0.129   0.111   0.346   88 %
           TWTM                  99.3   0.300   0.279   0.252   0.110   13 %
           SF-PPO                91.0   0.099   0.090   0.080   0.042   18 %
```

\* z-rms = sqrt(RMSE3² − RMSExy²) of the success-conditioned means (approximate). Per-episode z RMS from the sinks
agrees: TWTM 0.06-0.12 m, SF-PPO 0.018-0.045 m.

**Against MPCOF + ai-pi, the WNN gap is xy, not z.**

- **xy:** TWTM is 2.6x / 2.7x / 2.1x MPCOF's RMSExy (0.151 / 0.224 / 0.279 m against 0.058 / 0.084 / 0.130 m).
- **z:** TWTM is within 1.6x at T = 15 s and equal at T = 3.5 s.
- **To SF-PPO:** the ratio is about 6x in xy and 2.5-4x in z.

## 2. Decomposition in x / y / z (unit 99990101, 16 episodes; m)

Same method as CTRL-148:

- **|b|:** the mean |episode bias|.
- **syn:** harmonics 1-6 of the figure period.
- **ap:** aperiodic, the rest.
- **j:** jitter, e minus its 0.2 s moving average.

RMSE3 and RMSExy are per-step RMS. MEDxyz is the mean |e3| (the ABI-94 definition) and med3 the true median.

```
T    row               RMSE3 MEDxyz med3 | x rms/|b|/syn/ap      | y rms/|b|/syn/ap      | z rms/|b|/syn/ap      | yaw std/|max| deg
15   MPCOF B88+ai-pi   0.100 0.071 0.060 | .039/.022/.012/.025   | .063/.054/.010/.021   | .056/.012/.025/.049   | 0.3 / 1.0
     MPCOF B88         0.445 0.444 0.442 | .039/.022/.012/.025   | .063/.054/.010/.021   | .426/.426/.005/.010   | 0.3 / 1.0
     TWTM s1           0.186 0.171 0.156 | .134/.050/.118/.032   | .102/.033/.085/.038   | .078/.005/.065/.041   | 0.3 / 1.0
     SF-PPO s1         0.028 0.027 0.027 | .012/.002/.011/.005   | .011/.003/.008/.006   | .023/.017/.002/.008   | 5.6 / 19.9
     SF-PPO s4         0.031 0.029 0.029 | .014/.001/.012/.006   | .012/.005/.008/.007   | .024/.019/.003/.008   | 3.3 / 19.5
5.5  MPCOF B88+ai-pi   0.148 0.096 0.077 | .056/.024/.019/.040   | .081/.065/.021/.033   | .093/.032/.031/.082   | 0.3 / 0.7
     TWTM s1           0.261 0.241 0.237 | .193/.058/.176/.041   | .153/.088/.107/.055   | .083/.013/.060/.052   | 0.3 / 1.2
     SF-PPO s4         0.043 0.042 0.041 | .025/.003/.024/.007   | .023/.006/.021/.007   | .024/.021/.007/.005   | 3.9 / 14.9
3.5  MPCOF B88+ai-pi   0.211 0.168 0.136 | .085/.038/.050/.047   | .118/.083/.042/.044   | .123/.053/.029/.106   | 1.9 / 3.1
     TWTM s1           0.296 0.269 0.255 | .244/.074/.214/.073   | .136/.038/.075/.100   | .087/.026/.052/.060   | 1.8 / 6.0
     SF-PPO s4         0.087 0.082 0.081 | .032/.011/.027/.013   | .065/.006/.062/.013   | .044/.038/.018/.005   | 5.7 / 16.7
```

Jitter is 3 mm or less for every row, so it is omitted.

### z: each controller's z error is a different thing

**MPCOF plain: a static mass offset.**

- Per episode, e_z is linear in the mass draw: slope 2.76 m per unit Δm/m, R² = 1.00. That is g/ω_z² with
  ω_z = 1.9 rad/s, the altitude PD's design ω = 2 (`altitude_pd.rs`).
- That is the whole 0.33 m (CTRL-148 §2).

**MPCOF + ai-pi: an integrator-convergence transient, then nothing.**

- z RMS per lap at T = 15 s: 0.111 / 0.002 / 0.002 / 0.002 m. At T = 3.5 s: 0.243 / 0.025 / 0.012 / 0.010 m.
- Its remaining z share (40-47 %) is all lap-1 settling of the mass offset. That is also why its med3 (0.060 m) sits
  far below its RMSE3 (0.100 m).

**TWTM: persistent and reference-locked.**

- z RMS per lap: 0.090 / 0.075 / 0.073 / 0.070 m at T = 15 s. It does not converge.
- It is not a mass offset: |bias| is 5 mm.
- It is not tilt-induced thrust loss either. At T = 15 s the tilt is only 2° (cos loss 0.06 %), and tilt explains R² ≤ 0.06.
- It sits on the figure harmonics: 2nd harmonic 0.058 m at T = 15 s, 1st harmonic 0.06 m at T = 5.5 and 3.5 s.
- A linear fit of e_z on the xy signals (ref, e_xy, v, v_ref, a_ref) explains R² 0.54 / 0.70 / 0.70 at T = 15 / 5.5 / 3.5 s. On unit 99990118 at T = 15 s it is 0.54.

**SF-PPO: a small static mass offset, no integrator.**

- Slope 0.11-0.12 m per unit Δm/m, R² = 0.99, i.e. ω_z ≈ 9-10 rad/s.
- It is the same mechanism as MPCOF plain, divided by (ω ratio)² ≈ 25.

**Mechanism of the TWTM z (an observability / connectivity fact, not physics): xy-to-collective crosstalk in the
receptive fields.**

- The thrust bank (output neurons 0-63, `controller.rs` decode `m*L..(m+1)*L`) draws 27-31 % of its sampled bits from
  xy translational features (e_x/y, v_x/y, ev_x/y, ar_x/y, abp_r/p) in all three seeds.
- Every T neuron touches at least one xy bit.
- The collective's address therefore changes with the figure phase, and the integrator cannot remove a phase-locked
  command error.

This is the WNN's z residual: about 7 cm against about 0.2 cm for MPCOF + ai-pi after convergence.

### xy

CTRL-148's finding stands: TWTM's xy is a gain shortfall (sync 0.12-0.21 m on x). With ai-pi, MPCOF's xy is unchanged:
gain 0.998 / 0.996 at T = 15 s, mostly bias (2-5 cm, no xy integral) plus aperiodic 2-5 cm.

SF-PPO's xy is about 1-2 cm at T = 15 s, with |bias| ≤ 5 mm. Its sync part grows only on y at T = 3.5 s (gain 1.16,
overshoot).

## 3. Why SF-PPO is precise: a stiff loop, not a different alphabet

**1. Outer-loop stiffness (the main difference).** The teacher law, which TWTM imitates and MPCOF flies, is
`a_des = ωn²·e − 2ζωn·v` with ωn = 1 rad/s, ζ = 1 (`position_loop.rs`, "default ωn = 1.0"). It is the student's G5
law `obs_tilt_ref_err = (9.81, 1.0, 1.0, 40°)`. `pos_omega_n` has no flag: `getattr(ec, "pos_omega_n", 1.0)`.

Measured stiffness:

- **SF-PPO, hold:** the xy closing rate on the hold approach is K = 4.1-4.2 1/s, against 0.26 for TWTM and 0.36 for MPCOF.
- **Fit of a − a_ref = Kp·e + Kd·ev:**
  - SF-PPO: ωn,xy ≈ 6 rad/s (R² 0.35), ω_z ≈ 8-10.
  - TWTM: 0.5 rad/s.
  - MPCOF: 0.7 rad/s.
- **Static rejection:** bias = δa/ωn². A 36x stiffer loop turns MPCOF's 5 cm xy bias into SF-PPO's ≤ 5 mm, and z
  does the same, as shown above.

**2. Continuous inputs.** SF-PPO reads raw floats: a 0.5 s, 10-point world preview Δp = p_ref − p, plus velocity,
R, u_prev and anchor (`mlp_obs.rs`, obs `preview:10:0.05:world,vel,rot,uprev,anchor`). It has no thermometer ladder,
so no CTRL-148 deadband.

**3. Not the action alphabet.** SF-PPO flies the same CTBR delta law and alphabet as the WNN (`ppo_env.rs`: "the same
controller path a scored MLP flies"). Both held setpoints are continuous (2300 distinct values per bank per episode).
SF-PPO uses far more rate authority: p setpoint up to ±4.2 against ±1.5 for the WNN.

**4. The reward.** `r = 5·exp(−d3)·(1 + up + spin) + 2·exp(−‖Δa‖)` (`ppo_env.rs`, SimpleFlight code verbatim).

- It rewards 3-D distance directly, including z.
- It has no heading term, only body yaw rate.
- Selection on this reward is what produces the stiff loop.

**5. Heading freedom buys no precision.** At T = 15 and 5.5 s, motor saturation is ≤ 0.1 % of steps for TWTM and
0.2-0.3 % for SF-PPO; p99 max-motor is 0.84-0.86 for both. Authority is not binding where the WNN's precision gap is
largest, so regulating heading is not what costs the WNN.

SF-PPO's heading drifts 13-21° per episode (yaw absmax up to 34°). That is the source of its err ≈ 36°: a different
task, not a precision lever.

## 4. Survivorship: matched episodes (12 units x 100 episodes, identical ICs and perturbations)

### RMSE3 on own survivors vs on matched episodes

Matched episodes are those where all 5 SF-PPO seeds AND all 3 TWTM seeds succeed: 1081 / 939 / 982 of 1200.

```
T     row        succ %(own)  RMSE3 own -> matched   RMSExy own -> matched   MEDxy own -> matched
15    TWTM s1-3  100          0.153-0.185 -> same     0.124-0.167 -> same     0.110-0.153 -> same
      SF-PPO s1   91.3        0.046 -> 0.046          0.040 -> 0.040          0.034 -> 0.034
      SF-PPO s2-5 98.2-99.1   0.026-0.035 -> 0.026-0.035 (<= 1 mm change)
5.5   SF-PPO s1   81.3        0.058 -> 0.058
      SF-PPO s2-5 96.6-98.8   0.042-0.057 -> 0.043-0.053
3.5   SF-PPO s1   87.9        0.113 -> 0.111
      SF-PPO s2-5 94.6-97.3   0.077-0.106 -> 0.075-0.102
      TWTM s1-3   99.2-99.9   0.298-0.305 -> 0.296-0.304
```

### Lower bound with every crash counted at its pre-crash window RMSE3

| T | s1 | s2-s5 |
|---|---|---|
| 15 s | 0.055 | 0.028-0.035 |
| 5.5 s | 0.077 | 0.046-0.058 |
| 3.5 s | 0.133 | 0.094-0.123 |

This is still 2.5-6x better than TWTM.

**Verdict: no survivorship inflation.** On matched episodes SF-PPO's precision moves by ≤ 4 mm. Its lead over TWTM is
unchanged: 5-6x at T = 15 s and 3x at T = 3.5 s.

**The failures are a separate robustness deficit of the same aggressive policy.** The episodes SF-PPO fails are not
harder for TWTM: its RMSE3 on them is 0.166-0.170 at T = 15 s and 0.298-0.313 at T = 3.5 s, about equal to its
RMSE3 elsewhere. TWTM fails 0-3 of them.

### Where SF-PPO fails (pooled over 5 seeds)

- **Seed:** s1 accounts for most of the failures (8.7 / 18.7 / 12.1 % at T = 15 / 5.5 / 3.5 s). s2-s5 fail 0.9-5.4 %.
- **Unit:** failures concentrate on weak-motor units. Unit 99990125 (motors 0.79 / 0.98 / 0.85 / 0.99) fails 15-18 %.
  Unit 99990134 fails 13-20 %.
- **T/W, at T = 3.5 s:** 11.8 % in the lowest T/W quartile [1.44, 1.61] against 2.8 % in the highest.
- **Mass, at T = 3.5 s:** 10.3 % in the heaviest quartile.
- **Lag, latency and inertia:** flat (no trend).

### Crash anatomy

**Track, unit 99990125, T = 3.5 s, SF-PPO s1:** 9 of 16 episodes crash.

- The crashes come at t = 6.4-7.8 s.
- In the 0.5 s before the crash, tilt reaches 70-127° and the motors are pinned at pwm 1.0. It is a flip at saturation, then a fall (e_z +0.2..+0.9 m).
- TWTM flies all 16 of these episodes, at RMSE3 0.26-0.32 m.

**Hold, unit 99990121, SF-PPO s4:** the lost episode flips at t = 0.61 s, during the 34-36° initial lunge (79° tilt,
T/W 1.49).

**Precision degrades only mildly where SF-PPO fails.** At T = 3.5 s its survivors' RMSE3 is 0.115 m in the lowest T/W
quartile against 0.090-0.100 m elsewhere; at T = 15 s the T/W quartiles are flat. Failures are discrete flips, not a
tail of bad tracking.

**Reading.** SF-PPO's precision is not bought by conditioning on survivors. It is bought by stiffness, and the same
stiffness flips weak or heavy aircraft at actuator saturation.

## 5. The all-in hold (10 s, displaced start; LIT pos = whole-episode mean |e3| over successful episodes)

**35-unit hold pos:**

- MPCOF B88 0.349 m;
- TWTM 0.152 / 0.198 / 0.169 m (s1 / s2 / s3);
- SF-PPO 0.038-0.047 m (pos_succ), with hold track-fail 1.9-12.2 %.

SF-PPO's hold fails correlate with the unit's weakest motor (r = −0.47). They sit on units 115 / 118 / 121 / 123 / 132.

**Traces (unit 99990101, 32 episodes; m):**

```
row          pos    = 0-1 s  + 1-3 s  + 3-8 s  + 8-10 s   (segment means)  settle<0.1m  window |bias| x/y/z   window med3
MPCOF B88    0.447    0.453    0.474    0.440    0.431                        9.7 s        .022/.043/.423          0.431
TWTM s1      0.169    0.431    0.300    0.103    0.074                        6.5 s        .074/.113/.033          0.106
SF-PPO s4    0.045    0.219    0.034    0.024    0.024                        0.68 s       .010/.015/.024          0.025
SF-PPO s2    0.041    0.198    0.030    0.022    0.022                        0.61 s       .011/.013/.021          0.023
```

On unit 99990121 the same pattern holds: TWTM 0.190, SF-PPO s4 0.040, settle 8.7 s against 0.69 s.

**Convergence profile.**

- |e_xy| at t = 0 / 0.5 / 1 / 2 / 3 / 10 s:
  - TWTM: 0.42 / 0.41 / 0.37 / 0.27 / 0.18 / 0.064 m.
  - SF-PPO: 0.42 / 0.13 / 0.04 / 0.01 / 0.01 / 0.01 m.
- Peak tilt in the first 2 s: TWTM 6°, SF-PPO 34-36°.
- Peak speed in the first 2 s: TWTM 0.18 m/s, SF-PPO 1.2 m/s.

### TWTM − SF-PPO gap on the hold pos (0.124 m)

```
0-3 s transient (approach speed = teacher wn)   0.074   60 %
3-8 s slow tail                                 0.040   32 %
8-10 s steady plateau (6 cm vs 1 cm)            0.010    8 %
```

The 6 cm steady xy plateau lies inside the e_x bin [0.055, 0.139] m that CTRL-148 identified, so it is the same
deadband.

MPCOF's hold number is about 0.42 m of mass-driven z offset. Its xy approach is as slow as TWTM's: same law, ωn = 1. A
hold trace of MPCOF + ai-pi was not run. Its integrator settles within the first figure lap (about 15 s), so on a 10 s
hold it would still be converging: expected, not measured.

## 6. What the gaps are made of

**TWTM against MPCOF + ai-pi (the comparator):**

- **xy shrink:** the CTRL-148 deadband (A1).
- **xy bias:** 6-11 cm, as in MPCOF (A2).
- **z crosstalk:** about 7 cm, phase-locked. MPCOF + ai-pi has 0.2 cm after convergence.
- **Hold approach:** identical (same ωn = 1 law). On the hold, TWTM already beats MPCOF (0.17 against 0.35 m) only
  because its alt integral removes the z offset.

**MPCOF (+ ai-pi) against SF-PPO:**

- **xy bias plus aperiodic error:** set by ωn = 1 rad/s (bias ∝ 1/ωn²).
- **z:** a lap-1 integrator transient.
- **Hold:** slow approach. SF-PPO's loop is roughly 6x stiffer in xy and 5x in z.

**What the gap is not:**

- not jitter or output quantization (shared CTBR alphabet; jitter ≤ 3 mm);
- not heading freedom (authority not binding at T = 15 / 5.5 s);
- not survivorship (matched episodes move ≤ 4 mm);
- not preview at slow T (at T = 15 s SF-PPO is 2.3x better than MPCOF in xy, where preview is irrelevant).

## 7. Ranked causes (one line of evidence each)

1. **Outer-loop bandwidth ωn = 1 rad/s of the teacher law (TWTM and MPCOF) against about 6 rad/s for SF-PPO.**
   Hold closing rate 0.26-0.36 against 4.1 1/s, settle 6.5 s against 0.65 s. This is 60-90 % of the hold gap and sets
   MPCOF's 2-6 cm xy bias.
2. **Input-ladder deadband (CTRL-148, A1 flying).** The figure shrinks at T = 15 s (gain 0.77-0.87). Hold plateaus at
   6 cm inside the [0.055, 0.139] m e_x bin.
3. **xy bias with no integral (A2 flying).** |bias| is 3-9 cm in TWTM and 2-8 cm in MPCOF + ai-pi. It is ≤ 5 mm in
   SF-PPO only because of cause 1.
4. **xy-to-collective receptive-field crosstalk (z for TWTM only).** e_z R² 0.54-0.70 on xy signals, 27-31 % of
   thrust-bank bits are xy. It is 13-21 % of TWTM's MS, about 7 cm, and does not decay with laps.
5. **Missing altitude integrator (plain MPCOF only).** Δz = 2.76 m · Δm/m, R² 1.00. It is solved by ai-pi and is not a
   WNN issue.
6. **Preview (0.5 s, 10 points) against a_ref at +0.15 s.** It matters only at T = 3.5 s; CTRL-148 rated it a
   secondary lever. Not tested here.

## 8. Levers for the WNN (each as one arm against TWTM sN, n = 3 paired)

These are model-free on the WNN side. Lever 1 changes the teacher's labels, which is the teacher-upgrade thesis, not
an MPCOF part inside the WNN.

**1. "Stiff teacher": raise the position-loop ωn of the teacher and the G5 law from 1.0 to about 2.5-3 rad/s
(ζ ≈ 0.8-1).**

- **Hypothesis:** the WNN inherits the teacher's 1 rad/s loop, so a stiffer teacher teaches a stiffer student.
- **Prediction:**
  - hold pos 0.17 → ≤ 0.10 m (approach settle ≤ 2.5 s);
  - track xy bias down roughly as 1/ωn².
- **Test:** hold pos, settle time and trk-stbl must not regress, especially weak-T/W units.
- **Cost:**
  - a new flag (`pos_omega_n` / `pos_zeta` exist only as a hardcoded `getattr(..., 1.0)` in `training.py`; the Rust already takes them);
  - a new lineage (the student's `tilt_ref_err` inputs change meaning).
- **Risks:**
  - the SF-PPO failure mode (flips at saturation on T/W < 1.6). Mitigation: keep the 40° tilt clamp and start at ωn = 2;
  - fairness: the MPCOF comparator flies ωn = 1. A stiffer-law MPCOF row should be scored beside it, or the paper must say the teacher law was retuned.
- **Overlap:** none with A1 / A2. It interacts with A1: a stiffer gain per error bin also shrinks the deadband effect.
  Fly it after A1 / A2 read out.

**2. "Collective receptive field": restrict the thrust bank's sampled bits to the z family (alt_err, vz, coll_cmd,
acc_z) plus tilt magnitude.**

- **Hypothesis:** z error is xy-phase aliasing in the collective's addresses.
- **Prediction:** TWTM z RMS 0.08 → ≤ 0.03 m (MPCOF + ai-pi level after lap 1), RMSE3 down 0.02-0.03 m, xy unchanged.
- **Overlap:** CTRL-45 receptive fields and WNN-11 feature-specialised neurons (WNN-11 arms NOT ADOPTED 11/12). This
  is a narrower, per-bank mask, not FSN wiring.
- Discuss before arming.

**3. Already flying, not duplicated:** A1 (deadband, `--input-outer-range`) addresses cause 2, and A2 (xy integral)
addresses cause 3. Cause 3's bias would also largely vanish under lever 1. If A2 fails, try lever 1 before an
integral variant.

**Out of scope:** copying SF-PPO's aggressiveness via PPO fine-tuning. It is not a WNN lever, and the evidence above
shows that its stiffness costs 2-19 % flips on weak or heavy airframes.
