# CTRL-148: the WNN to SF-PPO tracking-precision gap (diagnosis, 12/12/2026)

READ-ONLY diagnosis (flight-dynamics). No code or training change. Question (Luiz 12/12): the WNN now matches
MPCOF on the all-in read, so how do we close the gap to the SF-PPO precision on the figure-8?

## Data

- Production caches: `logs/controller/ctrl101/data/<k>__track_all+pos-mocap-087307d6_fig8_T<T>.json` (35 TEST units x 100 eps).
- Per-step traces: TEST unit 99990101, episodes 0-15, cell `all`, mocap sensor, all flown through the production scorer call.
  - **WNN TWTM s1:** `track.score_pc` with a tracer. Unit 99990118 was also traced at T = 15 and agrees to within 1 cm.
  - **mlptrsfr_s1:** the same call plus `score_mlp`.
  - **mpcofB row B88:** `probes/rival_trace.py mpcofB`. Traces are in `logs/controller/ctrl101/data/traceprobe/mpcofB-B88__all+pos-mocap-087307d6_T{15,5.5,3.5}_u99990101.npz`.
- All 16 episodes succeeded for every controller on this unit.
- All errors are in the WORLD frame, with e = ref - p.

Decomposition (scratch scripts `/tmp/ctrl148/{decompose,gain}.py`):

- **bias:** the episode-mean of e.
- **sync:** the part of the de-biased error that is locked to the reference. It is a least-squares fit on harmonics 1-6 of the figure-8 period.
- **aper:** whatever remains after removing bias, sync and jitter.
- **jitter:** e minus its 0.2 s moving average.
- **tau\*:** the pure delay that best aligns p(t) with ref(t - tau).
- **gain / phase:** p against ref at each axis's fundamental. That is the 1st harmonic on x (A = 1 m) and the 2nd harmonic on y (A = 0.5 m).

## 1. The xy error decomposition (unit 99990101, means over 16 episodes, m)

```
              T    rms    bias   sync   aper   jitter  tau*   gain x / y      ez mean / rms
WNN TWTM s1   15   0.168  0.061  0.146  0.052  0.000   0.14s  0.87 / 0.77     +0.00 / 0.08
              5.5  0.247  0.109  0.206  0.072  0.002   0      0.75 / 0.76     +0.01 / 0.08
              3.5  0.281  0.091  0.227  0.128  0.003   0      0.73 / 0.97     +0.02 / 0.09
MPCOF B88     15   0.078  0.062  0.016  0.035  0.000   0      1.00 / 1.00     per-episode offset +-0.8
              5.5  0.103  0.076  0.028  0.054  0.001   0      0.99 / 0.97     (std within an episode 1-6 cm)
              3.5  0.151  0.105  0.065  0.067  0.001   0      0.94 / 0.91
SF-PPO s1     15   0.017  0.005  -      -      -       -      0.99 / 0.98     -0.01 / 0.02
              5.5  0.034  0.011  -      -      -       -      0.97 / 1.01     -0.01 / 0.02
              3.5  0.070  0.023  -      -      -       -      0.99 / 1.15     -0.04 / 0.05
```

### What the WNN error is and is not

**It is a shrunken figure-8.** The dominant part of the WNN error is reference-synchronous (sync 0.15-0.23 m, about
75-85 % of the mean-square error), and it is a **gain shortfall, not a lag**:

- The WNN flies the figure at 73-87 % of its size, phase within about 10 degrees.
- A linear fit of e on (ref, v_ref, a_ref) explains 71-84 % of it, mostly through ref.
- The best pure delay is 0 at T = 5.5 and 3.5 s, because the 0.15 s lead feed-forward already removes the phase lag.

**It is not jitter.** Jitter is 3 mm or less, so high-frequency command quantization is not what we see.

**It happens even on the slow figure.** At T = 15 s the shrink is 13-23 %. There the acceleration demand is only
0.18-0.35 m/s^2, so this is not a dynamics or tilt limit. The error amplitude is about 12 cm on both axes, even though
their acceleration demands differ by 2x. That is the signature of an insensitive (deadband-like) position loop of about
0.1-0.15 m, not of a scaled feed-forward.

### Where the deadband likely comes from

The TWTM ladders (genome thresholds, 10 cuts per feature) have coarse bins exactly where the operating error sits:

- **Position error.** e_x has cuts at ... 0.055 | 0.139 | 0.354 m. Every error between 0.14 and 0.35 m reads as the same input.
- **Reference acceleration.** ar_x/ar_y have cuts at ... 0.71 | 2.15 | 6.5 m/s^2. At T = 3.5 s the x and y demands (3.2 and 6.4 m/s^2) fall in one bin.

Each of the 256 output neurons samples 24 of the 370 input bits, so the effective resolution is coarser still.

### How MPCOF and SF-PPO compare

**MPCOF has the same reference information as the WNN** (a_ref at +0.15 s, the same tilt law) and still reaches
gain 0.94-1.00. Its remaining xy error is mostly **bias** (6-10 cm, no xy integral).

**SF-PPO has gain of about 1 and almost no bias.**

## 2. MPCOF's 0.33 m RMSE3 is a z OFFSET, the missing altitude integrator

- In the MPCOF traces, z sits at a constant per-episode offset of -0.91 to +0.71 m (std within an episode 1-6 cm). It comes from the mass and wear draw of the `all` cell, and MPCOF has no integral in its altitude law.
- The cached `+ai-pi` re-score of the same row drops RMSE3 from 0.332 / 0.341 / 0.369 m to 0.075 / 0.116 / 0.168 m, with xy unchanged.
- The WNN flies `--alt-integral pi` (adopted with TRPL2), so its z mean is 0 (|mean| 2 cm or less). What remains is about 8 cm rms of integrator ripple, which is RMSE3 - RMSExy of about 8 cm at T = 15.
- SF-PPO's z rms is 2-5 cm.

## 3. Levers, ranked by evidence

Expected effects are for RMSExy at T = 15 / 5.5 / 3.5 s.

1. **Position-loop resolution: finer e_xy / ar ladders in the working band** (the 0.1-0.35 m and 2-6.5 m/s^2 bins, a
   CTRL-128-style ladder flag).
   - *Evidence:* the shrink holds at slow T and is about 12 cm on both axes. That is a deadband.
   - *Target:* gain 0.75 to at least 0.95, which removes most of the sync part: about 0.15 / 0.22 / 0.28 down to 0.08-0.12 m, i.e. MPCOF level.
   - *Cost:* low. Flag-level, the feature count is unchanged, so the `arch_shape_from_spec` prefix is unaffected.
   - Model-free.
2. **xy integral feature** (pos-error integral, the xy twin of `alt-integral pi`).
   - *Evidence:* bias is 6-11 cm, about 15-20 % of the mean-square error, in both the WNN and MPCOF. The z integrator already removed the same class of error in z.
   - *Cost:* medium. It adds 2 features, so every shape consumer must be audited (feature_layout, Metal twin, prefix_factor, teacher-integral parity per Rule 6b: the trainer must feed the student-shaped integral).
   - Model-free.
3. **Tracking-precision weight in GA fitness.**
   - *Evidence:* the shrink survives selection, because the pos term is 0.18 of the z-rank on short randomised folds.
   - *Cost:* low. Discuss the config change before making it.
   - Model-free.
   - It is secondary: selection cannot create resolution the ladder does not encode.
4. **Reference preview (multi-lead a_ref / ev).**
   - *Evidence:* MPCOF, with only the 0.15 s lead, reaches gain of about 1. Preview is therefore not needed to remove the shrink. It is the lever for the last 2x, from MPCOF to SF-PPO.
   - *Cost:* high (new features, a full layout audit).
   - Model-free (reference only).
5. **Teacher ceiling.** Not binding yet. The privileged teacher's gain is about 1, and the WNN sits 2-2.6x above MPCOF B88. It becomes binding only once the WNN is within about 1.2x of MPCOF.
6. **Training T range / CTBR alphabet.** Not indicated:
   - The shrink appears at T = 15, inside the 3.5-20 s training range.
   - Jitter is about 0, so the 16 output levels are not visibly the limit.

### Caveat on the SF-PPO numbers

- **Survivors only:** they are success-conditioned on about 83 % of episodes (17 % crash).
- **No heading control:** err is about 50 degrees.

Its precision is partly bought by those two facts. Compare at equal success, or report trk-stbl beside it.

## 4. Proposed arms (one lever each, pre-registrable on TWTM)

- **A1 "deadband" (lever 1).** Hypothesis: the shrink comes from position-loop input resolution.
  - Refine the e_xy inner/mid cuts and the ar mid cuts (more cut pairs between 0.05-0.35 m and 0.7-6.5 m/s^2).
  - Prediction: gain at T = 15 of 0.95 or more, and RMSExy down at all three T, with no hold regression.
- **A2 "xy-integral" (lever 2).** Hypothesis: the residual 6-11 cm is unobserved steady xy bias.
  - Prediction: |bias| of 2 cm or less and RMSExy down by roughly 0.03-0.05 m.
- **A3 "track-fitness" (lever 3).** Only if A1 is ambiguous. Hypothesis: selection does not see figure shrink. Raise the tracking-pos weight on a full-lap fold.
