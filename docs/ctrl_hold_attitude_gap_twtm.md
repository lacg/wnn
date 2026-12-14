# The hold attitude gap: TWTM vs MPCOF eq-info (diagnosis, 12/12/2026)

READ-ONLY diagnosis (flight-dynamics). No code, training, wheel or config change. Question (Luiz 12/12): on THE standard
all-in HOLD read (35 CF2.1 TEST units x 100 eps, mocap), TWTM's attitude err / steady / tilt are about 3x MPCOF eq-info's,
while TWTM's position error is about 2x better. Where do the ~0.9 deg err and ~0.74 deg steady come from? And is part of
the gap the metric charging the WNN for trading attitude-reference agreement for better position hold?

**Short answer.** The gap is the controller, not the metric. It is a **1.5-3 Hz roll limit cycle** in the WNN's attitude
loop. That is about 86 % of the steady-window gap and most of the 2-8 s gap, and the outer twins (CTRL-132) roughly
doubled it. There is no attitude-for-position trade:

- The 2x position advantage is entirely **altitude** (the alt-integral; MPCOF has none).
- xy hold is the same (WNN slightly worse).
- The G5 reference charges both controllers about equally for their standing xy offsets.

## Data

- **Headline (production caches, `logs/controller/ctrl83/data/<k>__all+pos-mocap-087307d6__10s.*`):**
  - TWTM s1/s2/s3 err 1.053 / 1.468 / 1.509, steady 0.738 / 1.211 / 1.209.
  - MPCOF B88 0.432 / 0.313.
- **Per-step hold traces** (TEST units 99990101 and 99990118, episodes 0-15, all-in, mocap):
  - **WNN:** the production `long_score.score_wnn` call with the ABI-81 trace kwargs, restricted to the one unit. The re-issued unit row equals the production cache row bit for bit (max|d| = 0) on all 18 traces. Arms: TWTM s1-s3, OTB10 s1-s3, TRPL2H5O s1-s3.
  - **MPCOF rows A / B / B88 / C:** the row-B cargo probe (`rowb.write_fixture` + `run_probe`, all 35 units, trace on the two units). It reproduces the cached aggregate exactly: B88 0.432 / 0.313 / 0.349, A 0.606 / 0.309.
  - The same units and the same episode seeds, so every perturbation draw is identical across controllers.
- **One-factor sensitivity:** `long_score.score` on the first 8 TEST units x 100 eps, cells nom / all / lag10 / lag30 / mass25 / wear30 / noise2. Row A stands in for B88 here; its steady is 0.309 vs 0.313.
- **Scratch:** `/tmp/ctrl_gap_hold/` (`trace_hold.py`, `trace_rowb.py`, `decomp.py`, `more.py`, `cells.py`). Results are in `decomp_units.yaml`, `decomp_means.yaml` and `cells.yaml`.

**Definitions** (the scorer's own; `att_err_ref.rs`, `axis_split.rs`, `position_loop.rs`):

- **err:** the per-step geodesic angle between the TRUE attitude and the G5 hold reference. The reference is roll/pitch = PositionLoop::tilt_ref(e, v) with omega_n = 1 rad/s, zeta = 1, yaw 0, on the TRUE position and velocity (WORLD frame, e = -p). Averaged over 0-10 s.
- **steady:** the same angle over the window t >= 8 s.
- **Rotation vector:** v = Log(q_ref^-1 q), in the BODY frame. The tilt part is |v_xy| and the heading part is |v_z|.
- **Steady-window tilt deviation:** (roll, pitch)_true - (roll, pitch)_ref, split into four parts:
  - **bias:** the episode mean.
  - **lowf:** below 1 Hz.
  - **mid:** 1-10 Hz.
  - **jit:** above 10 Hz.

## 1. Decomposition (traced units 101 + 118, means over 16 eps x units x seeds, deg unless m)

```
                         TWTM (base)  OTB10   TRPL2H5O (pre-OT)  MPCOF B88  MPCOF A   | gap TWTM-B88
runs (seed x unit)            6          6          6               2          2       |
err (0-10 s)                1.475      1.337      0.897           0.549      0.729     | 0.926
  err t < 2 s  (transient)  2.538      2.537      2.222           1.051      1.723     | x0.2 -> 0.297 (32 %)
  err 2-8 s                 1.195      1.043      0.583           0.423      0.495     | x0.6 -> 0.463 (50 %)
  err t >= 8 s (steady)     1.255      1.020      0.517           0.425      0.441     | x0.2 -> 0.166 (18 %)
heading |v_z|  <2s / 2-8 / win  0.85/0.31/0.28  0.82/0.23/0.20  0.70/0.25/0.24  0.33/0.13/0.14  0.32/0.13/0.14
steady window, tilt deviation vs G5 ref (rms parts):
  bias (standing offset)    0.480      0.359      0.103           0.340      0.370     | MS share of gap   8 %
  lowf (<1 Hz)              0.313      0.226      0.124           0.052      0.050     |                   6 %
  mid (1-10 Hz)             1.141      0.892      0.414           0.095      0.068     |                  86 %
  jit (>10 Hz)              0.135      0.134      0.087           0.111      0.103     |                   0 %
  standing xy offset |mean e| (m)  0.076  0.064   0.018           0.060      0.066
  steady vs LEVEL instead of G5    1.151  0.932   0.501           0.241      0.228
xy |e| 0-10 s (m)           0.147      0.142      0.111           0.129      0.130
|ez| 0-10 s (m), u101       0.060      -          -               0.396      0.396
```

These two units run hotter than the 35-unit mean: TWTM steady is 1.26 here vs 1.05 overall. The proportions are what
matters.

### The 1-10 Hz term is a roll limit cycle

```
                       peak Hz  1-5 Hz power  roll mid  pitch mid  sd roll-rate setpoint p / q (deg/s)
TWTM s1-s3 (6 runs)    1.5-3.0     80-89 %     0.47-2.00  0.18-0.37         8-18 / 2.3-3.1
TRPL2H5O s1-s3         1.5-3.0     74-87 %     0.19-0.59  0.08-0.23         2.4-9.9 / 1.3-3.8
MPCOF B88              8.0 / 1.0    2 / 47 %   0.06-0.08  0.05-0.06         2.3-3.9 / 2.3-3.5
```

- **It is narrowband and roll-dominated.** The roll channel carries 2-11x the pitch amplitude, and the WNN's commanded roll rate p swings 3-8x more than its q.
- **It is not command quantization.** Above 10 Hz the content is at MPCOF's level (0.135 vs 0.111). That is the same "jitter is 0" result as CTRL-148.
- **It is a sustained low-frequency oscillation of the attitude loop**, at the phase-crossover of the rate loop plus the motor lag. The time constant is about 0.05 s (T_e 0.16-0.24 s) plus 8-12 ms latency.

**It is sensitive to the lag but not to noise or mass.** One-factor cells, 8 units x 100 eps, err/steady:

```
             nom        all        lag10      lag30      mass25     wear30     noise2
MPCOF A    0.41/0.14  0.56/0.30  0.42/0.14  0.42/0.14  0.45/0.19  0.53/0.23  0.44/0.18
TWTM s1    0.75/0.52  0.95/0.68  0.68/0.44  0.89/0.64  0.75/0.52  0.97/0.63  0.74/0.50
TWTM s2    1.15/0.95  1.35/1.14  1.04/0.80  1.31/1.11  1.14/0.94  1.33/1.02  1.07/0.85
TWTM s3    1.10/0.77  1.34/1.04  1.00/0.64  1.27/0.99  1.10/0.76  1.37/1.06  1.10/0.79
```

- **The gap exists at nom, the training plant.** The steady there is 0.52-0.95 vs 0.14.
- **The all-in perturbations add the same increment to both.** That is +0.15 to +0.27 for TWTM vs +0.16 for MPCOF.
- **So this is a precision gap, not a robustness gap.** It is the same class as the known PID ceiling (soft failures, not crashes).
- **Lag moves the WNN and not MPCOF.** From lag10 to lag30 the WNN steady goes up by 0.2-0.35, while MPCOF stays flat at 0.139 / 0.142. That is the phase-margin signature of a limit cycle.
- **Mass and noise do nothing:** mass25 equals nom, and noise2 is at or below nom.

### Where the limit cycle comes from (mechanism, with the ladder evidence)

The TWTM s1 genome ladders (`thr`, 10 cuts per feature) are coarse exactly where the oscillation lives:

- **gyro_x / gyro_y:** cuts at ±0.004 | 0.013 | 0.026 | **0.8** | 1.56 rad/s.
  - The inner three cuts sit at 0.4-2.4 sigma of the per-sample gyro noise (gyro_sigma = 0.0107 rad/s).
  - Everything from 0.026 to 0.8 rad/s (1.5-46 deg/s) is one bin. The limit cycle's roll rate lives in that bin: 85-92 % of window samples on TWTM, with p95 |p| of 21-45 deg/s.
  - So in that band the controller sees roll rate as **sign only**, a relay. A relay with a lag-plus-delay plant oscillates at the phase-crossover frequency, with an amplitude that grows with lag. That is what the lag cells show.
- **roll_err / pitch_err:** cuts at 0.08 | 0.20 | 0.45 | **2.8** | 10.4 deg.
  - On TWTM, 37-72 % of window samples have the roll deviation inside the 0.45-2.8 deg bin. MPCOF has 0-6 %.

These bins are older than OT. TRPL2H5O has the same gyro inner cuts and an even wider roll_err bin (0.45-7.8 deg), yet its
1-10 Hz amplitude is 2.8x smaller. What changed with OT (CTRL-132) is **dilution**:

- Each of the 256 neurons still samples 24 address bits, but now from 37 rows instead of 28.
- So fewer neurons see the inner gyro and attitude bits that damp the loop.
- The lineage shows it. Hold err / steady (35 units, n = 3) went from TRPL2H5O 0.864 / 0.511 to OT 1.623 / 1.499, then OTB10 1.285 / 0.984 and TWTM 1.343 / 1.053.
- The capacity arms that re-dilute moved hold the right way: N384 1.087 / 0.796 and N512 0.995 / 0.687.

**In short:** the coarse gyro and attitude inner ladders make the damping relay-like, and the twin dilution then weakens
it further.

## 2. What the gap is NOT

1. **Not an attitude-for-position trade.**
   - The 0.17 vs 0.35 m "pos" is altitude. On u101, |ez| is 0.06 m for TWTM vs 0.40 m for B88: MPCOF has no altitude integrator, the same finding as CTRL-148 section 2.
   - xy is equal or slightly worse for the WNN: |e_xy| 0.147 vs 0.129 m over 0-10 s.
   - Altitude is a collective-only channel and costs no attitude.
2. **Not the metric favouring MPCOF.**
   - The G5 reference charges a standing xy offset at omega^2 |e| / g, about 0.058 deg per cm.
   - MPCOF B88 itself stands 6 cm off target (random sign per episode) and pays 0.34 deg for it. That is most of its own steady.
   - TWTM stands 4-11 cm off (one-sided per genome: s1/s2 at -y, s3 at +x) and pays 0.48. That is only 8 % of the MS gap.
   - Against a LEVEL reference instead of G5, the window ratio gets worse for the WNN: 1.15 vs 0.24, i.e. 4.8x, against 3.0x under G5. **G5 flatters the WNN here.**
3. **Not heading.** Yaw is about 9 % of the err gap: tilt-only err would be 1.355 vs 0.511, against the full 1.475 vs 0.549.
   - Most of it sits in the transient: |v_z| is 0.85 vs 0.33 over the first 2 s, and 0.28 vs 0.14 in the window.
   - Heading is observed through the attitude-estimator yaw. MPCOF has the same information, so this is not an observability limit.
4. **Not OOD robustness.** The gap is present at nom with the same all-in increment as MPCOF (section 1).
5. **Not high-frequency command quantization.** The >10 Hz content matches MPCOF's.

## 3. The transient (first 2 s, 32 % of the err gap)

- **The WNN tilts more and less coherently than the reference law.**
  - TWTM: |tilt| 2.10 deg vs the reference's own 1.48 at its state. The least-squares gain of true on reference tilt is 0.27.
  - B88: 1.08 vs 0.92, gain 0.64.
- **The cause is the same roll loop overshooting on the initial-attitude recovery and the displaced-start return.** The pre-OT base already had most of it (2.22 vs TWTM 2.54).
- **Row A** (MPCOF without attitude-bias compensation) sits at 1.72: B88's bias compensation is half of MPCOF's transient advantage.
- **Most of the transient gap predates OT.** The CTRL-127 bias-prediction-ladder finding (abp_r inner cuts) is the relevant precedent. It is not a new lever from this read.

## 4. Ranked causes

1. **Roll-axis attitude limit cycle at 1.5-3 Hz** (mid band 1.14 vs 0.10 deg rms). About 86 % of the steady-window MS gap and the bulk of the 2-8 s gap, which is the largest err term.
   - *Evidence:* narrowband peak, roll 2-11x pitch, the p-setpoint swing, and lag sensitivity with MPCOF flat. Its rate lives in the single 0.026-0.8 rad/s gyro bin.
2. **Twin dilution (OT) amplifying cause 1.**
   - *Evidence:* the 1-10 Hz term on the same units and episodes is 0.41 (O) -> 0.89 (OTB10) -> 1.14 (TWTM). The lineage hold numbers and N384 / N512 moving toward O agree.
3. **Initial transient overshoot** (32 % of the err gap, mostly pre-OT).
   - *Evidence:* gain 0.27 vs 0.64. TRPL2H5O is at 2.22 vs B88 1.05.
4. **Standing xy offset, one-sided per genome** (4-11 cm, 8 % of the steady MS gap).
   - It is metric-visible, but MPCOF pays the same class (6 cm, 0.34 deg). It is a learned trim error, not a plant effect: the offset is signed the same on every episode of a genome.
5. **Heading** (about 9 % of err, mostly transient). Minor.

## 5. Candidate levers (each one arm vs TWTM sN, n = 3, the standard all-in hold read + the track read)

1. **A1 "inner rate/attitude ladder"** (cause 1).
   - *Hypothesis:* the limit cycle exists because roll-rate and attitude feedback is sign-only across 1.5-46 deg/s and 0.45-2.8 deg.
   - *Change:* replace the noise-level gyro_xy cuts (±0.004, ±0.013) with cuts at about ±0.08 and ±0.25 rad/s. Add one roll/pitch_err cut at about ±1.2 deg, in place of ±0.08 deg.
   - *Cost:* a value change at 10 cuts per feature. The feature count is unchanged, so the `arch_shape_from_spec` prefix is unaffected. It is a flag like `--input-outer-range`, model-free, and needs a flag-off gate.
   - *Prediction:* the 1-10 Hz term at most halved on 3/3 seeds, steady and err down, and tracking T = 3.5 not worse (the twins keep the high range).
   - *Difference from CTRL-128 / 132:* those widened the OUTER range; this fills the inner gap, which no arm has touched.
2. **A2 "twin un-dilution" on the attitude rows** (cause 2).
   - *Change:* reserve the twin rows for a subset of neurons, or keep N at 384 with twins only on gyro/att.
   - *Hypothesis:* the inner damping bits are under-sampled since OT.
   - *Prior evidence:* N384 / N512 were NOT ADOPTED because of T=3.5 tracking, not hold. This arm targets the same dilution without the capacity cost.
   - *Prediction:* the 1-10 Hz term back toward the O level of about 0.4, with T=3.5 held. Run it after A1, or combined only if A1 is ambiguous.
3. **A3 "hold in stage-select"** (CTRL-127 L4, never flown as far as I can find).
   - *Hypothesis:* selection reads tracking VAL only, so wobbly genomes win on hold.
   - *Change:* add the steady (or the 1-10 Hz tilt power) on hold VAL episodes to stage-select.
   - *Cost:* Python and selection-only, but it is a config change to discuss first.
   - It cannot create damping the ladder does not encode, so it ranks behind A1.

**Not indicated:**

- **An xy integral for the standing offset.** CTRL-131 OI was NOT ADOPTED with hold worse, and the term is only 8 %.
- **Train lag or latency ranges.** The gap is present at nom; they would address only the all-in increment, which MPCOF shares.

## 6. Verdict

**This is the controller.** The metric is fair and if anything flatters the WNN:

- The G5 offset charge hits MPCOF just as hard.
- Under a LEVEL reference the ratio grows from 3.0x to 4.8x.
- The position advantage is altitude-only and has no attitude cost.

The gap is a precision deficiency present at the training plant: a lightly-damped roll attitude loop, with relay-like
rate feedback in its operating band, amplified by the twin dilution. About half of today's err gap and three-quarters
of the steady gap appeared with OT (TRPL2H5O was 0.86 / 0.51 against MPCOF's 0.43 / 0.31). Variance and significance
claims beyond these traced units belong to `experiment-design`.
