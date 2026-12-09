# WNN-11: crash-onset decomposition at figure-8 T=3.5 (TRPL2H5OTB10 s1-s3)

Requested by `docs/wnn11_flight_dynamics_review.md` §5.7 ("altitude-dominated does not mean T bank at fault").
Read-only diagnostic, 09/12/2026. No training run, no wheel touched, the live C142Q driver left alone.

## Question

At the all-in T=3.5 s figure-8 TEST read (`all+pos-mocap-087307d6`, 35 CF2.1 TEST units x 100 eps), what drives the
vertical divergence of the failed episodes of TRPL2H5OTB10 (tags
`C-S2-d_wposx2_a86_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trpl2h5otb10_full_s{1,2,3}`):
**thrust magnitude** (the T bank) or **tilt** (the p/q banks)? Is it a climb or a sink?

## Method

- **Traces.** `probes/trace_probe.traced` (track.py's own `score_wnn` plus the ABI-79 per-step trace; the production scorer
  call unchanged) re-flew every unit that had a failure, on the production mocap sensor. Each call traced every failed episode
  of that unit, plus up to 8 surviving episodes of the same unit as a control group. That is 70 unit calls, CPU only, nice 15,
  one process at a time.
  **Gate:** for every traced episode, the crashed flag equals the fail-probe dump
  (`logs/controller/ctrl101/data/failprobe/l2bnmp_mocap_trpl2h5otb10_sN__all+pos-mocap-087307d6_T3.5.json`).
  All 70 calls passed.
- **Decomposition** (truth, WORLD z up). The plant's only non-thrust force is rotor drag, which acts in the body x/y plane
  (`controller.rs::step_translation`). So `f/m = (a + g ẑ)·b_z` is exactly the thrust per unit mass. It is also what an
  ideal `acc_z` IMU reads.
  `Δa_z = a_z − a_ref,z = (f − f_ref)/m · cosθ  [THRUST]  +  f_ref/m · (cosθ − cosθ_ref)  [TILT]  +  drag_z  [resid]`,
  with `f_ref/m = √(a_ref,xy² + g²)` and `cosθ_ref = g / (f_ref/m)`, both taken from the TEST reference table at row k.
  A second tilt variant measures the tilt against the student's own tilt law (`tilt_ref_track` on truth e, ev, ar(t+lead)).
- **Onset** is the first step with |e_z| > 0.3 m. The window is the 0.5 s before that step. Each term is integrated over the
  window and signed toward the divergence, so a positive value pushes the episode away from the reference (units: m/s of v_z).
- **Climb or sink** is the sign of e_z = z_ref − z at the crash: climb means above the reference.
- **Saturation.** The share of episodes whose onset window lies more than 50 % past the outermost cut of each row. `acc_z` is
  the truth `f/m`. `alt_err` is the exact value fed to the student (trace col 31). `roll_err`/`pitch_err` are a truth
  reconstruction of the `tilt_ref_track` error, without the estimator, abp or latency.
- **Plant per episode** comes from the all-cell fixtures (`ctrl101/data/fixtures/all_fig8_T3.5/unit_*.txt`: per-unit motor
  wear, per-episode mass and collective fraction c).
  **Anchor surplus** is `w̄·(m_nom/m)·(1+c)² − 1`, with m_nom = 0.0393 kg. It is the thrust excess, as a fraction of weight,
  if the student flew its anchor exactly.
  **Key plant fact:** the scored anchor is the NOMINAL-mass hover x (1+c) (`l2bnmp` = nominal-mass anchor; traced anchors
  match √(m_nom·g/4k)·(1+c) exactly). The T bank must therefore absorb mass ±38 % x wear U(0.64, 1).
  **Check:** the trace-measured gain κ·anchor²/g − 1 matches the fixture surplus with a median |diff| of 0.003-0.004.

## Results (per seed)

| | s1 | s2 | s3 |
|---|---|---|---|
| failed / 3500 | 240 | 44 | 104 |
| climb / sink (at crash) | 164 (68 %) / 76 | 19 (43 %) / 25 | 100 (96 %) / 4 |
| z-dominated at crash | 236/240 | 39/44 | 104/104 |
| launch crash (t < 2 s) / drift crash | 97 / 143 | 22 / 22 | 41 / 63 |
| onset t(\|e_z\|>0.3 m) median; onset < 1 s | 0.75 s; 158/239 | 0.51 s; 38/43 | 0.54 s; 102/104 |
| **Δv_z toward divergence: thrust**, med (mean) | **+0.33 (+0.46)** | **+0.57 (+0.76)** | **+0.49 (+0.53)** |
| Δv_z: tilt vs reference, med (mean) | −0.00 (+0.02) | −0.00 (+0.01) | −0.04 (−0.04) |
| Δv_z: tilt vs own law, med (mean) | +0.02 (+0.01) | +0.00 (+0.02) | −0.02 (−0.02) |
| Δv_z: drag residual, med | +0.00 | +0.00 | +0.03 |
| \|thrust\| > \|tilt\| (episodes) | 89 % | 100 % | 97 % |
| thrust share of \|total\|, median | 0.84 | 0.93 | 0.89 |
| f/m vs f_ref/m at onset (climb), median | 11.5 vs 10.0 | 12.8 vs 10.0 | 11.2 vs 10.0 m/s² |
| f/m vs f_ref/m at onset (sink), median | 10.1 vs 10.6 | 9.2 vs 10.1 | 10.2 vs 10.9 m/s² |
| pwm − anchor at onset, climb / sink, median | −0.084 / +0.124 | −0.061 / +0.135 | −0.039 / +0.114 |

The T bank is pushing the right way at onset (below the anchor on climbs, above it on sinks), but not far or fast enough.

### Saturation at onset (share of onset windows > 50 % past the outermost cut)

| row (cut) | s1 all / climb / sink | s2 all / climb / sink | s3 all / climb |
|---|---|---|---|
| acc_z (top 10.77 m/s²) | 74 / 87 / 47 % | 86 / 91 / 81 % | 69 / 70 % |
| vz (±0.122 m/s) | 93 / 99 / 80 % | 95 / 91 / 100 % | 98 / 98 % |
| vz_o (±0.7 m/s) | 35 / 47 / 9 % | 42 / 64 / 19 % | 60 / 61 % |
| alt_err (−0.36 / +0.40 m) | 8 / 5 / 13 % | 7 / 0 / 14 % | 0 / 0 % |
| roll_err (±0.158 rad, truth recon.) | 44 / 33 / 67 % | 16 / 5 / 29 % | 31 / 28 % |
| roll_err_o (±0.65), pitch_err | 0, ≤1 % | 0, 0 % | 0, 0 % |

The vertical-state rows are the ones blind at onset: acc_z, the student's only observation of delivered thrust, and vz,
whose inner ladder tops out at 0.12 m/s while the median |vz| at onset is 0.5-0.8 m/s. `alt_err` is not saturated at
onset; it saturates later (s1 drift onsets 44 %, s2 60 %). `roll_err` is past ±0.158 often, but the tilt term it would
drive contributes approximately 0 to the vertical error.

### Plant dependence (fixture T/W = 4k·w̄/(m·g), anchor surplus)

| group | T/W med | anchor surplus med | unit wear w̄ med | mass med |
|---|---|---|---|---|
| s1 failed climb (164) | 2.77 | +0.47 | 0.887 | 25.7 g |
| s1 failed sink (76) | 1.61 | −0.23 | 0.844 | 42.8 g |
| s1 survivors, same units (269) | 2.01 | −0.02 | 0.827 | 34.0 g |
| s2 failed climb (19) / sink (25) | 2.99 / 1.61 | +0.56 / −0.35 | 0.908 / 0.884 | 24.8 / 43.3 g |
| s2 survivors (128) | 2.03 | −0.05 | 0.872 | 34.7 g |
| s3 failed climb (100) / sink (4) | 2.82 / 1.56 | +0.27 / −0.20 | 0.900 / 0.864 | 25.4 / 45.0 g |
| s3 survivors (160) | 2.04 | −0.03 | 0.861 | 35.4 g |

Fail rate by anchor surplus, over all 3500 episodes:

| surplus bin | <−0.30 | −0.30..−0.15 | −0.15..0 | 0..+0.15 | +0.15..+0.30 | +0.30..+0.45 | ≥+0.45 |
|---|---|---|---|---|---|---|---|
| n episodes | 84 | 662 | 1024 | 845 | 525 | 251 | 109 |
| s1 | 27 % | 7 % | 1 % | 1 % | 2 % | 20 % | **87 %** |
| s2 | 20 % | 0 % | 0 % | 0 % | 1 % | 0 % | 15 % |
| s3 | 0 % | 1 % | 0 % | 1 % | 10 % | 10 % | 10 % |

Fail rate by T/W, s1 / s2 / s3: T/W < 1.6 (n=47) 68 / 21 / 6 %; 1.6-2.5 (n=2890) ≤ 4 % on every seed; 2.5-2.8 (n=466)
18 / 0 / 9 %; ≥ 2.8 (n=97) 67 / 20 / 61 %.
The failures sit in the two tails of the per-episode thrust mismatch, and the mismatch is set by the MASS draw (light → climb,
heavy → sink). Unit wear barely separates the groups: the failed climbs sit on slightly LESS-worn units than the survivors.

### Launch vs drift

The onset is a launch event: |e_z| first passes 0.3 m before t = 1 s, i.e. inside the 1 s ramp, in 66 % (s1), 88 % (s2)
and 98 % (s3) of the failed episodes.
Many episodes counted as "drift" crashes (t ≥ 2 s) never recover from that launch overshoot. On s3, 63 crashes come after
2 s but every onset is before 2 s.
s1 has 36 true drift onsets (t_on ≥ 2 s). In those, the tilt-vs-reference term is comparable to the thrust term (thrust share
0.44), because the vehicle under-tilts at the lobe (25.7° vs a 30.8° reference). Measured against the student's own tilt law,
that tilt term is about 0 (−0.05), so it is horizontal-loop lag, not a p/q tracking error. In this subset alt_err is
saturated in 44 % of windows.

## Verdict

**It is a T-bank (thrust magnitude) problem, at launch, driven by a per-episode thrust mismatch the T bank cannot observe.
It is not a tilt (p/q) problem.**

- In 89-100 % of onsets the thrust term exceeds the tilt term. Thrust accounts for 84-93 % of the vertical-acceleration
  error, and the tilt term is about 0 (median |.| ≤ 0.04 m/s over the window).
- The failures are mostly climbs (s1 68 %, s3 96 %, s2 43 %). Climbs are light-mass, high-T/W episodes (anchor surplus +0.3
  to +0.6); sinks are heavy, T/W ≈ 1.6 episodes (surplus ≈ −0.25).
- **Saturation:** at onset, `acc_z` (top cut 10.77) is past its ladder in 69-91 % of climb windows, and `vz` (±0.12) in
  91-100 %. Within its ladder the student cannot tell +10 % excess thrust from +60 %. `alt_err` is not saturated at onset
  (0-14 %); it saturates only later in s1/s2 drift. `roll_err` is often past its ladder (16-67 %), but the vertical channel
  does not depend on it.
- **Implication for WNN-11 arm 1.** Magnifying altitude in T (more `alt_err` bits) targets the right bank but the wrong rows.
  The binding limits at onset are the range of `acc_z` / `vz` (review §5.3) and the fact that the anchor is the nominal-mass
  anchor, with the mass error unobserved until thrust has already built up vz. A feature that exposes the delivered thrust
  vs the anchor early (acc_z range fix, or acc_z − anchor-implied g) is the lever this diagnostic supports.
- **Seed contrast.** s2 sits at only 15 % failure in the ≥ +0.45 surplus tail, while s1 sits at 87 %. The difference is the
  learned T-bank response, not the physics.

## Caveats

- `roll_err`/`pitch_err` are truth reconstructions (no Mahony estimate, abp or 10 ms latency), so their saturation share is
  approximate. `acc_z` saturation uses noise-free truth, while the IMU adds noise.
- The survivor control group comes from the failing units only (up to 8 per unit), so the T/W contrast is within-unit. The
  fail-rate-by-surplus table uses all 3500 episodes.
- The κ fit assumes a first-order 0.2 s lag on pwm, while the per-episode plant lag is U(0.16, 0.24). The fit agrees with the
  fixture to 0.003-0.004 (median).
- The decision of which feature to add belongs to `flight-dynamics`. Whether the seed contrast is meaningful belongs to
  `experiment-design`.

## Files

- Scratch scripts and per-episode JSON (not in the repo): `/tmp/wnn11_onset/onset.py`, `/tmp/wnn11_onset/agg.py`,
  `/tmp/wnn11_onset/onset_s{1,2,3}.json`, `/tmp/wnn11_onset/agg.out`
- Tooling reused unchanged: `src/wnn/control_bench/probes/trace_probe.py` (traced, mismatches), `probes/sat_probe.py`
  (all_cuts, reference), `probes/fail_probe.py` (existing)
