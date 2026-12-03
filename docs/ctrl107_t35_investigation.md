# CTRL-107 — why the WNN fails the T = 3.5 s figure-8 (investigation, 03/12/2026)

Investigation only: no code changes, no runs. Every number is TEST (35 CF2.1 units × 100 episodes, tracking all-in,
mocap) unless marked. The measurements were report-only scoring under `/tmp/c101q_score.lock` at nice 15:
- fail-probe dumps `logs/controller/ctrl101/data/failprobe/{l2bnmp_mocap_tr_s1,l2bnmp_mocap_tri_s1,mpcofA}__all_T3.5.json`
  (81 s, 129 s and 17 s; 1.2 GB peak);
- a selection probe on 10 units, scratch `TRACK_DATA` (diagnostic only, touches TEST units);
- the threshold dump of TR s1 (`_test_thresholds`, the train-seed fit).

## (a) Root causes, ranked

**1. The feed-forward input is flat above about 0.9 m/s² (the calibration ladder).** TR s1 is calibrated on the
training mix with the quantile ladder at 8 thresholds per feature. The ar_x / ar_y thresholds are
`−0.78 −0.30 −0.08 0 0 0.10 0.36 0.91` and `−0.94 −0.36 −0.10 0 0 0.10 0.37 0.86` m/s² (feature indices 208–223).
On the T = 3.5 test figure, a_ref reaches 3.2 m/s² on x and 6.4 m/s² on y. **86 % of the ar samples fall beyond the
outer thresholds**, so the cells see 1 m/s² and 6.4 m/s² of demanded acceleration as the same address. The ev rows
are worse: their outer thresholds are ±0.13 m/s. The student therefore cannot scale its tilt with the demand. It
flies 18–28° of attitude error against the tilt reference (err 18.4° for TR s1; 25–29° for every s2 candidate).
The survivors lag laterally (RMSExy 0.37 m, against 0.12 m for B88), and the survivors' max‖e‖ has a p50 of 0.75 m.

**2. Training coverage of the high-demand region is about 2 %.** T is drawn log-uniform on [3.5, 20]
(`track_spec.rs:105`). Simulated on the train mix (25 % hold, 2 s episodes, 100 Hz):
- 5.6 % of episodes have T ≤ 4;
- 2.06 % of steps have |a_ref| > 5 m/s², and 0.54 % have > 6 m/s²;
- on the T = 3.5 test figure, |a_ref| > 5 m/s² for 52 % of the time.

This is also why the quantile ladder (cause 1) puts no threshold there.

**3. Every training signal is shorter than the time to failure.** The DAgger episodes, the GA fitness folds
(1 s ramp + 1 s of figure, from hover) and VAL (T = 5.5, 2 s) all stop at 2 s. The T = 3.5 crashes have a median time
of 3.68 s for TR s1 and 3.47 s for TRI s1, and 56 % / 82 % of them fall in lap 1 *after* the 2 s horizon. The
compounding of the lateral lag through the first lobe exit (phase 5/8 and 7/8 for TRI) is never trained, scored or
selected on.

**Refuted or minor:**
- **H2, the teacher's ceiling: REFUTED.** The privileged MPCOF training teacher scored through
  `score_classical_baseline` with `teacher_privileged=True`, oracle-fed, mocap, on the same all-in cell. This is a
  diagnostic, not a comparator row.

  ```
  T = 3.5   success 99.9 %   fails 3 / 3500   RMSExy 0.135 m   RMSE3 0.148 m   max p50 0.312 m
  T = 5.5   success 100.0 %  fails 0 / 3500   RMSExy 0.080 m   RMSE3 0.083 m
  ```

  The labels are good at 3.5. The gap is entirely in the student.
- **H1, authority.** The demand is confirmed (peak at T = 3.5: 2.54 m/s, 6.85 m/s², 34.9° tilt, ~139°/s tilt rate,
  23.9 m/s³). But nothing is saturated by construction:
  - The fixtures' per-episode T/W is ≥ 1.59 (p1) against the 1.22 needed.
  - The collective needs +0.136 pwm (p50) / +0.192 (max) of the ±0.25 bank, which leaves only 0.06–0.11 for
    altitude correction (relevant to cause 7).
  - The rate bank range is 4.2 rad/s against the 2.4 needed. The delta step is 0.6 × 4.2 = 2.52 rad/s per 10 ms
    with leak 0.7, so the full range is reachable in 2 steps.
  - The 40° clamp leaves 5° of margin.
  - B88 flies 99.3 % on the same units.

  Note: `docs/ctrl101_fail_probe_findings.md` says "~18° tilt needed" at 3.5. That figure is wrong; the demand is 35°.
- **H4, selection.** Over TR s2's 9 stage-select candidates (10 units), success at T = 3.5 is 0.1–2.8 %, while at
  T = 5.5 it is 77.5–93.7 %. No VAL rule can pick a good 3.5 genome out of that set. The best 3.5 candidate (grid#0,
  2.8 %) is only mid-pack at 5.5 (91.7 %).
- **H5, fitness.** The pos term (0.18) is computed on the 2 s folds. CTRL-104's tracking term would inherit the same
  blindness (cause 3) unless the folds get longer.
- **H7, pole3 / pi.** At T = 3.5, 3216 of TRI s1's 3447 crashes are xy-dominated: it fails laterally, not by
  altitude. Paired on the same episodes: both fail 2539, only TRI 957, only TR 2. TR's crashes split about half z,
  half xy (1243/2480 z-dominated).

  Consistent with the CTRL-103 hold trace (pole3 ≈ 3× the alt error → collective swings → saturation → loss of
  attitude authority), at 3.5 the tilt already uses 0.14–0.19 of the 0.25 collective bank. Any extra altitude
  stiffness then steals roll/pitch authority. MPCOF A has no student bank. Its 3.5 crashes are mostly lateral too
  (597/2464 z-dominated), and pi/pole3 only remove its known altitude offset.
- **H6, feed-forward.** The ar input helps: TR fails less than TR-a at 3.5 (Σ 8444 vs 10308). It is under-resolved
  (cause 1), not too weak. A jerk or attitude feed-forward added on top of a saturated ladder would hit the same
  flat code.

## (b) Levers, ranked by expected gain at T = 3.5

All four are model-free: they change only what the student observes and how it is trained.

1. **A tracking-row ladder that spans the physical range.**
   - What: fixed or centred thresholds for ev (±~2 m/s) and ar (±~7 m/s²), dense near 0, instead of the quantiles.
   - Cost: the existing dense ladders (yaw/tilt/gyro) are built in Python calibration, so this is probably
     Python-only. To be confirmed by the implementer. `--threshold-outer-quantile` exists but is global, so it would
     move every feature; do not use it. Then 3 runs (TR + lever), ~1 h each.
   - Expected: the largest effect at 3.5, some at 5.5 (ar 2.8 m/s² is also saturated), near-neutral at 15.
2. **Fast-T coverage.**
   - What: draw T uniform in frequency, or as a mixture with ≥ 30 % of figure episodes at T ∈ [3.5, 4.5].
   - Cost: a small Rust change in `TrackSpec::draw` and an ABI bump. A flag-only stopgap is a second run at
     `--track-T-range 3.5 8`.
   - Expected: it fills the cells that lever 1 makes addressable. It also moves the quantile ladder outward by
     itself. Watch T = 15 and hold for regressions.
3. **A longer horizon** for the fitness folds, plus VAL at T ∈ {3.5, 5.5}.
   - What: 4–5 s, so the lap-1 lobe exit is inside training and selection.
   - Cost: the VAL change is code (D6 was never built). The run time is ~2–2.5× the 2 s cost.
   - Expected: it targets the compounding failure (cause 3). It is worth doing only after levers 1–2, because
     selection cannot help while all candidates fail (H4).
4. **Teacher tuning (CTRL-88 part 2 / CTRL-105): NOT a T = 3.5 lever.** The privileged teacher already flies 99.9 %
   at 3.5 (see H2). Neither of these queued ideas addresses the T = 3.5 gap.

## (c) Not verified

- The teacher was scored oracle-fed on truth attitude. Whether the DAgger teacher reads the sensed or the true
  position (the CTRL-105 question) was not checked. At ~1 mm mocap noise this should not matter.
- Which threshold block is the tilt-ref-err feature, and whether it carries the ar demand at a useful resolution
  (indices 112–119 run to ±38.9, which might be the tilt in degrees). Not traced.
- The H4 test covers s2 only, on 10 units. The cause-3 crash-time argument uses s1 only.
- That the collective-bank saturation is the pole3 mechanism at 3.5. This is inferred from the margins and the hold
  trace; no 3.5 trace was taken.
