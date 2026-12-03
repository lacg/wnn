# CTRL-101 fail probe — where TR's tracking fails come from (02/12/2026, n=1: TR s1)

Tool: `logs/controller/ctrl101/fail_probe.py` (track.py's own scorers, per-episode sinks kept;
dumps in `logs/controller/ctrl101/data/failprobe/`). Paired = same unit seed + episode index.
This is n=1 (TR s1): directions and hypotheses, not results.

## Findings

| | nom T=15 | all T=15 | nom T=5.5 | all T=5.5 | nom T=3.5 | all T=3.5 |
|---|---|---|---|---|---|---|
| TR fails | 111 | 464 | 240 | 838 | 1575 | 2541 |
| MPCOF est-fed fails | 0 | 4 | 45 | 498 | 1826 | 2499 |
| TR-only (paired) | 111 | 462 | 212 | 404 | 647 | 597 |
| lap 1 share of TR fails | 57% | 59% | 53% | 53% | 43% | 56% |
| r(fails/unit, unit motor-asym mean), TR | +0.77 | +0.87 | +0.69 | +0.80 | −0.90 | +0.01 |
| same, MPCOF est-fed | — (0 fails) | — | −0.17 | +0.62 | +0.17 | +0.27 |

1. **At T=15 and T=5.5 the fails are WNN-specific.** At T=15, 462/464 TR fails are on episodes MPCOF est-fed
   survives. At T=3.5 both fail together (physical authority limit; ~18° tilt needed).
2. **Fails concentrate in lap 1** (the first lobe tip and its exit after the hover ramp) and decay by lap 4:
   a transition problem, not compounding drift.
3. **Strong airframes fail most.** `dist_motor_asym` multiplies thrust (k_thrust·asym·pwm²); units at
   mean asym ≥ 1.05 (+5..17% thrust) fail 4–5× more than units < 1.00 on the nominal cell. MPCOF est-fed has
   no such dependence on the nominal cell (r −0.17). At T=3.5 the sign flips (weak airframes fail: authority).
4. **The excess is vertical.** Survivors on strong airframes have the same xy RMSE (0.113 vs 0.119 m weak) but a
   larger 3-D max (0.369 vs 0.339 m at nom T=15); the crash line is 3-D. TR's RMSE3 0.188 vs RMSExy 0.120 m
   already implies ~0.145 m RMS altitude error.
5. Near-misses: 30 (nom T=15) … 100 (all T=5.5) survivors peak above 0.8 m.
6. TR-a (no feed-forward) fails less than TR at T=15/5.5 (184 vs 464; 547 vs 838) but tracks far worse —
   the feed-forward input buys accuracy and may cost fails (n=1).

## Hypotheses to confirm next (cheap, report-only)

- H1 (altitude on strong airframes): add per-episode z RMS (Σe3² − Σexy², already in the sink) to the probe
  dump; expect z error and z-crashes to rise with unit asym for TR, not for MPCOF.
- H2 (hover→figure transition undertrained): GA fitness folds see 1 s of ramp + 1 s of figure; the DAgger mix
  starts 75 % of figure episodes at speed (no transition). Expect fails to sit in the first 1–2 s after the ramp.
- H3 (feed-forward overshoot): dump TR-a s1 through the probe and compare the per-unit asym dependence.

## H1 / H3 results (02/12 14:00 EST, probe v2: per-episode z RMS = √((Σe3² − Σexy²)/n_W) up to the crash)

| T=15 | crashed: xy RMS | crashed: z RMS | survivors z (weak <1.00 / strong ≥1.05) | crashes on strong units |
|---|---|---|---|---|
| TR s1 nom | 0.17–0.21 m | **0.68–0.84 m** | 0.100 / 0.135 | 83 / 104 |
| TR s1 all | 0.19–0.21 | **0.73–0.74** | 0.129 / 0.138 | 177 / 394 |
| TR-a s1 nom | 0.20 | **0.69–0.71** | 0.100 / 0.122 | 42 / 59 |
| TR-a s1 all | 0.20–0.21 | **0.69–0.74** | 0.107 / 0.119 | 76 / 158 |
| MPCOF est-fed nom | — (0 fails) | — | 0.219 / 0.243 | — |

- **H1 CONFIRMED: the WNN's tracking crashes are ALTITUDE runaways.** Crashed episodes carry z RMS ~0.7–0.8 m vs
  xy ~0.2 m: the vehicle loses altitude hold (sign not yet measured) and crosses the 3-D 1 m line. Strong airframes
  dominate on the nominal cell (83/104). MPCOF est-fed carries a LARGER steady z offset (0.22–0.39 m RMS) but never
  runs away — its altitude error is a bounded offset, the WNN's is an instability.
- **H3: the feed-forward input is NOT the origin.** TR-a crashes the same way (z ~0.7 m, strong-airframe heavy);
  it has fewer of them at T=15 (62 vs 111 nom; 184 vs 464 all), so ar amplifies an existing altitude weakness.
- So the gap to attack is the **collective (thrust) channel under tilt** during the figure's first lobe, not lateral
  tracking. Next diagnostics: sign of the z excursion (climb vs sink) and the collective output trace around the
  crash on one strong unit (e.g. 99990127).

## Trace (02/12 ~16:20 EST): climb vs sink + thrust command (controller ABI 79 opt-in trace; gate: ABI-79 re-dump
## of TR s1 nom T=15 bit-identical to ABI 78 on all 3500 episodes; traced crashed flags == fail-probe dump)

TR s1, nominal cell, T=15. Unit 99990127 (thrust factor 1.17, worst) eps 0,5,6,8,14,20,24 crashed + 1,2,3 survivors;
unit 99990133 (thrust factor 0.97, zero crashes) eps 0-3. e = ref − p, so e_z < 0 = ABOVE the reference.

| ep | crash t | e_z at crash | vz | WNN collective cmd T (2 s before: mean / min) | pwm mean | anchor | tilt max |
|---|---|---|---|---|---|---|---|
| 0 | 1.46 s | −0.98 m (CLIMB) | +0.67 m/s | −0.124 / −0.161 | 0.607 | 0.731 | 5.0° |
| 5 | 1.43 s | −0.97 (CLIMB) | +0.60 | −0.073 / −0.141 | 0.611 | 0.685 | 4.5° |
| 14 | 1.42 s | −0.96 (CLIMB) | +0.56 | −0.145 / −0.209 | 0.616 | 0.762 | 3.8° |
| 6 | 16.0 s | −1.00 (CLIMB) | +0.14 | −0.141 / −0.168 | 0.622 | 0.762 | 3.5° |
| 8 | 21.2 s | −0.99 (CLIMB) | +0.07 | −0.008 / −0.042 | 0.631 | 0.639 | 2.9° |
| 24 | 32.8 s | −1.00 (CLIMB) | +0.09 | −0.053 / −0.073 | 0.609 | 0.662 | 3.3° |
| 20 | 47.1 s | −1.00 (CLIMB) | +0.10 | −0.080 / −0.096 | 0.612 | 0.692 | 2.6° |
| 127 survivors 1-3 | — | −0.08 … −0.22 (all above ref) | ~0 | −0.06 … +0.01 | 0.64-0.66 | | 2.7° |
| 133 (weak) 0-3 | — | −0.15 … +0.23 (both signs) | ~0 | −0.01 … +0.08 | 0.67-0.75 | | 2.9° |

- **Every crash is a CLIMB** (0 sinks). Two kinds: (a) a **launch climb** in the first ~1.4 s (vz +0.6 m/s, during
  the 1 s ramp from hover) and (b) a **slow drift climb** at +0.07–0.14 m/s that crosses 1 m after 16–47 s.
- The tilt is small (≤ 5°) at every crash — it is not a tracking-manoeuvre loss.
- The collective anchor is the NOMINAL hover pwm for the episode mass; on a +17 % thrust unit the true hover pwm is
  ~0.92 × anchor, so the vehicle starts with ~+1.7 m/s² of excess lift. The WNN pulls T down only by 0.07–0.15 with
  the altitude error already at −1 m: its correction is too weak/slow, and it has **no altitude integral** —
  `alt_err_fed` (trace col 31) is the raw e_z in every row: the run flies `--alt-integral off` (option exists:
  `phased_ga.py` `--alt-integral pi|pole3`). Survivors on the same unit sit 0.08–0.22 m ABOVE the reference
  (a one-sided steady bias); on the weak unit the error has both signs.
- Why the hold read never saw it: the hold all-in counts only ATTITUDE instability as a fail; a 1 m altitude excursion
  is a pos number, not a fail. The 3-D 1 m tracking crash line exposes it. (To check on the hold read: z excursions
  on strong units for T0.)

## CTRL-103 TRI hover fails (03/12/2026, controller ABI 81 hold trace; logs/controller/ctrl103/hold_trace.py)

Hold fail = diverged OR mean attitude error over the episode > 5° (cpu_score rollout_one_core; position plays no part).
Gate: the trace's recomputed verdict == the cached all-in fails for the unit (s2 u99990123: 4 == 4; s1: 3 == 3).
(Fixed in controller ABI 82 (03/12): these runs are --track, so their hold pool flies the tracking branch on a zero table, where col 34 is the 1 m crash flag; the verdict now has its own col 36 = recomputed scorer criterion = cached fails, 4 = 4 = 4.)

- **All fails start in the first ~0.3–0.7 s.** pole3 feeds the student ≈ 3× the raw altitude error (t=0, s2 ep81:
  raw −0.176 m, fed −0.529). The student swings the collective hard (T −0.20 → +0.22 by 0.7 s, pwm mean 0.53 → 0.90,
  altitude overshoot −0.17 → +0.36 m). Near motor saturation the attitude loses authority: tilt 23° at 0.7 s, a flip
  (≈180°) by 1.0 s. TR, fed the raw error, on the SAME episodes: T within ±0.14, pwm ≈ 0.73, peak attitude 9° at
  0.1 s, recovered.
- s2 u123: 4/4 fails are flips (max attitude ≈ 180°); s1 u123: 1 flip + 2 near-misses (peak 56–58° at ~0.35 s,
  recovered to 0.6–1.2°, mean 5.04° / 5.01° — just over the 5° line).
- Mechanism: the pole3 stiffening (×3 proportional on altitude) + collective saturation → loss of attitude
  authority during the initial transient. Not integrator windup (the integral is small that early; the huge
  alt_err values come after the flip).
