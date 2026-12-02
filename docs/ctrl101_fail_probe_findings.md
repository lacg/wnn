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
