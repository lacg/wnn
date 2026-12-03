# CTRL-103 — TR + altitude integrator (TRI): prereg

**Status: FROZEN (Luiz 02/12/2026 ~21:00 EST: "freeze the prereg as drafted"; anti-windup clamp on nominal g / PD limits confirmed model-free; go on the ABI 80 trainer change).** Arm approved 02/12 ~18:05 EST.
Luiz freezes this file. Nothing has flown, and nothing can fly before the prerequisite below lands
(controller ABI 80).

Driver: `logs/controller/ctrl103/queue_tri.sh`. It has been run DRY only (see "DRY").

Vocabulary (CLAUDE.md):
- TRAIN = DAgger + the GA search folds.
- VAL = stage-select on the 20 VAL units (tuning, never reported).
- TEST = the 35 CF2.1 units 99990101–99990135, read once by `ctrl101/track.py` and `ctrl83/allin.py`.

In-run HEADLINE and gen lines are TRAIN/VAL numbers. They never decide anything.

## Why

CTRL-101 closed on 02/12 (`docs/ctrl101_trajectory_tracking_prereg.md`, "Read + decision"):
- R1 passed, R2 failed, R3 not supported.
- Luiz accepted two controllers: **TR** for tracking, **l2bnmp_mocap** for hover.

TR still loses 345–503 of 3,500 episodes at T = 15 s on the tracking all-in, and 499–838 at T = 5.5 s.
`docs/ctrl101_fail_probe_findings.md` traced these crashes:
1. **They are WNN-specific.** At T = 15, 462 of TR s1's 464 fails are on episodes MPCOF est-fed survives.
2. **They are vertical.** At all/T = 15, every one of the 394 crashes that has a scoring window is z-dominated
   (z RMS 0.73–0.74 m vs xy 0.19–0.21 m). At T = 5.5 it is 757 of 757. Crashes inside the ramp have no window and
   are not in this count.
3. **Every traced crash is a CLIMB** (unit 99990127, thrust factor 1.17). Tilt is ≤ 5° at every crash. There are two
   kinds:
   - a launch climb within ~1.4 s, at vz ≈ +0.6 m/s;
   - a slow drift at +0.07–0.14 m/s that crosses the 1 m crash line after 16–47 s.
4. **Strong airframes (mean `dist_motor_asym` ≥ 1.05) fail 4–5× more than weak ones** on the nominal cell.
   - The student's collective anchor is the NOMINAL hover pwm. On a +17 % unit that leaves ~+1.7 m/s² of excess lift.
   - The WNN pulls the collective down by only 0.07–0.15 when the error is already −1 m.
   - It has no altitude integral: `alt_err` is fed raw (`--alt-integral off`).
   - Survivors on the same unit sit 0.08–0.22 m ABOVE the reference, a one-sided bias.
5. **MPCOF carries a larger, bounded z offset** (survivor z RMS 0.22–0.24 m at nom/T = 15) but never runs away.

`--alt-integral` (Block 10 L3, ABI 51, `phased_ga.py:3643`) puts an integrator on the altitude error. It changes
three things identically: the DAgger label's altitude PD, every classical rival's altitude PD, and the student's
`alt_err` input (which becomes the reshaped error). The student then gets a signal that grows while the error persists,
which is exactly what a nominal anchor on a strong airframe lacks.

### Prior evidence, and why tracking is a different target

Block 10 tested pole3 on HOLD:
- `docs/ctrl48_block10_2x2_prereg.md`: L3 reference rows 15/11.
- `docs/ctrl48_block10b_prereg.md`: arms P/H, closed 16/11 with nothing adopted.

The result was pos −0.025 to −0.028 m and err +0.06 to +0.09°, with more fails than C. It was not adopted.

On the MPCOF reference rows, pole3 changed only the vertical channel. Hold |dz| fell 0.195 → 0.044 m, |dx| / |dy|
were identical, and attitude moved by ≤ +0.009° err.

Tracking is a different target for two reasons:
- **The hold read cannot see the failure mode.** The hold all-in counts only ATTITUDE instability as a fail, so a 1 m
  altitude excursion there is a pos number. The tracking read's crash line is the 3-D error > 1.0 m (D7), and that is
  exactly where TR loses its episodes.
- **The target is different.** Block 10 asked for a few cm of hold droop, paid for in attitude. CTRL-103 asks the
  integrator to remove a runaway: an unbounded climb that ends the episode.

The base also differs from block 10's ABI-52 C:
- mocap sensing;
- the privileged, drop-infeasible teacher;
- the tracking mix and its ev/ar rows;
- the 2 s horizon.

So block 10's attitude cost may or may not replicate. The secondary (hover) read measures it.

## Hypothesis

TRI (TR + `--alt-integral pole3`) fails fewer tracking all-in episodes than TR at T = 15 and T = 5.5, on a
majority of seeds and in total. It does so without worse RMSE3 / RMSExy / MEDxy / max.

Mechanism: the crashes that disappear are the strong-airframe climb runaways, and the vertical share of what remains
falls.

Model-free check:
- The integrator integrates a MEASURED error (target − z from the mocap sensor) inside the input.
- Its gains (pole3: e_eff = 3e + ω·I, vz_eff = 1.5·vz, ω = 2) and its anti-windup clamp come from the altitude PD the
  teacher and rivals already use, built on the NOMINAL airframe constants, as `--anchor-mass nominal` already does.
- No observer, no disturbance estimate and no MPCOF part enters the student.

## The setting: pole3 (not pi)

- **pole3** puts all three closed-loop poles at −ω (ζ = 1): k_p = 3ω², k_d = 3ω, k_i = ω³. It is stiffer on the error
  itself AND it integrates.
- **pi** keeps the PD's gains and adds k_i = ω³/4, which is 1/8 of the Routh limit. It is a slow droop remover.

Of the two crash kinds, the launch climb happens within ~1.4 s. A slow integral cannot catch it; the 3× proportional
stiffness can. The drift climb (16–47 s) is the integral's natural target. pole3 therefore addresses both kinds, and
pi mainly the second.

pole3 also has the precedent: block 10's comparator rows and arms P/H used it, so the hover cost can be read against a
known setting. pi stays a follow-up only if pole3 removes the drift crashes and not the launch ones (see the outcomes).

## Arm and lineage

| arm | what it tests | recipe | tag / scorer id |
|---|---|---|---|
| **TRI** | does the altitude integrator remove TR's climb-runaway tracking crashes without a tracking-accuracy cost | the flown a78 `l2bnmp_mocap_tr_full_sN` argv (deduped by `ctrl48/rebuild_argv.py argv`), save paths renamed to `_a80_…_mocap_tri_full_sN`, + `--alt-integral pole3` | `C-S2-d_wposx2_a80_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_tri_full_sN` / `l2bnmp_mocap_tri_sN` |
| TR (control, NOT re-flown) | the pairing partner | flown a78 | `…_a78_…_mocap_tr_full_sN` / `l2bnmp_mocap_tr_sN` |

- Seeds s1–s3 (31337001–003), the same seeds as TR, paired by seed. Order s1, s2, s3; one run at a time.
- Everything else is TR's, token for token:
  - `--num-eval-folds 5` (accumulate);
  - `--val-units 20 --select-tail p99`;
  - BINARY E/I pairs;
  - h2 (`--steps 2000`);
  - the mocap sensor;
  - the privileged teacher;
  - the TR tracking flags (`rows:ev+ar`, VAL figure T = 5.5);
  - `--max-cells 1000000000` (no cell cap in force, as on every flown _pipeN-era recipe).

### Lineage call

- **ABI 79 does not need a fresh control.** ABI 79 (568201be) added only the opt-in per-step trace on
  `score_controllers_cpu`: `cpu_score.rs`, `track_trace.rs`, the `lib.rs` registration, the facade and tests. No
  trainer file changed (`dagger_train.rs`, `calib_sampler.rs`, `record_ops.rs`, the Metal search kernels). The ABI-79
  re-dump of TR s1 nom T = 15 was bit-identical to ABI 78 on all 3,500 episodes. So flag-off training under 79 equals
  78, and the a78 TR runs would be the valid pair for a run trained on 79.
- **But TRI cannot be trained on ABI 79 at all** (see "Prerequisite"). It needs ABI 80, which changes the trainer.
- **Pairing on ABI 80:** the a78 TR sN remain the valid pair IF the ABI-80 install passes the controller determinism
  gate (`scripts/ctrl_determinism_gate.sh`: fly legs on 79 and 2× on 80, compare; flag-off identity).
  - The gate base must be the TR s1 .out (tracking + mocap + privileged teacher), not the hold base, so the flag-off
    path it certifies is the one TRI changes.
  - If the gate FAILS, TR s1–s3 are re-flown at a80 as the control first (3 runs, ~3.6 h), and the pairing moves to
    them.

## Prerequisite: controller ABI 80 (the blocker)

**On the current tree (ABI 79), `--alt-integral` is REFUSED with the position sensor, in both Python and Rust:**
- Python: `EpisodeConfig.pos_sensor_kwargs()` (`training.py:647`) raises. `phased_ga.episode_config_from_args`
  calls it at argument resolution (`phased_ga.py:4957`), so TRI's argv cannot even resolve. `stress_kwargs`
  (`training.py:840`) calls it too, so no mocap-scored row (WNN or rival) can carry the integrator.
- Rust: `RewardGatedConfigPacked::validate_pos_sensor` (`dagger_train.rs:864`) refuses: "the teacher (truth) and
  the student (sensor) would need separate altitude integrators".

The reason is real. The trainer's `sense_altitude` (`episode_regime.rs:99`) shapes the TRUE altitude once per step,
and that single read feeds both the teacher's PD and the student's `alt_err`. With a sensor, the student must
integrate what it MEASURES.

The scorers are already right:
- `cpu_score.rs:485` and the Metal twin shape `sim.pos_obs()`, the measured state.
- The rival scorer (`dagger_train.rs:5038`) shapes the measured z too.

ABI 80 work list (a rust-code task, not part of this prereg):
1. **Trainer: two integrators per episode.**
   - The teacher's integrator stays on the truth, so the label is unchanged.
   - The student's integrator runs on `sim.pos_obs()` (z, vz), and the student's `alt_err` reads it.
   - Sites:
     - the DAgger rollouts (`dagger_train.rs` ~2130/2207 and ~2711/2728);
     - `calib_sampler.rs:155/169` (the student's thresholds must be fitted on the sensed, shaped input);
     - `record_ops.rs:113/121/217`;
     - the imitation probes.
   - Drop the `alt_integral` clause of `validate_pos_sensor`.
2. **Python:** drop the refusal in `EpisodeConfig.pos_sensor_kwargs`.
3. **Tests (cargo, `--no-default-features`):**
   - flag-off bit-identity of the trainer with a sensor;
   - sensor = truth (no sensor) ⇒ the two integrators coincide bit for bit;
   - CPU/GPU parity of the scorers with sensor + integrator on;
   - a tracking + pole3 + mocap trainer smoke.
4. **Row-B probe (test-only):** `scripts/ctrl_indi_val_fixture.py` writes `alt_integral` into the fixture, and
   `rival_probe_tests::test_units_rival_rows_track` reads it, so rows A / B / B88 can be scored with pole3.
   Precedent: the hold probe `test_units_reference_rows_alt_integral_pole3`.
5. **Install:** `maturin develop --release -m controller/Cargo.toml` (swap-free), facade `EXPECTED_ABI` 80, then the
   determinism gate above.

## TEST read (report-only, touched once per controller; mocap for every row)

| read | what | command / cache |
|---|---|---|
| 1. Tracking all-in = THE read | 35 × 100 per T ∈ {15, 5.5, 3.5}; cell `all` | `track.py score l2bnmp_mocap_tri_sN --T 15,5.5,3.5 --cell all` (the run's argv carries pole3; the student's `alt_err` is shaped at score time as in training) |
| 2. Nominal tracking | context, does not decide | the same with `--cell nom` |
| 3. Hover = the 10 s hold all-in under mocap | secondary | `ctrl83/allin.py score l2bnmp_mocap_tri_sN --horizon 10 --pos-sensor mocap` + `allin_pos.py` |
| 4. Mechanism | fail-probe H1 z split on the all cell, T = 15 and 5.5, TRI sN vs TR sN | `ctrl101/fail_probe.py dump/report` (dumps in `ctrl101/data/failprobe/`) |

The reference, crash line, metrics, window, aggregation and units are CTRL-101's, unchanged.

TR's values are its existing caches. Tracking all-in, 35 × 100, mocap (succ % / RMSE3 / RMSExy / MEDxy / max / fails):

| T | s1 | s2 | s3 |
|---|---|---|---|
| 15 | 86.7 / 0.1881 / 0.1204 / 0.1079 / 0.3707 / 464 | 85.6 / 0.1504 / 0.0775 / 0.0667 / 0.3767 / 503 | 90.1 / 0.1717 / 0.1116 / 0.0980 / 0.3622 / 345 |
| 5.5 | 76.1 / 0.2391 / 0.1573 / 0.1351 / 0.4241 / 838 | 80.4 / 0.2335 / 0.1770 / 0.1565 / 0.4244 / 686 | 85.7 / 0.2239 / 0.1541 / 0.1360 / 0.4211 / 499 |
| 3.5 | 27.4 / 0.4191 / 0.3727 / 0.3383 / 0.7457 / 2541 | 0.0 / 0.5211 / 0.4623 / 0.4179 / 0.9524 / 3499 | 31.3 / 0.4442 / 0.4091 / 0.3674 / 0.7887 / 2404 |

Hover (10 s hold all-in, mocap; err ° / steady ° / pos m / fails):

| | s1 | s2 | s3 |
|---|---|---|---|
| TR | 0.975 / 0.858 / 0.243 / 0 | 0.971 / 0.833 / 0.294 / 0 | 1.129 / 1.211 / 0.235 / 0 |
| l2bnmp_mocap (hover base) | 0.693 / 0.519 / 0.221 / 0 | 0.760 / 0.537 / 0.195 / 0 | 0.732 / 0.536 / 0.254 / 0 |

### Rivals (context rows, never pairing partners, never deciding)

The rivals are re-scored ONCE with `--alt-integral pole3`, because the integrator changes their altitude law too.
They are shown BESIDE the unchanged rows.
- **Est-fed rows** (`mpcofA`, `pid` derived-outer diagnostic, `lqi`): `track.py score <k> --alt-integral pole3`.
  - This option was added for this prereg. It is a rival-only re-score: `track.py` builds the rival config from
    `l2bnm_s1`'s run args, and the flag replaces its `alt_integral`.
  - Caches get `+ai-pole3` after the sensor tag. Off is byte-identical to CTRL-101.
  - It refuses a WNN id (a WNN carries its run's own setting) and refuses `mpcofB` until item 4 of the prerequisite
    lands.
- **Rows A / B / B88:** the cargo probe, once its fixture carries `alt_integral` (prerequisite item 4).
- **Table:** `scripts/ctrl_seed_table.py --experiment track --pos-sensor mocap` prints these rows as
  `<row> [alt-integral pole3]` under the unchanged rivals when cached.
- Expectation (context): MPCOF's bounded z offset shrinks, so its RMSE3 falls. Its RMSExy should not move.

## Decision rule (to be frozen)

> Pairs are TRI sN vs TR sN, seeds s1–s3, on the TEST read only. The standard is "consistently better in the
> expected direction and not worse elsewhere", read over the whole vector, with no magnitude bar. Flat counts as
> "not better". Succ / stable is floored from fails.
>
> **P — TRI is the better tracking controller.** On the tracking all-in, at EACH of T = 15 and T = 5.5:
> - (P1, the climb crashes) TRI's total fails over s1–s3 are LOWER than TR's total, AND TRI has fewer fails than TR on
>   ≥ 2 of 3 seeds.
> - (P2, not worse) RMSE3, RMSExy, MEDxy and max are each NOT higher than TR's on a majority of seeds (higher on at
>   most 1 of 3). The expected direction is RMSE3 down (TR's ~0.145 m RMS z error is the integrator's target) and
>   RMSExy flat.
> - (P3, not worse on hover fails) on the 10 s hold all-in, TRI's total fails over s1–s3 do not exceed TR's (= 0)
>   by more than 5 % proportional, so zero; AND TRI has more fails than TR on at most 1 seed.
>
> P1, P2 and P3 must all hold.
>
> T = 3.5 is the authority edge: TR and MPCOF est-fed fail there together, and ~18° of tilt is needed. It is
> REPORTED for every metric and read through the pairing, and it does not decide. A TRI fail increase at 3.5 on ≥ 2
> seeds is flagged to Luiz in the read.
>
> Tracking attitude err / steady are our own metric, with no comparator. They are reported and weighed by Luiz, and are
> not a mechanical fail (as in CTRL-101).
>
> **Disclosure on P2.** The RMSE / MED / max values are success-conditioned. If TRI rescues the strong-airframe
> episodes, the survivor set changes. The read therefore also reports RMSE3 / RMSExy over the episodes BOTH arms
> survive (paired by unit and episode, from the fail-probe dumps, T = 15 and 5.5). That number does not decide. It is
> what Luiz reads if P2 misses by a hair.
>
> **S — secondary, hover (does not decide adoption as the tracking controller).** On the 10 s hold all-in under mocap:
> - (S1, vs TR: does the hover cost shrink?) "Shrinks" = err lower on ≥ 2 of 3 seeds AND steady lower on ≥ 2 of 3 AND
>   pos not higher on ≥ 2 of 3. "Grows" = err or steady higher on ≥ 2 of 3; that is block 10's attitude cost
>   replicating. Anything else is mixed.
> - (S2, vs l2bnmp_mocap sN: one controller?) CTRL-101's R2 letter: (D) total fails do not exceed the base's (0)
>   by more than 5 %, i.e. zero; (E) more fails than the base on at most 1 seed; (F) err not higher on a majority,
>   steady not higher on a majority, and pos (non-failed episodes) not higher on a majority.
>
> **M — mechanism (report-only).** From the fail-probe dumps (all cell, T = 15 and 5.5), per seed, TRI vs TR:
> - (M1) crashes on strong units (mean asym ≥ 1.05) fall, and the strong band carries at least its TR share of the
>   drop;
> - (M2) the z-dominated share of the windowed crashes (rmse_z > rmse_xy up to the crash; TR s1: 394/394 at T = 15,
>   757/757 at T = 5.5) falls;
> - (M3) the survivors' strong-band z RMS falls.
>
> "Consistent" = M1 and M2 on ≥ 2 of 3 seeds at T = 15.
>
> **Outcomes.**
> 1. **P passes, M consistent:** TRI replaces TR as the tracking controller. Claim: the altitude integrator removes the
>    climb runaways. The hover base stays l2bnmp_mocap unless S2 passes.
> 2. **P passes, M not consistent:** TRI replaces TR by the rule (Luiz confirms). The mechanism claim is NOT made, and
>    the read says what moved instead.
> 3. **P passes and S2 passes:** TRI is the candidate for ONE controller. This answers Luiz's planned "tracking winner
>    vs hover winner on hover". Luiz decides, and an n = 5 extension is his call.
> 4. **P1 passes but P2 or P3 fails:** a trade (fewer crashes, at a cost). It is not adopted mechanically; Luiz reads the
>    whole vector.
> 5. **P1 fails:** the integrator is not the lever as built. The read states which crash kind survived, from crash time
>    (< 2 s = launch, later = drift) via `fail_probe.py` WHEN plus `trace_probe.py` on unit 99990127. Next steps:
>    - only the drift climbs gone → nothing new to try with pi (pi is weaker on the launch);
>    - launch climbs persisting → hand to flight-dynamics (anchor vs true hover thrust at the ramp; out of scope for a
>      model-free lever if it needs the thrust factor);
>    - neither kind gone → check that the student reads the shaped `alt_err` (trace column 31).
>
> In every case Luiz reads the whole vector and may overrule a hair-thin miss (house practice). Every overrule is
> written into this file next to the numbers. Nominal tracking, the in-run HEADLINE / gen lines and every VAL number
> never decide anything.

## Stop / extend

- One run at a time, nice 5, idle-gated (`pgrep … phased_g[a]`).
- The controller yields to the IDS worker: it waits for ≥ 10 GB available (TR peak RSS was 6.75 / 8.17 / 7.23 GB).
- No automatic stop on results. Luiz reads at n = 3.
  - s4/s5 would need TR s4/s5 first: TR never flew them, and the driver refuses an unpaired seed.
- Stop files in `logs/controller/ctrl103/`: `stop` (stop before the next run), `stop_after_s<N>`.
- Attempt-3 rule: a run that fails 3 times for the same reason is DEFERRED. A resolver or trainer refusal of the
  integrator under mocap is the prerequisite not having landed. That is a stop, not a retry.

## Leakage notes

- TEST units are disjoint from TRAIN and VAL (`val_units.checked_val_unit_seeds`, as in CTRL-101).
- Thresholds are the run's own TRAIN-seed calibration, refitted on the shaped `alt_err`.
- The integrator reads the MEASURED altitude for the student; only the training teacher (a privileged labeller,
  CTRL-92/100) sees the truth.
- The rival pole3 rows and the TR / l2bnmp_mocap rows are context and pairing partners. None of them is tuned on
  TEST.

## Compute (estimate; the END lines measure it)

| item | estimate |
|---|---|
| ABI 80 (engineering) | cargo suite ~10–15 min; determinism gate 3 small legs |
| Training | 3 × ~71 min (TR walls 77.3 / 71.8 / 63.8 min; driver budgets 1.25 h each) ≈ **3.6–3.75 h** |
| Post-END scoring per seed, background, nice 15, under the shared CTRL-101 score lock `/tmp/c101q_score.lock` | tracking all ~10 min + nom ~9 min + hold ~1.5 min (TR's C101Q lines) + 2 fail-probe dumps ~8 min ≈ **30 min**, overlapping the next run |
| At arm | rival pole3 rows (mpcofA / pid / lqi × 2 cells × 3 T ≈ 10 min; mpcofB ≈ 5 min per cell) + the TR s1–s3 fail-probe dumps (s1 cached; ~16 min) |

**Wall ≈ 4.5 h from "go" to the n = 3 read, after ABI 80 is installed.**

## DRY (02/12/2026 ~19:05 EST, ABI 79 installed; `C103Q_DRY=1`, log `logs/controller/ctrl103/dry.log`)

All 3 argv validated against the flown TR sN:
- The token diff is −2 / +4: the two save paths, plus `--alt-integral pole3`.
- The resolver hash, excluding `alt_integral` and the save paths, is equal per seed: s1 `451aec9ff7da34c6`,
  s2 `d3cf3cf059cbd0f2`, s3 `b7c8556e4c6a2367`.
- Every other check passed: same tracking token `rows:ev+ar`, tilt 40, HOLD-REF zero, ctbr, AR 10, 5 folds, 35 units,
  val 20 p99, the privileged teacher, `MOCAP=1`.

**BLOCKED:** `PSK REFUSED`, the position sensor refuses alt_integral, as expected on ABI 79. A live start aborts until
ABI 80.

TR's tracking and hold caches and the hover-base caches are present; `cells.py` maps `l2bnmp_mocap_tri_sN`.

## Frozen before TEST (at freeze)

- The CTRL-101 reference, crash line, metrics, window, aggregation, units and episodes, and mocap for every row.
- The TRI argv (TR sN + `--alt-integral pole3`) and the resolver hashes above.
- The decision rule above.
- The blob hashes of the driver and scorers, taken at the freezing commit:
  - `logs/controller/ctrl103/queue_tri.sh`
  - `logs/controller/ctrl101/track.py`
  - `logs/controller/ctrl101/fail_probe.py`
  - `logs/controller/ctrl83/cells.py`, `allin.py`, `allin_pos.py`
  - `scripts/ctrl_seed_table.py`

## Open at READY (for Luiz)

1. **The ABI-80 prerequisite** (two integrators under the sensor) must be built, tested and installed first. Without it
   TRI cannot fly under mocap. Flying TRI on truth sensing instead would break the pairing with TR (a mocap run), and
   is not proposed.
2. **pole3 vs pi.** pole3 is recommended (above). pi is a follow-up only under outcome 5.
3. **The gate base for the ABI-80 determinism gate** = TR s1 .out (recommended) rather than the hold base.

## Amendment 1 (02/12/2026 ~23:20 EST, Luiz: "row B / B88 with pole3: option 1") — report-only rows, no rule change

- `logs/controller/ctrl101/track.py`: `mpcofB` accepts `--alt-integral` (the refusal is removed); `score_rowb` applies
  the mode to the episode config, so the ABI-80 fixture carries `alt_integral` (written to its own fixture dir
  `<cell>_fig8_T<T>_ai-<mode>`, the off fixtures are untouched); the row-A gate compares against the matching
  `mpcofA+ai-<mode>` cache. WNN scoring paths are unchanged. New blob hash: `64d5950c63a8c49cede441045939faa5956290cf`.
- Rows A / B / B88 [alt-integral pole3] are context rows beside the unchanged off rows; they decide nothing (P1–P3,
  S1–S2 are TRI vs TR only).
- Re-score: `logs/controller/ctrl101/rescore_rowb_ai.sh` (under the C101Q/C103Q score lock), 'C103Q BASELINE mpcofB
  +ai-pole3' lines in ctrl48/runs.log.

## Read (03/12/2026 ~01:05 EST, n=3, TEST; C103Q DONE 00:15 EST)

| T=15 all-in | TR s1 / s2 / s3 | TRI s1 / s2 / s3 |
|---|---|---|
| fails | 464 / 503 / 345 (Σ1312) | 115 / 33 / 88 (Σ236) |
| RMSE3 | 0.188 / 0.150 / 0.172 | 0.112 / 0.091 / 0.101 |
| RMSExy | 0.120 / 0.077 / 0.112 | 0.104 / 0.085 / 0.093 |
| MEDxy | 0.108 / 0.067 / 0.098 | 0.092 / 0.075 / 0.078 |
| max | 0.371 / 0.377 / 0.362 | 0.354 / 0.344 / 0.346 |

| T=5.5 all-in | TR | TRI |
|---|---|---|
| fails | 838 / 686 / 499 (Σ2023) | 232 / 28 / 118 (Σ378) |
| RMSE3 | 0.239 / 0.234 / 0.224 | 0.169 / 0.160 / 0.162 |
| RMSExy | 0.157 / 0.177 / 0.154 | 0.150 / 0.153 / 0.150 |
| MEDxy | 0.135 / 0.156 / 0.136 | 0.130 / 0.135 / 0.132 |
| max | 0.424 / 0.424 / 0.421 | 0.395 / 0.376 / 0.377 |

| hold all-in 10 s mocap | TR | TRI |
|---|---|---|
| err ° | 0.975 / 0.971 / 1.129 | 0.937 / 1.399 / 1.143 |
| steady ° | 0.858 / 0.833 / 1.211 | 0.797 / 1.292 / 0.977 |
| pos m | 0.243 / 0.294 / 0.235 | 0.191 / 0.232 / 0.134 |
| fails | 0 / 0 / 0 | 5 / 10 / 6 (Σ21) |

- **P1 PASS** at T=15 and 5.5 (fails lower in total and on 3/3 seeds).
- **P2 PASS** (T=15: RMSExy and MEDxy higher on s2 only; everything else lower 3/3. T=5.5: all four lower 3/3).
- **P3 FAIL** (21 hold fails vs 0).
- → **Outcome 4: a trade** (tracking crashes −82 % / −81 %, every accuracy column better, at the cost of 21 hold fails
  in 10 500). Not adopted mechanically; Luiz reads the whole vector.
- S1 (hold vs TR): **grows** on err (higher on s2, s3), steady mixed (lower s1, s3), pos lower 3/3.
- S2 (vs l2bnmp_mocap): fails at D (fails > 0).
- M: strong-unit crashes fall 3/3 (177→58, 178→5, 174→65); z-dominated share falls on s2 (6/10), s3 (69/73) but
  not s1 (77/77) → consistent (2/3).
- Flag (T=3.5, not deciding): TRI fails increase on s1 and s3 (2541→3496, 2404→3413).
