# CTRL-101 — figure-8 trajectory tracking: prereg

**Status: FROZEN (Luiz 02/12)** — "yes, freeze with the defaults and launch" (~09:05 EST): VAL = one fixed T = 5.5 figure
(`--track-eval-T 5.5`, the documented deviation from D6); T = 3.5 counts in R1 (read through the T0 pairing); mocap sensing for
every row. This commit is the freezing commit; nothing had flown before it. Design and decisions:
`docs/ctrl101_trajectory_tracking_design.md` (§1–§10, D1–D12 approved by Luiz, Amendment 1 = the tracking law,
Amendment 2 = the exact attitude map everywhere + one 40° clamp). CTRL-102 is closed: **training horizon = 2 s (h2)**
(`docs/ctrl102_training_horizon_ladder_prereg.md`, final section). Controller ABI 78 is installed (02/12 02:16 EST;
the flag-off determinism gate passed against ABI 76 on the l2bnmp mocap h2 base, and cargo ran 609 tests with 0 failed).

Vocabulary (CLAUDE.md): TRAIN = DAgger + GA search folds; VAL = stage-select on the 20 VAL units (tuning, never
reported); TEST = the 35 CF2.1 units 99990101–99990135, read once by `logs/controller/ctrl101/track.py` and
`ctrl83/allin.py`. The in-run HEADLINE and gen lines are VAL/TRAIN-horizon numbers. They are never the read and are
never put next to a TEST number.

## Hypothesis

A WNN trained on the tracking mix, with the velocity-error (ev) and feed-forward (ar = a_ref(t+0.15)) inputs, tracks
the figure-8 better than the hold-trained base fed the moving reference. It does so across the whole vector, at every
TEST period, on the all-in tracking cell, and it is not worse on the 10 s hold all-in. Second, the ablation: the ar
rows carry part of that gain. Without them the student can only track by lag (design §2: "tracking by lag").

Model-free: every new input is the reference, or the reference minus a measured state. The student's tilt law uses
g only and no drag constant (Amendment 2 change 2). The privileged MPCOF teacher (Amendment-1 law, true k_d) is a
training-only labeller. No observer and no MPCOF part enters the student.

## Arms

All arms use seeds s1–s3 first. Luiz then decides s4–s5 (per arm). Base seeds 31337001+, TEST units 99990101–99990135,
`--val-units 20 --select-tail p99`, `--num-eval-folds 5` (accumulate), BINARY E/I pairs (the base's mode), training
horizon 2 s (`--steps 2000`, dt 1 ms).

| arm | what it tests | recipe | tag / scorer id |
|---|---|---|---|
| **T0** (control) | the hold-trained base on a moving setpoint, not retrained. e_x/e_y read p_ref − p and there are no new rows | the flown a75 `l2bnmp_mocap_full_sN` winners, re-scored by `track.py` with `--track-tilt-clamp-deg 40` (Amendment 2: test-time only, recorded as `student_tilt_clamp` + `__clamp40`) | `C-S2-d_wposx2_a75_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_full_sN` / `l2bnmp_mocap_sN` |
| **TR** | tracking training + ev + ar inputs + the tilt-law tracking branch (exact map, a = ar + ωn²·e + 2ζωn·ev) | flown a75 sN argv + `TRACK_FLAGS --obs-acc-ref-xy` | `..._a78_..._gt_l2bnmp_mocap_tr_full_sN` / `l2bnmp_mocap_tr_sN` |
| **TR−a** | does the feed-forward input carry the gain (observability ablation) | TR without `--obs-acc-ref-xy`. Its tilt law has no ar term (Amendment 2) | `..._a78_..._gt_l2bnmp_mocap_trna_full_sN` / `l2bnmp_mocap_trna_sN` |
| rivals | context and comparator rows, not pairing partners | see "Rivals" | `mpcofB` (rows A/B/B88), `mpcofA`, `pid`, `lqi` |

### Exact flags per arm

Base = the flown a75 `l2bnmp_mocap_full_sN` argv, deduped by `ctrl48/rebuild_argv.py argv`. Only the two save paths
are renamed `_a75_…_mocap_full_sN` → `_a78_…_mocap_<tr|trna>_full_sN`. The tracking tokens are then appended.

`TRACK_FLAGS` (TR and TR−a). Every value is explicit and equals the CLI default:
```
--track fig8 --track-T-range 3.5 20 --track-hold-frac 0.25 --track-ramp-frac 0.25 --track-ramp-s 1.0 --track-rotate
--track-lead-s 0.15 --track-max-tilt-deg 40 --track-crash-m 1.0 --track-teacher ff --track-eval-T 5.5
--track-test fig8:15,5.5,3.5 --track-laps 4 --obs-vel-err-xy
```
TR adds `--obs-acc-ref-xy`. TR−a does not.

The flown base argv for s1 is shown below. s2 and s3 differ only in `--base-seed` and the tag:
```
--levels 16 --lamarckian --max-cells-strict --conns-gens 5 --conns-patience 3 --memory-gens 120 --memory-patience 2
--pop 50 --num-eval-folds 5 --check-interval 2 --magnitude-aware-patience --eval-episodes 100 --memory-eval-episodes 200
--steps 2000 --tilt 5.0 --fit-aggregation zscore --zrank-clamp 3.0 --gate-stable 0.70 --gate-err 8.0 --delta-gamma 1.0
--grid-bits 24 --grid-output-neurons 256 --test-episodes 100 --holdout-pop-sample 8 --runs 1 --memory-mode BINARY
--airframe cf21_brushless --disturbance L4C --teacher mpcof --obs-peraxis-p --obs-peraxis-i --no-obs-peraxis-yaw
--obs-yaw-err --obs-yaw-err-i --obs-collective-cmd --obs-alt-err --obs-vz --translation --reward-lambda-alt 0
--grid-state-neurons 0 --max-state-neurons 0 --skip-stages connections,bits --max-output-neurons 512
--max-cells 1000000000 --teacher-hover derived --xy-offset 0.5 --obs-pos-err-xy --obs-vel-xy --att-err-ref tilt
--neurons-gens 15 --neurons-patience 3 --eval-mem-budget auto --rotor-drag 0.78 --motor-lag-s 0.20 --output-mode ctbr
--action-repeat 10 --ctbr-delta-law --delta-leak 0.7 --delta-max 0.6 --rg-gate off --fit-weight-err-sq 0.2557
--fit-weight-stable 0.2045 --fit-weight-steady 0.3580 --fit-weight-pos 0.1818 --receptive-fields axis --rf-cross 0.2
--calib-episodes 200 --drop-constant-features --test-seeds 99990101 … 99990135 --base-seed 31337001
--obs-att-bias-pred --write-rule vote --vote-share 0.1 --val-units 20 --select-tail p99 --yaw-centred-ladder dense
--yaw-integral-leak 0.9995 --obs-tilt-ref-err --zrank-pos-floor auto --obs-yaw-from-att-est --delta-max-yaw 0.5
--ctbr-gamma 1 2 2 3 --gyro-z-ladder dense --gyro-xy-ladder dense_hold --anchor-mass nominal --teacher-privileged
--teacher-drop-infeasible --save-stage-checkpoints logs/controller/ctrl48/ckpt_<tag> --save-winner
logs/controller/ctrl48/<tag>_winner.yaml.gz --pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01
--pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07
```
Resolved-config hashes are taken over the args, the CTBR config and the EpisodeConfig, excluding the tracking keys and
the save paths. Per seed they equal the flown base's: s1 `fb4925b6bb23dbe5`, s2 `0b66e52bec0477f7`,
s3 `44f1b30b77c546a7` (the DRY below). The tracking provenance tokens are TR
`track:fig8:T[3.5,20],hold=0.25,ramp=0.25/1s,rot,lead=0.15s,tilt=40,crash=1m,eval=5.5+rows:ev+ar` and TR−a the same
with `+rows:ev`.

Note that `--max-cells 1000000000` carries over from the base: no cell cap is in force (as for every flown _pipeN-era
recipe).

## Training mix (D3, as built)

The trainer DAgger rollouts use 25 % hold episodes (zero table) and 75 % figure-8. T is drawn log-uniform from
[3.5, 20] s, with phase φ0 ~ U[0, T), direction ±1 and rotation ψ_r ~ U[0, 2π). 25 % of starts ramp from hover (1 s
smoothstep). The other 75 % start ON the reference AT SPEED, with the xy-offset / init-vxy jitter. Each episode's
reference is drawn after the collective jitter, so with tracking off the RNG stream is untouched.

The GA-search folds (5 accumulate folds, CRN) fly a randomised per-episode figure, always from hover with the ramp
(Amendment 2: the scorers' ICs carry no initial velocity, so at-speed starts are trainer-only). At 2 s a fold episode
therefore sees 1 s of ramp and 1 s of figure. The GA fitness pos term is the tracking error on those folds.

Calibration (`--calib-episodes 200`) flies the TRAIN mix. `refuse_constant_track_rows` refuses the run if an enabled ev
or ar row calibrates constant (design §2.1 item 8). It is exercised end to end by `tests/controller_ctrl101_tracking.py`.

The teacher is TT-0 plus Amendment 1: a_ff = a_ref(t+0.15) + k_d·v_ref(t+0.15) with the TRUE drag (privileged), the
exact thrust-vector map, the collective ff for tilt, and the 40° clamp. Hold episodes in a tracking run fly the
same law on the zero table (one teacher law per run).

## VAL protocol (D6, as built)

Stage-select picks among the stage winners on the 20 VAL units (disjoint from TRAIN and TEST, checked), using the
p99 tail rule. **As built, a VAL pool flies ONE fixed figure at the training horizon**: `--track-eval-T 5.5` gives
2 s = the 1 s ramp + 1 s of the T = 5.5 figure (phase 0, +1, no rotation). D6 as written ("10 s figure-8 at the TEST
T set + hold") is NOT implemented. It would need a separate VAL horizon and a multi-reference VAL (code + ABI). The
in-run TEST block flies the same 2 s figure. It is not the read.

## TEST read (report-only, touched once per controller)

All rows are scored **under the lab-mocap sensor** (CTRL-100 standard). The driver sets `ALLIN_POS_SENSOR=mocap` for
every row: WNN, row B probe and rivals. Caches are named `…__track_<cell>+pos-mocap-087307d6_fig8_T<T>[__clamp40].json`.

1. **Tracking all-in = THE read (D1).** Command:
   `track.py score <id> --T 15,5.5,3.5 --cell all` (T0 adds `--track-tilt-clamp-deg 40`).
   - Units and episodes: 35 TEST units × 100 episodes per T (D9 = 100; the 20-episode screening option is not used).
   - Plant: every all-in perturbation is drawn per episode (cell `all`).
   - Reference: the figure 2 m × 1 m at phase 0, d = +1, ψ_r = 0, with the 1 s smoothstep ramp from hover, then 4
     laps. z_ref is the target altitude and yaw_ref = 0.
2. **Nominal tracking = the literature table (does not decide).** The same command with `--cell nom`: the CTRL-83
   `nom` cell (noise ×1 + its weather), not Amendment 1's draw-free "nominal" (Amendment 2 note).
3. **Hold regression = the 10 s hold all-in under mocap** (the CTRL-100/102 standard). Commands:
   `ctrl83/allin.py score <id> --horizon 10 --pos-sensor mocap` + `allin_pos.py`.
   - T0's values are the existing base caches.
   - A TR / TR−a genome is scored on the ZERO reference table (ev = −v, ar = 0). This uses `cells.hold_reference`,
     added for this prereg. Without it a tracking run's argv would make the hold all-in fly its VAL figure (T = 5.5).
   - Disclosed difference: a tracking genome's G5 reference and student law are the exact map at 40° rather than the
     hold small-angle law at 30°. At hover tilts (≤ 5°) the two differ by < 0.3 % of the angle (< 0.02°), and the
     clamp never binds at a 0.5 m start offset.

### Metrics (design §6.1)

All metrics use the TRUE position, not the sensor. The window is W = (t_r, t_r + 4T], half-open with t_r = 1 s. The
ramp is never scored.

- **RMSE3** = √mean_W‖p_ref − p‖². **RMSExy** is the same on xy. **MEDxy** = mean_W‖p_ref,xy − p_xy‖. **max** =
  max_W‖p_ref − p‖ (3-D).
- **fails** = episodes that crash: `is_unstable` (|ω| > 50 rad/s or non-finite) or 3-D tracking error > 1.0 m at any
  step (D7). **succ %** = 1 − fails/episodes, floored: one fail never prints 100.
- RMSE3 / RMSExy / MEDxy / max are means over the SUCCESSFUL episodes of the per-episode value. The pooled RMSExy
  (Σ over successful episodes) is the literature number.
- **err / steady** (G5 attitude, our own secondary metric, with no literature comparator; Amendment 2) are against the
  tracking tilt reference (exact map, 40°).
- Headline (Amendment 2): position RMSE (3-D, xy) and MED.

## Decision rule (frozen text)

> Pairs are TR sN vs T0 sN and TR−a sN vs TR sN, seeds s1–s3, on the TEST read only. "Consistently better in the
> expected direction and not worse elsewhere", whole vector, no magnitude bar. Stable/succ is floored from fails.
> Flat counts as "not better".
>
> **R1 — TR beats T0 on tracking (TR = the tracking controller).** On the tracking all-in, at EACH T ∈ {15, 5.5, 3.5}:
> - (A) TR's RMSE3 is lower than T0's on ≥ 2 of 3 seeds, AND TR's RMSExy is lower on ≥ 2 of 3 seeds;
> - (B) TR's total fails over s1–s3 do not exceed T0's total, AND TR has more fails than T0 on at most 1 seed;
> - (C) TR is not worse elsewhere on tracking: MEDxy and max are not higher than T0's on a majority (≥ 2 of 3) of
>   seeds.
>
> A, B and C must hold at all three periods. Attitude err / steady on tracking are reported and weighed by Luiz
> (whole vector), but they are not a mechanical fail (our own metric, no comparator). At T = 3.5 the all-in sits at
> the feasibility edge (design §0), so fails there are expected for every row. They are read through the pairing
> with T0 and next to row B88, and are never treated as absolute failures.
>
> **R2 — no hold regression (TR replaces the base for both tasks).** On the 10 s hold all-in under mocap, TR sN vs
> l2bnmp_mocap sN:
> - (D) TR's total fails over s1–s3 do not exceed the base's total by more than 5 % (proportional). The base has 0
>   fails on s1–s3, so D = zero fails;
> - (E) TR has more fails than the base on at most 1 seed;
> - (F) TR's err is not higher on a majority of seeds, AND its steady is not higher on a majority, AND its pos
>   (non-failed episodes) is not higher on a majority.
>
> **Verdict.**
> - R1 and R2 both pass → TR is ADOPTED as the new base (one controller for hold and tracking).
> - R1 passes and R2 fails → TR is the tracking controller only, l2bnmp_mocap stays the hold base, and Luiz decides
>   whether to accept two controllers.
> - R1 fails → not adopted.
>
> In every case Luiz reads the whole vector and may overrule a hair-thin miss (house practice). Every overrule is
> written into this file next to the numbers.
>
> **R3 — the observability ablation (TR−a).** The claim "the ar feed-forward input carries the gain" is SUPPORTED if,
> at T = 5.5 AND at T = 3.5, TR's RMSE3 is lower than TR−a's on ≥ 2 of 3 seeds and TR's total fails do not exceed
> TR−a's. At T = 15 (peak a_ref 0.37 m/s²) the expected effect is small, and the requirement is only that TR is not
> worse than TR−a on a majority of seeds. If TR−a is flat or better, the claim is NOT supported and that is
> reported as such. TR−a is not an adoption candidate. Its fewer rows and cells are tie-breakers only, unless Luiz
> chooses otherwise.
>
> Nominal tracking (`--cell nom`), the in-run HEADLINE / gen lines, and every VAL number never decide anything.

Hold base values (all-in 10 s, mocap, 35 × 100; err ° / steady ° / pos m / fails):

| seed | err ° | steady ° | pos m | fails |
|---|---|---|---|---|
| s1 | 0.693 | 0.519 | 0.221 | 0 |
| s2 | 0.760 | 0.537 | 0.195 | 0 |
| s3 | 0.732 | 0.536 | 0.254 | 0 |

The hold comparator row B (CTRL-88 tuned, the same cell) is err 0.432 / steady 0.313 / pos 0.349 / 0 fails.

## Rivals (same reference table, units, episodes, perturbations and sensor)

| row | outer law on the figure | clamp | status |
|---|---|---|---|
| **row B88** (MPCOF eq-info, CTRL-88 TUNED) — THE comparator, top of every table | Amendment 1: a_ref(t+0.15) + k_d·v_ref(t+0.15), k_d = the NOMINAL airframe constant (eq-info); exact map; collective ff | 40° | cargo probe `rival_probe_tests::test_units_rival_rows_track`. Rows A / B come from the same probe, and track.py gates row A == its `mpcofA` (1e-4 m) |
| row A (MPCOF est-fed, no bias comp) | Amendment 1 | 40° | `track.py` `mpcofA` |
| LQI est-fed | Amendment 1 | 40° | `track.py` `lqi` |
| PID, derived outer loop on the firmware inner loop | small-angle derived position loop | 40° | DIAGNOSTIC only (`track.py` `pid`), not the literature's PID |
| **PID, firmware position controller as-is** (D10: stock 1.1 m/s cap, ±20°, no ff) | the firmware's own | ±20° | **PENDING (Phase B)**: not wired into track.py. Row shown as pending, and G0b stays open |
| MLP (CTRL-84 recipe + tracking inputs) | — | — | later, after the WNN arms read |

Stage-0 probe (nominal, cargo, truth sensing; a TEACHER check, not a TEST read; Amendment 1). The adopted law's RMSE3
is 0.0032 / 0.027 / 0.120 m at T = 15 / 5.5 / 3.5. Gates: G0a PASS, G0c TT-1 not built, G0b pending Phase B.

Phase-A smoke (scratch wheel, `nom` cell, T = 3.5, 35 × 100; truth sensing; a smoke, not this read):
- row B / B88: 100 % success, RMSE3 0.279 / 0.277 m, RMSExy 0.122 / 0.123 m;
- row A: 67.2 % success (1149 fails), RMSE3 0.652 m.

Literature (real flight, different hardware and sensing: context only, unpaired, never a comparison; printed by the
table):
- Eschmann Table III RMSE e (m) at T = 15 / 5.5 / 3.5: RL 0.08 / 0.17 / 0.24, PID 0.23 / 0.72 / 0.88, geometric
  0.06 / 0.16 / 0.36;
- SimpleFlight MED 0.016 / 0.028 / 0.051 m;
- RAPTOR 0.12 m @ T = 10, 0.19 m @ T = 5.5.

## Tables

```
python3 scripts/ctrl_seed_table.py --experiment track --pos-sensor mocap               # THE read, one table per T
python3 scripts/ctrl_seed_table.py --experiment track --pos-sensor mocap --cell nom    # literature table
python3 scripts/ctrl_seed_table.py --experiment all-in --pos-sensor mocap --seeds 1-3 \
  --arm 'T0 base (hold)=_a75_.*_gt_l2bnmp_mocap_full_s{s}$' --arm 'TR=_a78_.*_gt_l2bnmp_mocap_tr_full_s{s}$' \
  --arm 'TR-a=_a78_.*_gt_l2bnmp_mocap_trna_full_s{s}$'                                  # hold regression (R2)
```

`--experiment track` prints one box per T:
- top row: `row B88 (MPCOF tuned, THE comparator)`;
- then one row per cached WNN controller id, sorted: `l2bnmp_mocap_sN (tilt clamp 40°)` = T0, `l2bnmp_mocap_tr_sN`,
  `l2bnmp_mocap_trna_sN`;
- then row A, PID (derived-outer DIAGNOSTIC), LQI, and the MLP slot;
- columns `succ % | RMSE3 m | RMSExy m | MEDxy m | max m | err ° | steady ° | fails`;
- then the LITERATURE block (context only).

It has no per-seed delta column. The R1/R3 pairing is read row against row by seed.

The tick wiring is a commented `CURRENT_ARMS` block for CTRL-101 in `scripts/ctrl_tick_table.sh`. It is activated
when C101Q flies.

## Stop / extend

- The order is seed-major: TR s1, TR−a s1, TR s2, TR−a s2, TR s3, TR−a s3. One run at a time, nice 5, idle-gated.
  The controller yields to the IDS worker (it waits for ≥ 10 GB available).
- There is no automatic stop on results. Luiz reads at n = 3 and decides s4–s5 per arm, an early stop, or skipping
  an arm.
- Stop files are in `logs/controller/ctrl101/`:
  - `stop` stops before the next run;
  - `stop_after_s<N>` stops once seed N is done;
  - `skip_<tr|trna>` drops an arm.
- Extending to s4/s5: `C101Q_QUEUE="tr:4 trna:4 tr:5 trna:5"` (the T0 baselines for s4/s5 are then scored by hand,
  `track.py score l2bnmp_mocap_s4 … --track-tilt-clamp-deg 40`).
- Attempt-3 rule: a run that fails 3 times for the same reason is DEFERRED. A calibration-guard refusal (constant
  tracking row) is a bug, not a retry: stop and diagnose.

## Leakage notes

- TEST units are disjoint from TRAIN and VAL (`val_units.checked_val_unit_seeds`). TEST is never used for selection.
  Thresholds are the run's own TRAIN-seed calibration on the training mix.
- The TEST reference (phase 0, +1, no rotation, T ∈ {15, 5.5, 3.5}) lies inside the TRAIN distribution by design: it
  is the task, not a leak. Training sees random phase, direction and rotation and T ∈ [3.5, 20].
- VAL flies T = 5.5, one of the TEST periods, at 2 s on disjoint units. That is tuning on the task. VAL numbers are
  never reported and never sit next to a TEST number.
- T0's clamp override (30° → 40°) is a test-time change to the control arm's student law, made so that every
  tracking row shares one clamp (Amendment 2). It is recorded in its cache. The trained cells are untouched.
- Information parity: the WNN's ar rows read a_ref(t+0.15), the same lead the model-based rivals' feed-forward gets.
  The WNN gets no drag constant (it learns drag). The rivals use the NOMINAL k_d. Only the training teacher has the
  true k_d.
- T0 genomes are a75. They are scored on the ABI-78 wheel, which is flag-off identical (determinism gate,
  02/12 02:19 EST).

## Compute (estimate; the first BASELINE / END lines measure it)

- **Training:** 6 runs × ~1.1 h (h2 base mean 55.9 min, + 10–20 % for the tracking rows and fold tables) ≈ **6.6 h**.
  Memory is as the base (peak RSS 6.0–8.4 GB). The fold tables add ~5 MB per pool call at 2 s.
- **Tracking read per WNN controller and cell:** 3 500 episodes × (61 k + 23 k + 15 k) steps ≈ 3.5 × 10⁸ steps,
  about 10× the 10 s hold all-in (1–1.5 min). That gives ≈ 8–15 min per cell at 2 rayon threads, nice 15, and
  ≈ 20–30 min for all + nom + the hold all-in.
  - The 9 WNN controllers (T0, TR, TR−a × 3) total ≈ **3–4.5 h** of background CPU.
- **Rivals** (row B probe incl. a release cargo build, row A, PID-diagnostic, LQI; × 2 cells × 3 T): one-off,
  estimated **3–6 h** of background CPU (rival scorers are slower per step; unmeasured on the figure).
- Background scoring is serialized (one job at a time) and overlaps training. **Wall ≈ 7–10 h from "go" to a
  complete n = 3 read.**

## Frozen before TEST

- reference spec: figure 2 m × 1 m, T set {15, 5.5, 3.5}, 4 laps, 1 s smoothstep ramp, phase 0, d = +1, ψ_r = 0,
  z_ref = target altitude;
- crash definition: `is_unstable` OR 3-D error > 1.0 m;
- metric definitions and window (t_r, t_r + 4T];
- aggregation: success-conditioned means + pooled RMSExy, floored succ;
- units and episodes: 35 × 100 per T and cell;
- sensor: mocap for every row;
- the arms' argv and resolver hashes (above);
- teacher: TT-0 + Amendment 1 (TT-1 not built);
- TRAIN mix (D3) and VAL protocol (as built, T = 5.5);
- the decision rule (above) and the literature rows (context only).

Scorer and driver blob hashes (`git hash-object`, first 12 hex characters):

| file | blob |
|---|---|
| `logs/controller/ctrl101/track.py` | `580d5bf6a75b` |
| `logs/controller/ctrl101/queue_track.sh` | `824a4a7aab27` |
| `logs/controller/ctrl83/cells.py` | `eb21ffd245a8` |
| `logs/controller/ctrl83/allin.py` | `043cb4656dbe` |
| `logs/controller/ctrl83/allin_pos.py` | `3b49ef77808c` |
| `scripts/ctrl_seed_table.py` | `b27e57bfdcf9` |

## Driver

`logs/controller/ctrl101/queue_track.sh`.
- Logging: 'C101Q' lines in `logs/controller/ctrl48/runs.log`: armed / START / END / BASELINE / TRACK / ALLIN / SKIP
  / STOPPED / DONE / ABORT.
- Gates:
  - ABI-78 assert on the wheel and the facade;
  - prereg committed, clean and FROZEN;
  - src and scorers clean;
  - mocap preset assert;
  - the hold comparator and paired-base caches are present;
  - cells.py maps every id.
- Idle gate: `pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]"`. Lock `/tmp/queue_track.pid`. Score lock
  `/tmp/c101q_score.lock`.
- After each END rc=0 (background): the tracking all-in + nominal, then the hold all-in.
- At arm: the T0 s1–s3 + rival baselines.
- DRY: `C101Q_DRY=1` (log `logs/controller/ctrl101/dry.log`).

DRY (02/12/2026; the git checks warn in DRY): **6 runs validated, ~6.6 h**.
- Every argv resolves to the flown base's hash per seed, with ctbr, AR 10, 5 folds, 35 units, val 20 p99, the
  privileged teacher, `tilt 40.0`, `HOLD-REF zero` and `MOCAP=1`. The track tokens are `rows:ev+ar` (TR) and
  `rows:ev` (TR−a).
- Refusal probes, all REFUSED:
  - rows without `--track`;
  - ar + tilt law without ev;
  - `--track-teacher preview`;
  - `--track-max-tilt-deg 95`;
  - `--xy-offset 0`.
- Caches present (tag `+pos-mocap-087307d6`).

## Open choices at freeze (defaults recommended)

1. **VAL figure.** Options:
   - (default) `--track-eval-T 5.5` at 2 s: tracking-aware stage-select, the closest built form of D6;
   - drop the flag: VAL flies hold (zero table). That protects R2 but is blind to tracking;
   - D6 as designed (10 s, three T + hold): needs code + an ABI bump, and delays the block.
2. **Every T counts in R1, including the feasibility-edge T = 3.5.** Default: yes, read through the T0 pairing. The
   alternative is that R1 requires T = 15 and 5.5 only and T = 3.5 is reported.
3. **Mocap sensing for every row of the read** (CTRL-100 standard). Default: yes. The Stage-0 / smoke numbers were
   truth-sensed and are not the read.

## Read + decision (02/12/2026, n=3, TEST)

- **R1 PASS.** T=15: RMSE3, RMSExy, MEDxy, max lower 3/3; fails 1312 vs 8903, no seed worse. T=5.5 / 3.5: T0 completes
  no episode (RMSE/MED/max undefined) → A/C read as TR passing; B fails 2023 vs 10500 and 8444 vs 10500.
- **R2 FAIL** on F: err higher 3/3 (+0.21..+0.40°), steady higher 3/3 (+0.30..+0.68°), pos higher 2/3; D/E pass (0 fails).
- **R3 NOT SUPPORTED** by the letter: TR RMSE3 lower than TR−a 3/3 at T=5.5 and 3.5, fails lower at 3.5 (8444 vs 10308)
  but higher at 5.5 (2023 vs 826).
- **Luiz (02/12 ~18:05 EST): ACCEPTS TWO CONTROLLERS.** TR = the tracking controller; l2bnmp_mocap stays the hover base.
  Later: fly the tracking winner against the hover winner ON HOVER to see whether one controller can win both.
- Fail diagnosis (docs/ctrl101_fail_probe_findings.md): TR's tracking crashes are altitude CLIMB runaways on
  strong airframes, no altitude integral. Next: TR + --alt-integral arm (CTRL-103, Luiz 02/12).
