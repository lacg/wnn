# CTRL-102 — the training-horizon ladder (prereg, 01/12/2026, FROZEN by Luiz 01/12)

**FROZEN (Luiz 01/12/2026), scope reduced:** trajectory tracking (Plane CTRL-101) is now the main work, so ONLY the
cheap part of the ladder flies now: (0) **h2 = one ABI-76 CONTROL re-fly of the 2 s base s1** (identical recipe, only the
save paths move; proves the ABI-75 -> 76 training path is unchanged; read = bit/near identity vs l2bnmp_mocap s1), then
(1) **h10 s1-s3** (`C102Q_QUEUE="2:1 10:1 10:2 10:3"`, ~15 h). h30 / h60 are DEFERRED until tracking exists (measured
on the task that matters); h120 not planned. Decisions: the 2 s -> 10 -> 30 -> 60 ladder accepted; the treatment is
"train on longer episodes" (one knob moves DAgger data, GA fitness, VAL stage-select, in-run TEST and calibration
together — accepted); rule C = zero fails (base 0 on s1-s3); the memory gate and restart-from-zero risk accepted.

Plane CTRL-102. Luiz, 01/12/2026: CTRL-88 table first (done, 485044b2), then THIS ladder, then CTRL-88 part 2.

## What sets the horizon (verified in code, not assumed)

The training episode length is `--steps` at a **hard-wired dt of 1 ms**:
`src/wnn/control/phased_ga.py` builds `EpisodeConfig(dt=0.001, steps_per_episode=args.steps, ...)` (the `--steps` help
text: "Rollout steps per episode (2 s @ 1 kHz)"). `--action-repeat 10` is the 100 Hz outer-loop decision period
(`--output-mode ctbr`; the inner rate loop stays at 500 Hz); it does not change the episode length.

**The flown base trains on 2 s, not 10 s.** Every l2bnmp_mocap sN argv carries `--steps 2000` (= 2 s); its `.out`
header prints `steps=2000`. The read (all-in) is 10 s (`ctrl83/allin.py --horizon 10`, steps only). So the base is
trained, GA-scored and stage-selected on 2 s episodes and reported on 10 s ones; the whole all-in steady window
(last 20 % = 8-10 s) is a regime the student never trained in. Rung 0 of the ladder is therefore **2 s** (flown), and
10 s is the first new rung.

`--steps` moves, together (one flag, no separate knob exists):
- the DAgger rollouts (`_rg_config`: `rg.steps_per_episode = args.steps`; 8 rounds x 24 episodes per genome),
- the GA fitness episodes (5 CRN pools, 100 eps NEURONS / 200 eps MEMORY),
- the VAL stage-select (20 val units, p99 tail) and the in-run TEST block (35 units x 100 eps),
- the threshold calibration (200 teacher-driven episodes, `calib_sampler.rs`, `cap = episodes x steps`),
- the fitness steady window (last 20 % of the episode: 0.4 s at 2 s, 2 s at 10 s, 12 s at 60 s).

Unchanged by `--steps`: the episode counts (`--eval-episodes 100`, `--memory-eval-episodes 200`, `--calib-episodes
200`, rg 8 x 24), the per-step time constants (integral leaks, delta leak), the trainer tilt curriculum (8 -> 30 deg),
the scorer tilt (5 deg), the 35 TEST units, `--num-eval-folds 5`. The ladder therefore tests the **episode horizon of the
whole training pipeline** (train + search + select + calibration), at a fixed episode count (sim-seconds of data grow
with H). Splitting DAgger horizon from selection / calibration horizon would need new flags (code + ABI); not in this
block.

## Hypothesis

Training on episodes at least as long as the report horizon lowers **steady** and **pos** on the all-in 10 s under
mocap, without a fails cost; err may follow. Mechanism: at 2 s the 0.5 m xy-offset start has not converged and the
integrators have not settled, so the 8-10 s hover regime (estimator bias accumulated, integrals at the trim) is never
labelled by the teacher. Longer rungs (30 / 60 s) add more of that regime and the slow estimator drift (yaw
dead-reckoning: est-fed vs oracle +0.57 deg at 60 s, memory `project_estimator_gap_scales_with_horizon`); whether
they help the 10 s read beyond h10 is open (they also stretch the fitness steady window past the report's).

Model-free: no observer / MPCOF part in the student; the privileged MPCOF teacher stays a training-only labeller.

## Arms and seeds

| rung | `--steps` | horizon | tag | status |
|------|-----------|---------|-----|--------|
| 0 (control) | 2000 | 2 s | `C-S2-d_wposx2_a75_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_full_sN` | flown (CTRL-100), not re-flown |
| h10 | 10000 | 10 s | `..._a76_..._gt_l2bnmp_mocap_h10_full_sN` | new |
| h30 | 30000 | 30 s | `..._a76_..._gt_l2bnmp_mocap_h30_full_sN` | new |
| h60 | 60000 | 60 s | `..._a76_..._gt_l2bnmp_mocap_h60_full_sN` | new |
| h120 | 120000 | 120 s | `..._a76_..._gt_l2bnmp_mocap_h120_full_sN` | CONDITIONAL — Luiz's word after h60 (cost + memory) |

n = 3 per rung (s1-s3, base seeds 31337001-3), each paired with l2bnmp_mocap sN. A rung goes to n = 5 only on Luiz's
word. Order: **rung-major, ascending** — h10 s1, s2, s3, then h30 s1-s3, then h60 s1-s3 (one run at a time, nice 5).
Rung-major gives a full n = 3 read of the cheapest, most informative rung (h10 = train horizon = report horizon) about
14 h after "go"; seed-major (h10 s1, h30 s1, h60 s1, ...) would leave every rung at n = 1 for ~2 days.

Recipe per run = the FLOWN a75 `l2bnmp_mocap_full_sN` argv (deduped by `ctrl48/rebuild_argv.py argv`) with ONLY:
`--steps 2000` -> `--steps <H*1000>`, and the two save paths renamed to the new tag (3 tokens). Same seed, 35 TEST
units, ctbr, `--action-repeat 10`, `--select-tail p99`, `--num-eval-folds 5`, the mocap sensor (= `PRESETS["mocap"]`),
the arm flags (`--anchor-mass nominal --teacher-privileged --teacher-drop-infeasible`). The driver asserts the 3-token
diff, and that the resolved config (resolver hash) equals the flown one's apart from steps and save paths, with
`steps_per_episode x dt = H`.

### ABI 76 vs the a75 control (pairing)

New runs fly on controller ABI 76 (installed 01/12 14:40Z,
`/Volumes/20260401-WDBlack-SN850X-2TB/wnn3/install_ctrl76.log`: "identity PASS: l2bnmi_s1 all-in 10 s on ABI 76 ==
ABI-75 cache bit for bit"). The a75 -> a76 controller changes (c97e376c bump, 555ace01, 98dd3b0d) are flag-off
identical for this recipe: `neutral_decode` keeps BINARY at 0.5 (only QUAD_BINARY moved, never flown), and the > 64-bit
state-split refusal is inert at sn = 0. The identity PASS covers the scoring path; the training path is identical by
construction (no a76 re-fly of the 2 s control in this block — Luiz's option, ~1 h, below).

## Readout

THE all-in at 10 s **under the mocap sensor** (35 CF2.1 TEST units x 100 eps, `ctrl83/allin.py score <k> --horizon 10
--pos-sensor mocap`, cache `ctrl83/data/<k>__all+pos-mocap-087307d6__10s.*`; pos over the non-failed episodes via
`allin_pos.py`). The scorer horizon does NOT change with the rung. Controller ids `l2bnmp_mocap_h<H>_sN`
(`ctrl83/cells.py` EXTRA_WNN). The in-run HEADLINE / gen lines are at the training horizon and are never the read.

Endurance at 50 s (`--horizon 50`) is a secondary diagnostic only, for a rung Luiz picks, not part of the rule.

### Rule (per rung, n = 3, pairs h<H> sN vs l2bnmp_mocap sN)

"Consistently better in the expected direction and not worse elsewhere", no magnitude bar. A rung fails if:
- (A) its err is not lower than the base's on a majority of seeds (2 of 3), or
- (B) its steady is higher on a majority, or
- (C) its total fails over the seeds exceed the base's total by more than 5 % (proportional) — the base has **0 fails**
  on s1-s3, so C = zero fails, or
- (D) it has more fails than the base on a majority.

Stable is floored from fails. Luiz judges the WHOLE vector (stable / err / steady / pos / fails), pos read both ways
(all episodes and non-failed); a pos loss counts as "worse elsewhere". Cells and minutes are tie-breakers only. The
rungs are also compared with each other (is the gain monotone in H?), as values, not as a separate rule.

Base values (all-in 10 s mocap, l2bnmp_mocap): s1 err 0.693 / steady 0.519 / pos 0.221 / 0 fails; s2 0.760 / 0.537 /
0.195 / 0; s3 0.732 / 0.536 / 0.254 / 0; (s4 0.748 / 0.521 / 0.184 / 0; s5 0.954 / 0.890 / 0.189 / 0); n = 5 mean 0.777 /
0.601 / 0.209 / 0.

**Comparator:** the CTRL-88 TUNED MPCOF row B, all-in 10 s mocap: err 0.432 / steady 0.313 / pos 0.349 / 0 fails (the
reference row on top of the table, not a pairing partner).

Table:
```
python3 scripts/ctrl_seed_table.py --experiment all-in --pos-sensor mocap --seeds 1-3 \
  --arm 'h2 (base)=_a75_.*_gt_l2bnmp_mocap_full_s{s}$' --arm 'h10=_a76_.*_gt_l2bnmp_mocap_h10_full_s{s}$' \
  --arm 'h30=_a76_.*_gt_l2bnmp_mocap_h30_full_s{s}$' --arm 'h60=_a76_.*_gt_l2bnmp_mocap_h60_full_s{s}$'
```

## Cost

Measured on the base (l2bnmp_mocap s1-s5, 2 s): 61.7 / 53.1 / 57.2 / 46.0 / 61.4 min, mean 55.9 min; every seed ran 8
NEURONS + 6 MEMORY gens (patience-bound). Every phase (DAgger, GA eval, VAL, TEST, calibration) is rollout-bound, so the
estimate is linear in `--steps` (+-30 %; the gen count may move with H):

| rung | per run | n = 3 |
|------|---------|-------|
| h10 | ~4.7 h (3.8-5.1) | ~14 h |
| h30 | ~14 h (11.5-15.4) | ~42 h |
| h60 | ~28 h (23-31) | ~84 h |
| h120 | ~56 h (46-62) | ~168 h |

Default queue (h10 + h30 + h60, n = 3) ~140 h. Plus ~1-1.5 min of background all-in per END. ETA if "go" at 20:00 EST
01/12: h10 s1 ~00:45, s2 ~05:30, s3 ~10:05 EST 02/12 (n = 3 read); h30 done ~04:00 EST 04/12; h60 done ~16:00 EST
07/12. IDS-worker load slows the controller (it yields).

## Memory (estimate — the h10 runs measure the slope)

Base peak RSS 6.0-8.4 GB (`/usr/bin/time -l`). What grows with `--steps`: the DAgger trajectory buffers (`TrajectoryRs`,
~53 f32 per physics step, plus the gated flat copy; 24 episodes per round per genome, up to 16 genomes in parallel) and
the calibration samples (200 eps x steps x features, f32). The eval packer budgets CELLS only (`_eval_batch_ffd`), not
trajectory length. Estimated peaks: h10 ~8-10 GB, h30 ~12-14 GB, h60 ~18-20 GB, h120 ~30+ GB. The driver logs each
run's max RSS on its END line and waits for >= 24 GB available before an h60 start (36 GB for h120); the controller
yields to the IDS worker (watchdog `logs/controller/mem_watchdog.log`; on 30/11 the box dropped to 6-10 GB available
under external pressure). Attempt-3 rule: a run killed 3 times for the same reason is deferred.

## Driver

`logs/controller/ctrl102/queue_horizon.sh` ('C102Q' lines in `logs/controller/ctrl48/runs.log`, ends 'C102Q DONE',
abort 'C102Q ABORT: why'). Idle-gated (`pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]"`), one run at a time,
lock `/tmp/queue_horizon.pid`. Stop files in `logs/controller/ctrl102/`: `stop` (before the next run),
`stop_after_h<H>` (once rung H is done), `skip_h<H>` (drop a rung). h120 needs `C102Q_ALLOW_120=1`. Queue override
`C102Q_QUEUE="10:1 10:2 ..."`. Dry run `C102Q_DRY=1` (log `logs/controller/ctrl102/dry.log`).

## Risks / Luiz's calls

1. **Premise correction:** the base trains on 2 s, not 10 s; h10 is new (and probably the most informative rung).
2. **One knob moves five things** (DAgger, GA fitness, VAL select, TEST, calibration). A gain cannot be attributed to
   the DAgger data alone; a decomposition needs new flags.
3. **Calibration shifts with H:** the quantile thresholds are fit on H-long teacher episodes, so longer rungs put
   more thresholds near hover — part of the treatment, and a candidate mechanism either way.
4. **Fitness steady window** = last 20 % of H: matches the report at h10 (8-10 s), longer than the report at h30/h60.
5. **Memory** is estimated, not measured; h120 is conditional.
6. **Long runs are fragile:** resume re-seeds (not a continuation), so a killed h60 run restarts from zero (~28 h).
7. **Pairing a76 vs a75:** identical by construction for BINARY; optional strict control = one a76 re-fly of the 2 s
   base s1 (~1 h, not built into this driver).

## Decision

No automatic adopt. Luiz reads h10 at n = 3 first (about 14 h after "go") and decides whether h30 / h60 continue
(stop files), whether any rung goes to n = 5, and whether h120 is flown.

---

## Readout + verdict (02/12/2026) — h10 NOT ADOPTED (Luiz 02/12 ~07:10 EST: "yes", per the rule)

All-in 10 s, mocap, 35 CF2.1 TEST units × 100 eps, paired vs l2bnmp_mocap sN (the a76 h2 control re-fly reproduced s1 bit-for-bit):

| seed | Δerr ° | Δsteady ° | Δpos m | Δfails |
|---|---|---|---|---|
| s1 | +0.051 | −0.090 | −0.010 | +3 |
| s2 | +0.287 | +0.125 | +0.069 | +11 |
| s3 | +0.018 | −0.130 | −0.006 | 0 |

Rule: A FAIL (err higher 3/3) · B pass (steady lower 2/3) · C FAIL (14 fails vs 0) · D FAIL (more fails on s1, s2).
Cost: ~298 min/run vs ~57 at h2. **Training horizon stays 2 s (h2)** for CTRL-101; every result is still reported on
the 10 s all-in TEST. h30/h60 stay deferred (not flown).
