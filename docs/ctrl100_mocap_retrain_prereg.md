# CTRL-100 — the base candidates retrained and scored under lab-mocap position sensing (prereg, 30/11/2026, before any flight)

Luiz, 30/11 ~19:05 EST: the controller standard becomes LAB MOCAP position sensing (memory
`project_ctrl100_sensing_standard_mocap`; sources `docs/position_sensor_params_sources.md`). Until now every
position-reading controller (WNN, MPCOF, PID, LQI) read x, y, z, vx, vy, vz from the simulator TRUTH. Controller ABI 75
(branch `ctrl100-pos-sensor`, installed by `/Volumes/20260401-WDBlack-SN850X-2TB/ctrl100/install_after_q99.sh` after
CTRL-99, flag-off bit-identical to ABI 74 on l2bnmi_s1 all-in) adds the sensor model.

## Hypothesis

How much do the two base candidates lose when their position sensing is realistic (lab mocap), and which one holds up?
- **l2bnmp** = l2bnm + the privileged allocation teacher + drop-infeasible (best attitude / position at n=5).
- **l2bnmiz** = l2bnmi + domain randomisation over the all-in ranges (zero fails at n=5).

l2bnmi (the current base) is NOT retrained (Luiz: "no need for the nmi").

## The sensor ("mocap")

`pos_sensor_config.PRESETS["mocap"]` = σ_pos 1 mm, σ_vel 0.01 m/s, σ_alt 1 mm, σ_vz 0.01 m/s, delay 10 ms, zero-order
hold 100 Hz on x, y, vx, vy and on z, vz, 7 % packet drops (hold last), white mode, no scale or offset error.
phased_ga has no preset flag, so training spells it with the six CTRL-100 flags:
`--pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100
--alt-sensor-rate 100 --pos-sensor-drop 0.07`. The driver asserts that the resolved config equals the preset exactly.
The DAgger teachers keep the truth (privileged labellers); the student, the VAL / TEST scorers and the GA-search pools read
the sensor.

## Arms and seeds

10 runs, seed-major, one at a time, controller ABI 75, nice 5:
l2bnmp s1, l2bnmiz s1, l2bnmp s2, l2bnmiz s2, ... s5.

Recipe per run = the FLOWN perfect-sensing `<arm>_sN` argv (all ten flew on ABI 73,
`C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_<arm>_full_sN`, deduped by `ctrl48/rebuild_argv.py argv`)
with ONLY two changes: the two save paths are renamed to the new tag
`C-S2-d_wposx2_a75_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_<arm>_mocap_full_sN`, and the six sensor flags (14 tokens) are
appended. Same seed, same 35 TEST units, ctbr, `--select-tail p99`, 5 folds. Before every run the driver asserts the
16-token diff, the units, ctbr, p99, 5 folds, the seed, the arm's own flags, ABI 75, and that the resolved config equals
the flown one's apart from the sensor (resolver hash with the sensor keys excluded).

Driver: `logs/controller/ctrl100/queue_mocap.sh` ('C100Q' lines in `logs/controller/ctrl48/runs.log`, ends
'C100Q DONE'; abort 'C100Q ABORT: why'). `touch logs/controller/ctrl100/stop_after_sN` stops after seed N;
`touch logs/controller/ctrl100/skip_<arm>` drops an arm. Armed by `logs/controller/ctrl100/arm_after_c100.sh`
(waits for the install's PASS + final line, then a DRY of the driver; any failure = one 'C100Q HOLD: why' line).

## Readout

THE all-in at 10 s (35 CF2.1 TEST units x 100 eps), **under the mocap sensor** ("all-in + pos sensor mocap",
`ctrl83/allin.py score <k> --pos-sensor mocap`, cache `ctrl83/data/<k>__all+pos-mocap-<hash>__10s.*`, beside, never over,
the perfect-sensing caches), pos over the non-failed episodes via `allin_pos.py` with the same sensor.

1. Reference rows, re-scored under mocap BEFORE the WNN runs (nice 15): MPCOF eq-info (row B), est-fed MPCOF (row A),
   PID, LQI.
2. Per seed: `<arm>_mocap_sN` (retrained, scored under mocap) paired with the same arm's perfect-sensing `<arm>_sN`
   (standard all-in cache) — the whole vector: stable (floored from fails), err, steady, pos, pos over non-failed, fails;
   cells and minutes as tie-breakers only.
3. Table: `python3 scripts/ctrl_seed_table.py --experiment all-in --pos-sensor mocap`.

The l2bnmiz latency curve (ctrl97/score97.py) is NOT run: score97 has no position-sensor support and its curve cache is
not sensor-tagged (it would mix with the perfect-sensing curves).

Not in this block: the perfect-sensing-trained arms scored under mocap (decomposes "sensor at test" from "sensor in
training"), the flow-deck stress, l2bnmi. Luiz's call afterwards.

## Decision

No adopt rule. Luiz judges the whole vector (stable / err / steady / pos / fails) of the two candidates under mocap, per
seed and in the mean, against each other and against the reference rows, with the perfect-sensing pairs as context.
