# CTRL-144: T-bank input ranges (arm A = acc_z twin + vz twin reach) on TRPL2H5OTB10 — preregistration (09/12/2026)

**Status: FROZEN (Luiz 09/12/2026 ~16:40 EST: "go ahead with the plan when C142Q finishes" = launch approved; WNN-11 merged first, so arm A flies on controller ABI 87 behind the lineage gate, PASS 17:00 EST).** Luiz decisions 09/12/2026
~15:30 EST: fly arm A FIRST (Python-only, no ABI change); arm B (`fz_err`) is built later and ships with the WNN-11
controller ABI release; `fz_err` uses the FULL horizontal command from `tilt_ref_track`; go ahead with the prereg.

- Plane CTRL-144 (d4ea8e7c-9451-480e-bcd3-b005dfbeff2d). Design: `docs/ctrl144_tbank_ranges_spec.md` (flight-dynamics,
  09/12). Diagnosis: `docs/wnn11_crash_onset_decomposition.md`, `docs/wnn11_flight_dynamics_review.md`.
- Driver spec `experiments/controller/ctrl144.toml`, log tag `C144Q`, branch `ctrl144-tbank-ranges`.
- Parent: TRPL2H5OTB10 (`l2bnmp_mocap_trpl2h5otb10`, CTRL-136, ADOPTED 08/12 n=3). Controller ABI 86, the same wheel
  OTB10 flew (`wnn7/site86_ctrl131`).
- Lineage: `src/wnn/control` moves (it is no longer the pinned tree 59785b2b), so the run flies behind a determinism
  gate on OTB10 s1, flag off. `old` = site86_ctrl131 + the OTB10 tree (`wnn7/src_trpl2h5otb10`, an archive of commit
  620a4e72); `new` = installed ABI 86 + this checkout.
- n=3 (s1..s3, seed-major), paired vs TRPL2H5OTB10 sN (same base seed), `--num-eval-folds 5`. Read in the standard
  table (all-in 10 s mocap, 35 TEST units x 100 eps, MPCOF eq-info row) plus the figure-8 track reads.

## Arm A: `trpl2h5otb10az` (`l2bnmp_mocap_trpl2h5otb10az`)

Two flag deltas vs the OTB10 argv, nothing else:

1. `--obs-accz-twin 6.91:9.56:10.81:14.71` (NEW). It adds one row, `acc_z_o`, the last twin row. This row carries the
   same raw BODY-z specific force as `acc_z` (m/s²). It has a FIXED, g-centred, asymmetric ladder with 5 cuts per side,
   log-uniform in |acc_z − g|:
   - up: 11.18 / 11.70 / 12.40 / 13.38 / 14.71;
   - down: 9.40 / 9.14 / 8.72 / 8.03 / 6.91 m/s².

   `acc_z` keeps its 10 fitted cuts. On every fit, the first twin cut on each side must lie past the fitted `acc_z` outer
   cut. On the s1-s3 resolutions the fits are 9.617..10.768, 9.604..10.720 and 9.608..10.698, so all three pass. Family T.
   The row is NOT zero-referenced.
2. `--obs-outer-twins ... vz=0.11:1.2` (was `vz=0.11:0.7`). This is a value change: the `vz_o` cuts become
   ±0.177 / 0.286 / 0.461 / 0.744 / 1.2 m/s (were ±0.159 / 0.231 / 0.334 / 0.483 / 0.7). The source `vz` is untouched.
   Full flag as flown (the other four twins unchanged from OTB10):
   `--obs-outer-twins gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:1.2`

Layout 37 → 38 rows (MAX_TWINS 10 of 12). Flag-off identity is proven by
`tests/controller_ctrl144_accz_twin.py::test_flag_off_is_otb10`. Across the two trees, these are byte-identical:

- the OTB10 s1 thresholds (370), the layout, the twin sources, the calibration and track tokens, and the 287 parsed
  arguments;
- the published OTB10 s1 winner scored on CPU.

**Hypothesis.** The T=3.5 failures are a launch thrust-magnitude problem that the T bank cannot observe. The cause is the
per-episode surplus (1+c)²·w̄·m_nom/m − 1:

- the thrust term is 0.84-0.93 of the onset vertical error;
- the tilt term is about 0;
- 66 / 88 / 98 % of onsets come before t = 1 s.

`acc_z` reads that surplus as f/m − g. Its ladder, however, tops out at 10.77 m/s², and 69-91 % of the climb onset windows
lie past it. `vz` lies past ±0.12 in 91-100 % of them, and `vz_o` past ±0.7 in 35-60 %. If the T-bank neurons can
see the surplus, they can correct it within about two motor-lag constants. Climb failures at T=3.5 should then fall,
without changing hover, because the source rows keep every cut.

## Predictions (A vs TRPL2H5OTB10, same seed; direction, not magnitude)

| metric | predicted |
|---|---|
| T=3.5 track-fails (figure-8, mocap, 35 x 100) | DOWN |
| T=3.5 fails among climbs (onset e_z sign) / in the >= +0.30 surplus bins | DOWN (the bulk of the drop; s1's ≥ +0.45 bin is 87 % today, s3's +0.15..+0.45 bins are 10 %) |
| T=3.5 sinks (s2 has 25 of its 44) | roughly UNCHANGED (A is relative to g, not to the lobe demand f_ref; that is arm B's job) |
| T=3.5 succ / RMSExy | succ UP; RMSExy not worse |
| T=15 / T=5.5 track (succ, RMSExy) | UNCHANGED within seed noise |
| hold all-in 10 s err° / stable° / steady° (the triple), pos | UNCHANGED within seed noise |
| `acc_z_o` past its outer cut at T=3.5 (satobs) | < 2 % of samples |
| onset thrust Δv_z toward divergence (crash-onset re-run) | DOWN |
| cells (sparse count) | about the same as OTB10 (one more input row, same 256 neurons x 24 bits) |

## Decision rule

ADOPT means consistently better in the expected direction: T=3.5 track-fails down on the paired seeds, with the rest of
the vector held (hold triple, T=15 / 5.5, pos). There is no magnitude bar. Luiz rules on the whole vector, and neither a
single metric nor a single alternative guard decides it.

n=3 first. If the read is ambiguous, for example 2/3 seeds in the expected direction, or fails down while the hold triple
moves, the arm goes to n=5 (s4, s5) before the ruling.

## Falsifiers (each tests a separate link of the diagnosis)

- **Observability is not the binding limit.** `acc_z_o` is in range (satobs: rarely past its outer cut), and the T-bank
  neurons sample it (connectivity on the winners: the T-bank output neurons' address bits drawn from `acc_z_o`). Yet the
  fail rate in the ≥ +0.30 surplus bins does not move. That falsifies "observability was the limit". The next check is
  whether pwm − anchor at onset reaches the `--delta-max` / T-range authority and the motor lag (spec §3).
- **Wiring null, not a physics null.** The T-bank neurons never sample `acc_z_o`, because the receptive fields leave it
  unsampled. That reads as a wiring null. It points to the WNN-11 feature-specialised-neuron programme, not to dropping
  the lever.
- **Hover cost.** Hold err / steady worse with A means the extra row dilutes the addresses. It does not mean source
  resolution was lost, because the source rows are byte-identical by construction.

## Secondary read (not a decision input on its own)

Re-run the crash-onset decomposition of `docs/wnn11_crash_onset_decomposition.md` on the arm-A tags (s1..s3): the
fail rate by anchor-surplus bin, the climb / sink split, the onset thrust Δv_z, and the share of onset windows with
`acc_z_o` / `vz_o` past their outer cut. The method and gate are those of the WNN-11 doc: every traced episode's crashed
flag equals the fail-probe dump.

Commands (needs each tag's `probe` scoring stage done; one heavy process at a time, `nice -n 15`):

```
for s in 1 2 3; do python -m wnn.control_bench.probes.crash_onset --arm l2bnmp_mocap_trpl2h5otb10az --seed $s; done
python -m wnn.control_bench.probes.crash_onset_report --arm l2bnmp_mocap_trpl2h5otb10az --seeds 1 2 3
python -m wnn.control_bench.probes.crash_onset_report --arm l2bnmp_mocap_trpl2h5otb10 --seeds 1 2 3 \
	--out-dir /Users/lacg/wnn/logs/controller/ctrl144/onset/base        # the 09/12 base read, unchanged
```

Outputs: `logs/controller/ctrl144/onset/onset_<key>.json`. The base JSONs and report of 09/12 (the WNN-11 doc's
numbers) are kept in `logs/controller/ctrl144/onset/base/`. Arm-A keys also carry `accz_o_past` (the `acc_z_o` share
of the onset window past its outer cut); the report adds an `acc_z_o` column when every episode in a group has it.

## Arm B (follow-up, NOT in this experiment)

`trpl2h5otb10azf` = A + `--obs-thrust-err`. It is one zero-referenced row:

`fz_err = acc_z − √(a_cmd,x² + a_cmd,y² + g²)`

Here a_cmd is the FULL horizontal command of `tilt_ref_track` (ar(t+lead) + ω²e + 2ζω·ev; Luiz 09/12). The row uses no
privileged information. Hypothesis: it also fixes the lobe sinks (s2) and the s1 drift onsets, which are deficits
against f_ref and invisible relative to g.

The row needs Rust + Metal + an ABI bump: `tail_extra.rs`, `compute_features`, `cpu_score`, the dagger record path,
`controller_rollout.metal` `xt_apply`, `metal_controller.rs`, `lib.rs`, `_accel.py`, a CPU/GPU parity sweep in
`cargo test` and flag-off pins. It ships with the WNN-11 controller ABI release. The unmerged `wnn11-feature-
specialisation` is also at ABI 87, so B is ABI 87 or 88, whichever merges second. It gets its own prereg amendment when
built; whether it flies on A or on OTB10 is decided then, from A's read.

The optional decomposition arm (`--obs-accz-twin` alone, to split acc_z from vz) flies only if A wins.

## What will not be claimed

- No MPCOF-gap closure at n=3.
- No physical attribution beyond what the crash-onset re-run shows.
- No claim that A fixes sinks.
- The in-run TEST on the VAL figure is not the read. The read is the TEST all-in / track tables.
