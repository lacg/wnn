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

## Amendment 1 — arm B (`trpl2h5otb10azf`, log tag C144B, controller ABI 88)

**Amendment status: FROZEN** (Luiz 09/12/2026 ~17:40 EST: "go ahead, freeze both when the agent reports"). The
driver's FROZEN check reads only the Status line at the top of this file, so this amendment's state was Luiz's call.

**Decision it implements.** Luiz 09/12/2026 17:10 EST: "queue arm B and the FSN arms after C144Q". B therefore flies on
arm A, decided BEFORE A's read (the "Arm B" section above said the base would be chosen from A's read; this amendment
replaces that sentence). Driver spec `experiments/controller/ctrl144b.toml`, branch `ctrl144b-thrust-err`.

**The arm.** One flag on top of arm A's flown argv, nothing else (`add`, no value):

```
--obs-thrust-err 
```

So the full arm-B delta vs TRPL2H5OTB10 is arm A's two deltas plus that flag:

```
--obs-outer-twins gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:1.2
--obs-accz-twin 6.91:9.56:10.81:14.71
--obs-thrust-err 
```

**The row.** `fz_err` (m/s², frame-invariant scalar), the LAST row of the extra tail block (after `acc_z_o`):

`fz_err = acc_z − √(a_cmd,x² + a_cmd,y² + g²)`,  a_cmd = (ar(t+lead) + ωn²·e) + 2ζωn·ev

- a_cmd is exactly the horizontal command the student's own tracking tilt law maps (`tilt_ref_err.rs`
  `tilt_ref_track`, the FULL command per Luiz 09/12: same ωn, ζ, g = b_xy). Without the ar row it would be
  ωn²·e + 2ζωn·ev (the law's own branch); OTB10 reads ar, so the flown row uses it.
- Operands: the IMU `acc_z`, the mocap e / ev rows, the reference ar row, the plant constant g. No mass, no thrust
  coefficient, no estimator state, no MPCOF part (the Amendment-2 / `tilt_ref_track` precedent).
- Needs `--obs-tilt-ref-err` (its law), `--att-err-ref tilt`, `--obs-vel-err-xy` and `--track fig8` (refused at argv
  and in the wheel otherwise). All are on in OTB10 and A.
- Ladder (`src/wnn/control/thrust_err.py`, fixed in code, provenance `+fzerr:K2:-2.9:+4.9`): zero-referenced; the
  centred quantile base ladder keeps its K = 2 inner cut pairs; the outer 3 cuts per side are geometric out to exactly
  −2.9 / +4.9 m/s² (the arm-A physical bounds, spec §1c). FAMILY T.
- Layout 38 → 39 rows. Controller ABI 87 → 88 (Rust `tail_extra.rs` + Metal `xt_apply` / `xt_fz_ref` under
  FC_XTAIL(13), RolloutParams / TrainParams + 1 word). The worker wheel is unchanged (no `ram_core` diff).

**Flag-off identity (gates).**

- `cargo test -p ram_controller --lib` (709 passed): every flag-off pin unchanged; `ctrl144_thrust_err_tests`
  (row = acc_z − law thrust, bit-exact on a hand-set state with and without ar; CPU == GPU score sweeps at fig-8 T = 3.5
  and 5.5; Metal split == CPU split; GPU walk == CPU walk; refusals; mixed population refused).
- `tests/controller_ctrl144b_thrust_err.py`: with the flag OFF, the OTB10 s1 argv AND the arm-A s1 argv resolve to
  byte-identical thresholds / layout / tokens / parsed arguments in the ABI-87 tree (b912c22a on site87_wnn11) and in
  this tree (site88_ctrl144b); the published winners score byte-identically on CPU in both trees. With the flag ON,
  arm B = arm A's rows unchanged + `fz_err`.
- `--gate` (lineage `mode = "determinism"`): A s1, flag off, on ABI 88 + this tree reproduces A s1's tree on
  site87_wnn11 + src_ctrl144a.

**Hypothesis.** `acc_z` and `acc_z_o` read the thrust surplus against g. On the figure-8 lobe the right thrust is
f_ref/m = √(|a_cmd|² + g²), up to 11.7 m/s² at T = 3.5 s, and the lobe sinks are deficits AGAINST f_ref (f/m at onset
9.2-10.2 vs f_ref 10.1-10.9; s2: 25 of 44 failures), invisible relative to g. A T-bank neuron would otherwise have to
combine acc_z, acc_z_o, ar_x and ar_y inside one 24-bit address. fz_err hands it the difference directly, so the T bank
can correct lobe sinks and the s1 drift onsets that A cannot see.

**Read.** The whole vector, paired per seed, against BOTH references: arm A sN (does fz_err add anything on top of the
ranging) and TRPL2H5OTB10 sN (the adopted base). The standard table (all-in 10 s mocap, 35 TEST units × 100 eps, MPCOF
eq-info row), the figure-8 T = 15 / 5.5 / 3.5 track reads and fails, satobs, hold_trace, plus the crash-onset re-run on
the C144B tags (same commands as arm A, `--arm l2bnmp_mocap_trpl2h5otb10azf`).

**Predictions (direction, not magnitude).**

| metric | vs arm A sN | vs TRPL2H5OTB10 sN |
|---|---|---|
| T=3.5 track-fails (figure-8, mocap, 35 x 100) | DOWN | DOWN |
| T=3.5 sinks (onset e_z sign; s2 has 25 of 44 at OTB10) | DOWN | DOWN |
| s1 drift-onset failures | DOWN | DOWN |
| T=3.5 climbs / ≥ +0.30 surplus bins | about UNCHANGED (A's job) | DOWN (A's prediction) |
| T=3.5 tilt error / lobe height error | NOT worse | NOT worse |
| T=3.5 succ / RMSExy | succ UP, RMSExy not worse | succ UP, RMSExy not worse |
| T=15 / T=5.5 track (succ, RMSExy) | UNCHANGED within seed noise | UNCHANGED within seed noise |
| hold all-in 10 s err° / stable° / steady° (the triple), pos | UNCHANGED within seed noise | UNCHANGED within seed noise |
| `fz_err` past its outer cuts at T=3.5 (satobs) | < 2 % of samples | — |

**Decision rule.** As for A: ADOPT means consistently better in the expected direction on the paired seeds, the rest of
the vector held, no magnitude bar; Luiz rules on the whole vector. n=3 first; ambiguous (2/3, or fails down while the
hold triple moves) goes to n=5 (s4, s5). If B beats OTB10 but not A, the fz_err row is not credited (A explains it).

**Falsifiers.**

- **The lobe-demand link.** fz_err is in range (satobs) and the T-bank neurons sample it (connectivity on the
  winners), yet the sinks and the s1 drift onsets do not move vs A: the deficit against f_ref was not the binding
  limit. Next suspect: authority (pwm − anchor vs `--delta-max` / the T range) and the motor lag, as for A.
- **Wiring null.** The T-bank neurons never sample fz_err: a wiring null that points to the WNN-11 FSN programme
  (quanta_v2 carries fz_err as a T unit), not a physics null.
- **Double correction.** Vertical limit cycles at hold (hold_trace) or a worse hold triple: acc_z, acc_z_o, fz_err and
  the alt_err integral together over-correct (spec §4 risk 3).

**What will not be claimed.** No MPCOF-gap closure at n=3; no attribution beyond the crash-onset re-run; no claim
that B fixes climbs beyond A; the in-run TEST on the VAL figure is not the read.

## Amendment 2 — arm B(c) fixed fz_err cuts (`trpl2h5otb10azfc`, log tag C144B, controller ABI 88)

**Amendment status: FROZEN** (Luiz 09/12/2026 ~18:20 EST: "I would like (a) and (c) and see how it goes to compare
regardless"). Both arms fly in C144B: (a) = arm B `trpl2h5otb10azf` exactly as Amendment 1 froze it, (c) = this arm.

**Why.** Arm B's data-placed ladder (Amendment 1: centred quantile base, K = 2 inner pairs kept) resolves on s1 to

```
-2.9  -0.7788  -0.2092  -0.0562  -0.0195  0.0195  0.0562  0.2491  1.1048  4.9   (m/s², arm B s1, ABI 88)
```

Its inner cuts (±0.02, ±0.056) sit inside the accelerometer noise (σ about 0.126 m/s²), so at hover those bits
flicker with sensor noise, not with a thrust error. Arm B(c) keeps the row, its layout and its outer reach and only
moves the cuts above the noise.

**The arm.** Two flags on top of arm A's flown argv (`add`; the first is arm B's):

```
--obs-thrust-err 
--obs-thrust-err-cuts -2.9:-1.6:-0.9:-0.5:-0.25:0.25:0.5:0.9:2.0:4.9
```

- Cuts (m/s², 10 = `--bits-per-feature 10`, the same count as B's ladder, so the layout (39 rows) and the bit
  count do not move): −2.9, −1.6, −0.9, −0.5, −0.25, +0.25, +0.5, +0.9, +2.0, +4.9. A ±0.25 dead band (about 2σ of the
  noise) around hover, geometric-ish outward, the same −2.9 / +4.9 physical reach as B (spec §1c).
- `--obs-thrust-err-cuts` (`src/wnn/control/thrust_err.py` `parse_fixed_cuts`) is refused unless `--obs-thrust-err`
  is on, the count equals bits_per_feature, the cuts strictly ascend, the first is −2.9 and the last +4.9, and none
  lies inside (−0.2, +0.2). Provenance `+fzerr:fixed:-2.9:-1.6:-0.9:-0.5:-0.25:0.25:0.5:0.9:2:4.9` (B keeps
  `+fzerr:K2:-2.9:+4.9`).
- No Rust change and no ABI move: the cuts are thresholds handed to the ABI-88 wheel like B's (site88_ctrl144b stays
  valid). Gates (`tests/controller_ctrl144b_thrust_err.py`): flag absent, the OTB10 / arm-A / arm-B s1 resolves equal
  the pre-B(c) tree's (ad9096a2, same wheel); flag on, the fz_err thresholds ARE the cuts and every other row, the
  names and the other tokens equal arm B's.

**Hypothesis.** B's fz_err inner bits toggle with accelerometer noise in hover, so the T bank either learns noise at
hover addresses or ignores the row. Cuts above the noise make every fz_err bit flip only on a real thrust error
(≥ 0.25 m/s²; Amendment 1's onset figures, f/m 9.2–10.2 vs f_ref 10.1–10.9, put most lobe-sink deficits past it), so (c) keeps (or delivers) B's lobe-sink and drift-onset gain with
a steadier hold. Against it: the fine inner cuts may carry the small-deficit onset signal the T bank needs early, and
(c) loses it.

**Queue.** Seed-major, interleaved with B: azf s1, azfc s1, azf s2, azfc s2, azf s3, azfc s3 (one at a time).

**Read.** Whole vector, per seed, four rows side by side: azfc sN, azf sN, arm A sN, TRPL2H5OTB10 sN. The same reads as
Amendment 1 (standard all-in 10 s mocap table with the MPCOF eq-info row, figure-8 T = 15 / 5.5 / 3.5 track reads and
fails, satobs, hold_trace, crash-onset re-run with `--arm l2bnmp_mocap_trpl2h5otb10azfc`). Predictions vs azf sN:
T=3.5 sinks / drift onsets / track-fails NOT worse (DOWN if the flicker hid the gain); hold triple and pos at all-in
10 s NOT worse (steadier if hover flicker cost B); T = 15 / 5.5 unchanged within seed noise; fz_err past ±0.25 at hold
(satobs) rare. Predictions vs A and OTB10 as Amendment 1's B column. Decision rule as Amendment 1 (ADOPT = consistently
better in the expected direction, the rest held, no magnitude bar, Luiz rules on the whole vector; n=3 first, n=5 if
ambiguous). If (c) and (a) both beat A, the one with the better whole vector is the candidate; if only one does, the
ladder placement is credited, not the row alone.

**Falsifier.** (c) ≈ (a) on every read: the inner-cut flicker was not binding (the T bank already ignored or averaged
it). (c) worse than (a) on sinks / onsets: the sub-noise inner cuts carried usable onset signal (averaged over the
address population), and the dead band hides it.

**What will not be claimed.** As Amendment 1; and no claim about the optimal fz_err ladder from two placements.
