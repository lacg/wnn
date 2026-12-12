# CTRL-148: closing the figure-8 precision gap on TRPL2H5OTB10TWTM — arms A1 "deadband" and A2 "xy-integral" — preregistration (12/12/2026)

**Status: FROZEN 12/12/2026 13:58 EST — Luiz: "let's do both" (A1 AND A2 fly; A2 despite the stated CTRL-131 prior).** Luiz said "yes, please" on 12/12/2026 to arms A1 + A2 as proposed in the
diagnosis. He still has to rule on A2 given the CTRL-131 prior (see the A2 section) before this is frozen. The
driver refuses a live start until the status reads FROZEN.
Plane CTRL-148 (6b47c804-d848-40d4-a664-fdf519be5cfc). Spec `experiments/controller/ctrl148.toml` ('C148Q' lines).
Diagnosis: `docs/ctrl148_tracking_precision_gap.md` (flight-dynamics, 12/12).

- Base: TRPL2H5OTB10TWTM (`l2bnmp_mocap_trpl2h5otb10twtm`, CTRL-145 2b, ADOPTED 12/12; flown on ABI 89).
- Both arms are EXISTING flags. No code change: controller ABI 94 (deploy-1212-med3 fdd87115, the live wheel after the deploy;
  MEDxyz as the tracking sink's 8th float).
  The lineage determinism gate (flag off: ABI 89 wheel + the TWTM tree vs the ABI 94 wheel + this tree, on TWTM s1)
  must PASS before the first run (`logs/controller/ctrl148/lineage_gate.yaml`).
- n=3, seeds s1..s3, seed-major (A1 s1, A2 s1, A1 s2, ...). Each arm is paired with TWTM sN. `--num-eval-folds 5`, no
  memory stage (as the base).
- Model-free (Luiz's standing rule): no observer and no MPCOF part. A1 changes input ladders. A2 adds an EMA of the
  student's own measured error.
- Queued by `logs/controller/ctrl148/queue_after_deploy.sh`. It waits for 'DONE deploy-1212', 'R2G gates done' and
  no phased_ga.

## Arm A1 "deadband" (`trpl2h5otb10twtmd`)

**Flag delta (one lever):**

    --input-outer-range abp=2:0.4,pos=2:0.35,vel=2:2.5,ev=2:1.5,ar=2:4      (was pos=2:0.9 ... ar=2:6.5)

**Hypothesis.** The shrunken figure comes from input-ladder resolution. The student cannot tell a 6 cm error from a
13 cm one, nor a 2.2 m/s² demand from a 6 m/s² one. It therefore flies a position loop with a deadband of about
0.1-0.15 m.

**Same budget: yes.** It keeps the same 37 rows, 10 cuts per row and 370 input bits. The `arch_shape_from_spec` prefix
is unchanged. The budget is freed by two outermost cuts that the student never crosses. In the in-window traces
(TWTM s1, units 99990101 + 99990118, 16 episodes each), measured on the scorer's own rows:

- the 0.9 m e_x / e_y cut is crossed on 0.0000 % of steps at T = 15, 5.5 and 3.5;
- the 6.5 m/s² ar cut is crossed on 0 % of steps, because max |a_ref| is 6.45 m/s² at T = 3.5 and the training T
  range stops at 3.5 s.

Each freed cut is re-spent inside its gap band. The mechanism is the CTRL-128 reach: the 2 innermost fitted pairs are
kept, and the outer 3 cuts per side are placed geometrically out to B.

**pos (e_x, e_y): B 0.9 -> 0.35 m.** These cuts are computed from the seeds' own kept inner cuts. Only the outer 3 per
side move.

```
            old outer (per side)              new ladder (10 cuts)
s1 e_x   -0.30 -0.10 | ... | 0.139 0.354 0.9   [-0.35 -0.161 -0.074 -0.034 -0.000 0.029 0.055 0.101 0.188 0.35]
s1 e_y                                         [-0.35 -0.199 -0.113 -0.064 -0.035 0.001 0.038 0.079 0.166 0.35]
s2 e_x                                         [-0.35 -0.178 -0.090 -0.046 -0.010 0.025 0.061 0.110 0.196 0.35]
s2 e_y                                         [-0.35 -0.179 -0.092 -0.047 -0.014 0.022 0.058 0.106 0.193 0.35]
s3 e_x                                         [-0.35 -0.163 -0.076 -0.035 -0.002 0.030 0.064 0.113 0.198 0.35]
s3 e_y                                         [-0.35 -0.199 -0.114 -0.065 -0.028 0.004 0.039 0.081 0.169 0.35]
```

- **Before:** the band 0.05-0.35 m had 2 bins, [0.055, 0.139] and [0.139, 0.354], a factor of 2.55 each.
- **After:** it has 3 bins, with a ratio of 1.7-2.2 per bin. Cuts at about 0.10 and 0.19 m sit on the measured
  median / q90 of the student's |e| at T = 15 (0.09 / 0.20 m) and near the T = 5.5 median (0.14 m).
- **Unchanged:** the hover resolution (the kept, fitted inner cuts, the near-zero cut included) and the "past 0.35 m"
  level. The old 0.354 cut was already the last live one.
- **Cost:** the outermost bin, which nothing reached.
- 0.3-0.5 % of the T = 15 samples, 3 % of T = 5.5 and 9-13 % of T = 3.5 lie past 0.35 m. They read as saturated, as
  they effectively did before (0.354-0.9 was one bin that no sample left).

**ar (ar_x, ar_y): B 6.5 -> 4.0 m/s².** The ladder is the same for every seed, because it is fixed by
`--track-input-range ar=0.1:7`:

```
old  ±{0.100, 0.234, 0.709, 2.146, 6.5}
new  ±{0.100, 0.234, 0.603, 1.553, 4.0}
```

- **T = 15:** the low band, where the x/y peaks are 0.18 / 0.36, is unchanged.
- **T = 5.5:** the x/y peaks are 1.31 / 2.6. They were split by the 2.146 cut and now by 1.553.
- **T = 3.5:** the x/y peaks are 3.2 / 6.4. They fell in ONE bin [2.146, 6.5) and are now split by the 4.0 cut.
  The y demand lies past 4.0 on 27 % of T = 3.5 steps.
- **Ratio per bin** in 0.23-4 m/s²: 3.03 before, 2.58 after.

**Predictions.** Each is paired by seed against TWTM sN, on the 35 TEST units, mocap, `all` cell.

- **Figure scale at T = 15:** median x_pos_gain and y_pos_gain >= 0.95 (TWTM s1: 0.87 / 0.77). The source is
  `gain_phase`, survived, last window.
- **RMSExy at T = 15 / 5.5 / 3.5:** DOWN at every T, on the paired seeds. RMSExyz is reported beside it.
- **Hold vector held:** all-in 10 s + mocap (stable, err, steady, pos, fails), track succ % at T = 15 / 5.5 / 3.5 and
  trk-stbl % not worse.

**Falsifiers.**

- Scale at T = 15 does not move (|Δgain| < 0.03 on 2 of 3 seeds). Then resolution is not the cause.
- **Competing explanation (H-dilution).** The base's T = 15 RMSExy rose from 0.104-0.110 m (TRPL2H5O, bpf 8: an even
  COARSER band, cuts at 0.04 | 0.20 | 0.9) to 0.150-0.165 m when the 9 outer-twin rows arrived (TRPL2H5OT). Since
  then it has stayed at 0.124-0.191 m (OTB10, TWT, TWTM).
  - That history points at receptive-field dilution, i.e. 24 address bits over 37 rows, as a rival cause of the shrink.
  - If A1 fails, this is the next hypothesis to test (not part of this story).
- Gain up but T = 3.5 succ down: the saturation past 0.35 m / 4 m/s² costs the fast figure. This is reported as a
  trade.

## Arm A2 "xy-integral" (`trpl2h5otb10twtmi`)

**Flag delta (one lever):**

    --obs-pos-err-xy-i 0.9995

**The input** is the frozen CTRL-131 input (`docs/ctrl131_pos_err_xy_i_prereg.md`; ABI 86, `controller/tail_extra.rs`
+ the Metal `xt_apply`). It adds two rows, `e_x_i` and `e_y_i`. They are a leaky integral of the student's OWN
measured position error (mocap-fed e_x / e_y), stepped once per physical step and reset per episode:

    I <- 0.9995 * I + 0.0005 * e         (EMA in metres; tau = dt / (1 - leak) = 2 s at 1 kHz; bounded by max|e|)

- The rows sit at the very tail, after the tracking rows, before the 9 outer twins. The feature count goes from 37 to
  39, inside the Metal 40-feature capacity.
- Their ladder is the run's usual quantile fit (200 flown calibration episodes).

**Why tau = 2 s (leak 0.9995).**

- Training episodes are 5 s (`--steps 5000`), and tau has to settle inside them, or the student never sees a settled
  integral in training and meets one only at TEST (4 laps). At tau = 2 s the integral reaches 92 % in 5 s; at
  tau = 10 s it would reach 39 %.
- A shorter tau would make the rows a copy of e_x / e_y.
- Keeping the frozen value also keeps A2 a one-lever arm (the input exactly as flown in CTRL-131), not a new input.
- **Known leak of the figure into the rows:** the EMA passes the reference-synchronous error with gain 0.77 at the
  T = 15 x fundamental, 0.27 at T = 3.5. So at slow T the rows carry part of the figure error as well as the offset.

**Hypothesis.** The 6-11 cm xy offset (episode-mean of e, diagnosis §1) is an unobserved steady bias that the
proportional e rows cannot accumulate. The z twin of this lever, `--alt-integral pi`, removed the same class of error
in z.

**Audit of the feature-shape consumers.**

- **Python layout:** `feature_layout._tail_extra_block` names [e_x_i, e_y_i] before the twins. `pos_err_xy_i_kw`
  forwards the leak at every WnnController construction site: evaluator (4 sites), dagger, ga_memory (2),
  arch_adaptation, reward_gated, controller_grid_search, phased_ga.
- **Rust:** `enable_tail_extra` / `TailExtra` handle the CPU rollout, the DAgger trainer, the calib sampler rows and
  the scorers. The Metal `xt_apply` (FC_XTAIL) covers the GPU score, split and walk. All are pinned by
  `ctrl131_xtail_tests` (CPU == GPU, rows on).
- **The integral is the student's:** it is computed inside the student's controller from the e it reads. No teacher
  or truth-shaped quantity is fed to it (the ABI 75-79 alt-integral trap, Rule 6b, does not arise).
- **On ABI 93 (smoke) / 94 (gate):** the posi rows + OT twins + b10 + T/W tail + mass jitter combination runs end-to-end. A plumbing smoke
  at the gate budget is in "Gates" below. The `cargo test -p ram_controller --lib --no-default-features` suite
  (including `ctrl131_xtail_tests` and the CPU/GPU parity sweeps) passes on this tree: 762 passed, 0 failed, 35 ignored.

**Prior evidence, stated up front.** CTRL-131 flew this exact input on TRPL2H5O (bpf 8, no twins), paired n=3. It
FAILED its launch condition badly:

- T = 3.5 succ was -48.5 pp (−42.5 / −65.1 / −38.0);
- T = 3.5 RMSExy was +0.034 m;
- T = 5.5 succ was −3.6 pp and T = 15 succ −1.3 pp;
- T = 15 RMSExy was 0.098 / 0.128 / 0.123 vs 0.106 / 0.110 / 0.104 m.

No mechanism for that failure was diagnosed. A2 re-asks the question on a base that differs in four ways: b10 inner
resolution, OT twins, training at T/W tail + mass ±38 %, and the new reading of the error as an offset at every T.
Expectation is therefore weak. If A2 fails the same way on T = 3.5, the integral is closed for the WNN at this width
and a write-up of the failure mode follows.

**Predictions.** Paired by seed against TWTM sN.

- **Offset:** median |x_err_dc| and |y_err_dc| <= 0.02 m at T = 15 and 5.5 (`gain_phase`, survived, last window).
  TWTM s1 unit 99990101: about 0.06 m.
- **RMSExy:** DOWN at T = 15 and 5.5. At T = 3.5 it is not worse.
- **Hold vector held:** as A1. The integral should also lower the hold all-in pos.

**Falsifiers.**

- The offset does not drop below the base's on 2 of 3 seeds. Then the offset is not an unobserved bias the student can
  learn to cancel. One limit is named: a teacher that keeps the same offset caps the student, and the privileged
  teacher's xy offset is not measured.
- T = 3.5 succ collapses as in CTRL-131: the rows cost the fast figure.

## Read (TEST, once, after the queue's scoring)

- **Standard read:** the standard ctrl_seed_table arms table (all-in 10 s mocap, 35 CF2.1 TEST units x 100 eps,
  MPCOF eq-info row) plus the figure-8 track read at T = 15 / 5.5 / 3.5.
  - Columns: succ %, trk-stbl %, RMSExy AND RMSExyz (`rmse_xy`, `rmse3`), MEDxy (`med_xy`; MEDxyz once its column
    exists), fails.
  - Arms are on rows, with TWTM s1-s3 beside them, absolute values side by side.
- **Figure scale and offset:** `python -m wnn.control_bench.probes.gain_phase <k> --T <T> --cell all --eps 16
  --pos-sensor mocap` for TWTMD / TWTMI / TWTM s1-s3 at T = 15 / 5.5 / 3.5.
  - It gives x/y_pos_gain and x/y_err_dc, as the median [q25, q75] of the survived last window.
  - The waiter runs it after 'C148Q DONE'. Each run is gated on reproducing the cached track read.
- The in-run 'END' rows are the VAL figure and are never cited. The gen-lines are never cited.

## Decision rule (house rule)

ADOPT means consistently better in the expected direction on the paired seeds, with the rest of the vector held. There
is no magnitude bar.

- **A1:** T = 15 scale up and RMSExy down.
- **A2:** offset down and RMSExy down.
- **Held for both:** hold all-in 10 s + mocap, track succ % at T = 15 / 5.5 / 3.5, trk-stbl %.

n=3 first. If the result is ambiguous, run n=5 (s4, s5). Luiz rules on the whole vector. A1 and A2 are separate levers
on the same base; a combination is a later story.

## Gates (before the first run)

- **Lineage determinism gate, flag off:** ABI 89 wheel (`wnn7/site89_ctrl145`) + TWTM tree (`wnn7/src_twtm`, commit
  0338b8f7, control tree 57097dd8), against the ABI 94 deploy-1212-med3 wheel (`wnn7/site94_med3`, .so
  5bb34b439cb3939a) + this branch's control tree (e99731df, the same as deploy-1212-med3). Base: TWTM s1. Result:
  `logs/controller/ctrl148/lineage_gate.yaml`. **PASS** (12/12/2026 13:26 EST): legs old / new1 / new2 rc 0, gen lines,
  stage-select / held-out lines, gen digests and checkpoint fingerprints identical.
  - An earlier gate on the ABI 93 deploy-1212 wheel (.so 484949d565fcb781, tree 522da583) PASSED at 13:14 EST. It was
    superseded when the deploy moved to deploy-1212-med3.
  - **Tooling bug found and fixed on the way:** the first attempt died in the OLD leg before it flew. Since WNN-12,
    `scripts/ctrl_determinism_gate.py` imported `wnn.io` at module load, and its `argv` / `fp` steps run under the
    leg's own src. The ABI-89 tree has no `wnn.io`. The helper now reads and writes its own fingerprints file with plain
    libyaml (`tests/test_ctrl_determinism_gate_helper.py`). Every gate whose parent predates deploy-1212 needed this
    fix.
- **Driver `--dry-run`:** 6 runs, each "vs parent: only the arm flags (+ save paths) differ". The calibration token
  reads `outer:...pos=2:0.35...ar=2:4` (A1) and `+posi:0.9995` (A2).
- **Plumbing smoke** (gate budget, ABI 93, seed 31337901, units 77770001-2; plumbing only, no numbers cited): A1 and
  A2 run end-to-end through calibration, GRID, NEURONS, held-out and stage-select, both rc 0.

## What will not be claimed

- No MPCOF-gap or SF-PPO-gap closure claim at n=3.
- No claim that 0.35 m / 4 m/s² are optimal bounds, or that tau = 2 s is the optimal leak (one setting each).
- No claim outside the CF2.1 TEST population.
- A gain in scale that costs T = 3.5 success is reported as a trade.
