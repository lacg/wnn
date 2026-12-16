# CTRL-155: rate / thrust gain and lag mismatch on TWTM — the label/decode interaction — preregistration (14/12/2026)

**Status: FROZEN 14/12/2026 20:30 EST — Luiz 14/12 ~19:30 EST: "let's try all of these" (the four CTRL-154 levers); arms
A1 and A3 fly, A2 is priced below and waits for Luiz. Amendment 1 (14/12 ~22:00 EST, before any data, Luiz 21:05
"build it now"): A2 TWTML BUILT and flies as the third arm (9 runs).** Plane CTRL-155 (eaacc36f-abcf-4a2c-92e2-7aee89ef9d0a).
Spec `experiments/controller/ctrl155.toml`, 'C155Q' lines. Diagnosis: CTRL-154 (`logs/controller/ctrl154/data/p2_decomp.yaml`,
`p3/loop_shape_*.yaml`, `p15/imitation_*.yaml`). Parent: TWTM (`l2bnmp_mocap_trpl2h5otb10twtm`) sN, flown on ABI 89.

## What the code actually does (verified, controller ABI 100 tree)

- **The DAgger label is ABSOLUTE.** `dagger_label_delta` is off in every flown recipe; `output_target_at` ->
  `output_decode_target` -> `CtbrSpec::encode` writes the teacher's setpoint u* on its +-range thermometer.
- **The decode is a DELTA.** `decode_ctbr` (delta law on): `sp_k = leak * sp_{k-1} + decode_delta(m, raw)`, with
  `decode_delta` = `delta_max_bank(m) * <the same thermometer value>`. With leak 0.7 and delta_max 0.6 a converged table
  (raw = u*) gives `sp = 0.7 sp + 0.6 u*` -> **steady setpoint = 0.6 / 0.3 = 2 u***, a DC gain of 2 on T, p, q (yaw: 0.5 /
  0.3 = 1.67), plus a first-order lag (pole 0.7 per 10 ms step, tau ~28 ms) between the table and the firmware.
  gamma cancels between encode and decode. CTRL-154 P2 read the label as `u* - 0.7 u_prev`; that is wrong — the
  brief's "absolute labels decoded as a delta" is what the code does.
- History: ct40 found the delta law beat absolute (grid steady 1.22 vs 1.92 deg); `docs/ctrl_steady_gap_student.md` §3:
  the memory shrinks p/q to 0.56-0.59 of the teacher in transients and the gain 2 restores the slope. CTRL-48 D
  (`--delta-max 0.5`, all banks) was NOT adopted; Y (yaw 0.5) was.

## Arms (single factor each vs TWTM sN; n=3, s1..s3, seed-major A1 then A3 per seed)

| arm | registry arm | flags vs TWTM | hypothesis |
|---|---|---|---|
| A1 TWTMA | `l2bnmp_mocap_trpl2h5otb10twtma` | `--ctbr-absolute-banks T,R,P` (NEW, controller ABI 101) | The gain-2 + 28 ms lag on T/p/q is what the student's hold limit cycle and the T=3.5 lag come from; decoding those three banks absolutely (sp = the table's u*, same label) removes both, the yaw keeps its delta law (Y adopted). |
| A3 TWTMU | `l2bnmp_mocap_trpl2h5otb10twtmu` | `--delta-max 0.3` (**pure flag change**; yaw keeps `--delta-max-yaw 0.5`) | Unity DC gain (0.3 / (1 - 0.7) = 1) with the lag kept: separates "the gain is wrong" from "the lag is wrong". If A3 ~ A1 the gain is the lever; if A1 >> A3 the lag is. |

- `--ctbr-absolute-banks` takes letters from T,R,P,Y (`wnn/control/ctbr_absolute_banks.py`). A bank named there decodes
  `spec.decode(raw)` (the absolute decode) while every other bank keeps the delta law; the label is unchanged (absolute),
  and if `--dagger-label-delta` is ever on, the absolute banks keep the absolute label (`bank_decodes_absolute`). Refused
  without `--output-mode ctbr --ctbr-delta-law` (every bank is already absolute). CPU decode + Metal rollout + Metal trainer
  walk carry the mask (`ctbr_abs_mask`); provenance gains ` abs_banks=0b0111` only when on.
- Same rows, bits, neurons, cells: nothing on the FPGA/MCU changes except the decode's two multiplies.

### A2 (delta labels + previous command as an input) — NOT implemented, priced, needs Luiz

The flag pair exists only on the motor path (`--dagger-label-delta` + `--obs-pwm`), and `--obs-pwm` is refused under ctbr
with the reason "no hidden accumulator", which is false under the delta law (the leaked setpoint IS one) — a Rule 6b
issue, raised here and on CTRL-155. Doing A2 properly: `dagger_label_delta` under ctbr on the CPU and GPU trainer walks
(the GPU walk `bptt_walk_gpu.rs` has no label_base), a per-bank previous-setpoint feature row (CPU + Metal + calibration +
RF family mapping), parity tests. **Price ~3-4 h agent time + one 5-min gate; flies as its own spec (6 h) after A1/A3.**
Luiz decides: build it now (queues after CTRL-158) or only if A1/A3 move the hold.

### Amendment 1 (14/12/2026 ~22:00 EST, before any CTRL-155 data): A2 BUILT, third arm of C155Q

Luiz 14/12 ~21:05 EST (relayed): "CTRL-155 A2: BUILD IT NOW ... Add it as the third arm of C155Q (9 runs)."

| arm | registry arm | flags vs TWTM | hypothesis |
|---|---|---|---|
| A2 TWTML | `l2bnmp_mocap_trpl2h5otb10twtml` | `--dagger-label-delta --obs-ctbr-sp-prev` (NEW input, controller ABI 101) | The label/decode DISAGREEMENT (absolute label, leaky-delta decode) is the cause, not the delta law itself: keep the actuator law, make the label the delta the law must add (u* - 0.7 sp_prev on the delta alphabet) and let the student SEE sp_prev, so table and decode agree. Same predictions as A1 (hold steady / err down, T=3.5 RMSExy down, track held). A2 ~ A1 -> the disagreement is the lever whichever side is fixed; A1 >> A2 -> the delta law itself (gain/lag) is. |

Command-line delta vs TWTM: --dagger-label-delta --obs-ctbr-sp-prev (both store_true, no value).

What was built (all default-off; flag off = ABI 100 bit-identical by the cargo suite and the cross-tree gate):
- **Label-delta under ctbr was already wired on the CPU walk** (verified): the rollout records
  `label_base = leak * pwm_prev` (anchor 0 under ctbr, no rebase), `output_target_at` -> `delta_label_target` ->
  `CtbrSpec::encode_delta`. The flown recipe is sn=0 (direct-write, CPU `bptt_train_window`); the label-delta guard is
  sn=0-only, so the "GPU walk has no label_base" concern above does not apply to this recipe (the sn>0 GPU walk consumes
  host-built plans and would inherit the targets; it is not exercised here).
- **New input block a5 `obs_sp_prev`** (`CtbrSpec.obs_sp_prev`, `--obs-ctbr-sp-prev`): 4 features = the accumulator the delta
  law adds to (`pwm_prev[m] / range[m]`, in [-1, 1]), FIRST in the cascade block (the residual stays last). Names
  `csp_t, csp_p, csp_q, csp_r`, RF families T / R / P / Y, zero-referenced ladder. Refused without `--ctbr-delta-law`.
  Recorded per step (`TrajectoryRs.sp_prev`, `ReplayObs.sp_prev`) and replayed by the CPU trainers (BPTT window + split);
  the Metal rollout scorer reads `pwm_acc` in-kernel (`RolloutParams.cas_sp_prev`); the Metal replay kernels (train /
  record / split) REFUSE it loudly and the trainer falls back to the CPU split (no silent zero replay).
- **Teacher-flown rollouts lend the setpoint that flew** (`lend_ctbr_setpoint`): the calibration sampler, the address
  recorder and `--expert-drives` set the student's accumulator to the teacher's previous CTBR label before `step()`
  whenever a5 or delta labels are on under ctbr (the CTBR twin of the obs_pwm proxy), so the a5 ladder and the delta-label
  base read real setpoints (Rule 6b: the combination fixed, not fenced).
- **Rule 6b `--obs-pwm` refusal text fixed** (Rust + Python): no longer claims "no hidden accumulator"; it names
  `--obs-ctbr-sp-prev` as the CTBR accumulator input (obs_pwm stays refused: it is the MOTOR-level feature).
- Cost on the MCU/FPGA: +4 input rows (40 bits at bpf 10), no new cells beyond what the GA allots.

Tests: `ctrl155_sp_prev_tests` (contract / order / refusals / provenance; live a5 == accumulator / range; replay == live
and stale replay refused; label base == leak * sp_prev on decision steps; calibration a5 columns non-degenerate;
CPU == Metal score with a5 (+ rate-I) and the kernel reads it; Metal record refuses a5, gpu-flagged trainer == CPU walk);
Python `test_sp_prev_a2` (+4 csp rows with real ladders, every other row byte-identical, ctbr['obs_sp_prev'], refused
without the delta law). Setup becomes 9 runs (seed-major A1, A3, A2), **ETA 9 x ~1.95 h = ~17.5 h**.

## Decision rule

ADOPT (per arm, vs TWTM sN) = consistently better in the expected direction on the whole vector, no magnitude bar, judged
by Luiz: the hold all-in + mocap table (err / stable / steady, succ %) and the track table (all + nom, T = 15 / 5.5 / 3.5,
succ % and RMSExy). A T=3.5 loss decides against. n=3 first, n=5 if ambiguous. A1 vs A3 is read as a mechanism split, not a
second adoption.

**Predictions:** hold steady and err down on 3/3 (TWTM all-in steady 0.738 / 1.211 / 1.209, err 1.053 / 1.468 / 1.509);
track T=3.5 RMSExy down (less lag); the SAT probe's p/q saturation share down. **Would refute:** neither arm moves hold
steady while the sat probe shows the decoded setpoint now tracks the teacher at gain ~1 (the mismatch was real but not the
cause).

## Setup

n=3, s1..s3, `--num-eval-folds 5`, no memory stage, built from the flown TWTM sN recipe. Lineage determinism gate before the
first run (ABI 101 + this tree, flag off, reproduces TWTM s1 on ABI 89). Scoring as CTRL-150: track:all, track:nom, allin,
allin_pos, probe, sat, sat_pair, satobs, hold_trace; mocap; periods 15 / 5.5 / 3.5. **ETA** 6 runs x ~1.95 h = ~12 h.

## Tests (on the branch, before deploy)

- `cargo test -p ram_controller --lib --no-default-features`: full suite green incl. `ctrl155_absolute_banks_tests`
  (mask validation; mask 0 bit-identical; T/R/P decode == spec.decode, yaw == leak*prev + decode_delta; CPU == GPU score;
  CPU == GPU trainer walk) and every existing CPU/GPU parity sweep.
- `tests/controller_ctrl155_158_levers.py`: flag OFF across trees and wheels (ABI-100 tree + wheel vs this tree + ABI-101
  wheel: 370 thresholds, calibration token, ctbr dict, 305 parsed arguments identical); flag ON adds exactly
  `ctbr['absolute_banks'] = 7`.

## Amendment 2 — ruling on n=3, TWTML to n=5 (Luiz 16/12/2026 ~07:05 EST, before any s4/s5 data)

**A1 TWTMA and A3 TWTMU: NOT ADOPTED** (Luiz agreed). T=3.5 succ is lower than TWTM on 3/3 seeds for both (means 90.8 and 85.9
vs 99.3 %). **A2 TWTML goes to n=5.** Its n=3 means vs TWTM s1..s3: hold err 1.849 vs 1.343 deg, steady 1.654 vs 1.053 deg,
pos 0.173 vs 0.173 m; T=3.5 succ 99.7 vs 99.3 % (higher on 3/3), RMSExyz 0.329 vs 0.300 m.

**Extension:** TWTM s4/s5 already flew in C149X, so only TWTML flies s4 and s5, each built from the flown TWTM s1 recipe with
`--base-seed 31337000+s` (`[parent] seed = 1`). Same flags, same ABI 101, same lineage verdict as C155Q. Spec
`experiments/controller/ctrl155_n5.toml`, 'C155X' lines. Queue: after C157X, before C156Q.

**Unchanged:** the read and the predictions, now on n=5, paired vs TWTM s1..s5, over the whole vector.

## Clarification — the T=3.5 line (Luiz 16/12/2026 ~13:20 EST, after TWTML s1..s3 were scored, before s4/s5)

"A T=3.5 loss decides against" is not a hard rule. A T=3.5 loss is weighed in the whole vector: its size, its consistency
over the seeds, and what improves against it (CTRL-157 ruling). Luiz judges.

## Ruling — TWTML NOT ADOPTED (Luiz 16/12/2026, n=5); CTRL-155 closed, no arm adopted

Luiz agreed at n=4 (~15:05 EST) that TWTML was heading to "not adopt", to be closed at n=5 unless s5 changed the picture; it did not.
TWTML vs TWTM, means over s1..s5 (TEST):
- Hold: err 2.000 vs 1.531 deg, steady 1.841 vs 1.288 deg, pos 0.170 vs 0.175 m, fails 6 vs 0 of 17500 (all 6 on s2).
- Track T=3.5: succ 98.0 vs 98.6 % (better on 3/5 seeds), RMSExyz 0.409 vs 0.304 m (worse on 5/5 seeds), err 8.988 vs 7.836 deg.
