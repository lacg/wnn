# CTRL-155: rate / thrust gain and lag mismatch on TWTM — the label/decode interaction — preregistration (14/12/2026)

**Status: FROZEN 14/12/2026 20:30 EST — Luiz 14/12 ~19:30 EST: "let's try all of these" (the four CTRL-154 levers); arms
A1 and A3 fly, A2 is priced below and waits for Luiz.** Plane CTRL-155 (eaacc36f-abcf-4a2c-92e2-7aee89ef9d0a).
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
