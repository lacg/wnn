# CTRL-95 — the privileged teacher on the l2bnmi base (prereg, 29/11/2026, before any flight)

Luiz, 29/11: **l2bnmi is ADOPTED as the controller base** (l2bnm + `--integral-leak 0.9995`, real roll/pitch
integrals). l2bnmr and l2bnmri are not adopted. Once the l2bnmp s1 re-fly confirms, fly l2bnmpi on the new base.

Driver `logs/controller/ctrl95/queue_pi.sh` (block lines `Q95 ...` in `logs/controller/ctrl48/runs.log`), started
by the detached waiter `logs/controller/ctrl95/wait_then_queue.sh` once (1) the l2bnmp s1 re-fly has an END line in
runs.log, (2) its all-in 10 s score has landed (`ctrl83/data/l2bnmp_s1__all__10s.json` with `pos_ok`), and (3) no
controller is running. If that END is rc != 0 the waiter logs `Q95 HOLD` and does not start.
Controller v73 = ABI 73 (asserted before every flight).

## Arm (argv = the flown l2bnmi sN DEDUPED argv + ONLY the arm flags; tag `C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmpi_full_sN`)

| arm | flags added to l2bnmi | reference (pair) per seed |
|---|---|---|
| l2bnmpi | `--teacher-privileged --teacher-drop-infeasible` | s1, s2: `..._a70_..._gt_l2bnmi_full_s{1,2}` (ABI 70); s3: `..._a73_..._gt_l2bnmi_full_s3` |

v73 is flag-off identical to ABI 70 (`tests/controller_ctrl84_flag_off.py`, `tests/controller_ctrl92_flag_off.py`),
so the a70 references stand. Order s1, s2, s3, one at a time.

Validation (driver, dry run and before every flight): arm argv minus its flags, with the tag mapped back, equals the
l2bnmi argv byte for byte. Under ABI-73 phased_ga's own resolver the reference resolves to
`ileak 0.9995 0.9995 rerr None 7 priv off`; the arm moves ONLY the `priv` token (to `privileged+drop_infeasible`).
The calibration token and the digest of everything else (teacher keys and save paths excluded) stay equal, and the
seven ABI-70 training-range keys stay off. Any other movement aborts.

## Hypothesis (with mechanism)

The student keeps l2bnmi's argv; only the DAgger labels change. The teacher knows the true plant (per-motor wear,
mass, lag, inertia), anchors the collective at the true hover, and under saturation allocates roll/pitch first, then
collective, then yaw; episodes infeasible for any allocator (T/W < 1) are dropped. On l2bnm the privileged teacher
(l2bnmp) moved err and steady down on s2/s3. With real roll/pitch integrals (l2bnmi) the student can now hold the
sustained wear torque the better labels ask for, so the two should compose: lower err and steady than l2bnmi on
all-in 10 s, at no fails cost, closing part of the gap to MPCOF eq-info. TRAINING-only teacher: the flown controller
stays model-free (no observer, no MPCOF part in the student).

## Rule (n = 3, pairs l2bnmpi sN vs l2bnmi sN, N = 1, 2, 3)

The read is on THE experiment **all-in at 10 s** (cell `all`, 35 TEST units x 100 eps,
`ctrl83/data/<k>__all__10s.json`, via `ctrl83/allin_after_end.sh`). The l2bnmi s1-s3 rows already exist. The test
is "consistently better in the expected direction and not worse elsewhere", with no magnitude bar. l2bnmpi is
dropped at n=3 if, on all-in 10 s:
(A) its err is not lower than l2bnmi's on a majority of seeds, or
(B) its steady is higher on a majority, or
(C) its total fails over the 3 seeds exceed l2bnmi's total by more than 5 % (proportional), or
(D) it has more fails than l2bnmi on a majority.
Stable is floored from fails. The whole vector (stable / err / steady / pos / fails) is shown as values.
**pos is read both ways**: over all episodes and over the non-failed episodes (`ctrl83/allin_pos.py`). pos is not
part of A-D, but a pos loss on the non-failed read counts as "worse elsewhere".
A survivor goes to n=5 on Luiz's word. l2bnmp (on l2bnm) is shown for context, not as a pairing partner.

**Comparator: MPCOF eq-info** (row B, the reference row on top of the table). It is the target the gap is measured
against, not a pairing partner.

## Readout per END (automatic, background, CPU, nice 15)

`logs/controller/ctrl83/allin_after_end.sh <tag>` (all-in 10 s + pos over the non-failed eps) produces a
`Q95 ALLIN <tag> ... : <the arm's table row>` line in runs.log. A failure is logged as `Q95 ALLIN FAIL` and does not
stop the queue. The table is `python3 scripts/ctrl_seed_table.py --experiment all-in` (l2bnmi shown as `(base)`).

## Risks

- The teacher is better informed than the student can be; labels that need unobservable information make the DAgger
  fit worse (aliasing). Watch fails and err.
- l2bnmp s1 is the re-fly after the MEMORY-recorder fix (31639af4); if it fails again the block holds (attempt rule).

## Timing

~1-1.5 h per run at nice 5 (l2bnmp s2/s3 on ABI 73: 72 / 53 min), plus a few minutes of background all-in per END.
3 runs ≈ 3-4.5 h after the start condition.
