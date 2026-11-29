# CTRL-94 — the controller v73 queue (prereg, 28/11/2026, before any flight)

Driver `logs/controller/ctrl94/queue_v73.sh` (block lines `Q94 ...` in `logs/controller/ctrl48/runs.log`). Controller
v73 = ABI 73 (merge cbc27839: CTRL-84 MLP head + CTRL-92 privileged allocation teacher), installed 21:10 EST.
Flag-off v73 == ABI 70 (pinned by `tests/controller_ctrl84_flag_off.py` + `tests/controller_ctrl92_flag_off.py`).

## Arms (argv = the flown l2bnm sN DEDUPED argv + ONLY the arm flags; tag `C-S2-d_wposx2_a73_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_<arm>_full_sN`)

| arm | flags added to l2bnm | runs here |
|---|---|---|
| l2bnmi | `--integral-leak 0.9995` | s3 (s1, s2 flown on ABI 70, kept) |
| l2bnmr | `--obs-rate-err` | s2, s3 (s1 flown on ABI 70, kept; the a70 s2 was voided) |
| l2bnmri | `--integral-leak 0.9995 --obs-rate-err` | s1-s3 |
| l2bnmp | `--teacher-privileged --teacher-drop-infeasible` | s1-s3 |

Order: l2bnmr s2, l2bnmi s3, l2bnmr s3, then ri s1, p s1, ri s2, p s2, ri s3, p s3 (9 runs, one at a time).
The table pairs the a70 and a73 runs of l2bnmi / l2bnmr as one arm (`scripts/ctrl_seed_table.py` DEFAULT_ARMS and
`ctrl83/cells.py` EXTRA_WNN_SEED carry both patterns).

Validation (driver, dry run and before every flight): arm argv minus its flags, with the tag mapped back, equals the
l2bnm argv byte for byte. Under ABI-73 phased_ga's own resolver, the arm moves ONLY its lever tokens
(`ileak` / `rerr` / `priv`). The calibration token and the digest of everything else stay equal, and the seven
ABI-70 training-range keys stay off. Any other movement aborts the queue.

## Hypotheses (with mechanism)

- **l2bnmi** (CTRL-91b): with a ~2 s roll/pitch integral leak instead of ~0.1 s, the integral is a true integrator
  of the sustained wear torque, so steady and err drop on all-in.
- **l2bnmr** (CTRL-91b): the measured rate-loop error (tau 0.05 s) exposes the lag-driven transient and the yaw hold
  to the memory, so err drops on all-in without a steady loss.
- **l2bnmri**: the two levers act on different signals (the slow integral vs the fast rate error), so they compose
  and beat l2bnm on err and steady at no fails cost. If ri only matches the better single lever, they do not compose.
- **l2bnmp**: the student keeps its argv. Only the DAgger labels change. The teacher knows the true plant
  (per-motor wear, mass, lag, inertia), anchors the collective at the true hover, and under saturation allocates
  roll/pitch first, then collective, then yaw. Episodes that are infeasible for any allocator (T/W < 1) are dropped.
  Under wear and saturation the labels should be better, which should close the steady and fails gap to MPCOF
  eq-info on all-in. This is a TRAINING-only teacher. The flown controller stays model-free, with no observer and
  no MPCOF part in the student.

## Rule (n = 3 per arm, pairs <arm> sN vs l2bnm sN, N = 1, 2, 3; each arm judged on its own)

The read is on THE experiment **all-in at 120 s** (cell `all`, 35 TEST units × 100 eps,
`ctrl83/data/<k>__all__120s.json`, via `ctrl83/allin_after_end.sh`). The l2bnm s1-s3 rows already exist. The test
is "consistently better in the expected direction and not worse elsewhere", with no magnitude bar. An arm is
dropped at n=3 if, on all-in:
(A) its err is not lower than l2bnm's on a majority of seeds, or
(B) its steady is higher on a majority, or
(C) its total fails over the 3 seeds exceed l2bnm's total by more than 5 % (proportional), or
(D) it has more fails than l2bnm on a majority.
Stable is floored from fails. The whole vector (stable / err / steady / pos / fails) is shown as values.
**pos is read both ways**: over all episodes, and over the non-failed episodes (`ctrl83/allin_pos.py`; failed
episodes drift metres away and inflate the all-eps mean). pos is not part of A-D, but a pos loss on the non-failed
read counts as "worse elsewhere".
A survivor goes to n=5 on Luiz's word. Arms are not compared with each other for adoption, except that ri is read
against i and r to answer "do they compose".

**Comparator: MPCOF eq-info** (row B, the reference row on top of the table). It is the target the gap is measured
against. It is not a pairing partner.

## Readout per END (automatic, background, CPU, nice 15)

`logs/controller/ctrl83/allin_after_end.sh <tag>` (all-in 120 s + pos over the non-failed eps) produces a
`Q94 ALLIN <tag> ... : <the arm's table row>` line in runs.log. A failure is logged as `Q94 ALLIN FAIL` and does not
stop the queue. The table is `python3 scripts/ctrl_seed_table.py --experiment all-in --horizon 120`.

## Risks

- l2bnmp: the teacher is better informed than the student can be, so its labels may need information the student
  cannot observe. That would make the DAgger fit worse (aliasing), not better. Watch fails and err on all-in.
- Concurrency: the CTRL-84 MLP campaign runs beside this queue (a plain python driver, nice 15). The wall minutes
  (tie-breaker only) are inflated for both.

## Timing

1-1.5 h per run at nice 5 (CTRL-91b on ABI 70: 85 / 72 / 55 min), plus ~10 min background all-in per END.
9 runs ≈ 11-13 h.

## Amendment (Luiz 29/11): rule C when the control has 0 fails
Rule C (total fails > control total + 5%) is degenerate when the control has 0 fails (any single fail trips it).
Luiz: read it as a PASS in that case — l2bnmp (1 fail / 10500 vs 0) passes C; rule D still applies.
