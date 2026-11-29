# CTRL-98 — l2bnmi, l2bnmp, l2bnmpi to n = 5 (prereg, 29/11/2026, before any flight)

Luiz, 29/11 ~11:10 EST: take **l2bnmi (the base), l2bnmpi and l2bnmp to n = 5** "for now". l2bnmpi s3 is still
flying and Luiz wants to see it first: if s3 changes the picture, its s4/s5 are dropped (skip file, below). The WNN
DR arm l2bnmiz (CTRL-97) flies s1-s3 first; whether it also goes to n = 5 is decided after its s3.

Driver `logs/controller/ctrl98/queue_n5.sh` (block lines `Q98 ...` in `logs/controller/ctrl48/runs.log`), started by
the detached waiter `logs/controller/ctrl98/wait_then_q98.sh` once CTRL-97's WNN block has logged `Q97 DONE` and no
controller runs. `Q97 ABORT` or `Q97 HOLD` -> `Q98 HOLD`, nothing starts (Luiz decides). Controller v73 = ABI 73,
asserted before every flight (the same wheel as every s1-s3 row it pairs with; ABI 74 installs after this block).

## Runs (seed-major, one at a time): l2bnmi s4, l2bnmp s4, l2bnmpi s4, l2bnmi s5, l2bnmp s5, l2bnmpi s5

No l2bnm / l2bnmi s4-s5 exists, so the reference of every argv is the **flown l2b sN** (ABI 63,
`C-S2-d_wposx2_a63_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2b_full_s{4,5}`, both `.done`). Each arm = that DEDUPED
argv + ONLY its flags appended + the two save paths (tag `..._a73_..._gt_<arm>_full_sN`):

| arm | flags appended to l2b sN | = |
|---|---|---|
| l2bnmi | `--anchor-mass nominal --integral-leak 0.9995` | l2bnm + leak (THE base) |
| l2bnmp | `--anchor-mass nominal --teacher-privileged --teacher-drop-infeasible` | l2bnm + privileged teacher |
| l2bnmpi | `--anchor-mass nominal --integral-leak 0.9995 --teacher-privileged --teacher-drop-infeasible` | l2bnmi + privileged teacher |

Validation (driver, dry run and again before every flight), any failure aborts:
1. **Fixed text:** the arm argv minus its flags, tag mapped back, equals the l2b sN argv byte for byte.
2. **Flown twin (s3):** the same construction on l2b s3 reproduces the FLOWN `<arm>_s3` argv (ABI 73, a73 tag) byte
   for byte. This proves the flags and their order are the recipe each s1-s3 row flew (verified by hand 29/11:
   l2b s3 -> l2bnm s3 adds only `--anchor-mass nominal`; l2bnm s3 -> l2bnmi s3 adds only `--integral-leak 0.9995`).
3. **Seed transport:** the sN argv with `--base-seed 3133700N -> 31337003` and `_full_sN -> _full_s3` equals the s3
   twin byte for byte (only the seed moves; l2b s4 vs s3 verified 29/11: base seed + save paths only).
4. **Resolver:** under ABI-73 phased_ga's own parser the arm resolves to seed 3133700N, `anchor nominal`, the lever
   tokens of its s3 twin, the same calibration token, `new66 off`, 5 folds, the 35 TEST units 99990101..135; every
   resolved field except the seed equals the s3 twin's.
Plus the standing model-free checks (no observer / MPCOF part, no yaw-trim-ff, refine fitness off, ctbr, rule P).

## Read (n = 5, pairs l2bnmpi sN vs l2bnmi sN, N = 1..5)

Same rules as CTRL-95 (docs/ctrl95_privileged_on_integrals_prereg.md), now over 5 seeds, on THE experiment
**all-in at 10 s** (cell `all`, 35 TEST units x 100 eps): l2bnmpi is not adopted if
(A) its err is not lower than l2bnmi's on a majority of seeds (>= 3 of 5), or
(B) its steady is higher on a majority, or
(C) its total fails over the 5 seeds exceed l2bnmi's by more than 5 % (proportional; a pass when l2bnmi has 0 fails
    and l2bnmpi has 0), or
(D) it has more fails than l2bnmi on a majority.
Stable floored from fails; the whole vector (stable / err / steady / pos both ways / fails) shown as values; a pos
loss on the non-failed read counts as "worse elsewhere". l2bnmp is read the same way against l2bnmi for context
(it is the privileged teacher WITHOUT the leak). MPCOF eq-info is THE comparator row, not a pairing partner.
Adoption is Luiz's call on the whole vector.

## Dropping an arm mid-block

`touch logs/controller/ctrl98/skip_<arm>` before its next run starts -> the driver logs `Q98 SKIP <tag>` and moves
on (a flying run is never killed). Intended for l2bnmpi if its s3 disappoints.

## Readout per END (automatic, background, CPU, nice 15)

`logs/controller/ctrl83/allin_after_end.sh <tag>` -> `Q98 ALLIN <tag> (all-in 10 s) rc=..: <row>`. The table is
`python3 scripts/ctrl_seed_table.py --experiment all-in` (default seeds now 1-5).

## Timing

~1 h per run (l2bnmpi s1/s2: 55 / 62 min) + a few minutes of all-in per END: 6 runs ≈ 6-7 h after l2bnmiz s1-s3
(≈ 3-4 h after CTRL-95 s3).
