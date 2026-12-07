# CTRL-134 (CTRL-127 L6 + L4): TRPL2H5O + outer twins + the fast-period mix — preregistration (07/12/2026)

**Status: FROZEN 07/12/2026 ~07:12 EST.** "Pre approved" by Luiz 07/12/2026 ~07:10 EST (the lever combinations proposed
after CTRL-131 / CTRL-132 were frozen), CONDITIONAL: it launches only if CTRL-132 passes the mechanical launch condition
below — regardless of CTRL-130 (#3 alone, leaning negative at n=2 when this was frozen: hold steady +0.16 deg on both
seeds, T=15 / T=5.5 worse on both, T=3.5 −8.5 / +9.6 points). Plane CTRL-134 (child of CTRL-127). Spec
`experiments/controller/ctrl133.toml` (with CTRL-133, when CTRL-131 also passes) or `experiments/controller/ctrl134.toml`
(alone); tags 'C133Q' / 'C134Q'.

- Base: TRPL2H5O (`l2bnmp_mocap_trpl2h5o`, adopted 06/12/2026 at n=3, CTRL-128).
- Arm TRPL2H5OTF (`l2bnmp_mocap_trpl2h5otf`). Arm flags (driver-checked spelling): `--obs-outer-twins gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7`,
  `--track-T-dist fastmix:0.5:3.0:4.5`, `--track-T-range 3.0 20.0` and `--skip-stages connections,bits,memory`.
- The twins exactly as frozen in `docs/ctrl132_outer_twins_prereg.md`; the mix exactly as CTRL-130
  (`docs/ctrl130_fastmix05_prereg.md`: P 0.3 -> 0.5, LO 3.5 -> 3.0, the training period floor 3.5 -> 3.0).
- Controller ABI 86 (the CTRL-131 build); lineage determinism gate vs ABI 85 on TRPL2H5O s1 before the first run.
- No memory stage (Luiz 06/12). n=3 (s1-s3) paired vs TRPL2H5O sN.

## Hypothesis (an INTERACTION test) and expected direction

Does the fast-period mix become useful once the attitude rows can see the extremes? Alone (CTRL-130) more fast figures
write into attitude addresses that saturate past their outer cuts; with the twins those states are distinguishable, so
the extra fast data can be learned. Expected vs TRPL2H5O: track T=3.5 succ up / RMSExy down, beyond CTRL-132 alone on
the same seeds; T=5.5 / T=15 no worse; hold all-in flat (risk: CTRL-130's hold steady cost carries over — watched).
Adopt = consistently better in the expected direction across the seeds, judged by Luiz on the whole vector.

## The launch condition (MECHANICAL; frozen before any CTRL-131 / CTRL-132 result existed)

Evaluated for `l2bnmp_mocap_trpl2h5ot` (CTRL-132); CTRL-134 launches iff it passes (CTRL-130 and CTRL-131 are not read), by
`python -m wnn.control_bench.scoring.launch_condition <arm> --parent l2bnmp_mocap_trpl2h5o --seeds 1,2,3` on the
standard TEST caches (mocap, 35 CF2.1 units x 100 eps; track all-in
`<k>_s<N>__track_all+pos-mocap-087307d6_fig8_T<T>.json`, hold all-in `<k>_s<N>__all+pos-mocap-087307d6__10s.json`),
Δ = lever arm − TRPL2H5O on the same seed. A lever "moved in the expected direction" (its own frozen prereg's
expectations: T=3.5 succ up / RMSExy down, T=5.5 and T=15 no worse, hold flat) iff ALL of:

- C1 T=3.5 track succ: mean Δ > 0
- C2 T=3.5 track succ: Δ > 0 on at least 2 of the 3 seeds
- C3 T=3.5 track RMSExy: mean Δ <= 0
- C4 T=5.5 and T=15 track succ: mean Δ >= −1.0 point each
- C5 hold all-in 10 s err: mean Δ <= +0.10 deg (Amendment 1, see below)
- C6 hold all-in fails: total Δ over s1-s3 <= +5 (of 10500)

A missing cache is a FAIL (nothing launches on missing data). The waiter (`logs/controller/ctrl133/waiter.sh`) runs the
evaluator after 'C131Q DONE' (its scoring finished), logs every condition with its numbers, and launches through the
experiment driver (--dry-run, then the lineage --gate, then live) only the arms whose condition passes; if none pass it
logs 'NO LAUNCH'. Calibration note, disclosed before the read: applied to CTRL-128 (TRPL2H5O vs TRPL2H5, the lever that
was adopted) this rule FAILS C5 by 0.002 deg (+0.0524) and passes C1-C4 and C6 — the hold threshold is strict by design.

## What will not be claimed

The interaction ("the mix helps once the rows see the extremes") needs CTRL-134 to beat CTRL-132 alone on the same
seeds; beating only TRPL2H5O is reported as the twins' effect, not an interaction. Not an MPCOF-gap closure at n=3.


## Amendment 1 (07/12/2026 ~08:05 EST, before any CTRL-131/132 result exists)

C5 loosened from +0.05 to +0.10 deg by Luiz ("agree", to the recommendation "loosen C5 to +0.10°"): the +0.05 rule failed the adopted base CTRL-128 (+0.0524). At +0.10 CTRL-128 passes C1-C6; the negative arms seen so far (CTRL-129 b10, CTRL-130 at n=2) still fail C4. No other condition changed. C131Q has not started; no CTRL-131/132 cache exists at amendment time.
