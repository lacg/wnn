# CTRL-130 (CTRL-127 L4): TRPL2H5O + fast-period training mix — preregistration (06/12/2026)

**Status: FROZEN 06/12/2026 ~23:00 EST.** Approved by Luiz 06/12/2026 ~22:55 EST ("Go"), after the fast-period arm was
approved in principle on 06/12 (CTRL-127 plan: "FAST-PERIOD arm (fastmix 0.3 -> 0.5, low end 3.0) on top of L1, after
L1's n=3 read"). Plane CTRL-130 (child of CTRL-127). Spec `experiments/controller/ctrl130.toml`, 'C130Q' lines.

- Base: TRPL2H5O (`l2bnmp_mocap_trpl2h5o` = TRPL2H5 + `--input-outer-range`), ADOPTED by Luiz 06/12/2026 at n=3 (CTRL-128).
- Delta (one flag value): `--track-T-dist fastmix:0.3:3.5:4.5` -> `fastmix:0.5:3.0:4.5`. With probability P a training
  figure draws its period from [LO, HI]; P 0.3 -> 0.5 doubles the fast-band share minus the overlap, LO 3.5 -> 3.0 puts
  training mass below the T=3.5 test figure (today T=3.5 is the band's edge).
- Arm flags (driver-checked spelling): `--track-T-dist fastmix:0.5:3.0:4.5` and `--track-T-range 3.0 20.0`.
- Plus `--track-T-range 3.0 20.0` (default 3.5 20): the training period floor must reach LO=3.0 (the fastmix validator
  requires LO inside the range). Side effect, disclosed: the other half of the figures (loguniform) also spans [3.0, 20]
  instead of [3.5, 20]. Eval / TEST figures are unchanged (their periods are set separately).
- Same ABI (85) and same `src/wnn/control` tree as the parent (lineage mode tree, pinned 657e7e95).

## Hypothesis and expected direction (whole vector)

TRPL2H5O fixed the student's blindness past the hover cuts (0 % of T=3.5 samples past the outer cuts on s1-s3), but
its T=3.5 tracking is still 3x MPCOF's RMSExy (0.404 vs 0.129 m) and 12 points short on success (87.3 vs 99.3 %). The
training distribution still puts most figures at hover-like periods; a student that sees more (and faster) fast
figures should learn the fast-figure addresses better.

Expected, paired by seed vs TRPL2H5O sN (mocap, 35 TEST units x 100 eps):
- track T=3.5 (all + nom): succ up, RMSExy down;
- track T=5.5: succ no worse, RMSExy down or flat;
- track T=15: no worse;
- hold all-in 10 s + mocap: err / steady / pos / fails flat (risk: fewer hover-like figures could cost hold, the same
  trade L1 showed on s2/s3 — watched, not a veto by itself).

Adopt = consistently better in the expected direction across the seeds, no magnitude bar, judged by Luiz on the whole
vector. n=3 first (s1-s3, the parent's seeds), n=5 only if ambiguous.

## What will not be claimed

Not an MPCOF-gap closure claim at n=3; a T=3.5 gain with a hold cost is reported as a trade. Retrain-to-retrain
variation (the L2 s2 control showed +50.8 at T=3.5 from a retrain alone) is named when a single seed carries the result.
