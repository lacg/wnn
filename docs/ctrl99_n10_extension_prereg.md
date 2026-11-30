# CTRL-99 — l2bnmp and l2bnmiz (with the l2bnmi base) to n = 7, then n = 10 (prereg, 30/11/2026, before any flight)

Luiz, 30/11 ~07:10 EST, after the n = 5 read: "let's make both (l2bnmp and l2bnmiz) go to n=7, or 10". The two base
candidates at n = 5 (all-in 10 s, means over s1-s5):

| arm | err ° | steady ° | pos m | fails /17500 |
|---|---|---|---|---|
| l2bnmi (base) | 0.876 | 0.896 | 0.505 | 4 |
| l2bnmp (privileged teacher, no leak) | 0.840 | 0.734 | 0.261 | 1 |
| l2bnmiz (l2bnmi + domain randomisation) | 0.861 | 0.796 | 0.327 | 0 |

The pairing partner l2bnmi flies the same new seeds, so every candidate is paired by seed with the base.

Driver `logs/controller/ctrl99/queue_n10.sh` ('Q99' lines in `logs/controller/ctrl48/runs.log`, ends 'Q99 DONE queue
[...]'). Controller ABI **74** (installed 30/11 ~07:20 EST; flag-off bit-identical to 73 on 6 genomes, review GO); tags
`..._a74_..._gt_<arm>_full_sN`. Seed-major, one run at a time: s6 (l2bnmi, l2bnmp, l2bnmiz), s7, s8, s9, s10.
**n = 7 is a read point** (after s7, ~6-7 h); n = 10 after s10 (~16-18 h). `touch logs/controller/ctrl99/stop_after_s7`
(or any sN) stops the queue after that seed's three runs; `touch logs/controller/ctrl99/skip_<arm>` drops an arm.

## Recipes

No l2b run exists past s5, so each sN argv is built from the s5 recipe with only the seed moved:
1. **s5 twin:** l2b s5 deduped argv + the arm's flags (appended, in this order) + the a73 s5 save paths must equal the
   FLOWN `<arm>_s5` argv byte for byte (all three flew s5 on ABI 73).
   - l2bnmi: `--anchor-mass nominal --integral-leak 0.9995`
   - l2bnmp: `--anchor-mass nominal --teacher-privileged --teacher-drop-infeasible`
   - l2bnmiz: `--anchor-mass nominal --integral-leak 0.9995` + the six CTRL-97 DR training flags
2. **seed move:** sN argv = the s5 twin with `--base-seed 31337005 -> 3133700N` (31337010 for s10) and the save paths'
   tag `_a73_..._full_s5 -> _a74_..._full_sN`; exactly those three tokens differ.
3. **resolver:** ABI-74 phased_ga resolves sN to the same fields as the s5 twin except the seed.
Plus the standing model-free checks.

## Read (at n = 7 and at n = 10; each candidate paired by seed with l2bnmi, all-in 10 s)

The CTRL-95/98 rules, majority = more than half of the seeds (4 of 7, 6 of 10). A candidate is not adopted if
(A) its err is not lower than l2bnmi's on a majority, (B) its steady is higher on a majority, (C) its total fails exceed
l2bnmi's by more than 5 % (pass when both have 0, or the candidate has fewer), or (D) it has more fails on a majority.
The whole vector (stable / err / steady / pos both ways / fails) is shown as values; pos is not in A-D but a pos loss
counts as "worse elsewhere". Luiz picks the base on the whole vector (he has overruled hair-thin rule misses before).
l2bnmiz also gets its latency curve (0-12 ms) per END. MPCOF eq-info is THE comparator row.
