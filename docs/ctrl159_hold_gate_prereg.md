# CTRL-159: hold gate in stage-select (TWTMG) — preregistration (14/12/2026)

**Status: FROZEN 14/12/2026 ~22:30 EST; Amendment 1 (A2) 14/12 ~23:15 EST, Amendment 2 (A2 batched hold read) 14/12
~23:00 EST, both before any data.** Luiz approved the design on 14/12 ~22:15 EST, as proposed and relayed by
the coordinator: arm A1 `--select-hold gate`, median cut, pool = the stage-select top-K union. The candidate pool stays
the top-K union; if the full last-stage population is wanted, it gets its own arm later. Plane CTRL-159
(5255e23c-2fee-469c-9da6-4cf67563e803). Spec `experiments/controller/ctrl159.toml`, log lines tagged 'C159Q', queued after
C158Q. Parent: TWTM (`l2bnmp_mocap_trpl2h5otb10twtm`) sN, flown on ABI 89.

## Why (motivation only, a VAL read, never a result)

CTRL-154 P4 (`probes/val_candidates.py --population --hold-wobble`) ranked every population member on the VAL hold
1-10 Hz wobble. TWTM s4's published genome ranks 50/58; s1's ranks 9. The selector sees only the tracking read
(fit + p99 tail), so a genome that tracks well but limit-cycles in hover can be published. The P4 numbers are a
best-of-58 on 4 VAL units, which is optimistic. This prereg never cites a VAL number as evidence.

## What it must differ from

- **CTRL-151 A3 TWTMH** (`--select-hold wobble`, NOT ADOPTED 13/12). It added the same hold read as one more equal Borda
  term: R = rank(fit) + rank(tail) + rank(hold). On s2/s3 it picked the same genome as TWTM. On s1 the rank sum traded
  tracking for hold and picked a worse T=3.5 genome (succ 96.1 vs 99.1).
- **CTRL-121 TRPL2H5V** (T=3.5-aware re-pick, NOT ADOPTED). It added a tracking term, not a hold one.

## Arm (single factor vs TWTM sN; n=3, s1..s3)

| arm | registry arm | flags vs TWTM | hypothesis |
|---|---|---|---|
| A1 TWTMG | `l2bnmp_mocap_trpl2h5otb10twtmg` | `--select-hold gate` | In a minority of seeds the published genome holds poorly. Vetoing poor holders removes them without moving seeds whose winner already holds well. Expected: TEST hold steady / err (and the 1-10 Hz term) down on the seeds where it re-picks, the identical genome on the others, T=3.5 held. |

The rule is fixed here, before any CTRL-159 data, and is never tuned on TEST:

1. Every stage-select candidate flies the CTRL-151 VAL hold read, unchanged:
   - the same `--val-units` draw and unit seeds;
   - the zero reference table, at 10 s;
   - per candidate: hold = (n_diverged, mean 1-10 Hz steady tilt wobble in deg) over all its VAL hold episodes.
2. R = rank(fit) + rank(p99 tail) is computed over the WHOLE pool. This is exactly the R that `--select-hold off` uses.
3. Survivors are the candidates with no hover crash and a mean wobble at or below the median of the non-crashed
   candidates. For an even count the median is the mean of the middle two, so at least half of the non-crashed
   candidates survive. If every candidate crashed, the ones with the fewest crashes survive. The pool is never empty.
4. Winner = argmin R over the survivors; ties go to the lower fit, then to candidate order.

**Invariant (pinned by tests):** R is the off-mode R. Whenever the off-mode winner survives the gate, the pick is
IDENTICAL to TWTM's: same genome, same TEST read. The gate can only replace a poor holder. Because R is computed over the
whole pool, removing candidates never re-ranks the survivors, which the Borda sum would otherwise do. So a seed whose
TWTM winner holds at or below the median reproduces TWTM by construction.

Scope: selection only, VAL only.
- The GA fitness, training, the ladder and every TEST block are the parent's.
- The hold read never runs on a `--test-seeds` unit (`checked_val_unit_seeds`).
- Flag off (`--select-hold off`, the default) is today's stage-select byte for byte.
- The code is Python only (`wnn.control.hold_select.hold_gate_winner`) on top of the CTRL-151 Rust read (`tilt_wobble_out`).
- Nothing on the FPGA/MCU changes (the same genome family; only which member is published).

### Amendment 1 (14/12/2026 ~23:15 EST, before any CTRL-159 data): A2 TWTMF, the gate over the full population

Luiz, relayed by the coordinator: "option B too", as CTRL-159 A2 under the same story.

| arm | registry arm | flags vs TWTM | hypothesis |
|---|---|---|---|
| A2 TWTMF | `l2bnmp_mocap_trpl2h5otb10twtmf` | `--select-hold gate --select-hold-pool full` | Good holders outside the top-K exist and are better on TEST. A2 can publish a genome A1 can never see. |

Command-line delta vs TWTM: --select-hold gate --select-hold-pool full (both take one value).

The rule is fixed here, before any data:

- **Pool** = the stage-select top-K union (A1's pool, unchanged) PLUS the rest of the LAST stage's carried population.
  The last stage is the one the orchestrator never trims, about 50 members, every member P4 ranked.
  - Deviation from the relayed wording ("the full last-stage population instead of the top-K union"): the pool is the
    union PLUS that population, a strict superset of A1's pool. A2 vs A1 is then one factor (more candidates).
  - The relayed version would also drop the other stages' top-K, which is a second factor: it would make GRID#0, which
    TWTM can publish, unreachable.
- **Gate** = the same rule as A1, no tuning: no hover crash, and wobble at or below the median of the non-crashed, over
  the WHOLE pool.
- **Ranking** = today's selector on the SURVIVORS only: the run's fitness calculator over the VAL tracking read, plus
  rank(p99 tail). A vetoed extra member never flies the tracking read (cost).
  - An arch-only extra member flies the tracking read first, because it stamps its cells. With `--lamarckian` the
    carried population holds cells, so this only matters for resumed or old checkpoints.
- **The A1 invariant does NOT hold for A2:** the fit is computed over a different set, the survivors. A2 vs TWTM is a
  new selection. A2 vs A1 is read side by side: same seed, same training, different published genome or the same one.
- `--recalc-headline` loads the whole last stage for A2. Without the flag, A1 and today's selection are untouched; the
  tests pin both.
- Queue: C159Q interleaves A1 and A2 seed-major (A1 s1, A2 s1, A1 s2, A2 s2, A1 s3, A2 s3), 6 runs.

**VAL hold cost, measured.** Stage-select wall = last stage checkpoint to winner save, from file mtimes:
- TWTM (no hold read): s1/s2/s3 = 46 / 45 / 41 min.
- TWTMH (6 candidates x 20 VAL units of hold reads): 86 / 83 / 78 min.
- So the hold read is about 37 min per 6 candidates, ~6.2 min per candidate (20 units x 100 episodes x 10 s on the
  GPU scorer, alongside the IDS worker).
- The classical rival rows inside each read are not the cost: about 1 s per read, measured.

A2's extra cost per run:
- ~47 extra members x ~6.2 min = ~290 min of hold reads;
- plus the surviving extras' tracking reads, ~23 x ~3 min = ~70 min. The 5 s figure read is ~half a 10 s hold read;
  this part is estimated, not measured.
- **Total: ~6 h per A2 run** (~8.2 h wall vs ~2.2 h for A1). C159Q ≈ 3 x 2.2 + 3 x 8.2 ≈ 31 h.
- A faster path is priced, not built: a population-batched hold read, all extras per VAL unit in one GPU dispatch, needs
  a per-genome wobble sink in the Rust scorer. It would bring the ~5 h down to minutes.

Same rules as A1:
- TEST only, n=3, whole vector vs OTB10TWTM, a T=3.5 loss decides against.
- A2 vs A1 is reported side by side in the standard table: both arms' rows, every seed.

Tests (G5 in `tests/controller_ctrl159_hold_gate.py`):
- default topk = A1 / flag-off identical, no extra read;
- refused without the gate;
- every pool member hold-read, only survivors tracking-read;
- A2 publishes a genome OUTSIDE the top-K (NEURONS#2 with K=2);
- an arch-only extra member is tracking-read first.

### Amendment 2 (14/12/2026, before any CTRL-159 data): the A2 hold read is batched

Luiz approved it (relayed, 14/12): the A2 extras' VAL hold read goes population-batched. The read is the same; only
how it is flown changes. A1 is untouched.

What changes:
- Per VAL unit, ONE evaluator scores the extra members 16 at a time (`hold_select.HOLD_BATCH`) in one scorer call
  (`phased_ga._val_hold_terms_batched`).
- The scorer's existing `tilt_wobble_out` export is already per genome and per episode (genome-major, NaN =
  diverged). The evaluator splits it back per member (`ControllerEvaluator.tilt_wobble_by_genome`).
- No new Rust binding and no ABI move. The per-episode values are what `hold_value` pools across units. A per-unit
  summary per genome could not reproduce the pooled mean when diverged counts differ between units.
- The address thresholds (train-seed fit on the run's config, as before) are fitted once instead of once per
  (member, unit). The fit is deterministic, so this moves no address.
- The batched read never steals a shape group across devices (the hybrid mode). The per-candidate read scores on
  one device too.

What does not change:
- A1's pool, the top-K union members of A2, and the tracking reads keep the per-candidate read exactly as flown.
  A1 picks are identical by construction.
- The gate, the ranks and the decision rule.

Proof the values are the same:
- Rust `ctrl159_batched_wobble_tests.rs`, Metal: a member's wobble and its episode rows in a batch of different
  genomes, at any position and in two orders, are bit-identical to its solo dispatch.
- Rust, CPU: the rayon scorer flies each genome on its own clone, so the result does not depend on order (pinned).
- CPU vs Metal on the batch: mean wobble agrees per member, worst relative difference 9.1e-6 (bar 1 %), and every
  member diverges on both scorers or on neither.
- Production data: `val_candidates --population --hold-wobble --batched --solo-check N` on twtm_s1's final
  population (57 members, 4 VAL units). The batched read is compared bit for bit with solo `_val_hold_term` reads on
  the same device, and with the CTRL-154 P4 cache.

Cost:
- Solo baseline, measured from the P4 cache mtimes: ~76 s per member per 4 units, i.e. ~19 s per member per VAL unit.
  That is ~6.2 min per member over 20 units, matching Amendment 1.
- Batched, measured 15/12 01:19-01:32 EST on twtm_s1 (57 members x 4 VAL units, GPU, nice 0, IDS worker flying):
  load + 228 batched member-unit reads + one solo unit took 12.8 min, so at most ~3.2 s per member per unit
  (~6x faster than solo). All 57 members are bit-identical to the CTRL-154 P4 solo reads (n_diverged and wobble).
- Per A2 run: ~54 extra members (57 last-stage members minus the 3 already in the top-K union) x 20 units x ~3.2 s
  = ~58 min of hold reads, vs ~335 min solo. With the ~80 min of surviving extras' tracking reads (estimated), A2 is
  ~4.5 h wall (upper bound) vs ~2.2 h for A1, and C159Q is ~3 x 2.2 + 3 x 4.5 = ~20 h (was ~31 h).
- The surviving extras' tracking reads stay per-candidate, estimated ~70 min.

## Decision rule

ADOPT means consistently better in the expected direction on the whole vector vs TWTM sN. There is no magnitude bar,
and Luiz judges. The vector is:
- the hold all-in + mocap table: err / stable / steady, succ %;
- the track table: all + nom, T = 15 / 5.5 / 3.5, succ % and RMSExy.

**Judged on TEST only.** No VAL number goes into the read. A T=3.5 loss decides against. If the gate re-picks on no seed,
the result is "identical to TWTM" and the arm is NOT ADOPTED (nothing to adopt). That outcome would also say the
s4-like case did not recur at n=3. n=3 first, n=5 if ambiguous (s4/s5 would then include the seed P4 flagged).

**Predictions:**
- On each seed whose TWTM winner fails the gate: TEST hold steady and err down, and T=3.5 succ within the parent's
  spread.
- On the other seeds: an identical TEST read.

**Would refute:**
- the re-picked genome holds no better on TEST, i.e. the VAL hold read does not transfer;
- or the re-picked genome loses T=3.5, i.e. hold and fast tracking trade inside the survivor half too.

## Setup

- n=3, s1..s3, `--num-eval-folds 5`, no memory stage, built from the flown TWTM sN recipe.
- Lineage determinism gate before the first run: ABI 101 + this tree, flag off, must reproduce TWTM s1 on ABI 89.
- Scoring as CTRL-155: track:all, track:nom, allin, allin_pos, probe, sat, sat_pair, satobs, hold_trace; mocap;
  periods 15 / 5.5 / 3.5.
- **ETA** 3 runs x ~2.2 h = ~6.6 h. The stage-select hold reads add about 0.2 h per run, measured on C151Q.

## Tests (on the branch, before deploy)

`tests/controller_ctrl159_hold_gate.py`:
- the survivor rule (crash veto, median incl. the even count, all crashed, a constant hold term vetoes nobody);
- the invariant (off-mode winner surviving gives the identical pick and R, with and without `--select-tail`);
- the veto (a poor-holding fit winner is replaced by the best-R survivor);
- the stage-select integration on VAL units only (re-pick, and a well-holding winner gives the flag-off headline);
- validation (needs `--translation`) and the provenance suffix `,hold=gate`.

`tests/controller_ctrl151_hold_select.py` still passes unchanged: the wobble mode is untouched.

## Amendment 3 — conditional re-parent on TWTMM (Luiz 16/12/2026 ~11:05 EST; before any run of this story)

Asked "if TWTMM becomes the base, should TWTMV, TWTMP, TWTMG and TWTMF be rebuilt on it?", Luiz ruled: "yes".
TWTMM is at n=4 of 5 here and NOT adopted yet, so the rule is evaluated at launch from the ruling marker:

- `logs/controller/ctrl157/TWTMM_ADOPTED` exists -> `experiments/controller/ctrl159_twtmm.toml`: parent TWTMM sN, arm TWTMMG and TWTMMF, judged paired
  vs TWTMM sN (flown s1..s3, ABI 101).
- no marker -> `experiments/controller/ctrl159.toml`, unchanged (parent TWTM sN).

Exactly one of the two flies, on 'C159Q' lines. Flag deltas as before.
Seeds, scoring, predictions and decision rule are unchanged. Lineage: the parent ABI is the flying ABI; the determinism gate
replays TWTMM s1 against the tree it flew from (c0ea9c0a0).

## Clarification — the T=3.5 line (Luiz 16/12/2026 ~13:20 EST, before any data)

"A T=3.5 loss decides against" is not a hard rule. A T=3.5 loss is weighed in the whole vector: its size, its consistency
over the seeds, and what improves against it (CTRL-157 ruling). Luiz judges.

## Amendment 4 — after CTRL-158 TWTMMP, on ABI 102 (Luiz 17/12/2026 ~09:29 EST; before any run of this story)

Luiz: TWTMMP flies before C159Q, as he first ordered. TWTMMP needs the CTRL-160 Metal-ring fix (controller ABI 102) on main, so this
story flies behind it from `experiments/controller/ctrl159_twtmm_a102.toml`, still on 'C159Q' lines. The ABI 101 launcher was stopped
while still waiting; nothing had launched. Arms, flag deltas, seeds, scoring, predictions and decision rule are unchanged. Lineage: the
determinism gate replays TWTMM s1 on ABI 102 against the tree it flew from (c0ea9c0a0, ABI 101).

## Amendment 5 — A1 TWTMMG to n=5 (Luiz 18/12/2026 ~22:15 EST, after the n=3 read)

The n=3 read (TEST, paired vs TWTMM sN) was ambiguous under the decision rule:
- s2: no re-pick (identical genome, as A1 predicts for a seed whose winner holds well).
- s3: re-pick, TWTMM's worst seed fixed: hold err 1.252 -> 1.003, steady 1.087 -> 0.656, pos 0.182 -> 0.159; T=3.5 succ 96.3 -> 99.8
  (128 -> 7 fails), T=3.5 RMSExy 0.367 -> 0.318.
- s1: re-pick, mixed: hold err 1.040 -> 1.034, steady 0.823 -> 0.837, pos 0.142 -> 0.155; T=3.5 succ 99.9 -> 99.4, RMSExy 0.347 -> 0.321.
- On both re-picked seeds T=15 / 5.5 RMSExy is 1.3-5.2 cm worse.

Luiz: "run TWTMMG s4 and s5". TWTMMG flies s4, s5 from `experiments/controller/ctrl159_n5.toml` ('C159X' lines), queued after C161X,
built from the flown TWTMM s1 recipe with --base-seed 31337000+s and judged paired vs TWTMM s4 / s5 (already flown; both weak at
T=3.5: 99.2 and 99.3 succ). A2 TWTMMF is not extended here. Arms, flag deltas, ABI 102, lineage gate, scoring and decision rule are
unchanged; the ruling is then made at n=5.
