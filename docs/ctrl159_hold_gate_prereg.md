# CTRL-159: hold gate in stage-select (TWTMG) — preregistration (14/12/2026)

**Status: FROZEN 14/12/2026 ~22:30 EST.** Luiz approved the design on 14/12 ~22:15 EST, as proposed and relayed by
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
